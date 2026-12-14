"""Fase 3: walk-forward das linhas de base, seleção, holdout e registro do challenger.

Uso (MLflow precisa estar rodando: scripts\\start_mlflow.bat):
  python -m ncp.training.run_baselines --stage walk-forward   # retomável (cache em data/walk_forward/)
  python -m ncp.training.run_baselines --stage holdout        # roda UMA vez; --force-holdout para repetir
"""
import argparse
import json
import os
import tempfile
import urllib.request
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from tqdm import tqdm

from ncp.config import PROJECT_ROOT, add_instrument_argument, get_settings, instrument_path, set_instrument
from ncp.features.target import output_label, target_column
from ncp.training.dataset import (future_close_column, load_training_data, model_features, split_holdout,
                                  until_holdout_end)
from ncp.training.metrics import (block_bootstrap_diff, calibration_table, class_logloss, class_metrics,
                                  coverage_report, hit_rate, pinball, probability_metrics, quantile_metrics, row_logloss)
from ncp.training.models import ALL_MODELS, NAIVE_MODELS, TREE_MODELS, make_model
from ncp.training.pyfunc_model import DirectionModel
from ncp.training.splits import walk_forward_folds
from ncp.training.weights import WeightScheme, configured_schemes

CACHE_DIR = PROJECT_ROOT / "data" / "walk_forward"   # instrumento padrão (os outros: ncp.config.instrument_path)


def cache_dir() -> Path:
    return instrument_path(CACHE_DIR)


def selection_file() -> Path:
    return cache_dir() / "selection.json"


# ---------------------------------------------------------------- utilidades
def periods(dt: pd.Series) -> pd.Series:
    """Período de cada candle nos relatórios: a semana ou, se o instrumento definir `report.bootstrap_block`, outro período
    do pandas (o GOLD D1 usa "M": a semana dele tem só 5 candles)."""
    return pd.to_datetime(dt).dt.to_period(get_settings()["report"].get("bootstrap_block", "W-SUN"))


def week_block(dt: pd.Series) -> pd.Series:
    """Bloco do bootstrap de cada candle (`periods`)."""
    return periods(dt).astype(str)


def trade_cost(frame: pd.DataFrame) -> np.ndarray:
    """Custo por operação, em preço: spread do candle t e, nos instrumentos com swap configurado, o custo das noites até
    t+n na direção prevista (p > 0,5 = compra); ver ncp.training.dataset.swap_costs."""
    cost = frame["cost_points"].to_numpy()
    if "swap_buy" not in frame:
        return cost
    return cost + np.where(frame["p"].to_numpy() > 0.5, frame["swap_buy"], frame["swap_sell"])


def check_mlflow(experiment: str | None = None) -> None:
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        raise SystemExit("MLFLOW_TRACKING_URI não definida (copie .env.example para .env).")
    try:
        urllib.request.urlopen(f"{uri}/health", timeout=5)
    except Exception as e:
        raise SystemExit(f"MLflow não responde em {uri} ({e}). Rode scripts\\start_mlflow.bat antes.")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment or get_settings()["mlflow"]["experiment_name"])


def scheme_from_name(name: str) -> WeightScheme:
    return next(s for s in configured_schemes() if s.name == name)


def is_binary(target) -> bool:
    """`target` None = alvo do champion (binário)."""
    return target is None or target.kind == "binario"


def model_columns(model, feats) -> list[str]:
    """Features + colunas que um modelo ingênuo lê fora delas (ex.: referências `aux_*`)."""
    return list(dict.fromkeys([*feats, *getattr(model, "columns", [])]))


def input_columns(models: dict, feats) -> list[str]:
    """Colunas que o modelo registrado de um alvo recebe: as de `model_columns` de todas as saídas, sem repetição."""
    return list(dict.fromkeys(c for m in models.values() for c in model_columns(m, feats)))


def fit_model(model_name, scheme, train, n, feats, reference, target=None):
    """Treina nas linhas de `train` com target e peso > 0 (peso relativo à data de referência).
    `n`: saída do alvo (horizonte; ver TargetSpec.outputs); `target`: alvo (padrão: o do champion)."""
    tcol = target_column(n)
    tr = train[train[tcol].notna()]
    w = scheme.weights(tr["datetime"], reference)
    keep = w > 0
    model = make_model(model_name, target, n)
    return model.fit(tr[model_columns(model, feats)][keep], tr[tcol].to_numpy()[keep], w[keep])


def fit_predict(model_name, scheme, train, test, n, feats, reference, target=None):
    """Treina e devolve (modelo, linhas de teste com target, P(alta) — ou a matriz de previsões
    nas colunas target.pred_columns, em alvos com classes ou quantis)."""
    model = fit_model(model_name, scheme, train, n, feats, reference, target)
    te = test[test[target_column(n)].notna()]
    X = te[model_columns(model, feats)]
    return model, te, model.predict_up(X) if is_binary(target) else model.predict_matrix(X)


def prediction_frame(te, p, n, fold_label, target=None) -> pd.DataFrame:
    if not is_binary(target):
        frame = pd.DataFrame(np.asarray(p), columns=target.pred_columns)
        frame.insert(0, "y", te[target_column(n)].to_numpy())
        frame.insert(0, "fold", fold_label)
        frame.insert(0, "horizon", n)
        frame.insert(0, "datetime", te["datetime"].to_numpy())
        frame["close"] = te["close"].to_numpy()
        return frame
    swap = {side: te[f"{side}_{n}"].to_numpy() for side in ("swap_buy", "swap_sell") if f"{side}_{n}" in te}
    return pd.DataFrame({
        "datetime": te["datetime"].to_numpy(), "horizon": n, "fold": fold_label,
        "y": te[target_column(n)].to_numpy(), "p": p,
        "close": te["close"].to_numpy(), "future_close": te[future_close_column(n)].to_numpy(),
        "cost_points": te["cost_points"].to_numpy(),
    } | swap)


def frame_loss(frame: pd.DataFrame, target=None) -> np.ndarray:
    """Perda por linha de um prediction_frame: log-loss (binário ou classes) ou pinball (quantis)."""
    if is_binary(target):
        return np.asarray(row_logloss(frame["y"].to_numpy(), frame["p"].to_numpy()))
    P = frame[target.pred_columns].to_numpy()
    if target.kind == "classes":
        return class_logloss(frame["y"].to_numpy(), P)
    return pinball(frame["y"].to_numpy(), P, target.quantiles)


def target_metrics(preds: pd.DataFrame, target) -> dict:
    """Métricas por saída (+ média) de alvos com classes ou quantis."""
    metrics, names = {}, []
    for key in target.outputs:
        g = preds[preds["horizon"] == key]
        P = g[target.pred_columns].to_numpy()
        m = class_metrics(g["y"], P) if target.kind == "classes" else quantile_metrics(g["y"], P, target.quantiles)
        metrics.update({f"{k}_{output_label(key)}": v for k, v in m.items()})
        names = list(m)
    for k in names:
        metrics[f"{k}_media"] = float(np.mean([metrics[f"{k}_{output_label(key)}"] for key in target.outputs]))
    return metrics


def evaluate(preds: pd.DataFrame, settings, target=None) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Métricas por horizonte (+ média), relatório de cobertura e tabela de calibração.
    Alvos com classes ou quantis: só as métricas (cobertura e calibração vazias)."""
    if not is_binary(target):
        return target_metrics(preds, target), pd.DataFrame(), pd.DataFrame()
    rep = settings["report"]
    keys = list(target.outputs) if target is not None else sorted(preds["horizon"].unique())
    metrics, coverage, calib = {}, [], []
    for n in keys:
        g = preds[preds["horizon"] == n]
        for k, v in probability_metrics(g["y"].to_numpy(), g["p"].to_numpy()).items():
            metrics[f"{k}_{output_label(n)}"] = v
        metrics[f"acerto_{output_label(n)}"] = hit_rate(g["y"], g["p"])   # guia Desempenho: acerto do modelo x do chute
        cov = coverage_report(g["y"], g["p"], g["close"], g["future_close"], trade_cost(g), rep["coverage_bands"],
                              week_block(g["datetime"]), rep["bootstrap_resamples"])
        coverage.append(cov.assign(horizonte=n))
        calib.append(calibration_table(g["y"].to_numpy(), g["p"].to_numpy(), rep["calibration_bins"]).assign(horizonte=n))
    for k in ("logloss", "auc", "brier", "acerto"):
        metrics[f"{k}_media"] = float(np.mean([metrics[f"{k}_{output_label(n)}"] for n in keys]))
    return metrics, pd.concat(coverage), pd.concat(calib)


def log_tables(tables: dict[str, pd.DataFrame]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        for name, df in tables.items():
            df.to_csv(Path(tmp) / name, index=False)
        mlflow.log_artifacts(tmp)


def calibration_plot(calib: pd.DataFrame, title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6, 6))
    for n, g in calib.groupby("horizonte"):
        ax.plot(g["p_media"], g["alta_observada"], marker="o", label=f"n={n}")
    lo = min(calib["p_media"].min(), calib["alta_observada"].min())
    hi = max(calib["p_media"].max(), calib["alta_observada"].max())
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="calibração perfeita")
    ax.set_xlabel("probabilidade prevista (média da faixa)")
    ax.set_ylabel("frequência de alta observada")
    ax.set_title(title)
    ax.legend()
    return fig


def significance(preds: dict[str, pd.DataFrame], winner: str, rivals: list[str], settings,
                 target=None) -> pd.DataFrame:
    """Bootstrap por semanas: perda(vencedor) - perda(rival), por horizonte (saída do alvo)."""
    rows = []
    for rival in rivals:
        for n in (target.outputs if target is not None else settings["target"]["horizons"]):
            a = preds[winner][preds[winner]["horizon"] == n].set_index("datetime")
            b = preds[rival][preds[rival]["horizon"] == n].set_index("datetime")
            idx = a.index.intersection(b.index)
            a, b = a.loc[idx], b.loc[idx]
            res = block_bootstrap_diff(frame_loss(a, target), frame_loss(b, target),
                                       week_block(pd.Series(idx)), settings["report"]["bootstrap_resamples"])
            res.update(vencedor=winner, rival=rival, horizonte=n,
                       significativo=res["p_valor"] < settings["report"]["significance_level"] and res["diff_media"] < 0)
            rows.append(res)
    return pd.DataFrame(rows)


def mean_loss(frame: pd.DataFrame, target, outputs=None) -> pd.Series:
    """Perda média das saídas do alvo (ou só de `outputs`) por candle de referência (média das que existem nele)."""
    parts = [pd.Series(frame_loss(g, target), index=g["datetime"].to_numpy(), name=str(key))
             for key, g in ((k, frame[frame["horizon"] == k]) for k in (outputs or target.outputs))]
    return pd.concat(parts, axis=1).mean(axis=1)


def mean_significance(preds: dict[str, pd.DataFrame], winner: str, rivals: list[str], settings, target,
                      outputs=None, label="media") -> pd.DataFrame:
    """Bootstrap por semanas da perda MÉDIA das saídas (todas ou `outputs`): perda(vencedor) - perda(rival), com
    horizonte = `label`."""
    rows = []
    a = mean_loss(preds[winner], target, outputs)
    for rival in rivals:
        b = mean_loss(preds[rival], target, outputs)
        idx = a.index.intersection(b.index)
        res = block_bootstrap_diff(a.loc[idx].to_numpy(), b.loc[idx].to_numpy(), week_block(pd.Series(idx)),
                                   settings["report"]["bootstrap_resamples"])
        res.update(vencedor=winner, rival=rival, horizonte=label,
                   significativo=res["p_valor"] < settings["report"]["significance_level"] and res["diff_media"] < 0)
        rows.append(res)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- walk-forward
def run_walk_forward() -> None:
    settings = get_settings()
    check_mlflow()
    cache_dir().mkdir(parents=True, exist_ok=True)

    dev, _ = split_holdout(load_training_data())
    feats = model_features(dev)
    folds = walk_forward_folds(dev["datetime"], settings["validation"]["walk_forward_start"],
                               settings["validation"]["purge_candles"])
    horizons = settings["target"]["horizons"]
    print(f"Desenvolvimento: {len(dev)} linhas ({dev['datetime'].min()} -> {dev['datetime'].max()}) | "
          f"{len(folds)} folds ({folds[0].test_month} -> {folds[-1].test_month}) | {len(feats)} features")

    summary = []
    with mlflow.start_run(run_name=f"walk_forward_{datetime.now():%Y%m%d-%H%M}") as parent:
        mlflow.set_tags({"stage": "walk_forward"})
        mlflow.log_params({"n_folds": len(folds), "primeiro_mes_teste": str(folds[0].test_month),
                           "ultimo_mes_teste": str(folds[-1].test_month), "n_features": len(feats),
                           "holdout_start": settings["validation"]["holdout_start"]})
        for model_name in ALL_MODELS:
            for scheme in configured_schemes():
                combo = f"{model_name}__{scheme.name}"
                cache = cache_dir() / f"{combo}.pkl"
                if cache.exists():
                    preds = pd.read_pickle(cache)
                else:
                    parts = []
                    for fold in tqdm(folds, desc=combo):
                        train, test = dev.iloc[fold.train_idx], dev.iloc[fold.test_idx]
                        for n in horizons:
                            _, te, p = fit_predict(model_name, scheme, train, test, n, feats, fold.test_start)
                            parts.append(prediction_frame(te, p, n, str(fold.test_month)))
                    preds = pd.concat(parts, ignore_index=True)
                    preds.to_pickle(cache)

                metrics, coverage, calib = evaluate(preds, settings)
                fold_metrics = pd.DataFrame([
                    {"fold": f, "horizonte": n, **probability_metrics(g["y"].to_numpy(), g["p"].to_numpy())}
                    for (f, n), g in preds.groupby(["fold", "horizon"])
                ])
                with mlflow.start_run(run_name=combo, nested=True):
                    mlflow.set_tags({"stage": "walk_forward", "modelo": model_name, "peso": scheme.name})
                    mlflow.log_params({"modelo": model_name, "peso": scheme.name})
                    mlflow.log_metrics(metrics)
                    log_tables({"metricas_por_fold.csv": fold_metrics, "cobertura.csv": coverage,
                                "calibracao.csv": calib})
                summary.append({"combo": combo, "modelo": model_name, "peso": scheme.name, **metrics})
                print(f"  {combo:40s} logloss média = {metrics['logloss_media']:.5f}")

        summary = pd.DataFrame(summary).sort_values("logloss_media").reset_index(drop=True)
        winner = summary.iloc[0]["combo"]
        best_naive = {m: summary[summary["modelo"] == m].iloc[0]["combo"] for m in NAIVE_MODELS}
        rivals = [c for c in best_naive.values() if c != winner]
        trained = summary.loc[summary["modelo"].isin(TREE_MODELS), "combo"]
        best_trained = trained.iloc[0] if len(trained) else None
        # Só o vencedor e os ingênuos voltam do cache: as previsões de todas as combinações juntas não cabem
        # na memória em tempos gráficos curtos (ex.: BTCUSD M5, 36 combinações x 51 folds)
        all_preds = {c: pd.read_pickle(cache_dir() / f"{c}.pkl") for c in [winner, *rivals]}
        sig = significance(all_preds, winner, rivals, settings)

        _, cov_w, calib_w = evaluate(all_preds[winner], settings)
        mlflow.log_figure(calibration_plot(calib_w, f"Walk-forward: {winner}"), "calibracao_vencedor.png")
        log_tables({"resumo.csv": summary, "significancia_vencedor.csv": sig, "cobertura_vencedor.csv": cov_w})
        mlflow.set_tags({"vencedor": winner})

        # Limiares de cobertura (|p - 0.5|) do vencedor, usados pelo app ao vivo
        thresholds = {}
        for n, g in all_preds[winner].groupby("horizon"):
            conf = np.abs(g["p"].to_numpy() - 0.5)
            thresholds[str(n)] = {str(b): float(np.quantile(conf, 1 - b)) for b in settings["report"]["coverage_bands"]}
        selection_file().write_text(json.dumps({
            "winner": winner, "best_naive": best_naive, "best_trained": best_trained, "coverage_thresholds": thresholds,
            "walk_forward_run_id": parent.info.run_id,
        }, indent=2), encoding="utf-8")

    pd.set_option("display.width", 200)
    print("\n=== Ranking (log-loss média dos 3 horizontes; menor é melhor) ===")
    print(summary[["combo", "logloss_n1", "logloss_n2", "logloss_n3", "logloss_media", "auc_media"]]
          .to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    print(f"\nVencedor: {winner}\nMelhores ingênuos: {best_naive}")
    print("\n=== Significância (vencedor - rival; negativo = vencedor melhor) ===")
    print(sig.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    print("\n=== Cobertura do vencedor (walk-forward) ===")
    print(cov_w.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


# ---------------------------------------------------------------- holdout
def holdout_predictions(combo: str, data: pd.DataFrame, feats, horizons, settings) -> pd.DataFrame:
    """Previsões de uma combinação no holdout. `data`: load_training_data até holdout_end. Padrão: um treino só, com tudo
    antes do holdout. Com `validation.holdout_monthly` (GOLD D1: holdout de 2 anos), um treino por mês com tudo o que vem
    antes dele (menos a purga), como o retreino mensal."""
    model_name, scheme_name = combo.split("__")
    scheme = scheme_from_name(scheme_name)
    v = settings["validation"]
    if v.get("holdout_monthly"):
        parts = [(data.iloc[f.train_idx], data.iloc[f.test_idx], f.test_start, str(f.test_month))
                 for f in walk_forward_folds(data["datetime"], v["holdout_start"][:7], v["purge_candles"])]
    else:
        parts = [(*split_holdout(data), pd.Timestamp(v["holdout_start"]), "holdout")]
    out = []
    for train, test, ref, label in parts:
        for n in horizons:
            _, te, p = fit_predict(model_name, scheme, train, test, n, feats, ref)
            out.append(prediction_frame(te, p, n, label))
    return pd.concat(out, ignore_index=True)


def run_holdout(force: bool) -> None:
    settings = get_settings()
    check_mlflow()
    if not selection_file().exists():
        raise SystemExit("Rode primeiro --stage walk-forward.")
    sel = json.loads(selection_file().read_text(encoding="utf-8"))

    exp = mlflow.get_experiment_by_name(settings["mlflow"]["experiment_name"])
    done = mlflow.search_runs([exp.experiment_id], filter_string="tags.stage = 'holdout'")
    if len(done) and not force:
        raise SystemExit("O holdout já foi avaliado (ver MLflow). Ele deve ser usado uma única vez; "
                         "use --force-holdout só se tiver certeza.")

    data = until_holdout_end(load_training_data(), settings)
    dev, hold = split_holdout(data)
    feats = model_features(dev)
    horizons = settings["target"]["horizons"]
    rivals = [c for c in sel["best_naive"].values() if c != sel["winner"]]
    combos = [sel["winner"]] + rivals
    if sel.get("best_trained") and sel["best_trained"] not in combos:   # venceu um ingênuo: o melhor treinado entra só para registro
        combos.append(sel["best_trained"])
    print(f"Holdout: {len(hold)} linhas ({hold['datetime'].min()} -> {hold['datetime'].max()}) | combos: {combos}")

    preds = {combo: holdout_predictions(combo, data, feats, horizons, settings) for combo in combos}

    with mlflow.start_run(run_name=f"holdout_{sel['winner']}") as run:
        mlflow.set_tags({"stage": "holdout", "vencedor": sel["winner"],
                         "walk_forward_run_id": sel["walk_forward_run_id"]})
        results = {}
        for combo, p in preds.items():
            metrics, cov, calib = evaluate(p, settings)
            results[combo] = (metrics, cov, calib)
            mlflow.log_metrics({f"{combo}.{k}": v for k, v in metrics.items()})
        sig = significance(preds, sel["winner"], rivals, settings)
        _, cov_w, calib_w = results[sel["winner"]]
        mlflow.log_figure(calibration_plot(calib_w, f"Holdout: {sel['winner']}"), "calibracao_holdout.png")
        log_tables({"significancia.csv": sig, "cobertura.csv": cov_w, "calibracao.csv": calib_w})
        approved = bool(sig.groupby("horizonte")["significativo"].all().all()) if len(sig) else False
        approved = approved and sel["winner"].split("__")[0] not in NAIVE_MODELS   # um método simples não tem vantagem a provar
        mlflow.set_tag("vence_todas_linhas_de_base", str(approved))

        # Modelo de produção: mesma configuração, retreinada com todos os dados até holdout_end (dev + holdout)
        model_name, scheme_name = sel["winner"].split("__")
        scheme = scheme_from_name(scheme_name)
        last = data["datetime"].max()
        fitted = {n: fit_model(model_name, scheme, data, n, feats, last) for n in horizons}
        thresholds = {int(n): {float(b): t for b, t in d.items()} for n, d in sel["coverage_thresholds"].items()}
        py_model = DirectionModel(fitted, feats, thresholds)
        example = data[feats].tail(5)
        info = mlflow.pyfunc.log_model(
            name="model", python_model=py_model, input_example=example,
            signature=infer_signature(example, py_model.predict(None, example)),
            registered_model_name=settings["mlflow"]["registered_model_name"],
        )
        client = MlflowClient()
        version = info.registered_model_version
        client.set_registered_model_alias(settings["mlflow"]["registered_model_name"],
                                          settings["mlflow"]["challenger_alias"], version)
        client.set_model_version_tag(settings["mlflow"]["registered_model_name"], version,
                                     "vence_todas_linhas_de_base", str(approved))
        client.set_model_version_tag(settings["mlflow"]["registered_model_name"], version,
                                     "treinado_ate", str(last))

    pd.set_option("display.width", 200)
    print("\n=== Holdout: métricas ===")
    print(pd.DataFrame({c: r[0] for c, r in results.items()}).T.to_string(float_format=lambda v: f"{v:.5f}"))
    print("\n=== Holdout: significância (vencedor - rival; negativo = vencedor melhor) ===")
    print(sig.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    print("\n=== Holdout: cobertura do vencedor ===")
    print(cov_w.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nVence todas as linhas de base com significância: {approved}")
    print(f"Registrado: {settings['mlflow']['registered_model_name']} v{version} "
          f"-> alias '{settings['mlflow']['challenger_alias']}' (treinado até {last}) | run {run.info.run_id}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["walk-forward", "holdout"], required=True)
    parser.add_argument("--force-holdout", action="store_true")
    add_instrument_argument(parser)
    args = parser.parse_args()
    set_instrument(args.instrumento)
    if args.stage == "walk-forward":
        run_walk_forward()
    else:
        run_holdout(args.force_holdout)


if __name__ == "__main__":
    main()
