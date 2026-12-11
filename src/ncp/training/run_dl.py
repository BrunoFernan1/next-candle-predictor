"""Fase 5: rede recorrente multi-saída. Etapa A (seleção), B (walk-forward completo) e holdout.

Uso (MLflow rodando: scripts\\start_mlflow.bat):
  python -m ncp.training.run_dl --stage select         # 12 configs nos últimos folds (retomável)
  python -m ncp.training.run_dl --stage walk-forward   # vencedora em todos os folds, 3 sementes + linhas de base
  python -m ncp.training.run_dl --stage holdout        # UMA vez; só registra challenger se vencer tudo
"""
import argparse
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from tqdm import tqdm

from ncp.config import PROJECT_ROOT, add_instrument_argument, get_settings, instrument_path, set_instrument
from ncp.features.target import target_column
from ncp.training.dataset import load_training_data, model_features, split_holdout, until_holdout_end
from ncp.training.dl_model import DLConfig, SequenceModel, configured_grid, ensemble_proba
from ncp.training.pyfunc_model import SequenceDirectionModel
from ncp.training.run_baselines import (calibration_plot, check_mlflow, evaluate, fit_predict, log_tables,
                                        prediction_frame, scheme_from_name, significance)
from ncp.training.splits import walk_forward_folds

CACHE = PROJECT_ROOT / "data" / "dl_cache"   # instrumento padrão (os outros: ncp.config.instrument_path)
DL = "rede"


def cache_dir() -> Path:
    return instrument_path(CACHE)


def arrays(data: pd.DataFrame, feats, horizons):
    X = data[feats].to_numpy(np.float32)
    Y = data[[target_column(n) for n in horizons]].to_numpy(np.float32)
    return X, Y


def dl_frames(data, proba, positions, horizons, label) -> pd.DataFrame:
    """Previsões da rede no mesmo formato das linhas de base (uma linha por candle e horizonte)."""
    rows = data.iloc[positions]
    parts = []
    for i, n in enumerate(horizons):
        has = rows[target_column(n)].notna().to_numpy()
        parts.append(prediction_frame(rows[has], proba[has, i], n, label))
    return pd.concat(parts, ignore_index=True)


def fit_models(cfg: DLConfig, seeds, X, Y, train_pos, purge) -> list[SequenceModel]:
    return [SequenceModel(DLConfig(cfg.arch, cfg.length, cfg.hidden, s)).fit(X, Y, train_pos, purge) for s in seeds]


# ---------------------------------------------------------------- etapa A
def run_select() -> None:
    s = get_settings()
    dl, horizons, purge = s["dl"], s["target"]["horizons"], s["validation"]["purge_candles"]
    check_mlflow(dl["experiment_name"])
    cache_dir().mkdir(parents=True, exist_ok=True)

    dev, _ = split_holdout(load_training_data())
    feats = model_features(dev)
    X, Y = arrays(dev, feats, horizons)
    folds = walk_forward_folds(dev["datetime"], s["validation"]["walk_forward_start"], purge)[-dl["selection_folds"]:]
    print(f"Seleção: {len(folds)} folds ({folds[0].test_month} -> {folds[-1].test_month}), "
          f"{len(configured_grid(dl['selection_seed']))} configurações")

    summary = []
    with mlflow.start_run(run_name=f"dl_selecao_{datetime.now():%Y%m%d-%H%M}"):
        mlflow.set_tags({"stage": "dl_selecao"})
        for cfg in configured_grid(dl["selection_seed"]):
            cache = cache_dir() / f"sel__{cfg.name}.pkl"
            if cache.exists():
                preds, epochs = pd.read_pickle(cache)
            else:
                parts, epochs = [], []
                for fold in tqdm(folds, desc=cfg.name):
                    m = SequenceModel(cfg).fit(X, Y, fold.train_idx, purge)
                    epochs.append(m.epochs_)
                    parts.append(dl_frames(dev, m.predict_proba(X, fold.test_idx), fold.test_idx, horizons,
                                           str(fold.test_month)))
                preds = pd.concat(parts, ignore_index=True)
                pd.to_pickle((preds, epochs), cache)
            metrics, coverage, calib = evaluate(preds, s)
            with mlflow.start_run(run_name=cfg.name, nested=True):
                mlflow.log_params(asdict(cfg) | {"epocas_media": float(np.mean(epochs))})
                mlflow.log_metrics(metrics)
                log_tables({"cobertura.csv": coverage, "calibracao.csv": calib})
            summary.append({"config": cfg.name, **asdict(cfg), "epocas_media": float(np.mean(epochs)), **metrics})
            print(f"  {cfg.name:16s} logloss média = {metrics['logloss_media']:.5f} | épocas média = {np.mean(epochs):.1f}")

        summary = pd.DataFrame(summary).sort_values("logloss_media").reset_index(drop=True)
        log_tables({"ranking.csv": summary})
        best = summary.iloc[0]
        mlflow.set_tags({"vencedor": best["config"]})
        (cache_dir() / "selection.json").write_text(json.dumps({"arch": best["arch"], "length": int(best["length"]),
                                              "hidden": int(best["hidden"])}, indent=2), encoding="utf-8")
    pd.set_option("display.width", 200)
    print("\n=== Ranking da seleção (log-loss média; menor é melhor) ===")
    print(summary[["config", "logloss_n1", "logloss_n2", "logloss_n3", "logloss_media", "auc_media", "epocas_media"]]
          .to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    print(f"\nVencedora: {best['config']}")


def selected_config() -> DLConfig:
    if not (cache_dir() / "selection.json").exists():
        raise SystemExit("Rode primeiro --stage select.")
    d = json.loads((cache_dir() / "selection.json").read_text(encoding="utf-8"))
    return DLConfig(d["arch"], d["length"], d["hidden"])


# ---------------------------------------------------------------- etapa B
def run_walk_forward() -> None:
    s = get_settings()
    dl, horizons, purge = s["dl"], s["target"]["horizons"], s["validation"]["purge_candles"]
    check_mlflow(dl["experiment_name"])
    cfg = selected_config()

    dev, _ = split_holdout(load_training_data())
    feats = model_features(dev)
    X, Y = arrays(dev, feats, horizons)
    folds = walk_forward_folds(dev["datetime"], s["validation"]["walk_forward_start"], purge)
    print(f"Walk-forward da rede {cfg.name}: {len(folds)} folds x {len(dl['final_seeds'])} sementes")

    per_seed = []
    for seed in dl["final_seeds"]:
        cache = cache_dir() / f"wf__{cfg.name}__s{seed}.pkl"
        if cache.exists():
            per_seed.append(pd.read_pickle(cache))
            continue
        parts = []
        for fold in tqdm(folds, desc=f"{cfg.name} semente {seed}"):
            m = SequenceModel(DLConfig(cfg.arch, cfg.length, cfg.hidden, seed)).fit(X, Y, fold.train_idx, purge)
            parts.append(dl_frames(dev, m.predict_proba(X, fold.test_idx), fold.test_idx, horizons, str(fold.test_month)))
        preds = pd.concat(parts, ignore_index=True)
        preds.to_pickle(cache)
        per_seed.append(preds)
    keys = ["datetime", "horizon"]
    dl_preds = per_seed[0].copy()
    dl_preds["p"] = np.mean([p.set_index(keys).loc[dl_preds.set_index(keys).index, "p"].to_numpy() for p in per_seed], axis=0)

    # Linhas de base nos mesmos folds (o cache da Fase 3 foi apagado)
    all_preds = {DL: dl_preds}
    (cache_dir() / "baselines").mkdir(parents=True, exist_ok=True)
    for combo in dl["baseline_rivals"]:
        cache = cache_dir() / "baselines" / f"{combo}.pkl"
        if not cache.exists():
            model_name, scheme_name = combo.split("__")
            scheme = scheme_from_name(scheme_name)
            parts = []
            for fold in tqdm(folds, desc=combo):
                train, test = dev.iloc[fold.train_idx], dev.iloc[fold.test_idx]
                for n in horizons:
                    _, te, p = fit_predict(model_name, scheme, train, test, n, feats, fold.test_start)
                    parts.append(prediction_frame(te, p, n, str(fold.test_month)))
            pd.concat(parts, ignore_index=True).to_pickle(cache)
        all_preds[combo] = pd.read_pickle(cache)

    sig = significance(all_preds, DL, dl["baseline_rivals"], s)
    wf_pass = bool(sig["significativo"].all())
    results = {name: evaluate(p, s) for name, p in all_preds.items()}
    thresholds = {}
    for n, g in dl_preds.groupby("horizon"):
        conf = np.abs(g["p"].to_numpy() - 0.5)
        thresholds[str(n)] = {str(b): float(np.quantile(conf, 1 - b)) for b in s["report"]["coverage_bands"]}

    with mlflow.start_run(run_name=f"dl_walk_forward_{cfg.name}") as run:
        mlflow.set_tags({"stage": "dl_walk_forward", "config": cfg.name, "vence_linhas_de_base": str(wf_pass)})
        mlflow.log_params(asdict(cfg) | {"sementes": str(dl["final_seeds"]), "n_folds": len(folds)})
        for name, (metrics, _, _) in results.items():
            mlflow.log_metrics({f"{name}.{k}": v for k, v in metrics.items()})
        _, cov, calib = results[DL]
        mlflow.log_figure(calibration_plot(calib, f"Walk-forward: rede {cfg.name}"), "calibracao_rede.png")
        log_tables({"significancia.csv": sig, "cobertura_rede.csv": cov})
    (cache_dir() / "walk_forward.json").write_text(json.dumps({"config": asdict(cfg), "thresholds": thresholds, "wf_pass": wf_pass,
                                   "run_id": run.info.run_id}, indent=2), encoding="utf-8")

    pd.set_option("display.width", 200)
    print("\n=== Walk-forward completo (63 folds) ===")
    print(pd.DataFrame({n: r[0] for n, r in results.items()}).T[["logloss_n1", "logloss_n2", "logloss_n3", "logloss_media", "auc_media"]]
          .to_string(float_format=lambda v: f"{v:.5f}"))
    print("\n=== Significância (rede - rival; negativo = rede melhor) ===")
    print(sig.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    print("\n=== Cobertura da rede ===")
    print(cov.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nRede vence todas as linhas de base no walk-forward: {wf_pass}")


# ---------------------------------------------------------------- holdout
def run_holdout(force: bool) -> None:
    s = get_settings()
    dl, horizons, purge = s["dl"], s["target"]["horizons"], s["validation"]["purge_candles"]
    check_mlflow(dl["experiment_name"])
    if not (cache_dir() / "walk_forward.json").exists():
        raise SystemExit("Rode primeiro --stage walk-forward.")
    wf = json.loads((cache_dir() / "walk_forward.json").read_text(encoding="utf-8"))
    cfg = DLConfig(**{k: wf["config"][k] for k in ("arch", "length", "hidden")})

    exp = mlflow.get_experiment_by_name(dl["experiment_name"])
    if len(mlflow.search_runs([exp.experiment_id], filter_string="tags.stage = 'dl_holdout'")) and not force:
        raise SystemExit("O holdout da rede já foi avaliado; use --force-holdout só se tiver certeza.")

    data = until_holdout_end(load_training_data(), s)
    dev, hold = split_holdout(data)
    feats = model_features(dev)
    X, Y = arrays(data, feats, horizons)
    train_pos = np.arange(len(dev))
    hold_pos = np.arange(len(data) - len(hold), len(data))
    ref = pd.Timestamp(s["validation"]["holdout_start"])
    print(f"Holdout: {len(hold)} linhas | rede {cfg.name} x {len(dl['final_seeds'])} sementes")

    models = fit_models(cfg, dl["final_seeds"], X, Y, train_pos, purge)
    preds = {DL: dl_frames(data, ensemble_proba(models, X, hold_pos), hold_pos, horizons, "holdout")}
    for combo in dl["baseline_rivals"]:
        model_name, scheme_name = combo.split("__")
        parts = [prediction_frame(*fit_predict(model_name, scheme_from_name(scheme_name), dev, hold, n, feats, ref)[1:], n, "holdout")
                 for n in horizons]
        preds[combo] = pd.concat(parts, ignore_index=True)

    sig = significance(preds, DL, dl["baseline_rivals"], s)
    hold_pass = bool(sig["significativo"].all())
    approved = wf["wf_pass"] and hold_pass
    results = {name: evaluate(p, s) for name, p in preds.items()}

    with mlflow.start_run(run_name=f"dl_holdout_{cfg.name}") as run:
        mlflow.set_tags({"stage": "dl_holdout", "config": cfg.name, "walk_forward_run_id": wf["run_id"],
                         "vence_todas_linhas_de_base": str(approved), "registrado": str(approved)})
        for name, (metrics, _, _) in results.items():
            mlflow.log_metrics({f"{name}.{k}": v for k, v in metrics.items()})
        _, cov, calib = results[DL]
        mlflow.log_figure(calibration_plot(calib, f"Holdout: rede {cfg.name}"), "calibracao_holdout.png")
        log_tables({"significancia.csv": sig, "cobertura.csv": cov})

        version = None
        if approved:   # só registra (e gasta armazenamento) se vencer tudo
            final = fit_models(cfg, dl["final_seeds"], X, Y, np.arange(len(data)), purge)
            thresholds = {int(n): {float(b): t for b, t in d.items()} for n, d in wf["thresholds"].items()}
            py = SequenceDirectionModel(final, feats, horizons, thresholds)
            example = data[feats].tail(cfg.length + 2)
            info = mlflow.pyfunc.log_model(name="model", python_model=py, input_example=example,
                                           signature=infer_signature(example, py.predict(None, example)),
                                           registered_model_name=s["mlflow"]["registered_model_name"])
            client, name = MlflowClient(), s["mlflow"]["registered_model_name"]
            version = info.registered_model_version
            client.set_registered_model_alias(name, s["mlflow"]["challenger_alias"], version)
            for k, v in {"vence_todas_linhas_de_base": "True", "treinado_ate": str(data["datetime"].max()),
                         "tipo": f"rede {cfg.name}"}.items():
                client.set_model_version_tag(name, version, k, v)

    pd.set_option("display.width", 200)
    print("\n=== Holdout: métricas ===")
    print(pd.DataFrame({n: r[0] for n, r in results.items()}).T[["logloss_n1", "logloss_n2", "logloss_n3", "logloss_media", "auc_media"]]
          .to_string(float_format=lambda v: f"{v:.5f}"))
    print("\n=== Holdout: significância (rede - rival; negativo = rede melhor) ===")
    print(sig.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    print("\n=== Holdout: cobertura da rede ===")
    print(cov.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nWalk-forward: {wf['wf_pass']} | Holdout: {hold_pass} | Registrada como challenger: "
          f"{'v' + str(version) if version else 'não'} | run {run.info.run_id}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["select", "walk-forward", "holdout"], required=True)
    parser.add_argument("--force-holdout", action="store_true")
    add_instrument_argument(parser)
    args = parser.parse_args()
    set_instrument(args.instrumento)
    {"select": run_select, "walk-forward": run_walk_forward}.get(args.stage, lambda: run_holdout(args.force_holdout))()


if __name__ == "__main__":
    main()
