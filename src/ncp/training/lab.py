"""Laboratório de features e de alvos (scripts\\lab.bat; MLflow rodando).

Compara grupos opcionais de features (ncp.features.build.GROUP_PREFIXES) com o CONTROLE (conjunto
base, as features do champion), com a mesma receita e as mesmas linhas, nos últimos `lab.folds`
folds ANTES do holdout (o holdout fica intocado). Também roda as linhas de base ingênuas e compara
o controle com elas. Cada experimento vira uma run no experimento MLflow `lab.experiment_name`.

Alvo (`--alvo`, padrão `direcao` = o do champion): os outros vêm de [targets.<nome>] do settings.toml
(ver ncp.features.target), com receita e linhas de base próprias (`recipe`, `baseline_rivals`; padrão:
as de [lab]). A purga cresce com o maior horizonte do alvo. Perda: log-loss (binário/classes) ou
pinball (quantis).

Funil: um grupo só segue (walk-forward completo -> holdout -> dados ao vivo) se vencer o controle
com significância em todas as saídas do alvo; um alvo novo, se o controle vencer as linhas de base.
Também é calculado o critério da média (aprovado em 2026-10-24 para o formato do candle): perda MÉDIA das
saídas significativamente menor que a do controle, com correção de Holm entre os experimentos da rodada, e
nenhuma saída significativamente pior (tag `vence_controle_media`).
Receitas (`--receitas`, 2026-12-14): outros modelos com o conjunto base, comparados com o controle e, pelo mesmo critério
da média, com CADA linha de base (`beats_rivals_mean`; tag `vence_linhas_de_base_media`).
Testar muitas variantes nos mesmos folds aumenta a chance de uma "vencer" por sorte; as etapas
seguintes existem para filtrar isso.

Uso: python -m ncp.training.lab --experimentos medias diario medias+diario
     python -m ncp.training.lab --alvo <nome>               (só o controle x linhas de base)
     python -m ncp.training.lab --alvo <nome> --folds todos  (walk-forward completo, desde
                                                              validation.walk_forward_start)
     python -m ncp.training.lab --alvo <nome> --folds todos --calibracao 6 12
         (alvos com quantis: controle calibrado com janelas de 6 e 12 meses — ncp.training.calibration;
          tudo fica restrito aos meses em que todas as janelas têm histórico)
     python -m ncp.training.lab --alvo <nome> --folds todos --calibracao 6 --experimentos barras diario
         (com grupos, UMA janela: controle e grupos são calibrados com ela e comparados calibrados, como o
          modelo em produção; as linhas de base ingênuas ficam sem calibração)
     python -m ncp.training.lab --alvo <nome> --folds todos --calibracao 12 --receitas media_3_prazos__sem_peso
Cache das previsões em data/lab_cache/ (chave = dados + features + receita + folds + alvo; muda
sozinha quando o código das features ou do alvo muda).
"""
import argparse
import hashlib
from datetime import datetime
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from tqdm import tqdm

from ncp.config import PROJECT_ROOT, add_instrument_argument, get_settings, instrument_path, set_instrument
from ncp.features.build import GROUP_PREFIXES
from ncp.features.target import output_label, target_column, target_spec
from ncp.training.calibration import rolling_calibration
from ncp.training.dataset import load_training_data, model_features, purge_candles, split_holdout
from ncp.training.retrain import parse_recipe
from ncp.training.metrics import holm
from ncp.training.run_baselines import (check_mlflow, evaluate, fit_predict, log_tables, mean_significance,
                                        prediction_frame, significance)
from ncp.training.splits import walk_forward_folds

CACHE_DIR = PROJECT_ROOT / "data" / "lab_cache"   # instrumento padrão (os outros: ncp.config.instrument_path)
CONTROL = "controle"


def experiment_groups(name: str) -> list[str]:
    groups = [] if name == CONTROL else name.split("+")
    unknown = [g for g in groups if g not in GROUP_PREFIXES]
    if unknown:
        raise SystemExit(f"Grupos desconhecidos: {unknown} (válidos: {list(GROUP_PREFIXES)})")
    return groups


def group_of(column: str) -> str:
    return next((g for g, prefix in GROUP_PREFIXES.items() if column.startswith(prefix)), "base")


def experiment_features(data: pd.DataFrame, groups: list[str]) -> list[str]:
    return [c for c in model_features(data) if group_of(c) in ["base"] + groups]


def cache_dir() -> Path:
    return instrument_path(CACHE_DIR)


def recipe_tag(recipe: str, target) -> str:
    """Parâmetros próprios dos modelos que os têm no settings.toml ("" nos outros: caches antigos valem)."""
    model = recipe.split("__")[0]
    if model == "media_3_prazos":
        return f"|{target.mean_windows}"
    if model == "correcao_media":
        return f"|{sorted(get_settings()['models'][model].items())}"
    return ""


def cache_key(recipe: str, data: pd.DataFrame, feats: list[str], folds, horizons, target=None) -> str:
    """`horizons`: saídas do alvo; `target` None = alvo do champion (mesma chave de antes da Etapa 0)."""
    cols = ["datetime"] + feats + [target_column(n) for n in horizons]
    tag = ("" if target is None else target.cache_tag()) + recipe_tag(recipe, target)
    h = hashlib.sha1()
    h.update(f"{recipe}|{feats}|{[str(f.test_month) for f in folds]}{tag}".encode())
    h.update(pd.util.hash_pandas_object(data[cols], index=False).to_numpy().tobytes())
    return h.hexdigest()[:16]


def importances_of(model, feats) -> np.ndarray | None:
    imp = getattr(model, "feature_importances_", None)
    if imp is None:
        imp = getattr(getattr(model, "estimator", None), "feature_importances_", None)
    if imp is None:
        return None
    imp = np.asarray(imp, dtype=float)
    return imp / imp.sum() if imp.sum() > 0 else imp


def run_recipe(recipe: str, data: pd.DataFrame, folds, feats, horizons,
               target=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(previsões, importância média por feature). Receitas de árvore ou ingênuas (não a rede)."""
    kind, spec = parse_recipe(recipe)
    if kind != "arvore":
        raise SystemExit("O laboratório usa receitas de árvore/ingênuas (a rede não aceita features vazias).")
    key = cache_key(recipe, data, feats, folds, horizons, target)
    cache = cache_dir() / f"{recipe}__{key}.pkl"
    if cache.exists():
        return pd.read_pickle(cache)

    model_name, scheme = spec
    parts, imps = [], []
    for fold in tqdm(folds, desc=f"{recipe} ({len(feats)} features)"):
        train, test = data.iloc[fold.train_idx], data.iloc[fold.test_idx]
        for n in horizons:
            model, te, p = fit_predict(model_name, scheme, train, test, n, feats, fold.test_start, target)
            parts.append(prediction_frame(te, p, n, str(fold.test_month), target))
            imp = importances_of(model, feats)
            if imp is not None:
                imps.append(imp)
    importance = pd.DataFrame({"feature": feats, "grupo": [group_of(c) for c in feats],
                               "importancia": np.mean(imps, axis=0) if imps else np.nan})
    out = (pd.concat(parts, ignore_index=True), importance.sort_values("importancia", ascending=False))
    cache.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(out, cache)
    return out


def significantly_worse(vs_control: pd.DataFrame, alpha: float) -> list[str]:
    """Saídas em que o experimento ficou significativamente PIOR que o controle (diferença > 0 e p > 1 - alpha)."""
    worse = vs_control[(vs_control["diff_media"] > 0) & (vs_control["p_valor"] > 1 - alpha)]
    return [str(h) for h in worse["horizonte"]]


def beats_rivals_mean(means: pd.DataFrame, worse: dict[str, list[str]], alpha: float) -> pd.DataFrame:
    """Critério da média contra as linhas de base. `means`: mean_significance de cada receita (coluna `vencedor`) x cada
    linha de base. Aprova a receita com perda média menor que a de TODAS (vale o pior p-valor, com Holm entre as
    receitas) e sem nenhuma saída significativamente pior que alguma delas (`worse`)."""
    t = means.groupby("vencedor", sort=False).agg(pior_diferenca=("diff_media", "max"), pior_p=("p_valor", "max")).reset_index()
    t["holm_rejeita"] = holm(t["pior_p"], alpha)
    t["saidas_piores"] = [",".join(dict.fromkeys(worse[n])) for n in t["vencedor"]]
    t["vence_linhas_de_base_media"] = t["holm_rejeita"] & (t["pior_diferenca"] < 0) & (t["saidas_piores"] == "")
    return t.rename(columns={"vencedor": "experimento"})


def significance_table(preds: dict, name: str, rivals: list[str], settings, target=None) -> pd.DataFrame:
    sig = significance(preds, name, rivals, settings, target)
    return sig[["rival", "horizonte", "diff_media", "ic95_inf", "ic95_sup", "p_valor", "significativo"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Laboratório: grupos de features x controle, por alvo.")
    parser.add_argument("--experimentos", nargs="+", default=[CONTROL],
                        help="grupos ou combinações com '+', ex.: medias diario medias+diario "
                             f"('{CONTROL}' registra o controle x linhas de base; padrão: só o controle)")
    parser.add_argument("--alvo", default="direcao", help="alvo de [targets.<nome>] (padrão: direcao, o do champion)")
    parser.add_argument("--folds", default=None,
                        help="quantos folds finais antes do holdout (padrão: lab.folds) ou 'todos' (walk-forward completo)")
    parser.add_argument("--calibracao", nargs="+", type=int, default=[],
                        help="alvos com quantis: janelas (meses) da calibração conformal do controle, ex.: 6 12 "
                             "(com grupos, uma janela só, aplicada ao controle e aos grupos)")
    parser.add_argument("--receitas", nargs="+", default=[],
                        help="outros modelos com o conjunto base, ex.: media_3_prazos__sem_peso correcao_media__sem_peso")
    add_instrument_argument(parser)
    args = parser.parse_args()
    set_instrument(args.instrumento)

    s = get_settings()
    lab = s["lab"]
    try:
        target = target_spec(args.alvo)
    except ValueError as e:
        raise SystemExit(str(e))
    experiments = {name: experiment_groups(name) for name in args.experimentos} | {r: [] for r in args.receitas}
    all_groups = sorted({g for gs in experiments.values() for g in gs}, key=list(GROUP_PREFIXES).index)
    check_mlflow(lab["experiment_name"])

    purge = purge_candles(target)
    dev, _ = split_holdout(load_training_data(groups=all_groups, target=target), purge)
    outputs = target.outputs
    folds = walk_forward_folds(dev["datetime"], s["validation"]["walk_forward_start"], purge)
    if args.folds != "todos":
        folds = folds[-(int(args.folds) if args.folds else lab["folds"]):]
    recipe = target.recipe or lab["recipe"]
    rivals = [r for r in (target.baseline_rivals or lab["baseline_rivals"]) if r != recipe]
    base_feats = experiment_features(dev, [])
    loss = target.loss_name
    print(f"Laboratório: alvo {target.name} ({target.kind}, saídas {outputs}, purga {purge}) | receita {recipe} | "
          f"{len(folds)} folds ({folds[0].test_month} -> {folds[-1].test_month}, antes do holdout "
          f"{s['validation']['holdout_start']}) | controle = {len(base_feats)} features")

    preds, importance = {}, {}
    preds[CONTROL], importance[CONTROL] = run_recipe(recipe, dev, folds, base_feats, outputs, target)
    for r in rivals:
        preds[r], _ = run_recipe(r, dev, folds, base_feats, outputs, target)

    calibrated, shifts, calibrate_all = {}, {}, None
    if args.calibracao:
        if target.kind != "quantis":
            raise SystemExit("--calibracao só vale para alvos com quantis.")
        if any(experiments.values()) or args.receitas:
            if len(args.calibracao) != 1:
                raise SystemExit("Com grupos ou receitas, --calibracao aceita UMA janela (controle e os outros calibrados com ela).")
            calibrate_all = args.calibracao[0]
            preds[CONTROL], shifts[CONTROL] = rolling_calibration(preds[CONTROL], target, calibrate_all, purge)
            start = preds[CONTROL]["datetime"].min().to_period("M").start_time
        else:
            for k in args.calibracao:
                calibrated[f"{CONTROL}_calibrado_{k}m"], shifts[f"{CONTROL}_calibrado_{k}m"] = \
                    rolling_calibration(preds[CONTROL], target, k, purge)
            start = max(p["datetime"].min().to_period("M") for p in calibrated.values()).start_time
        preds = {n: p[p["datetime"] >= start].reset_index(drop=True) for n, p in (preds | calibrated).items()}
        which = (f"controle, grupos e receitas calibrados com {calibrate_all} meses" if calibrate_all
                 else f"janelas de {args.calibracao} meses")
        print(f"Calibração conformal ({which}): TODOS os modelos avaliados só de "
              f"{start:%Y-%m} a {folds[-1].test_month} (meses com histórico para a calibração)")
    first_month = str(preds[CONTROL]["datetime"].min().to_period("M"))

    results = {name: evaluate(p, s, target)[0] for name, p in preds.items()}
    control_vs_rivals = significance_table(preds, CONTROL, rivals, s, target)
    summary, sig_all, means, run_ids, vs_rivals_means, worse_than_rivals = [], [], [], {}, [], {}
    for name, groups in list(experiments.items()) + [(n, []) for n in calibrated]:
        if name == CONTROL:
            feats, vs_control = base_feats, None
            metrics, cov, _ = evaluate(preds[CONTROL], s, target)
            vs_rivals = control_vs_rivals
        elif name in calibrated:
            feats, metrics, cov = base_feats, results[name], pd.DataFrame()
            vs_control = significance_table(preds, name, [CONTROL], s, target)
            vs_rivals = significance_table(preds, name, rivals, s, target)
        else:
            feats = experiment_features(dev, groups)
            preds[name], importance[name] = run_recipe(name if name in args.receitas else recipe, dev, folds, feats,
                                                       outputs, target)
            if calibrate_all:
                preds[name], shifts[name] = rolling_calibration(preds[name], target, calibrate_all, purge)
            metrics, cov, _ = evaluate(preds[name], s, target)
            results[name] = metrics
            vs_control = significance_table(preds, name, [CONTROL], s, target)
            vs_rivals = significance_table(preds, name, rivals, s, target)
        beats_control = bool(vs_control["significativo"].all()) if vs_control is not None else None
        beats_rivals = bool(vs_rivals["significativo"].all()) if len(vs_rivals) else False
        imp = importance.get(name, importance[CONTROL])
        by_group = imp.groupby("grupo")["importancia"].sum().sort_values(ascending=False).reset_index()

        run_name = f"lab_{name}" if target.cache_tag() == "" else f"lab_{target.name}_{name}"
        run_name += "_walk_forward_completo" if args.folds == "todos" else ""
        run_name += f"_calibrado_{calibrate_all}m" if calibrate_all else ""
        vs_control_mean = mean_significance(preds, name, [CONTROL], s, target) if vs_control is not None else None
        if name in args.receitas:
            vs_rivals_means.append(mean_significance(preds, name, rivals, s, target))
            worse_than_rivals[name] = significantly_worse(vs_rivals, s["report"]["significance_level"])
        if name != CONTROL and name not in calibrated:
            # Não são mais lidas: as previsões de todos os experimentos juntas podem não caber na memória no
            # walk-forward completo em tempos gráficos curtos (ex.: BTCUSD M5, 6 experimentos x 51 folds)
            del preds[name]
        with mlflow.start_run(run_name=f"{run_name}_{datetime.now():%Y%m%d-%H%M}") as run:
            run_ids[name] = run.info.run_id
            mlflow.set_tags({"stage": "laboratorio", "alvo": target.name, "grupos": "+".join(groups),
                             "receita": name if name in args.receitas else recipe,
                             "vence_controle": str(beats_control), "vence_linhas_de_base": str(beats_rivals)})
            mlflow.log_params({"n_features": len(feats), "n_features_controle": len(base_feats),
                               "n_folds": len(folds), "primeiro_mes_teste": str(folds[0].test_month),
                               "ultimo_mes_teste": str(folds[-1].test_month), "purga": purge,
                               "saidas": str(outputs), "primeiro_mes_avaliado": first_month})
            if name in calibrated or calibrate_all:
                mlflow.set_tag("calibracao", f"{calibrate_all}m" if calibrate_all else name.rsplit("_", 1)[1])
            mlflow.log_metrics(metrics)
            for other in ([CONTROL] if name != CONTROL else []) + rivals:
                mlflow.log_metrics({f"{other}.{k}": v for k, v in results[other].items()})
            tables = {"significancia_linhas_de_base.csv": vs_rivals, "importancia_features.csv": imp,
                      "importancia_grupos.csv": by_group, "cobertura.csv": cov}
            if vs_control is not None:
                tables["significancia_controle.csv"] = pd.concat([vs_control, vs_control_mean[vs_control.columns]])
            if name in shifts:
                tables["deslocamentos_calibracao.csv"] = shifts[name]
            log_tables({k: v for k, v in tables.items() if len(v)})

        summary.append({"experimento": name, "n_features": len(feats), "vence_controle": beats_control,
                        "vence_linhas_de_base": beats_rivals})
        if vs_control is not None:
            sig_all.append(vs_control.assign(experimento=name))
            worse = significantly_worse(vs_control, s["report"]["significance_level"])
            means.append(vs_control_mean.iloc[0][["diff_media", "ic95_inf", "ic95_sup", "p_valor"]].to_dict()
                         | {"experimento": name, "saidas_piores": ",".join(worse)})
        print(f"\n--- {name}: importância por grupo (média dos modelos; soma 1) ---")
        print(by_group.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(f"--- {name}: 15 features mais usadas ---")
        print(imp.head(15).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    pd.set_option("display.width", 200)
    support = "mae_mediana_media" if target.kind == "quantis" else "auc_media"
    cols = [f"{loss}_{output_label(k)}" for k in outputs] + [f"{loss}_media"]
    table = pd.DataFrame(results).T
    table = table[cols + ([support] if support in table else [])]
    print(f"\n=== Laboratório: métricas ({loss} menor é melhor) ===")
    print(table.to_string(float_format=lambda v: f"{v:.5f}"))
    if target.kind == "quantis":
        calib = pd.DataFrame(results).T.filter(regex=r"^(abaixo_q|dentro_faixa).*_n\d+$")
        print("\n=== Calibração dos quantis: fração do alvo abaixo de cada quantil previsto (ideal = q) "
              "e dentro da faixa (ideal = último q - primeiro q) ===")
        print(calib.T.to_string(float_format=lambda v: f"{v:.3f}"))
        for name, sh in shifts.items():
            print(f"\n--- {name}: deslocamento médio c_q por saída (em larguras da faixa; + sobe o quantil) ---")
            print(sh.drop(columns="mes").groupby("saida", sort=False).mean().to_string(float_format=lambda v: f"{v:+.3f}"))
    print("\n=== Controle - linhas de base (negativo = controle melhor; IC 95% por bootstrap de blocos) ===")
    print(control_vs_rivals.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    if sig_all:
        print("\n=== Experimento - controle (negativo = grupo ajudou; IC 95% por bootstrap de blocos) ===")
        print(pd.concat(sig_all)[["experimento", "horizonte", "diff_media", "ic95_inf", "ic95_sup", "p_valor",
                                  "significativo"]].to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    if means:
        mt = pd.DataFrame(means)
        mt["holm_rejeita"] = holm(mt["p_valor"], s["report"]["significance_level"])
        mt["vence_controle_media"] = mt["holm_rejeita"] & (mt["diff_media"] < 0) & (mt["saidas_piores"] == "")
        client = mlflow.MlflowClient()
        for row in mt.itertuples():
            client.set_tag(run_ids[row.experimento], "vence_controle_media", str(bool(row.vence_controle_media)))
        print(f"\n=== Experimento - controle: perda MÉDIA das saídas (Holm entre {len(mt)} experimentos; "
              "aprova = Holm rejeita, diferença < 0 e nenhuma saída significativamente pior) ===")
        print(mt[["experimento", "diff_media", "ic95_inf", "ic95_sup", "p_valor", "holm_rejeita", "saidas_piores",
                  "vence_controle_media"]].to_string(index=False, float_format=lambda v: f"{v:.5f}"))
        summary = [d | {"vence_controle_media": bool(mt.loc[mt["experimento"] == d["experimento"],
                                                            "vence_controle_media"].iloc[0])}
                   if d["experimento"] in set(mt["experimento"]) else d for d in summary]
    if vs_rivals_means:
        vm = pd.concat(vs_rivals_means)
        approved = beats_rivals_mean(vm, worse_than_rivals, s["report"]["significance_level"])
        client = mlflow.MlflowClient()
        for row in approved.itertuples():
            client.set_tag(run_ids[row.experimento], "vence_linhas_de_base_media", str(bool(row.vence_linhas_de_base_media)))
        print("\n=== Receita - linhas de base: perda MÉDIA das saídas (negativo = receita melhor) ===")
        print(vm[["vencedor", "rival", "diff_media", "ic95_inf", "ic95_sup", "p_valor"]]
              .to_string(index=False, float_format=lambda v: f"{v:.5f}"))
        print(approved.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    print("\n=== Resumo ===")
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
