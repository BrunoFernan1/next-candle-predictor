"""Laboratório de features (scripts\\lab.bat; MLflow rodando).

Compara grupos opcionais de features (ncp.features.build.GROUP_PREFIXES) com o CONTROLE (conjunto
base, as features do champion), com a mesma receita (`lab.recipe`) e as mesmas linhas, nos últimos
`lab.folds` folds ANTES do holdout (o holdout fica intocado). Também roda as linhas de base ingênuas.
Cada experimento vira uma run no experimento MLflow `lab.experiment_name`.

Funil: um grupo só segue (walk-forward completo -> holdout -> dados ao vivo) se vencer o controle
com significância nos 3 horizontes. Testar muitos grupos nos mesmos folds aumenta a chance de um
"vencer" por sorte; as etapas seguintes existem para filtrar isso.

Uso: python -m ncp.training.lab --experimentos medias diario medias+diario
Cache das previsões em data/lab_cache/ (chave = dados + features + receita + folds; muda sozinha
quando o código das features muda).
"""
import argparse
import hashlib
from datetime import datetime

import mlflow
import numpy as np
import pandas as pd
from tqdm import tqdm

from ncp.config import PROJECT_ROOT, get_settings
from ncp.features.build import GROUP_PREFIXES
from ncp.features.target import target_column
from ncp.training.dataset import load_training_data, model_features, split_holdout
from ncp.training.retrain import parse_recipe
from ncp.training.run_baselines import (check_mlflow, evaluate, fit_predict, log_tables, prediction_frame,
                                        significance)
from ncp.training.splits import walk_forward_folds

CACHE_DIR = PROJECT_ROOT / "data" / "lab_cache"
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


def cache_key(recipe: str, data: pd.DataFrame, feats: list[str], folds, horizons) -> str:
    cols = ["datetime"] + feats + [target_column(n) for n in horizons]
    h = hashlib.sha1()
    h.update(f"{recipe}|{feats}|{[str(f.test_month) for f in folds]}".encode())
    h.update(pd.util.hash_pandas_object(data[cols], index=False).to_numpy().tobytes())
    return h.hexdigest()[:16]


def importances_of(model, feats) -> np.ndarray | None:
    est = getattr(model, "estimator", None)
    imp = getattr(est, "feature_importances_", None)
    if imp is None:
        return None
    imp = np.asarray(imp, dtype=float)
    return imp / imp.sum() if imp.sum() > 0 else imp


def run_recipe(recipe: str, data: pd.DataFrame, folds, feats, horizons) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(previsões, importância média por feature). Receitas de árvore ou ingênuas (não a rede)."""
    kind, spec = parse_recipe(recipe)
    if kind != "arvore":
        raise SystemExit("O laboratório usa receitas de árvore/ingênuas (a rede não aceita features vazias).")
    key = cache_key(recipe, data, feats, folds, horizons)
    cache = CACHE_DIR / f"{recipe}__{key}.pkl"
    if cache.exists():
        return pd.read_pickle(cache)

    model_name, scheme = spec
    parts, imps = [], []
    for fold in tqdm(folds, desc=f"{recipe} ({len(feats)} features)"):
        train, test = data.iloc[fold.train_idx], data.iloc[fold.test_idx]
        for n in horizons:
            model, te, p = fit_predict(model_name, scheme, train, test, n, feats, fold.test_start)
            parts.append(prediction_frame(te, p, n, str(fold.test_month)))
            imp = importances_of(model, feats)
            if imp is not None:
                imps.append(imp)
    importance = pd.DataFrame({"feature": feats, "grupo": [group_of(c) for c in feats],
                               "importancia": np.mean(imps, axis=0) if imps else np.nan})
    out = (pd.concat(parts, ignore_index=True), importance.sort_values("importancia", ascending=False))
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(out, cache)
    return out


def significance_table(preds: dict, name: str, rivals: list[str], settings) -> pd.DataFrame:
    sig = significance(preds, name, rivals, settings)
    return sig[["rival", "horizonte", "diff_media", "ic95_inf", "ic95_sup", "p_valor", "significativo"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Laboratório: grupos de features x controle.")
    parser.add_argument("--experimentos", nargs="+", required=True,
                        help="grupos ou combinações com '+', ex.: medias diario medias+diario")
    args = parser.parse_args()

    s = get_settings()
    lab = s["lab"]
    experiments = {name: experiment_groups(name) for name in args.experimentos}
    all_groups = sorted({g for gs in experiments.values() for g in gs}, key=list(GROUP_PREFIXES).index)
    check_mlflow(lab["experiment_name"])

    dev, _ = split_holdout(load_training_data(groups=all_groups))
    horizons, purge = s["target"]["horizons"], s["validation"]["purge_candles"]
    folds = walk_forward_folds(dev["datetime"], s["validation"]["walk_forward_start"], purge)[-lab["folds"]:]
    recipe = lab["recipe"]
    base_feats = experiment_features(dev, [])
    print(f"Laboratório: receita {recipe} | {len(folds)} folds ({folds[0].test_month} -> {folds[-1].test_month}, "
          f"antes do holdout {s['validation']['holdout_start']}) | controle = {len(base_feats)} features")

    preds, importance = {}, {}
    preds[CONTROL], importance[CONTROL] = run_recipe(recipe, dev, folds, base_feats, horizons)
    rivals = [r for r in lab["baseline_rivals"] if r != recipe]
    for r in rivals:
        preds[r], _ = run_recipe(r, dev, folds, base_feats, horizons)

    results = {name: evaluate(p, s)[0] for name, p in preds.items()}
    summary, sig_all = [], []
    for name, groups in experiments.items():
        if name == CONTROL:
            continue
        feats = experiment_features(dev, groups)
        preds[name], importance[name] = run_recipe(recipe, dev, folds, feats, horizons)
        metrics, cov, _ = evaluate(preds[name], s)
        results[name] = metrics
        vs_control = significance_table(preds, name, [CONTROL], s)
        vs_rivals = significance_table(preds, name, rivals, s)
        beats_control = bool(vs_control["significativo"].all())
        beats_rivals = bool(vs_rivals["significativo"].all())
        imp = importance[name]
        by_group = imp.groupby("grupo")["importancia"].sum().sort_values(ascending=False).reset_index()

        with mlflow.start_run(run_name=f"lab_{name}_{datetime.now():%Y%m%d-%H%M}"):
            mlflow.set_tags({"stage": "laboratorio", "grupos": "+".join(groups), "receita": recipe,
                             "vence_controle": str(beats_control), "vence_linhas_de_base": str(beats_rivals)})
            mlflow.log_params({"n_features": len(feats), "n_features_controle": len(base_feats),
                               "n_folds": len(folds), "primeiro_mes_teste": str(folds[0].test_month),
                               "ultimo_mes_teste": str(folds[-1].test_month)})
            mlflow.log_metrics(metrics)
            for other in [CONTROL] + rivals:
                mlflow.log_metrics({f"{other}.{k}": v for k, v in results[other].items()})
            log_tables({"significancia_controle.csv": vs_control, "significancia_linhas_de_base.csv": vs_rivals,
                        "importancia_features.csv": imp, "importancia_grupos.csv": by_group, "cobertura.csv": cov})

        summary.append({"experimento": name, "n_features": len(feats), "vence_controle": beats_control,
                        "vence_linhas_de_base": beats_rivals})
        sig_all.append(vs_control.assign(experimento=name))
        print(f"\n--- {name}: importância por grupo (média das árvores; soma 1) ---")
        print(by_group.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(f"--- {name}: 15 features mais usadas ---")
        print(imp.head(15).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    pd.set_option("display.width", 200)
    table = pd.DataFrame(results).T[["logloss_n1", "logloss_n2", "logloss_n3", "logloss_media", "auc_media"]]
    print("\n=== Laboratório: métricas (log-loss menor é melhor) ===")
    print(table.to_string(float_format=lambda v: f"{v:.5f}"))
    if sig_all:
        print("\n=== Experimento - controle (negativo = grupo ajudou; IC 95% por bootstrap de semanas) ===")
        print(pd.concat(sig_all)[["experimento", "horizonte", "diff_media", "ic95_inf", "ic95_sup", "p_valor",
                                  "significativo"]].to_string(index=False, float_format=lambda v: f"{v:.5f}"))
        print("\n=== Resumo ===")
        print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
