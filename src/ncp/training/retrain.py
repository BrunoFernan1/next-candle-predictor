"""Retreino mensal (scripts\\retrain.bat; MT5 aberto e MLflow rodando).

1. Atualiza a bronze (incremental, somente leitura no MT5).
2. Lê a receita do champion (modelo + peso, ou a configuração da rede).
3. Mini walk-forward: últimos `retrain.folds` meses COMPLETOS, receita x linhas de base ingênuas,
   registrado no experimento `retrain.experiment_name`. Serve de checagem do mês e dá os limiares
   das faixas de cobertura da nova versão. Não escolhe modelo (a receita é fixa).
4. Treina a receita com todos os dados e registra como `challenger`. Promoção continua MANUAL.
5. Simula a limpeza de modelos (nada é apagado).

Desde a etapa 7c também retreina o champion do formato do candle (ncp.training.target_retrain), na mesma
rodada e com a mesma bronze atualizada; cada modelo é avaliado e registrado separadamente, e erro em um não
impede o outro. Cada modelo só retreina se houver mês completo novo desde o seu `treinado_ate` (--force ignora).
"""
import traceback
import argparse
from datetime import datetime

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from tqdm import tqdm

from ncp.config import add_instrument_argument, get_settings, set_instrument
from ncp.training.dataset import load_training_data, model_features
from ncp.training.dl_model import DLConfig, ensemble_proba
from ncp.training.pyfunc_model import DirectionModel, SequenceDirectionModel
from ncp.training.registry import (DL_PREFIX, RECIPE_TAG, REF_ORIGIN_TAG, REF_PREFIX_TAG, REF_RUN_TAG,
                                   cleanup_report, recipe_of)
from ncp.training.run_baselines import (calibration_plot, check_mlflow, evaluate, fit_model, fit_predict,
                                        log_tables, prediction_frame, scheme_from_name, significance)
from ncp.training.run_dl import arrays, dl_frames, fit_models
from ncp.training.splits import walk_forward_folds

ORIGIN_TAG, ORIGIN = "origem", "retreino_mensal"
EDGE_TAG, RETRAIN_EDGE_TAG = "vence_todas_linhas_de_base", "retreino_vence_linhas_de_base"


def parse_recipe(recipe: str):
    """("rede", DLConfig) ou ("arvore", (modelo, esquema de peso))."""
    head, rest = recipe.split("__", 1)
    if head == DL_PREFIX:
        arch, length, hidden = rest.split("_")
        return DL_PREFIX, DLConfig(arch, int(length.removeprefix("L")), int(hidden.removeprefix("h")))
    return "arvore", (head, scheme_from_name(rest))


def last_complete_month(now: pd.Timestamp) -> pd.Period:
    return now.to_period("M") - 1


def has_new_month(trained_until: pd.Timestamp, now: pd.Timestamp) -> bool:
    """Existe um mês inteiro, já encerrado, depois do último candle de treino do champion?"""
    return last_complete_month(now).start_time > trained_until


def coverage_thresholds(preds: pd.DataFrame, bands) -> dict:
    out = {}
    for n, g in preds.groupby("horizon"):
        conf = np.abs(g["p"].to_numpy() - 0.5)
        out[int(n)] = {float(b): float(np.quantile(conf, 1 - b)) for b in bands}
    return out


def walk_forward_predictions(recipe: str, data: pd.DataFrame, folds, feats, horizons, purge, seeds) -> pd.DataFrame:
    kind, spec = parse_recipe(recipe)
    parts = []
    if kind == DL_PREFIX:
        X, Y = arrays(data, feats, horizons)
        for fold in tqdm(folds, desc=recipe):
            models = fit_models(spec, seeds, X, Y, fold.train_idx, purge)
            parts.append(dl_frames(data, ensemble_proba(models, X, fold.test_idx), fold.test_idx, horizons,
                                   str(fold.test_month)))
    else:
        model_name, scheme = spec
        for fold in tqdm(folds, desc=recipe):
            train, test = data.iloc[fold.train_idx], data.iloc[fold.test_idx]
            for n in horizons:
                _, te, p = fit_predict(model_name, scheme, train, test, n, feats, fold.test_start)
                parts.append(prediction_frame(te, p, n, str(fold.test_month)))
    return pd.concat(parts, ignore_index=True)


def final_model(recipe: str, data: pd.DataFrame, feats, horizons, purge, seeds, thresholds):
    """(pyfunc, exemplo de entrada): receita treinada com TODOS os dados."""
    kind, spec = parse_recipe(recipe)
    if kind == DL_PREFIX:
        X, Y = arrays(data, feats, horizons)
        models = fit_models(spec, seeds, X, Y, np.arange(len(data)), purge)
        return SequenceDirectionModel(models, feats, horizons, thresholds), data[feats].tail(spec.length + 2)
    model_name, scheme = spec
    last = data["datetime"].max()
    fitted = {n: fit_model(model_name, scheme, data, n, feats, last) for n in horizons}
    return DirectionModel(fitted, feats, thresholds), data[feats].tail(5)


def retrain(client: MlflowClient, champion, data: pd.DataFrame, now: pd.Timestamp, n_folds: int) -> dict:
    """Mini walk-forward + registro do challenger. `data` = load_training_data(); MLflow já configurado."""
    s = get_settings()
    horizons, purge = s["target"]["horizons"], s["validation"]["purge_candles"]
    name, rt = s["mlflow"]["registered_model_name"], s["retrain"]
    seeds = s["dl"]["final_seeds"]
    recipe = recipe_of(client, champion)
    feats = model_features(data)

    month = last_complete_month(now)
    evaluated = data[data["datetime"] < (month + 1).start_time]   # só meses completos
    folds = walk_forward_folds(evaluated["datetime"], s["validation"]["walk_forward_start"], purge)[-n_folds:]
    rivals = [c for c in rt["baseline_rivals"] if c != recipe]
    print(f"Receita do champion v{champion.version}: {recipe} | mini walk-forward: {len(folds)} folds "
          f"({folds[0].test_month} -> {folds[-1].test_month}) | rivais: {rivals}")

    preds = {c: walk_forward_predictions(c, evaluated, folds, feats, horizons, purge, seeds) for c in [recipe] + rivals}
    sig = significance(preds, recipe, rivals, s)
    passed = bool(sig["significativo"].all()) if len(sig) else False
    results = {c: evaluate(p, s) for c, p in preds.items()}
    thresholds = coverage_thresholds(preds[recipe], s["report"]["coverage_bands"])

    with mlflow.start_run(run_name=f"retreino_{now:%Y%m}_{recipe}") as run:
        mlflow.set_tags({"stage": "retreino", "receita": recipe, "champion_anterior": str(champion.version),
                         RETRAIN_EDGE_TAG: str(passed)})
        mlflow.log_params({"n_folds": len(folds), "primeiro_mes_teste": str(folds[0].test_month),
                           "ultimo_mes_teste": str(folds[-1].test_month)})
        for c, (metrics, _, _) in results.items():
            mlflow.log_metrics({f"{c}.{k}": v for k, v in metrics.items()})
        _, cov, calib = results[recipe]
        mlflow.log_figure(calibration_plot(calib, f"Retreino: {recipe}"), "calibracao.png")
        log_tables({"significancia.csv": sig, "cobertura.csv": cov, "calibracao.csv": calib})

        py, example = final_model(recipe, data, feats, horizons, purge, seeds, thresholds)
        info = mlflow.pyfunc.log_model(name="model", python_model=py, input_example=example,
                                       signature=infer_signature(example, py.predict(None, example)),
                                       registered_model_name=name)
        version = str(info.registered_model_version)
        previous_challenger = client.get_registered_model(name).aliases.get(s["mlflow"]["challenger_alias"])
        client.set_registered_model_alias(name, s["mlflow"]["challenger_alias"], version)
        tags = {
            ORIGIN_TAG: ORIGIN, RECIPE_TAG: recipe, "treinado_ate": str(data["datetime"].max()),
            EDGE_TAG: champion.tags.get(EDGE_TAG, "False"),   # validação original da receita
            RETRAIN_EDGE_TAG: str(passed),
            REF_RUN_TAG: run.info.run_id, REF_PREFIX_TAG: recipe,
            REF_ORIGIN_TAG: f"retreino: {len(folds)} folds ({folds[0].test_month} a {folds[-1].test_month})",
        }
        for k, v in tags.items():
            client.set_model_version_tag(name, version, k, v)

    return {"version": version, "recipe": recipe, "passed": passed, "results": results, "sig": sig,
            "previous_challenger": previous_challenger, "run_id": run.info.run_id, "trained_until": tags["treinado_ate"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Retreino mensal dos champions (direção e formato do candle; registra challengers).")
    parser.add_argument("--force", action="store_true", help="roda mesmo sem mês completo novo")
    parser.add_argument("--sem-atualizar", action="store_true", help="não lê o MT5 (bronze já atualizada)")
    add_instrument_argument(parser)
    args = parser.parse_args()
    set_instrument(args.instrumento)

    from ncp.live.feed import server_now
    from ncp.data import update
    from ncp.training import target_retrain

    s = get_settings()
    check_mlflow(s["retrain"]["experiment_name"])
    client = MlflowClient()
    now = server_now(s["market"]["server_timezone"])
    name = s["mlflow"]["registered_model_name"]
    try:
        jobs = [("direção", name, client.get_model_version_by_alias(name, s["mlflow"]["champion_alias"]), None)]
    except Exception:   # instrumento sem modelo de direção (ex.: só o formato do candle)
        print(f"direção: {name} não tem champion; nada a retreinar para ele.")
        jobs = []
    jobs += [(f"formato do candle ({t})", n, champ, t) for t, n, champ in target_retrain.candle_champions(client)]
    due = []
    for label, model_name, champion, target in jobs:
        trained_until = pd.Timestamp(champion.tags.get("treinado_ate"))
        if has_new_month(trained_until, now) or args.force:
            due.append((label, model_name, champion, target))
        else:
            print(f"{label}: nenhum mês completo novo desde o treino do champion v{champion.version} "
                  f"(treinado até {trained_until}; último mês completo: {last_complete_month(now)}).")
    if not due:
        raise SystemExit("Nada a retreinar. Use --force para retreinar mesmo assim.")

    if not args.sem_atualizar:
        update.run(full=False)
    pd.set_option("display.width", 200)
    for label, model_name, champion, target in due:
        print(f"\n################ Retreino: {label} (champion v{champion.version}) ################")
        try:
            if target is None:
                report_direction(retrain(client, champion, load_training_data(), now, s["retrain"]["folds"]), s)
            else:
                data = target_retrain.load_data(target, target_retrain.champion_groups(champion))
                report_candle(target_retrain.retrain_candle(client, target, model_name, champion, data, now,
                                                            s["retrain"]["folds"]))
        except Exception:
            traceback.print_exc()
            print(f"ERRO no retreino de {label}: nada foi registrado para ele; os outros modelos seguem.")
    print("\n=== Simulação de limpeza (nada foi apagado) ===")
    cleanup_report(client, s, apply=False)


def report_candle(out: dict) -> None:
    from ncp.features.target import output_label

    t = out["target"]
    table = pd.DataFrame(out["results"]).T
    cols = [f"pinball_{output_label(o)}" for o in t.outputs] + ["pinball_media", "dentro_faixa_media"]
    print("\n=== Mini walk-forward (modelo calibrado x linhas de base): métricas ===")
    print(table[[c for c in cols if c in table]].to_string(float_format=lambda v: f"{v:.5f}"))
    print("\n=== Significância (modelo - rival; negativo = modelo melhor) ===")
    print(out["sig"].to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    print(f"\nModelo vence as linhas de base no mini walk-forward: {out['passed']} | calibração: {out['calibration']}")
    if out["previous_challenger"] is not None:
        print(f"AVISO: o challenger anterior (v{out['previous_challenger']}) perdeu o alias.")
    print(f"Registrado: {out['name']} v{out['version']} -> alias 'challenger' (treinado até {out['trained_until']}) "
          f"| run {out['run_id']}")
    print(f"Para usar no app: scripts\\promote_model.bat {out['version']} --alvo {t.name} e reinicie o app.")


def report_direction(out: dict, s: dict) -> None:
    name = s["mlflow"]["registered_model_name"]
    print("\n=== Mini walk-forward: métricas ===")
    print(pd.DataFrame({c: r[0] for c, r in out["results"].items()}).T[
        ["logloss_n1", "logloss_n2", "logloss_n3", "logloss_media", "auc_media"]].to_string(float_format=lambda v: f"{v:.5f}"))
    print("\n=== Significância (receita - rival; negativo = receita melhor) ===")
    print(out["sig"].to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    print(f"\nReceita vence as linhas de base no mini walk-forward: {out['passed']}")
    if out["previous_challenger"] is not None:
        print(f"AVISO: o challenger anterior (v{out['previous_challenger']}) perdeu o alias.")
    print(f"Registrado: {name} v{out['version']} -> alias '{s['mlflow']['challenger_alias']}' "
          f"(treinado até {out['trained_until']}) | run {out['run_id']}")
    print(f"Para usar no app: scripts\\promote_model.bat {out['version']} e reinicie o app.")


if __name__ == "__main__":
    main()
