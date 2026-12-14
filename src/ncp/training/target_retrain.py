"""Retreino mensal do formato do candle (etapa 7c; roda dentro de scripts\\retrain.bat, junto com o de direção).

Mesmo roteiro da direção (ncp.training.retrain): mini walk-forward dos últimos `retrain.folds` meses COMPLETOS
da receita do champion contra as linhas de base do alvo. O modelo é avaliado já CALIBRADO (calibração
conformal com os `calibration_months` meses anteriores; ncp.training.calibration), nos meses em que a
calibração tem histórico; as linhas de base, nesses mesmos meses. Depois treina com todos os dados, recalcula a
calibração com as previsões fora da amostra dos últimos `calibration_months` meses do mini walk-forward e
registra `challenger` de targets.<alvo>.registered_model_name. Promoção manual (promote_model.bat --alvo).
O alvo vem da tag `alvo` do champion (o mesmo modelo registrado pode ter versões de alvos diferentes, ex.:
candle_n1 e candle_n123); a aprovação por saída do holdout é herdada. Os grupos de features também vêm do champion
(tag `grupos`, ex.: barras): o treino usa base + grupos e o challenger fica com a mesma tag. Champion aprovado pelo
critério da média (tag `criterio_aprovacao`, GOLD D1): o mini walk-forward é julgado pelo mesmo critério.
"""
import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature

from ncp.config import get_settings
from ncp.features.build import groups_of
from ncp.features.target import target_column, target_spec
from ncp.training.calibration import conformal_shifts, rolling_calibration
from ncp.training.dataset import load_training_data, model_features, purge_candles
from ncp.training.pyfunc_model import CandleShapeModel
from ncp.training.registry import RECIPE_TAG, REF_ORIGIN_TAG, REF_PREFIX_TAG, REF_RUN_TAG, target_model_names
from ncp.training.retrain import EDGE_TAG, ORIGIN, ORIGIN_TAG, RETRAIN_EDGE_TAG, last_complete_month, parse_recipe
from ncp.training.run_baselines import evaluate, fit_model, input_columns, log_tables, significance
from ncp.training.splits import walk_forward_folds
from ncp.training.target_holdout import baselines_verdict, candle_significance, monthly_predictions, winning_outputs
from ncp.training.target_register import CRITERION_TAG, MEAN, MEAN_TAG

MODEL = "modelo"


INHERITED_TAGS = ("saidas_aprovadas_holdout", "saidas_nao_aprovadas", "aprovacao_parcial", "holdout_run_id",
                  "vence_controle_media", CRITERION_TAG, MEAN_TAG)
GROUPS_TAG = "grupos"


def champion_groups(mv) -> list[str]:
    """Grupos de features da versão (tag `grupos`, ex.: "barras" ou "barras+diario"; sem a tag = só o conjunto base)."""
    tag = mv.tags.get(GROUPS_TAG)
    return tag.split("+") if tag else []


def candle_champions(client: MlflowClient) -> list[tuple]:
    """[(alvo, nome registrado, versão champion)] de cada modelo registrado dos alvos que tem champion; o alvo é o
    da versão champion (tag `alvo`)."""
    s = get_settings()
    out = []
    for name in target_model_names(s):
        try:
            champion = client.get_model_version_by_alias(name, s["mlflow"]["champion_alias"])
        except Exception:   # ainda não registrado ou sem champion
            continue
        target = champion.tags.get("alvo") or next(t for t, cfg in s["targets"].items()
                                                   if cfg.get("registered_model_name") == name)
        out.append((target, name, champion))
    return out


def retrain_candle(client: MlflowClient, target_name: str, name: str, champion, data: pd.DataFrame,
                   now: pd.Timestamp, n_folds: int) -> dict:
    """Mini walk-forward + registro do challenger. `data` = load_training_data(target=...); MLflow já configurado."""
    s = get_settings()
    target = target_spec(target_name)
    recipe = champion.tags.get(RECIPE_TAG) or target.recipe or s["lab"]["recipe"]
    _, (model_name, scheme) = parse_recipe(recipe)
    purge, months = purge_candles(target), target.calibration_months or 0
    feats = model_features(data)
    groups = groups_of(feats)
    if set(groups) != set(champion_groups(champion)):
        raise ValueError(f"Os dados têm os grupos {groups}, mas o champion usa {champion_groups(champion)}.")

    month = last_complete_month(now)
    evaluated = data[data["datetime"] < (month + 1).start_time]   # só meses completos
    folds = walk_forward_folds(evaluated["datetime"], s["validation"]["walk_forward_start"], purge)[-n_folds:]
    rivals = [r for r in (target.baseline_rivals or s["lab"]["baseline_rivals"]) if r != recipe]
    raw = monthly_predictions(recipe, evaluated, folds, feats, target)
    model_preds = rolling_calibration(raw, target, months, purge)[0] if months else raw
    first = model_preds["datetime"].min().to_period("M")
    preds = {MODEL: model_preds}
    for r in rivals:
        preds[r] = monthly_predictions(r, evaluated, [f for f in folds if f.test_month >= first], feats, target)
    print(f"Formato do candle ({target.name}), receita {recipe}, features base{''.join(' + ' + g for g in groups)} | "
          f"mini walk-forward: {len(folds)} folds "
          f"({folds[0].test_month} -> {folds[-1].test_month}); {'calibrado' if months else 'sem calibração'}, avaliado de "
          f"{first} | rivais: {rivals}")
    sig = significance(preds, MODEL, rivals, s, target)
    by_mean = champion.tags.get(CRITERION_TAG) == MEAN
    if by_mean:
        _, sig_mean, passed = baselines_verdict(preds, rivals, target, s)
        by_candle = candle_significance(preds, rivals, target, s)
        approved = winning_outputs(by_candle, target)
        sig = pd.concat([sig, by_candle, sig_mean], ignore_index=True)
    else:
        passed = bool(sig["significativo"].all()) if len(sig) else False
        approved = [o for o in target.outputs if bool(sig[sig["horizonte"] == o]["significativo"].all())]
    results = {c: evaluate(p, s, target)[0] for c, p in preds.items()}

    # modelo final: todos os dados; calibração com as previsões fora da amostra dos últimos `months` meses
    shifts = {o: [0.0] * len(target.quantiles) for o in target.outputs}
    period = "sem calibração"
    if months:
        last_months = sorted(raw["fold"].unique())[-months:]
        cal = raw[raw["fold"].isin(last_months)]
        for o in target.outputs:
            g = cal[cal["horizon"] == o]
            shifts[o] = conformal_shifts(g["y"].to_numpy(), g[target.pred_columns].to_numpy(), target.quantiles).tolist()
        period = f"{last_months[0]} a {last_months[-1]}"
    last = data["datetime"].max()
    fitted = {o: fit_model(model_name, scheme, data, o, feats, last, target) for o in target.outputs}
    columns = input_columns(fitted, feats)
    py = CandleShapeModel(fitted, columns, target.quantiles, shifts, target.name)
    example = data[columns].tail(5)
    trained_until = str(max(data.loc[data[target_column(o)].notna(), "datetime"].max() for o in target.outputs))
    shift_table = pd.DataFrame([{"saida": o, **{f"c_q{q:g}": c for q, c in zip(target.quantiles, v)}}
                                for o, v in shifts.items()])

    with mlflow.start_run(run_name=f"retreino_{now:%Y%m}_{target.name}") as run:
        mlflow.set_tags({"stage": "retreino", "alvo": target.name, "receita": recipe,
                         "champion_anterior": str(champion.version), RETRAIN_EDGE_TAG: str(passed)}
                        | ({GROUPS_TAG: "+".join(groups)} if groups else {}))
        mlflow.log_params({"n_folds": len(folds), "primeiro_mes_teste": str(folds[0].test_month),
                           "ultimo_mes_teste": str(folds[-1].test_month), "primeiro_mes_calibrado": str(first),
                           "calibracao_meses": months, "calibracao_periodo": period})
        for c, metrics in results.items():
            mlflow.log_metrics({f"{c}.{k}": v for k, v in metrics.items()})
        log_tables({"significancia.csv": sig, "deslocamentos_calibracao.csv": shift_table})
        info = mlflow.pyfunc.log_model(name="model", python_model=py, input_example=example,
                                       signature=infer_signature(example, py.predict(None, example)),
                                       registered_model_name=name)
        version = str(info.registered_model_version)
        previous_challenger = client.get_registered_model(name).aliases.get(s["mlflow"]["challenger_alias"])
        client.set_registered_model_alias(name, s["mlflow"]["challenger_alias"], version)
        tags = {
            ORIGIN_TAG: ORIGIN, RECIPE_TAG: recipe, "alvo": target.name, "treinado_ate": trained_until,
            EDGE_TAG: champion.tags.get(EDGE_TAG, "False"),   # validação original (holdout) do alvo
            RETRAIN_EDGE_TAG: str(passed), "calibracao_meses": str(months), "calibracao_periodo": period,
            "quantis": str(list(target.quantiles)), "saidas": str(target.outputs),
            REF_RUN_TAG: run.info.run_id, REF_PREFIX_TAG: MODEL,
            REF_ORIGIN_TAG: f"retreino: {len(folds)} folds ({folds[0].test_month} a {folds[-1].test_month}), "
                            + (f"calibrado de {first}" if months else "sem calibração"),
            "retreino_saidas_aprovadas": ",".join(approved),
        } | {k: champion.tags[k] for k in INHERITED_TAGS if k in champion.tags}
        if groups:
            tags[GROUPS_TAG] = "+".join(groups)
        for k, v in tags.items():
            client.set_model_version_tag(name, version, k, v)

    return {"version": version, "recipe": recipe, "passed": passed, "results": results, "sig": sig, "name": name,
            "previous_challenger": previous_challenger, "run_id": run.info.run_id, "trained_until": trained_until,
            "calibration": period, "target": target}


def load_data(target_name: str, groups=()) -> pd.DataFrame:
    return load_training_data(groups=list(groups), target=target_spec(target_name))
