"""Registro de um alvo aprovado no holdout (scripts\\registrar_alvo.bat --alvo <nome>; MLflow rodando).

Etapa 7a (aprovada em 2026-10-24); por enquanto só alvos com quantis (formato do candle). Exige o holdout do
alvo (ncp.training.target_holdout) com vence_todas_linhas_de_base=True. Treina a receita do alvo com todos
os dados até validation.holdout_end (os candles depois disso ficam fora da amostra, para a avaliação ao
vivo) e fixa a calibração conformal com as previsões fora da amostra (walk-forward mensal, como no holdout)
dos `calibration_months` meses que terminam no fim do treino. Registra `registered_model_name` do alvo com
o alias challenger; a promoção é manual (scripts\\promote_model.bat <versão> --alvo <nome>).
"""
import argparse
from datetime import datetime

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature

from ncp.config import get_settings
from ncp.features.target import TargetSpec, target_column, target_spec
from ncp.training.calibration import conformal_shifts
from ncp.training.dataset import load_training_data, model_features, purge_candles
from ncp.training.pyfunc_model import CandleShapeModel
from ncp.training.retrain import parse_recipe
from ncp.training.run_baselines import check_mlflow, fit_model, log_tables
from ncp.training.splits import walk_forward_folds
from ncp.training.target_holdout import holdout_window, monthly_predictions


def build_candle_model(data: pd.DataFrame, target: TargetSpec, settings) -> tuple[CandleShapeModel, dict]:
    """(modelo, informações do treino e da calibração). `data`: load_training_data(target=...)."""
    if target.kind != "quantis":
        raise SystemExit("Registro de alvos: por enquanto só alvos com quantis (formato do candle).")
    _, end = holdout_window(settings)
    data = data[data["datetime"] < end].reset_index(drop=True)
    feats = model_features(data)
    recipe = target.recipe or settings["lab"]["recipe"]
    _, (model_name, scheme) = parse_recipe(recipe)

    shifts = {o: [0.0] * len(target.quantiles) for o in target.outputs}
    period = "sem calibração"
    months = target.calibration_months or 0
    if months:
        last_month = data["datetime"].max().to_period("M")
        folds = [f for f in walk_forward_folds(data["datetime"], settings["validation"]["walk_forward_start"],
                                               purge_candles(target)) if f.test_month > last_month - months]
        raw = monthly_predictions(recipe, data, folds, feats, target)
        for o in target.outputs:
            g = raw[raw["horizon"] == o]
            shifts[o] = conformal_shifts(g["y"].to_numpy(), g[target.pred_columns].to_numpy(), target.quantiles).tolist()
        period = f"{folds[0].test_month} a {folds[-1].test_month}"

    last = data["datetime"].max()
    fitted = {o: fit_model(model_name, scheme, data, o, feats, last, target) for o in target.outputs}
    trained_until = max(data.loc[data[target_column(o)].notna(), "datetime"].max() for o in target.outputs)
    info = {"receita": recipe, "treinado_ate": str(trained_until), "calibracao_meses": months,
            "calibracao_periodo": period, "deslocamentos": shifts, "exemplo": data[feats].tail(5)}
    return CandleShapeModel(fitted, feats, target.quantiles, shifts, target.name), info


def approved_holdout(client: MlflowClient, experiment: str, target: str):
    """Run do holdout mais recente do alvo (ou None)."""
    exp = client.get_experiment_by_name(experiment)
    runs = client.search_runs([exp.experiment_id], f"tags.stage = 'holdout' and tags.alvo = '{target}'",
                              order_by=["attributes.start_time DESC"], max_results=1)
    return runs[0] if runs else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Registra um alvo aprovado no holdout (alias challenger).")
    parser.add_argument("--alvo", required=True, help="alvo de [targets.<nome>]")
    args = parser.parse_args()

    s = get_settings()
    try:
        target = target_spec(args.alvo)
    except ValueError as e:
        raise SystemExit(str(e))
    name = s["targets"][target.name].get("registered_model_name")
    if not name:
        raise SystemExit(f"Defina registered_model_name em [targets.{target.name}].")
    experiment = s["lab"]["experiment_name"]
    check_mlflow(experiment)
    client = MlflowClient()
    holdout = approved_holdout(client, experiment, target.name)
    if holdout is None or holdout.data.tags.get("vence_todas_linhas_de_base") != "True":
        raise SystemExit(f"O alvo {target.name} não tem holdout aprovado (scripts\\holdout_alvo.bat --alvo "
                         f"{target.name}); nada foi registrado.")

    print(f"Registrando {name} (alvo {target.name}) | holdout aprovado: run {holdout.info.run_id}")
    model, info = build_candle_model(load_training_data(target=target), target, s)
    example = info["exemplo"]
    shifts = pd.DataFrame([{"saida": o, **{f"c_q{q:g}": c for q, c in zip(target.quantiles, v)}}
                           for o, v in info["deslocamentos"].items()])

    with mlflow.start_run(run_name=f"registro_{target.name}_{datetime.now():%Y%m%d-%H%M}") as run:
        mlflow.set_tags({"stage": "registro", "alvo": target.name, "receita": info["receita"],
                         "holdout_run_id": holdout.info.run_id})
        mlflow.log_params({"treinado_ate": info["treinado_ate"], "calibracao_meses": info["calibracao_meses"],
                           "calibracao_periodo": info["calibracao_periodo"], "quantis": str(target.quantiles),
                           "saidas": str(target.outputs)})
        log_tables({"deslocamentos_calibracao.csv": shifts})
        logged = mlflow.pyfunc.log_model(name="model", python_model=model, input_example=example,
                                         signature=infer_signature(example, model.predict(None, example)),
                                         registered_model_name=name)
    version = str(logged.registered_model_version)
    client.set_registered_model_alias(name, s["mlflow"]["challenger_alias"], version)
    tags = {"alvo": target.name, "receita": info["receita"], "treinado_ate": info["treinado_ate"],
            "vence_todas_linhas_de_base": "True", "holdout_run_id": holdout.info.run_id,
            "registro_run_id": run.info.run_id, "calibracao_meses": str(info["calibracao_meses"]),
            "calibracao_periodo": info["calibracao_periodo"], "quantis": str(list(target.quantiles)),
            "saidas": str(target.outputs)}
    for k, v in tags.items():
        client.set_model_version_tag(name, version, k, v)

    pd.set_option("display.width", 200)
    print(f"\nCalibração ({info['calibracao_periodo']}): deslocamentos c_q em larguras da faixa")
    print(shifts.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    print(f"\nRegistrado: {name} v{version} -> alias '{s['mlflow']['challenger_alias']}' "
          f"(treinado até {info['treinado_ate']}) | run {run.info.run_id}")
    print(f"Para usar no app: scripts\\promote_model.bat {version} --alvo {target.name} e reinicie o app.")


if __name__ == "__main__":
    main()
