"""Registro de um alvo aprovado no holdout (scripts\\registrar_alvo.bat --alvo <nome>; MLflow rodando).

Etapa 7a (aprovada em 2026-10-24); por enquanto só alvos com quantis (formato do candle). Exige o holdout do
alvo (ncp.training.target_holdout) com vence_todas_linhas_de_base=True. Com --aprovacao-parcial (aprovada pelo
usuário em 2026-10-24 para o candle_n123), registra mesmo sem todas as saídas aprovadas, gravando nas tags quais
saídas venceram TODAS as linhas de base no holdout (saidas_aprovadas_holdout) e quais não
(saidas_nao_aprovadas); o app só mostra as aprovadas. Treina a receita do alvo com todos
os dados até validation.holdout_end (os candles depois disso ficam fora da amostra, para a avaliação ao
vivo) e fixa a calibração conformal com as previsões fora da amostra (walk-forward mensal, como no holdout)
dos `calibration_months` meses que terminam no fim do treino. Registra `registered_model_name` do alvo com
o alias challenger; a promoção é manual (scripts\\promote_model.bat <versão> --alvo <nome>).

Com --criterio-media (GOLD D1, aprovado em 2026-12-14) vale o critério da média contra as linhas de base: exige
vence_linhas_de_base_media=True no holdout (perda MÉDIA menor que a de CADA linha de base, com significância, e nenhuma
saída significativamente pior) e todas as saídas ficam aprovadas (tag `criterio_aprovacao = media`; o app e o retreino
seguem o mesmo critério). A tag `saidas_vencedoras_holdout` guarda as saídas dos candles em que a vantagem também foi provada
sozinha (significancia_candle.csv): a nota da guia Desempenho só responde "sim" para eles.

Com --grupos (ex.: --grupos barras; aprovado em 2026-10-26) o modelo usa o conjunto base + os grupos, e o registro
exige o holdout desses grupos x controle (target_holdout --grupos, stage = holdout_grupos) com
vence_controle_media=True; a aprovação por saída vem das linhas de base desse mesmo holdout. A versão ganha a tag
`grupos`; o app e o retreino calculam os grupos a partir das features do modelo e dessa tag.
"""
import argparse
from datetime import datetime

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature

from ncp.config import add_instrument_argument, get_settings, set_instrument
from ncp.features.build import groups_of
from ncp.features.target import TargetSpec, target_column, target_spec
from ncp.training.calibration import conformal_shifts
from ncp.training.dataset import load_training_data, model_features, purge_candles, until_holdout_end
from ncp.training.lab import experiment_groups
from ncp.training.pyfunc_model import CandleShapeModel
from ncp.training.retrain import parse_recipe
from ncp.training.run_baselines import check_mlflow, fit_model, input_columns, log_tables
from ncp.training.splits import walk_forward_folds
from ncp.training.target_holdout import monthly_predictions, winning_outputs


def build_candle_model(data: pd.DataFrame, target: TargetSpec, settings) -> tuple[CandleShapeModel, dict]:
    """(modelo, informações do treino e da calibração). `data`: load_training_data(target=...)."""
    if target.kind != "quantis":
        raise SystemExit("Registro de alvos: por enquanto só alvos com quantis (formato do candle).")
    data = until_holdout_end(data, settings)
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
    columns = input_columns(fitted, feats)
    info = {"receita": recipe, "treinado_ate": str(trained_until), "calibracao_meses": months,
            "calibracao_periodo": period, "deslocamentos": shifts, "exemplo": data[columns].tail(5)}
    return CandleShapeModel(fitted, columns, target.quantiles, shifts, target.name), info


def approved_holdout(client: MlflowClient, experiment: str, target: str, groups: str = ""):
    """Run do holdout mais recente do alvo (ou None); com `groups` (ex.: "barras"), a do holdout desses grupos x
    controle."""
    exp = client.get_experiment_by_name(experiment)
    query = (f"tags.stage = 'holdout_grupos' and tags.alvo = '{target}' and tags.grupos = '{groups}'" if groups
             else f"tags.stage = 'holdout' and tags.alvo = '{target}'")
    runs = client.search_runs([exp.experiment_id], query, order_by=["attributes.start_time DESC"], max_results=1)
    return runs[0] if runs else None


APPROVED_TAG, NOT_APPROVED_TAG, PARTIAL_TAG = "saidas_aprovadas_holdout", "saidas_nao_aprovadas", "aprovacao_parcial"
CRITERION_TAG, MEAN, MEAN_TAG = "criterio_aprovacao", "media", "vence_linhas_de_base_media"
WINNING_TAG = "saidas_vencedoras_holdout"


def outputs_approved(significance: pd.DataFrame, outputs) -> tuple[list[str], list[str]]:
    """(aprovadas, não aprovadas): uma saída é aprovada se venceu TODAS as linhas de base com significância."""
    ok = significance.assign(horizonte=significance["horizonte"].astype(str)).groupby("horizonte")["significativo"].all()
    approved = [o for o in outputs if bool(ok.get(str(o), False))]
    return approved, [o for o in outputs if o not in approved]


def register(client: MlflowClient, target: TargetSpec, name: str, data: pd.DataFrame, settings,
             partial: bool = False, groups: str = "", by_mean: bool = False) -> dict:
    """Confere o holdout, treina e registra `name` como challenger. `partial`: aceita aprovação parcial (OK do
    usuário), gravando as saídas aprovadas e as não aprovadas. `groups` (ex.: "barras"): modelo com base + grupos,
    aprovado no holdout x controle. `by_mean`: vale o critério da média contra as linhas de base. `data` = load_training_data(groups=..., target=...)."""
    wanted = experiment_groups(groups) if groups else []
    if set(groups_of(model_features(data))) != set(wanted):
        raise SystemExit(f"Os dados têm os grupos {groups_of(model_features(data))}, mas o registro pede {wanted}.")
    question = f"{target.name} com {groups}" if groups else target.name
    holdout = approved_holdout(client, settings["lab"]["experiment_name"], target.name, groups)
    if holdout is None:
        how = f"holdout_alvo.bat --alvo {target.name}" + (f" --grupos {groups}" if groups else "")
        raise SystemExit(f"O alvo {question} não tem holdout (scripts\\{how}); nada foi registrado.")
    if groups and holdout.data.tags.get("vence_controle_media") != "True":
        raise SystemExit(f"No holdout, {question} não venceu o controle (vence_controle_media); nada foi registrado.")
    passed_all = holdout.data.tags.get("vence_todas_linhas_de_base") == "True"

    def table(name: str) -> pd.DataFrame:
        return pd.read_csv(mlflow.artifacts.download_artifacts(run_id=holdout.info.run_id, artifact_path=name,
                                                               tracking_uri=mlflow.get_tracking_uri()))

    sig = table("significancia.csv")
    approved, not_approved = outputs_approved(sig, target.outputs)
    mean_tags = {}
    if by_mean:
        if holdout.data.tags.get(MEAN_TAG) != "True":
            raise SystemExit(f"No holdout, {question} não passou no critério da média ({MEAN_TAG}); nada foi registrado.")
        mean_tags = {CRITERION_TAG: MEAN, MEAN_TAG: "True",
                     WINNING_TAG: ",".join(winning_outputs(table("significancia_candle.csv"), target))}
        approved, not_approved = list(target.outputs), []
    if not passed_all and not partial and not by_mean:
        raise SystemExit(f"O holdout do alvo {target.name} não aprovou todas as saídas (não aprovadas: {not_approved}); "
                         "nada foi registrado. Use --aprovacao-parcial só com o OK do usuário.")
    if not approved:
        raise SystemExit(f"Nenhuma saída do alvo {target.name} foi aprovada no holdout; nada foi registrado.")

    print(f"Registrando {name} (alvo {question}) | holdout: run {holdout.info.run_id}")
    model, info = build_candle_model(data, target, settings)
    example = info["exemplo"]
    shifts = pd.DataFrame([{"saida": o, **{f"c_q{q:g}": c for q, c in zip(target.quantiles, v)}}
                           for o, v in info["deslocamentos"].items()])

    with mlflow.start_run(run_name=f"registro_{target.name}_{datetime.now():%Y%m%d-%H%M}") as run:
        mlflow.set_tags({"stage": "registro", "alvo": target.name, "receita": info["receita"],
                         "holdout_run_id": holdout.info.run_id} | ({"grupos": groups} if groups else {}))
        mlflow.log_params({"treinado_ate": info["treinado_ate"], "calibracao_meses": info["calibracao_meses"],
                           "calibracao_periodo": info["calibracao_periodo"], "quantis": str(target.quantiles),
                           "saidas": str(target.outputs)})
        log_tables({"deslocamentos_calibracao.csv": shifts})
        logged = mlflow.pyfunc.log_model(name="model", python_model=model, input_example=example,
                                         signature=infer_signature(example, model.predict(None, example)),
                                         registered_model_name=name)
    version = str(logged.registered_model_version)
    client.set_registered_model_alias(name, settings["mlflow"]["challenger_alias"], version)
    tags = {"alvo": target.name, "receita": info["receita"], "treinado_ate": info["treinado_ate"],
            "vence_todas_linhas_de_base": str(passed_all), "holdout_run_id": holdout.info.run_id,
            APPROVED_TAG: ",".join(approved), NOT_APPROVED_TAG: ",".join(not_approved),
            "registro_run_id": run.info.run_id, "calibracao_meses": str(info["calibracao_meses"]),
            "calibracao_periodo": info["calibracao_periodo"], "quantis": str(list(target.quantiles)),
            "saidas": str(target.outputs)}
    tags |= mean_tags
    if not passed_all and not by_mean:
        tags[PARTIAL_TAG] = f"aprovada pelo usuário; registrada em {datetime.now():%Y-%m-%d %H:%M}"
    if groups:
        tags |= {"grupos": groups, "vence_controle_media": "True"}
    for k, v in tags.items():
        client.set_model_version_tag(name, version, k, v)
    return {"version": version, "run_id": run.info.run_id, "approved": approved, "not_approved": not_approved,
            "shifts": shifts, "info": info}


def main() -> None:
    parser = argparse.ArgumentParser(description="Registra um alvo aprovado no holdout (alias challenger).")
    parser.add_argument("--alvo", required=True, help="alvo de [targets.<nome>]")
    parser.add_argument("--aprovacao-parcial", action="store_true",
                        help="registra mesmo sem todas as saídas aprovadas no holdout (grava quais foram aprovadas)")
    parser.add_argument("--criterio-media", action="store_true",
                        help="aprova todas as saídas pelo critério da média contra as linhas de base (holdout com "
                             "vence_linhas_de_base_media=True)")
    parser.add_argument("--grupos", default="",
                        help="grupos de features aprovados no holdout x controle (holdout_alvo.bat --grupos), ex.: barras")
    add_instrument_argument(parser)
    args = parser.parse_args()
    if args.criterio_media and args.aprovacao_parcial:
        parser.error("use --criterio-media ou --aprovacao-parcial, não os dois")
    set_instrument(args.instrumento)

    s = get_settings()
    try:
        target = target_spec(args.alvo)
    except ValueError as e:
        raise SystemExit(str(e))
    name = s["targets"][target.name].get("registered_model_name")
    if not name:
        raise SystemExit(f"Defina registered_model_name em [targets.{target.name}].")
    check_mlflow(s["lab"]["experiment_name"])
    groups = experiment_groups(args.grupos) if args.grupos else []
    out = register(MlflowClient(), target, name, load_training_data(groups=groups, target=target), s,
                   args.aprovacao_parcial, args.grupos, args.criterio_media)

    pd.set_option("display.width", 200)
    info = out["info"]
    print(f"\nCalibração ({info['calibracao_periodo']}): deslocamentos c_q em larguras da faixa")
    print(out["shifts"].to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    print(f"\nSaídas aprovadas no holdout: {out['approved']}"
          + (f" | NÃO aprovadas (o app não mostra): {out['not_approved']}" if out["not_approved"] else ""))
    print(f"\nRegistrado: {name} v{out['version']} -> alias '{s['mlflow']['challenger_alias']}' "
          f"(treinado até {info['treinado_ate']}) | run {out['run_id']}")
    print(f"Para usar no app: scripts\\promote_model.bat {out['version']} --alvo {target.name} e reinicie o app.")


if __name__ == "__main__":
    main()
