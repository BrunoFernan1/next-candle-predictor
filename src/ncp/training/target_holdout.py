"""Holdout de um alvo alternativo (scripts\\holdout_alvo.bat --alvo <nome>; MLflow rodando). Roda UMA vez.

Forma (A), aprovada em 2026-10-24: walk-forward mensal DENTRO do holdout (validation.holdout_start até
validation.holdout_end, inclusive), como o retreino mensal ao vivo. Em cada mês, a receita do alvo e as
linhas de base são treinadas com tudo o que vem antes do mês (menos a purga). Alvos com quantis e
`calibration_months` (K): o modelo é calibrado (ncp.training.calibration) com as previsões fora da
amostra dos K meses anteriores — os K meses antes do holdout são previstos do mesmo jeito só para isso.
Dados depois de holdout_end ficam de fora (são da avaliação ao vivo).

Aprovação (CLAUDE.md, Promoção): o modelo precisa vencer TODAS as linhas de base, com significância,
em todas as saídas do alvo. Este estágio não registra modelo nenhum.

Grupos de features (`--grupos barras` ou `--grupos barras+diario`; aprovado em 2026-10-25): o modelo usa o
conjunto base + os grupos e é comparado ao CONTROLE (conjunto base), os dois treinados e calibrados do mesmo
jeito. Aprova pelo critério da média do laboratório (perda MÉDIA das saídas significativamente menor que a
do controle e nenhuma saída significativamente pior). UMA vez por alvo e grupos; a run fica com
stage = holdout_grupos, para não ser confundida com o holdout do alvo usado pelo registro.
"""
import argparse
from datetime import datetime

import mlflow
import pandas as pd
from tqdm import tqdm

from ncp.config import add_instrument_argument, get_settings, set_instrument
from ncp.features.target import TargetSpec, output_label, target_spec
from ncp.training.calibration import rolling_calibration
from ncp.training.dataset import load_training_data, purge_candles
from ncp.training.retrain import parse_recipe
from ncp.training.run_baselines import (check_mlflow, evaluate, fit_predict, frame_loss, log_tables, mean_significance,
                                        prediction_frame)
from ncp.training.lab import CONTROL, experiment_features, experiment_groups, significance_table, significantly_worse
from ncp.training.splits import walk_forward_folds

MODEL = "modelo"
RAW = "modelo_sem_calibracao"


def holdout_window(settings) -> tuple[pd.Timestamp, pd.Timestamp]:
    """[início, fim) do holdout: holdout_end é o último dia incluído."""
    v = settings["validation"]
    return pd.Timestamp(v["holdout_start"]), pd.Timestamp(v["holdout_end"]) + pd.Timedelta(days=1)


def monthly_predictions(recipe: str, data: pd.DataFrame, folds, feats, target: TargetSpec) -> pd.DataFrame:
    kind, spec = parse_recipe(recipe)
    if kind != "arvore":
        raise SystemExit("O holdout de alvos usa receitas de árvore/ingênuas.")
    model_name, scheme = spec
    parts = []
    for fold in tqdm(folds, desc=recipe):
        train, test = data.iloc[fold.train_idx], data.iloc[fold.test_idx]
        for n in target.outputs:
            _, te, p = fit_predict(model_name, scheme, train, test, n, feats, fold.test_start, target)
            parts.append(prediction_frame(te, p, n, str(fold.test_month), target))
    return pd.concat(parts, ignore_index=True)


def holdout_predictions(data: pd.DataFrame, target: TargetSpec, settings,
                        groups=()) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """({nome: previsões no holdout}, deslocamentos da calibração do modelo). `data`: load_training_data(target=...,
    groups=groups). Com `groups`, o modelo usa base + grupos e entra também o CONTROLE (base), calibrado igual."""
    start, end = holdout_window(settings)
    data = data[data["datetime"] < end].reset_index(drop=True)
    purge = purge_candles(target)
    calibrate = target.kind == "quantis" and bool(target.calibration_months)
    first = start.to_period("M") - (target.calibration_months if calibrate else 0)
    folds = [f for f in walk_forward_folds(data["datetime"], settings["validation"]["walk_forward_start"], purge)
             if f.test_month >= first]
    hold_folds = [f for f in folds if f.test_month >= start.to_period("M")]
    feats = experiment_features(data, list(groups))
    recipe = target.recipe or settings["lab"]["recipe"]
    rivals = [r for r in (target.baseline_rivals or settings["lab"]["baseline_rivals"]) if r != recipe]

    raw = monthly_predictions(recipe, data, folds, feats, target)
    shifts = pd.DataFrame()
    model = raw
    if calibrate:
        model, shifts = rolling_calibration(raw, target, target.calibration_months, purge)

    def in_holdout(p):
        return p[p["datetime"] >= start].reset_index(drop=True)

    preds = {MODEL: in_holdout(model), RAW: in_holdout(raw)}
    if groups:
        control = monthly_predictions(recipe, data, folds, experiment_features(data, []), target)
        if calibrate:
            control, _ = rolling_calibration(control, target, target.calibration_months, purge)
        preds[CONTROL] = in_holdout(control)
    months = {str(f.test_month) for f in hold_folds}
    assert set(preds[MODEL]["fold"]) == months, "o modelo precisa de previsão em todos os meses do holdout"
    for r in rivals:
        preds[r] = monthly_predictions(r, data, hold_folds, feats, target)
    return preds, shifts[shifts["mes"].isin(months)] if len(shifts) else shifts


def monthly_table(preds: dict[str, pd.DataFrame], rivals: list[str], target: TargetSpec) -> pd.DataFrame:
    """Por mês e saída: perda do modelo x melhor linha de base no mês (+ cobertura da faixa nos quantis)."""
    rows = []
    for (fold, key), g in preds[MODEL].groupby(["fold", "horizon"], sort=False):
        row = {"mes": fold, "saida": key, "n": len(g), target.loss_name: frame_loss(g, target).mean()}
        rival_loss = {r: frame_loss(p[(p["fold"] == fold) & (p["horizon"] == key)], target).mean()
                      for r, p in preds.items() if r in rivals}
        best = min(rival_loss, key=rival_loss.get)
        row.update({"melhor_linha_de_base": best, f"{target.loss_name}_linha_de_base": rival_loss[best]})
        if target.kind == "quantis":
            lo, hi = target.pred_columns[0], target.pred_columns[-1]
            row["dentro_faixa_%"] = 100 * ((g["y"] >= g[lo]) & (g["y"] <= g[hi])).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def group_verdict(preds: dict[str, pd.DataFrame], target: TargetSpec,
                  settings) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    """Modelo com grupos x CONTROLE pelo critério da média do laboratório (um grupo só, sem Holm):
    (diferença por saída, diferença da perda média, aprovado)."""
    alpha = settings["report"]["significance_level"]
    by_output = significance_table(preds, MODEL, [CONTROL], settings, target)
    mean = mean_significance(preds, MODEL, [CONTROL], settings, target)[by_output.columns]
    m = mean.iloc[0]
    approved = bool(m["p_valor"] < alpha and m["diff_media"] < 0 and not significantly_worse(by_output, alpha))
    return by_output, mean, approved


def main() -> None:
    parser = argparse.ArgumentParser(description="Holdout (UMA vez) de um alvo alternativo.")
    parser.add_argument("--alvo", required=True, help="alvo de [targets.<nome>]")
    parser.add_argument("--grupos", default="",
                        help="grupos de features do modelo, ex.: barras ou barras+diario (compara com o controle)")
    parser.add_argument("--force", action="store_true", help="roda de novo mesmo se o holdout deste alvo já rodou")
    add_instrument_argument(parser)
    args = parser.parse_args()
    set_instrument(args.instrumento)

    s = get_settings()
    try:
        target = target_spec(args.alvo)
    except ValueError as e:
        raise SystemExit(str(e))
    groups = experiment_groups(args.grupos) if args.grupos else []
    stage = "holdout_grupos" if groups else "holdout"
    question = f"{target.name} com {args.grupos}" if groups else target.name
    experiment = s["lab"]["experiment_name"]
    check_mlflow(experiment)
    exp = mlflow.get_experiment_by_name(experiment)
    done = mlflow.search_runs([exp.experiment_id],
                              filter_string=f"tags.stage = '{stage}' and tags.alvo = '{target.name}'"
                                            + (f" and tags.grupos = '{args.grupos}'" if groups else ""))
    if len(done) and not args.force:
        raise SystemExit(f"O holdout do alvo {question} já rodou (ver MLflow, experimento {experiment}). "
                         "Ele deve ser usado uma única vez; use --force só se tiver certeza.")

    start, end = holdout_window(s)
    recipe = target.recipe or s["lab"]["recipe"]
    rivals = [r for r in (target.baseline_rivals or s["lab"]["baseline_rivals"]) if r != recipe]
    print(f"Holdout do alvo {question} ({target.kind}, saídas {target.outputs}) | {start:%Y-%m-%d} a "
          f"{end - pd.Timedelta(days=1):%Y-%m-%d} | receita {recipe} | calibração "
          f"{target.calibration_months or 0} meses | walk-forward mensal"
          + (" | modelo com grupos x controle (conjunto base)" if groups else ""))
    preds, shifts = holdout_predictions(load_training_data(groups=groups, target=target), target, s, groups)

    results = {name: evaluate(p, s, target)[0] for name, p in preds.items()}
    sig = significance_table(preds, MODEL, rivals, s, target)
    sig_raw = significance_table(preds, MODEL, [RAW], s, target)
    approved = bool(sig["significativo"].all())
    by_month = monthly_table(preds, rivals, target)
    tags, tables = {}, {}
    if groups:
        vs_control, vs_control_mean, beats_control = group_verdict(preds, target, s)
        by_month_control = monthly_table(preds, [CONTROL], target).drop(columns="melhor_linha_de_base").rename(
            columns={f"{target.loss_name}_linha_de_base": f"{target.loss_name}_controle"})
        tags = {"grupos": args.grupos, "vence_controle_media": str(beats_control)}
        tables = {"significancia_controle.csv": pd.concat([vs_control, vs_control_mean]),
                  "por_mes_controle.csv": by_month_control}

    run_name = f"holdout_{target.name}" + (f"_{args.grupos}" if groups else "")
    with mlflow.start_run(run_name=f"{run_name}_{datetime.now():%Y%m%d-%H%M}"):
        mlflow.set_tags({"stage": stage, "alvo": target.name, "receita": recipe,
                         "calibracao": f"{target.calibration_months or 0}m",
                         "vence_todas_linhas_de_base": str(approved)} | tags)
        mlflow.log_params({"holdout_inicio": str(start.date()), "holdout_fim": s["validation"]["holdout_end"],
                           "meses": preds[MODEL]["fold"].nunique(), "linhas_de_base": str(rivals),
                           "saidas": str(target.outputs)})
        mlflow.log_metrics(results[MODEL])
        for other in [RAW] + rivals + ([CONTROL] if groups else []):
            mlflow.log_metrics({f"{other}.{k}": v for k, v in results[other].items()})
        tables |= {"significancia.csv": sig, "significancia_calibracao.csv": sig_raw, "por_mes.csv": by_month,
                   "previsoes_modelo.csv": preds[MODEL], "deslocamentos_calibracao.csv": shifts}
        log_tables({k: v for k, v in tables.items() if len(v)})

    pd.set_option("display.width", 200)
    loss = target.loss_name
    cols = [f"{loss}_{output_label(k)}" for k in target.outputs] + [f"{loss}_media"]
    print(f"\n=== Holdout: métricas ({loss} menor é melhor) ===")
    print(pd.DataFrame(results).T[cols].to_string(float_format=lambda v: f"{v:.5f}"))
    if target.kind == "quantis":
        calib = pd.DataFrame(results).T.filter(regex=r"^(abaixo_q|dentro_faixa).*_n\d+$")
        print("\n=== Holdout: calibração (fração abaixo de cada quantil; dentro da faixa) ===")
        print(calib.T.to_string(float_format=lambda v: f"{v:.3f}"))
    print("\n=== Holdout: modelo - linhas de base (negativo = modelo melhor; IC 95% por bootstrap de semanas) ===")
    print(sig.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    print("\n=== Holdout: modelo calibrado - sem calibração ===")
    print(sig_raw.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    print("\n=== Holdout: por mês ===")
    print(by_month.to_string(index=False, float_format=lambda v: f"{v:.5f}" if abs(v) < 1 else f"{v:.1f}"))
    print(f"\nVence todas as linhas de base com significância em todas as saídas: {approved}")
    if groups:
        print(f"\n=== Holdout: modelo com {args.grupos} - controle (negativo = grupos ajudaram) ===")
        print(tables["significancia_controle.csv"].to_string(index=False, float_format=lambda v: f"{v:.5f}"))
        print(f"\n=== Holdout: por mês, modelo com {args.grupos} x controle ===")
        print(by_month_control.to_string(index=False, float_format=lambda v: f"{v:.5f}" if abs(v) < 1 else f"{v:.1f}"))
        print(f"\nVence o controle (perda média menor com significância e nenhuma saída significativamente pior): "
              f"{beats_control}")


if __name__ == "__main__":
    main()
