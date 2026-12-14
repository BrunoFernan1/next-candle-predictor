"""Guia Desempenho do formato do candle (etapa 7c): métricas do champion do formato FORA DA AMOSTRA.

As mesmas duas fontes da direção (ncp.live.performance):
- reconstruído: previsões do mesmo modelo para TODOS os candles fechados depois de `treinado_ate`, calculadas
  na hora com as features da base inteira (como no treino). Nada é gravado.
- registrado: previsões que o app gravou ao vivo (predictions_<símbolo>_<tf>_<alvo>), da versão carregada.
Onde as duas existem, a diferença mede o skew treino/ao vivo.

Linha de base `performance.candle_baseline` (sazonal), treinada só com dados até `treinado_ate`. Perda =
pinball (média dos quantis); também cobertura da faixa, fração abaixo de cada quantil e erros em pontos.
"""
import numpy as np
import pandas as pd

from ncp.config import get_settings
from ncp.data import bronze
from ncp.features.build import groups_of
from ncp.features.target import output_label, target_column, target_spec
from ncp.live import candle_predictions, scorecard
from ncp.live.model_loader import LiveCandleModel
from ncp.live.performance import (MIN_WEEKS, NAIVE_BASELINES, baseline_data, cached_baselines, clean, oos_data,
                                  period_name)
from ncp.training.dataset import model_features, purge_candles
from ncp.training.metrics import block_bootstrap_diff, pinball, quantile_metrics
from ncp.training.pyfunc_model import shape_column
from ncp.training.run_baselines import fit_model, model_columns, periods, scheme_from_name, week_block

SOURCES = ("reconstruido", "registrado")


def reconstruct(model: LiveCandleModel, data: pd.DataFrame, after: pd.Timestamp) -> pd.DataFrame:
    """datetime + <saída>_q<q> para cada candle > after."""
    rows = data[data["datetime"] > after]
    if rows.empty:
        return pd.DataFrame({"datetime": pd.Series(dtype="datetime64[ns]")})
    out = model.predict_all(rows)
    out.insert(0, "datetime", rows.loc[out.index, "datetime"].to_numpy())
    return out.reset_index(drop=True)


def registered(engine, table: str, model: LiveCandleModel) -> pd.DataFrame:
    """datetime + <saída>_q<q> das previsões gravadas ao vivo pela versão carregada."""
    df = candle_predictions.read_predictions(engine, table)
    df = df[df["model_version"].astype(str) == str(model.version)]
    cols = {candle_predictions.q_col(o, q): shape_column(o, q) for o in model.outputs for q in model.quantiles}
    return df.rename(columns={"candle_datetime": "datetime"} | cols)[["datetime"] + list(cols.values())]


def output_frame(preds: pd.DataFrame, data: pd.DataFrame, target, output: str) -> pd.DataFrame:
    """Uma saída: datetime, y, colunas de quantil (target.pred_columns), close e a posição na base,
    só onde o valor real já é conhecido."""
    cols = {shape_column(output, q): qc for q, qc in zip(target.quantiles, target.pred_columns)}
    merged = preds[["datetime"] + list(cols)].merge(data[["datetime", target_column(output), "close", "_pos"]],
                                                    on="datetime", how="inner")
    merged = merged[merged[target_column(output)].notna()]
    return merged.rename(columns=cols | {target_column(output): "y"}).reset_index(drop=True)


def baseline_models(data: pd.DataFrame, cutoff: pd.Timestamp, combo: str, target, feats) -> dict:
    """Linha de base treinada só com o que existia até `cutoff` (sem os últimos candles da purga)."""
    train = data[data["datetime"] <= cutoff]
    train = train.iloc[: max(0, len(train) - purge_candles(target))]
    model_name, scheme_name = combo.split("__")
    return {o: fit_model(model_name, scheme_from_name(scheme_name), train, o, feats, cutoff, target)
            for o in target.outputs}


def points(frame: pd.DataFrame, Q: np.ndarray) -> dict:
    """Erros em pontos do índice: |real - mediana| e largura da faixa (primeiro ao último quantil)."""
    k = frame["close"].to_numpy() / 100
    mid = Q.shape[1] // 2
    return {"erro_mediana_pts": float(np.mean(np.abs(frame["y"].to_numpy() - Q[:, mid]) * k)),
            "largura_pts": float(np.mean((Q[:, -1] - Q[:, 0]) * k))}


def output_report(g: pd.DataFrame, base_Q: np.ndarray, target, settings) -> dict:
    if not len(g):
        return {"n": 0}
    rep = settings["report"]
    alpha = rep["significance_level"]
    y, Q = g["y"].to_numpy(), g[target.pred_columns].to_numpy()
    weeks = int(week_block(g["datetime"]).nunique())
    diff = block_bootstrap_diff(pinball(y, Q, target.quantiles), pinball(y, base_Q, target.quantiles),
                                week_block(g["datetime"]), rep["bootstrap_resamples"])
    if weeks < MIN_WEEKS:   # uma semana só: a reamostragem por semanas não varia (intervalo e teste não existem)
        diff |= {"ic95_inf": None, "ic95_sup": None, "p_valor": None}
    return {
        "n": int(len(g)),
        "semanas": weeks,
        "modelo": quantile_metrics(y, Q, target.quantiles) | points(g, Q),
        "linha_de_base": quantile_metrics(y, base_Q, target.quantiles) | points(g, base_Q),
        "diferenca": diff | {"significativo_melhor": diff["p_valor"] is not None and diff["p_valor"] < alpha
                                                     and diff["diff_media"] < 0,
                             "significativo_pior": diff["p_valor"] is not None and diff["p_valor"] > 1 - alpha
                                                   and diff["diff_media"] > 0},
    }


def approved_losses(frames: dict, target, approved) -> pd.DataFrame:
    """Uma linha por candle de referência e saída mostrada no app: horizonte, pinball do modelo e do método simples e
    se o real ficou dentro de cada faixa."""
    parts = []
    for o, (g, base_Q) in frames.items():
        if o not in approved or not len(g):
            continue
        y, Q = g["y"].to_numpy(), g[target.pred_columns].to_numpy()
        parts.append(pd.DataFrame({
            "datetime": g["datetime"].to_numpy(), "n": int(o.rpartition("_")[2]),
            "perda": pinball(y, Q, target.quantiles), "perda_base": pinball(y, base_Q, target.quantiles),
            "dentro": (y >= Q[:, 0]) & (y <= Q[:, -1])}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def gain(g: pd.DataFrame) -> float:
    """Quanto o erro (pinball) é menor que o do método simples: 0,08 = 8% menor; negativo = maior."""
    return float(1 - g["perda"].mean() / g["perda_base"].mean())


def candle_reports(losses: pd.DataFrame, reports: dict, horizons, settings) -> dict:
    """Por candle previsto (t+n), com a média das suas saídas: dentro da faixa, ganho sobre o método simples e o teste
    por semanas. `saidas_piores` = saídas significativamente piores (critério da média do laboratório)."""
    rep = settings["report"]
    alpha, out = rep["significance_level"], {}
    for n in horizons:
        g = losses[losses["n"] == n] if len(losses) else losses
        if not len(g):
            out[str(n)] = {"n": 0}
            continue
        blocks = week_block(g["datetime"])
        weeks = int(blocks.nunique())
        d = block_bootstrap_diff(g["perda"], g["perda_base"], blocks, rep["bootstrap_resamples"])
        p = d["p_valor"] if weeks >= MIN_WEEKS else None
        out[str(n)] = {
            "n": int(g["datetime"].nunique()), "semanas": weeks, "dentro": float(g["dentro"].mean()), "ganho": gain(g),
            "diferenca": {"p_valor": p, "significativo_melhor": p is not None and p < alpha and d["diff_media"] < 0,
                          "significativo_pior": p is not None and p > 1 - alpha and d["diff_media"] > 0},
            "saidas_piores": [o for o, r in reports.items()
                              if int(o.rpartition("_")[2]) == n and r["n"] and r["diferenca"]["significativo_pior"]]}
    return out


def weekly(losses: pd.DataFrame) -> list[dict]:
    """Cada semana (mês no GOLD D1) ISOLADA, com todas as saídas mostradas: dentro da faixa e ganho sobre o método
    simples."""
    if not len(losses):
        return []
    weeks = periods(losses["datetime"])
    return [{"semana": w.start_time.strftime("%Y-%m-%d"), "n": int(g["datetime"].nunique()),
             "dentro": float(g["dentro"].mean()), "ganho": gain(g)} for w, g in losses.groupby(weeks)]


def skew_check(rec: pd.DataFrame, reg: pd.DataFrame, columns, tol: float) -> dict:
    both = reg.merge(rec, on="datetime", suffixes=("_reg", "_rec"))
    if both.empty:
        return {"n": 0, "ok": None, "max_diff": None}
    worst = max(float(np.abs(both[f"{c}_reg"] - both[f"{c}_rec"]).max()) for c in columns)
    return {"n": int(len(both)), "ok": worst <= tol, "max_diff": worst, "tolerancia": tol}


def compute(model: LiveCandleModel, engine=None, data: pd.DataFrame | None = None) -> dict:
    s = get_settings()
    perf = s["performance"]
    target = target_spec(model.target)
    engine = engine or bronze.get_engine()
    table = candle_predictions.candle_table(s["market"]["symbol"], s["market"]["timeframe"], model.target)
    candle_predictions.ensure_table(engine, table, model.outputs, model.quantiles)
    cutoff = pd.Timestamp(model.trained_until)
    groups = groups_of(model.feature_columns)
    reg = registered(engine, table, model)

    def fit(train_data):
        return baseline_models(train_data, cutoff, perf["candle_baseline"], target, model_features(train_data))

    if data is None:      # app: só o trecho fora da amostra; linha de base uma vez por versão (ver ncp.live.performance)
        btable = bronze.bronze_table(s["market"]["symbol"], s["market"]["timeframe"])
        data = oos_data(engine, btable, cutoff, reg["datetime"].min() if len(reg) else None, groups, target)
        base_groups = () if perf["candle_baseline"].split("__")[0] in NAIVE_BASELINES else groups
        key = (f"formato:{target.name}", perf["candle_baseline"], str(cutoff), purge_candles(target),
               tuple(target.outputs), tuple(target.quantiles), tuple(base_groups), s["market"]["train_start"])
        base = cached_baselines(model, key, lambda: fit(baseline_data(engine, btable, cutoff, base_groups, target)))
    else:
        base = fit(data)
    data = data.assign(_pos=np.arange(len(data)))
    feats = model_features(data)

    rec = reconstruct(model, data, cutoff)
    columns = [shape_column(o, q) for o in model.outputs for q in model.quantiles]
    report = {
        "versao": model.version, "treinado_ate": model.trained_until, "receita": model.recipe,
        "vantagem_comprovada": model.proven_edge, "linha_de_base": perf["candle_baseline"],
        "periodo": period_name(), "criterio_media": model.by_mean,
        "calibracao_periodo": model.tags.get("calibracao_periodo"), "alvo": model.target,
        "saidas": [{"saida": o, "rotulo": output_label(o), "componente": o.rpartition("_")[0],
                    "n": int(o.rpartition("_")[2]), "aprovada": o in model.approved_outputs} for o in model.outputs],
        "quantis": model.quantiles,
        "dados_ate": data["datetime"].max().strftime("%Y-%m-%d %H:%M:%S"),
        "previsoes": {"reconstruido": int(len(rec)), "registrado": int(len(reg))},
        "skew": skew_check(rec, reg, columns, perf["skew_tolerance"]),
        "referencia": model.reference, "fontes": {},
    }
    for name, preds in (("reconstruido", rec), ("registrado", reg)):
        frames = {}
        for o in model.outputs:
            g = output_frame(preds, data, target, o) if len(preds) else pd.DataFrame()
            if len(g):
                rows = data.iloc[g["_pos"].to_numpy()]
                base_Q = base[o].predict_matrix(rows[model_columns(base[o], feats)])
            else:
                base_Q = np.empty((0, len(target.quantiles)))
            frames[o] = (g, base_Q)
        outputs = {o: output_report(g, base_Q, target, s) for o, (g, base_Q) in frames.items()}
        losses = approved_losses(frames, target, model.approved_outputs)
        shown = {o: r for o, r in outputs.items() if o in model.approved_outputs}
        report["fontes"][name] = {
            "saidas": outputs,
            "candles": candle_reports(losses, shown, sorted({int(o.rpartition("_")[2]) for o in shown}), s),
            "por_semana": weekly(losses),
        }
    report = clean(report)
    return report | {"nota": scorecard.shape_card(report, model.tags, s)}
