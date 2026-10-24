"""Guia Desempenho: métricas do champion FORA DA AMOSTRA, de duas fontes.

- registrado: previsões que o app mostrou ao vivo (tabela predictions_*), da versão carregada.
- reconstruído: previsões do mesmo modelo para TODOS os candles fechados depois de `treinado_ate`,
  calculadas na hora com as features da base inteira (como no treino). Nada é gravado.
  Onde há previsão registrada, a diferença entre as duas mede o skew treino/ao vivo.

Linha de base (`performance.baseline`): treinada só com dados até `treinado_ate`, ou seja,
com a mesma informação que o modelo tinha.

Intervalo e veredito da diferença só com pelo menos MIN_WEEKS semanas (aprovado em 2026-10-24): com uma
semana só, a reamostragem por semanas não varia e o "intervalo" seria um ponto.
"""
import math

import numpy as np
import pandas as pd

from ncp.config import get_settings
from ncp.data import bronze
from ncp.features.target import target_column
from ncp.live import predictions
from ncp.live.model_loader import LiveModel
from ncp.training.dataset import load_training_data, model_features
from ncp.training.metrics import (block_bootstrap_diff, calibration_table, coverage_by_thresholds,
                                  probability_metrics, row_logloss)
from ncp.training.run_baselines import fit_model, prediction_frame, scheme_from_name, week_block

SOURCES = ("reconstruido", "registrado")
MIN_WEEKS = 2   # bootstrap por semanas precisa de pelo menos 2 semanas para variar


def clean(obj):
    """NaN/inf -> None (JSON válido), recursivo."""
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return None if not math.isfinite(obj) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def reconstruct(model: LiveModel, data: pd.DataFrame, after: pd.Timestamp) -> pd.DataFrame:
    """datetime + prob_up_<n> para cada candle > after (com as L-1 linhas anteriores como histórico)."""
    pos = np.flatnonzero(data["datetime"].to_numpy() > np.datetime64(after))
    if not len(pos):
        return pd.DataFrame({"datetime": pd.Series(dtype="datetime64[ns]")}
                            | {f"prob_up_{n}": pd.Series(dtype=float) for n in get_settings()["target"]["horizons"]})
    rows = data.iloc[max(0, pos[0] - (model.sequence_length - 1)):]
    out = model.predict_all(rows)
    out.insert(0, "datetime", rows.loc[out.index, "datetime"].to_numpy())
    return out[out["datetime"] > after].reset_index(drop=True)


def registered(engine, table: str, version: str, horizons) -> pd.DataFrame:
    """datetime + prob_up_<n> das previsões gravadas ao vivo por essa versão."""
    df = predictions.read_predictions(engine, table)
    df = df[df["model_version"].astype(str) == str(version)]
    return df.rename(columns={"candle_datetime": "datetime"})[["datetime"] + [f"prob_up_{n}" for n in horizons]]


def long_frame(probs: pd.DataFrame, data: pd.DataFrame, horizons) -> pd.DataFrame:
    """Uma linha por candle e horizonte, só onde o resultado já é conhecido (target existe)."""
    merged = probs.merge(data, on="datetime", how="inner")
    parts = []
    for n in horizons:
        te = merged[merged[target_column(n)].notna()]
        parts.append(prediction_frame(te, te[f"prob_up_{n}"].to_numpy(), n, "fora_da_amostra")
                     .assign(idx=te["_pos"].to_numpy()))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def baseline_models(data: pd.DataFrame, cutoff: pd.Timestamp, combo: str, horizons, purge: int, feats) -> dict:
    """Linha de base treinada só com o que existia até `cutoff` (os últimos `purge` candles saem:
    seus targets olham para depois do corte)."""
    train = data[data["datetime"] <= cutoff]
    train = train.iloc[: max(0, len(train) - purge)]
    model_name, scheme_name = combo.split("__")
    return {n: fit_model(model_name, scheme_from_name(scheme_name), train, n, feats, cutoff) for n in horizons}


def horizon_report(g: pd.DataFrame, thresholds: dict, settings: dict) -> dict:
    if not len(g):
        return {"n": 0}
    rep = settings["report"]
    alpha = rep["significance_level"]
    y, p, pb = g["y"].to_numpy(), g["p"].to_numpy(), g["p_base"].to_numpy()
    hit = np.where(p > 0.5, y == 1, y == 0)
    ll_m, ll_b = row_logloss(y, p), row_logloss(y, pb)
    weeks = int(week_block(g["datetime"]).nunique())
    diff = block_bootstrap_diff(ll_m, ll_b, week_block(g["datetime"]), rep["bootstrap_resamples"])
    if weeks < MIN_WEEKS:
        diff |= {"ic95_inf": None, "ic95_sup": None, "p_valor": None}
    return {
        "n": int(len(g)),
        "semanas": weeks,
        "modelo": probability_metrics(y, p) | {"acerto": float(hit.mean())},
        "linha_de_base": probability_metrics(y, pb),
        # mesma regra do treino: p_valor = fração das reamostragens em que o modelo NÃO é melhor
        "diferenca": diff | {"significativo_melhor": diff["p_valor"] is not None and diff["p_valor"] < alpha
                                                     and diff["diff_media"] < 0,
                             "significativo_pior": diff["p_valor"] is not None and diff["p_valor"] > 1 - alpha
                                                   and diff["diff_media"] > 0},
        "cobertura": coverage_by_thresholds(y, p, g["close"], g["future_close"], g["cost_points"],
                                            thresholds).to_dict("records"),
        "calibracao": calibration(y, p, rep["calibration_bins"]),
    }


def calibration(y, p, bins: int) -> list[dict]:
    try:
        return calibration_table(y, p, bins).to_dict("records")
    except ValueError:   # poucas previsões ou todas iguais: não há faixas
        return []


def evolution(frame: pd.DataFrame) -> dict:
    """Diferença ACUMULADA de log-loss (modelo - linha de base) semana a semana, por horizonte.
    Abaixo de zero = modelo melhor até ali."""
    out = {}
    for n, g in frame.groupby("horizon"):
        d = pd.DataFrame({"week": pd.to_datetime(g["datetime"]).dt.to_period("W-SUN").dt.start_time,
                          "d": row_logloss(g["y"], g["p"]) - row_logloss(g["y"], g["p_base"])})
        weekly = d.groupby("week")["d"].agg(["sum", "size"])
        cum = weekly["sum"].cumsum() / weekly["size"].cumsum()   # média acumulada até a semana
        out[str(n)] = [{"time": w.strftime("%Y-%m-%d"), "value": float(v)} for w, v in cum.items()]
    return out


def skew_check(rec: pd.DataFrame, reg: pd.DataFrame, horizons, tol: float) -> dict:
    both = reg.merge(rec, on="datetime", suffixes=("_reg", "_rec"))
    if both.empty:
        return {"n": 0, "ok": None, "max_diff": None}
    diffs = {str(n): float(np.abs(both[f"prob_up_{n}_reg"] - both[f"prob_up_{n}_rec"]).max()) for n in horizons}
    worst = max(diffs.values())
    return {"n": int(len(both)), "ok": worst <= tol, "max_diff": worst, "por_horizonte": diffs, "tolerancia": tol}


def compute(model: LiveModel, engine=None, data: pd.DataFrame | None = None) -> dict:
    s = get_settings()
    horizons, perf = s["target"]["horizons"], s["performance"]
    engine = engine or bronze.get_engine()
    table = predictions.predictions_table(s["market"]["symbol"], s["market"]["timeframe"])
    predictions.ensure_table(engine, table, horizons)
    if data is None:
        data = load_training_data(bronze.read_bronze(engine, bronze.bronze_table(s["market"]["symbol"],
                                                                                 s["market"]["timeframe"])))
    data = data.assign(_pos=np.arange(len(data)))
    cutoff = pd.Timestamp(model.trained_until)
    feats = model_features(data)
    base = baseline_models(data, cutoff, perf["baseline"], horizons, s["validation"]["purge_candles"], feats)

    rec = reconstruct(model, data, cutoff)
    reg = registered(engine, table, model.version, horizons)
    report = {
        "versao": model.version, "treinado_ate": model.trained_until, "receita": model.recipe,
        "vantagem_comprovada": model.proven_edge, "linha_de_base": perf["baseline"],
        "dados_ate": data["datetime"].max().strftime("%Y-%m-%d %H:%M:%S"),
        "previsoes": {"reconstruido": int(len(rec)), "registrado": int(len(reg))},
        "skew": skew_check(rec, reg, horizons, perf["skew_tolerance"]),
        "referencia": model.reference, "fontes": {},
    }
    for name, probs in (("reconstruido", rec), ("registrado", reg)):
        frame = long_frame(probs, data, horizons)
        if frame.empty:
            report["fontes"][name] = {"horizontes": {str(n): {"n": 0} for n in horizons}, "evolucao": {}}
            continue
        frame["p_base"] = np.nan
        for n in horizons:
            sel = frame["horizon"] == n
            rows = data.iloc[frame.loc[sel, "idx"].to_numpy()]
            frame.loc[sel, "p_base"] = base[n].predict_up(rows[feats])
        report["fontes"][name] = {
            "horizontes": {str(n): horizon_report(frame[frame["horizon"] == n], model.thresholds.get(n, {}), s)
                           for n in horizons},
            "evolucao": evolution(frame),
        }
    return clean(report)
