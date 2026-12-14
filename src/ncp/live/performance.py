"""Guia Desempenho: métricas do champion FORA DA AMOSTRA, de duas fontes.

- registrado: previsões que o app mostrou ao vivo (tabela predictions_*), da versão carregada.
- reconstruído: previsões do mesmo modelo para TODOS os candles fechados depois de `treinado_ate`,
  calculadas na hora com as features da base inteira (como no treino). Nada é gravado.
  Onde há previsão registrada, a diferença entre as duas mede o skew treino/ao vivo.

Linha de base (`performance.baseline`): treinada só com dados até `treinado_ate`, ou seja,
com a mesma informação que o modelo tinha.

Intervalo e veredito da diferença só com pelo menos MIN_WEEKS semanas (aprovado em 2026-10-24): com uma
semana só, a reamostragem por semanas não varia e o "intervalo" seria um ponto.

"Semana" aqui é o período de `ncp.training.run_baselines.periods`: no GOLD D1 (`report.bootstrap_block = "M"`) é o mês, e os
campos `semanas`, `por_semana` e `semana` contam meses; `periodo` diz qual é, para os textos da tela.

Custo (desde 2026-12-11): as features das previsões reconstruídas saem só do trecho desde `window_candles` antes de
`treinado_ate` (`performance.window_lookbacks` x `live.features_lookback`), não da bronze inteira; a linha de base é
treinada UMA vez por versão (os dados até `treinado_ate` não mudam) e guardada na cópia local do modelo
(`cached_baselines`). Antes, a guia do BTCUSD M5 refazia tudo a cada candle: 17,8 s e +2,1 GB (direção), 32,6 s e
+3,6 GB (formato do candle). Mesmo relatório, conferido nos 2 instrumentos.
"""
import math
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from ncp.config import get_settings
from ncp.data import bronze
from ncp.data.quality import timeframe_hours
from ncp.features.target import target_column
from ncp.live import predictions, scorecard
from ncp.live.model_loader import LiveModel
from ncp.training.dataset import load_training_data, model_features
from ncp.training.metrics import (block_bootstrap_diff, calibration_table, coverage_by_thresholds, hit_rate,
                                  probability_metrics, row_logloss)
from ncp.training.run_baselines import (fit_model, periods, prediction_frame, scheme_from_name, trade_cost,
                                        week_block)

SOURCES = ("reconstruido", "registrado")
MIN_WEEKS = 2   # bootstrap por semanas precisa de pelo menos 2 semanas para variar
# linhas de base que só leem colunas do conjunto base ou do alvo (treino sem os grupos opcionais de features)
NAIVE_BASELINES = {"taxa_constante", "persistencia", "quantil_constante", "amplitude_anterior", "amplitude_media",
                   "amplitude_hora"}
CACHE_DIR = "linhas_de_base"    # na pasta da cópia local do modelo
_baselines: dict = {}


def candles_per_day() -> int:
    return int(round(24 / timeframe_hours(get_settings()["market"]["timeframe"])))


def window_candles(target=None) -> int:
    """Candles lidos antes do corte para as previsões reconstruídas: `performance.window_lookbacks` x
    `live.features_lookback` e, com a referência sazonal do alvo, pelo menos os dias dela."""
    s = get_settings()
    n = int(s["performance"]["window_lookbacks"] * s["live"]["features_lookback"])
    if target is not None and target.seasonal_days:
        n = max(n, (target.seasonal_days + 2) * candles_per_day())
    return n


def oos_data(engine, table: str, cutoff: pd.Timestamp, first_registered=None, groups=(), target=None) -> pd.DataFrame:
    """Dataset das previsões fora da amostra: do corte (ou da 1ª previsão gravada, se anterior) até o fim, com
    `window_candles` candles antes para as features."""
    start = cutoff if first_registered is None else min(cutoff, pd.Timestamp(first_registered))
    return load_training_data(bronze.read_bronze_range(engine, table, start=start, before=window_candles(target)),
                              groups=groups, target=target)


def baseline_data(engine, table: str, cutoff: pd.Timestamp, groups=(), target=None) -> pd.DataFrame:
    """Dataset de treino da linha de base: de `market.train_start` (com `window_candles` de aquecimento antes) até o
    corte, mais 1 dia depois para os alvos dos últimos candles (que a purga tira do treino)."""
    s = get_settings()
    return load_training_data(bronze.read_bronze_range(engine, table, start=pd.Timestamp(s["market"]["train_start"]),
                                                       end=cutoff, before=window_candles(target),
                                                       after=candles_per_day() + s["validation"]["purge_candles"]),
                              groups=groups, target=target)


def cached_baselines(model, key: tuple, fit) -> dict:
    """Linhas de base de uma versão: memória + arquivo em <cópia local>/linhas_de_base/ (chave conferida ao ler). Sem
    `model.path` (testes), treina sempre."""
    if not getattr(model, "path", None):
        return fit()
    mem = (model.path, *key)
    if mem in _baselines:
        return _baselines[mem]
    path = Path(model.path) / CACHE_DIR / ("_".join(str(k) for k in key[:2]).replace(":", "-") + ".pkl")
    try:
        stored = pickle.loads(path.read_bytes())
        models = stored["models"] if stored.get("key") == key else None
    except (OSError, pickle.UnpicklingError, EOFError, AttributeError, KeyError, TypeError):
        models = None
    if models is None:
        models = fit()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_bytes(pickle.dumps({"key": key, "models": models}))
            tmp.replace(path)
        except OSError:
            pass
    _baselines[mem] = models
    return models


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
    ll_m, ll_b = row_logloss(y, p), row_logloss(y, pb)
    weeks = int(week_block(g["datetime"]).nunique())
    diff = block_bootstrap_diff(ll_m, ll_b, week_block(g["datetime"]), rep["bootstrap_resamples"])
    if weeks < MIN_WEEKS:
        diff |= {"ic95_inf": None, "ic95_sup": None, "p_valor": None}
    return {
        "n": int(len(g)),
        "semanas": weeks,
        "modelo": probability_metrics(y, p) | {"acerto": hit_rate(y, p)},
        "linha_de_base": probability_metrics(y, pb) | {"acerto": hit_rate(y, pb)},
        # mesma regra do treino: p_valor = fração das reamostragens em que o modelo NÃO é melhor
        "diferenca": diff | {"significativo_melhor": diff["p_valor"] is not None and diff["p_valor"] < alpha
                                                     and diff["diff_media"] < 0,
                             "significativo_pior": diff["p_valor"] is not None and diff["p_valor"] > 1 - alpha
                                                   and diff["diff_media"] > 0},
        "cobertura": coverage_by_thresholds(y, p, g["close"], g["future_close"], trade_cost(g),
                                            thresholds, week_block(g["datetime"]),
                                            rep["bootstrap_resamples"]).to_dict("records"),
        "calibracao": calibration(y, p, rep["calibration_bins"]),
    }


def calibration(y, p, bins: int) -> list[dict]:
    try:
        return calibration_table(y, p, bins).to_dict("records")
    except ValueError:   # poucas previsões ou todas iguais: não há faixas
        return []


def period_name() -> str:
    """Período dos relatórios do instrumento, para os textos da tela: "semana" ou "mes"."""
    return "mes" if get_settings()["report"].get("bootstrap_block") == "M" else "semana"


def weekly(frame: pd.DataFrame) -> list[dict]:
    """Acerto do modelo e do chute em cada semana (mês no GOLD D1) ISOLADA (todos os horizontes juntos)."""
    out = []
    for w, g in frame.groupby(periods(frame["datetime"])):
        y = g["y"].to_numpy()
        out.append({"semana": w.start_time.strftime("%Y-%m-%d"), "n": int(g["datetime"].nunique()),
                    "acerto": hit_rate(y, g["p"].to_numpy()), "acerto_base": hit_rate(y, g["p_base"].to_numpy())})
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
    cutoff = pd.Timestamp(model.trained_until)
    purge = s["validation"]["purge_candles"]
    reg = registered(engine, table, model.version, horizons)

    def fit(train_data):
        return baseline_models(train_data, cutoff, perf["baseline"], horizons, purge, model_features(train_data))

    if data is None:      # app: só o trecho fora da amostra; linha de base uma vez por versão
        btable = bronze.bronze_table(s["market"]["symbol"], s["market"]["timeframe"])
        data = oos_data(engine, btable, cutoff, reg["datetime"].min() if len(reg) else None)
        key = ("direcao", perf["baseline"], str(cutoff), purge, tuple(horizons), s["market"]["train_start"])
        base = cached_baselines(model, key, lambda: fit(baseline_data(engine, btable, cutoff)))
    else:
        base = fit(data)
    data = data.assign(_pos=np.arange(len(data)))
    feats = model_features(data)

    rec = reconstruct(model, data, cutoff)
    report = {
        "versao": model.version, "treinado_ate": model.trained_until, "receita": model.recipe,
        "vantagem_comprovada": model.proven_edge, "linha_de_base": perf["baseline"],
        "periodo": period_name(), "custo": "spread_swap" if "swap_buy_points" in s["market"] else "spread",
        "regra_simples": model.simple_rule, "sempre": model.always,
        "dados_ate": data["datetime"].max().strftime("%Y-%m-%d %H:%M:%S"),
        "previsoes": {"reconstruido": int(len(rec)), "registrado": int(len(reg))},
        "skew": skew_check(rec, reg, horizons, perf["skew_tolerance"]),
        "referencia": model.reference, "fontes": {},
    }
    for name, probs in (("reconstruido", rec), ("registrado", reg)):
        frame = long_frame(probs, data, horizons)
        if frame.empty:
            report["fontes"][name] = {"horizontes": {str(n): {"n": 0} for n in horizons}, "por_semana": []}
            continue
        frame["p_base"] = np.nan
        for n in horizons:
            sel = frame["horizon"] == n
            rows = data.iloc[frame.loc[sel, "idx"].to_numpy()]
            frame.loc[sel, "p_base"] = base[n].predict_up(rows[feats])
        report["fontes"][name] = {
            "horizontes": {str(n): horizon_report(frame[frame["horizon"] == n], model.thresholds.get(n, {}), s)
                           for n in horizons},
            "por_semana": weekly(frame),
        }
    report = clean(report)
    return report | {"nota": scorecard.direction_card(report, model.tags, model.proven_edge, s)}
