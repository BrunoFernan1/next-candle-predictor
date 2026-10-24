"""Marcadores de estrutura (Brooks) para conferir as regras no gráfico (GET /api/structure).

Usa as MESMAS funções das features (ncp.features.brooks), calculadas sobre a bronze inteira
(as contagens dependem do histórico). Só visualização: nada aqui entra no modelo.
"""
import numpy as np
import pandas as pd

from ncp.config import get_settings
from ncp.features.brooks import bar_features, micro_channel_features, pullback_counts, swing_points


def structure_rows(bronze_df: pd.DataFrame, limit: int) -> dict:
    cfg = get_settings()["features"]
    df = bronze_df.sort_values("datetime").reset_index(drop=True)
    top, bottom = swing_points(df)
    bars = bar_features(df, cfg["reference_window"], cfg["moving_averages"]["ema"],
                        cfg["brooks"]["reversal_min_tail"], cfg["brooks"]["reversal_close_zone"])
    mc = micro_channel_features(df)
    pb = pullback_counts(df)
    ema = df["close"].ewm(span=cfg["moving_averages"]["ema"], adjust=False).mean()

    # micro canal: marca a ÚLTIMA barra do canal (a seguinte é o 1º pullback)
    bull_end = mc["mc_bull_break_after"].shift(-1).fillna(0)
    bear_end = mc["mc_bear_break_after"].shift(-1).fillna(0)
    rows = []
    for i in range(max(0, len(df) - limit), len(df)):
        rows.append({
            "time": df["datetime"][i].strftime("%Y-%m-%d %H:%M:%S"),
            "swing": "topo" if top[i] else "fundo" if bottom[i] else None,
            "h": int(pb["pb_h_signal"][i]), "l": int(pb["pb_l_signal"][i]),
            "h_count": int(pb["pb_h_count"][i]), "l_count": int(pb["pb_l_count"][i]),
            "mc_bull": int(mc["mc_bull_len"][i]), "mc_bear": int(mc["mc_bear_len"][i]),
            "mc_bull_end": int(bull_end[i]), "mc_bear_end": int(bear_end[i]),
            "reversal": int(bars["bar_reversal"][i]),
            "pattern": "ioi" if bars["bar_ioi"][i] else "ii" if bars["bar_ii"][i] else "oo" if bars["bar_oo"][i] else None,
            "ema_gap": None if np.isnan(bars["bar_ema_gap_bars"][i]) else int(bars["bar_ema_gap_bars"][i]),
            "ema": float(ema[i]),
        })
    ends = pd.concat([mc["mc_bull_break_after"], mc["mc_bear_break_after"]])
    ends = ends[ends > 0]
    return {"rows": rows,
            # padrão do filtro de micro canais = percentil 90 dos canais encerrados (medido, não escolhido)
            "mc_default_min": int(np.quantile(ends, 0.9)) if len(ends) else 1}
