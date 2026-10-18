"""Features de cada candle (portadas de data/trans_silver.sql).

Diferenças em relação à SQL antiga:
- o candle anterior é o candle anterior da série (atravessa dias), não ele mesmo no 1º do dia;
- tamanhos em % do fechamento (o nível do índice dobrou no período, pontos não são comparáveis);
- proporções valem 0 quando máxima == mínima.
"""
import numpy as np
import pandas as pd

PATTERN_FLAGS = ["bullish", "bearish", "doji", "inside", "outside", "reverse", "trend"]


def candle_features(df: pd.DataFrame) -> pd.DataFrame:
    """df: bronze ordenada por datetime (open, high, low, close)."""
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    size = h - l
    body = (c - o).abs()
    has_range = size > 0

    bullish = c > o
    bearish = c < o
    prev_high, prev_low = h.shift(1), l.shift(1)
    prev_bullish = bullish.shift(1, fill_value=False)
    prev_bearish = bearish.shift(1, fill_value=False)

    out = pd.DataFrame(index=df.index)
    out["bullish"] = bullish.astype(int)
    out["bearish"] = bearish.astype(int)
    out["doji"] = (c == o).astype(int)
    out["inside"] = ((h <= prev_high) & (l >= prev_low)).astype(int)
    out["outside"] = ((h > prev_high) & (l < prev_low)).astype(int)
    out["reverse"] = (
        (bullish & ~prev_bullish & (c >= prev_high)) | (bearish & ~prev_bearish & (c <= prev_low))
    ).astype(int)
    out["trend"] = (
        (bullish & prev_bullish & (l >= prev_low)) | (bearish & prev_bearish & (h <= prev_high))
    ).astype(int)

    out["candle_size_pct"] = size / c * 100
    out["candle_body_size_pct"] = body / c * 100
    out["candle_body_percentage"] = np.where(has_range, body / size.where(has_range), 0.0)
    force = np.select(
        [bullish, bearish],
        [1.0 - (h - c) / size.where(has_range), 1.0 - (c - l) / size.where(has_range)],
        default=0.0,
    )
    out["directional_force_percentage"] = np.where(has_range, force, 0.0)
    return out
