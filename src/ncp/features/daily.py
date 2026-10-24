"""Grupo "diario" (G6): contexto do dia anterior e do dia atual até o candle (colunas `day_*`).

Dia = dia do calendário do servidor (= sessão do Ger40). "Dia anterior" = último dia com candles.
Distâncias em % do fechamento do candle (negativa = fechamento abaixo do nível).
"""
import pandas as pd


def daily_features(df: pd.DataFrame) -> pd.DataFrame:
    """df: bronze H1 ordenada."""
    c = df["close"]
    day = df["datetime"].dt.normalize()
    g = df.groupby(day)
    days = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                         "close": g["close"].last()})
    prev = days.shift(1)
    prev2_close = days["close"].shift(2)
    p = prev.reindex(day).set_axis(df.index)
    p2_close = prev2_close.reindex(day).set_axis(df.index)
    day_open = g["open"].transform("first")
    high_so_far = g["high"].cummax()
    low_so_far = g["low"].cummin()

    out = pd.DataFrame(index=df.index)
    out["day_prev_high_dist_pct"] = (c - p["high"]) / c * 100
    out["day_prev_low_dist_pct"] = (c - p["low"]) / c * 100
    out["day_prev_close_dist_pct"] = (c - p["close"]) / c * 100
    out["day_open_dist_pct"] = (c - day_open) / c * 100
    out["day_gap_pct"] = (day_open / p["close"] - 1) * 100
    out["day_prev_range_pct"] = (p["high"] - p["low"]) / p["close"] * 100
    out["day_prev_return_pct"] = (p["close"] / p2_close - 1) * 100
    span = high_so_far - low_so_far
    out["day_range_position"] = ((c - low_so_far) / span).where(span > 0)
    return out
