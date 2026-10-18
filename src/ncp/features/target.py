"""Targets: close[t+n] > close[t] (empate/queda = 0).

Fica vazio (NaN) quando t+n não existe ainda ou cai em outra semana (segunda a domingo)
em relação a t — o gap do fim de semana é outro fenômeno. A pausa noturna é mantida.
"""
import numpy as np
import pandas as pd


def target_column(n: int) -> str:
    return f"target_{n}"


def build_targets(df: pd.DataFrame, horizons) -> pd.DataFrame:
    """df: bronze ordenada por datetime (datetime, close)."""
    week = df["datetime"].dt.to_period("W-SUN")
    out = pd.DataFrame(index=df.index)
    for n in horizons:
        future_close = df["close"].shift(-n)
        same_week = week.shift(-n) == week
        valid = future_close.notna() & same_week
        out[target_column(n)] = np.where(valid, (future_close > df["close"]).astype(float), np.nan)
    return out
