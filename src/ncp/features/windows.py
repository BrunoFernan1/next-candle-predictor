"""Features de janela e de sessão (portadas de src/feature_store/fs_*.sql) e grupos novos G1–G4.

Janelas contam candles (não horas) e atravessam dias. Acumulados "da sessão" reiniciam
a cada dia do calendário do servidor (= sessão do Ger40). Toda janela inclui o candle atual.
"""
import pandas as pd

from ncp.features.candles import PATTERN_FLAGS


def window_features(df: pd.DataFrame, cf: pd.DataFrame, count_windows, return_lags, ref_window) -> pd.DataFrame:
    """df: bronze ordenada; cf: saída de candle_features (mesmo índice)."""
    c = df["close"]
    session = df["datetime"].dt.normalize()
    out = pd.DataFrame(index=df.index)

    out["candle_order"] = session.groupby(session).cumcount() + 1
    for flag in PATTERN_FLAGS:
        out[f"total_{flag}"] = cf[flag].groupby(session).cumsum()
        for w in count_windows:
            out[f"total_{flag}_last_{w}_candles"] = cf[flag].rolling(w, min_periods=w).sum()

    # Saldo do corpo dos candles na sessão (alta soma, baixa subtrai), em % do fechamento
    out["candle_body_size_balance_pct"] = ((c - df["open"]) / c * 100).groupby(session).cumsum()

    out[f"tick_volume_ratio_{ref_window}"] = (
        df["tick_volume"] / df["tick_volume"].rolling(ref_window, min_periods=ref_window).mean()
    )

    # G1: retornos percentuais
    for k in return_lags:
        out[f"return_{k}_pct"] = (c / c.shift(k) - 1) * 100

    # G2: posição do fechamento no range dos últimos candles (0 = mínima, 1 = máxima)
    low_w = df["low"].rolling(ref_window, min_periods=ref_window).min()
    high_w = df["high"].rolling(ref_window, min_periods=ref_window).max()
    out[f"range_position_{ref_window}"] = (c - low_w) / (high_w - low_w)

    # G3: gap de abertura em relação ao fechamento anterior
    out["gap_open_pct"] = (df["open"] / c.shift(1) - 1) * 100

    # G4: calendário (hora do servidor = Europe/Berlin)
    out["hour"] = df["datetime"].dt.hour
    out["weekday"] = df["datetime"].dt.weekday
    return out
