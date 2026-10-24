"""Grupos de outros ativos (pacote 2, colunas `xa_<grupo>_<símbolo>_*`), aprovados em 2026-10-24.

No candle H1 t do Ger40 usa o candle H1 do ativo que COMEÇA em t (fecha junto, t + 1h; todos os
símbolos estão no mesmo relógio do servidor). Sem esse candle, as features ficam vazias (sem
preencher com valor antigo). Por ativo:
- retornos de k candles do próprio ativo (k = features.return_lags), em %;
- retorno desde o candle anterior do Ger40 (1 h no meio da sessão; no 1º candle do dia cobre a pausa
  noturna e, na segunda, o fim de semana), em %;
- força relativa: retorno do Ger40 no mesmo intervalo menos o do ativo, em pontos percentuais.
"""
import pandas as pd

from ncp.config import get_settings


def group_symbols(group: str) -> list[str]:
    return list(get_settings()["features"]["cross_assets"][group])


def asset_features(df: pd.DataFrame, other: pd.DataFrame, prefix: str, return_lags) -> pd.DataFrame:
    """df: bronze H1 do Ger40 ordenada; other: bronze H1 do ativo."""
    close = other.drop_duplicates("datetime").set_index("datetime")["close"].sort_index()
    t = df["datetime"]
    now = close.reindex(t).to_numpy()
    out = pd.DataFrame(index=df.index)
    for k in return_lags:
        out[f"{prefix}_ret_{k}_pct"] = ((close / close.shift(k) - 1) * 100).reindex(t).to_numpy()
    since = (now / close.reindex(t.shift(1)).to_numpy() - 1) * 100
    out[f"{prefix}_since_prev_pct"] = since
    out[f"{prefix}_rel_pct"] = (df["close"] / df["close"].shift(1) - 1) * 100 - since
    return out


def cross_asset_features(df: pd.DataFrame, group: str, assets: dict[str, pd.DataFrame], return_lags) -> pd.DataFrame:
    missing = [s for s in group_symbols(group) if s not in assets]
    if missing:
        raise ValueError(f"Grupo '{group}' precisa da bronze H1 de: {missing}")
    return pd.concat([asset_features(df, assets[s], f"xa_{group}_{s.lower()}", return_lags)
                      for s in group_symbols(group)], axis=1)
