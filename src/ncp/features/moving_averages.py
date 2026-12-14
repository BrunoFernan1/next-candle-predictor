"""Grupo "medias" (G5): EMA e SMA pelo fechamento em vários timeframes (colunas `ma_*`).

Valor no fechamento do candle H1 t (o mesmo que o gráfico de cada timeframe mostra naquele instante):
- H4/D1/W1: agregados do H1 (conferido: idênticos aos candles do MT5). O candle do timeframe maior
  ainda está em formação; seu "fechamento" provisório é o close do H1 t.
- H1: o próprio candle.
- M30: o candle M30 que fecha junto com o H1 t (início em t + 30 min), lido da bronze M30.

No instrumento diário (GOLD D1), os candles são os da própria bronze D1 e o W1 é agregado deles.

Por timeframe e média: distância do fechamento (%), inclinação contra a barra anterior (%),
barras seguidas do mesmo lado da média (com sinal: + acima, - abaixo; 1 = acabou de cruzar) e teste
da média (+1 abriu acima, tocou e fechou acima; -1 o espelho; 0 nenhum). E EMA x SMA (%).
"""
import numpy as np
import pandas as pd

HIGHER = {"H4": "4h", "D1": "D", "W1": "W"}


def bucket_keys(dt: pd.Series, timeframe: str) -> pd.Series:
    """Início do candle do timeframe que contém cada H1 (relógio do servidor; semana começa no domingo)."""
    if timeframe == "H1":
        return dt
    if timeframe == "H4":
        return dt.dt.floor("4h")
    day = dt.dt.normalize()
    if timeframe == "D1":
        return day
    if timeframe == "W1":
        return day - pd.to_timedelta((dt.dt.weekday + 1) % 7, unit="D")
    raise ValueError(timeframe)


def _side_runs(sign: pd.Series) -> pd.Series:
    """Quantas barras seguidas (terminando em cada uma) têm o mesmo sinal; NaN onde o sinal é NaN."""
    block = (sign != sign.shift()).cumsum()
    run = sign.groupby(block).cumcount() + 1
    return run.where(sign.notna()).astype(float)


def timeframe_features(rows: pd.DataFrame, keys: pd.Series, prefix: str, ema: int, sma: int) -> pd.DataFrame:
    """rows: OHLC ordenado; keys: candle do timeframe de cada linha (não decrescente).

    Cada linha vê os candles anteriores completos + o candle atual até ela (provisório).
    """
    k = pd.Series(pd.factorize(keys, sort=True)[0], index=rows.index)
    c = rows["close"]
    g = rows.groupby(k.to_numpy())
    bar_open = g["open"].transform("first")
    high_so_far = g["high"].cummax()
    low_so_far = g["low"].cummin()
    closes = g["close"].last().reset_index(drop=True)          # um por candle do timeframe

    def prev(series: pd.Series) -> pd.Series:                  # valor do candle anterior, por linha
        return pd.Series(series.shift(1).to_numpy()[k.to_numpy()], index=rows.index)

    a = 2 / (ema + 1)
    ema_bars = closes.ewm(span=ema, adjust=False).mean().where(closes.index + 1 >= ema)
    sma_bars = closes.rolling(sma, min_periods=sma).mean()
    sum_prev = closes.rolling(sma - 1, min_periods=sma - 1).sum()
    current = {
        f"ema{ema}": (a * c + (1 - a) * prev(ema_bars)).where(k + 1 >= ema),
        f"sma{sma}": (prev(sum_prev) + c) / sma,
    }
    previous = {f"ema{ema}": prev(ema_bars), f"sma{sma}": prev(sma_bars)}
    completed = {f"ema{ema}": ema_bars, f"sma{sma}": sma_bars}

    out = pd.DataFrame(index=rows.index)
    for name, ma in current.items():
        col = f"{prefix}_{name}"
        out[f"{col}_dist_pct"] = (c - ma) / ma * 100
        out[f"{col}_slope_pct"] = (ma - previous[name]) / previous[name] * 100
        sign = np.sign(c - ma)
        bar_sign = np.sign(closes - completed[name])
        runs = _side_runs(bar_sign)
        continues = sign == prev(bar_sign)
        out[f"{col}_side_bars"] = (np.where(continues, prev(runs) + 1, 1.0) * sign).where(ma.notna())
        test = np.select([(bar_open > ma) & (low_so_far <= ma) & (c > ma),
                          (bar_open < ma) & (high_so_far >= ma) & (c < ma)], [1.0, -1.0], 0.0)
        out[f"{col}_test"] = pd.Series(test, index=rows.index).where(ma.notna())
    e, s = current[f"ema{ema}"], current[f"sma{sma}"]
    out[f"{prefix}_ema{ema}_vs_sma{sma}_pct"] = (e - s) / s * 100
    return out


def moving_average_features(df: pd.DataFrame, m30: pd.DataFrame | None, ema: int, sma: int,
                            timeframes) -> pd.DataFrame:
    """df: bronze H1 ordenada; m30: bronze M30 (obrigatória se "M30" estiver em timeframes)."""
    parts = []
    for tf in timeframes:
        prefix = f"ma_{tf.lower()}"
        if tf == "M30":
            if m30 is None:
                raise ValueError("O grupo 'medias' com M30 precisa da bronze M30.")
            m = m30.sort_values("datetime").reset_index(drop=True)
            feats = timeframe_features(m, m["datetime"], prefix, ema, sma)
            feats.index = m["datetime"] - pd.Timedelta(minutes=30)   # M30 que fecha junto com o H1
            parts.append(feats.reindex(df["datetime"]).set_axis(df.index))
        else:
            parts.append(timeframe_features(df, bucket_keys(df["datetime"], tf), prefix, ema, sma))
    return pd.concat(parts, axis=1)
