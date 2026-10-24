"""Grupos de price action (Al Brooks), no H1. Definições validadas pelo usuário em 2026-10-19.

- "barras" (G7, `bar_*`): proporções contínuas da barra (sem limiar de doji/barra de tendência),
  tamanho relativo, barra de reversão (opção C do usuário: de alta = corpo de alta, cauda inferior
  >= 1/3 da barra e fechamento no terço superior; de baixa = espelho),
  ii / ioi / oo e barras de gap da EMA20 (barra inteira de um lado da média).
- "swings" (G8, `swing_*`): topo de swing = máxima acima da barra anterior e da seguinte (fundo: o
  inverso). Só é CONHECIDO no fechamento da barra seguinte. Duplo topo/fundo como distância contínua
  entre os dois últimos topos/fundos, em barras médias (Brooks não fixa tolerância).
- "micro_canais" (G9, `mc_*`): micro canal de alta = nenhuma barra com mínima abaixo da mínima da
  anterior (igual conta); de baixa = espelho com as máximas.
- "pullbacks" (G10, `pb_*`): H1/H2... = num pullback de alta, cada nova barra cuja máxima supera a
  máxima da anterior soma uma contagem (barras seguidas subindo contam uma vez: a perna precisa
  voltar a cair antes da próxima); recomeça quando a perna de alta faz nova máxima ou quando o
  pullback perde o início da perna (senão, numa tendência de baixa longa, a contagem H cresceria
  sem fim). L1/L2: espelho. As duas regras extras (perder o início da perna; barras seguidas subindo
  = um H) foram aprovadas pelo usuário em 2026-10-19.
Tudo aqui é aproximação de regras discricionárias: conferir no gráfico (marcadores "Estrutura").
"""
import numpy as np
import pandas as pd


def _signed_runs(state: np.ndarray) -> np.ndarray:
    """state em {-1, 0, 1}: barras seguidas no mesmo estado, com sinal (0 fica 0)."""
    out = np.zeros(len(state))
    for i, s in enumerate(state):
        out[i] = 0 if s == 0 else (out[i - 1] + s if i and np.sign(out[i - 1]) == s else s)
    return out


def _avg_range(df: pd.DataFrame, window: int) -> pd.Series:
    return (df["high"] - df["low"]).rolling(window, min_periods=window).mean()


# ---------------------------------------------------------------- G7 barras
def bar_features(df: pd.DataFrame, ref_window: int, ema: int, min_tail: float, close_zone: float) -> pd.DataFrame:
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    rng = h - l
    r = rng.where(rng > 0)
    inside = (h <= h.shift(1)) & (l >= l.shift(1))
    outside = (h > h.shift(1)) & (l < l.shift(1))
    upper = h - np.maximum(o, c)
    lower = np.minimum(o, c) - l

    out = pd.DataFrame(index=df.index)
    out["bar_body_signed"] = ((c - o) / r).fillna(0.0)
    out["bar_upper_tail"] = (upper / r).fillna(0.0)
    out["bar_lower_tail"] = (lower / r).fillna(0.0)
    out["bar_close_position"] = ((c - l) / r).fillna(0.5)
    out["bar_size_rel"] = rng / rng.shift(1).rolling(ref_window, min_periods=ref_window).mean()
    pos = (c - l) / r
    out["bar_reversal"] = np.select([(c > o) & (lower / r >= min_tail) & (pos >= 1 - close_zone),
                                     (c < o) & (upper / r >= min_tail) & (pos <= close_zone)], [1, -1], 0)
    out["bar_ii"] = (inside & inside.shift(1, fill_value=False)).astype(int)
    out["bar_ioi"] = (inside & outside.shift(1, fill_value=False) & inside.shift(2, fill_value=False)).astype(int)
    out["bar_oo"] = (outside & outside.shift(1, fill_value=False)).astype(int)
    ema_line = c.ewm(span=ema, adjust=False).mean()
    gap = np.select([l > ema_line, h < ema_line], [1, -1], 0)
    out["bar_ema_gap_bars"] = pd.Series(_signed_runs(gap), index=df.index).where(df.index >= ema - 1)
    return out


# ---------------------------------------------------------------- G8 swings
def swing_points(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(é topo, é fundo) por barra j — usando a barra j+1, portanto só conhecidos em j+1."""
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    top = np.zeros(len(h), bool)
    bottom = np.zeros(len(h), bool)
    top[1:-1] = (h[1:-1] > h[:-2]) & (h[1:-1] > h[2:])
    bottom[1:-1] = (l[1:-1] < l[:-2]) & (l[1:-1] < l[2:])
    return top, bottom


def _last_two_known(flag: np.ndarray, price: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Para cada t: (preço do último ponto conhecido, do penúltimo, posição do último).

    O ponto em j só é conhecido a partir de t = j + 1.
    """
    n = len(flag)
    last, prev, pos = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    p1 = p2 = j1 = np.nan
    for t in range(n):
        j = t - 1
        if j >= 0 and flag[j]:
            p2, p1, j1 = p1, price[j], j
        last[t], prev[t], pos[t] = p1, p2, j1
    return last, prev, pos


def swing_features(df: pd.DataFrame, ref_window: int) -> pd.DataFrame:
    c = df["close"].to_numpy()
    top, bottom = swing_points(df)
    idx = np.arange(len(df))
    avg = _avg_range(df, ref_window).to_numpy()
    out = pd.DataFrame(index=df.index)
    for name, flag, price in (("high", top, df["high"].to_numpy()), ("low", bottom, df["low"].to_numpy())):
        last, prev, pos = _last_two_known(flag, price)
        out[f"swing_{name}_dist_pct"] = (c - last) / c * 100
        out[f"swing_{name}_age"] = idx - pos
        out[f"swing_{name}_vs_prev"] = np.sign(last - prev)           # +1 mais alto, -1 mais baixo
        out[f"swing_{name}_double_dist"] = (last - prev) / avg       # 0 = duplo topo/fundo exato
    return out


# ---------------------------------------------------------------- G9 micro canais
def micro_channel_features(df: pd.DataFrame) -> pd.DataFrame:
    h, l = df["high"], df["low"]
    out = pd.DataFrame(index=df.index)
    for name, holds in (("bull", l >= l.shift(1)), ("bear", h <= h.shift(1))):
        run = holds.groupby((~holds).cumsum()).cumsum().astype(float)      # barras seguidas dentro do canal
        broken = (~holds) & holds.shift(1, fill_value=False)
        out[f"mc_{name}_len"] = run
        out[f"mc_{name}_break_after"] = run.shift(1).where(broken, 0.0).fillna(0.0)   # 1º pullback depois de n barras
        out[f"mc_{name}_prev_len"] = run.shift(1).where(broken).ffill().fillna(0.0)    # último canal encerrado
    return out


# ---------------------------------------------------------------- G10 pullbacks
def _h_counts(high: np.ndarray, low: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Contagem H e sinal (n = esta barra é Hn). L = a mesma função com os preços espelhados.

    Hn em t: máxima[t] > máxima[t-1] e a barra t-1 NÃO tinha superado a máxima de t-2 (a perna voltou
    a cair antes; barras seguidas subindo contam uma vez). Zera quando a perna de alta faz nova máxima
    ou quando o pullback perde o início da perna (mínima abaixo do fundo de onde a perna saiu): aí não
    é mais pullback, e a barra vira a nova referência.
    """
    n = len(high)
    count, signal = np.zeros(n), np.zeros(n)
    leg_high, leg_start, low_since, last_high_bar, hc = high[0], low[0], np.inf, 0, 0
    for t in range(1, n):
        if high[t] > leg_high:
            if t - last_high_bar > 1:                    # houve pullback: a nova perna saiu do fundo dele
                leg_start = min(low_since, low[t])
            leg_high, last_high_bar, hc, low_since = high[t], t, 0, np.inf
        else:
            low_since = min(low_since, low[t])
            if low[t] < leg_start:
                leg_high, leg_start, last_high_bar, hc, low_since = high[t], low[t], t, 0, np.inf
            elif high[t] > high[t - 1] and (t < 2 or high[t - 1] <= high[t - 2]):
                hc += 1
                signal[t] = hc
        count[t] = hc
    return count, signal


def pullback_counts(df: pd.DataFrame) -> pd.DataFrame:
    h, l = df["high"].to_numpy(float), df["low"].to_numpy(float)
    hc, hs = _h_counts(h, l)
    lc, ls = _h_counts(-l, -h)
    return pd.DataFrame({"pb_h_count": hc, "pb_h_signal": hs, "pb_l_count": lc, "pb_l_signal": ls}, index=df.index)


def pullback_features(df: pd.DataFrame, ema: int) -> pd.DataFrame:
    out = pullback_counts(df)
    ema_line = df["close"].ewm(span=ema, adjust=False).mean()
    out["pb_ema_side"] = np.sign(df["close"] - ema_line).where(df.index >= ema - 1)
    return out
