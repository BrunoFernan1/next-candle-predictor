"""Acesso SOMENTE LEITURA ao MetaTrader5.

Usa apenas initialize/shutdown, terminal_info, symbol_select, symbol_info_tick e copy_rates_from_pos
(e symbols_get, autorizado em 2026-10-19 para listar os símbolos da corretora).
Nenhuma função de negociação (order_send, order_check, ...) pode ser usada neste projeto.
"""
from contextlib import contextmanager

import MetaTrader5 as mt5
import pandas as pd

TIMEFRAMES = {
    "M5": mt5.TIMEFRAME_M5,
    "M15": mt5.TIMEFRAME_M15,
    "M30": mt5.TIMEFRAME_M30,
    "H1": mt5.TIMEFRAME_H1,
    "D1": mt5.TIMEFRAME_D1,
}

RATE_COLUMNS = ["datetime", "open", "high", "low", "close", "tick_volume", "spread", "real_volume"]


@contextmanager
def mt5_session():
    if not mt5.initialize():
        raise RuntimeError(f"Falha ao inicializar o MT5 (o terminal está aberto?): {mt5.last_error()}")
    try:
        yield
    finally:
        mt5.shutdown()


def max_closed_candles() -> int:
    """Maior quantidade de candles fechados que copy_rates_from_pos aceita.

    count precisa ser < maxbars, e a posição 0 (candle em formação) é pulada.
    """
    return mt5.terminal_info().maxbars - 2


def fetch_recent_candles(symbol: str, timeframe: str, count: int) -> pd.DataFrame:
    """Os `count` candles mais recentes INCLUINDO o candle em formação (última linha)."""
    if not mt5.symbol_select(symbol, True):
        raise RuntimeError(f"Símbolo {symbol} não encontrado/selecionável no MT5: {mt5.last_error()}")
    rates = mt5.copy_rates_from_pos(symbol, TIMEFRAMES[timeframe], 0, count)
    if rates is None or len(rates) == 0:
        raise RuntimeError(f"copy_rates_from_pos falhou para {symbol} {timeframe}: {mt5.last_error()}")
    df = pd.DataFrame(rates)
    df["datetime"] = pd.to_datetime(df["time"], unit="s")
    return df[RATE_COLUMNS]


def terminal_connected() -> bool:
    """O terminal está conectado à corretora? (sem conexão, o último candle pode estar incompleto)"""
    info = mt5.terminal_info()
    return info is not None and bool(info.connected)


def last_tick_time(symbol: str) -> pd.Timestamp | None:
    """Horário (do servidor) do último tick recebido para o símbolo."""
    tick = mt5.symbol_info_tick(symbol)
    return pd.to_datetime(tick.time, unit="s") if tick is not None else None


def fetch_closed_candles(symbol: str, timeframe: str, count: int) -> pd.DataFrame:
    """Lê os `count` candles FECHADOS mais recentes (start_pos=1 pula o candle em formação)."""
    if not mt5.symbol_select(symbol, True):
        raise RuntimeError(f"Símbolo {symbol} não encontrado/selecionável no MT5: {mt5.last_error()}")

    rates = mt5.copy_rates_from_pos(symbol, TIMEFRAMES[timeframe], 1, count)
    if rates is None:
        raise RuntimeError(f"copy_rates_from_pos falhou para {symbol} {timeframe}: {mt5.last_error()}")

    df = pd.DataFrame(rates)
    if df.empty:
        return pd.DataFrame(columns=RATE_COLUMNS)

    # Horário do servidor do broker (= Europe/Berlin, ver CLAUDE.md), sem fuso explícito
    df["datetime"] = pd.to_datetime(df["time"], unit="s")
    return df[RATE_COLUMNS]
