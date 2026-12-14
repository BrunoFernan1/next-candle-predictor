"""Candle diário de domingo juntado ao do pregão seguinte (`data.merge_sunday`, só no D1).

O ouro reabre às 18h de Nova York. Nas semanas em que só os EUA já mudaram de horário, isso cai às 23h de domingo no
relógio do servidor, e o MT5 cria um candle "diário" com 1 hora de pregão (60 domingos de 2013-08 a 2026-12, todos com 1
candle H1). Sozinho ele seria um "próximo candle" falso da sexta; juntado à segunda, cada candle é um pregão inteiro
(aprovado pelo usuário em 2026-12-13).
"""
import pandas as pd

from ncp.config import get_settings

SUNDAY, MONDAY = 6, 0


def merges_sundays(timeframe: str) -> bool:
    return timeframe == "D1" and bool(get_settings()["data"].get("merge_sunday", False))


def merge_sundays(df: pd.DataFrame, forming: bool = False) -> pd.DataFrame:
    """df: candles D1 do MT5, do mais antigo ao mais novo. Abertura do domingo, extremos e volume dos dois, fechamento e
    spread do pregão seguinte.

    Domingo na última linha (o pregão seguinte ainda não fechou): com `forming` (a última linha é o candle em formação) já
    é o começo do candle de segunda; sem `forming` sai da lista e volta somado quando a segunda fechar.
    Segunda na primeira linha sai da lista: o domingo dela pode ter ficado fora do trecho lido, e gravá-la assim
    trocaria na bronze o candle já somado."""
    if df.empty:
        return df
    weekday = df["datetime"].dt.weekday
    group = (weekday != SUNDAY).shift(fill_value=False).cumsum()      # cada grupo termina num pregão normal
    rules = {"datetime": "last", "open": "first", "high": "max", "low": "min", "close": "last",
             "tick_volume": "sum", "spread": "last", "real_volume": "sum"}
    out = df.groupby(group.to_numpy()).agg(rules)[list(df.columns)].reset_index(drop=True)
    if weekday.iloc[-1] == SUNDAY:
        if forming:
            out.loc[out.index[-1], "datetime"] += pd.Timedelta(days=1)
        else:
            out = out.iloc[:-1]
    if len(out) > 1 and weekday.iloc[0] == MONDAY:
        out = out.iloc[1:]
    return out.reset_index(drop=True)
