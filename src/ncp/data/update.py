"""Atualiza a bronze a partir do MT5 (somente leitura).

Uso: python -m ncp.data.update [--full]
  (padrão) incremental: lê os últimos N candles fechados (config data.incremental_candles)
  --full: lê todo o histórico que o terminal permite
Atualiza o timeframe principal (market.timeframe), os de data.extra_timeframes (ex.: M30) e o H1
dos outros ativos de features.cross_assets (pacote 2).
"""
import argparse

import pandas as pd

from ncp.config import add_instrument_argument, get_settings, set_instrument
from ncp.data import bronze, mt5_source
from ncp.data.quality import print_report, quality_report, timeframe_hours
from ncp.data.sundays import merge_sundays, merges_sundays


def needs_full_reload(fetched_oldest, stored_last) -> bool:
    """Há buraco se o candle mais antigo lido é mais novo que o último gravado."""
    return stored_last is not None and fetched_oldest > stored_last


def closed_candles(symbol: str, timeframe: str, count: int) -> pd.DataFrame:
    """Candles fechados do MT5, com a regra dos domingos do instrumento (só no D1; ver ncp.data.sundays)."""
    df = mt5_source.fetch_closed_candles(symbol, timeframe, count)
    return merge_sundays(df) if merges_sundays(timeframe) else df


def all_timeframes() -> list[str]:
    s = get_settings()
    return [s["market"]["timeframe"]] + list(s["data"].get("extra_timeframes", []))


def extra_symbols() -> list[str]:
    """Outros ativos (H1) usados como informação para o Ger40, sem repetição, na ordem da config (só nos
    instrumentos com data.cross_asset_history, que vale true quando ausente)."""
    s = get_settings()
    if not s["data"].get("cross_asset_history", True):
        return []
    groups = s["features"].get("cross_assets", {})
    return list(dict.fromkeys(s for symbols in groups.values() for s in symbols))


def targets() -> list[tuple[str, str]]:
    symbol = get_settings()["market"]["symbol"]
    return [(symbol, tf) for tf in all_timeframes()] + [(s, "H1") for s in extra_symbols()]


def update_timeframe(engine, symbol: str, timeframe: str, full: bool) -> None:
    """Precisa de uma sessão MT5 aberta (mt5_source.mt5_session)."""
    table = bronze.bronze_table(symbol, timeframe)
    bronze.ensure_table(engine, table)
    stored_last = bronze.last_datetime(engine, table)
    if stored_last is None and not full:
        print(f"{table} vazia: fazendo carga completa.")
        full = True

    count = mt5_source.max_closed_candles() if full else get_settings()["data"]["incremental_candles"]
    df = closed_candles(symbol, timeframe, count)
    if not full and not df.empty and needs_full_reload(df["datetime"].min(), stored_last):
        print(f"AVISO: buraco entre o último gravado ({stored_last}) e o mais antigo lido "
              f"({df['datetime'].min()}). Fazendo carga completa.")
        df = closed_candles(symbol, timeframe, mt5_source.max_closed_candles())

    written = bronze.upsert(engine, table, df, symbol, timeframe)
    print(f"{table}: {written} candles lidos/gravados | último antes: {stored_last} | "
          f"último agora: {bronze.last_datetime(engine, table)}")


def run(full: bool = False) -> None:
    engine = bronze.get_engine()
    with mt5_source.mt5_session():
        for symbol, tf in targets():
            update_timeframe(engine, symbol, tf, full)
    s = get_settings()
    session_tz = s["data"].get("session_timezone")      # pregão que segue outro fuso (Usa500: Nova York)
    timezones = (s["market"]["server_timezone"], session_tz) if session_tz else None
    for symbol, tf in targets():
        table = bronze.bronze_table(symbol, tf)
        print_report(quality_report(bronze.read_bronze(engine, table), timeframe_hours(tf), timezones), table)


def main() -> None:
    parser = argparse.ArgumentParser(description="Atualiza a bronze a partir do MT5 (somente leitura).")
    parser.add_argument("--full", action="store_true", help="recarrega todo o histórico disponível")
    add_instrument_argument(parser)
    args = parser.parse_args()
    set_instrument(args.instrumento)
    run(full=args.full)


if __name__ == "__main__":
    main()
