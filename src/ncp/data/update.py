"""Atualiza a bronze a partir do MT5 (somente leitura).

Uso: python -m ncp.data.update [--full]
  (padrão) incremental: lê os últimos N candles fechados (config data.incremental_candles)
  --full: lê todo o histórico que o terminal permite
"""
import argparse

from ncp.config import get_settings
from ncp.data import bronze, mt5_source
from ncp.data.quality import print_report, quality_report


def needs_full_reload(fetched_oldest, stored_last) -> bool:
    """Há buraco se o candle mais antigo lido é mais novo que o último gravado."""
    return stored_last is not None and fetched_oldest > stored_last


def run(full: bool = False) -> None:
    settings = get_settings()
    symbol = settings["market"]["symbol"]
    timeframe = settings["market"]["timeframe"]
    table = bronze.bronze_table(symbol, timeframe)

    engine = bronze.get_engine()
    bronze.ensure_table(engine, table)
    stored_last = bronze.last_datetime(engine, table)
    if stored_last is None and not full:
        print("Bronze vazia: fazendo carga completa.")
        full = True

    with mt5_source.mt5_session():
        count = mt5_source.max_closed_candles() if full else settings["data"]["incremental_candles"]
        df = mt5_source.fetch_closed_candles(symbol, timeframe, count)

        if not full and not df.empty and needs_full_reload(df["datetime"].min(), stored_last):
            print(f"AVISO: buraco entre o último gravado ({stored_last}) e o mais antigo lido "
                  f"({df['datetime'].min()}). Fazendo carga completa.")
            df = mt5_source.fetch_closed_candles(symbol, timeframe, mt5_source.max_closed_candles())

    written = bronze.upsert(engine, table, df, symbol, timeframe)
    new_last = bronze.last_datetime(engine, table)
    print(f"{table}: {written} candles lidos/gravados | último antes: {stored_last} | último agora: {new_last}")

    print_report(quality_report(bronze.read_bronze(engine, table)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Atualiza a bronze a partir do MT5 (somente leitura).")
    parser.add_argument("--full", action="store_true", help="recarrega todo o histórico disponível")
    run(full=parser.parse_args().full)


if __name__ == "__main__":
    main()
