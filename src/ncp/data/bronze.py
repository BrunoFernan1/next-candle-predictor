"""Camada bronze: candles brutos do MT5 no SQLite, com upsert idempotente."""
from datetime import datetime

import pandas as pd
import sqlalchemy

from ncp.config import get_settings, sqlite_url


def bronze_table(symbol: str, timeframe: str) -> str:
    return f"bronze_{symbol.lower()}_{timeframe.lower()}"


def get_engine() -> sqlalchemy.Engine:
    return sqlalchemy.create_engine(sqlite_url())


def default_table() -> str:
    market = get_settings()["market"]
    return bronze_table(market["symbol"], market["timeframe"])


def ensure_table(engine: sqlalchemy.Engine, table: str) -> None:
    ddl = f"""
    CREATE TABLE IF NOT EXISTS {table} (
        symbol      TEXT    NOT NULL,
        timeframe   TEXT    NOT NULL,
        datetime    TEXT    NOT NULL,
        open        REAL    NOT NULL,
        high        REAL    NOT NULL,
        low         REAL    NOT NULL,
        close       REAL    NOT NULL,
        tick_volume INTEGER NOT NULL,
        spread      INTEGER NOT NULL,
        real_volume INTEGER NOT NULL,
        ingested_at TEXT    NOT NULL,
        PRIMARY KEY (symbol, timeframe, datetime)
    )"""
    with engine.begin() as con:
        con.execute(sqlalchemy.text(ddl))


def last_datetime(engine: sqlalchemy.Engine, table: str) -> pd.Timestamp | None:
    with engine.connect() as con:
        value = con.execute(sqlalchemy.text(f"SELECT MAX(datetime) FROM {table}")).scalar()
    return pd.Timestamp(value) if value else None


def upsert(engine: sqlalchemy.Engine, table: str, df: pd.DataFrame, symbol: str, timeframe: str) -> int:
    """Insere ou substitui candles pela chave (symbol, timeframe, datetime). Retorna linhas gravadas."""
    if df.empty:
        return 0

    rows = df.copy()
    rows["symbol"] = symbol
    rows["timeframe"] = timeframe
    rows["datetime"] = rows["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S")
    rows["ingested_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for col in ("tick_volume", "spread", "real_volume"):
        rows[col] = rows[col].astype("int64")

    columns = ["symbol", "timeframe", "datetime", "open", "high", "low", "close",
               "tick_volume", "spread", "real_volume", "ingested_at"]
    stmt = sqlalchemy.text(
        f"INSERT OR REPLACE INTO {table} ({', '.join(columns)}) "
        f"VALUES ({', '.join(':' + c for c in columns)})"
    )
    with engine.begin() as con:
        con.execute(stmt, rows[columns].to_dict("records"))
    return len(rows)


def read_bronze(engine: sqlalchemy.Engine, table: str) -> pd.DataFrame:
    df = pd.read_sql(f"SELECT * FROM {table} ORDER BY datetime", engine)
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df
