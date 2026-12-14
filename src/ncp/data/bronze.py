"""Camada bronze: candles do MT5 no SQLite, com upsert idempotente. São gravados como vieram, com uma exceção: no D1 com
`data.merge_sunday`, o candle de domingo já chega somado ao do pregão seguinte (ncp.data.sundays)."""
from datetime import datetime

import pandas as pd
import sqlalchemy

from ncp.config import get_settings, sqlite_url

DT_FORMAT = "%Y-%m-%d %H:%M:%S"   # formato do datetime gravado na bronze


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
        # índice só por datetime (2026-12-11): as consultas filtram e ordenam por datetime sem symbol/timeframe e, só com
        # a chave primária, varriam a tabela inteira (BTCUSD M5: 1,8 s nas features ao vivo, 2,2 s nos 500 candles do
        # gráfico; o índice ocupa ~30 MB no BTC)
        con.execute(sqlalchemy.text(f"CREATE INDEX IF NOT EXISTS ix_{table}_datetime ON {table} (datetime)"))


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


def _neighbor(con, table: str, ts: pd.Timestamp, k: int, before: bool):
    """datetime do k-ésimo candle antes (ou depois) de `ts`; None se não houver tantos."""
    op, order = ("<", "DESC") if before else (">", "ASC")
    return con.execute(sqlalchemy.text(f"SELECT datetime FROM {table} WHERE datetime {op} :ts ORDER BY datetime {order} "
                                       "LIMIT 1 OFFSET :k"), {"ts": ts.strftime(DT_FORMAT), "k": k - 1}).scalar()


def read_bronze_range(engine: sqlalchemy.Engine, table: str, start: pd.Timestamp | None = None,
                      end: pd.Timestamp | None = None, before: int = 0, after: int = 0) -> pd.DataFrame:
    """Como read_bronze, mas só os candles de `start` a `end` (inclusive; None = sem limite), mais os `before` candles
    anteriores a `start` e os `after` posteriores a `end`. Lê só o trecho (a bronze inteira do BTCUSD M5 custava 7,6 s
    e +711 MB, medido em 2026-12-11)."""
    lower = upper = None
    with engine.connect() as con:      # com menos de `before`/`after` candles além do limite: sem limite desse lado
        if start is not None:
            start = pd.Timestamp(start)
            lower = _neighbor(con, table, start, before, True) if before else start.strftime(DT_FORMAT)
        if end is not None:
            end = pd.Timestamp(end)
            upper = _neighbor(con, table, end, after, False) if after else end.strftime(DT_FORMAT)
    conds = [c for c, v in (("datetime >= :lower", lower), ("datetime <= :upper", upper)) if v is not None]
    where = f" WHERE {' AND '.join(conds)}" if conds else ""
    df = pd.read_sql(sqlalchemy.text(f"SELECT * FROM {table}{where} ORDER BY datetime"), engine,
                     params={"lower": lower, "upper": upper})
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df
