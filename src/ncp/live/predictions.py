"""Log das previsões feitas AO VIVO e resolução dos resultados.

Cada previsão é gravada uma única vez por (candle, versão do modelo). Quando o candle t+n
fecha, o resultado do horizonte n vira 'acerto', 'erro' ou 'sem_target' (t+n caiu em outra
semana — mesma regra do target de treino).
"""
from datetime import datetime

import numpy as np
import pandas as pd
import sqlalchemy

from ncp.features.target import build_targets
from ncp.live.model_loader import direction

STATUS_PENDING, STATUS_HIT, STATUS_MISS, STATUS_NO_TARGET = "pendente", "acerto", "erro", "sem_target"


def predictions_table(symbol: str, timeframe: str) -> str:
    return f"predictions_{symbol.lower()}_{timeframe.lower()}"


def ensure_table(engine: sqlalchemy.Engine, table: str, horizons) -> None:
    per_h = ",\n".join(
        f"prob_up_{n} REAL NOT NULL, band_{n} REAL, outcome_{n} REAL, status_{n} TEXT NOT NULL DEFAULT '{STATUS_PENDING}'"
        for n in horizons
    )
    ddl = f"""
    CREATE TABLE IF NOT EXISTS {table} (
        candle_datetime TEXT NOT NULL,
        model_version   TEXT NOT NULL,
        created_at      TEXT NOT NULL,
        close           REAL NOT NULL,
        {per_h},
        PRIMARY KEY (candle_datetime, model_version)
    )"""
    with engine.begin() as con:
        con.execute(sqlalchemy.text(ddl))


def insert_prediction(engine, table, candle_dt: pd.Timestamp, model_version: str, close: float,
                      probs: dict[int, float], bands: dict[int, float | None]) -> bool:
    """Grava a previsão; retorna False se já existia (nunca sobrescreve)."""
    row = {"candle_datetime": candle_dt.strftime("%Y-%m-%d %H:%M:%S"), "model_version": model_version,
           "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "close": close}
    for n, p in probs.items():
        row[f"prob_up_{n}"] = p
        row[f"band_{n}"] = bands.get(n)
    cols = list(row)
    stmt = sqlalchemy.text(f"INSERT OR IGNORE INTO {table} ({', '.join(cols)}) "
                           f"VALUES ({', '.join(':' + c for c in cols)})")
    with engine.begin() as con:
        return con.execute(stmt, row).rowcount == 1


def read_predictions(engine, table, limit: int | None = None) -> pd.DataFrame:
    sql = f"SELECT * FROM {table} ORDER BY candle_datetime DESC"
    if limit:
        sql += f" LIMIT {int(limit)}"
    df = pd.read_sql(sql, engine)
    df["candle_datetime"] = pd.to_datetime(df["candle_datetime"])
    return df.sort_values("candle_datetime").reset_index(drop=True)


def oldest_pending(engine, table, horizons) -> pd.Timestamp | None:
    """Candle mais antigo com algum horizonte pendente (None = nada pendente): de onde a resolução precisa da bronze."""
    cond = " OR ".join(f"status_{n} = :p" for n in horizons)
    with engine.connect() as con:
        value = con.execute(sqlalchemy.text(f"SELECT MIN(candle_datetime) FROM {table} WHERE {cond}"),
                            {"p": STATUS_PENDING}).scalar()
    return pd.Timestamp(value) if value else None


def resolve(engine, table, bronze_df: pd.DataFrame, horizons) -> int:
    """Preenche resultados pendentes usando os candles fechados da bronze. Retorna quantos resolveu."""
    preds = read_predictions(engine, table)
    if preds.empty:
        return 0
    pending = preds[np.logical_or.reduce([preds[f"status_{n}"] == STATUS_PENDING for n in horizons])]
    if pending.empty:
        return 0

    br = bronze_df.sort_values("datetime").reset_index(drop=True)
    targets = build_targets(br, horizons)
    pos = pd.Series(br.index, index=br["datetime"])

    updates = []
    for row in pending.itertuples():
        if row.candle_datetime not in pos.index:
            continue
        i = pos[row.candle_datetime]
        changes = {}
        for n in horizons:
            if getattr(row, f"status_{n}") != STATUS_PENDING or i + n >= len(br):
                continue   # já resolvido ou o candle t+n ainda não fechou
            y = targets.loc[i, f"target_{n}"]
            if np.isnan(y):
                changes[f"status_{n}"] = STATUS_NO_TARGET
            else:
                hit = (direction(getattr(row, f"prob_up_{n}")) == 1) == (y == 1)
                changes[f"outcome_{n}"] = float(y)
                changes[f"status_{n}"] = STATUS_HIT if hit else STATUS_MISS
        if changes:
            updates.append((row.candle_datetime.strftime("%Y-%m-%d %H:%M:%S"), row.model_version, changes))

    with engine.begin() as con:
        for dt, version, changes in updates:
            sets = ", ".join(f"{k} = :{k}" for k in changes)
            con.execute(sqlalchemy.text(f"UPDATE {table} SET {sets} WHERE candle_datetime = :dt AND model_version = :v"),
                        changes | {"dt": dt, "v": version})
    return len(updates)
