"""Log das previsões AO VIVO do formato do candle (etapa 7a) e resolução com o candle real.

Uma linha por (candle, versão do modelo), nunca sobrescrita: quantis previstos de cada saída em % do
fechamento do candle de referência (colunas <saída>_q<q>, com "." do quantil trocado por "_", ex.:
maxima_1_q0_9). Quando o candle t+n fecha, real_<saída> recebe o valor real, calculado pelo MESMO código do
alvo de treino (TargetSpec.compute), e status_<saída> vira 'resolvido' ou 'sem_target' (t+n em outra semana).

Para o app, cada saída leva `valido` (o candle t+n não cai depois do último candle de sexta, com o horário dele MEDIDO
na base) e `aprovada` (venceu todas as linhas de base no holdout).
"""
from datetime import datetime
from typing import NamedTuple

import numpy as np
import pandas as pd
import sqlalchemy

from ncp.config import get_settings
from ncp.features.target import SESSIONS, TargetSpec, horizon_rule, target_column

STATUS_PENDING, STATUS_DONE, STATUS_NO_TARGET = "pendente", "resolvido", "sem_target"


class FridayClose(NamedTuple):
    """Fim da semana de negociação: horário do último candle das sextas (desde a meia-noite) e duração do candle.
    `timezones` = (fuso do servidor, fuso do pregão) quando o pregão segue outro fuso (`data.session_timezone`; Usa500 M30:
    Nova York): o horário é medido e comparado no relógio do pregão, porque no do servidor a sexta do Usa500 termina 1 h
    antes (último candle 21:30, não 22:30) nas ~4 semanas por ano em que só os EUA já mudaram de horário (2026-12-15)."""
    last_candle: pd.Timedelta
    step: pd.Timedelta
    timezones: tuple[str, str] | None = None


def session_timezones() -> tuple[str, str] | None:
    """(fuso do servidor, fuso do pregão) do instrumento atual, ou None se o pregão segue o relógio do servidor."""
    s = get_settings()
    session = s["data"].get("session_timezone")
    return (s["market"]["server_timezone"], session) if session else None


def session_clock(dt, timezones: tuple[str, str] | None):
    """Datas do servidor (Timestamp ou Series, sem fuso) no relógio do pregão, sem fuso; sem `timezones`, as mesmas."""
    if timezones is None:
        return dt
    server, session = timezones
    if isinstance(dt, pd.Timestamp):
        return dt.tz_localize(server, ambiguous=False, nonexistent="shift_forward").tz_convert(session).tz_localize(None)
    return dt.dt.tz_localize(server, ambiguous=False, nonexistent="shift_forward").dt.tz_convert(session).dt.tz_localize(None)


def friday_close(bronze_df: pd.DataFrame, step: pd.Timedelta,
                 timezones: tuple[str, str] | None = None) -> FridayClose | None:
    """Horário do último candle das sextas, o mais frequente na base (Ger40: 21h em 389 de 390 sextas, medido em
    2026-10-24; Usa500 M30: 16:30 de Nova York)."""
    dt = session_clock(pd.to_datetime(bronze_df["datetime"]), timezones)
    fri = dt[dt.dt.weekday == 4]
    if fri.empty:
        return None
    last = fri.groupby(fri.dt.date).max()
    return FridayClose((last - last.dt.normalize()).mode().iloc[0], step, timezones)


def friday_close_of_table(engine: sqlalchemy.Engine, table: str, step: pd.Timedelta) -> FridayClose | None:
    """friday_close lendo da bronze só os candles de sexta (no SQL): no BTCUSD M5, 0,5 s em vez dos 5,7 s da bronze
    inteira (medido em 2026-12-11). Mesmo resultado (as datas são gravadas como 'AAAA-MM-DD HH:MM:SS'). None na regra
    `pregoes_seguidos` (GOLD D1): lá a previsão de sexta vale para a semana seguinte e nada é ocultado. Com o pregão em outro
    fuso, a sexta dele cabe na sexta do servidor quando o servidor está adiantado (Usa500: Nova York + 5 ou 6 h)."""
    if horizon_rule() == SESSIONS:
        return None
    df = pd.read_sql(f"SELECT datetime FROM {table} WHERE strftime('%w', datetime) = '5'", engine)
    return friday_close(df, step, session_timezones())


def crosses_weekend(candle_dt: pd.Timestamp, n: int, friday: FridayClose | None) -> bool:
    """O candle t+n cairia depois do último candle de sexta (na semana seguinte)? Só a sexta importa; pausas raras
    (ex.: feriados do BTCUSD) viram `sem_target` na resolução."""
    if friday is None:
        return False
    local = session_clock(pd.Timestamp(candle_dt), friday.timezones)
    return local.weekday() == 4 and local + n * friday.step > local.normalize() + friday.last_candle


def candle_table(symbol: str, timeframe: str, target: str) -> str:
    return f"predictions_{symbol.lower()}_{timeframe.lower()}_{target}"


def q_col(output: str, q: float) -> str:
    return f"{output}_q{q:g}".replace(".", "_")


def ensure_table(engine: sqlalchemy.Engine, table: str, outputs, quantiles) -> None:
    per_output = ",\n".join(
        ", ".join(f"{q_col(o, q)} REAL NOT NULL" for q in quantiles)
        + f", real_{o} REAL, status_{o} TEXT NOT NULL DEFAULT '{STATUS_PENDING}'" for o in outputs)
    ddl = f"""
    CREATE TABLE IF NOT EXISTS {table} (
        candle_datetime TEXT NOT NULL,
        model_version   TEXT NOT NULL,
        created_at      TEXT NOT NULL,
        close           REAL NOT NULL,
        {per_output},
        PRIMARY KEY (candle_datetime, model_version)
    )"""
    with engine.begin() as con:
        con.execute(sqlalchemy.text(ddl))


def insert_prediction(engine, table, candle_dt: pd.Timestamp, model_version: str, close: float,
                      values: dict[str, list[float]], quantiles) -> bool:
    """values: {saída: [quantis em % do fechamento]}. Retorna False se já existia (nunca sobrescreve)."""
    row = {"candle_datetime": candle_dt.strftime("%Y-%m-%d %H:%M:%S"), "model_version": model_version,
           "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "close": close}
    for o, vals in values.items():
        row.update({q_col(o, q): float(v) for q, v in zip(quantiles, vals)})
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


def oldest_pending(engine, table, outputs) -> pd.Timestamp | None:
    """Candle mais antigo com alguma saída pendente (None = nada pendente)."""
    cond = " OR ".join(f"status_{o} = :p" for o in outputs)
    with engine.connect() as con:
        value = con.execute(sqlalchemy.text(f"SELECT MIN(candle_datetime) FROM {table} WHERE {cond}"),
                            {"p": STATUS_PENDING}).scalar()
    return pd.Timestamp(value) if value else None


def resolve(engine, table, bronze_df: pd.DataFrame, target: TargetSpec) -> int:
    """Preenche os valores reais pendentes com os candles fechados da bronze. Retorna quantas linhas mudaram."""
    preds = read_predictions(engine, table)
    outputs = target.outputs
    if preds.empty:
        return 0
    pending = preds[np.logical_or.reduce([preds[f"status_{o}"] == STATUS_PENDING for o in outputs])]
    if pending.empty:
        return 0

    br = bronze_df.sort_values("datetime").reset_index(drop=True)
    real = target.compute(br)
    pos = pd.Series(br.index, index=br["datetime"])
    updates = []
    for row in pending.itertuples():
        if row.candle_datetime not in pos.index:
            continue
        i = pos[row.candle_datetime]
        changes = {}
        for o in outputs:
            if getattr(row, f"status_{o}") != STATUS_PENDING or i + target.horizon_of(o) >= len(br):
                continue   # já resolvido ou o candle t+n ainda não fechou
            v = real.loc[i, target_column(o)]
            if np.isnan(v):
                changes[f"status_{o}"] = STATUS_NO_TARGET
            else:
                changes[f"real_{o}"] = float(v)
                changes[f"status_{o}"] = STATUS_DONE
        if changes:
            updates.append((row.candle_datetime.strftime("%Y-%m-%d %H:%M:%S"), row.model_version, changes))

    with engine.begin() as con:
        for dt, version, changes in updates:
            sets = ", ".join(f"{k} = :{k}" for k in changes)
            con.execute(sqlalchemy.text(f"UPDATE {table} SET {sets} WHERE candle_datetime = :dt AND model_version = :v"),
                        changes | {"dt": dt, "v": version})
    return len(updates)


def payload(candle_datetime: str, model_version: str, close: float, values: dict[str, list[float]], quantiles,
            created_at: str | None = None, real: dict | None = None, status: dict | None = None,
            approved=None, friday: FridayClose | None = None) -> dict:
    """Previsão para o app: % do fechamento, pontos e níveis de preço (máxima acima e mínima abaixo do
    fechamento; amplitude sem nível), com `n` (candle t+n), `valido` e `aprovada`."""
    dt = pd.Timestamp(candle_datetime)
    outputs = []
    for o, vals in values.items():
        component, _, n = o.rpartition("_")
        points = [close * v / 100 for v in vals]
        sign = {"maxima": 1, "minima": -1}.get(component)
        out = {"output": o, "component": component, "n": int(n), "quantiles": list(quantiles), "pct": list(vals),
               "points": points, "levels": [close + sign * p for p in points] if sign else None,
               "valido": not crosses_weekend(dt, int(n), friday),
               "aprovada": approved is None or o in approved}
        if real is not None:
            r = real.get(o)
            out.update(real_pct=r, real_points=None if r is None else close * r / 100, status=status.get(o))
        outputs.append(out)
    return {"candle_datetime": candle_datetime, "model_version": model_version, "close": close,
            "created_at": created_at, "outputs": outputs}


def rows_payload(df: pd.DataFrame, outputs, quantiles, approved=None, friday: FridayClose | None = None) -> list[dict]:
    """Linhas lidas da tabela -> payloads (com o valor real e o status de cada saída)."""
    out = []
    for r in df.to_dict("records"):
        real = {o: None if pd.isna(r[f"real_{o}"]) else float(r[f"real_{o}"]) for o in outputs}
        out.append(payload(r["candle_datetime"].strftime("%Y-%m-%d %H:%M:%S"), r["model_version"], float(r["close"]),
                           {o: [float(r[q_col(o, q)]) for q in quantiles] for o in outputs}, quantiles,
                           r["created_at"], real, {o: r[f"status_{o}"] for o in outputs}, approved, friday))
    return out
