"""Relatório de qualidade da bronze. Só relata; não altera dados."""
import pandas as pd


def session_day(dt: pd.Series, server_tz: str, session_tz: str) -> pd.Series:
    """Dia do pregão de cada candle quando o pregão segue outro fuso (Usa500: abre às 18h e fecha às 17h de Nova York): o
    candle das 18h de lá já é do dia seguinte, seja 00:00 ou 23:00 no servidor."""
    local = dt.dt.tz_localize(server_tz, ambiguous=False, nonexistent="shift_forward").dt.tz_convert(session_tz)
    return (local.dt.tz_localize(None) + pd.Timedelta(hours=6)).dt.normalize()


def classify_gaps(df: pd.DataFrame, timeframe_hours: float = 1, timezones: tuple[str, str] | None = None) -> pd.DataFrame:
    """Retorna os saltos entre candles consecutivos maiores que 1 timeframe.

    Um salto é 'pausa de sessão' quando o candle anterior é o último do seu dia e o
    seguinte é o primeiro do seu dia (pausa diária, fim de semana ou feriado inteiro).
    Qualquer outro salto (buraco no meio de uma sessão) é 'anomalia'.
    `timezones`: (fuso do servidor, fuso do pregão) quando o dia do pregão não é o dia do servidor (`session_day`).
    """
    d = df[["datetime"]].sort_values("datetime").reset_index(drop=True)
    day = session_day(d["datetime"], *timezones) if timezones else d["datetime"].dt.normalize()
    d["is_first_of_day"] = day != day.shift()
    d["is_last_of_day"] = day != day.shift(-1)
    d["prev_datetime"] = d["datetime"].shift()
    d["prev_is_last_of_day"] = d["is_last_of_day"].shift(fill_value=False)
    d["delta_h"] = (d["datetime"] - d["prev_datetime"]).dt.total_seconds() / 3600

    gaps = d[d["delta_h"] > timeframe_hours].copy()
    is_session_break = gaps["prev_is_last_of_day"] & gaps["is_first_of_day"]
    gaps["kind"] = is_session_break.map({True: "pausa de sessão", False: "anomalia"})
    return gaps[["prev_datetime", "datetime", "delta_h", "kind"]]


def missing_weekdays(df: pd.DataFrame) -> list[pd.Timestamp]:
    """Dias úteis (segunda a sexta) sem candle entre o primeiro e o último: no D1 todo candle é o primeiro e o último do
    seu dia, então um buraco não aparece em `classify_gaps`."""
    days = df["datetime"].dt.normalize()
    return list(pd.bdate_range(days.min(), days.max()).difference(days))


def timeframe_hours(timeframe: str) -> float:
    return {"M": 1 / 60, "H": 1, "D": 24, "W": 168}[timeframe[0]] * int(timeframe[1:])


def quality_report(df: pd.DataFrame, tf_hours: float = 1, timezones: tuple[str, str] | None = None) -> dict:
    ohlc_bad = (
        (df["high"] < df[["open", "close"]].max(axis=1))
        | (df["low"] > df[["open", "close"]].min(axis=1))
        | (df["high"] < df["low"])
    )
    gaps = classify_gaps(df, tf_hours, timezones)
    anomalies = gaps[gaps["kind"] == "anomalia"]
    return {
        "candles": len(df),
        "inicio": df["datetime"].min(),
        "fim": df["datetime"].max(),
        "datetimes_duplicados": int(df["datetime"].duplicated().sum()),
        "ohlc_inconsistentes": int(ohlc_bad.sum()),
        "pausas_de_sessao": int((gaps["kind"] == "pausa de sessão").sum()),
        "anomalias_intra_sessao": anomalies,
        "candles_por_ano": df["datetime"].dt.year.value_counts().sort_index(),
    } | ({"dias_uteis_sem_candle": missing_weekdays(df)} if tf_hours == 24 and len(df) else {})


def print_report(rep: dict, title: str = "bronze") -> None:
    print(f"\n=== Relatório de qualidade: {title} ===")
    print(f"Candles: {rep['candles']} | {rep['inicio']} -> {rep['fim']}")
    print(f"Datetimes duplicados: {rep['datetimes_duplicados']}")
    print(f"Candles com OHLC inconsistente: {rep['ohlc_inconsistentes']}")
    print(f"Pausas de sessão (diárias/fim de semana/feriados): {rep['pausas_de_sessao']}")
    anomalies = rep["anomalias_intra_sessao"]
    print(f"Buracos no meio de uma sessão: {len(anomalies)}")
    if len(anomalies):
        print(anomalies.tail(20).to_string(index=False))
    missing = rep.get("dias_uteis_sem_candle")
    if missing is not None:
        years = pd.Series([d.year for d in missing], dtype="int64").value_counts().sort_index()
        print(f"Dias úteis sem candle: {len(missing)} | por ano: {years.to_dict()} | "
              f"últimos: {', '.join(d.strftime('%Y-%m-%d') for d in missing[-8:])}")
    print("\nCandles por ano:")
    print(rep["candles_por_ano"].to_string())
