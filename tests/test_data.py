import numpy as np
import pandas as pd
import pytest
import sqlalchemy

from ncp.data import bronze, mt5_source
from ncp.data.quality import classify_gaps, quality_report
from ncp.data.update import needs_full_reload

TABLE = "bronze_test_h1"


def make_candles(datetimes) -> pd.DataFrame:
    n = len(datetimes)
    return pd.DataFrame({
        "datetime": pd.to_datetime(datetimes),
        "open": np.full(n, 100.0),
        "high": np.full(n, 101.0),
        "low": np.full(n, 99.0),
        "close": np.full(n, 100.5),
        "tick_volume": np.arange(1, n + 1),
        "spread": np.full(n, 75),
        "real_volume": np.zeros(n, dtype=int),
    })


@pytest.fixture
def engine(tmp_path):
    eng = sqlalchemy.create_engine(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    bronze.ensure_table(eng, TABLE)
    return eng


def test_bronze_table_name():
    assert bronze.bronze_table("Ger40", "H1") == "bronze_ger40_h1"


def test_upsert_is_idempotent(engine):
    df = make_candles(pd.date_range("2026-10-05 02:00", periods=5, freq="h"))
    bronze.upsert(engine, TABLE, df, "Ger40", "H1")
    bronze.upsert(engine, TABLE, df, "Ger40", "H1")
    assert len(bronze.read_bronze(engine, TABLE)) == 5


def test_upsert_replaces_existing_candle(engine):
    df = make_candles(pd.date_range("2026-10-05 02:00", periods=3, freq="h"))
    bronze.upsert(engine, TABLE, df, "Ger40", "H1")
    changed = df.tail(1).copy()
    changed["close"] = 123.0
    bronze.upsert(engine, TABLE, changed, "Ger40", "H1")

    stored = bronze.read_bronze(engine, TABLE)
    assert len(stored) == 3
    assert stored["close"].iloc[-1] == 123.0
    assert bronze.last_datetime(engine, TABLE) == pd.Timestamp("2026-10-05 04:00")


def test_last_datetime_empty_table(engine):
    assert bronze.last_datetime(engine, TABLE) is None


def test_fetch_skips_forming_candle(monkeypatch):
    calls = {}

    def fake_copy_rates_from_pos(symbol, timeframe, start_pos, count):
        calls["start_pos"] = start_pos
        times = pd.date_range("2026-10-05 02:00", periods=count, freq="h").astype("int64") // 10**9
        return np.array(
            [(t, 1.0, 2.0, 0.5, 1.5, 10, 75, 0) for t in times],
            dtype=[("time", "i8"), ("open", "f8"), ("high", "f8"), ("low", "f8"), ("close", "f8"),
                   ("tick_volume", "u8"), ("spread", "i4"), ("real_volume", "u8")],
        )

    monkeypatch.setattr(mt5_source.mt5, "symbol_select", lambda s, e: True)
    monkeypatch.setattr(mt5_source.mt5, "copy_rates_from_pos", fake_copy_rates_from_pos)

    df = mt5_source.fetch_closed_candles("Ger40", "H1", 3)
    assert calls["start_pos"] == 1  # posição 0 = candle em formação
    assert list(df.columns) == mt5_source.RATE_COLUMNS
    assert df["datetime"].iloc[0] == pd.Timestamp("2026-10-05 02:00")


def test_needs_full_reload():
    last = pd.Timestamp("2026-10-01 21:00")
    assert needs_full_reload(pd.Timestamp("2026-10-05 02:00"), last)  # buraco
    assert not needs_full_reload(pd.Timestamp("2026-09-01 02:00"), last)  # sobreposição
    assert not needs_full_reload(pd.Timestamp("2026-10-05 02:00"), None)  # bronze vazia


def test_classify_gaps_session_break_vs_anomaly():
    times = (
        list(pd.date_range("2026-10-05 19:00", "2026-10-05 21:00", freq="h"))  # fim do dia
        + list(pd.date_range("2026-10-06 02:00", "2026-10-06 05:00", freq="h"))  # pausa diária
        + list(pd.date_range("2026-10-06 08:00", "2026-10-06 09:00", freq="h"))  # buraco 05h -> 08h
    )
    gaps = classify_gaps(make_candles(times))
    assert list(gaps["kind"]) == ["pausa de sessão", "anomalia"]
    assert gaps["datetime"].iloc[1] == pd.Timestamp("2026-10-06 08:00")


def test_quality_report_flags_bad_ohlc():
    df = make_candles(pd.date_range("2026-10-05 02:00", periods=3, freq="h"))
    df.loc[1, "high"] = 98.0  # máxima abaixo da abertura/fechamento
    rep = quality_report(df)
    assert rep["ohlc_inconsistentes"] == 1
    assert rep["datetimes_duplicados"] == 0


def test_daily_report_lists_weekdays_without_a_candle():
    days = pd.bdate_range("2025-12-22", "2026-01-05").drop([pd.Timestamp("2025-12-25"), pd.Timestamp("2026-01-01")])
    rep = quality_report(make_candles(days), 24)
    assert [d.strftime("%Y-%m-%d") for d in rep["dias_uteis_sem_candle"]] == ["2025-12-25", "2026-01-01"]
    assert "dias_uteis_sem_candle" not in quality_report(make_candles(days), 1)


def test_merge_sundays_edges():
    from ncp.data.sundays import merge_sundays

    df = make_candles(pd.to_datetime(["2026-10-23", "2026-10-25", "2026-10-26", "2026-10-27"]))
    df["open"], df["high"], df["low"], df["close"] = [10., 20, 21, 30], [12., 25, 24, 33], [9., 19, 15, 29], [11., 22, 23, 31]
    out = merge_sundays(df)
    assert list(out["datetime"].dt.day) == [23, 26, 27]
    assert out.loc[1, ["open", "high", "low", "close"]].tolist() == [20, 25, 15, 23]
    assert out.loc[1, "tick_volume"] == df["tick_volume"].iloc[1:3].sum()
    assert list(merge_sundays(df.iloc[:2])["datetime"].dt.day) == [23]                        # domingo fechado, segunda não
    assert list(merge_sundays(df.iloc[:2], forming=True)["datetime"].dt.day) == [23, 26]
    assert list(merge_sundays(df.iloc[2:])["datetime"].dt.day) == [27]                        # domingo pode ter ficado fora
    pd.testing.assert_frame_equal(merge_sundays(out), out)                                    # já somado: nada muda
    assert merge_sundays(df.iloc[:0]).empty


def test_daily_break_that_follows_new_york_is_not_a_hole():
    """Usa500: a pausa é das 17h às 18h de Nova York = 23:00–00:00 no servidor, mas 22:00–23:00 (dentro do mesmo dia do
    servidor) nas semanas em que só os EUA já mudaram de horário."""
    ny = ("Europe/Berlin", "America/New_York")
    half = lambda a, b: list(pd.date_range(a, b, freq="30min"))
    normal = half("2026-03-03 21:00", "2026-03-03 22:30") + half("2026-03-04 00:00", "2026-03-04 02:00")
    shifted = half("2026-03-10 20:00", "2026-03-10 21:30") + half("2026-03-10 23:00", "2026-03-11 02:00")
    for times in (normal, shifted):
        assert classify_gaps(make_candles(times), 0.5, ny)["kind"].tolist() == ["pausa de sessão"]
    assert classify_gaps(make_candles(shifted), 0.5)["kind"].tolist() == ["anomalia"]          # sem o fuso do pregão
    hole = half("2026-03-04 00:00", "2026-03-04 03:30") + half("2026-03-04 14:30", "2026-03-04 16:00")
    assert classify_gaps(make_candles(hole), 0.5, ny)["kind"].tolist() == ["anomalia"]
