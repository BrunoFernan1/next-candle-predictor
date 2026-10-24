import numpy as np
import pandas as pd
import pytest

from ncp.features.build import build_features, feature_columns, groups_of
from ncp.features.daily import daily_features
from ncp.features.moving_averages import bucket_keys, moving_average_features

EMA, SMA = 3, 5            # períodos pequenos: poucas semanas sintéticas bastam
TFS = ["M30", "H1", "H4", "D1", "W1"]


def synthetic_m30(weeks: int = 40, seed: int = 1) -> pd.DataFrame:
    """Sessões 02:00–21:30 (M30) de segunda a sexta, preços em passeio aleatório."""
    days = pd.bdate_range("2026-03-02", periods=weeks * 5)
    times = [d + pd.Timedelta(minutes=30 * i) for d in days for i in range(4, 44)]
    rng = np.random.default_rng(seed)
    close = 20000 + np.cumsum(rng.normal(0, 15, len(times)))
    open_ = np.r_[close[0], close[:-1]] + rng.normal(0, 4, len(times))
    high = np.maximum(open_, close) + rng.uniform(0, 10, len(times))
    low = np.minimum(open_, close) - rng.uniform(0, 10, len(times))
    return pd.DataFrame({"datetime": pd.to_datetime(times), "open": open_, "high": high, "low": low, "close": close,
                         "tick_volume": rng.integers(200, 2000, len(times)), "spread": 75, "real_volume": 0})


def to_h1(m30: pd.DataFrame) -> pd.DataFrame:
    g = m30.groupby(m30["datetime"].dt.floor("h"))
    return pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                         "close": g["close"].last(), "tick_volume": g["tick_volume"].sum(),
                         "spread": 75, "real_volume": 0}).rename_axis("datetime").reset_index()


@pytest.fixture(scope="module")
def m30():
    return synthetic_m30()


@pytest.fixture(scope="module")
def h1(m30):
    return to_h1(m30)


@pytest.fixture(scope="module")
def ma(h1, m30):
    return moving_average_features(h1, m30, EMA, SMA, TFS)


def assert_rows_equal(a: pd.Series, b: pd.Series):
    pd.testing.assert_series_equal(a.astype(float), b.astype(float), check_names=False, rtol=1e-12)


@pytest.mark.parametrize("t", [1200, 1777, 2401, 3333, 3999])
def test_moving_averages_no_lookahead(h1, m30, ma, t):
    """Linha t calculada só com o passado (H1 até t, M30 até o fechamento de t) == base inteira."""
    cut = h1["datetime"].iloc[t]
    trunc = moving_average_features(h1.iloc[: t + 1], m30[m30["datetime"] <= cut + pd.Timedelta(minutes=30)],
                                    EMA, SMA, TFS)
    assert ma.iloc[t].notna().all()
    assert_rows_equal(trunc.iloc[-1], ma.iloc[t])


def test_h1_matches_plain_moving_averages(h1, ma):
    c = h1["close"]
    ema = c.ewm(span=EMA, adjust=False).mean()
    sma = c.rolling(SMA).mean()
    t = 500
    assert ma["ma_h1_ema3_dist_pct"].iloc[t] == pytest.approx((c[t] - ema[t]) / ema[t] * 100)
    assert ma["ma_h1_sma5_dist_pct"].iloc[t] == pytest.approx((c[t] - sma[t]) / sma[t] * 100)
    assert ma["ma_h1_sma5_slope_pct"].iloc[t] == pytest.approx((sma[t] - sma[t - 1]) / sma[t - 1] * 100)


def test_higher_timeframe_uses_forming_candle(h1, ma):
    """D1 às 10h: SMA = (4 fechamentos diários anteriores + close das 10h) / 5; no último H1 do dia = D1 fechado."""
    day = h1["datetime"].dt.normalize()
    daily = h1.groupby(day)["close"].last()
    d = daily.index[10]
    t = h1.index[(h1["datetime"] == d + pd.Timedelta(hours=10))][0]
    sma = (daily.iloc[6:10].sum() + h1["close"][t]) / SMA
    assert ma["ma_d1_sma5_dist_pct"][t] == pytest.approx((h1["close"][t] - sma) / sma * 100)

    last = h1.index[day == d][-1]
    ema_daily = daily.ewm(span=EMA, adjust=False).mean()
    assert ma["ma_d1_ema3_dist_pct"][last] == pytest.approx((daily.iloc[10] - ema_daily.iloc[10]) / ema_daily.iloc[10] * 100)


def test_m30_value_is_the_candle_closing_with_the_h1(h1, m30, ma):
    alone = moving_average_features(m30.rename(columns={}), None, EMA, SMA, ["H1"])   # M30 como "H1"
    t = 400
    j = m30.index[m30["datetime"] == h1["datetime"][t] + pd.Timedelta(minutes=30)][0]
    assert ma["ma_m30_ema3_dist_pct"][t] == pytest.approx(alone["ma_h1_ema3_dist_pct"][j])


def test_side_bars_and_test_flag():
    closes = [100, 101, 102, 103, 104, 98, 97, 99]
    df = pd.DataFrame({"datetime": pd.date_range("2026-10-05 02:00", periods=len(closes), freq="h"),
                       "close": closes})
    df["open"] = df["close"].shift(1).fillna(100)
    df["high"] = df[["open", "close"]].max(axis=1) + 0.5
    df["low"] = df[["open", "close"]].min(axis=1) - 0.5
    out = moving_average_features(df, None, 2, 3, ["H1"])
    sma = df["close"].rolling(3).mean()
    above = (df["close"] > sma).where(sma.notna())
    assert list(out["ma_h1_sma3_side_bars"].iloc[2:5]) == [1, 2, 3]          # acima desde a 1ª SMA
    assert out["ma_h1_sma3_side_bars"].iloc[5] == -1 and not above.iloc[5]     # cruzou para baixo
    assert out["ma_h1_sma3_side_bars"].iloc[6] == -2

    # teste de suporte: abre acima, a mínima toca a média e fecha acima
    bar = pd.DataFrame({"datetime": pd.date_range("2026-10-05 02:00", periods=4, freq="h"),
                        "open": [100, 100, 100, 101.0], "high": [100.5, 100.5, 100.5, 101.5],
                        "low": [99.5, 99.5, 99.5, 99.0], "close": [100, 100, 100, 101.2]})
    t = moving_average_features(bar, None, 2, 3, ["H1"])["ma_h1_sma3_test"]
    assert t.iloc[3] == 1   # SMA3 = (100 + 100 + 101.2) / 3 = 100.4: abriu acima, mínima 99 tocou, fechou acima


def test_daily_features():
    df = pd.DataFrame({"datetime": pd.to_datetime(["2026-10-05 20:00", "2026-10-06 02:00", "2026-10-06 03:00",
                                                   "2026-10-07 02:00"]),
                       "open": [100.0, 110, 112, 120], "high": [105.0, 115, 118, 121],
                       "low": [95.0, 108, 111, 119], "close": [102.0, 112, 116, 120]})
    out = daily_features(df)
    assert np.isnan(out["day_prev_high_dist_pct"][0])                          # sem dia anterior
    assert out["day_prev_high_dist_pct"][2] == pytest.approx((116 - 105) / 116 * 100)
    assert out["day_gap_pct"][1] == pytest.approx((110 / 102 - 1) * 100)
    assert out["day_open_dist_pct"][2] == pytest.approx((116 - 110) / 116 * 100)
    assert out["day_range_position"][2] == pytest.approx((116 - 108) / (118 - 108))
    assert out["day_prev_return_pct"][3] == pytest.approx((116 / 102 - 1) * 100)


def test_bucket_keys_week_starts_sunday():
    dt = pd.Series(pd.to_datetime(["2026-10-12 02:00", "2026-10-16 20:00", "2026-10-19 02:00"]))
    assert list(bucket_keys(dt, "W1")) == list(pd.to_datetime(["2026-10-11", "2026-10-11", "2026-10-18"]))
    assert bucket_keys(dt, "H4")[1] == pd.Timestamp("2026-10-16 20:00")


def test_groups_keep_the_same_rows(h1, m30):
    base = build_features(h1)
    full = build_features(h1, ["medias", "diario"], m30)
    assert full["complete"].equals(base["complete"])                            # mesmas linhas no dataset
    new = [c for c in feature_columns(full) if c not in feature_columns(base)]
    assert new and all(c.startswith(("ma_", "day_")) for c in new)
    assert groups_of(feature_columns(full)) == ["medias", "diario"] and groups_of(feature_columns(base)) == []
    pd.testing.assert_frame_equal(full[feature_columns(base)], base[feature_columns(base)])


def test_short_history_converges(h1, m30):
    """Com histórico suficiente (todas as SMAs completas + EMAs convergidas), começar mais tarde dá o mesmo valor."""
    full = moving_average_features(h1, m30, EMA, SMA, TFS)
    start = h1["datetime"].iloc[0] + pd.Timedelta(weeks=3)
    start -= pd.Timedelta(days=(start.weekday() + 1) % 7)                     # domingo: semana inteira
    tail_h1 = h1[h1["datetime"] >= start]
    tail = moving_average_features(tail_h1, m30[m30["datetime"] >= start], EMA, SMA, TFS)
    rows = tail_h1.index[-50:]
    np.testing.assert_allclose(tail.loc[rows].to_numpy(float), full.loc[rows].to_numpy(float), rtol=1e-6)
