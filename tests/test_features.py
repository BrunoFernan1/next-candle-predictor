import numpy as np
import pandas as pd
import pytest

from ncp.features.build import build_dataset, build_features, feature_columns
from ncp.features.candles import candle_features
from ncp.features.target import build_targets


def synthetic_bronze(weeks: int = 3, seed: int = 0) -> pd.DataFrame:
    """Sessões 02h–21h de segunda a sexta, preços em passeio aleatório."""
    days = pd.bdate_range("2026-09-07", periods=weeks * 5)
    times = [d + pd.Timedelta(hours=h) for d in days for h in range(2, 22)]
    rng = np.random.default_rng(seed)
    close = 20000 + np.cumsum(rng.normal(0, 20, len(times)))
    open_ = np.r_[close[0], close[:-1]] + rng.normal(0, 5, len(times))
    high = np.maximum(open_, close) + rng.uniform(0, 15, len(times))
    low = np.minimum(open_, close) - rng.uniform(0, 15, len(times))
    return pd.DataFrame({
        "datetime": pd.to_datetime(times), "open": open_, "high": high, "low": low, "close": close,
        "tick_volume": rng.integers(500, 5000, len(times)), "spread": 75, "real_volume": 0,
    })


def candles(rows) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    df["datetime"] = pd.date_range("2026-10-05 02:00", periods=len(df), freq="h")
    return df


@pytest.fixture(scope="module")
def bronze_df():
    return synthetic_bronze()


@pytest.fixture(scope="module")
def full_features(bronze_df):
    return build_features(bronze_df)


def assert_same_row(a: pd.Series, b: pd.Series):
    pd.testing.assert_series_equal(a.astype(float), b.astype(float), check_names=False, rtol=1e-12)


@pytest.mark.parametrize("t", [25, 60, 119, 200, 299])
def test_no_lookahead(bronze_df, full_features, t):
    """Features de t calculadas só com o passado == calculadas com a base inteira."""
    cols = feature_columns(full_features)
    truncated = build_features(bronze_df.iloc[: t + 1])
    assert_same_row(truncated[cols].iloc[-1], full_features[cols].iloc[t])


@pytest.mark.parametrize("t", [60, 119, 200, 299])
def test_live_tail_matches_training(bronze_df, full_features, t):
    """Modo ao vivo: histórico desde o início do dia anterior basta para reproduzir o treino."""
    cols = feature_columns(full_features)
    day = bronze_df["datetime"].dt.normalize()
    prev_day = day[day < day.iloc[t]].max()
    tail = bronze_df[(day >= prev_day) & (bronze_df.index <= t)]
    live = build_features(tail)
    assert_same_row(live[cols].iloc[-1], full_features[cols].iloc[t])


def test_windows_cross_days(bronze_df, full_features):
    first_of_day_2 = 20  # 1º candle (02h) do 2º dia
    assert full_features["candle_order"].iloc[first_of_day_2] == 1
    assert full_features["complete"].iloc[first_of_day_2]  # janelas usam o dia anterior
    expected = candle_features(bronze_df)["bullish"].iloc[11:21].sum()
    assert full_features["total_bullish_last_10_candles"].iloc[first_of_day_2] == expected


def test_candle_patterns():
    cf = candle_features(candles([
        [100, 110, 90, 105],   # 0 alta
        [104, 108, 95, 100],   # 1 baixa, inside do 0
        [99, 115, 85, 112],    # 2 alta, outside do 1, reverse (baixa -> alta fechando >= máxima anterior 108)
        [112, 120, 90, 118],   # 3 alta, trend (alta após alta, mínima 90 >= 85)
        [100, 100, 100, 100],  # 4 máxima == mínima
    ]))
    assert list(cf["bullish"]) == [1, 0, 1, 1, 0]
    assert list(cf["bearish"]) == [0, 1, 0, 0, 0]
    assert list(cf["inside"]) == [0, 1, 0, 0, 1]
    assert list(cf["outside"]) == [0, 0, 1, 0, 0]
    assert list(cf["reverse"]) == [0, 0, 1, 0, 0]
    assert list(cf["trend"]) == [0, 0, 0, 1, 0]
    assert cf["candle_body_percentage"].iloc[4] == 0.0
    assert cf["directional_force_percentage"].iloc[4] == 0.0
    assert cf["directional_force_percentage"].iloc[0] == pytest.approx(1 - (110 - 105) / 20)


def test_targets():
    times = pd.to_datetime([
        "2026-10-08 20:00", "2026-10-08 21:00",  # quinta
        "2026-10-09 02:00", "2026-10-09 21:00",  # sexta
        "2026-10-12 02:00",                      # segunda
    ])
    df = pd.DataFrame({"datetime": times, "close": [100.0, 101.0, 101.0, 99.0, 105.0]})
    t = build_targets(df, [1, 2])
    # n=1: qui20->qui21 sobe; qui21->sex02 empate=0 (pausa noturna vale); sex02->sex21 cai;
    #      sex21->seg vazio (fim de semana); último sem futuro
    assert t["target_1"].iloc[:3].tolist() == [1.0, 0.0, 0.0]
    assert t["target_1"].iloc[3:].isna().all()
    # n=2: qui20->sex02 sobe; qui21->sex21 cai; sex02->seg vazio
    assert t["target_2"].iloc[:2].tolist() == [1.0, 0.0]
    assert t["target_2"].iloc[2:].isna().all()


def test_dataset_has_only_complete_rows(bronze_df):
    data = build_dataset(bronze_df)
    assert data["complete"].all()
    assert data[feature_columns(data)].notna().all().all()
    assert {"target_1", "target_2", "target_3"} <= set(data.columns)
