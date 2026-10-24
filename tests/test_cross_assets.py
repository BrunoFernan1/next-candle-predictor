import numpy as np
import pandas as pd
import pytest

from ncp.features.build import build_features, feature_columns, groups_of
from ncp.features.cross_assets import asset_features
from tests.test_feature_groups import synthetic_m30, to_h1

LAGS = [1, 3, 5, 10]


@pytest.fixture(scope="module")
def ger():
    return to_h1(synthetic_m30(weeks=6))


@pytest.fixture(scope="module")
def btc():
    """Ativo 24/7 (inclusive fim de semana), preços em passeio aleatório."""
    times = pd.date_range("2026-03-01 00:00", "2026-04-15 23:00", freq="h")
    rng = np.random.default_rng(7)
    close = 60000 + np.cumsum(rng.normal(0, 50, len(times)))
    return pd.DataFrame({"datetime": times, "open": close, "high": close + 10, "low": close - 10, "close": close,
                         "tick_volume": 100, "spread": 10, "real_volume": 0})


@pytest.mark.parametrize("t", [40, 133, 299, 487, 599])
def test_no_lookahead(ger, btc, t):
    full = asset_features(ger, btc, "x", LAGS)
    cut = ger["datetime"].iloc[t]
    trunc = asset_features(ger.iloc[: t + 1], btc[btc["datetime"] <= cut], "x", LAGS)
    pd.testing.assert_series_equal(trunc.iloc[-1], full.iloc[t], check_names=False)
    assert full.iloc[t].notna().all()


def test_values_and_weekend(ger, btc):
    out = asset_features(ger, btc, "x", LAGS)
    c = btc.set_index("datetime")["close"]
    t = 100
    dt = ger["datetime"][t]
    assert out["x_ret_3_pct"][t] == pytest.approx((c[dt] / c[dt - pd.Timedelta(hours=3)] - 1) * 100)
    monday = ger.index[(ger["datetime"].dt.weekday == 0) & (ger["datetime"].dt.hour == 2)][1]
    friday_last = ger["datetime"][monday - 1]
    assert friday_last.weekday() == 4
    since = (c[ger["datetime"][monday]] / c[friday_last] - 1) * 100            # inclui o fim de semana
    assert out["x_since_prev_pct"][monday] == pytest.approx(since)
    ger_ret = (ger["close"][monday] / ger["close"][monday - 1] - 1) * 100
    assert out["x_rel_pct"][monday] == pytest.approx(ger_ret - since)


def test_missing_candle_stays_empty(ger, btc):
    t = 200
    hole = btc[btc["datetime"] != ger["datetime"][t]]
    out = asset_features(ger, hole, "x", LAGS)
    assert out.iloc[t].isna().all()                                           # sem preencher com valor antigo
    assert np.isnan(out["x_since_prev_pct"][t + 1]) and not np.isnan(out["x_ret_1_pct"][t + 1])


def test_group_in_build_features(ger, btc):
    with pytest.raises(ValueError):
        build_features(ger, ["cripto"])
    base = build_features(ger)
    full = build_features(ger, ["cripto"], assets={"BTCUSD": btc})
    new = [c for c in feature_columns(full) if c not in feature_columns(base)]
    assert new == [f"xa_cripto_btcusd_ret_{k}_pct" for k in LAGS] + ["xa_cripto_btcusd_since_prev_pct",
                                                                     "xa_cripto_btcusd_rel_pct"]
    assert full["complete"].equals(base["complete"]) and groups_of(new) == ["cripto"]
