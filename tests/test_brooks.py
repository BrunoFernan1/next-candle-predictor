import numpy as np
import pandas as pd
import pytest

from ncp.features.brooks import bar_features, micro_channel_features, pullback_counts, swing_features
from ncp.features.build import build_features, feature_columns
from tests.test_feature_groups import synthetic_m30, to_h1

BROOKS = ["barras", "swings", "micro_canais", "pullbacks"]


def bars(high, low, open_=None, close=None) -> pd.DataFrame:
    high, low = np.asarray(high, float), np.asarray(low, float)
    mid = (high + low) / 2
    return pd.DataFrame({"datetime": pd.date_range("2026-10-05 02:00", periods=len(high), freq="h"),
                         "open": mid if open_ is None else open_, "high": high, "low": low,
                         "close": mid if close is None else close})


@pytest.fixture(scope="module")
def h1():
    return to_h1(synthetic_m30(weeks=8))


@pytest.fixture(scope="module")
def full(h1):
    return build_features(h1, BROOKS)


@pytest.mark.parametrize("t", [30, 211, 487, 650, 799])
def test_brooks_no_lookahead(h1, full, t):
    cols = [c for c in feature_columns(full) if c.startswith(("bar_", "swing_", "mc_", "pb_"))]
    trunc = build_features(h1.iloc[: t + 1], BROOKS)
    pd.testing.assert_series_equal(trunc[cols].iloc[-1].astype(float), full[cols].iloc[t].astype(float),
                                   check_names=False)


def test_later_start_converges(h1, full):
    """Começar a leitura semanas depois (como o app faria) reproduz os mesmos valores no fim."""
    cols = [c for c in feature_columns(full) if c.startswith(("bar_", "swing_", "mc_", "pb_"))]
    tail = build_features(h1.iloc[300:].reset_index(drop=True), BROOKS)
    np.testing.assert_allclose(tail[cols].tail(100).to_numpy(float), full[cols].tail(100).to_numpy(float),
                               rtol=1e-9)


def test_swings_are_known_one_bar_later():
    df = bars([1, 3, 2, 4, 5, 3, 3.5], [0, 2, 1, 3, 4, 2, 2.5])
    out = swing_features(df, ref_window=1)
    assert np.isnan(out["swing_high_age"][1])                 # o topo da barra 1 ainda não é conhecido
    assert out["swing_high_age"][2] == 1 and out["swing_high_age"][3] == 2
    assert out["swing_high_dist_pct"][2] == pytest.approx((1.5 - 3) / 1.5 * 100)
    assert out["swing_high_age"][5] == 1 and out["swing_high_vs_prev"][5] == 1      # topo 5 > topo 3
    assert out["swing_high_double_dist"][5] == pytest.approx((5 - 3) / (3 - 2))   # em barras médias (janela 1)


def test_micro_channel_lengths():
    df = bars([6, 7, 7, 8, 7.5, 8], [5, 6, 6, 7, 6.5, 7])
    out = micro_channel_features(df)
    assert list(out["mc_bull_len"]) == [0, 1, 2, 3, 0, 1]                 # mínima igual à anterior conta
    assert list(out["mc_bull_break_after"]) == [0, 0, 0, 0, 3, 0]         # 1º pullback depois de 3 barras
    assert list(out["mc_bull_prev_len"]) == [0, 0, 0, 0, 3, 3]


def test_h1_h2_counting_and_resets():
    high = [10, 12, 11, 11.5, 11.2, 11.0, 11.8, 13, 12, 12.5]
    low = [9, 10.5, 10, 10.2, 10, 9.8, 10.5, 11.5, 9.5, 10]
    out = pullback_counts(bars(high, low))
    assert list(out["pb_h_signal"][:8]) == [0, 0, 0, 1, 0, 0, 2, 0]       # H1 na barra 3, H2 na 6
    assert out["pb_h_count"][7] == 0                                       # nova máxima zera
    assert out["pb_h_signal"][8] == 0 and out["pb_h_count"][8] == 0        # perdeu o início da perna (9.8)
    # barras seguidas subindo contam uma vez
    rising = pullback_counts(bars([10, 12, 11, 11.3, 11.6, 11.1, 11.4], [9, 10, 10, 10, 10, 10, 10]))
    assert list(rising["pb_h_signal"]) == [0, 0, 0, 1, 0, 0, 2]


def test_l_counts_mirror_h_counts():
    rng = np.random.default_rng(3)
    close = 100 + np.cumsum(rng.normal(0, 1, 300))
    high, low = close + rng.uniform(0.1, 1, 300), close - rng.uniform(0.1, 1, 300)
    a = pullback_counts(bars(high, low))
    b = pullback_counts(bars(-low, -high))
    assert (a["pb_l_signal"].to_numpy() == b["pb_h_signal"].to_numpy()).all()
    assert (a["pb_l_count"].to_numpy() == b["pb_h_count"].to_numpy()).all()
    assert a["pb_h_signal"].max() >= 2 and a["pb_l_signal"].max() >= 2


def test_bar_types():
    df = bars(high=[10, 9.5, 9.4, 10.5, 10, 9.8], low=[8, 8.5, 8.6, 7.5, 8, 8.8],
              open_=[9, 9, 9, 8, 9.3, 9], close=[9.5, 9.2, 9.0, 10.4, 8.1, 9.3])
    out = bar_features(df, ref_window=2, ema=2, min_tail=1 / 3, close_zone=1 / 3)
    assert out["bar_reversal"][0] == 1            # corpo de alta, cauda inferior 0,5 da barra, fecha a 0,75
    assert out["bar_reversal"][3] == 0            # alta forte, mas cauda inferior só 1/6 da barra
    assert out["bar_reversal"][4] == -1           # corpo de baixa, cauda superior 0,35, fecha a 0,05
    assert list(out["bar_ii"]) == [0, 0, 1, 0, 0, 1]          # 4 e 5 são inside seguidos
    assert list(out["bar_ioi"]) == [0, 0, 0, 0, 1, 0] and out["bar_oo"].sum() == 0
    assert out["bar_body_signed"][3] == pytest.approx((10.4 - 8) / 3)
    assert out["bar_size_rel"][2] == pytest.approx(0.8 / ((2 + 1) / 2))
    ioi = bar_features(bars([10, 9, 11, 10], [8, 8.5, 7, 8]), 2, 2, 1 / 3, 1 / 3)
    assert list(ioi["bar_ioi"]) == [0, 0, 0, 1]


def test_structure_endpoint(tmp_path, h1):
    import sqlalchemy
    from fastapi.testclient import TestClient

    from ncp.data import bronze
    from ncp.live.server import create_app

    eng = sqlalchemy.create_engine(f"sqlite:///{(tmp_path / 's.db').as_posix()}")
    bronze.ensure_table(eng, "bronze_ger40_h1")
    bronze.upsert(eng, "bronze_ger40_h1", h1, "Ger40", "H1")
    with TestClient(create_app(start_feed=False, engine=eng)) as client:
        d = client.get("/api/structure?limit=50").json()
    rows = d["rows"]
    assert len(rows) == 50 and rows[-1]["time"] == h1["datetime"].max().strftime("%Y-%m-%d %H:%M:%S")
    assert rows[-1]["swing"] is None                      # o último candle ainda não pode ser topo/fundo
    assert d["mc_default_min"] >= 1
    full = pullback_counts(h1)
    assert [r["h"] for r in rows] == list(full["pb_h_signal"].tail(50).astype(int))
