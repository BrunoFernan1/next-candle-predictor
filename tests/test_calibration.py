import numpy as np
import pandas as pd
import pytest

from ncp.features.target import TargetSpec
from ncp.training.calibration import apply_shifts, conformal_shifts, rolling_calibration

QS = (0.1, 0.5, 0.9)
TARGET = TargetSpec("cal_teste", "formato_candle", (1,), components=("amplitude",), quantiles=QS, reference_window=5)
Z90 = 1.2815515655446004                        # quantil 0,9 da normal padrão


def test_shifts_fix_a_band_that_is_too_narrow():
    rng = np.random.default_rng(0)
    y_cal, y_new = rng.normal(size=20000), rng.normal(size=20000)
    narrow = np.tile([-0.5, 0.0, 0.5], (20000, 1))          # faixa estreita demais (cobre ~38%)
    c = conformal_shifts(y_cal, narrow, QS)
    Q = apply_shifts(narrow, c)
    for i, q in enumerate(QS):
        assert (y_new <= Q[:, i]).mean() == pytest.approx(q, abs=0.01)
    assert ((y_new >= Q[:, 0]) & (y_new <= Q[:, 2])).mean() == pytest.approx(0.8, abs=0.01)


def test_calibrated_band_needs_almost_no_shift():
    rng = np.random.default_rng(1)
    y = rng.normal(size=50000)
    exact = np.tile([-Z90, 0.0, Z90], (50000, 1))
    assert np.abs(conformal_shifts(y, exact, QS)).max() < 0.02


def test_shift_scales_with_band_width_and_keeps_order():
    Q = np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])
    out = apply_shifts(Q, np.array([-0.5, 0.1, 0.5]))
    np.testing.assert_allclose(out, [[0.0, 2.2, 4.0], [0.0, 22.0, 40.0]])
    crossed = apply_shifts(Q, np.array([0.0, 2.0, 0.0]))                      # deslocamento absurdo: reordena
    assert (np.diff(crossed, axis=1) >= 0).all()


def monthly_preds(months=8, per_month=300, seed=2):
    """Previsões fixas (-1, 0, 1) com alvo de escala diferente a cada mês."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in pd.period_range("2025-01", periods=months, freq="M"):
        dts = pd.date_range(m.start_time + pd.Timedelta(hours=2), periods=per_month, freq="h")
        scale = 0.5 + 0.25 * (m.month - 1)
        rows.append(pd.DataFrame({"datetime": dts, "horizon": "amplitude_1", "fold": str(m),
                                  "y": rng.normal(0, scale, per_month), "q_0.1": -1.0, "q_0.5": 0.0, "q_0.9": 1.0,
                                  "close": 20000.0}))
    return pd.concat(rows, ignore_index=True)


def test_rolling_calibration_uses_only_previous_months():
    preds = monthly_preds()
    out, shifts = rolling_calibration(preds, TARGET, months=3, purge=2)
    month = preds["datetime"].dt.to_period("M")
    assert sorted(out["fold"].unique()) == [str(m) for m in pd.period_range("2025-04", "2025-08", freq="M")]
    m = pd.Period("2025-06", "M")
    cal = preds[month.isin([m - 3, m - 2, m - 1])].iloc[:-2]                 # sem os 2 últimos (purga)
    expected = conformal_shifts(cal["y"].to_numpy(), cal[["q_0.1", "q_0.5", "q_0.9"]].to_numpy(), QS)
    row = shifts[shifts["mes"] == "2025-06"].iloc[0]
    np.testing.assert_allclose([row["c_q_0.1"], row["c_q_0.5"], row["c_q_0.9"]], expected)

    changed = preds.copy()
    changed.loc[month == m, "y"] *= 100                                       # o próprio mês não influencia
    again, _ = rolling_calibration(changed, TARGET, months=3, purge=2)
    cols = ["q_0.1", "q_0.5", "q_0.9"]
    pd.testing.assert_frame_equal(out.loc[out["fold"] == str(m), cols].reset_index(drop=True),
                                  again.loc[again["fold"] == str(m), cols].reset_index(drop=True))
