import numpy as np
import pandas as pd
import pytest

from ncp.config import get_settings
from ncp.features.target import TargetSpec
from ncp.training.lab import significantly_worse
from ncp.training.metrics import holm, pinball
from ncp.training.run_baselines import mean_loss, mean_significance

TARGET = TargetSpec("media_teste", "formato_candle", (1, 2), components=("amplitude",), quantiles=(0.1, 0.5, 0.9),
                    reference_window=5)


def test_holm_rejects_in_order_and_stops():
    assert holm([0.01, 0.04, 0.03, 0.005], 0.05) == [True, False, False, True]   # 0,03 > 0,05/2: para aí
    assert holm([0.2, 0.3], 0.05) == [False, False]
    assert holm([0.0, 0.0, 0.0], 0.05) == [True, True, True]


def frames(seed=0, noise=0.0):
    rng = np.random.default_rng(seed)
    dts = pd.date_range("2026-01-05 02:00", periods=600, freq="h")
    out = []
    for n in (1, 2):
        keep = dts if n == 1 else dts[:-50]                              # a saída 2 tem menos candles
        y = rng.normal(1, 0.3, len(keep))
        q = np.column_stack([y - 0.4, y, y + 0.4]) + rng.normal(0, noise, (len(keep), 1))
        out.append(pd.DataFrame({"datetime": keep, "horizon": f"amplitude_{n}", "y": y,
                                 "q_0.1": q[:, 0], "q_0.5": q[:, 1], "q_0.9": q[:, 2]}))
    return pd.concat(out, ignore_index=True)


def test_mean_loss_averages_the_outputs_of_each_candle():
    f = frames(noise=0.2)
    m = mean_loss(f, TARGET)
    one = f[f["horizon"] == "amplitude_1"].set_index("datetime")
    two = f[f["horizon"] == "amplitude_2"].set_index("datetime")
    cols = ["q_0.1", "q_0.5", "q_0.9"]
    t0, last = one.index[0], one.index[-1]                               # o último candle só tem a saída 1
    l1 = pinball(one["y"], one[cols], TARGET.quantiles)
    l2 = pinball(two["y"], two[cols], TARGET.quantiles)
    assert m[t0] == pytest.approx((l1[0] + l2[0]) / 2)
    assert m[last] == pytest.approx(l1[-1])


def test_mean_significance_finds_the_better_model():
    good, bad = frames(seed=1, noise=0.0), frames(seed=1, noise=0.5)
    res = mean_significance({"bom": good, "ruim": bad}, "bom", ["ruim"], get_settings(), TARGET).iloc[0]
    assert res["horizonte"] == "media" and res["diff_media"] < 0 and res["significativo"]


def test_significantly_worse_needs_a_positive_difference_and_a_high_p():
    t = pd.DataFrame({"horizonte": ["a", "b", "c", 4], "diff_media": [0.1, 0.1, -0.1, 0.2],
                      "p_valor": [0.99, 0.5, 0.0, 0.96]})
    assert significantly_worse(t, 0.05) == ["a", "4"]
