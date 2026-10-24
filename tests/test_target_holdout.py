import copy

import pandas as pd
import pytest

from ncp.config import get_settings
from ncp.features.target import TargetSpec
from ncp.training.dataset import load_training_data
from ncp.training.target_holdout import MODEL, RAW, holdout_predictions, holdout_window
from tests.test_feature_groups import synthetic_m30, to_h1

TARGET = TargetSpec("holdout_teste", "formato_candle", (1,), components=("maxima", "amplitude"),
                    quantiles=(0.1, 0.5, 0.9), reference_window=5, calibration_months=1,
                    recipe="lightgbm__sem_peso", baseline_rivals=("quantil_constante__sem_peso",))


@pytest.fixture(scope="module")
def setup():
    h1 = to_h1(synthetic_m30(weeks=40))
    h1["datetime"] -= pd.Timedelta(weeks=30)                    # 2025-08-04 a 2026-05-08 (semanas inteiras)
    s = copy.deepcopy(get_settings())
    s["validation"].update(holdout_start="2026-03-01", holdout_end="2026-04-15")   # há dados depois do fim
    data = load_training_data(h1, target=TARGET)
    return data, s, holdout_predictions(data, TARGET, s)


def test_only_holdout_months_and_nothing_after_the_end(setup):
    data, s, (preds, shifts) = setup
    start, end = holdout_window(s)
    assert set(preds) == {MODEL, RAW, "quantil_constante__sem_peso"}
    for p in preds.values():
        assert p["datetime"].min() >= start and p["datetime"].max() < end
        assert set(p["fold"]) == {"2026-03", "2026-04"}
    assert sorted(shifts["mes"].unique()) == ["2026-03", "2026-04"]
    assert len(data[data["datetime"] >= end]) > 0                # o teste abaixo não é vazio
    later = data[data["datetime"] >= end].copy()
    num = later.select_dtypes("number").columns
    later[num] = later[num] * 3                                  # features e alvos depois do fim não podem influenciar
    again, _ = holdout_predictions(pd.concat([data[data["datetime"] < end], later]), TARGET, s)
    pd.testing.assert_frame_equal(preds[MODEL], again[MODEL])


def test_calibration_changes_only_the_model(setup):
    _, _, (preds, _) = setup
    q = ["q_0.1", "q_0.5", "q_0.9"]
    assert not preds[MODEL][q].equals(preds[RAW][q])
    pd.testing.assert_frame_equal(preds[MODEL].drop(columns=q), preds[RAW].drop(columns=q))
    assert (preds[MODEL][q].diff(axis=1).iloc[:, 1:] >= 0).all().all()
