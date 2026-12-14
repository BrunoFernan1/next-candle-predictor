import copy
import dataclasses

import pandas as pd
import pytest

from ncp.config import get_settings
from ncp.features.target import TargetSpec
from ncp.training.dataset import load_training_data
from ncp.training.lab import CONTROL
from ncp.training.run_baselines import frame_loss
from ncp.training.target_holdout import (MODEL, RAW, baselines_verdict, group_verdict, holdout_predictions,
                                         holdout_window)
from tests.test_feature_groups import synthetic_m30, to_h1

TARGET = TargetSpec("holdout_teste", "formato_candle", (1,), components=("maxima", "amplitude"),
                    quantiles=(0.1, 0.5, 0.9), reference_window=5, calibration_months=1,
                    recipe="lightgbm__sem_peso", baseline_rivals=("quantil_constante__sem_peso",))


def synthetic_h1():
    h1 = to_h1(synthetic_m30(weeks=40))
    h1["datetime"] -= pd.Timedelta(weeks=30)                    # 2025-08-04 a 2026-05-08 (semanas inteiras)
    return h1


@pytest.fixture(scope="module")
def setup():
    s = copy.deepcopy(get_settings())
    s["validation"].update(holdout_start="2026-03-01", holdout_end="2026-04-15")   # há dados depois do fim
    data = load_training_data(synthetic_h1(), target=TARGET)
    return data, s, holdout_predictions(data, TARGET, s)


@pytest.fixture(scope="module")
def with_groups(setup):
    _, s, _ = setup
    data = load_training_data(synthetic_h1(), groups=["barras"], target=TARGET)
    return data, holdout_predictions(data, TARGET, s, ["barras"])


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


def test_groups_bring_the_control_trained_and_calibrated_like_before(setup, with_groups):
    _, _, (base, _) = setup
    data, (preds, _) = with_groups
    assert set(preds) == {MODEL, RAW, CONTROL, "quantil_constante__sem_peso"}
    assert any(c.startswith("bar_") for c in data.columns)
    pd.testing.assert_frame_equal(preds[CONTROL], base[MODEL])   # controle = o modelo do holdout sem grupos
    assert not preds[MODEL]["q_0.5"].equals(preds[CONTROL]["q_0.5"])


def test_group_verdict_needs_a_better_mean_and_no_worse_output(setup, with_groups):
    _, s, _ = setup
    _, (preds, _) = with_groups
    control, q = preds[CONTROL], ["q_0.1", "q_0.5", "q_0.9"]
    by_output, mean, ok = group_verdict({MODEL: control, CONTROL: control}, TARGET, s)
    assert not ok and (by_output["diff_media"] == 0).all() and mean["horizonte"].tolist() == ["media"]

    perfect = control.copy()
    perfect[q] = perfect[["y"] * 3].to_numpy()                   # perda zero nas duas saídas
    assert group_verdict({MODEL: perfect, CONTROL: control}, TARGET, s)[2]

    mixed = perfect.copy()                                       # máxima perfeita, amplitude deslocada para cima
    amp = mixed["horizon"] == "amplitude_1"
    gain = frame_loss(control[~amp], TARGET).mean()              # o que a máxima perfeita ganha
    mixed.loc[amp, q] = control.loc[amp, q].to_numpy() + 0.5 * gain   # piora a amplitude em menos que isso
    by_output, mean, ok = group_verdict({MODEL: mixed, CONTROL: control}, TARGET, s)
    assert mean["diff_media"].iloc[0] < 0 and mean["p_valor"].iloc[0] < 0.05      # a média melhorou...
    assert by_output.set_index("horizonte").loc["amplitude_1", "diff_media"] > 0   # ...mas uma saída piorou
    assert not ok


def test_without_calibration_the_model_is_the_raw_one(setup):
    data, s, (calibrated, _) = setup
    preds, shifts = holdout_predictions(data, dataclasses.replace(TARGET, calibration_months=None), s)
    assert RAW not in preds and not len(shifts)
    pd.testing.assert_frame_equal(preds[MODEL], calibrated[RAW])


def test_baselines_verdict_uses_the_mean_of_the_outputs(setup):
    _, s, (preds, _) = setup
    naive, other, q = preds["quantil_constante__sem_peso"], "outra", ["q_0.1", "q_0.5", "q_0.9"]
    rivals = ["quantil_constante__sem_peso", other]
    perfect = naive.copy()
    perfect[q] = perfect[["y"] * 3].to_numpy()
    by_output, mean, ok = baselines_verdict({MODEL: perfect, rivals[0]: naive, other: naive}, rivals, TARGET, s)
    assert ok and len(by_output) == 4 and mean["rival"].tolist() == rivals
    assert not baselines_verdict({MODEL: naive, rivals[0]: naive, other: perfect}, rivals, TARGET, s)[2]
    assert not baselines_verdict({MODEL: perfect, rivals[0]: naive, other: perfect}, rivals, TARGET, s)[2]  # vence só uma
    mixed = perfect.copy()
    amp = mixed["horizon"] == "amplitude_1"
    gain = frame_loss(naive[~amp], TARGET).mean()
    mixed.loc[amp, q] = naive.loc[amp, q].to_numpy() + 0.5 * gain
    _, mean, ok = baselines_verdict({MODEL: mixed, rivals[0]: naive, other: naive}, rivals, TARGET, s)
    assert (mean["diff_media"] < 0).all() and not ok                               # a média melhora, uma saída piora
