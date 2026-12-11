import copy
import json

import mlflow
import numpy as np
import pandas as pd
import pytest

from ncp.config import get_settings
from ncp.training import run_baselines
from ncp.training.dataset import load_training_data
from ncp.training.metrics import block_bootstrap_diff, coverage_report, probability_metrics
from ncp.training.models import ConstantRate, Persistence
from ncp.training.pyfunc_model import DirectionModel
from ncp.training.splits import walk_forward_folds
from ncp.training.weights import WeightScheme, configured_schemes
from tests.test_features import synthetic_bronze


def hourly_sessions(start="2026-01-05", days=70) -> pd.Series:
    d = pd.bdate_range(start, periods=days)
    return pd.Series([x + pd.Timedelta(hours=h) for x in d for h in range(2, 22)])


@pytest.fixture(scope="module")
def dts():
    return hourly_sessions()


def test_folds_are_monthly_sequential_and_disjoint(dts):
    folds = walk_forward_folds(dts, "2026-02", purge=3)
    months = [str(f.test_month) for f in folds]
    assert months == ["2026-02", "2026-03", "2026-04"]
    all_test = np.concatenate([f.test_idx for f in folds])
    assert len(all_test) == len(np.unique(all_test))
    for f in folds:
        assert (dts.iloc[f.test_idx].dt.to_period("M") == f.test_month).all()


def test_purge_keeps_train_targets_out_of_test(dts):
    purge = 3
    for f in walk_forward_folds(dts, "2026-02", purge=purge):
        first_test = f.test_idx[0]
        assert f.train_idx.max() == first_test - purge - 1
        # o target de horizonte n<=purge da última linha de treino ainda cai antes do teste
        assert f.train_idx.max() + purge < first_test
        assert (dts.iloc[f.train_idx] < f.test_start).all()


def test_unsorted_datetimes_rejected(dts):
    with pytest.raises(ValueError):
        walk_forward_folds(dts.iloc[::-1], "2026-02", purge=3)


def test_half_life_weights():
    ref = pd.Timestamp("2026-01-01")
    six_months = pd.Timedelta(days=6 * 365.25 / 12)
    dt = pd.Series([ref, ref - six_months, pd.Timestamp("2024-01-01")])
    w = WeightScheme("half_life", 6).weights(dt, ref)
    assert w[0] == pytest.approx(1.0)
    assert w[1] == pytest.approx(0.5)  # exatamente uma meia-vida atrás
    assert w[0] > w[1] > w[2]


def test_window_and_none_weights():
    ref = pd.Timestamp("2026-01-01")
    dt = pd.Series(pd.to_datetime(["2025-12-01", "2025-06-01", "2024-01-01"]))
    assert list(WeightScheme("window", 12).weights(dt, ref)) == [1.0, 1.0, 0.0]
    assert list(WeightScheme("none").weights(dt, ref)) == [1.0, 1.0, 1.0]
    assert WeightScheme("window", 12).name == "window_12m"


def test_naive_models():
    X = pd.DataFrame({"bullish": [1, 1, 0, 0, 1]})
    y = np.array([1, 0, 0, 0, 1])
    w = np.ones(5)
    assert ConstantRate().fit(X, y, w).predict_up(X)[0] == pytest.approx(0.4)
    p = Persistence().fit(X, y, w).predict_up(pd.DataFrame({"bullish": [1, 0]}))
    assert p == pytest.approx([2 / 3, 0.0])


def test_coverage_report_perfect_model():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.1, 0.6, 0.45])
    close = np.array([100.0, 100.0, 100.0, 100.0])
    future = np.array([110.0, 90.0, 101.0, 99.0])
    cost = np.full(4, 1.0)
    rep = coverage_report(y, p, close, future, cost, [0.5, 1.0])
    top = rep.iloc[0]
    assert top["n"] == 2 and top["taxa_acerto"] == 1.0
    assert top["pontos_liquidos_medio"] == pytest.approx(9.0)  # 10 de movimento - 1 de custo
    assert rep.iloc[1]["n"] == 4


def test_bootstrap_detects_clear_difference():
    rng = np.random.default_rng(1)
    blocks = np.repeat(np.arange(100), 20)
    b = rng.uniform(0.6, 0.8, len(blocks))
    res_same = block_bootstrap_diff(b, b, blocks, 500)
    assert res_same["diff_media"] == 0.0 and res_same["p_valor"] == 1.0
    res_better = block_bootstrap_diff(b - 0.01, b, blocks, 500)
    assert res_better["diff_media"] < 0 and res_better["p_valor"] == 0.0


def test_probability_metrics_constant():
    m = probability_metrics(np.array([1, 0, 1, 1]), np.full(4, 0.75))
    assert m["auc"] == 0.5
    assert m["brier"] == pytest.approx(0.1875)


def test_direction_model_outputs_one_column_per_horizon():
    X = pd.DataFrame({"bullish": [1, 0, 1], "outra": [0.1, 0.2, 0.3]})
    models = {n: ConstantRate().fit(X, np.array([1, 0, 1]), np.ones(3)) for n in (1, 2, 3)}
    out = DirectionModel(models, ["bullish"], {}).predict(None, X)
    assert list(out.columns) == ["prob_up_1", "prob_up_2", "prob_up_3"]
    assert len(out) == 3


def test_walk_forward_selects_from_the_cached_predictions(tmp_path, monkeypatch):
    """O walk-forward guarda só as métricas de cada combinação e relê do cache o vencedor e os ingênuos."""
    settings = copy.deepcopy(get_settings())
    settings["validation"]["walk_forward_start"] = "2026-10"          # 13 semanas: folds out, nov e dez
    data = load_training_data(synthetic_bronze(weeks=13))
    monkeypatch.setattr(run_baselines, "get_settings", lambda: settings)
    monkeypatch.setattr(run_baselines, "load_training_data", lambda: data)
    monkeypatch.setattr(run_baselines, "split_holdout", lambda df: (df, df.iloc[:0]))
    monkeypatch.setattr(run_baselines, "cache_dir", lambda: tmp_path)
    monkeypatch.setattr(run_baselines, "selection_file", lambda: tmp_path / "selection.json")
    monkeypatch.setattr(run_baselines, "ALL_MODELS", run_baselines.NAIVE_MODELS)
    monkeypatch.setattr(run_baselines, "check_mlflow", lambda: None)
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    mlflow.set_experiment(experiment_id=mlflow.create_experiment("wf_teste", (tmp_path / "artifacts").as_uri()))
    try:
        run_baselines.run_walk_forward()
    finally:
        mlflow.set_tracking_uri(previous)

    loss = {p.stem: run_baselines.evaluate(pd.read_pickle(p), settings)[0]["logloss_media"]
            for p in tmp_path.glob("*.pkl")}
    sel = json.loads((tmp_path / "selection.json").read_text(encoding="utf-8"))
    assert len(loss) == len(run_baselines.NAIVE_MODELS) * len(configured_schemes())
    assert sel["winner"] == min(loss, key=loss.get)
    winner = pd.read_pickle(tmp_path / f"{sel['winner']}.pkl")
    conf = np.abs(winner.loc[winner["horizon"] == 1, "p"].to_numpy() - 0.5)
    assert sel["coverage_thresholds"]["1"]["0.1"] == pytest.approx(np.quantile(conf, 0.9))
