import copy
import sys

import mlflow
import pandas as pd
import pytest

from ncp.config import get_settings
from ncp.features.target import target_spec
from ncp.training import lab
from ncp.training.dataset import load_training_data
from ncp.training.run_baselines import evaluate
from ncp.training.splits import walk_forward_folds
from tests.test_feature_groups import synthetic_m30, to_h1

HORIZONS = [1, 2, 3]


@pytest.fixture(scope="module")
def data():
    m30 = synthetic_m30(weeks=40)
    return load_training_data(to_h1(m30), ["medias", "diario"], m30)


@pytest.fixture(scope="module")
def folds(data):
    return walk_forward_folds(data["datetime"], "2026-10", 3)[-2:]


def test_experiment_groups_and_features(data):
    assert lab.experiment_groups("controle") == []
    assert lab.experiment_groups("medias+diario") == ["medias", "diario"]
    with pytest.raises(SystemExit):
        lab.experiment_groups("medias+astrologia")
    base = lab.experiment_features(data, [])
    medias = lab.experiment_features(data, ["medias"])
    assert len(base) == 50 and not any(c.startswith(("ma_", "day_")) for c in base)
    assert medias[:50] == base and all(c.startswith("ma_") for c in medias[50:])
    assert lab.group_of("ma_w1_sma200_dist_pct") == "medias" and lab.group_of("return_1_pct") == "base"


def test_cache_key_changes_with_features_and_data(data, folds):
    feats = lab.experiment_features(data, [])
    key = lab.cache_key("random_forest__sem_peso", data, feats, folds, HORIZONS)
    assert key == lab.cache_key("random_forest__sem_peso", data, feats, folds, HORIZONS)
    assert key != lab.cache_key("random_forest__sem_peso", data, feats[:-1], folds, HORIZONS)
    changed = data.copy()
    changed.loc[changed.index[-1], feats[0]] += 1
    assert key != lab.cache_key("random_forest__sem_peso", changed, feats, folds, HORIZONS)


def test_run_recipe_with_empty_values_and_cache(data, folds, tmp_path, monkeypatch):
    monkeypatch.setattr(lab, "CACHE_DIR", tmp_path)
    feats = lab.experiment_features(data, ["medias", "diario"])
    assert data[feats].isna().any().any()                     # SMA200 dos timeframes maiores ainda vazia
    preds, imp = lab.run_recipe("random_forest__sem_peso", data, folds, feats, HORIZONS)
    assert set(preds["horizon"]) == set(HORIZONS) and preds["p"].between(0, 1).all()
    assert set(preds["fold"]) == {str(f.test_month) for f in folds}
    assert imp["importancia"].sum() == pytest.approx(1) and set(imp["grupo"]) == {"base", "medias", "diario"}
    assert len(list(tmp_path.glob("*.pkl"))) == 1
    again, _ = lab.run_recipe("random_forest__sem_peso", data, folds, feats, HORIZONS)   # do cache
    pd.testing.assert_frame_equal(preds, again)

    naive, imp_naive = lab.run_recipe("taxa_constante__window_48m", data, folds, feats, HORIZONS)
    assert imp_naive["importancia"].isna().all() and len(naive) == len(preds)
    with pytest.raises(SystemExit):
        lab.run_recipe("rede__gru_L3_h8", data, folds, feats, HORIZONS)


def test_main_logs_every_experiment_after_freeing_its_predictions(data, folds, tmp_path, monkeypatch):
    """O laboratório libera as previsões de cada experimento depois de registrá-lo: cada run tem as métricas das
    previsões do cache e todas recebem o critério da média (Holm entre os experimentos da execução)."""
    settings = copy.deepcopy(get_settings())
    settings["validation"]["walk_forward_start"] = "2026-10"          # os mesmos folds da fixture
    monkeypatch.setattr(lab, "get_settings", lambda: settings)
    monkeypatch.setattr(lab, "load_training_data", lambda groups, target: data)
    monkeypatch.setattr(lab, "split_holdout", lambda df, purge: (df, df.iloc[:0]))
    monkeypatch.setattr(lab, "cache_dir", lambda: tmp_path)
    monkeypatch.setattr(lab, "check_mlflow", lambda experiment: None)
    experiments = ["medias", "diario", "medias+diario"]
    monkeypatch.setattr(sys, "argv", ["lab", "--folds", "2", "--experimentos", *experiments])
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(uri)
    exp_id = mlflow.create_experiment("lab_teste", (tmp_path / "artifacts").as_uri())
    mlflow.set_experiment(experiment_id=exp_id)
    try:
        lab.main()
    finally:
        mlflow.set_tracking_uri(previous)

    runs = {r.data.tags["grupos"]: r for r in mlflow.MlflowClient(tracking_uri=uri).search_runs([exp_id])}
    assert sorted(runs) == sorted(experiments)
    target, cached = target_spec("direcao"), sorted(tmp_path.glob("*.pkl"))
    for name, run in runs.items():
        feats = lab.experiment_features(data, lab.experiment_groups(name))
        preds, _ = lab.run_recipe(settings["lab"]["recipe"], data, folds, feats, target.outputs, target)
        assert run.data.metrics["logloss_media"] == pytest.approx(evaluate(preds, settings, target)[0]["logloss_media"])
        assert run.data.tags["vence_controle_media"] in {"True", "False"}
    assert sorted(tmp_path.glob("*.pkl")) == cached                    # as previsões acima vieram do cache
