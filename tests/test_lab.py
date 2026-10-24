import pandas as pd
import pytest

from ncp.training import lab
from ncp.training.dataset import load_training_data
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
