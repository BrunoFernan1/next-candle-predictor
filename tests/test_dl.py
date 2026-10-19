import numpy as np
import pandas as pd
import pytest
import sqlalchemy
import torch

from ncp.data import bronze
from ncp.features.build import build_features, feature_columns
from ncp.live.feed import live_feature_rows
from ncp.training.dl_model import DLConfig, SequenceModel, configured_grid, masked_bce
from ncp.training.metrics import row_logloss
from ncp.training.pyfunc_model import SequenceDirectionModel
from ncp.training.sequences import Standardizer, gather, valid_positions
from tests.test_features import synthetic_bronze


def test_gather_builds_past_windows():
    X = torch.arange(12, dtype=torch.float32).reshape(6, 2)   # linha i = [2i, 2i+1]
    out = gather(X, torch.tensor([2, 5]), 3)
    assert out.shape == (2, 3, 2)
    assert out[0, :, 0].tolist() == [0.0, 2.0, 4.0]      # linhas 0,1,2 (só passado)
    assert out[1, -1].tolist() == [10.0, 11.0]            # última linha da janela = a própria posição
    assert list(valid_positions(np.arange(6), 3)) == [2, 3, 4, 5]


def test_standardizer_constant_column():
    X = np.array([[1.0, 5.0], [3.0, 5.0]])
    Z = Standardizer().fit(X).transform(X)
    assert np.allclose(Z[:, 0], [-1, 1]) and np.allclose(Z[:, 1], 0)


def test_masked_bce_ignores_missing_targets():
    logits = torch.tensor([[10.0, -10.0]])
    y = torch.tensor([[1.0, 1.0]])
    assert float(masked_bce(logits, y, torch.tensor([[1.0, 0.0]]))) < 1e-3   # o horizonte errado está mascarado


def synthetic_sequence_task(n=2400, seed=0):
    """Target depende de duas linhas consecutivas: só um modelo sequencial acerta."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3)).astype(np.float32)
    signal = X[:, 0] + np.r_[0.0, X[:-1, 1]]
    Y = np.stack([(signal > 0), (signal > 0.3), (signal > -0.3)], axis=1).astype(np.float32)
    Y[::50, 1] = np.nan    # horizontes sem target (como o fim de semana)
    return X, Y


@pytest.fixture(scope="module")
def trained():
    X, Y = synthetic_sequence_task()
    m = SequenceModel(DLConfig("gru", 3, 16, seed=0)).fit(X, Y, np.arange(2000), purge=3)
    return m, X, Y


def test_sequence_model_learns_temporal_pattern(trained):
    m, X, Y = trained
    test = np.arange(2000, len(X))
    p = m.predict_proba(X, test)
    assert p.shape == (len(test), 3)
    ll = row_logloss(Y[test, 0], p[:, 0]).mean()
    assert ll < 0.45, ll           # 0.693 = chute; precisa usar a linha anterior
    assert 1 <= m.epochs_ <= 50


def test_predict_rejects_positions_without_history(trained):
    m, X, _ = trained
    with pytest.raises(ValueError):
        m.predict_proba(X, np.array([0, 1]))


def test_same_seed_is_reproducible():
    X, Y = synthetic_sequence_task(n=600)
    a = SequenceModel(DLConfig("lstm", 3, 8, seed=7)).fit(X, Y, np.arange(500), purge=3).predict_proba(X, np.arange(500, 600))
    b = SequenceModel(DLConfig("lstm", 3, 8, seed=7)).fit(X, Y, np.arange(500), purge=3).predict_proba(X, np.arange(500, 600))
    assert np.allclose(a, b)


def test_sequence_pyfunc_matches_model(trained):
    m, X, _ = trained
    df = pd.DataFrame(X, columns=["a", "b", "c"]).iloc[100:120]
    out = SequenceDirectionModel([m], ["a", "b", "c"], [1, 2, 3], {}).predict(None, df)
    assert list(out.columns) == ["prob_up_1", "prob_up_2", "prob_up_3"]
    assert len(out) == 20 - 3 + 1 and out.index[0] == 102
    assert np.allclose(out.to_numpy(), m.predict_proba(X[100:120], np.arange(2, 20)), atol=1e-6)


def test_grid_has_12_configs():
    grid = configured_grid(0)
    assert len(grid) == 12 and len({c.name for c in grid}) == 12


@pytest.mark.parametrize("t", [150, 233, 299])
@pytest.mark.parametrize("length", [1, 10, 40])
def test_live_rows_match_training_features(tmp_path, t, length):
    """As L linhas que o app passa à rede == as mesmas linhas calculadas com a base inteira."""
    br = synthetic_bronze(weeks=3)
    engine = sqlalchemy.create_engine(f"sqlite:///{(tmp_path / 'b.db').as_posix()}")
    bronze.ensure_table(engine, "bronze_t")
    bronze.upsert(engine, "bronze_t", br, "Ger40", "H1")
    full = build_features(br).set_index("datetime")
    closed = br["datetime"].iloc[t]

    rows = live_feature_rows(engine, "bronze_t", closed, read=60 + length, length=length)
    assert rows is not None and len(rows) == length
    assert rows["datetime"].iloc[-1] == closed
    cols = feature_columns(rows)
    expected = full.loc[rows["datetime"], cols].astype(float).to_numpy()
    assert np.allclose(rows[cols].astype(float).to_numpy(), expected)
