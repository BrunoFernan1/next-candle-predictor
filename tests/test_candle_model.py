import copy

import mlflow
import numpy as np
import pandas as pd
import pytest
import sqlalchemy
from fastapi.testclient import TestClient

from ncp.config import get_settings
from ncp.data import bronze, mt5_source
from ncp.features.target import TargetSpec, target_column, target_spec
from ncp.live import candle_predictions, predictions
from ncp.live.feed import LiveFeed
from ncp.live.model_loader import LiveCandleModel
from ncp.live.server import create_app
from ncp.training.calibration import apply_shifts
from ncp.training.dataset import load_training_data
from ncp.training.pyfunc_model import shape_column
from ncp.training.target_register import build_candle_model
from tests.test_feature_groups import synthetic_m30, to_h1
from tests.test_features import synthetic_bronze
from tests.test_live import fake_model

LIVE = target_spec("candle_n1")                   # o alvo que o app usa (live.candle_target)
SMALL = TargetSpec("registro_teste", "formato_candle", (1,), components=("maxima", "amplitude"),
                   quantiles=(0.1, 0.5, 0.9), reference_window=5, calibration_months=1, recipe="lightgbm__sem_peso")


# ------------------------------------------------------------------ registro (modelo final + calibração fixa)
@pytest.fixture(scope="module")
def built():
    h1 = to_h1(synthetic_m30(weeks=40))
    h1["datetime"] -= pd.Timedelta(weeks=30)                        # 2025-08-04 a 2026-05-08
    s = copy.deepcopy(get_settings())
    s["validation"].update(holdout_start="2026-03-01", holdout_end="2026-04-15")   # há dados depois do fim
    data = load_training_data(h1, target=SMALL)
    return data, s, build_candle_model(data, SMALL, s)


def test_final_model_trained_until_holdout_end_with_fixed_calibration(built, tmp_path):
    data, s, (model, info) = built
    assert pd.Timestamp(info["treinado_ate"]) < pd.Timestamp("2026-04-16") < data["datetime"].max()
    assert info["calibracao_periodo"] == "2026-04 a 2026-04" and set(info["deslocamentos"]) == set(SMALL.outputs)
    X = data[model.feature_columns].tail(30)
    out = model.predict(None, X)
    assert list(out.columns) == [shape_column(o, q) for o in SMALL.outputs for q in SMALL.quantiles]
    for o in SMALL.outputs:
        raw = model.models_by_output[o].predict_matrix(X)
        expected = apply_shifts(raw, np.asarray(info["deslocamentos"][o]))
        np.testing.assert_allclose(out[[shape_column(o, q) for q in SMALL.quantiles]].to_numpy(), expected)
    mlflow.pyfunc.save_model(str(tmp_path / "m"), python_model=model)             # ida e volta pelo MLflow
    again = mlflow.pyfunc.load_model(str(tmp_path / "m")).predict(X)
    pd.testing.assert_frame_equal(again, out)


# ------------------------------------------------------------------ log e resolução
@pytest.fixture
def engine(tmp_path):
    return sqlalchemy.create_engine(f"sqlite:///{(tmp_path / 'live.db').as_posix()}")


@pytest.fixture
def market():
    return synthetic_bronze(weeks=3)


VALUES = {"maxima_1": [0.02, 0.09, 0.25], "minima_1": [0.01, 0.08, 0.24], "amplitude_1": [0.12, 0.2, 0.4]}


def test_logged_once_and_resolved_with_the_training_target(engine, market):
    table = "predictions_test_h1_candle_n1"
    candle_predictions.ensure_table(engine, table, LIVE.outputs, LIVE.quantiles)
    t = pd.Timestamp("2026-09-24 20:00")                              # quinta: t+1 = 21h, mesma semana
    assert candle_predictions.insert_prediction(engine, table, t, "4", 20000.0, VALUES, LIVE.quantiles)
    assert not candle_predictions.insert_prediction(engine, table, t, "4", 20000.0, VALUES, LIVE.quantiles)
    candle_predictions.resolve(engine, table, market[market["datetime"] <= t], LIVE)
    row = candle_predictions.read_predictions(engine, table).iloc[0]
    assert all(row[f"status_{o}"] == "pendente" for o in LIVE.outputs)     # t+1 ainda não fechou

    candle_predictions.resolve(engine, table, market, LIVE)
    row = candle_predictions.read_predictions(engine, table).iloc[0]
    real = LIVE.compute(market).loc[market.index[market["datetime"] == t][0]]
    for o in LIVE.outputs:
        assert row[f"status_{o}"] == "resolvido" and row[f"real_{o}"] == pytest.approx(real[target_column(o)])
    nxt = market[market["datetime"] == t + pd.Timedelta(hours=1)].iloc[0]
    close_t = market.loc[market["datetime"] == t, "close"].iloc[0]
    assert row["real_maxima_1"] == pytest.approx((nxt["high"] - close_t) / close_t * 100)

    friday = pd.Timestamp("2026-09-18 21:00")
    candle_predictions.insert_prediction(engine, table, friday, "4", 20000.0, VALUES, LIVE.quantiles)
    candle_predictions.resolve(engine, table, market, LIVE)
    row = candle_predictions.read_predictions(engine, table).set_index("candle_datetime").loc[friday]
    assert all(row[f"status_{o}"] == "sem_target" for o in LIVE.outputs)


def test_payload_in_points_and_price_levels():
    p = candle_predictions.payload("2026-09-24 20:00:00", "4", 20000.0, VALUES, LIVE.quantiles)
    by = {o["output"]: o for o in p["outputs"]}
    assert by["maxima_1"]["points"] == pytest.approx([4.0, 18.0, 50.0])
    assert by["maxima_1"]["levels"] == pytest.approx([20004.0, 20018.0, 20050.0])     # acima do fechamento
    assert by["minima_1"]["levels"] == pytest.approx([19998.0, 19984.0, 19952.0])     # abaixo do fechamento
    assert by["amplitude_1"]["levels"] is None and by["amplitude_1"]["points"] == pytest.approx([24.0, 40.0, 80.0])


# ------------------------------------------------------------------ laço ao vivo e API
class FakeShapePyfunc:
    def __init__(self, fail=False):
        self.fail = fail

    def predict(self, X):
        if self.fail:
            raise RuntimeError("quebrou")
        return pd.DataFrame({shape_column(o, q): [v] for o, vals in VALUES.items() for q, v in zip(LIVE.quantiles, vals)},
                            index=X.index[-1:])


def fake_candle_model(fail=False) -> LiveCandleModel:
    return LiveCandleModel(FakeShapePyfunc(fail), "4", True, "2026-10-16 20:00:00", ["bullish"], "candle_n1",
                           list(LIVE.outputs), list(LIVE.quantiles), "cópia local")


def make_feed(engine, market, monkeypatch, candle_model):
    upto, now = pd.Timestamp("2026-09-23 15:00"), pd.Timestamp("2026-09-23 15:00:20")
    visible = market[market["datetime"] <= upto].reset_index(drop=True)
    monkeypatch.setattr(mt5_source, "fetch_recent_candles", lambda s, tf, n: visible.tail(n).reset_index(drop=True))
    monkeypatch.setattr(mt5_source, "fetch_closed_candles", lambda s, tf, n: visible.iloc[:-1].tail(n).reset_index(drop=True))
    monkeypatch.setattr(mt5_source, "last_tick_time", lambda s: now - pd.Timedelta(seconds=3))
    events = []
    return LiveFeed(fake_model(), events.append, engine=engine, now_fn=lambda: now, candle_model=candle_model), events


def test_feed_predicts_candle_shape_with_the_same_features(engine, market, monkeypatch):
    feed, events = make_feed(engine, market, monkeypatch, fake_candle_model())
    feed.poll()
    feed.poll()
    types = [e["type"] for e in events]
    assert types.count("candle_prediction") == 1 and types.count("prediction") == 1
    lp = feed.state.latest_candle_prediction
    assert lp["candle_datetime"] == "2026-09-23 14:00:00" and lp["model_version"] == "4"
    close = lp["close"]
    by = {o["output"]: o for o in lp["outputs"]}
    assert by["maxima_1"]["levels"][1] == pytest.approx(close * (1 + 0.09 / 100))
    logged = candle_predictions.read_predictions(engine, feed.candle_table)
    assert len(logged) == 1 and feed.candle_table == "predictions_ger40_h1_candle_n1"


def test_candle_failure_does_not_stop_the_direction_prediction(engine, market, monkeypatch):
    feed, events = make_feed(engine, market, monkeypatch, fake_candle_model(fail=True))
    feed.poll()
    assert "prediction" in [e["type"] for e in events] and "candle_prediction" not in [e["type"] for e in events]
    assert "quebrou" in feed.state.candle_note
    assert len(predictions.read_predictions(engine, feed.pred_table)) == 1
    assert candle_predictions.read_predictions(engine, feed.candle_table).empty


def test_api_candle_predictions(engine, market):
    bronze.ensure_table(engine, "bronze_ger40_h1")
    bronze.upsert(engine, "bronze_ger40_h1", market.tail(50), "Ger40", "H1")
    with TestClient(create_app(start_feed=False, model=fake_model(), engine=engine)) as client:
        assert client.get("/api/candle_predictions").json()["predictions"] == []
        assert client.get("/api/status").json()["candle_model"]["ok"] is False
    app = create_app(start_feed=False, model=fake_model(), engine=engine, candle_model=fake_candle_model())
    with TestClient(app) as client:
        st = client.get("/api/status").json()["candle_model"]
        assert st["ok"] and st["version"] == "4" and st["outputs"] == list(LIVE.outputs)
        candle_predictions.insert_prediction(engine, "predictions_ger40_h1_candle_n1", pd.Timestamp("2026-09-24 20:00"),
                                             "4", 20000.0, VALUES, LIVE.quantiles)
        rows = client.get("/api/candle_predictions").json()["predictions"]
        assert len(rows) == 1 and rows[0]["outputs"][0]["status"] == "pendente"
