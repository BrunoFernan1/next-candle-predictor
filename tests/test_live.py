import pandas as pd
import pytest
import sqlalchemy
from fastapi.testclient import TestClient

from ncp.data import bronze, mt5_source
from ncp.live import predictions
from ncp.live.feed import LiveFeed
from ncp.live.model_loader import LiveModel
from ncp.live.server import create_app
from tests.test_features import synthetic_bronze

HORIZONS = [1, 2, 3]


class FakePyfunc:
    def predict(self, X):
        return pd.DataFrame({"prob_up_1": [0.60], "prob_up_2": [0.45], "prob_up_3": [0.51]}, index=X.index[-1:])


def fake_model() -> LiveModel:
    th = {n: {0.1: 0.08, 0.2: 0.04, 0.3: 0.02} for n in HORIZONS}
    return LiveModel(FakePyfunc(), "9", False, "2026-10-16 20:00:00", ["bullish"], th, "cópia local")


@pytest.fixture
def engine(tmp_path):
    return sqlalchemy.create_engine(f"sqlite:///{(tmp_path / 'live.db').as_posix()}")


@pytest.fixture
def market():
    """Bronze sintética: 3 semanas de sessões 02h–21h (seg–sex) a partir de 2026-09-07."""
    return synthetic_bronze(weeks=3)


# ------------------------------------------------------------------ modelo
def test_band_picks_most_confident_band():
    m = fake_model()
    assert m.band(1, 0.60) == 0.1     # |0.10| >= 0.08
    assert m.band(1, 0.45) == 0.2     # |0.05| >= 0.04
    assert m.band(1, 0.51) is None    # |0.01| < 0.02
    assert m.predict(pd.DataFrame({"bullish": [1]})) == {1: 0.60, 2: 0.45, 3: 0.51}


# ------------------------------------------------------------------ log e resolução
def test_prediction_logged_once_and_resolved(engine, market):
    table = "predictions_test_h1"
    predictions.ensure_table(engine, table, HORIZONS)
    # quinta 2026-09-24 20h: +1 = 21h (mesma semana), +2/+3 = sexta 02h/03h
    t = pd.Timestamp("2026-09-24 20:00")
    close_t = float(market.loc[market["datetime"] == t, "close"].iloc[0])
    probs = {1: 0.6, 2: 0.4, 3: 0.55}
    assert predictions.insert_prediction(engine, table, t, "9", close_t, probs, {1: 0.1, 2: None, 3: 0.3})
    assert not predictions.insert_prediction(engine, table, t, "9", close_t, probs, {})   # nunca duplica

    # só até t+1 fechado: n=1 resolvido, n=2 e n=3 pendentes
    partial = market[market["datetime"] <= pd.Timestamp("2026-09-24 21:00")]
    predictions.resolve(engine, table, partial, HORIZONS)
    row = predictions.read_predictions(engine, table).iloc[0]
    assert row["status_1"] in ("acerto", "erro") and row["status_2"] == row["status_3"] == "pendente"

    predictions.resolve(engine, table, market, HORIZONS)
    row = predictions.read_predictions(engine, table).iloc[0]
    for n in HORIZONS:
        future = float(market.loc[market.index[market["datetime"] == t][0] + n, "close"])
        up = future > close_t
        expected = "acerto" if (probs[n] > 0.5) == up else "erro"
        assert row[f"status_{n}"] == expected
        assert row[f"outcome_{n}"] == float(up)


def test_weekend_crossing_becomes_sem_target(engine, market):
    table = "predictions_test_h1"
    predictions.ensure_table(engine, table, HORIZONS)
    t = pd.Timestamp("2026-09-11 21:00")   # último candle de sexta
    predictions.insert_prediction(engine, table, t, "9", 1.0, {1: 0.6, 2: 0.6, 3: 0.6}, {})
    predictions.resolve(engine, table, market, HORIZONS)
    row = predictions.read_predictions(engine, table).iloc[0]
    assert [row[f"status_{n}"] for n in HORIZONS] == ["sem_target"] * 3


# ------------------------------------------------------------------ laço ao vivo
def make_feed(engine, market, monkeypatch, now, upto):
    """Feed com MT5 simulado: o último candle até `upto` está em formação."""
    visible = market[market["datetime"] <= upto].reset_index(drop=True)
    monkeypatch.setattr(mt5_source, "fetch_recent_candles", lambda s, tf, n: visible.tail(n).reset_index(drop=True))
    monkeypatch.setattr(mt5_source, "fetch_closed_candles", lambda s, tf, n: visible.iloc[:-1].tail(n).reset_index(drop=True))
    monkeypatch.setattr(mt5_source, "last_tick_time", lambda s: now - pd.Timedelta(seconds=3))
    events = []
    feed = LiveFeed(fake_model(), events.append, engine=engine, now_fn=lambda: now)
    return feed, events


def test_feed_predicts_fresh_closed_candle_once(engine, market, monkeypatch):
    upto = pd.Timestamp("2026-09-23 15:00")            # candle das 15h em formação; 14h acabou de fechar
    now = pd.Timestamp("2026-09-23 15:00:20")
    feed, events = make_feed(engine, market, monkeypatch, now, upto)
    feed.poll()
    feed.poll()                                          # mesmo candle: não repete

    types = [e["type"] for e in events]
    assert types.count("prediction") == 1
    assert feed.state.market_open and feed.state.mt5_ok
    lp = feed.state.latest_prediction
    assert lp["candle_datetime"] == "2026-09-23 14:00:00"
    assert [h["band"] for h in lp["horizons"]] == [0.1, 0.2, None]
    logged = predictions.read_predictions(engine, feed.pred_table)
    assert len(logged) == 1 and logged["model_version"].iloc[0] == "9"
    assert len(bronze.read_bronze(engine, feed.bronze_table)) > 0   # bronze atualizada pelo app


def test_feed_skips_stale_candle_on_weekend(engine, market, monkeypatch):
    upto = pd.Timestamp("2026-09-25 21:00")              # sexta 21h na posição 0
    now = pd.Timestamp("2026-09-27 15:00")               # domingo
    feed, events = make_feed(engine, market, monkeypatch, now, upto)
    monkeypatch.setattr(mt5_source, "last_tick_time", lambda s: pd.Timestamp("2026-09-25 21:59:58"))
    feed.poll()
    assert not feed.state.market_open
    assert "prediction" not in [e["type"] for e in events]
    assert feed.state.prediction_note and "sem previsão nova" in feed.state.prediction_note
    assert predictions.read_predictions(engine, feed.pred_table).empty


def test_feed_fills_the_hole_left_while_the_app_was_off(engine, market, monkeypatch):
    """App desligado por mais candles que `incremental`: lê do MT5 tudo desde o último gravado (sem buraco)."""
    bronze.ensure_table(engine, "bronze_ger40_h1")
    stored = market[market["datetime"] <= pd.Timestamp("2026-09-14 10:00")]
    bronze.upsert(engine, "bronze_ger40_h1", stored, "Ger40", "H1")
    upto, now = pd.Timestamp("2026-09-23 15:00"), pd.Timestamp("2026-09-23 15:00:20")
    feed, _ = make_feed(engine, market, monkeypatch, now, upto)
    feed.incremental = 5
    asked = []
    visible = market[market["datetime"] < upto].reset_index(drop=True)
    monkeypatch.setattr(mt5_source, "fetch_closed_candles", lambda s, tf, n: asked.append(n) or visible.tail(n))
    monkeypatch.setattr(mt5_source, "max_closed_candles", lambda: 99_999)
    feed.poll()
    assert asked[0] == 5 and asked[1] >= len(visible[visible["datetime"] >= pd.Timestamp("2026-09-14 10:00")])
    got = bronze.read_bronze(engine, "bronze_ger40_h1")
    pd.testing.assert_series_equal(pd.to_datetime(got["datetime"]).reset_index(drop=True), visible["datetime"],
                                   check_names=False)
    feed.poll()                                          # mesmo candle: nada novo
    assert len(asked) == 2


# ------------------------------------------------------------------ API
def test_api_endpoints(engine, market):
    bronze.ensure_table(engine, "bronze_ger40_h1")
    bronze.upsert(engine, "bronze_ger40_h1", market.tail(50), "Ger40", "H1")
    app = create_app(start_feed=False, model=fake_model(), engine=engine)
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert "lightweight-charts" in client.get("/").text
        assert client.get("/api/meta").json()["horizons"] == HORIZONS
        c = client.get("/api/candles?limit=20").json()
        assert len(c["candles"]) == 20
        assert client.get("/api/predictions").json() == {"predictions": []}
        st = client.get("/api/status").json()
        assert st["model"]["version"] == "9" and st["model"]["proven_edge"] is False
        with client.websocket_connect("/ws") as ws:
            assert ws.receive_json()["type"] == "status"
        assert client.get("/static/vendor/lightweight-charts.standalone.production.js").status_code == 200


def test_chart_candles_carry_the_moving_averages_of_the_whole_history(engine, market):
    """EMA/SMA pelo fechamento lendo só o trecho do gráfico + aquecimento = as da série inteira."""
    from ncp.config import get_settings
    from ncp.live.feed import chart_candles

    bronze.ensure_table(engine, "bronze_ger40_h1")
    bronze.upsert(engine, "bronze_ger40_h1", market, "Ger40", "H1")
    full = market.sort_values("datetime").reset_index(drop=True)
    ema = full["close"].ewm(span=20, adjust=False).mean()
    sma = full["close"].rolling(200).mean()
    rows = chart_candles(engine, "bronze_ger40_h1", 30, 20, 200, 60)        # aquecimento < sma: lê sma candles a mais
    assert [r["time"] for r in rows] == full["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S").tolist()[-30:]
    assert [r["sma"] for r in rows] == pytest.approx(sma.tolist()[-30:], abs=1e-9)
    # EMA: a diferença do ponto de partida cai (1 - 2/21) por candle; depois de 200, ~1e-9 dela (relativa ~1e-12)
    assert [r["ema"] for r in rows] == pytest.approx(ema.tolist()[-30:], rel=1e-10)
    first = chart_candles(engine, "bronze_ger40_h1", len(full), 20, 200, 500)   # lê a série inteira: EMA exata
    assert [r["ema"] for r in first][19:] == pytest.approx(ema.tolist()[19:], abs=1e-9)
    assert first[0]["ema"] is None and first[18]["ema"] is None and first[19]["ema"] is not None   # como nas features
    assert first[198]["sma"] is None and first[199]["sma"] == pytest.approx(sma[199])
    app = create_app(start_feed=False, model=fake_model(), engine=engine)
    with TestClient(app) as client:
        ma = get_settings()["features"]["moving_averages"]
        assert client.get("/api/meta").json()["moving_averages"] == {"ema": ma["ema"], "sma": ma["sma"]}
        c = client.get("/api/candles?limit=5").json()["candles"]
        assert c[-1]["ema"] == pytest.approx(full["close"].ewm(span=ma["ema"], adjust=False).mean().iloc[-1])
