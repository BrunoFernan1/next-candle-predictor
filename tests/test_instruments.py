"""Vários instrumentos (ativo + tempo gráfico): configuração por instrumento, app com seletor e laço do MT5."""
import copy

import pandas as pd
import pytest
import sqlalchemy
from fastapi.testclient import TestClient

from ncp import config
from ncp.config import (INSTRUMENT_ENV, current_instrument, get_settings, instrument_path, instrument_settings,
                        instruments, set_instrument, use_instrument)
from ncp.data import bronze, mt5_source
from ncp.live import feed as feed_module
from ncp.live.feed import FeedLoop, LiveFeed
from ncp.live.server import create_app
from ncp.training import lab
from tests.test_features import synthetic_bronze
from tests.test_live import fake_model

OTHER = "teste_m5"


def other_instrument() -> dict:
    return {"market": {"symbol": "BTCUSD", "timeframe": "M5", "point": 0.01, "train_start": "2025-10-20"},
            "mlflow": {"experiment_name": "teste_m5_baselines", "registered_model_name": "teste_m5_direction"},
            "lab": {"experiment_name": "teste_m5_laboratorio"}, "retrain": {"experiment_name": "teste_m5_retreino"},
            "dl": {"experiment_name": "teste_m5_dl"}, "live": {"candle_model": "teste_m5_candle", "direction_model": False},
            "targets": {"candle_teste": {"family": "formato_candle", "horizons": [1]}}}


def with_instrument(monkeypatch, override: dict | None) -> None:
    """Só o instrumento padrão e, se `override`, o instrumento de teste (independe dos instrumentos reais)."""
    raw = copy.deepcopy(config._file_settings())
    raw["instruments"] = {"default": raw["instruments"]["default"]} | ({OTHER: override} if override else {})
    monkeypatch.setattr(config, "_file_settings", lambda: raw)
    config.instrument_settings.cache_clear()


@pytest.fixture
def two(monkeypatch):
    monkeypatch.delenv(INSTRUMENT_ENV, raising=False)
    with_instrument(monkeypatch, other_instrument())
    yield
    monkeypatch.undo()
    config.instrument_settings.cache_clear()


# ------------------------------------------------------------------ configuração
def test_overrides_merge_over_the_default_and_targets_are_the_instruments(two):
    assert instruments() == ["ger40_h1", OTHER] and current_instrument() == "ger40_h1"
    base = get_settings()
    assert base["market"]["symbol"] == "Ger40" and "candle_n123" in base["targets"]
    with use_instrument(OTHER):
        s = get_settings()
        assert s["market"] == base["market"] | other_instrument()["market"]          # o que não mudou é herdado
        assert s["market"]["server_timezone"] == base["market"]["server_timezone"]
        assert list(s["targets"]) == ["candle_teste"]                                 # alvos do Ger40 não valem aqui
        assert s["features"] == base["features"] and s["live"]["port"] == base["live"]["port"]
        assert s["live"]["candle_model"] == "teste_m5_candle" and s["live"]["poll_seconds"] == base["live"]["poll_seconds"]
    assert get_settings() is base                                                    # o bloco não vaza


def test_environment_variable_and_context(two, monkeypatch):
    monkeypatch.setenv(INSTRUMENT_ENV, OTHER)
    assert current_instrument() == OTHER and get_settings()["market"]["timeframe"] == "M5"
    with use_instrument("ger40_h1"):
        assert get_settings()["market"]["timeframe"] == "H1"
    monkeypatch.delenv(INSTRUMENT_ENV)
    assert set_instrument(OTHER) == OTHER and current_instrument() == OTHER
    monkeypatch.delenv(INSTRUMENT_ENV)
    with pytest.raises(ValueError, match="desconhecido"):
        set_instrument("nao_existe")


@pytest.mark.parametrize("change, message", [
    (lambda o: o["mlflow"].pop("registered_model_name"), "mlflow.registered_model_name próprio"),
    (lambda o: o["lab"].pop("experiment_name"), "lab.experiment_name próprio"),
    (lambda o: o.update(storage={"sqlite_path": "outro.db"}), "storage"),
    (lambda o: o["live"].update(port=9000), "live.port"),
])
def test_an_instrument_cannot_reuse_names_or_change_shared_settings(two, monkeypatch, change, message):
    override = other_instrument()
    change(override)
    with_instrument(monkeypatch, override)
    with pytest.raises(ValueError, match=message):
        instrument_settings(OTHER)


def test_data_folders_of_the_default_stay_where_they_are(two):
    assert lab.cache_dir() == lab.CACHE_DIR
    with use_instrument(OTHER):
        assert lab.cache_dir() == config.PROJECT_ROOT / "data" / "instrumentos" / OTHER / "lab_cache"
        assert instrument_path(config.PROJECT_ROOT / "data" / "live_model").parts[-3:] == ("instrumentos", OTHER, "live_model")


# ------------------------------------------------------------------ app com dois instrumentos
@pytest.fixture
def engine(tmp_path):
    eng = sqlalchemy.create_engine(f"sqlite:///{(tmp_path / 'multi.db').as_posix()}")
    ger = synthetic_bronze(weeks=2)
    btc = synthetic_bronze(weeks=2, seed=1).assign(close=lambda d: d["close"] * 3)
    for table, df, sym, tf in [("bronze_ger40_h1", ger, "Ger40", "H1"), ("bronze_btcusd_m5", btc, "BTCUSD", "M5")]:
        bronze.ensure_table(eng, table)
        bronze.upsert(eng, table, df, sym, tf)
    return eng


def test_app_serves_each_instrument(two, engine):
    with TestClient(create_app(start_feed=False, model=fake_model(), engine=engine)) as client:
        meta = client.get("/api/meta").json()
        assert (meta["symbol"], meta["timeframe"], meta["instrumento"]) == ("Ger40", "H1", "ger40_h1")
        assert [i["nome"] for i in meta["instrumentos"]] == ["ger40_h1", OTHER] and meta["timeframe_minutes"] == 60
        other = client.get(f"/api/meta?instrumento={OTHER}").json()
        assert (other["symbol"], other["timeframe"], other["timeframe_minutes"]) == ("BTCUSD", "M5", 5)
        last = pd.read_sql("SELECT close FROM bronze_btcusd_m5 ORDER BY datetime DESC LIMIT 1", engine)["close"].iloc[0]
        assert client.get(f"/api/candles?instrumento={OTHER}").json()["candles"][-1]["close"] == pytest.approx(last)
        assert client.get("/api/candles").json()["candles"][-1]["close"] != pytest.approx(last)
        assert client.get("/api/status").json()["model"]["ok"] is True
        assert client.get(f"/api/status?instrumento={OTHER}").json()["model"] == {
            "ok": False, "error": "Este ativo não tem modelo de direção.", "disabled": True}
        assert client.get(f"/api/candle_predictions?instrumento={OTHER}").json()["predictions"] == []
        assert client.get("/api/meta?instrumento=nao_existe").status_code == 404
        with client.websocket_connect(f"/ws?instrumento={OTHER}") as ws:
            assert ws.receive_json()["instrumento"] == OTHER


def test_single_instrument_app_has_no_selector_data(engine, monkeypatch):
    with_instrument(monkeypatch, None)
    with TestClient(create_app(start_feed=False, model=fake_model(), engine=engine)) as client:
        assert [i["nome"] for i in client.get("/api/meta").json()["instrumentos"]] == ["ger40_h1"]


# ------------------------------------------------------------------ laço do MT5
def test_feed_loop_polls_every_instrument_with_its_settings(two, engine, monkeypatch):
    data = {s: pd.read_sql(f"SELECT * FROM bronze_{s.lower()}_{tf.lower()} ORDER BY datetime", engine,
                           parse_dates=["datetime"]) for s, tf in [("Ger40", "H1"), ("BTCUSD", "M5")]}
    upto, now = pd.Timestamp("2026-09-10 15:00"), pd.Timestamp("2026-09-10 15:00:20")

    def recent(symbol, tf, n):
        if symbol == "BTCUSD" and broken["btc"]:
            raise RuntimeError("símbolo indisponível")
        d = data[symbol]
        return d[d["datetime"] <= upto].tail(n).reset_index(drop=True)

    broken = {"btc": False}
    monkeypatch.setattr(mt5_source, "fetch_recent_candles", recent)
    monkeypatch.setattr(mt5_source, "fetch_closed_candles", lambda s, tf, n: recent(s, tf, n + 1).iloc[:-1])
    monkeypatch.setattr(mt5_source, "last_tick_time", lambda s: now - pd.Timedelta(seconds=3))
    monkeypatch.setattr(feed_module.mt5, "initialize", lambda: True)
    monkeypatch.setattr(feed_module.mt5, "shutdown", lambda: None)
    feeds = {}
    for name in instruments():
        with use_instrument(name):
            feeds[name] = LiveFeed(fake_model() if name == "ger40_h1" else None, lambda m: None, engine=engine,
                                   now_fn=lambda: now)
    assert feeds[OTHER].timeframe == "M5" and feeds[OTHER].candle_duration == pd.Timedelta(minutes=5)
    loop = FeedLoop(list(feeds.values()))
    loop.cycle()
    for name, sym in [("ger40_h1", "Ger40"), (OTHER, "BTCUSD")]:
        assert feeds[name].state.mt5_ok and feeds[name].state.forming["close"] == pytest.approx(
            data[sym].loc[data[sym]["datetime"] == upto, "close"].iloc[0])
    broken["btc"] = True
    loop.cycle()                                              # erro num instrumento não impede o outro
    assert feeds["ger40_h1"].state.mt5_ok and not feeds[OTHER].state.mt5_ok
    assert "indisponível" in feeds[OTHER].state.mt5_error and not loop._initialized


# ------------------------------------------------------------------ BTCUSD M5 (configuração real)
def test_btcusd_m5_is_configured_without_touching_the_default():
    from ncp.data import update

    config.instrument_settings.cache_clear()
    assert "btcusd_m5" in instruments()
    s = instrument_settings("btcusd_m5")
    assert (s["market"]["symbol"], s["market"]["timeframe"], s["market"]["point"]) == ("BTCUSD", "M5", 0.01)
    assert s["live"]["candle_model"] == "btcusd_m5_candle" and s["live"]["direction_model"] is True
    assert list(s["targets"]) == ["candle_n123"] and s["targets"]["candle_n123"]["registered_model_name"] == "btcusd_m5_candle"
    assert s["target"]["horizon_rule"] == "consecutivos" and s["market"]["train_start"] == "2020-01-01"
    assert s["validation"]["holdout_start"] == instrument_settings("ger40_h1")["validation"]["holdout_start"]
    assert instrument_settings("ger40_h1")["target"]["horizon_rule"] == "mesma_semana"
    with use_instrument("btcusd_m5"):
        assert update.targets() == [("BTCUSD", "M5")]                  # sem M30 e sem os outros ativos
    ger = update.targets()
    assert ger[:2] == [("Ger40", "H1"), ("Ger40", "M30")] and len(ger) == 2 + len(update.extra_symbols())
    assert "direction_model" not in instrument_settings("ger40_h1")["live"]


# ------------------------------------------------------------------ GOLD D1 (configuração real)
def test_gold_d1_is_configured_with_its_own_holdout():
    from ncp.data import update

    config.instrument_settings.cache_clear()
    s, ger = instrument_settings("gold_d1"), instrument_settings("ger40_h1")
    assert (s["market"]["symbol"], s["market"]["timeframe"], s["market"]["train_start"]) == ("GOLD", "D1", "2015-01-01")
    assert (s["validation"]["holdout_start"], s["validation"]["holdout_end"]) == ("2024-10-01", "2026-10-16")
    assert ger["validation"]["holdout_start"] == "2026-04-01" and "merge_sunday" not in ger["data"]
    assert s["live"]["direction_model"] is True and s["live"]["candle_model"] == "gold_d1_candle"
    assert s["live"]["close_by_clock"] is ger["live"]["close_by_clock"] is True
    assert instrument_settings("btcusd_m5")["live"]["close_by_clock"] is False
    assert not {s["performance"]["baseline"], *s["retrain"]["baseline_rivals"]} & {ger["performance"]["baseline"]}
    with use_instrument("gold_d1"):
        assert update.targets() == [("GOLD", "D1")]


def daily_candles(first: str, last: str, sundays=()) -> pd.DataFrame:
    """Candles D1 de segunda a sexta, mais os domingos pedidos (1 hora de pregão), como o MT5 devolve."""
    days = pd.bdate_range(first, last).union(pd.DatetimeIndex(sundays))
    i = pd.Series(range(len(days)), dtype="float64")
    return pd.DataFrame({"datetime": days, "open": 100 + i, "high": 110 + i, "low": 90 + i, "close": 105 + i,
                         "tick_volume": 1000, "spread": 25, "real_volume": 0})


def test_gold_feed_merges_the_sunday_candle_into_monday(tmp_path, monkeypatch):
    """Ciclo ao vivo em torno de um domingo: sexta fechada, domingo em formação, segunda em formação, terça."""
    data = daily_candles("2026-10-19", "2026-10-28", ["2026-10-25"])
    upto = {}

    def fetch(symbol, tf, n, skip=0):
        d = data[data["datetime"] <= upto["t"]]
        return d.iloc[:len(d) - skip].tail(n).reset_index(drop=True)

    monkeypatch.setattr(mt5_source, "fetch_recent_candles", fetch)
    monkeypatch.setattr(mt5_source, "fetch_closed_candles", lambda s, tf, n: fetch(s, tf, n, skip=1))
    monkeypatch.setattr(mt5_source, "last_tick_time", lambda s: upto["t"])
    engine = sqlalchemy.create_engine(f"sqlite:///{(tmp_path / 'gold.db').as_posix()}")
    config.instrument_settings.cache_clear()
    with use_instrument("gold_d1"):
        feed = LiveFeed(None, lambda m: None, engine=engine, now_fn=lambda: upto["t"])
        stored = lambda: [d.strftime("%m-%d") for d in bronze.read_bronze(engine, "bronze_gold_d1")["datetime"]]
        upto["t"] = pd.Timestamp("2026-10-25")                      # domingo, 23h: começo do candle de segunda
        feed.poll()
        assert feed.state.forming["time"].startswith("2026-10-26") and feed.state.last_closed.startswith("2026-10-23")
        sunday = feed.state.forming
        upto["t"] = pd.Timestamp("2026-10-26")                      # segunda em formação: já com o domingo somado
        feed.poll()
        assert feed.state.forming["time"] == sunday["time"] and feed.state.forming["open"] == sunday["open"]
        assert feed.state.forming["volume"] == 2000 and feed.state.last_closed.startswith("2026-10-23")
        assert stored()[-1] == "10-23"                              # o domingo nunca entra sozinho na bronze
        upto["t"] = pd.Timestamp("2026-10-28")
        feed.poll()
        assert stored() == ["10-20", "10-21", "10-22", "10-23", "10-26", "10-27"]
        monday = bronze.read_bronze(engine, "bronze_gold_d1").set_index("datetime").loc["2026-10-26"]
        raw = data.set_index("datetime")
        assert monday["open"] == raw.loc["2026-10-25", "open"] and monday["close"] == raw.loc["2026-10-26", "close"]
        feed.incremental = 2                                        # trecho que começa na segunda: não desfaz a soma
        bronze.upsert(engine, "bronze_gold_d1", feed.fetch_closed(), "GOLD", "D1")
        assert bronze.read_bronze(engine, "bronze_gold_d1").set_index("datetime").loc["2026-10-26", "tick_volume"] == 2000


def test_app_serves_the_daily_instrument_without_models(tmp_path, monkeypatch):
    config.instrument_settings.cache_clear()
    live = instrument_settings("gold_d1")["live"]                   # como nas fases 1 a 3: ativo sem nenhum modelo
    monkeypatch.setitem(live, "direction_model", False)
    monkeypatch.setitem(live, "candle_model", "")
    engine = sqlalchemy.create_engine(f"sqlite:///{(tmp_path / 'app.db').as_posix()}")
    bronze.ensure_table(engine, "bronze_gold_d1")
    bronze.upsert(engine, "bronze_gold_d1", daily_candles("2025-01-01", "2026-12-11"), "GOLD", "D1")
    with TestClient(create_app(start_feed=False, model=fake_model(), engine=engine)) as client:
        meta = client.get("/api/meta?instrumento=gold_d1").json()
        assert (meta["symbol"], meta["timeframe"], meta["timeframe_minutes"]) == ("GOLD", "D1", 1440)
        assert [i["nome"] for i in meta["instrumentos"]] == ["ger40_h1", "btcusd_m5", "gold_d1", "usa500_m30"]
        bars = client.get("/api/candles?instrumento=gold_d1").json()["candles"]
        assert len(bars) == 500 and bars[-1]["time"] == "2026-12-11 00:00:00" and bars[-1]["ema"] and bars[-1]["sma"]
        assert client.get("/api/structure?instrumento=gold_d1").status_code == 200
        for route in ("performance", "shape_performance"):
            assert client.get(f"/api/{route}?instrumento=gold_d1").json()["disabled"] is True


# ------------------------------------------------------------------ Usa500 M30 (configuração real)
def test_usa500_m30_is_configured_without_touching_the_others():
    from ncp.data import update

    config.instrument_settings.cache_clear()
    s, ger = instrument_settings("usa500_m30"), instrument_settings("ger40_h1")
    assert (s["market"]["symbol"], s["market"]["timeframe"], s["market"]["train_start"]) == ("Usa500", "M30", "2018-01-01")
    assert s["validation"]["walk_forward_start"] == "2020-01"
    assert [s["validation"][k] for k in ("holdout_start", "holdout_end")] == ["2026-04-01", "2026-10-16"]
    assert s["live"]["direction_model"] is True and s["live"]["candle_model"] == "usa500_m30_candle"   # fase 4
    assert s["live"]["close_by_clock"] is True and s["live"]["features_lookback"] == ger["live"]["features_lookback"]
    assert s["data"]["session_timezone"] == "America/New_York"
    assert not {s["performance"]["baseline"], *s["retrain"]["baseline_rivals"]} & {ger["performance"]["baseline"]}
    assert "session_timezone" not in ger["data"] and ger["market"]["symbol"] == "Ger40"
    names = [instrument_settings(i)["mlflow"]["registered_model_name"] for i in instruments()]
    assert len(set(names)) == len(names) == 4
    with use_instrument("usa500_m30"):
        assert update.targets() == [("Usa500", "M30")]               # só a própria bronze


def test_app_serves_usa500_next_to_the_others(tmp_path, monkeypatch):
    config.instrument_settings.cache_clear()
    live = instrument_settings("usa500_m30")["live"]                # como nas fases 1 a 3: ativo sem nenhum modelo
    monkeypatch.setitem(live, "direction_model", False)
    monkeypatch.setitem(live, "candle_model", "")
    engine = sqlalchemy.create_engine(f"sqlite:///{(tmp_path / 'app.db').as_posix()}")
    days = pd.date_range("2026-11-02", "2026-12-11 22:30", freq="30min")
    days = days[(days.weekday < 5) & (days.hour < 23)]
    i = pd.Series(range(len(days)), dtype="float64")
    bars = pd.DataFrame({"datetime": days, "open": 100 + i, "high": 110 + i, "low": 90 + i, "close": 105 + i,
                         "tick_volume": 1000, "spread": 45, "real_volume": 0})
    bronze.ensure_table(engine, "bronze_usa500_m30")
    bronze.upsert(engine, "bronze_usa500_m30", bars, "Usa500", "M30")
    with TestClient(create_app(start_feed=False, model=fake_model(), engine=engine)) as client:
        meta = client.get("/api/meta?instrumento=usa500_m30").json()
        assert (meta["symbol"], meta["timeframe"], meta["timeframe_minutes"]) == ("Usa500", "M30", 30)
        got = client.get("/api/candles?instrumento=usa500_m30").json()["candles"]
        assert got[-1]["time"] == "2026-12-11 22:30:00" and got[-1]["ema"] and got[-1]["sma"]
        status = client.get("/api/status?instrumento=usa500_m30").json()
        assert status["model"]["disabled"] is True and status["candle_model"]["disabled"] is True
