"""Ger40 H1: o candle das 21h (último do pregão) é previsto na própria noite, sem esperar a abertura do dia seguinte."""
import pandas as pd
import pytest

from ncp.config import use_instrument
from ncp.features.build import build_features
from ncp.live import candle_predictions, predictions
from tests.test_candle_sequence import RecordingPyfunc, seq_model
from tests.test_daily_live import Terminal
from tests.test_features import synthetic_bronze

TUESDAY, FRIDAY = pd.Timestamp("2026-09-22 21:00"), pd.Timestamp("2026-09-25 21:00")


@pytest.fixture
def mt5(tmp_path, monkeypatch):
    model = seq_model()
    model.pyfunc = RecordingPyfunc()
    return Terminal(monkeypatch, tmp_path, synthetic_bronze(weeks=3), model)


def rows(mt5):
    return (len(predictions.read_predictions(mt5.engine, mt5.feed.pred_table)),
            len(candle_predictions.read_predictions(mt5.engine, mt5.feed.candle_table)))


def test_last_candle_of_the_day_is_predicted_the_same_night(mt5):
    st = mt5.at("2026-09-22 21:00:10", TUESDAY)                            # 20h fechou: previsão normal
    assert st.latest_prediction["candle_datetime"].endswith("20:00:00") and rows(mt5) == (1, 1)
    for t in ("2026-09-22 22:01", "2026-09-22 22:02:05"):                  # esperando o candle parar de mudar
        mt5.at(t)
        assert rows(mt5) == (1, 1)
    st = mt5.at("2026-09-22 22:04:10")
    assert st.last_closed == "2026-09-22 21:00:00" and st.prediction_note is None
    assert st.latest_prediction["candle_datetime"] == st.latest_candle_prediction["candle_datetime"] == "2026-09-22 21:00:00"
    assert all(o["valido"] for o in st.latest_candle_prediction["outputs"]) and rows(mt5) == (2, 2)
    live = mt5.model.pyfunc.seen[-1].iloc[-1]                              # mesmas features do treino
    full = build_features(mt5.data).set_index("datetime").loc[TUESDAY]
    assert float(live["bullish"]) == float(full["bullish"])
    st = mt5.at("2026-09-23 02:00:10", "2026-09-23 02:00")                 # reabriu: nada é repetido
    assert rows(mt5) == (2, 2) and st.last_closed == "2026-09-22 21:00:00"
    mt5.at("2026-09-23 03:00:10", "2026-09-23 03:00")                      # 02h fechou: previsão nova e a das 21h apurada
    first = predictions.read_predictions(mt5.engine, mt5.feed.pred_table)
    night = first[first["candle_datetime"].astype(str) == "2026-09-22 21:00:00"].iloc[0]
    assert rows(mt5) == (3, 3) and night["status_1"] in ("acerto", "erro") and night["status_2"] == "pendente"


@pytest.mark.parametrize("now, predicted", [("2026-09-23 02:30", True), ("2026-09-23 03:00:30", False)])
def test_app_opened_after_the_night(mt5, now, predicted):
    """App aberto na 1ª hora do pregão: ainda vale o candle das 21h; depois que ela termina, espera o candle novo."""
    st = mt5.at(now, "2026-09-23 02:00")
    assert st.last_closed == "2026-09-22 21:00:00" and (st.latest_prediction is not None) == predicted


@pytest.mark.parametrize("now, upto", [("2026-09-25 22:04:10", FRIDAY), ("2026-09-28 02:30", "2026-09-28 02:00")])
def test_friday_night_has_no_prediction_across_the_weekend(mt5, now, upto):
    mt5.at("2026-09-25 21:00:10", FRIDAY)
    before = rows(mt5)
    mt5.at("2026-09-25 22:02:05")
    st = mt5.at(now, upto)
    assert st.last_closed == "2026-09-25 21:00:00" and rows(mt5) == before
    assert st.prediction_note.startswith("O próximo candle é na semana seguinte")


def test_bitcoin_still_waits_for_the_next_candle(tmp_path, monkeypatch):
    with use_instrument("btcusd_m5"):
        from ncp.config import get_settings
        assert get_settings()["live"]["close_by_clock"] is False
