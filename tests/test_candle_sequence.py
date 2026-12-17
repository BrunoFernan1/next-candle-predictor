import copy

import mlflow
import numpy as np
import pandas as pd
import pytest
import sqlalchemy
from sklearn.linear_model import LogisticRegression

from ncp.config import get_settings
from ncp.data import mt5_source
from ncp.features.build import build_features, groups_of
from ncp.features.target import TargetSpec, target_spec
from ncp.live import candle_predictions
from ncp.live.feed import LiveFeed
from ncp.live.model_loader import LiveCandleModel
from ncp.training import target_retrain
from ncp.training.dataset import load_training_data, model_features
from ncp.training.pyfunc_model import shape_column
from ncp.training.target_register import outputs_approved, register
from tests.test_feature_groups import synthetic_m30, to_h1
from tests.test_features import synthetic_bronze
from tests.test_live import fake_model
from tests.test_retrain import tracking  # noqa: F401  (fixture: MLflow temporário)

SEQ = target_spec("candle_n123")
QS = list(SEQ.quantiles)
APPROVED = [o for o in SEQ.outputs if o != "amplitude_3"]   # como no holdout de 2026-10-24
CANDLE_NAME = get_settings()["targets"]["candle_n123"]["registered_model_name"]


# ------------------------------------------------------------------ aprovação por saída e fim de semana
def test_outputs_approved_needs_every_rival():
    sig = pd.DataFrame([{"rival": r, "horizonte": o, "significativo": not (o == "amplitude_3" and r == "b")}
                        for r in ("a", "b") for o in SEQ.outputs])
    approved, rejected = outputs_approved(sig, SEQ.outputs)
    assert approved == APPROVED and rejected == ["amplitude_3"]


def test_weekend_rule_and_payload_flags():
    h1, crosses = pd.Timedelta(hours=1), candle_predictions.crosses_weekend
    fri = candle_predictions.friday_close(synthetic_bronze(weeks=2), h1)
    assert fri == (pd.Timedelta(hours=21), h1, None)
    fri19, fri21, thu21 = pd.Timestamp("2026-09-25 19:00"), pd.Timestamp("2026-09-25 21:00"), pd.Timestamp("2026-09-24 21:00")
    assert not crosses(fri19, 2, fri) and crosses(fri19, 3, fri)
    assert crosses(fri21, 1, fri) and not crosses(thu21, 3, fri) and not crosses(fri21, 1, None)
    values = {o: [0.01, 0.05, 0.2] for o in SEQ.outputs}
    p = candle_predictions.payload("2026-09-25 20:00:00", "2", 20000.0, values, QS, approved=APPROVED, friday=fri)
    by = {o["output"]: o for o in p["outputs"]}
    assert [by[f"maxima_{n}"]["valido"] for n in (1, 2, 3)] == [True, False, False]
    assert by["amplitude_3"]["aprovada"] is False and by["amplitude_2"]["aprovada"] is True
    assert by["minima_2"]["n"] == 2 and by["minima_2"]["levels"][1] == pytest.approx(20000 - 10)


def test_weekend_rule_counts_candles_of_the_timeframe():
    """M5 (BTCUSD): o último candle de sexta é o das 22:55; só as saídas depois dele ficam inválidas."""
    days = [pd.date_range(f"2026-09-{d} 00:00", f"2026-09-{d} 22:55", freq="5min") for d in (24, 25)]
    m5 = pd.Timedelta(minutes=5)
    fri = candle_predictions.friday_close(pd.DataFrame({"datetime": days[0].append(days[1])}), m5)
    assert fri == (pd.Timedelta(hours=22, minutes=55), m5, None)
    crosses = candle_predictions.crosses_weekend
    assert not any(crosses(pd.Timestamp("2026-09-25 21:00"), n, fri) for n in (1, 2, 3))   # em horas, ficava inválido
    assert not crosses(pd.Timestamp("2026-09-25 22:45"), 2, fri) and crosses(pd.Timestamp("2026-09-25 22:45"), 3, fri)
    assert crosses(pd.Timestamp("2026-09-25 22:55"), 1, fri) and not crosses(pd.Timestamp("2026-09-24 22:55"), 3, fri)


def test_weekend_rule_follows_the_session_clock():
    """Usa500 M30: a sexta fecha às 17h de Nova York. No servidor (Berlim) o último candle é o das 22:30, mas o das 21:30
    nas semanas em que só os EUA já mudaram de horário (2026-03-13); no relógio de Nova York é sempre o das 16:30."""
    m30, crosses, tz = pd.Timedelta(minutes=30), candle_predictions.crosses_weekend, ("Europe/Berlin", "America/New_York")
    days = [pd.date_range("2026-02-27 00:00", "2026-02-27 22:30", freq="30min"),
            pd.date_range("2026-03-06 00:00", "2026-03-06 22:30", freq="30min"),
            pd.date_range("2026-03-13 00:00", "2026-03-13 21:30", freq="30min")]
    bronze_df = pd.DataFrame({"datetime": days[0].append(days[1]).append(days[2])})
    fri = candle_predictions.friday_close(bronze_df, m30, tz)
    assert fri == (pd.Timedelta(hours=16, minutes=30), m30, tz)
    assert crosses(pd.Timestamp("2026-03-13 21:30"), 1, fri)                       # semana diferente: 21:30 é o último
    assert not crosses(pd.Timestamp("2026-03-13 21:00"), 1, fri) and crosses(pd.Timestamp("2026-03-13 21:00"), 2, fri)
    assert crosses(pd.Timestamp("2026-03-06 22:30"), 1, fri)                       # semana comum: 22:30 é o último
    assert not crosses(pd.Timestamp("2026-03-06 21:30"), 2, fri) and crosses(pd.Timestamp("2026-03-06 21:30"), 3, fri)
    assert not crosses(pd.Timestamp("2026-03-12 22:30"), 3, fri)                   # quinta: segue na sexta
    by_server = candle_predictions.friday_close(bronze_df, m30)                    # relógio do servidor: 22:30
    assert by_server.last_candle == pd.Timedelta(hours=22, minutes=30)
    assert not crosses(pd.Timestamp("2026-03-13 21:30"), 1, by_server)            # o erro que o fuso do pregão evita


class SeqPyfunc:
    def predict(self, X):
        return pd.DataFrame({shape_column(o, q): [v] for o in SEQ.outputs for q, v in zip(QS, (0.02, 0.1, 0.3))},
                            index=X.index[-1:])


def seq_model(tags=None) -> LiveCandleModel:
    return LiveCandleModel(SeqPyfunc(), "2", False, "2026-10-16 20:00:00", ["bullish"], "candle_n123", list(SEQ.outputs),
                           QS, "cópia local", tags={"saidas_aprovadas_holdout": ",".join(APPROVED)} if tags is None else tags)


def test_live_model_exposes_only_approved_outputs():
    m = seq_model()
    assert m.approved_outputs == APPROVED and m.horizons == [1, 2, 3]
    assert seq_model(tags={}).approved_outputs == list(SEQ.outputs)          # sem a tag: todas


def run_feed(tmp_path, monkeypatch, closed: pd.Timestamp, candle_model: LiveCandleModel):
    """Um ciclo do laço ao vivo logo depois de `closed` fechar; (feed, engine, mercado sintético)."""
    engine = sqlalchemy.create_engine(f"sqlite:///{(tmp_path / 'seq.db').as_posix()}")
    market = synthetic_bronze(weeks=3)
    upto, now = closed + pd.Timedelta(hours=1), closed + pd.Timedelta(hours=1, seconds=20)
    visible = market[market["datetime"] <= upto].reset_index(drop=True)
    monkeypatch.setattr(mt5_source, "fetch_recent_candles", lambda s, tf, n: visible.tail(n).reset_index(drop=True))
    monkeypatch.setattr(mt5_source, "fetch_closed_candles", lambda s, tf, n: visible.iloc[:-1].tail(n).reset_index(drop=True))
    monkeypatch.setattr(mt5_source, "last_tick_time", lambda s: now - pd.Timedelta(seconds=3))
    feed = LiveFeed(fake_model(), lambda e: None, engine=engine, now_fn=lambda: now, candle_model=candle_model)
    feed.poll()
    return feed, engine, market


@pytest.mark.parametrize("closed, invalid", [("2026-09-23 14:00", set()), ("2026-09-25 20:00", {2, 3})])
def test_feed_logs_sequence_and_marks_weekend(tmp_path, monkeypatch, closed, invalid):
    closed = pd.Timestamp(closed)
    feed, engine, _ = run_feed(tmp_path, monkeypatch, closed, seq_model())
    assert feed.candle_table == "predictions_ger40_h1_candle_n123" and feed.friday_close.last_candle == pd.Timedelta(hours=21)
    lp = feed.state.latest_candle_prediction
    assert lp["candle_datetime"] == closed.strftime("%Y-%m-%d %H:%M:%S") and len(lp["outputs"]) == 9
    assert {o["n"] for o in lp["outputs"] if not o["valido"]} == invalid
    assert [o["output"] for o in lp["outputs"] if not o["aprovada"]] == ["amplitude_3"]
    assert len(candle_predictions.read_predictions(engine, feed.candle_table)) == 1


class RecordingPyfunc(SeqPyfunc):
    def __init__(self):
        self.seen = []

    def predict(self, X):
        self.seen.append(X)
        return super().predict(X)


def test_feed_computes_the_feature_groups_of_the_candle_model(tmp_path, monkeypatch):
    cols = ["candle_size_pct", "bar_size_rel", "bar_ema_gap_bars"]
    pyfunc = RecordingPyfunc()
    model = LiveCandleModel(pyfunc, "3", True, "2026-10-16 20:00:00", cols, "candle_n123", list(SEQ.outputs), QS,
                            "cópia local")
    closed = pd.Timestamp("2026-09-23 14:00")
    feed, _, market = run_feed(tmp_path, monkeypatch, closed, model)
    assert feed.groups == ["barras"] and feed.state.latest_candle_prediction is not None
    full = build_features(market, ["barras"])                     # como no treino: histórico inteiro
    expected = full.loc[full["datetime"] == closed, cols].iloc[0].to_numpy(float)
    np.testing.assert_allclose(pyfunc.seen[-1][cols].iloc[-1].to_numpy(float), expected)


def test_feed_refuses_groups_without_live_data(tmp_path, monkeypatch):
    model = LiveCandleModel(SeqPyfunc(), "3", True, "2026-10-16 20:00:00", ["candle_size_pct", "ma_h1_ema20_dist"],
                            "candle_n123", list(SEQ.outputs), QS, "cópia local")
    feed, _, _ = run_feed(tmp_path, monkeypatch, pd.Timestamp("2026-09-23 14:00"), model)
    assert feed.unsupported_groups == ["medias"] and "medias" in feed.state.candle_note
    assert feed.state.latest_prediction is not None and feed.state.latest_candle_prediction is None   # direção segue


# ------------------------------------------------------------------ registro com aprovação parcial e retreino
SMALL = TargetSpec("seq_teste", "formato_candle", (1, 2, 3), components=("maxima", "minima", "amplitude"),
                   quantiles=(0.1, 0.5, 0.9), reference_window=5, calibration_months=1, recipe="lightgbm__sem_peso")


def holdout_run(experiment: str, passed: bool, folder, failed=("amplitude_3",), stage="holdout", tags=None):
    exp = mlflow.get_experiment_by_name(experiment) or mlflow.get_experiment(
        mlflow.create_experiment(experiment, artifact_location=(folder / "artefatos_holdout").as_uri()))
    sig = pd.DataFrame([{"rival": "r", "horizonte": o, "diff_media": -0.1, "ic95_inf": -0.2, "ic95_sup": 0.0,
                         "p_valor": 0.0, "significativo": o not in failed} for o in SMALL.outputs])
    with mlflow.start_run(experiment_id=exp.experiment_id) as run:
        mlflow.set_tags({"stage": stage, "alvo": SMALL.name, "vence_todas_linhas_de_base": str(passed)} | (tags or {}))
        sig.to_csv("significancia.csv", index=False)   # a pasta atual é a tmp_path do teste
        mlflow.log_artifact("significancia.csv")
    return run.info.run_id


def test_partial_approval_needs_explicit_flag(tracking, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.chdir(tmp_path)
    s = copy.deepcopy(get_settings())
    s["validation"].update(holdout_start="2026-03-01", holdout_end="2026-04-15")
    h1 = to_h1(synthetic_m30(weeks=40))
    h1["datetime"] -= pd.Timedelta(weeks=30)
    data = load_training_data(h1, target=SMALL)
    run_id = holdout_run(s["lab"]["experiment_name"], passed=False, folder=tmp_path)
    mlflow.set_experiment("retreino_teste")
    with pytest.raises(SystemExit):
        register(tracking, SMALL, "seq_modelo", data, s, partial=False)       # sem o OK explícito, nada é registrado
    assert not tracking.search_model_versions("name = 'seq_modelo'")
    out = register(tracking, SMALL, "seq_modelo", data, s, partial=True)
    tags = tracking.get_model_version("seq_modelo", out["version"]).tags
    assert tags["vence_todas_linhas_de_base"] == "False" and tags["holdout_run_id"] == run_id
    assert tags["saidas_aprovadas_holdout"].split(",") == [o for o in SMALL.outputs if o != "amplitude_3"]
    assert tags["saidas_nao_aprovadas"] == "amplitude_3" and "aprovacao_parcial" in tags
    assert str(tracking.get_registered_model("seq_modelo").aliases["challenger"]) == out["version"]


def test_register_with_groups_needs_the_groups_holdout_beating_the_control(tracking, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.chdir(tmp_path)
    s = copy.deepcopy(get_settings())
    s["validation"].update(holdout_start="2026-03-01", holdout_end="2026-04-15")
    h1 = to_h1(synthetic_m30(weeks=40))
    h1["datetime"] -= pd.Timedelta(weeks=30)
    base = load_training_data(h1, target=SMALL)
    data = load_training_data(h1, groups=["barras"], target=SMALL)
    experiment = s["lab"]["experiment_name"]

    def attempt(d=data):
        mlflow.set_experiment("retreino_teste")
        return register(tracking, SMALL, "seq_grupos", d, s, groups="barras")

    holdout_run(experiment, passed=True, folder=tmp_path, failed=())        # holdout do alvo sem grupos: não serve
    with pytest.raises(SystemExit, match="não tem holdout"):
        attempt()
    holdout_run(experiment, passed=True, folder=tmp_path, failed=(), stage="holdout_grupos",
                tags={"grupos": "barras", "vence_controle_media": "False"})
    with pytest.raises(SystemExit, match="não venceu o controle"):
        attempt()
    run_id = holdout_run(experiment, passed=True, folder=tmp_path, failed=(), stage="holdout_grupos",
                         tags={"grupos": "barras", "vence_controle_media": "True"})
    with pytest.raises(SystemExit, match="grupos"):
        attempt(base)                                                       # dados sem as features do grupo
    assert not tracking.search_model_versions("name = 'seq_grupos'")

    out = attempt()
    tags = tracking.get_model_version("seq_grupos", out["version"]).tags
    assert tags["grupos"] == "barras" and tags["vence_controle_media"] == "True" and tags["holdout_run_id"] == run_id
    assert tags["saidas_aprovadas_holdout"].split(",") == list(SMALL.outputs) and "aprovacao_parcial" not in tags
    py = mlflow.pyfunc.load_model(f"models:/seq_grupos/{out['version']}").unwrap_python_model()
    assert groups_of(py.feature_columns) == ["barras"] and set(model_features(base)) < set(py.feature_columns)


def test_retrain_uses_the_target_of_the_champion(tracking):  # noqa: F811
    with mlflow.start_run():
        mlflow.sklearn.log_model(LogisticRegression().fit(np.array([[0], [1]]), [0, 1]), name="model",
                                 registered_model_name=CANDLE_NAME, pip_requirements=[])
    mv = tracking.search_model_versions(f"name = '{CANDLE_NAME}'")[0]
    tracking.set_registered_model_alias(CANDLE_NAME, "champion", str(mv.version))
    tracking.set_model_version_tag(CANDLE_NAME, str(mv.version), "alvo", "candle_n123")
    champions = target_retrain.candle_champions(tracking)
    assert [(t, n) for t, n, _ in champions] == [("candle_n123", CANDLE_NAME)]   # um só, mesmo com 2 alvos no config
