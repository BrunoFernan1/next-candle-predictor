import copy

import mlflow
import numpy as np
import pandas as pd
import pytest
import sqlalchemy
from sklearn.linear_model import LogisticRegression

from ncp.config import get_settings
from ncp.data import mt5_source
from ncp.features.target import TargetSpec, target_spec
from ncp.live import candle_predictions
from ncp.live.feed import LiveFeed
from ncp.live.model_loader import LiveCandleModel
from ncp.training import target_retrain
from ncp.training.dataset import load_training_data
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
    assert candle_predictions.friday_last_hour(synthetic_bronze(weeks=2)) == 21
    fri19, fri21, thu21 = pd.Timestamp("2026-09-25 19:00"), pd.Timestamp("2026-09-25 21:00"), pd.Timestamp("2026-09-24 21:00")
    assert not candle_predictions.crosses_weekend(fri19, 2, 21) and candle_predictions.crosses_weekend(fri19, 3, 21)
    assert candle_predictions.crosses_weekend(fri21, 1, 21) and not candle_predictions.crosses_weekend(thu21, 3, 21)
    values = {o: [0.01, 0.05, 0.2] for o in SEQ.outputs}
    p = candle_predictions.payload("2026-09-25 20:00:00", "2", 20000.0, values, QS, approved=APPROVED, last_hour=21)
    by = {o["output"]: o for o in p["outputs"]}
    assert [by[f"maxima_{n}"]["valido"] for n in (1, 2, 3)] == [True, False, False]
    assert by["amplitude_3"]["aprovada"] is False and by["amplitude_2"]["aprovada"] is True
    assert by["minima_2"]["n"] == 2 and by["minima_2"]["levels"][1] == pytest.approx(20000 - 10)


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


@pytest.mark.parametrize("closed, invalid", [("2026-09-23 14:00", set()), ("2026-09-25 20:00", {2, 3})])
def test_feed_logs_sequence_and_marks_weekend(tmp_path, monkeypatch, closed, invalid):
    engine = sqlalchemy.create_engine(f"sqlite:///{(tmp_path / 'seq.db').as_posix()}")
    market = synthetic_bronze(weeks=3)
    closed = pd.Timestamp(closed)
    upto, now = closed + pd.Timedelta(hours=1), closed + pd.Timedelta(hours=1, seconds=20)
    visible = market[market["datetime"] <= upto].reset_index(drop=True)
    monkeypatch.setattr(mt5_source, "fetch_recent_candles", lambda s, tf, n: visible.tail(n).reset_index(drop=True))
    monkeypatch.setattr(mt5_source, "fetch_closed_candles", lambda s, tf, n: visible.iloc[:-1].tail(n).reset_index(drop=True))
    monkeypatch.setattr(mt5_source, "last_tick_time", lambda s: now - pd.Timedelta(seconds=3))
    events = []
    feed = LiveFeed(fake_model(), events.append, engine=engine, now_fn=lambda: now, candle_model=seq_model())
    feed.poll()
    assert feed.candle_table == "predictions_ger40_h1_candle_n123" and feed.friday_last_hour == 21
    lp = feed.state.latest_candle_prediction
    assert lp["candle_datetime"] == closed.strftime("%Y-%m-%d %H:%M:%S") and len(lp["outputs"]) == 9
    assert {o["n"] for o in lp["outputs"] if not o["valido"]} == invalid
    assert [o["output"] for o in lp["outputs"] if not o["aprovada"]] == ["amplitude_3"]
    assert len(candle_predictions.read_predictions(engine, feed.candle_table)) == 1


# ------------------------------------------------------------------ registro com aprovação parcial e retreino
SMALL = TargetSpec("seq_teste", "formato_candle", (1, 2, 3), components=("maxima", "minima", "amplitude"),
                   quantiles=(0.1, 0.5, 0.9), reference_window=5, calibration_months=1, recipe="lightgbm__sem_peso")


def holdout_run(experiment: str, passed: bool, folder, failed=("amplitude_3",)):
    exp = mlflow.get_experiment_by_name(experiment) or mlflow.get_experiment(
        mlflow.create_experiment(experiment, artifact_location=(folder / "artefatos_holdout").as_uri()))
    sig = pd.DataFrame([{"rival": "r", "horizonte": o, "diff_media": -0.1, "ic95_inf": -0.2, "ic95_sup": 0.0,
                         "p_valor": 0.0, "significativo": o not in failed} for o in SMALL.outputs])
    with mlflow.start_run(experiment_id=exp.experiment_id) as run:
        mlflow.set_tags({"stage": "holdout", "alvo": SMALL.name, "vence_todas_linhas_de_base": str(passed)})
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


def test_retrain_uses_the_target_of_the_champion(tracking):  # noqa: F811
    with mlflow.start_run():
        mlflow.sklearn.log_model(LogisticRegression().fit(np.array([[0], [1]]), [0, 1]), name="model",
                                 registered_model_name=CANDLE_NAME, pip_requirements=[])
    mv = tracking.search_model_versions(f"name = '{CANDLE_NAME}'")[0]
    tracking.set_registered_model_alias(CANDLE_NAME, "champion", str(mv.version))
    tracking.set_model_version_tag(CANDLE_NAME, str(mv.version), "alvo", "candle_n123")
    champions = target_retrain.candle_champions(tracking)
    assert [(t, n) for t, n, _ in champions] == [("candle_n123", CANDLE_NAME)]   # um só, mesmo com 2 alvos no config
