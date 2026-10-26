import mlflow
import numpy as np
import pandas as pd
import pytest
import sqlalchemy
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from ncp.config import get_settings
from ncp.data import bronze
from ncp.features.build import groups_of
from ncp.features.target import TargetSpec, target_spec
from ncp.live import candle_predictions, shape_performance
from ncp.live.model_loader import LiveCandleModel
from ncp.live.server import create_app
from ncp.training import target_retrain
from ncp.training.dataset import load_training_data, model_features
from ncp.training.metrics import pinball
from ncp.training.pyfunc_model import shape_column
from ncp.training.registry import candle_reference
from tests.test_features import synthetic_bronze
from tests.test_live import fake_model
from tests.test_retrain import tracking  # noqa: F401  (fixture: MLflow temporário)

LIVE = target_spec("candle_n1")
OUTS, QS = list(LIVE.outputs), list(LIVE.quantiles)
CUTOFF = pd.Timestamp("2026-10-16 21:00")   # sexta: "treinado até" (2 semanas depois disso na base sintética)
BRONZE = "bronze_ger40_h1"
TABLE = candle_predictions.candle_table("Ger40", "H1", "candle_n1")


class ShapeRule:
    """Quantis determinísticos: múltiplos da amplitude do candle atual."""

    def predict(self, X):
        a = X["candle_size_pct"].to_numpy(float)
        return pd.DataFrame({shape_column(o, q): a * f for o in OUTS for q, f in zip(QS, (0.2, 0.6, 1.4))}, index=X.index)


def rule_model(cutoff=CUTOFF) -> LiveCandleModel:
    return LiveCandleModel(ShapeRule(), "3", True, str(cutoff), ["candle_size_pct"], "candle_n1", OUTS, QS,
                           "cópia local", tags={"calibracao_periodo": "2026-05 a 2026-10"})


@pytest.fixture(scope="module")
def market():
    return synthetic_bronze(weeks=8)                 # 2026-09-07 a 2026-10-30


@pytest.fixture(scope="module")
def data(market):
    return load_training_data(market, target=LIVE)


@pytest.fixture
def engine(tmp_path, market):
    eng = sqlalchemy.create_engine(f"sqlite:///{(tmp_path / 'shape.db').as_posix()}")
    bronze.ensure_table(eng, BRONZE)
    bronze.upsert(eng, BRONZE, market, "Ger40", "H1")
    return eng


# ------------------------------------------------------------------ guia Desempenho
def test_reconstructed_metrics_match_manual_pinball(engine, data):
    r = shape_performance.compute(rule_model(), engine, data)
    after = data[data["datetime"] > CUTOFF]
    assert r["previsoes"] == {"reconstruido": len(after), "registrado": 0} and r["skew"]["ok"] is None
    for o in OUTS:
        rep = r["fontes"]["reconstruido"]["saidas"][o]
        rows = after[after[f"target_{o}"].notna()]
        Q = np.column_stack([rows["candle_size_pct"].to_numpy() * f for f in (0.2, 0.6, 1.4)])
        assert rep["n"] == len(rows) and rep["semanas"] == 2
        assert rep["modelo"]["pinball"] == pytest.approx(pinball(rows[f"target_{o}"], Q, QS).mean())
        assert rep["diferenca"]["ic95_inf"] is not None                      # 2 semanas: intervalo existe
        assert len(r["fontes"]["reconstruido"]["evolucao"][o]) == 2


def test_baseline_uses_only_data_until_cutoff(data):
    feats = model_features(data)
    full = shape_performance.baseline_models(data, CUTOFF, "amplitude_hora__sem_peso", LIVE, feats)
    cut = shape_performance.baseline_models(data[data["datetime"] <= CUTOFF], CUTOFF, "amplitude_hora__sem_peso", LIVE, feats)
    for o in OUTS:
        np.testing.assert_allclose(full[o].c_, cut[o].c_)


def test_registered_source_and_skew(engine, data):
    candle_predictions.ensure_table(engine, TABLE, OUTS, QS)
    after = data[data["datetime"] > CUTOFF].head(30)
    for _, row in after.iterrows():
        a = row["candle_size_pct"]
        vals = {o: [a * f for f in (0.2, 0.6, 1.4)] for o in OUTS}
        candle_predictions.insert_prediction(engine, TABLE, row["datetime"], "3", row["close"], vals, QS)
    r = shape_performance.compute(rule_model(), engine, data)
    assert r["previsoes"]["registrado"] == 30 and r["skew"]["ok"] is True and r["skew"]["max_diff"] == pytest.approx(0)
    assert r["fontes"]["registrado"]["saidas"][OUTS[0]]["n"] > 0


def test_one_week_has_no_interval_and_no_verdict(engine, data):
    r = shape_performance.compute(rule_model(pd.Timestamp("2026-10-23 21:00")), engine, data)
    d = r["fontes"]["reconstruido"]["saidas"][OUTS[0]]
    assert d["semanas"] == 1 and d["diferenca"]["p_valor"] is None and d["diferenca"]["ic95_inf"] is None
    assert not d["diferenca"]["significativo_melhor"] and not d["diferenca"]["significativo_pior"]


class ShapeRuleWithBars(ShapeRule):
    def predict(self, X):
        assert X["bar_size_rel"].notna().all()
        return super().predict(X)


def test_reconstruction_loads_the_feature_groups_of_the_model(engine, data):
    m = rule_model()
    m.pyfunc, m.feature_columns = ShapeRuleWithBars(), ["candle_size_pct", "bar_size_rel"]
    r = shape_performance.compute(m, engine)            # sem `data`: lê a bronze e calcula os grupos do modelo
    assert r["previsoes"]["reconstruido"] == len(data[data["datetime"] > CUTOFF])


def test_shape_performance_endpoint(engine, data):
    with TestClient(create_app(start_feed=False, model=fake_model(), engine=engine)) as client:
        assert client.get("/api/shape_performance").json()["ok"] is False
    app = create_app(start_feed=False, model=fake_model(), engine=engine, candle_model=rule_model())
    with TestClient(app) as client:
        r = client.get("/api/shape_performance").json()
        assert r["ok"] and r["versao"] == "3" and [s["saida"] for s in r["saidas"]] == OUTS


# ------------------------------------------------------------------ referência e retreino
CANDLE_NAME = get_settings()["targets"]["candle_n1"]["registered_model_name"]
SMALL = TargetSpec("candle_n1", "formato_candle", (1,), components=("maxima", "minima", "amplitude"),
                   quantiles=(0.1, 0.5, 0.9), reference_window=5, seasonal_days=5, calibration_months=1,
                   recipe="lightgbm__sem_peso", baseline_rivals=("quantil_constante__sem_peso", "amplitude_hora__sem_peso"))


def register_candle_champion(client, tags: dict, run_metrics: dict | None = None):
    with mlflow.start_run() as run:
        mlflow.log_metrics(run_metrics or {})
        mlflow.sklearn.log_model(LogisticRegression().fit(np.array([[0], [1]]), [0, 1]), name="model",
                                 registered_model_name=CANDLE_NAME, pip_requirements=[])
    mv = client.search_model_versions(f"name = '{CANDLE_NAME}'")[0]
    client.set_registered_model_alias(CANDLE_NAME, "champion", str(mv.version))
    for k, v in (tags | {"holdout_run_id": run.info.run_id}).items():
        client.set_model_version_tag(CANDLE_NAME, str(mv.version), k, v)
    return client.get_model_version(CANDLE_NAME, str(mv.version))


def test_candle_reference_from_holdout_run(tracking):  # noqa: F811
    mv = register_candle_champion(tracking, {"calibracao_meses": "6"},
                                  {"pinball_maxima_n1": 0.031, "abaixo_q0.1_maxima_n1": 0.1,
                                   "amplitude_hora__sem_peso.pinball_maxima_n1": 0.032,
                                   "modelo_sem_calibracao.pinball_maxima_n1": 0.0309,
                                   "controle.pinball_maxima_n1": 0.0315})        # holdout de grupos x controle
    ref = candle_reference(tracking, mv)
    assert ref["metricas"] == {"pinball_maxima_n1": 0.031, "abaixo_q0.1_maxima_n1": 0.1}
    assert ref["metricas_linha_de_base"] == {"pinball_maxima_n1": 0.032} and ref["origem"].startswith("holdout")


def test_retrain_candle_registers_calibrated_challenger(tracking, monkeypatch):  # noqa: F811
    monkeypatch.setattr(target_retrain, "target_spec", lambda name: SMALL)
    champion = register_candle_champion(tracking, {"receita": "lightgbm__sem_peso", "vence_todas_linhas_de_base": "True",
                                                   "treinado_ate": "2026-09-30 21:00:00"})
    data = load_training_data(synthetic_bronze(weeks=13), target=SMALL)            # set/2026 -> início de dez/2026
    out = target_retrain.retrain_candle(tracking, "candle_n1", CANDLE_NAME, champion, data,
                                        pd.Timestamp("2026-12-03 10:00"), n_folds=2)
    aliases = tracking.get_registered_model(CANDLE_NAME).aliases
    assert str(aliases["challenger"]) == out["version"] and str(aliases["champion"]) == str(champion.version)
    new = tracking.get_model_version(CANDLE_NAME, out["version"])
    assert new.tags["origem"] == "retreino_mensal" and new.tags["vence_todas_linhas_de_base"] == "True"
    assert new.tags["calibracao_periodo"] == "2026-11 a 2026-11" and new.tags["referencia_prefixo"] == "modelo"
    assert list(out["sig"]["horizonte"].unique()) == list(SMALL.outputs)
    ref = candle_reference(tracking, new)
    assert "pinball_maxima_n1" in ref["metricas"] and "pinball_maxima_n1" in ref["metricas_linha_de_base"]

    py = mlflow.pyfunc.load_model(f"models:/{CANDLE_NAME}/{out['version']}")
    rows = data[model_features(data)].tail(5)
    pred = py.predict(rows.astype({c.name: c.type.to_numpy() for c in py.metadata.get_input_schema().inputs}))
    assert list(pred.columns) == [shape_column(o, q) for o in SMALL.outputs for q in SMALL.quantiles]


def test_retrain_candle_keeps_the_feature_groups_of_the_champion(tracking, monkeypatch):  # noqa: F811
    monkeypatch.setattr(target_retrain, "target_spec", lambda name: SMALL)
    champion = register_candle_champion(tracking, {"receita": "lightgbm__sem_peso", "vence_todas_linhas_de_base": "True",
                                                   "treinado_ate": "2026-09-30 21:00:00", "grupos": "barras",
                                                   "vence_controle_media": "True"})
    assert target_retrain.champion_groups(champion) == ["barras"]
    market, now = synthetic_bronze(weeks=13), pd.Timestamp("2026-12-03 10:00")
    with pytest.raises(ValueError, match="grupos"):                                 # dados sem as features do grupo
        target_retrain.retrain_candle(tracking, "candle_n1", CANDLE_NAME, champion,
                                      load_training_data(market, target=SMALL), now, n_folds=2)
    data = load_training_data(market, groups=["barras"], target=SMALL)
    out = target_retrain.retrain_candle(tracking, "candle_n1", CANDLE_NAME, champion, data, now, n_folds=2)
    new = tracking.get_model_version(CANDLE_NAME, out["version"])
    assert new.tags["grupos"] == "barras" and new.tags["vence_controle_media"] == "True"
    py = mlflow.pyfunc.load_model(f"models:/{CANDLE_NAME}/{out['version']}").unwrap_python_model()
    assert groups_of(py.feature_columns) == ["barras"]
