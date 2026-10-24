import math

import numpy as np
import pandas as pd
import pytest
import sqlalchemy
from fastapi.testclient import TestClient

from ncp.data import bronze
from ncp.live import performance, predictions
from ncp.live.model_loader import LiveModel
from ncp.live.server import create_app
from ncp.training.dataset import load_training_data
from ncp.training.metrics import coverage_by_thresholds, coverage_report
from tests.test_features import synthetic_bronze

HORIZONS = [1, 2, 3]
CUTOFF = pd.Timestamp("2026-10-02 21:00")   # sexta: "treinado até"
BRONZE, PREDS = "bronze_ger40_h1", "predictions_ger40_h1"


class RulePyfunc:
    """P(alta) determinística por linha; com L > 1 só responde linhas com L-1 linhas antes (como a rede)."""

    def __init__(self, length=1):
        self.length = length

    def predict(self, X):
        p = 0.5 + 0.08 * np.tanh(X["return_1_pct"].to_numpy(float) * 5)
        idx = X.index[self.length - 1:]
        return pd.DataFrame({f"prob_up_{n}": p[self.length - 1:] for n in HORIZONS}, index=idx)


def rule_model(length=1) -> LiveModel:
    th = {n: {0.1: 0.06, 0.2: 0.04, 0.3: 0.02} for n in HORIZONS}
    return LiveModel(RulePyfunc(length), "7", False, str(CUTOFF), ["return_1_pct"], th, "cópia local",
                     sequence_length=length, recipe="random_forest__sem_peso")


@pytest.fixture(scope="module")
def market():
    return synthetic_bronze(weeks=6)


@pytest.fixture(scope="module")
def data(market):
    return load_training_data(market)


@pytest.fixture
def engine(tmp_path, market):
    eng = sqlalchemy.create_engine(f"sqlite:///{(tmp_path / 'perf.db').as_posix()}")
    bronze.ensure_table(eng, BRONZE)
    bronze.upsert(eng, BRONZE, market, "Ger40", "H1")
    predictions.ensure_table(eng, PREDS, HORIZONS)
    return eng


@pytest.mark.parametrize("length", [1, 10])
def test_reconstruct_only_after_cutoff_and_matches_model(data, length):
    out = performance.reconstruct(rule_model(length), data, CUTOFF)
    after = data[data["datetime"] > CUTOFF]
    assert list(out["datetime"]) == list(after["datetime"])         # todos os candles depois do corte
    expected = 0.5 + 0.08 * np.tanh(after["return_1_pct"].to_numpy(float) * 5)
    assert np.allclose(out["prob_up_1"], expected)


def test_baseline_uses_only_data_before_cutoff(data):
    feats = ["return_1_pct", "bullish"]
    base = performance.baseline_models(data, CUTOFF, "taxa_constante__sem_peso", HORIZONS, 3, feats)
    train = data[data["datetime"] <= CUTOFF].iloc[:-3]
    assert base[1].p_ == pytest.approx(train["target_1"].dropna().mean())


def test_compute_reports_both_sources_and_skew(engine, data):
    model = rule_model()
    rec = performance.reconstruct(model, data, CUTOFF)
    for i, row in rec.head(5).iterrows():   # 5 previsões "ao vivo": 4 idênticas e 1 diferente (skew)
        probs = {n: float(row[f"prob_up_{n}"]) + (0.02 if i == 4 else 0.0) for n in HORIZONS}
        predictions.insert_prediction(engine, PREDS, row["datetime"], "7", 0.0, probs, {})
    predictions.insert_prediction(engine, PREDS, rec["datetime"].iloc[6], "outra", 0.0, {n: 0.9 for n in HORIZONS}, {})

    r = performance.compute(model, engine, data)
    assert r["previsoes"] == {"reconstruido": len(rec), "registrado": 5}   # só a versão carregada
    assert r["skew"]["n"] == 5 and r["skew"]["ok"] is False
    assert r["skew"]["max_diff"] == pytest.approx(0.02)

    h1 = r["fontes"]["reconstruido"]["horizontes"]["1"]
    after = data[data["datetime"] > CUTOFF]
    assert h1["n"] == int(after["target_1"].notna().sum())
    assert {"logloss", "auc", "brier", "acerto"} <= set(h1["modelo"])
    assert [c["cobertura"] for c in h1["cobertura"]] == [0.1, 0.2, 0.3]
    assert h1["semanas"] == 2
    assert set(r["fontes"]["reconstruido"]["evolucao"]) == {"1", "2", "3"}
    assert r["fontes"]["registrado"]["horizontes"]["1"]["n"] <= 5


def test_one_week_has_no_interval_and_no_verdict(engine, data):
    model = rule_model()
    model.trained_until = "2026-10-09 21:00:00"                # sobra só a última semana da base sintética
    h1 = performance.compute(model, engine, data)["fontes"]["reconstruido"]["horizontes"]["1"]
    assert h1["semanas"] == 1 and h1["diferenca"]["p_valor"] is None and h1["diferenca"]["ic95_inf"] is None
    assert not h1["diferenca"]["significativo_melhor"] and not h1["diferenca"]["significativo_pior"]


def test_compute_without_new_candles(engine, data):
    model = rule_model()
    model.trained_until = str(data["datetime"].max())
    r = performance.compute(model, engine, data)
    assert r["previsoes"]["reconstruido"] == 0
    assert r["fontes"]["reconstruido"]["horizontes"]["1"] == {"n": 0}
    assert r["skew"]["ok"] is None


def test_clean_makes_json_safe():
    out = performance.clean({"a": float("nan"), "b": [np.float64(1.5), np.int64(2), np.bool_(True)], "c": math.inf})
    assert out == {"a": None, "b": [1.5, 2, True], "c": None}


def test_fixed_thresholds_match_quantile_report():
    rng = np.random.default_rng(1)
    y, p = rng.integers(0, 2, 400), rng.uniform(0.3, 0.7, 400)
    close, fut, cost = rng.normal(100, 1, 400), rng.normal(100, 1, 400), np.full(400, 0.5)
    by_q = coverage_report(y, p, close, fut, cost, [0.1, 0.3])
    thr = {b: t for b, t in zip(by_q["cobertura"], by_q["p_minimo_alta"] - 0.5)}
    fixed = coverage_by_thresholds(y, p, close, fut, cost, thr)
    assert np.allclose(fixed["taxa_acerto"], by_q["taxa_acerto"])
    assert np.allclose(fixed["cobertura_realizada"], [0.1, 0.3], atol=0.01)


def test_performance_endpoint(engine, market):
    app = create_app(start_feed=False, model=rule_model(), engine=engine)
    with TestClient(app) as client:
        r = client.get("/api/performance").json()
        assert r["ok"] and r["versao"] == "7" and r["receita"] == "random_forest__sem_peso"
        assert r["fontes"]["reconstruido"]["horizontes"]["1"]["n"] > 0
        assert client.get("/api/performance").json() == r   # cache: mesmo resultado sem recalcular
