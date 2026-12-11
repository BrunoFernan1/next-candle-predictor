"""Uso de recursos do app (2026-12-11): leitura parcial da bronze, resolução pelo trecho, Desempenho pelo trecho com a
linha de base em cache, checagem rápida de versões, threads limitadas, prioridade baixa e imports tardios."""
import os
import subprocess
import sys
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
import sqlalchemy
from sklearn.ensemble import RandomForestClassifier

from ncp.config import get_settings
from ncp.data import bronze
from ncp.features.target import target_spec
from ncp.live import candle_predictions, performance, predictions, shape_performance
from ncp.live.feed import LiveFeed
from ncp.live.model_loader import LiveCandleModel, limit_threads, requirement_warnings
from tests import test_candle_performance as tcp
from tests import test_performance as tp
from tests.test_features import synthetic_bronze
from tests.test_live import fake_model

BRONZE = "bronze_ger40_h1"
CANDLE = target_spec("candle_n123")


def assert_reports_match(a, b, path=""):
    """Mesmo relatório; floats até 1e-12 relativo (as médias móveis do pandas acumulam a soma desde o início da leitura:
    começar no trecho muda o último bit, ex.: 2,8e-17 na referência sazonal)."""
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            assert_reports_match(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            assert_reports_match(x, y, f"{path}[{i}]")
    elif isinstance(a, float) and isinstance(b, float):
        assert a == pytest.approx(b, rel=1e-12, abs=1e-15), path
    else:
        assert a == b, path


def engine_with(tmp_path, market, name="r.db"):
    eng = sqlalchemy.create_engine(f"sqlite:///{(tmp_path / name).as_posix()}")
    bronze.ensure_table(eng, BRONZE)
    bronze.upsert(eng, BRONZE, market, "Ger40", "H1")
    return eng


# ------------------------------------------------------------------ bronze
def test_read_bronze_range_matches_slices_of_the_full_table(tmp_path):
    market = synthetic_bronze(weeks=2)
    eng = engine_with(tmp_path, market)
    full = bronze.read_bronze(eng, BRONZE)
    dt = full["datetime"]
    a, b = dt.iloc[50], dt.iloc[120]
    pd.testing.assert_frame_equal(bronze.read_bronze_range(eng, BRONZE), full)
    pd.testing.assert_frame_equal(bronze.read_bronze_range(eng, BRONZE, start=a), full.iloc[50:].reset_index(drop=True))
    pd.testing.assert_frame_equal(bronze.read_bronze_range(eng, BRONZE, start=a, end=b, before=10, after=5),
                                  full.iloc[40:126].reset_index(drop=True))
    pd.testing.assert_frame_equal(bronze.read_bronze_range(eng, BRONZE, start=a, before=500), full)   # menos que 500 antes
    pd.testing.assert_frame_equal(bronze.read_bronze_range(eng, BRONZE, end=b, after=10**6), full)
    with eng.connect() as con:
        idx = con.execute(sqlalchemy.text(f"SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='{BRONZE}'"))
        assert f"ix_{BRONZE}_datetime" in [r[0] for r in idx]


# ------------------------------------------------------------------ resolução pelo trecho
def shape_model() -> LiveCandleModel:
    return LiveCandleModel(None, "5", True, "2026-09-11 21:00:00", ["candle_size_pct"], CANDLE.name,
                           list(CANDLE.outputs), list(CANDLE.quantiles), "cópia local")


def test_feed_resolves_from_a_window_like_with_the_full_bronze(tmp_path):
    market = synthetic_bronze(weeks=3)
    engines = [engine_with(tmp_path, market, f"{k}.db") for k in ("inteira", "trecho")]
    feeds = [LiveFeed(fake_model(), lambda m: None, engine=e, candle_model=shape_model()) for e in engines]
    picks = market["datetime"].iloc[[150, 151, 260, len(market) - 2]]     # a última ainda sem t+2 e t+3
    values = {o: [0.1, 0.2, 0.3] for o in CANDLE.outputs}
    for e, f in zip(engines, feeds):
        for dt in picks:
            predictions.insert_prediction(e, f.pred_table, dt, "9", 100.0, {1: 0.6, 2: 0.4, 3: 0.55},
                                          {1: None, 2: None, 3: None})
            candle_predictions.insert_prediction(e, f.candle_table, dt, "5", 100.0, values, CANDLE.quantiles)
    assert predictions.oldest_pending(engines[0], feeds[0].pred_table, [1, 2, 3]) == picks.iloc[0]
    full = bronze.read_bronze(engines[0], BRONZE)                      # como era: a bronze inteira
    predictions.resolve(engines[0], feeds[0].pred_table, full, [1, 2, 3])
    candle_predictions.resolve(engines[0], feeds[0].candle_table, full, CANDLE)
    feeds[1].resolve_pending()                                         # agora: só o trecho
    for table in (feeds[0].pred_table, feeds[0].candle_table):
        a, b = (pd.read_sql(f"SELECT * FROM {table} ORDER BY candle_datetime", e).drop(columns="created_at")
                for e in engines)
        pd.testing.assert_frame_equal(a, b)
    assert predictions.oldest_pending(engines[1], feeds[1].pred_table, [1, 2, 3]) == picks.iloc[-1]
    assert candle_predictions.oldest_pending(engines[1], feeds[1].candle_table, CANDLE.outputs) == picks.iloc[-1]


# ------------------------------------------------------------------ Desempenho pelo trecho
def test_direction_performance_from_a_window_equals_the_full_base(tmp_path, monkeypatch):
    monkeypatch.setitem(get_settings()["performance"], "window_lookbacks", 0.3)     # 150 candles: só o trecho
    market = synthetic_bronze(weeks=6)
    eng = engine_with(tmp_path, market)
    predictions.ensure_table(eng, tp.PREDS, tp.HORIZONS)
    windowed = performance.compute(tp.rule_model(), eng)
    full = performance.compute(tp.rule_model(), eng, tp.load_training_data(market))
    assert windowed["previsoes"]["reconstruido"] > 0
    assert_reports_match(windowed, full)


def test_shape_performance_from_a_window_equals_the_full_base(tmp_path, monkeypatch):
    monkeypatch.setitem(get_settings()["performance"], "window_lookbacks", 0.3)
    market = synthetic_bronze(weeks=8)
    eng = engine_with(tmp_path, market)
    windowed = shape_performance.compute(tcp.rule_model(), eng)
    full = shape_performance.compute(tcp.rule_model(), eng, tcp.load_training_data(market, target=tcp.LIVE))
    assert windowed["previsoes"]["reconstruido"] > 0
    assert_reports_match(windowed, full)


def test_baselines_are_fitted_once_per_version_and_kept_on_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(performance, "_baselines", {})
    model, calls = SimpleNamespace(path=str(tmp_path)), []

    def fit():
        calls.append(1)
        return {1: {"p": 0.51}}

    key = ("direcao", "taxa_constante__sem_peso", "2026-10-16 20:00:00")
    assert performance.cached_baselines(model, key, fit) == {1: {"p": 0.51}}
    assert performance.cached_baselines(model, key, fit) == {1: {"p": 0.51}} and len(calls) == 1   # memória
    monkeypatch.setattr(performance, "_baselines", {})                                           # app reiniciado
    assert performance.cached_baselines(model, key, fit) == {1: {"p": 0.51}} and len(calls) == 1   # arquivo
    assert (tmp_path / performance.CACHE_DIR).is_dir()
    monkeypatch.setattr(performance, "_baselines", {})
    performance.cached_baselines(model, key[:2] + ("2026-11-30 20:00:00",), fit)                   # outro corte
    assert len(calls) == 2
    performance.cached_baselines(SimpleNamespace(path=None), key, fit)                             # sem cópia local
    assert len(calls) == 3


# ------------------------------------------------------------------ modelos: versões, threads
def test_requirement_warnings_lists_only_different_versions(tmp_path):
    assert requirement_warnings(tmp_path) == []                                    # sem requirements.txt
    (tmp_path / "requirements.txt").write_text(
        f"pandas=={pd.__version__}\nnumpy==0.0.1\npacote-que-nao-existe==1.0\n# comentário\nmlflow\n", encoding="utf-8")
    (warning,) = requirement_warnings(tmp_path)
    assert "numpy 0.0.1 no treino x" in warning and "pacote-que-nao-existe 1.0 no treino x não instalado" in warning
    assert "pandas" not in warning


def test_limit_threads_reaches_nested_estimators_without_changing_predictions():
    rng = np.random.default_rng(0)
    X, y = pd.DataFrame(rng.normal(size=(300, 4)), columns=list("abcd")), rng.integers(0, 2, 300)
    rf = RandomForestClassifier(n_estimators=20, n_jobs=-2, random_state=0).fit(X, y)
    gbm = lgb.LGBMRegressor(n_estimators=20, verbose=-1).fit(X, y.astype(float))
    before = rf.predict_proba(X), gbm.predict(X)
    model = SimpleNamespace(models_by_horizon={1: SimpleNamespace(estimator=rf)}, extra=[SimpleNamespace(models_=[gbm])])
    assert limit_threads(model, 2) == 2
    assert rf.n_jobs == 2 and gbm.n_jobs == 2
    np.testing.assert_allclose(rf.predict_proba(X), before[0], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(gbm.predict(X), before[1])


# ------------------------------------------------------------------ processo
@pytest.mark.skipif(sys.platform != "win32", reason="prioridade de processo do Windows")
def test_lower_priority_sets_below_normal():
    code = ("import ctypes; from ctypes import wintypes; from ncp.live.startup import lower_priority; ok = lower_priority();"
            "k = ctypes.WinDLL('kernel32'); k.GetCurrentProcess.restype = wintypes.HANDLE;"
            "k.GetPriorityClass.argtypes = [wintypes.HANDLE]; print(ok, k.GetPriorityClass(k.GetCurrentProcess()))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert out == ["True", str(0x4000)]


def test_server_does_not_import_the_performance_code_until_asked():
    code = "import sys, ncp.live.server; print('ncp.live.performance' in sys.modules, 'ncp.training.run_baselines' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         env=os.environ | {"PYTHONWARNINGS": "ignore"}).stdout.split()
    assert out == ["False", "False"]
