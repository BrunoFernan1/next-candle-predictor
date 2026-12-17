import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import log_loss, mean_pinball_loss

from ncp import config
from ncp.config import INSTRUMENT_ENV, get_settings, use_instrument
from ncp.features.build import build_dataset, feature_columns
from ncp.features.candles import candle_features
from ncp.features.target import (AUX_LAST, AUX_MEAN, END_OF_DAY, TargetSpec, amplitude_reference, aux_hour_column,
                                 default_target, future_close, horizon_rule, output_label, seasonal_amplitude,
                                 spec_from_config, target_column, target_spec)
from ncp.training import lab
from ncp.training.dataset import (load_training_data, model_features, purge_candles, split_holdout,
                                  until_holdout_end)
from ncp.training.metrics import class_logloss, class_metrics, pinball, quantile_metrics
from ncp.training.models import (ClassPersistence, ClassRates, ConstantQuantiles, ScaledQuantiles, make_model,
                                 weighted_quantile)
from ncp.training.run_baselines import evaluate, frame_loss, significance
from ncp.training.splits import walk_forward_folds
from tests.test_feature_groups import synthetic_m30, to_h1
from tests.test_instruments import OTHER, other_instrument, with_instrument

# Parâmetros só de teste (os dos experimentos reais são aprovados pelo usuário)
ZONE = TargetSpec("zona_teste", "direcao_zona_morta", (1, 3), multiples=(0.5, 1.0), reference_window=5)
CANDLE = TargetSpec("candle_teste", "formato_candle", (1,), components=("maxima", "minima", "amplitude"),
                    quantiles=(0.25, 0.5, 0.75), reference_window=5, recipe="lightgbm__sem_peso",
                    baseline_rivals=("quantil_constante__sem_peso", "amplitude_media__sem_peso"))
DAY = TargetSpec("dia_teste", "direcao", (4, END_OF_DAY))
SEASONAL = TargetSpec("sazonal_teste", "formato_candle", (1, 2), components=("maxima", "amplitude"),
                      quantiles=(0.1, 0.5, 0.9), reference_window=5, seasonal_days=5)


@pytest.fixture(scope="module")
def h1():
    return to_h1(synthetic_m30(weeks=40))


def folds_for(data, target):
    return walk_forward_folds(data["datetime"], "2026-10", purge_candles(target))[-2:]


def test_default_target_is_the_champion_target(h1):
    """O alvo padrão reproduz a regra antiga (close[t+n] > close[t], mesma semana) e a chave de cache antiga."""
    out = default_target().compute(h1)
    week = h1["datetime"].dt.to_period("W-SUN")
    for n in get_settings()["target"]["horizons"]:
        fut = h1["close"].shift(-n)
        old = np.where(fut.notna() & (week.shift(-n) == week), (fut > h1["close"]).astype(float), np.nan)
        np.testing.assert_array_equal(out[target_column(n)].to_numpy(), old)
    assert default_target().cache_tag() == "" and target_spec("direcao") == default_target()
    assert purge_candles() == get_settings()["validation"]["purge_candles"]
    data = load_training_data(h1)
    feats = model_features(data)
    folds = folds_for(data, None)
    horizons = default_target().outputs
    assert lab.cache_key("r", data, feats, folds, horizons, default_target()) == lab.cache_key("r", data, feats, folds,
                                                                                                horizons)


def test_end_of_day(h1):
    out = DAY.compute(h1)
    day = h1["datetime"].dt.normalize()
    last_close = h1.groupby(day)["close"].transform("last")
    is_last = day.shift(-1) != day
    final_day = day == day.max()
    y = out[target_column(END_OF_DAY)]
    assert y[is_last | final_day].isna().all()
    ok = ~is_last & ~final_day
    np.testing.assert_array_equal(y[ok].to_numpy(), (last_close[ok] > h1["close"][ok]).astype(float).to_numpy())
    assert future_close(h1, END_OF_DAY)[ok].equals(last_close[ok])
    assert DAY.max_horizon == 4 and DAY.outputs == [4, END_OF_DAY]
    assert [output_label(k) for k in (4, END_OF_DAY, "maxima_1")] == ["n4", "fim_dia", "maxima_n1"]


def test_dead_zone(h1):
    out = ZONE.compute(h1)
    _, ref = amplitude_reference(h1, 5)
    for t in [40, 333, 1200]:
        trunc = amplitude_reference(h1.iloc[: t + 1], 5)[1]                       # referência só usa o passado
        assert trunc.iloc[-1] == pytest.approx(ref[t])
    for n, k in [(1, 0.5), (3, 1.0)]:
        y = out[target_column(n)]
        move = (h1["close"].shift(-n) / h1["close"] - 1) * 100
        ok = y.notna()
        expected = np.select([move > k * ref, move < -k * ref], [2.0, 0.0], default=1.0)
        np.testing.assert_array_equal(y[ok].to_numpy(), expected[ok.to_numpy()])
        assert set(y[ok].unique()) == {0.0, 1.0, 2.0}
        assert y[:4].isna().all()                                                 # sem referência ainda
        friday_last = h1.index[(h1["datetime"].dt.weekday == 4) & (h1["datetime"].dt.hour == 21)][0]
        assert np.isnan(y[friday_last])                                           # não atravessa o fim de semana


def test_candle_shape(h1):
    out = CANDLE.compute(h1)
    c, nh, nl = h1["close"], h1["high"].shift(-1), h1["low"].shift(-1)
    ok = out[target_column("maxima_1")].notna()
    np.testing.assert_allclose(out[target_column("maxima_1")][ok], ((nh - c) / c * 100)[ok])
    np.testing.assert_allclose(out[target_column("minima_1")][ok], ((c - nl) / c * 100)[ok])
    np.testing.assert_allclose(out[target_column("amplitude_1")][ok],
                               (out[target_column("maxima_1")] + out[target_column("minima_1")])[ok])
    np.testing.assert_allclose(out[AUX_LAST], candle_features(h1)["candle_size_pct"])
    np.testing.assert_allclose(out[AUX_MEAN][4:], out[AUX_LAST].rolling(5).mean()[4:])
    assert out[target_column("maxima_1")][:4].isna().all()

    data = load_training_data(h1, target=CANDLE)
    assert not any(c.startswith(("aux_", "future_close_")) for c in model_features(data))
    assert {AUX_LAST, AUX_MEAN} <= set(data.columns)
    assert not any(c.startswith("aux_") for c in feature_columns(build_dataset(h1, target=CANDLE)))


def test_spec_validation_and_config():
    with pytest.raises(ValueError):
        TargetSpec("x", "astrologia", (1,))
    with pytest.raises(ValueError):
        TargetSpec("x", "direcao_zona_morta", (1, 2), multiples=(1.0,), reference_window=5)
    with pytest.raises(ValueError):
        TargetSpec("x", "direcao_zona_morta", (END_OF_DAY,), multiples=(1.0,), reference_window=5)
    with pytest.raises(ValueError):
        TargetSpec("x", "formato_candle", (1,), components=("maxima",), quantiles=(0.9, 0.1), reference_window=5)
    with pytest.raises(ValueError):
        TargetSpec("x", "formato_candle", (1,), components=("abertura",), quantiles=(0.5,), reference_window=5)
    cfg = {"family": "formato_candle", "horizons": [1], "components": ["maxima", "minima", "amplitude"],
           "quantiles": [0.25, 0.5, 0.75], "reference_window": 5, "recipe": "lightgbm__sem_peso",
           "baseline_rivals": ["quantil_constante__sem_peso", "amplitude_media__sem_peso"]}
    assert spec_from_config("candle_teste", cfg) == CANDLE
    with pytest.raises(ValueError):
        target_spec("alvo_que_nao_existe")
    assert CANDLE.cache_tag() != TargetSpec("c", "formato_candle", (1,), components=CANDLE.components,
                                            quantiles=(0.1, 0.5, 0.9), reference_window=5).cache_tag()


def test_class_models():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"bullish": rng.integers(0, 2, 400), "f": rng.normal(size=400)})
    y = np.where(X["bullish"] == 1, rng.choice([1, 2], 400), rng.choice([0, 1], 400)).astype(float)
    w = rng.uniform(0.5, 1.5, 400)
    rates = ClassRates().fit(X, y, w).predict_matrix(X)
    np.testing.assert_allclose(rates[0], [w[y == k].sum() / w.sum() for k in range(3)])
    pers = ClassPersistence().fit(X, y, w).predict_matrix(X)
    up = X["bullish"].to_numpy() == 1
    assert (pers[up][:, 0] == 0).all() and (pers[~up][:, 2] == 0).all()
    np.testing.assert_allclose(pers.sum(axis=1), 1)
    rf = make_model("random_forest", ZONE).fit(X, np.where(y == 1, 2.0, y), w)    # classe 1 ausente no treino
    P = rf.predict_matrix(X)
    assert P.shape == (400, 3) and (P[:, 1] == 0).all()
    np.testing.assert_allclose(P.sum(axis=1), 1)


def test_quantile_models():
    assert weighted_quantile(np.array([3.0, 1, 4, 2]), np.ones(4), 0.5) == 2
    assert weighted_quantile(np.array([1.0, 2, 3, 4]), np.array([1.0, 1, 1, 5]), 0.5) == 4
    rng = np.random.default_rng(1)
    X = pd.DataFrame({AUX_MEAN: rng.uniform(0.1, 1, 500), "f": rng.normal(size=500)})
    y = 2 * X[AUX_MEAN].to_numpy()
    w = np.ones(500)
    scaled = ScaledQuantiles((0.25, 0.75), AUX_MEAN).fit(X, y, w)
    np.testing.assert_allclose(scaled.predict_matrix(X), np.column_stack([y, y]))
    const = ConstantQuantiles((0.25, 0.75)).fit(X, y, w).predict_matrix(X)
    assert (const[:, 0] <= const[:, 1]).all() and len(np.unique(const[:, 0])) == 1
    gbm = make_model("lightgbm", CANDLE).fit(X[["f"]], y + rng.normal(0, 0.3, 500), w)
    Q = gbm.predict_matrix(X[["f"]])
    assert Q.shape == (500, 3) and (np.diff(Q, axis=1) >= 0).all()             # quantis não se cruzam
    with pytest.raises(ValueError):
        make_model("random_forest", CANDLE)
    with pytest.raises(ValueError):
        make_model("quantil_constante", ZONE)


def test_metrics_match_sklearn():
    rng = np.random.default_rng(2)
    P = rng.dirichlet([1, 1, 1], 300)
    y = rng.integers(0, 3, 300)
    assert class_logloss(y, P).mean() == pytest.approx(log_loss(y, P, labels=[0, 1, 2]))
    assert class_metrics(y, P)["acerto"] == pytest.approx((P.argmax(axis=1) == y).mean())
    qs = (0.1, 0.5, 0.9)
    target = rng.normal(size=300)
    Q = np.sort(rng.normal(size=(300, 3)), axis=1)
    expected = np.mean([mean_pinball_loss(target, Q[:, i], alpha=q) for i, q in enumerate(qs)])
    assert pinball(target, Q, qs).mean() == pytest.approx(expected)
    m = quantile_metrics(target, Q, qs)
    assert m["abaixo_q0.5"] == pytest.approx((target <= Q[:, 1]).mean()) and "mae_mediana" in m


@pytest.mark.parametrize("target, recipe, rival", [
    (ZONE, "random_forest__sem_peso", "taxa_constante__sem_peso"),
    (CANDLE, "lightgbm__sem_peso", "amplitude_media__sem_peso"),
    (DAY, "random_forest__sem_peso", "persistencia__sem_peso"),
    (SEASONAL, "amplitude_hora__sem_peso", "amplitude_media__sem_peso"),
])
def test_lab_runs_each_target_kind(h1, target, recipe, rival, tmp_path, monkeypatch):
    monkeypatch.setattr(lab, "CACHE_DIR", tmp_path)
    data = load_training_data(h1, target=target)
    folds = folds_for(data, target)
    feats = lab.experiment_features(data, [])
    preds = {"modelo": lab.run_recipe(recipe, data, folds, feats, target.outputs, target)[0],
             "rival": lab.run_recipe(rival, data, folds, feats, target.outputs, target)[0]}
    assert set(preds["modelo"]["horizon"]) == set(target.outputs)
    assert set(target.pred_columns) <= set(preds["modelo"].columns)
    if target.kind == "classes":
        np.testing.assert_allclose(preds["modelo"][target.pred_columns].sum(axis=1), 1)
    metrics = evaluate(preds["modelo"], get_settings(), target)[0]
    assert {f"{target.loss_name}_{output_label(k)}" for k in target.outputs} | {f"{target.loss_name}_media"} <= set(metrics)
    sig = significance(preds, "modelo", ["rival"], get_settings(), target)
    assert list(sig["horizonte"]) == target.outputs and sig["diff_media"].notna().all()
    assert np.isfinite(frame_loss(preds["modelo"], target)).all()
    assert len(list(tmp_path.glob("*.pkl"))) == 2


def test_purge_follows_the_longest_horizon(h1):
    long = TargetSpec("longo", "direcao", (12,))
    assert purge_candles(long) == 12 and purge_candles(DAY) == max(get_settings()["validation"]["purge_candles"], 4)
    data = load_training_data(h1, target=long)
    dev3, hold = split_holdout(data)
    dev12, hold12 = split_holdout(data, purge_candles(long))
    assert len(dev3) - len(dev12) == 12 - get_settings()["validation"]["purge_candles"] and hold.equals(hold12)
    fold = walk_forward_folds(data["datetime"], "2026-10", 12)[-1]
    assert fold.test_idx[0] - fold.train_idx[-1] - 1 == 12


def test_holdout_data_stops_at_holdout_end():
    """Holdouts e registros usam os candles até holdout_end (inclusive); os seguintes são da avaliação ao vivo."""
    s = get_settings()
    end = pd.Timestamp(s["validation"]["holdout_end"])
    data = pd.DataFrame({"datetime": pd.date_range(end - pd.Timedelta(days=2), end + pd.Timedelta(days=2), freq="h")})
    kept = until_holdout_end(data, s)
    assert kept["datetime"].max() == end + pd.Timedelta(hours=23)
    assert kept.equals(data[data["datetime"].dt.normalize() <= end].reset_index(drop=True))


def test_seasonal_reference_uses_same_hour_of_previous_days(h1):
    out = SEASONAL.compute(h1)
    amp = (h1["high"] - h1["low"]) / h1["close"] * 100
    hours, dt = h1["datetime"].dt.hour, h1["datetime"]
    for t in [300, 777, 1500]:
        for n in (1, 2):
            same = amp[(hours == hours[t + n]) & (dt < dt[t + n])].tail(5)
            assert (dt[same.index] <= dt[t]).all()                                # só dados até t
            assert out[aux_hour_column(n)][t] == pytest.approx(same.mean())
    assert make_model("amplitude_hora", SEASONAL, "amplitude_2").columns == [aux_hour_column(2)]
    with pytest.raises(ValueError):
        make_model("amplitude_hora", CANDLE, "maxima_1")                          # alvo sem seasonal_days
    with pytest.raises(ValueError):
        TargetSpec("x", "direcao", (1,), seasonal_days=5)
    assert SEASONAL.horizon_of("amplitude_2") == 2 and DAY.horizon_of(END_OF_DAY) == END_OF_DAY


# ------------------------------------------------------------------ regra do horizonte por instrumento (M2)
def m5_candles(times) -> pd.DataFrame:
    """Candles M5 sintéticos nos horários dados (amplitude diferente em cada um)."""
    dt = pd.to_datetime(pd.Series(times))
    close = 100 + np.arange(len(dt)) * 0.1
    spread = 0.05 + (np.arange(len(dt)) % 7) * 0.01
    return pd.DataFrame({"datetime": dt, "open": close, "high": close + spread, "low": close - spread, "close": close})


@pytest.fixture
def consecutive(monkeypatch):
    """Instrumento de teste M5 com a regra `consecutivos` (a do BTCUSD M5)."""
    monkeypatch.delenv(INSTRUMENT_ENV, raising=False)
    with_instrument(monkeypatch, other_instrument() | {"target": {"horizon_rule": "consecutivos"}})
    with use_instrument(OTHER):
        yield
    monkeypatch.undo()
    config.instrument_settings.cache_clear()


def test_consecutive_rule_skips_pauses_and_gaps_but_not_the_week_boundary(consecutive):
    times = (list(pd.date_range("2026-10-23 22:40", "2026-10-23 22:55", freq="5min"))      # sexta até a pausa
             + list(pd.date_range("2026-10-24 09:00", "2026-10-24 09:20", freq="5min"))    # sábado 09h
             + list(pd.date_range("2026-10-24 09:30", "2026-10-24 09:40", freq="5min"))    # falta o de 09:25
             + list(pd.date_range("2026-10-25 23:50", "2026-10-26 00:10", freq="5min")))   # domingo -> segunda
    df = m5_candles(times)
    at = {t: i for i, t in enumerate(df["datetime"])}
    ts = pd.Timestamp
    assert horizon_rule() == "consecutivos"
    f1, f2 = future_close(df, 1), future_close(df, 2)
    assert np.isnan(f1[at[ts("2026-10-23 22:55")]])                  # atravessaria a pausa de sexta a sábado
    assert np.isnan(f2[at[ts("2026-10-23 22:50")]])
    assert f1[at[ts("2026-10-23 22:50")]] == df["close"][at[ts("2026-10-23 22:55")]]
    assert np.isnan(f1[at[ts("2026-10-24 09:20")]]) and np.isnan(f2[at[ts("2026-10-24 09:15")]])   # buraco
    assert f2[at[ts("2026-10-24 09:30")]] == df["close"][at[ts("2026-10-24 09:40")]]
    assert f2[at[ts("2026-10-25 23:55")]] == df["close"][at[ts("2026-10-26 00:05")]]   # semana nova, sem pausa
    shape = CANDLE.compute(df)
    valid = shape[target_column("amplitude_1")].notna()
    expected = f1.notna() & shape[AUX_MEAN].notna()
    assert valid.equals(expected) and valid.any()

    with use_instrument(config.default_instrument()):                 # Ger40: mesma semana, como sempre
        assert horizon_rule() == "mesma_semana"
        g1 = future_close(df, 1)
        assert g1[at[ts("2026-10-23 22:55")]] == df["close"][at[ts("2026-10-24 09:00")]]
        saturday = df["datetime"][df["datetime"].dt.weekday == 5].max()
        assert np.isnan(g1[at[saturday]])                             # a semana vai de domingo a sábado (2026-12-14)
        assert g1[at[ts("2026-10-25 23:55")]] == df["close"][at[ts("2026-10-26 00:00")]]


def test_unknown_horizon_rule_is_refused(monkeypatch):
    monkeypatch.delenv(INSTRUMENT_ENV, raising=False)
    with_instrument(monkeypatch, other_instrument() | {"target": {"horizon_rule": "qualquer"}})
    with use_instrument(OTHER), pytest.raises(ValueError, match="horizon_rule"):
        future_close(m5_candles(pd.date_range("2026-10-26", periods=5, freq="5min")), 1)
    monkeypatch.undo()
    config.instrument_settings.cache_clear()


def test_seasonal_reference_uses_the_same_time_slot_in_m5():
    """No M5, a referência sazonal é o mesmo horário (hora:minuto) dos dias anteriores, não os candles anteriores da
    mesma hora."""
    df = m5_candles(pd.date_range("2026-10-20", "2026-10-22 23:55", freq="5min"))
    amp = (df["high"] - df["low"]) / df["close"] * 100
    out = seasonal_amplitude(df, 2)
    for t in ["2026-10-22 10:05", "2026-10-22 00:00", "2026-10-22 23:55"]:
        t = pd.Timestamp(t)
        prev = [df.index[df["datetime"] == t - pd.Timedelta(days=d)][0] for d in (1, 2)]
        assert out[df.index[df["datetime"] == t][0]] == pytest.approx(amp[prev].mean())
    assert out[df["datetime"] < "2026-10-22"].isna().all()                       # só 1 dia antes: sem referência


def test_sunday_reopening_belongs_to_the_week_that_starts():
    """Usa500: nas semanas em que só os EUA já mudaram de horário, o pregão fecha na sexta às 22:00 e reabre no domingo às
    23:00. Sexta -> domingo atravessa o fim de semana (sem alvo); domingo -> segunda é o mesmo pregão (vale)."""
    from ncp.features.target import comparable

    config.instrument_settings.cache_clear()
    dt = pd.Series([*pd.date_range("2026-03-13 20:30", "2026-03-13 21:30", freq="30min"),
                    *pd.date_range("2026-03-15 23:00", "2026-03-16 01:00", freq="30min")])
    with use_instrument("usa500_m30"):
        one, three = (comparable(pd.DataFrame({"datetime": dt}), n).tolist() for n in (1, 3))
    assert one == [True, True, False, True, True, True, True, False]
    assert three == [False, False, False, True, True, False, False, False]


def test_usa500_candle_target_matches_the_other_instruments():
    config.instrument_settings.cache_clear()
    with use_instrument("usa500_m30"):
        mine = target_spec("candle_n123")
        name = get_settings()["targets"]["candle_n123"]["registered_model_name"]
    with use_instrument("btcusd_m5"):
        assert mine == target_spec("candle_n123")
    assert name == "usa500_m30_candle"
