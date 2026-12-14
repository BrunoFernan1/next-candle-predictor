"""GOLD D1, fase 2: regra de pregões seguidos, conjunto base sem colunas inúteis, médias D1/W1, custo das noites e os dois
modelos simples das faixas (`media_3_prazos` e `correcao_media`)."""
import copy
import dataclasses
import json
import sys

import mlflow
import numpy as np
import pandas as pd
import pytest

from ncp import config
from ncp.config import get_settings, use_instrument
from ncp.features.build import build_dataset, build_features, feature_columns
from ncp.features.target import AUX_LAST, AUX_MEAN, aux_mean_column, future_close, target_column, target_spec
from ncp.training import lab, run_baselines
from ncp.training.dataset import load_training_data, model_features, purge_candles, swap_costs, until_holdout_end
from ncp.training.models import LinearQuantiles, ScaledLightGBM, ScaledQuantiles, make_model
from ncp.training.run_baselines import evaluate, prediction_frame, trade_cost, week_block
from ncp.training.splits import walk_forward_folds

SIMPLE = ["media_3_prazos__sem_peso", "correcao_media__sem_peso"]


@pytest.fixture
def gold():
    config.instrument_settings.cache_clear()
    with use_instrument("gold_d1"):
        yield get_settings()


@pytest.fixture(scope="module")
def daily() -> pd.DataFrame:
    """D1 sintético de segunda a sexta, sem o Natal."""
    days = pd.bdate_range("2013-08-08", "2019-12-31")
    days = days[~((days.month == 12) & (days.day == 25))]
    rng = np.random.default_rng(3)
    close = 1300 * np.exp(np.cumsum(rng.normal(0, 0.008, len(days))))
    open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.001, len(days)))
    wick = close * rng.uniform(0.001, 0.008, (2, len(days)))
    return pd.DataFrame({"datetime": days, "open": open_, "high": np.maximum(open_, close) + wick[0],
                         "low": np.minimum(open_, close) - wick[1], "close": close,
                         "tick_volume": rng.integers(50_000, 150_000, len(days)), "spread": 25, "real_volume": 0})


def test_next_sessions_are_valid_across_weekends_and_holidays(gold, daily):
    at = pd.Series(daily.index, index=daily["datetime"])
    friday, christmas_eve = at["2018-11-30"], at["2018-12-24"]
    for n in (1, 2, 3):
        f = future_close(daily, n)
        assert f.iloc[:-n].notna().all() and f.iloc[-n:].isna().all()            # só falta o que ainda não aconteceu
        assert f[friday] == daily["close"][friday + n]
    assert daily["datetime"][friday + 1] == pd.Timestamp("2018-12-03")
    assert daily["datetime"][christmas_eve + 1] == pd.Timestamp("2018-12-26")
    with use_instrument("ger40_h1"):
        assert np.isnan(future_close(daily, 1)[friday])                          # Ger40: a regra dele não muda


def test_base_features_drop_only_the_uninformative_ones(gold, daily):
    feats = build_features(daily)
    cols = feature_columns(feats)
    with use_instrument("ger40_h1"):
        full = feature_columns(build_features(daily))
    assert len(full) == 50 and set(full) - set(cols) == set(gold["features"]["exclude"]) and len(cols) == 37
    assert "bullish" in cols                                                     # a persistência lê esta coluna
    ready = feats[feats["complete"]]
    assert len(ready) == len(daily) - 10 and all(ready[c].nunique() > 1 for c in cols)


def test_daily_and_weekly_averages_come_from_the_daily_bronze(gold, daily):
    f = build_features(daily, ["medias"]).set_index("datetime")
    assert {c.split("_")[1] for c in f.columns if c.startswith("ma_")} == {"d1", "w1"}
    c = daily.set_index("datetime")["close"]
    ema, sma = c.ewm(span=20, adjust=False).mean(), c.rolling(200).mean()
    np.testing.assert_allclose(f["ma_d1_ema20_dist_pct"].iloc[20:], ((c - ema) / ema * 100).iloc[20:], atol=1e-9)
    np.testing.assert_allclose(f["ma_d1_sma200_dist_pct"].iloc[200:], ((c - sma) / sma * 100).iloc[200:], atol=1e-9)
    weekly = c.groupby(c.index.to_period("W-SUN")).last()                        # numa sexta, o W1 já tem o valor final
    day = pd.Timestamp("2019-11-29")
    w = weekly.iloc[:weekly.index.get_loc(day.to_period("W-SUN")) + 1]
    assert f.loc[day, "ma_w1_sma200_dist_pct"] == pytest.approx((c[day] / w.tail(200).mean() - 1) * 100)


def test_swap_counts_the_nights_the_trade_is_open(gold, daily):
    m = gold["market"]
    cost = swap_costs(daily, [1, 2, 3], m)
    at = pd.Series(daily.index, index=daily["datetime"])
    pct = {"buy": 60.45 * 0.01 / 3730.39, "sell": -29.12 * 0.01 / 3730.39}
    # entra no início de t+1 e sai no fim de t+n; viradas no fim de t+1 .. t+n-1; quarta conta 3
    for day, nights in {"2018-11-29": (0, 1, 2),      # quinta: +2 vira a noite de sexta; +3, sexta e segunda
                        "2018-11-27": (0, 3, 4),      # terça: t+1 = quarta
                        "2018-11-26": (0, 1, 4)}.items():
        i = at[day]
        for n, k in zip((1, 2, 3), nights):
            for side in pct:
                assert cost.loc[i, f"swap_{side}_{n}"] == pytest.approx(k * pct[side] * daily["close"][i])
    with use_instrument("ger40_h1"):
        assert swap_costs(daily, [1], get_settings()["market"]).empty            # sem swap configurado: nada muda


def test_utility_report_charges_the_swap_of_the_predicted_side(gold, daily):
    data = load_training_data(daily)
    assert data["datetime"].min() == pd.Timestamp(gold["market"]["train_start"])
    assert not [c for c in model_features(data) if c.startswith(("swap_", "cost", "future"))]
    te = data[data[target_column(2)].notna()].tail(400)
    p = np.where(np.arange(len(te)) % 2 == 0, 0.6, 0.4)
    frame = prediction_frame(te, p, 2, "x")
    expected = te["cost_points"].to_numpy() + np.where(p > 0.5, te["swap_buy_2"], te["swap_sell_2"])
    np.testing.assert_allclose(trade_cost(frame), expected)
    np.testing.assert_allclose(trade_cost(frame.drop(columns=["swap_buy", "swap_sell"])), 0.25)
    _, cov, _ = evaluate(frame, gold)
    gross = np.where(p > 0.5, 1, -1) * (te[f"future_close_2"] - te["close"]).to_numpy()
    assert cov["pontos_liquidos_medio"].iloc[-1] == pytest.approx((gross - expected).mean())


def test_bootstrap_uses_monthly_blocks_only_here(gold, daily):
    assert week_block(daily["datetime"].iloc[:60]).nunique() == 3                # agosto a outubro
    with use_instrument("ger40_h1"):
        assert week_block(daily["datetime"].iloc[:60]).nunique() == 13


def test_candle_target_of_gold(gold, daily):
    t = target_spec("candle_n123")
    assert len(t.outputs) == 9 and t.calibration_months is None and t.seasonal_days is None and purge_candles(t) == 3
    assert t.recipe == SIMPLE[0]
    data = build_dataset(daily, target=t)
    i = data.index[data["datetime"] == "2018-11-30"][0]                          # sexta: a máxima é a de segunda
    d = daily.set_index("datetime")
    assert data.loc[i, "target_maxima_1"] == pytest.approx((d.loc["2018-12-03", "high"] / d.loc["2018-11-30", "close"] - 1) * 100)


def test_mean_windows_are_auxiliary_and_keep_the_same_rows(gold, daily):
    t = target_spec("candle_n123")
    assert t.mean_windows == (1, 5, 20)
    data, plain = build_dataset(daily, target=t), build_dataset(daily, target=dataclasses.replace(t, mean_windows=()))
    cols = [aux_mean_column(w) for w in t.mean_windows]
    assert set(data.columns) - set(plain.columns) == set(cols) and not set(cols) & set(feature_columns(data))
    pd.testing.assert_frame_equal(data[plain.columns], plain)                    # alvo e linhas válidas não mudam
    np.testing.assert_array_equal(data[cols[0]], data[AUX_LAST])
    np.testing.assert_array_equal(data[cols[2]], data[AUX_MEAN])
    amp = (daily["high"] - daily["low"]) / daily["close"] * 100
    day = data["datetime"].iloc[500]
    i = daily.index[daily["datetime"] == day][0]
    assert data[cols[1]].iloc[500] == pytest.approx(amp[i - 4:i + 1].mean())      # só o candle t e os 4 anteriores
    with pytest.raises(ValueError, match="mean_windows"):
        dataclasses.replace(t, mean_windows=(1, 21))
    with use_instrument("btcusd_m5"):
        assert target_spec("candle_n123").mean_windows == ()


def test_linear_quantiles_recover_the_weights_of_each_window():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.uniform(0.5, 2, (4000, 3)), columns=["a", "b", "c"]).assign(feature=rng.normal(size=4000))
    u = rng.uniform(size=4000)
    y = (0.2 * X["a"] + 0.3 * X["b"] + 0.5 * X["c"]).to_numpy() * 1.0 + u          # quantil q = combinação + q
    m = LinearQuantiles((0.1, 0.5, 0.9), ["a", "b", "c"]).fit(X, y, np.ones(4000))
    for model, q in zip(m.models_, (0.1, 0.5, 0.9)):
        np.testing.assert_allclose(model.coef_, [0.2, 0.3, 0.5], atol=0.06)
        assert model.intercept_ == pytest.approx(q, abs=0.12)
    P = m.predict_matrix(X)
    np.testing.assert_allclose((y[:, None] < P).mean(axis=0), (0.1, 0.5, 0.9), atol=0.01)
    assert (np.diff(P, axis=1) >= 0).all()
    with pytest.raises(ValueError):
        LinearQuantiles((0.5,), [])


def test_correction_without_splits_is_the_simple_method(gold):
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"f": rng.normal(size=1500), AUX_MEAN: rng.uniform(0.5, 2, 1500)})
    y = X[AUX_MEAN].to_numpy() * rng.uniform(0.2, 1.8, 1500) * np.where(X["f"] > 0, 1.5, 1)
    w, q = np.ones(1500), (0.1, 0.5, 0.9)
    simple = ScaledQuantiles(q, AUX_MEAN).fit(X, y, w).predict_matrix(X)
    params = dict(gold["models"]["correcao_media"])
    frozen = ScaledLightGBM(q, AUX_MEAN, params | {"min_child_samples": 1500}).fit(X, y, w)
    np.testing.assert_allclose(frozen.predict_matrix(X), simple, rtol=0.01)        # sem divisões = método simples
    model = ScaledLightGBM(q, AUX_MEAN, params).fit(X, y, w)
    P = model.predict_matrix(X)
    assert len(model.feature_importances_) == 1                                    # a referência não vira feature
    assert P[X["f"] > 0, 1].mean() > 1.2 * P[X["f"] <= 0, 1].mean()                 # aprendeu a correção
    np.testing.assert_allclose(model.predict_matrix(X.assign(**{AUX_MEAN: 2 * X[AUX_MEAN]})), 2 * P)
    assert (params["num_leaves"], params["min_child_samples"], params["n_estimators"], params["learning_rate"]) == (4, 100, 100, 0.03)


def test_simple_recipes_use_their_settings_in_the_cache_key(gold, daily, monkeypatch):
    t = target_spec("candle_n123")
    data = load_training_data(daily, target=t)
    folds, feats = walk_forward_folds(data["datetime"], "2019-11", 3), lab.experiment_features(data, [])
    def keys(target):
        return [lab.cache_key(r, data, feats, folds, target.outputs, target) for r in SIMPLE + ["lightgbm__sem_peso"]]
    before = keys(t)
    other = keys(dataclasses.replace(t, mean_windows=(1, 10, 20)))
    assert other[0] != before[0] and other[1:] == before[1:]
    changed = copy.deepcopy(gold)
    changed["models"]["correcao_media"]["num_leaves"] = 8
    monkeypatch.setattr(lab, "get_settings", lambda: changed)
    after = keys(t)
    assert after[1] != before[1] and after[0] == before[0] and after[2] == before[2]


def test_recipe_must_beat_every_baseline_on_average():
    def rows(name, *pairs):
        return pd.DataFrame([{"vencedor": name, "rival": r, "diff_media": d, "p_valor": p} for r, d, p in pairs])
    means = pd.concat([rows("a", ("x", -0.02, 0.001), ("y", -0.01, 0.010)),       # vence as duas
                       rows("b", ("x", -0.02, 0.001), ("y", -0.001, 0.200)),      # empata com a y
                       rows("c", ("x", -0.02, 0.001), ("y", -0.01, 0.002))])      # vence, mas uma saída piorou
    out = lab.beats_rivals_mean(means, {"a": [], "b": [], "c": ["maxima_1"]}, 0.05).set_index("experimento")
    assert out["vence_linhas_de_base_media"].to_dict() == {"a": True, "b": False, "c": False}
    assert out.loc["a", "pior_p"] == 0.010 and out.loc["c", "saidas_piores"] == "maxima_1"


def test_lab_runs_the_simple_recipes_calibrated(gold, daily, tmp_path, monkeypatch):
    settings = copy.deepcopy(gold)
    settings["validation"] |= {"walk_forward_start": "2019-07", "holdout_start": "2020-01-01"}
    settings["report"]["bootstrap_resamples"] = 50
    settings["models"]["lightgbm"] = settings["models"]["lightgbm"] | {"n_estimators": 5}
    target = dataclasses.replace(target_spec("candle_n123"), recipe="lightgbm__sem_peso")   # o controle da fase 2
    data = load_training_data(daily, target=target)
    monkeypatch.setattr(lab, "target_spec", lambda name: target)
    monkeypatch.setattr(lab, "get_settings", lambda: settings)
    monkeypatch.setattr(lab, "set_instrument", lambda name: None)
    monkeypatch.setattr(lab, "load_training_data", lambda groups, target: data)
    monkeypatch.setattr(lab, "split_holdout", lambda df, purge: (df, df.iloc[:0]))
    monkeypatch.setattr(lab, "cache_dir", lambda: tmp_path)
    monkeypatch.setattr(lab, "check_mlflow", lambda experiment: None)
    monkeypatch.setattr(sys, "argv", ["lab", "--alvo", "candle_n123", "--folds", "todos", "--calibracao", "3",
                                      "--receitas", *SIMPLE])
    uri, previous = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}", mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(uri)
    exp_id = mlflow.create_experiment("lab_receitas", (tmp_path / "artifacts").as_uri())
    mlflow.set_experiment(experiment_id=exp_id)
    try:
        lab.main()
    finally:
        mlflow.set_tracking_uri(previous)
    runs = {r.data.tags["receita"]: r.data for r in mlflow.MlflowClient(tracking_uri=uri).search_runs([exp_id])}
    assert set(runs) == {*SIMPLE, "lightgbm__sem_peso"}
    for name in SIMPLE:
        assert runs[name].tags["vence_linhas_de_base_media"] in {"True", "False"}
        assert runs[name].tags["calibracao"] == "3m" and runs[name].params["primeiro_mes_avaliado"] == "2019-10"
        assert np.isfinite(runs[name].metrics["pinball_media"])
    assert runs[SIMPLE[0]].metrics["pinball_media"] != runs[SIMPLE[1]].metrics["pinball_media"]
    assert make_model("media_3_prazos", target_spec("candle_n123")).columns == [aux_mean_column(w) for w in (1, 5, 20)]


@pytest.fixture
def short_holdout(gold):
    """Holdout de set a 15/nov/2019 nos dados sintéticos, com dados depois do fim."""
    s = copy.deepcopy(gold)
    s["validation"] |= {"holdout_start": "2019-09-01", "holdout_end": "2019-11-15"}
    s["report"]["bootstrap_resamples"] = 50
    s["models"]["lightgbm"] = s["models"]["lightgbm"] | {"n_estimators": 5}
    return s


def test_direction_holdout_retrains_every_month_only_here(gold, short_holdout, daily, monkeypatch):
    assert gold["validation"]["holdout_monthly"] and gold["validation"]["walk_forward_start"] == "2018-01"
    with use_instrument("ger40_h1"):
        assert "holdout_monthly" not in get_settings()["validation"]
    once = copy.deepcopy(short_holdout)
    del once["validation"]["holdout_monthly"]
    monkeypatch.setattr("ncp.training.dataset.get_settings", lambda: short_holdout)
    data = until_holdout_end(load_training_data(daily), short_holdout)
    args = ("taxa_constante__sem_peso", data, model_features(data), [1, 3])
    monthly = run_baselines.holdout_predictions(*args, short_holdout)
    single = run_baselines.holdout_predictions(*args, once)
    assert single["fold"].unique().tolist() == ["holdout"] and single.groupby("horizon")["p"].nunique().eq(1).all()
    assert monthly["fold"].unique().tolist() == ["2019-09", "2019-10", "2019-11"]
    assert monthly["datetime"].min() >= pd.Timestamp("2019-09-01") and monthly["datetime"].max() <= pd.Timestamp("2019-11-15")
    cols = ["datetime", "horizon", "y", "close", "future_close"]
    key = ["horizon", "datetime"]
    pd.testing.assert_frame_equal(monthly.sort_values(key)[cols].reset_index(drop=True),
                                  single.sort_values(key)[cols].reset_index(drop=True))
    for n in (1, 3):
        m = monthly[monthly["horizon"] == n]
        first = m.loc[m["fold"] == "2019-09", "p"].iloc[0]
        assert first == single.loc[single["horizon"] == n, "p"].iloc[0]           # 1º mês = o treino único
        start = data.index[data["datetime"] >= "2019-10-01"][0]
        expected = data[target_column(n)].iloc[:start - 3].mean()                  # 2º mês: tudo antes, menos a purga
        assert m.loc[m["fold"] == "2019-10", "p"].iloc[0] == pytest.approx(expected)


def test_direction_holdout_never_approves_a_simple_winner(short_holdout, daily, tmp_path, monkeypatch):
    """Se o melhor do walk-forward for um método simples, ele é registrado sem vantagem comprovada e o melhor modelo
    treinado entra na mesma rodada, só para registro."""
    sel = {"winner": "persistencia__sem_peso", "best_trained": "lightgbm__sem_peso", "walk_forward_run_id": "x",
           "best_naive": {"persistencia": "persistencia__sem_peso", "taxa_constante": "taxa_constante__sem_peso"},
           "coverage_thresholds": {str(n): {"0.1": 0.03, "0.2": 0.02, "0.3": 0.01} for n in (1, 2, 3)}}
    (tmp_path / "selection.json").write_text(json.dumps(sel), encoding="utf-8")
    monkeypatch.setattr("ncp.training.dataset.get_settings", lambda: short_holdout)
    data = load_training_data(daily)
    monkeypatch.setattr(run_baselines, "get_settings", lambda: short_holdout)
    monkeypatch.setattr(run_baselines, "load_training_data", lambda: data)
    monkeypatch.setattr(run_baselines, "selection_file", lambda: tmp_path / "selection.json")
    monkeypatch.setattr(run_baselines, "check_mlflow", lambda: None)
    real = run_baselines.significance
    monkeypatch.setattr(run_baselines, "significance", lambda *a: real(*a).assign(significativo=True))
    uri, previous = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}", mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(uri)
    exp_id = mlflow.create_experiment(short_holdout["mlflow"]["experiment_name"], (tmp_path / "artifacts").as_uri())
    mlflow.set_experiment(experiment_id=exp_id)
    client, name = mlflow.MlflowClient(tracking_uri=uri), short_holdout["mlflow"]["registered_model_name"]
    try:
        run_baselines.run_holdout(False)
        with pytest.raises(SystemExit, match="já foi avaliado"):
            run_baselines.run_holdout(False)
    finally:
        mlflow.set_tracking_uri(previous)
    run = client.search_runs([exp_id])[0].data
    version = client.get_model_version_by_alias(name, short_holdout["mlflow"]["challenger_alias"])
    assert run.tags["vence_todas_linhas_de_base"] == version.tags["vence_todas_linhas_de_base"] == "False"
    assert version.tags["treinado_ate"].startswith("2019-11-15")
    for combo in ("persistencia__sem_peso", "taxa_constante__sem_peso", "lightgbm__sem_peso"):
        assert np.isfinite(run.metrics[f"{combo}.logloss_media"])
