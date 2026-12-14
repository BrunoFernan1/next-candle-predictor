"""GOLD D1, fase 4: candle fechado pelo relógio, colunas `aux_*` ao vivo, regra simples da direção, registro e retreino pelo
critério da média e Desempenho por mês com o custo das noites."""
import copy
import dataclasses

import mlflow
import numpy as np
import pandas as pd
import pytest
import sqlalchemy

from ncp.config import get_settings, use_instrument
from ncp.data import bronze, mt5_source
from ncp.features.target import aux_mean_column, target_spec
from ncp.live import candle_predictions, performance, scorecard, shape_performance
from ncp.live.feed import LiveFeed
from ncp.live.model_loader import LiveCandleModel, LiveModel, candle_edge, rule_probs_of
from ncp.live.server import candle_model_info, model_info
from ncp.training import target_retrain
from ncp.training.dataset import load_training_data
from ncp.training.models import ConstantRate, Persistence
from ncp.features.target import output_label
from ncp.training.pyfunc_model import DirectionModel, shape_column
from ncp.training.target_holdout import winning_outputs
from ncp.training.target_register import register
from tests.test_daily_instrument import daily, gold  # noqa: F401  (fixtures)
from tests.test_live import fake_model
from tests.test_retrain import tracking  # noqa: F401  (fixture: MLflow temporário)

FRIDAY, MONDAY = pd.Timestamp("2019-11-29"), pd.Timestamp("2019-12-02")
AUX = [aux_mean_column(w) for w in (1, 5, 20)]


class Bands:
    """Quantis = múltiplos da amplitude média de 20 dias; guarda o que recebeu."""

    def __init__(self, target):
        self.target, self.seen = target, []

    def predict(self, X):
        self.seen.append(X)
        a = X[AUX[-1]].to_numpy(float)
        return pd.DataFrame({shape_column(o, q): a * f for o in self.target.outputs
                             for q, f in zip(self.target.quantiles, (0.2, 0.6, 1.4))}, index=X.index)


def bands_model(tags=None, cutoff="2019-06-28 00:00:00") -> LiveCandleModel:
    t = target_spec("candle_n123")
    return LiveCandleModel(Bands(t), "1", True, cutoff, ["candle_size_pct", *AUX], t.name, list(t.outputs),
                           list(t.quantiles), "cópia local", tags=tags or {})


class Terminal:
    """MT5 de mentira: `upto` = último candle que já abriu; `now` = relógio."""

    def __init__(self, monkeypatch, tmp_path, data, models=True):
        self.data, self.connected, self.upto, self.now = data, True, None, None
        monkeypatch.setattr(mt5_source, "fetch_recent_candles", lambda s, tf, n: self.visible().tail(n).reset_index(drop=True))
        monkeypatch.setattr(mt5_source, "fetch_closed_candles",
                            lambda s, tf, n: self.visible().iloc[:-1].tail(n).reset_index(drop=True))
        monkeypatch.setattr(mt5_source, "last_tick_time", lambda s: self.now)
        monkeypatch.setattr(mt5_source, "terminal_connected", lambda: self.connected)
        self.engine = sqlalchemy.create_engine(f"sqlite:///{(tmp_path / 'gold.db').as_posix()}")
        self.model = bands_model() if models else None
        self.feed = LiveFeed(fake_model(), lambda e: None, engine=self.engine, now_fn=lambda: self.now,
                             candle_model=self.model)

    def visible(self):
        return self.data[self.data["datetime"] <= self.upto]

    def at(self, now, upto=None):
        self.now = pd.Timestamp(now)
        self.upto = pd.Timestamp(upto) if upto is not None else self.upto
        self.feed.poll()
        return self.feed.state

    def stored(self):
        return bronze.read_bronze(self.engine, self.feed.bronze_table)["datetime"].max()


# ------------------------------------------------------------------ sexta-feira
def test_friday_is_predicted_on_saturday(gold, daily, tmp_path, monkeypatch):  # noqa: F811
    mt5 = Terminal(monkeypatch, tmp_path, daily)
    st = mt5.at("2019-11-29 22:30", FRIDAY)                               # sexta em andamento
    assert st.last_closed.startswith("2019-11-28") and mt5.stored() < FRIDAY
    mt5.at("2019-11-30 00:01")                                            # ainda dentro da espera
    assert mt5.stored() < FRIDAY
    mt5.at("2019-11-30 00:02:05")                                         # valores vistos pela 1ª vez depois do fim
    assert mt5.stored() < FRIDAY
    st = mt5.at("2019-11-30 00:04:10")
    assert st.last_closed.startswith("2019-11-29") and mt5.stored() == FRIDAY and st.prediction_note is None
    assert st.latest_prediction["candle_datetime"].startswith("2019-11-29")
    outputs = st.latest_candle_prediction["outputs"]
    assert len(outputs) == 9 and all(o["valido"] for o in outputs)        # a semana seguinte vale: nada fica oculto
    n = len(candle_predictions.read_predictions(mt5.engine, mt5.feed.candle_table))
    mt5.at("2019-12-02 00:00:10", MONDAY)                                 # segunda abre: sem previsão repetida
    assert len(candle_predictions.read_predictions(mt5.engine, mt5.feed.candle_table)) == n


def test_weekend_prediction_waits_for_a_connected_and_still_terminal(gold, daily, tmp_path, monkeypatch):  # noqa: F811
    mt5 = Terminal(monkeypatch, tmp_path, daily)
    mt5.at("2019-11-29 22:30", FRIDAY)
    mt5.connected = False
    for t in ("2019-11-30 09:00", "2019-11-30 12:00"):                    # terminal fora da corretora: candle talvez parcial
        mt5.at(t)
    assert mt5.stored() < FRIDAY
    mt5.connected = True
    mt5.at("2019-11-30 12:05")
    mt5.data = mt5.data.copy()                                            # reconectou e completou o candle
    mt5.data.loc[mt5.data["datetime"] == FRIDAY, "tick_volume"] += 7
    mt5.at("2019-11-30 12:08")
    assert mt5.stored() < FRIDAY
    mt5.at("2019-11-30 12:10:30")
    assert mt5.stored() == FRIDAY


@pytest.mark.parametrize("now, predicted", [("2019-12-02 15:00", True), ("2019-12-03 00:01", False)])
def test_delay_counts_only_open_sessions(gold, daily, tmp_path, monkeypatch, now, predicted):  # noqa: F811
    """App aberto só na segunda: ainda prevê com o candle de sexta; com a segunda já terminada, espera o candle dela."""
    mt5 = Terminal(monkeypatch, tmp_path, daily)
    st = mt5.at(now, MONDAY)
    assert (st.latest_prediction is not None) == predicted == (st.prediction_note is None)
    if not predicted:
        assert st.prediction_note.startswith("O candle de 02/12 terminou")


def test_other_instruments_still_wait_for_the_next_candle():
    ger = get_settings()
    assert not ger["live"].get("close_by_clock", False)
    with use_instrument("btcusd_m5"):
        assert not get_settings()["live"].get("close_by_clock", False)


# ------------------------------------------------------------------ ao vivo = treino
def test_live_rows_bring_the_mean_amplitudes_of_the_training(gold, daily, tmp_path, monkeypatch):  # noqa: F811
    mt5 = Terminal(monkeypatch, tmp_path, daily)
    mt5.at("2019-12-02 10:00", MONDAY)
    train = load_training_data(daily, target=target_spec("candle_n123"))
    row = train[train["datetime"] == FRIDAY].iloc[0]
    live = mt5.model.pyfunc.seen[-1].iloc[-1]
    for c in ("candle_size_pct", *AUX):
        np.testing.assert_allclose(float(live[c]), float(row[c]), rtol=1e-12)


# ------------------------------------------------------------------ direção por regra simples
def direction(models) -> LiveModel:
    inner = DirectionModel({i + 1: m for i, m in enumerate(models)}, ["bullish"], {})
    return dataclasses.replace(fake_model(), rule_probs=rule_probs_of(inner))


def test_simple_rules_tell_when_they_point_to_one_side_only():
    X = pd.DataFrame({"bullish": [1, 1, 1, 1, 0, 0, 0, 0]})
    up, mixed = np.array([1, 1, 1, 0, 1, 1, 1, 0]), np.array([1, 1, 1, 0, 0, 0, 0, 1])
    w = np.ones(len(X))
    always = direction([Persistence().fit(X, up, w), ConstantRate().fit(X, up, w)])
    assert always.simple_rule and always.always == "alta" and len(always.rule_probs) == 3
    assert model_info(always, None)["simple_rule"] is True and model_info(always, None)["always"] == "alta"
    both = direction([Persistence().fit(X, mixed, w)])
    assert both.simple_rule and both.always is None
    assert direction([ConstantRate().fit(X, 1 - up, w)]).always == "baixa"
    trained = direction([Persistence().fit(X, up, w), object()])             # um horizonte treinado: não é regra simples
    assert not trained.simple_rule and model_info(trained, None)["always"] is None


# ------------------------------------------------------------------ critério da média
def test_winning_outputs_are_those_of_the_candles_that_win_alone():
    t = target_spec("candle_n123")
    sig = pd.DataFrame([{"rival": r, "horizonte": n, "significativo": not (r == "b" and n == 3)}
                        for n in (1, 2, 3) for r in ("a", "b")])
    assert winning_outputs(sig, t) == [o for o in t.outputs if t.horizon_of(o) in (1, 2)]


def test_mean_criterion_counts_as_proven_only_when_registered_by_it():
    assert candle_edge({"vence_todas_linhas_de_base": "True"})
    assert candle_edge({"criterio_aprovacao": "media", "vence_linhas_de_base_media": "True", "vence_todas_linhas_de_base": "False"})
    assert not candle_edge({"vence_linhas_de_base_media": "True", "vence_todas_linhas_de_base": "False"})
    info = candle_model_info(bands_model(tags={"criterio_aprovacao": "media"}), None)
    assert info["by_mean"] is True


def test_grade_says_yes_only_for_the_candles_that_won_in_the_tests():
    t = target_spec("candle_n123")
    outputs = [{"saida": o, "rotulo": output_label(o), "n": t.horizon_of(o), "aprovada": True} for o in t.outputs]
    ref = {"metricas": {}, "metricas_linha_de_base": {}}
    for k in (o["rotulo"] for o in outputs):
        ref["metricas"] |= {f"pinball_{k}": 0.9, f"dentro_faixa_{k}": 0.8}
        ref["metricas_linha_de_base"][f"pinball_{k}"] = 1.0
    report = {"fontes": {"reconstruido": {"candles": {}}}, "referencia": ref, "saidas": outputs, "quantis": [0.1, 0.5, 0.9],
              "vantagem_comprovada": True}
    tags = {"saidas_aprovadas_holdout": ",".join(t.outputs),
            "saidas_vencedoras_holdout": ",".join(o for o in t.outputs if t.horizon_of(o) < 3)}
    card = scorecard.shape_card(report, tags, get_settings())
    assert [x["resultado"] for x in card["perguntas"]["erro"]["linhas"]] == ["sim", "sim", "incerto"]
    assert (card["nota"], card["fonte"]) == ("atencao", "testes")
    del tags["saidas_vencedoras_holdout"]                                  # versões sem a tag: como antes
    assert scorecard.shape_card(report, tags, get_settings())["nota"] == "bem"


# ------------------------------------------------------------------ registro e retreino pelo critério da média
EXPERIMENT = "gold_holdout_teste"


@pytest.fixture
def short(gold, monkeypatch):  # noqa: F811
    s = copy.deepcopy(gold)
    s["validation"].update(holdout_start="2019-07-01", holdout_end="2019-12-06")
    s["lab"]["experiment_name"] = EXPERIMENT
    return s


def holdout(folder, passed: bool):
    t = target_spec("candle_n123")
    exp = mlflow.get_experiment_by_name(EXPERIMENT) or mlflow.get_experiment(
        mlflow.create_experiment(EXPERIMENT, artifact_location=(folder / "artefatos").as_uri()))
    with mlflow.start_run(experiment_id=exp.experiment_id) as run:
        mlflow.set_tags({"stage": "holdout", "alvo": t.name, "vence_todas_linhas_de_base": "False",
                         "vence_linhas_de_base_media": str(passed)})
        for name, keys, failed in (("significancia.csv", t.outputs, {"minima_1"}), ("significancia_candle.csv", t.horizons, {3})):
            pd.DataFrame([{"rival": "r", "horizonte": k, "diff_media": -0.1, "ic95_inf": -0.2, "ic95_sup": 0.0,
                           "p_valor": 0.0, "significativo": k not in failed} for k in keys]).to_csv(name, index=False)
            mlflow.log_artifact(name)
    return run.info.run_id


def test_registration_by_the_mean_criterion(short, daily, tracking, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.chdir(tmp_path)
    t, data = target_spec("candle_n123"), load_training_data(daily, target=target_spec("candle_n123"))

    def attempt(**kw):
        mlflow.set_experiment("retreino_teste")
        return register(tracking, t, "gold_teste", data, short, **kw)

    holdout(tmp_path, passed=False)
    with pytest.raises(SystemExit):
        attempt(by_mean=True)                                              # a média não venceu: nada é registrado
    run_id = holdout(tmp_path, passed=True)
    with pytest.raises(SystemExit):
        attempt()                                                          # sem a opção, exige todas as saídas
    assert not tracking.search_model_versions("name = 'gold_teste'")
    tags = tracking.get_model_version("gold_teste", attempt(by_mean=True)["version"]).tags
    assert tags["criterio_aprovacao"] == "media" and tags["holdout_run_id"] == run_id and candle_edge(tags)
    assert tags["saidas_aprovadas_holdout"].split(",") == list(t.outputs)  # as 9 no app
    assert tags["saidas_vencedoras_holdout"].split(",") == [o for o in t.outputs if t.horizon_of(o) < 3]
    py = mlflow.pyfunc.load_model("models:/gold_teste/1").unwrap_python_model()
    assert set(AUX) < set(py.feature_columns) and all(c == 0 for s in py.shifts.values() for c in s)


def test_retrain_keeps_the_mean_criterion_of_the_champion(gold, daily, tracking, tmp_path, monkeypatch):  # noqa: F811
    t, data = target_spec("candle_n123"), load_training_data(daily, target=target_spec("candle_n123"))
    with mlflow.start_run():
        mlflow.pyfunc.log_model(name="model", python_model=Passthrough(), registered_model_name="gold_teste", pip_requirements=[])
    for k, v in {"receita": t.recipe, "vence_todas_linhas_de_base": "False", "criterio_aprovacao": "media",
                 "vence_linhas_de_base_media": "True", "treinado_ate": "2019-06-28 00:00:00", "alvo": t.name}.items():
        tracking.set_model_version_tag("gold_teste", "1", k, v)
    out = target_retrain.retrain_candle(tracking, t.name, "gold_teste", tracking.get_model_version("gold_teste", "1"), data,
                                        pd.Timestamp("2019-12-31 10:00"), n_folds=12)
    tags = tracking.get_model_version("gold_teste", out["version"]).tags
    assert tags["criterio_aprovacao"] == "media" and candle_edge(tags) and tags["calibracao_periodo"] == "sem calibração"
    by_candle = out["sig"][out["sig"]["horizonte"].isin(list(t.horizons))]
    assert tags["retreino_saidas_aprovadas"].split(",") == (winning_outputs(by_candle, t) or [""])
    assert set(AUX) < set(mlflow.pyfunc.load_model(f"models:/gold_teste/{out['version']}").unwrap_python_model().feature_columns)


class AlwaysUp:
    def predict(self, X):
        return pd.DataFrame({f"prob_up_{n}": 0.6 for n in (1, 2, 3)}, index=X.index)


class Passthrough(mlflow.pyfunc.PythonModel):
    def predict(self, context, model_input, params=None):
        return model_input


# ------------------------------------------------------------------ guia Desempenho por mês
def test_performance_reports_count_months_and_charge_the_nights(gold, daily, tmp_path):  # noqa: F811
    engine = sqlalchemy.create_engine(f"sqlite:///{(tmp_path / 'perf.db').as_posix()}")
    bronze.ensure_table(engine, "bronze_gold_d1")
    bronze.upsert(engine, "bronze_gold_d1", daily, "GOLD", "D1")
    model = dataclasses.replace(fake_model(), pyfunc=AlwaysUp(), trained_until="2019-06-28 00:00:00", rule_probs=[0.6] * 3)
    r = performance.compute(model, engine)
    assert (r["periodo"], r["custo"], r["regra_simples"], r["sempre"]) == ("mes", "spread_swap", True, "alta")
    months = [w["semana"] for w in r["fontes"]["reconstruido"]["por_semana"]]
    assert months == [f"2019-{m:02d}-01" for m in range(7, 13)]
    s = shape_performance.compute(bands_model(tags={"criterio_aprovacao": "media"}), engine)
    assert s["periodo"] == "mes" and s["criterio_media"] is True
    assert [w["semana"] for w in s["fontes"]["reconstruido"]["por_semana"]] == months
    with use_instrument("ger40_h1"):
        assert performance.period_name() == "semana"
