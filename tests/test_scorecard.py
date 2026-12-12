"""Nota dos modelos na guia Desempenho (ncp.live.scorecard): respostas, nota e de onde ela vem (uso ou testes)."""
import numpy as np
import pandas as pd
import pytest

from ncp.config import get_settings
from ncp.live import performance, scorecard, shape_performance
from ncp.live.server import retrain_status
from ncp.training.metrics import coverage_by_thresholds, hit_rate
from tests.test_candle_performance import OUTS
from tests.test_candle_performance import data as shape_data  # noqa: F401  (fixture)
from tests.test_candle_performance import engine as shape_engine  # noqa: F401  (fixture)
from tests.test_candle_performance import market  # noqa: F401  (fixture: 8 semanas sintéticas)
from tests.test_candle_performance import rule_model as shape_model

ALPHA = get_settings()["report"]["significance_level"]


def diff(result: str) -> dict:
    return {"significativo_melhor": result == "sim", "significativo_pior": result == "nao"}


def direction_report(weeks=8, naive=("sim",) * 3, p_net=(0.0,) * 3, reference=None) -> dict:
    hs = {str(n): {"n": 100, "semanas": weeks, "modelo": {"acerto": 0.55}, "linha_de_base": {"acerto": 0.5}, "diferenca": diff(r),
                   "cobertura": [{"cobertura": b, "n": 20, "taxa_acerto": 0.6, "breakeven": 0.55, "pontos_liquidos_medio": 1.0,
                                  "p_liquido": p} for b in (0.1, 0.2)]}
          for n, r, p in zip((1, 2, 3), naive, p_net)}
    return {"fontes": {"reconstruido": {"horizontes": hs}}, "referencia": reference}


def direction_card(report, tags=None, proven=False):
    return scorecard.direction_card(report, tags or {}, proven, get_settings())


def test_answers_need_every_candle_for_a_yes():
    rows = lambda *rs: [{"resultado": r} for r in rs]
    assert scorecard.answer(rows("sim", "sim")) == "sim"
    assert scorecard.answer(rows("sim", "incerto")) == "parte" and scorecard.answer(rows("sim", "nao")) == "parte"
    assert scorecard.answer(rows("nao", "incerto")) == "nao" and scorecard.answer(rows("incerto", "incerto")) == "incerto"
    assert scorecard.answer([]) == "incerto"


@pytest.mark.parametrize("naive, p_net, grade", [
    (("sim",) * 3, (0.0,) * 3, "bem"),
    (("sim",) * 3, (1.0,) * 3, "atencao"),                       # vence o chute, não paga o spread
    (("sim",) * 3, (0.4,) * 3, "atencao"),                       # acerto acima do breakeven, mas cabe na sorte
    (("incerto",) * 3, (0.0,) * 3, "atencao"),                   # pagar o spread sem vencer o chute não basta
    (("nao", "incerto", "incerto"), (1.0, 0.4, 0.4), "mal"),     # Ger40 em 2026-12-12
])
def test_direction_grade_in_use(naive, p_net, grade):
    card = direction_card(direction_report(naive=naive, p_net=p_net))
    assert card["nota"] == grade and card["fonte"] == "uso"
    assert [r["n"] for r in card["perguntas"]["spread"]["linhas"]] == [1, 2, 3]          # só a faixa mais confiante
    assert {r["faixa"] for r in card["perguntas"]["spread"]["linhas"]} == {0.1}


def test_spread_result_is_uncertain_when_it_can_be_luck():
    c = {"taxa_acerto": 0.463, "breakeven": 0.462}
    assert scorecard.spread_result(c | {"p_liquido": 0.476}, ALPHA) == "incerto"
    assert scorecard.spread_result(c | {"p_liquido": 0.0}, ALPHA) == "sim"
    assert scorecard.spread_result(c | {"p_liquido": 0.992}, ALPHA) == "nao"
    assert scorecard.spread_result(c, ALPHA) == "incerto"                                # testes antigos: sem o intervalo
    assert scorecard.spread_result(c | {"p_liquido": float("nan")}, ALPHA) == "incerto"
    assert scorecard.spread_result({"taxa_acerto": 0.55, "breakeven": 0.74}, ALPHA) == "nao"


def test_new_version_is_graded_by_its_tests_until_the_minimum_of_weeks():
    need = get_settings()["performance"]["verdict_min_weeks"]
    ref = {"metricas": {f"logloss_n{n}": 0.692 for n in (1, 2, 3)}, "metricas_linha_de_base": {f"logloss_n{n}": 0.693 for n in (1, 2, 3)},
           "cobertura": [{"horizonte": n, "cobertura": b, "taxa_acerto": 0.55, "breakeven": 0.7, "pontos_liquidos_medio": -40.0, "n": 900}
                         for n in (2, 1, 3) for b in (0.1, 0.2)]}
    bad_use = dict(naive=("nao",) * 3, reference=ref)
    early = direction_card(direction_report(weeks=need - 1, **bad_use), {"retreino_vence_linhas_de_base": "True"})
    assert early["fonte"] == "testes" and early["nota"] == "atencao" and early["semanas"] == need - 1
    assert early["perguntas"]["chute"]["resposta"] == "sim" and early["perguntas"]["chute"]["linhas"][0]["valor"] is None
    assert [r["n"] for r in early["perguntas"]["spread"]["linhas"]] == [1, 2, 3]
    assert direction_card(direction_report(weeks=need, **bad_use))["fonte"] == "uso"
    # não venceu nos testes: perda menor = incerto; perda maior = não
    assert direction_card(direction_report(weeks=1, reference=ref))["perguntas"]["chute"]["resposta"] == "incerto"
    worse = ref | {"metricas": {f"logloss_n{n}": 0.694 for n in (1, 2, 3)}}
    assert direction_card(direction_report(weeks=1, reference=worse))["nota"] == "mal"
    none = direction_card(direction_report(weeks=1))
    assert none["nota"] == "sem_nota" and none["fonte"] is None and none["semanas_minimas"] == need


def shape_report(inside=(0.8,) * 3, results=("sim",) * 3, worse=(), weeks=8, reference=None) -> dict:
    outs = [{"saida": f"{c}_{n}", "rotulo": f"{c}_n{n}", "componente": c, "n": n, "aprovada": True} for n in (1, 2, 3) for c in ("maxima", "minima")]
    candles = {str(n): {"n": 100, "semanas": weeks, "dentro": i, "ganho": 0.05, "diferenca": diff(r), "saidas_piores": ["x"] if n in worse else []}
               for n, i, r in zip((1, 2, 3), inside, results)}
    return {"quantis": [0.1, 0.5, 0.9], "saidas": outs, "vantagem_comprovada": True, "referencia": reference,
            "fontes": {"reconstruido": {"candles": candles}}}


@pytest.mark.parametrize("kw, grade", [
    ({}, "bem"),
    ({"inside": (0.76, 0.84, 0.75)}, "bem"),                             # até ±5 pontos do ideal
    ({"inside": (0.74, 0.8, 0.8)}, "atencao"),
    ({"inside": (0.6, 0.7, 0.95)}, "mal"),
    ({"results": ("sim", "incerto", "sim")}, "atencao"),
    ({"worse": (2,)}, "mal"),                                            # média melhor, mas uma saída significativamente pior
])
def test_shape_grade_in_use(kw, grade):
    card = scorecard.shape_card(shape_report(**kw), {}, get_settings())
    assert card["nota"] == grade and card["fonte"] == "uso" and card["tolerancia"] == 0.05


def test_shape_grade_from_tests_averages_the_outputs_of_each_candle():
    base = {f"pinball_{c}_n{n}": 0.04 for c in ("maxima", "minima") for n in (1, 2, 3)}
    model = {k: 0.03 for k in base} | {f"dentro_faixa_{c}_n{n}": v for c, v in (("maxima", 0.78), ("minima", 0.82)) for n in (1, 2, 3)}
    rep = shape_report(weeks=1, reference={"metricas": model, "metricas_linha_de_base": base})
    card = scorecard.shape_card(rep, {"retreino_saidas_aprovadas": "maxima_1,minima_1,maxima_2,minima_2,maxima_3"}, get_settings())
    assert card["fonte"] == "testes" and card["perguntas"]["dentro"]["linhas"][0]["valor"] == pytest.approx(0.8)
    assert card["perguntas"]["erro"]["linhas"][0]["valor"] == pytest.approx(0.25)
    assert [r["resultado"] for r in card["perguntas"]["erro"]["linhas"]] == ["sim", "sim", "incerto"]   # minima_3 não passou


# ------------------------------------------------------------------ medidas novas dos relatórios
def test_net_points_interval_by_weeks():
    n = 80
    y, p, weeks = np.ones(n), np.full(n, 0.7), np.repeat(["a", "b", "c", "d"], n // 4)
    close, cost = np.full(n, 100.0), np.full(n, 0.5)
    args = (y, p, close, close + 2.0, cost, {0.1: 0.1})
    up = coverage_by_thresholds(*args, weeks, 200).iloc[0]
    assert up["pontos_liquidos_medio"] == pytest.approx(1.5) and up["ic95_inf_liquido"] == pytest.approx(1.5) and up["p_liquido"] == 0.0
    assert "p_liquido" not in coverage_by_thresholds(*args).columns                      # sem semanas: relatório de antes
    assert np.isnan(coverage_by_thresholds(*args, np.repeat("a", n), 200).iloc[0]["p_liquido"])     # 1 semana: sem intervalo


def test_hit_rate():
    assert hit_rate(np.array([1, 0, 1, 0]), np.array([0.6, 0.6, 0.4, 0.5])) == 0.5       # p = 0,5 conta como "não sobe"


def test_weekly_compares_with_the_naive_in_each_week_alone():
    f = pd.DataFrame({"datetime": pd.to_datetime(["2026-10-19 10:00", "2026-10-19 10:00", "2026-10-26 10:00"]),
                      "y": [1, 0, 1], "p": [0.6, 0.6, 0.6], "p_base": [0.4, 0.4, 0.4]})
    assert performance.weekly(f) == [{"semana": "2026-10-19", "n": 1, "acerto": 0.5, "acerto_base": 0.5},
                                     {"semana": "2026-10-26", "n": 1, "acerto": 1.0, "acerto_base": 0.0}]


def test_shape_report_has_candles_weeks_and_grade_of_the_shown_outputs(shape_engine, shape_data):  # noqa: F811
    r = shape_performance.compute(shape_model(), shape_engine, shape_data)
    src = r["fontes"]["reconstruido"]
    one = src["candles"]["1"]
    assert one["dentro"] == pytest.approx(np.mean([src["saidas"][o]["modelo"]["dentro_faixa"] for o in OUTS]))
    loss, base = (np.mean([src["saidas"][o][k]["pinball"] for o in OUTS]) for k in ("modelo", "linha_de_base"))
    assert one["ganho"] == pytest.approx(1 - loss / base) and len(src["por_semana"]) == 2
    assert r["nota"]["nota"] == "sem_nota" and r["nota"]["semanas"] == 2                 # 2 semanas e sem referência
    m = shape_model()
    m.tags["saidas_aprovadas_holdout"] = OUTS[0]                                         # aprovação parcial: só as mostradas
    only = shape_performance.compute(m, shape_engine, shape_data)["fontes"]["reconstruido"]
    assert only["candles"]["1"]["dentro"] == pytest.approx(only["saidas"][OUTS[0]]["modelo"]["dentro_faixa"])


def test_retrain_notice_uses_the_rule_of_the_monthly_retrain():
    trained = "2026-10-16 20:00:00"
    assert retrain_status(trained, pd.Timestamp("2026-11-30 23:00")) == {"disponivel": False, "a_partir_de": "2026-12-01"}
    assert retrain_status(trained, pd.Timestamp("2026-12-01 00:00"))["disponivel"] is True
    assert retrain_status("2026-12-10 18:45:00", pd.Timestamp("2027-01-31"))["a_partir_de"] == "2027-02-01"
