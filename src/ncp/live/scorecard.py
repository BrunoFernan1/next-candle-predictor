"""Nota dos modelos na guia Desempenho: "está indo bem ou não?", sem jargão (aprovado pelo usuário em 2026-12-12).

Cada modelo responde a 2 perguntas, candle a candle (t+1..t+n), sempre contra uma referência:
- direção: acerta mais que o chute (linha de base)? o acerto paga o spread (faixa mais confiante)?
- formato: o real fica dentro da faixa (ideal = último - primeiro quantil)? erra menos que o método simples?

Resultado de cada linha: "sim", "nao" ou "incerto" (a diferença cabe na sorte: bootstrap por semanas com o nível
`report.significance_level`). As respostas e a nota saem daqui; os textos, do front-end (app/web/score.js).

Fonte (`fonte`): "uso" = todos os candles depois do treino, quando já há `performance.verdict_min_weeks` semanas; antes
disso, "testes" = a referência fora da amostra da versão (holdout ou retreino); sem nenhuma das duas, None (sem nota).
No GOLD D1 a "semana" é o mês (ncp.training.run_baselines.periods): 4 = 4 meses depois do treino.
"""
YES, NO, UNSURE = "sim", "nao", "incerto"
GOOD, WARN, BAD, NO_GRADE = "bem", "atencao", "mal", "sem_nota"
IN_USE, IN_TESTS = "uso", "testes"


def answer(rows: list[dict]) -> str:
    """Resposta da pergunta: "sim" só com todas as linhas; "parte" com algumas; sem nenhuma, "nao" se alguma é "nao"."""
    results = [r["resultado"] for r in rows]
    if not results:
        return UNSURE
    if all(x == YES for x in results):
        return YES
    if YES in results:
        return "parte"
    return NO if NO in results else UNSURE


def significance_result(diff: dict) -> str:
    """Diferença contra a linha de base (`significativo_melhor` / `significativo_pior`) -> resultado da linha."""
    return YES if diff.get("significativo_melhor") else NO if diff.get("significativo_pior") else UNSURE


def test_result(approved: bool, model: float | None, baseline: float | None) -> str:
    """Nos testes só ficou guardado se venceu com significância (`approved`); sem isso, perda maior ou igual à da
    linha de base = "nao" e perda menor = "incerto"."""
    if approved:
        return YES
    return NO if model is None or baseline is None or model >= baseline else UNSURE


test_result.__test__ = False   # nome em inglês começa com "test": não é um teste do pytest


def spread_result(c: dict, alpha: float) -> str:
    """Ganho líquido de spread por operação (`p_liquido` = fração das reamostragens em que ele NÃO é positivo)."""
    p = c.get("p_liquido")
    if p is not None and p == p:
        return YES if p < alpha else NO if p > 1 - alpha else UNSURE
    if c.get("taxa_acerto") is None or c.get("breakeven") is None:
        return UNSURE
    return NO if c["taxa_acerto"] <= c["breakeven"] else UNSURE     # sem teste guardado: nunca "sim"


def band_result(inside: float, ideal: float, tolerance: float) -> str:
    return YES if abs(inside - ideal) <= tolerance + 1e-9 else NO


def top_band(coverage: list[dict]) -> float | None:
    return min((c["cobertura"] for c in coverage), default=None)


def weeks_of(items) -> int:
    return max((i.get("semanas") or 0 for i in items), default=0)


def _card(source: str | None, weeks: int, need: int, questions: dict, grade: str) -> dict:
    return {"nota": grade, "fonte": source, "semanas": weeks, "semanas_minimas": need, "perguntas": questions}


# ---------------------------------------------------------------- direção
def direction_rows(report: dict, alpha: float) -> dict:
    """Linhas das 2 perguntas com os candles depois do treino."""
    hs = report["fontes"]["reconstruido"]["horizontes"]
    naive, spread = [], []
    for n, h in hs.items():
        if not h.get("n"):
            continue
        naive.append({"n": int(n), "valor": h["modelo"]["acerto"], "referencia": h["linha_de_base"]["acerto"],
                      "avaliados": h["n"], "resultado": significance_result(h["diferenca"])})
        band = top_band(h["cobertura"])
        spread += [_spread_row(int(n), c, alpha) for c in h["cobertura"] if c["cobertura"] == band and c["n"]]
    return {"chute": naive, "spread": spread}


def _spread_row(n: int, c: dict, alpha: float) -> dict:
    return {"n": n, "valor": c.get("taxa_acerto"), "referencia": c.get("breakeven"), "avaliados": c.get("n"),
            "pontos": c.get("pontos_liquidos_medio"), "faixa": c["cobertura"], "resultado": spread_result(c, alpha)}


def direction_test_rows(reference: dict, approved: bool, horizons, alpha: float) -> dict:
    """As mesmas linhas com a referência da versão. `valor`/`referencia` do chute ficam None nas versões anteriores a
    2026-12-12 (os testes não guardavam o acerto)."""
    m, b, cov = reference.get("metricas") or {}, reference.get("metricas_linha_de_base") or {}, reference.get("cobertura") or []
    naive = [{"n": n, "valor": m.get(f"acerto_n{n}"), "referencia": b.get(f"acerto_n{n}"), "avaliados": None,
              "resultado": test_result(approved, m.get(f"logloss_n{n}"), b.get(f"logloss_n{n}"))}
             for n in horizons if f"logloss_n{n}" in m]
    band = top_band(cov)
    spread = [_spread_row(int(c["horizonte"]), c, alpha)
              for c in sorted(cov, key=lambda c: c["horizonte"]) if c["cobertura"] == band]
    return {"chute": naive, "spread": spread}


def direction_grade(naive: str, spread: str, rows: list[dict]) -> str:
    """Pior que o chute em algum candle = mal; vence o chute e paga o spread em todos = bem; o resto = atenção."""
    if any(r["resultado"] == NO for r in rows):
        return BAD
    return GOOD if naive == YES and spread == YES else WARN


def direction_card(report: dict, tags: dict, proven_edge: bool, settings: dict) -> dict:
    alpha, need = settings["report"]["significance_level"], settings["performance"]["verdict_min_weeks"]
    hs = report["fontes"]["reconstruido"]["horizontes"]
    weeks = weeks_of(hs.values())
    source, rows = None, None
    if weeks >= need:
        source, rows = IN_USE, direction_rows(report, alpha)
    elif report.get("referencia"):
        edge = tags.get("retreino_vence_linhas_de_base", str(proven_edge)) == "True"
        rows = direction_test_rows(report["referencia"], edge, [int(n) for n in hs], alpha)
        source = IN_TESTS if rows["chute"] else None
    if source is None:
        return _card(None, weeks, need, {}, NO_GRADE)
    q = {k: {"resposta": answer(v), "linhas": v} for k, v in rows.items()}
    return _card(source, weeks, need, q, direction_grade(q["chute"]["resposta"], q["spread"]["resposta"], rows["chute"]))


# ---------------------------------------------------------------- formato do candle (faixas de preço)
def shape_rows(candles: dict, ideal: float, tolerance: float) -> dict:
    inside, error = [], []
    for n, c in candles.items():
        if not c.get("n"):
            continue
        inside.append({"n": int(n), "valor": c["dentro"], "referencia": ideal, "avaliados": c["n"],
                       "resultado": band_result(c["dentro"], ideal, tolerance)})
        error.append({"n": int(n), "valor": c["ganho"], "referencia": 0.0, "avaliados": c["n"],
                      "resultado": NO if c["saidas_piores"] else significance_result(c["diferenca"])})
    return {"dentro": inside, "erro": error}


def shape_test_rows(reference: dict, outputs: list[dict], approved: list[str], ideal: float, tolerance: float) -> dict:
    """`outputs`: as do relatório (saida, rotulo, n). Candle "sim" no erro = todas as saídas dele em `approved` (as que
    venceram nos testes; no critério da média, as dos candles em que a média das saídas venceu)."""
    m, b = reference.get("metricas") or {}, reference.get("metricas_linha_de_base") or {}
    inside, error = [], []
    for n in sorted({o["n"] for o in outputs}):
        outs = [o for o in outputs if o["n"] == n]
        labels = [o["rotulo"] for o in outs]
        if not all(f"pinball_{k}" in m and f"pinball_{k}" in b and f"dentro_faixa_{k}" in m for k in labels):
            continue
        ins = sum(m[f"dentro_faixa_{k}"] for k in labels) / len(labels)
        loss, base = sum(m[f"pinball_{k}"] for k in labels), sum(b[f"pinball_{k}"] for k in labels)
        inside.append({"n": n, "valor": ins, "referencia": ideal, "avaliados": None,
                       "resultado": band_result(ins, ideal, tolerance)})
        error.append({"n": n, "valor": 1 - loss / base, "referencia": 0.0, "avaliados": None,
                      "resultado": test_result(loss < base and all(o["saida"] in approved for o in outs), loss, base)})
    return {"dentro": inside, "erro": error}


def shape_grade(inside: str, error: str, rows: list[dict]) -> str:
    """Erra mais que o método simples em algum candle, ou fora do ideal em todos = mal; as 2 respostas "sim" = bem."""
    if any(r["resultado"] == NO for r in rows) or inside == NO:
        return BAD
    return GOOD if inside == YES and error == YES else WARN


def shape_card(report: dict, tags: dict, settings: dict) -> dict:
    perf = settings["performance"]
    tol, need = perf["band_tolerance"], perf["verdict_min_weeks"]
    ideal = report["quantis"][-1] - report["quantis"][0]
    candles = report["fontes"]["reconstruido"]["candles"]
    weeks = weeks_of(candles.values())
    source, rows = None, None
    if weeks >= need:
        source, rows = IN_USE, shape_rows(candles, ideal, tol)
    elif report.get("referencia"):
        shown = [o for o in report["saidas"] if o["aprovada"]]
        tag = next((tags[k] for k in ("retreino_saidas_aprovadas", "saidas_vencedoras_holdout", "saidas_aprovadas_holdout")
                    if k in tags), None)
        approved = tag.split(",") if tag is not None else [o["saida"] for o in shown if report["vantagem_comprovada"]]
        rows = shape_test_rows(report["referencia"], shown, approved, ideal, tol)
        source = IN_TESTS if rows["erro"] else None
    if source is None:
        return _card(None, weeks, need, {}, NO_GRADE) | {"tolerancia": tol}
    q = {k: {"resposta": answer(v), "linhas": v} for k, v in rows.items()}
    grade = shape_grade(q["dentro"]["resposta"], q["erro"]["resposta"], rows["erro"])
    return _card(source, weeks, need, q, grade) | {"tolerancia": tol}
