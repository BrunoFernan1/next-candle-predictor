"""Front-end (app/web): a página e os scripts continuam em sincronia (sem navegador)."""
import re

from fastapi.testclient import TestClient

from ncp.live.server import WEB_DIR, create_app
from tests.test_live import engine, fake_model  # noqa: F401  (fixture)

SCRIPTS = ("common.js", "app.js", "score.js", "perf.js", "shape_perf.js")


def test_every_element_the_scripts_look_up_exists_in_the_page():
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    ids = set(re.findall(r'\bid="([^"]+)"', html))
    for name in SCRIPTS:      # elementos que os próprios scripts criam (ex.: a contagem regressiva)
        ids |= set(re.findall(r'\bid="([^"$]+)"', (WEB_DIR / name).read_text(encoding="utf-8")))
    for name in SCRIPTS:
        used = set(re.findall(r'\$\("([^"]+)"\)', (WEB_DIR / name).read_text(encoding="utf-8")))
        assert used <= ids, f"{name}: ids ausentes na página: {sorted(used - ids)}"
    for name in SCRIPTS:
        assert f'src="/static/{name}"' in html


def test_page_and_scripts_are_served(engine):
    with TestClient(create_app(start_feed=False, model=fake_model(), engine=engine)) as client:
        page = client.get("/")
        assert page.status_code == 200 and "Camadas" in page.text
        for name in SCRIPTS + ("style.css",):
            assert client.get(f"/static/{name}").status_code == 200


def test_chart_has_no_volume_and_no_text_above_the_plot():
    js = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    assert "HistogramSeries" not in js                       # sem volume
    card = html[html.index('class="chart-card"'):html.index('class="card log-card"')]   # o cartão do gráfico, sem o log
    assert card.index('id="chart"') < card.index("chart-tools")   # só o gráfico e, por cima dele, o botão Camadas
    assert "readout" not in card and "legend" not in card


def test_status_carries_the_direction_verdict_from_the_model_reference():
    from ncp.live.server import model_info, utility_of
    cov = [{"horizonte": n, "cobertura": c, "taxa_acerto": 0.5 + c / 10, "breakeven": 0.7, "pontos_liquidos_medio": -40.0}
           for n in (2, 1) for c in (0.1, 0.2, 0.3)]
    u = utility_of({"origem": "retreino: 24 folds", "cobertura": cov})
    assert u["faixa"] == 0.1 and u["origem"] == "retreino: 24 folds"
    assert [(h["n"], h["acerto"], h["breakeven"]) for h in u["horizontes"]] == [(1, 0.51, 0.7), (2, 0.51, 0.7)]
    assert utility_of(None) is None and utility_of({"cobertura": []}) is None
    m = fake_model()
    assert model_info(m, None)["utility"] is None                     # cópia sem referência (MLflow desligado)
    m.reference = {"origem": "holdout", "cobertura": cov}
    assert model_info(m, None)["utility"]["horizontes"][0]["n"] == 1
    assert model_info(None, "sem modelo", disabled=True) == {"ok": False, "error": "sem modelo", "disabled": True}
    assert model_info(None, "falhou") == {"ok": False, "error": "falhou"}


def test_browser_never_mixes_a_new_page_with_old_cached_scripts(engine):
    """Depois de uma atualização, F5 trazia a página nova com o app.js velho do cache (gráfico vazio)."""
    with TestClient(create_app(start_feed=False, model=fake_model(), engine=engine)) as client:
        page = client.get("/")
        assert page.headers["cache-control"] == "no-cache"
        urls = re.findall(r'(?:src|href)="(/static/[^"]+)"', page.text)
        assert len(urls) == len(SCRIPTS) + 2                     # + biblioteca do gráfico e style.css
        for url in urls:
            assert re.search(r"\?v=\d+$", url), url             # versão = data do arquivo
            asset = client.get(url)
            assert asset.status_code == 200 and asset.headers["cache-control"] == "no-cache"
            again = client.get(url, headers={"if-none-match": asset.headers["etag"]})
            assert again.status_code == 304                     # sem mudança: revalida sem baixar de novo


def test_start_up_failures_are_shown_on_the_page_and_bad_preferences_fall_back():
    common = (WEB_DIR / "common.js").read_text(encoding="utf-8")
    app = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    assert '"error"' in common and '"unhandledrejection"' in common and "A página não terminou de carregar" in common
    assert "window.NCP.ready()" in app                                    # depois de iniciada, erros só no console
    assert not re.search(r'store\.get\("ncp\.(dir|struct|shape|hist|log)"', app)   # preferências lidas com tipo conferido


def test_moving_averages_are_layers_on_by_default():
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    app = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    assert 'data-ma="ema"' in html and 'data-ma="sma"' in html and 'data-k="ema"' not in html
    assert 'savedList("ncp.ma", ["ema", "sma"])' in app                   # EMA e SMA ligadas por padrão
    assert 'savedList("ncp.shape", ["next", "past"])' in app             # faixas dos próximos candles e anteriores
    assert 'savedBool("ncp.shape_past_padrao", false)' in app            # liga as anteriores 1x para quem já tinha salvo
    assert "--sma: #ff9810" in (WEB_DIR / "style.css").read_text(encoding="utf-8")


def test_log_sits_under_the_chart_and_hit_rate_under_the_prediction_block():
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    app = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    col = html[html.index('class="chart-col"'):html.index("<aside")]
    assert col.index('class="chart-card"') < col.index('id="log-card"')      # log abaixo do gráfico, fora do painel
    side = html[html.index("<aside"):html.index("</aside>")]
    assert "log-card" not in side and "hist-card" not in side
    assert side.index('id="pred-card"') < side.index('id="hit-card"')        # taxa de acerto logo abaixo de Previsão
    assert "const HIT_WINDOW = 20;" in app and "const LOG_ROWS = 10;" in app  # números pedidos pelo usuário
    assert '<details class="card log-card" id="log-card">' in html and "ncp.log" not in app   # sempre começa fechado
    assert 'section("Estrutura"' not in app                                   # caixa flutuante sem a parte de estrutura
    hit = html[html.index('id="hit-card"'):html.index("</aside>")]
    assert "Taxa de Acerto (últimas 20 previsões)" in hit
    assert "predFoot(" in app[app.index("function renderHitRate"):app.index("function renderLog")]   # vereditos no bloco
    assert "% <small>(${k}/${m})</small>" in app                               # formato "50% (10/20)"


def test_side_menu_holds_brand_and_tabs_and_header_centers_the_asset_switch():
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    css = (WEB_DIR / "style.css").read_text(encoding="utf-8")
    nav = html[html.index('<nav class="sidenav"'):html.index("</nav>")]
    assert "Next Candle" in nav and 'data-view="view-chart"' in nav and 'data-view="view-perf"' in nav
    assert 'id="nav-toggle"' in nav and nav.count('class="nav-ico"') == 3   # Gráfico, Desempenho e recolher
    header = html[html.index('<header class="topbar">'):html.index("</header>")]
    assert "brand" not in header and 'class="top-left"' in header and 'id="inst-switch"' in header
    assert "grid-template-columns: 1fr auto 1fr" in css                     # ativo no centro do cabeçalho
    assert "stroke: #fff" in css and ".nav-collapsed .nav-label { display: none; }" in css


def test_performance_tab_opens_with_the_grades_and_keeps_the_jargon_in_the_details():
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    score = (WEB_DIR / "score.js").read_text(encoding="utf-8")
    css = (WEB_DIR / "style.css").read_text(encoding="utf-8")
    perf = html[html.index('id="view-perf"'):html.index("</main>", html.index('id="view-perf"'))]
    front, details = perf[:perf.index('id="perf-more"')], perf[perf.index('id="perf-more"'):]
    assert 'id="score-dir"' in front and 'id="score-shape"' in front
    assert '<details class="card perf-more" id="perf-more">' in html                    # começa fechado
    for moved in ('data-model="direcao"', 'data-source="registrado"', 'id="perf-metrics"', 'id="sp-metrics"', 'id="perf-facts"'):
        assert moved in details and moved not in front
    for jargon in ("log-loss", "pinball", "AUC", "Brier", "bootstrap", "breakeven", "holdout", "quantil "):
        assert jargon not in front and jargon not in score, jargon                       # a nota fala a língua do usuário
    for words in ("Indo bem", "Atenção", "Indo mal", "Sem certeza"):
        assert words in score
    assert "--h: clamp(150px" in css                                                     # colunas altas (pedido do usuário)


def test_model_in_use_comes_first_in_the_details_and_the_accumulated_chart_is_gone():
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    assert "Evolução da diferença" not in html and "evo-chart" not in html
    direction, shape = html[html.index('id="perf-dir"'):html.index('id="perf-shape"')], html[html.index('id="perf-shape"'):]
    assert direction.index('id="perf-facts"') < direction.index('id="perf-metrics"')
    assert shape.index('id="sp-facts"') < shape.index('id="sp-hfilter"') < shape.index('id="sp-metrics"')   # acima do filtro de candle


def test_simple_direction_rule_has_no_arrows_and_daily_reports_speak_of_months():
    app, score, common = ((WEB_DIR / f).read_text(encoding="utf-8") for f in ("app.js", "score.js", "common.js"))
    assert "layers.dir && !simpleRule() ? state.predByTime" in app            # sem setas no gráfico
    assert "!simpleRule() && h.band !== null" in app                         # nem contorno da faixa mais confiante
    assert "só para acompanhar" in app and "sempre prevê ${m.always}" in app
    assert "Mês a mês" in common and "Semana a semana" in common and "period(r)" in score
    assert "o spread e o swap" in score
