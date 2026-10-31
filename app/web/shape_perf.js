/* Guia Desempenho — formato do candle (máxima, mínima e amplitude do próximo candle), fora da amostra.
   Alterna com a seção de direção (perf.js) pelo seletor "Modelo"; a fonte (reconstruído/registrado) é a mesma. */
(() => {
  "use strict";
  const LWC = window.LightweightCharts;
  const $ = (id) => document.getElementById(id);
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  // cor = componente (máxima, mínima, amplitude), igual em todos os candles: slots categóricos validados (os dos horizontes)
  const C = { surface: css("--surface"), muted: css("--muted"), grid: css("--grid"), axis: css("--axis"),
    comp: { maxima: css("--h1"), minima: css("--h2"), amplitude: css("--h3") } };
  const COMP = { maxima: "Máxima", minima: "Mínima", amplitude: "Amplitude" };

  const num = (v, d) => (v === null || v === undefined ? "—" : v.toLocaleString("pt-BR", { minimumFractionDigits: d, maximumFractionDigits: d }));
  const signed = (v, d) => (v === null || v === undefined ? "—" : `${v > 0 ? "+" : v < 0 ? "−" : ""}${num(Math.abs(v), d)}`);
  const pct = (v, d = 1) => (v === null || v === undefined ? "—" : `${num(v * 100, d)}%`);
  const int = (v) => (v === null || v === undefined ? "—" : v.toLocaleString("pt-BR"));
  const dt = (s) => { if (!s) return "—"; const [d, t] = s.split(" "); const [Y, M, D] = d.split("-"); return `${D}/${M}/${Y}${t ? " " + t.slice(0, 5) : ""}`; };
  const status = (cls, icon, text, title = "") => `<span class="status ${cls}" title="${title}"><span class="ic">${icon}</span>${text}</span>`;

  const state = { model: "direcao", source: "reconstruido", horizon: 1, report: null, stale: true, loading: false, evo: null, evoSeries: {} };
  try { state.model = localStorage.getItem("ncp.perfModel") || "direcao"; } catch { /* sem storage */ }

  const info = (o) => state.report.saidas.find((s) => s.saida === o) ?? {};
  const horizonsAll = () => [...new Set(state.report.saidas.map((s) => s.n))].sort((a, b) => a - b);
  const outputs = () => state.report.saidas.filter((s) => s.n === state.horizon).map((s) => s.saida);   // as do candle escolhido
  const labelOf = (o) => info(o).rotulo ?? o;   // "maxima_n1" (sufixo das métricas)
  const colorOf = (o) => C.comp[info(o).componente] ?? C.muted;
  const nameOf = (o) => `${COMP[info(o).componente] ?? o}${info(o).n > 1 ? ` (+${info(o).n})` : ""}`;
  const oname = (o) => `<span class="hname"><span class="swatch" style="background:${colorOf(o)}"></span>${nameOf(o)}</span>`
    + (info(o).aprovada === false ? `<span class="ci" title="Não venceu todas as linhas de base no holdout: o app não mostra esta saída">não aprovada no holdout</span>` : "");

  function recipeLabel(r) {
    if (!r) return "—";
    const [head, rest] = r.split("__");
    const names = { lightgbm: "LightGBM (quantis)", quantil_constante: "Quantis constantes", amplitude_anterior: "Amplitude do candle anterior",
      amplitude_media: "Amplitude média recente", amplitude_hora: "Sazonal: mesma hora nos dias anteriores" };
    const weight = rest === "sem_peso" ? "sem peso" : rest.replace(/^window_(\d+)m$/, "janela $1 meses").replace(/^half_life_(\d+)m$/, "meia-vida $1 meses");
    return `${names[head] ?? head} · ${weight}`;
  }

  // ------------------------------------------------------------------ seletor de modelo / fonte / abas
  const perfVisible = () => !$("view-perf").hidden;
  const active = () => state.model === "formato";
  function applyModel() {
    document.querySelectorAll(".seg-btn[data-model]").forEach((b) => {
      const on = b.dataset.model === state.model; b.classList.toggle("active", on); b.setAttribute("aria-checked", on);
    });
    $("perf-dir").hidden = active();
    $("perf-shape").hidden = !active();
    $("perf-updated").hidden = active();
    $("sp-updated").hidden = !active();
    if (active() && perfVisible()) { if (state.stale) load(); else render(); }
  }
  document.querySelectorAll(".seg-btn[data-model]").forEach((b) => b.addEventListener("click", () => {
    state.model = b.dataset.model;
    try { localStorage.setItem("ncp.perfModel", state.model); } catch { /* sem storage */ }
    applyModel();
  }));
  document.querySelectorAll(".seg-btn[data-source]").forEach((b) => b.addEventListener("click", () => {
    state.source = b.dataset.source;
    if (active()) render();
  }));
  document.querySelectorAll(".tab[data-view]").forEach((t) => t.addEventListener("click", () => {
    if (perfVisible() && active()) { if (state.stale) load(); else render(); }
  }));

  let timer = null;
  window.addEventListener("ncp:event", (e) => {
    if (!["closed", "candle_prediction", "candle_predictions_updated"].includes(e.detail.type)) return;
    state.stale = true;
    if (perfVisible() && active()) { clearTimeout(timer); timer = setTimeout(load, 1500); }
  });

  async function load() {
    if (state.loading) return;
    state.loading = true;
    $("sp-body").classList.add("loading");
    $("sp-updated").textContent = "calculando…";
    try {
      const inst = new URLSearchParams(location.search).get("instrumento");
      const r = await fetch(`/api/shape_performance${inst ? `?instrumento=${encodeURIComponent(inst)}` : ""}`).then((x) => x.json());
      if (!r.ok) throw new Error(r.error || "erro ao calcular");
      state.report = r;
      state.stale = false;
      $("sp-error").hidden = true;
      $("sp-body").hidden = false;
      render();
    } catch (e) {
      $("sp-error").hidden = false;
      $("sp-error").innerHTML = `<div>Não foi possível calcular o desempenho do formato do candle: ${e.message}</div>`;
      if (!state.report) $("sp-body").hidden = true;
      $("sp-updated").textContent = "";
    } finally {
      state.loading = false;
      $("sp-body").classList.remove("loading");
    }
  }

  // ------------------------------------------------------------------ render
  const src = () => state.report.fontes[state.source];

  function renderHorizons() {
    const hs = horizonsAll();
    if (!hs.includes(state.horizon)) state.horizon = hs[0];
    $("sp-hfilter").hidden = hs.length < 2;
    $("sp-horizons").innerHTML = hs.map((n) => `<button class="seg-btn${n === state.horizon ? " active" : ""}" role="radio"
      aria-checked="${n === state.horizon}" data-h="${n}">${n === 1 ? "Próximo candle" : `+${n} candles`}</button>`).join("");
    $("sp-horizons").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => { state.horizon = Number(b.dataset.h); render(); }));
  }

  function render() {
    const r = state.report;
    if (!r) return;
    renderHorizons();
    $("sp-updated").textContent = `dados até ${dt(r.dados_ate)} · ${int(r.previsoes.reconstruido)} previsões reconstruídas · ${int(r.previsoes.registrado)} registradas ao vivo`;
    renderSummary(r);
    renderMetrics(r);
    renderEvolution();
    renderCalibration(r);
  }

  function renderSummary(r) {
    $("sp-model-sub").textContent = `v${r.versao}`;
    const sk = r.skew;
    const skew = sk.ok === null ? status("idle", "–", "sem previsões ao vivo para comparar")
      : sk.ok ? status("good", "✓", `ok · ${int(sk.n)} candles comparados`, `diferença máxima ${sk.max_diff}`)
        : status("bad", "✗", `ao vivo ≠ reconstruída (máx. ${num(sk.max_diff, 6)})`, "As previsões gravadas ao vivo diferem das recalculadas com a base inteira: verifique as features ao vivo.");
    const ref = r.referencia;
    const link = !r.mlflow_link ? "—"
      : r.mlflow_online ? `<a href="${r.mlflow_link}" target="_blank" rel="noopener">abrir run no MLflow ↗</a>`
        : `MLflow desligado<small>rode scripts\\start_mlflow.bat para abrir a run</small>`;
    $("sp-facts").innerHTML = [
      ["Receita", `${recipeLabel(r.receita)}<small>quantis ${r.quantis.map((q) => pct(q, 0)).join(" · ")}</small>`],
      ["Treinado até", dt(r.treinado_ate) + "<small>só candles depois disso entram aqui</small>"],
      ["Calibração da faixa", `${r.calibracao_periodo ?? "—"}<small>meses usados para ajustar a largura da faixa</small>`],
      ["Vantagem sobre as linhas de base", edge(r)],
      ["Linha de base comparada", recipeLabel(r.linha_de_base) + "<small>treinada só com dados até o treino do modelo</small>"],
      ["Checagem de skew treino × ao vivo", skew],
      ["Referência", ref ? ref.origem : "indisponível<small>ligue o MLflow e reinicie o app</small>"],
      ["Run de referência", link],
    ].map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("");
  }

  function edge(r) {
    if (r.vantagem_comprovada) return status("good", "✓", "comprovada no holdout");
    const rejected = r.saidas.filter((s) => !s.aprovada);
    if (rejected.length < r.saidas.length)   // aprovação parcial: o app só mostra as saídas aprovadas
      return status("good", "✓", "comprovada nas saídas mostradas") + `<small>não aprovada(s), não mostrada(s): ${rejected.map((s) => nameOf(s.saida)).join(", ")}</small>`;
    return status("warn", "⚠", "não comprovada");
  }

  function verdict(d, weeks) {
    if (!d) return status("idle", "–", "sem dados");
    if (d.p_valor === null) return status("idle", "–", `${weeks} semana: sem intervalo ainda`, "O bootstrap por semanas precisa de pelo menos 2 semanas.");
    if (d.significativo_melhor) return status("good", "✓", "melhor (significativo)");
    if (d.significativo_pior) return status("bad", "✗", "pior (significativo)");
    return status("idle", "–", "sem diferença significativa");
  }

  function renderMetrics(r) {
    const ref = r.referencia, ss = src().saidas;
    const total = Object.values(ss).reduce((a, s) => a + s.n, 0);
    $("sp-metrics-sub").textContent = state.source === "reconstruido" ? "todos os candles fechados depois do treino" : "previsões mostradas ao vivo";
    const head = `<thead><tr><th>Saída</th><th>Avaliados</th><th>Pinball modelo</th><th>Pinball linha de base</th>
      <th>Diferença [IC 95%]</th><th>Resultado</th><th>Dentro da faixa</th><th>Erro da mediana</th><th>Largura da faixa</th>
      <th title="${ref?.origem ?? ""}">Referência: pinball modelo · base · dentro</th></tr></thead>`;
    if (!total) {
      $("sp-metrics").innerHTML = head + `<tbody><tr><td colspan="10" class="sub">Ainda não há candles com resultado conhecido depois de ${dt(r.treinado_ate)}${state.source === "registrado" ? " entre as previsões registradas ao vivo" : ""}. O resultado aparece quando o candle seguinte fecha (na mesma semana).</td></tr></tbody>`;
      return;
    }
    $("sp-metrics").innerHTML = head + "<tbody>" + outputs().map((o) => {
      const s = ss[o], lab = labelOf(o);
      if (!s?.n) return `<tr><td>${oname(o)}</td><td>0</td><td colspan="8" class="sub">sem resultados ainda</td></tr>`;
      const m = s.modelo, b = s.linha_de_base, d = s.diferenca;
      const ci = d.ic95_inf === null ? "" : `<span class="ci">[${signed(d.ic95_inf, 5)}; ${signed(d.ic95_sup, 5)}]</span>`;
      const rm = ref?.metricas?.[`pinball_${lab}`], rb = ref?.metricas_linha_de_base?.[`pinball_${lab}`], rd = ref?.metricas?.[`dentro_faixa_${lab}`];
      return `<tr><td>${oname(o)}</td><td>${int(s.n)} <span class="ci">${s.semanas} sem.</span></td>
        <td>${num(m.pinball, 5)}</td><td>${num(b.pinball, 5)}</td><td>${signed(d.diff_media, 5)}${ci}</td><td>${verdict(d, s.semanas)}</td>
        <td>${pct(m.dentro_faixa)} <span class="ci">base ${pct(b.dentro_faixa)}</span></td>
        <td>${num(m.erro_mediana_pts, 1)} pts <span class="ci">base ${num(b.erro_mediana_pts, 1)}</span></td>
        <td>${num(m.largura_pts, 1)} pts <span class="ci">base ${num(b.largura_pts, 1)}</span></td>
        <td class="sub">${num(rm, 5)} · ${num(rb, 5)} · ${pct(rd)}</td></tr>`;
    }).join("") + "</tbody>";
  }

  // ------------------------------------------------------------------ evolução (Lightweight Charts)
  function ensureEvoChart() {
    if (state.evo) return;
    state.evo = LWC.createChart($("sp-evo-chart"), {
      autoSize: true,
      layout: { background: { type: "solid", color: C.surface }, textColor: C.muted, fontFamily: "system-ui, -apple-system, 'Segoe UI', sans-serif", fontSize: 12, attributionLogo: true },
      grid: { vertLines: { visible: false }, horzLines: { color: C.grid } },
      rightPriceScale: { borderColor: C.axis },
      timeScale: { borderColor: C.axis },
      crosshair: { mode: LWC.CrosshairMode.Magnet, vertLine: { color: C.axis, labelBackgroundColor: "#383835" }, horzLine: { color: C.axis, labelBackgroundColor: "#383835" } },
      localization: { locale: "pt-BR", priceFormatter: (p) => signed(p, 4) },
      handleScroll: false, handleScale: false,
    });
    state.evo.subscribeCrosshairMove((param) => legendEvo(param.time ? param.seriesData : null));
  }

  function series(o) {
    if (!state.evoSeries[o]) {
      state.evoSeries[o] = state.evo.addSeries(LWC.LineSeries, { color: colorOf(o), lineWidth: 2, title: nameOf(o), priceLineVisible: false,
        crosshairMarkerRadius: 4, crosshairMarkerBorderColor: C.surface, crosshairMarkerBorderWidth: 2,
        autoscaleInfoProvider: (orig) => {   // o zero (empate com a linha de base) sempre visível
          const r = orig();
          return r && { ...r, priceRange: { minValue: Math.min(0, r.priceRange.minValue), maxValue: Math.max(0, r.priceRange.maxValue) } };
        } });
      state.evoSeries[o].createPriceLine(   // zero em cada série: as de outro candle ficam ocultas
        { price: 0, color: C.axis, lineWidth: 1, lineStyle: LWC.LineStyle.Solid, axisLabelVisible: false });
    }
    return state.evoSeries[o];
  }

  function legendEvo(seriesData) {
    const evo = src().evolucao;
    $("sp-evo-legend").innerHTML = outputs().map((o) => {
      const pts = evo[o] ?? [];
      const v = seriesData ? seriesData.get(state.evoSeries[o])?.value : pts[pts.length - 1]?.value;
      return `<span><span class="line" style="background:${colorOf(o)}"></span>${nameOf(o)} <b>${v === undefined ? "—" : signed(v, 5)}</b></span>`;
    }).join("");
  }

  function renderEvolution() {
    const evo = src().evolucao;
    const any = outputs().some((o) => (evo[o] ?? []).length);
    $("sp-evo-empty").hidden = any;
    $("sp-evo-chart").hidden = !any;
    if (!any) {
      $("sp-evo-empty").innerHTML = "<div>Sem semanas avaliadas ainda.</div>";
      $("sp-evo-legend").innerHTML = "";
      $("sp-evo-table").innerHTML = "";
      return;
    }
    if (!perfVisible() || !active()) return;
    ensureEvoChart();
    for (const s of Object.keys(state.evoSeries)) state.evoSeries[s].applyOptions({ visible: false });   // outro candle
    for (const o of outputs()) {
      const pts = evo[o] ?? [];
      series(o).applyOptions({ visible: true, pointMarkersVisible: pts.length < 3 });   // 1–2 semanas: mostra os pontos
      series(o).setData(pts.map((p) => ({ time: p.time, value: p.value })));
    }
    state.evo.timeScale().fitContent();
    legendEvo(null);
    const weeks = [...new Set(outputs().flatMap((o) => (evo[o] ?? []).map((p) => p.time)))].sort();
    const val = (o, w) => (evo[o] ?? []).find((p) => p.time === w)?.value;
    $("sp-evo-table").innerHTML = `<thead><tr><th>Semana (início)</th>${outputs().map((o) => `<th>${nameOf(o)}</th>`).join("")}</tr></thead><tbody>` +
      weeks.map((w) => `<tr><td>${dt(w)}</td>${outputs().map((o) => `<td>${signed(val(o, w), 5)}</td>`).join("")}</tr>`).join("") + "</tbody>";
  }

  // ------------------------------------------------------------------ calibração (tabela)
  function renderCalibration(r) {
    const ss = src().saidas, qs = r.quantis, ref = r.referencia?.metricas;
    const lo = qs[0], hi = qs[qs.length - 1];
    const head = `<thead><tr><th>Saída</th>${qs.map((q) => `<th>Abaixo do quantil ${pct(q, 0)}<span class="ci">ideal ${pct(q, 0)}</span></th>`).join("")}
      <th>Dentro da faixa<span class="ci">ideal ${pct(hi - lo, 0)}</span></th><th title="${r.referencia?.origem ?? ""}">Referência: dentro</th></tr></thead>`;
    $("sp-cal").innerHTML = head + "<tbody>" + outputs().map((o) => {
      const s = ss[o], lab = labelOf(o);
      if (!s?.n) return `<tr><td>${oname(o)}</td><td colspan="${qs.length + 2}" class="sub">sem resultados ainda</td></tr>`;
      const m = s.modelo;
      return `<tr><td>${oname(o)}</td>${qs.map((q) => `<td>${pct(m[`abaixo_q${q}`])}</td>`).join("")}
        <td>${pct(m.dentro_faixa)}</td><td class="sub">${pct(ref?.[`dentro_faixa_${lab}`])}</td></tr>`;
    }).join("") + "</tbody>";
  }

  applyModel();
})();
