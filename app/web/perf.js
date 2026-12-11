/* Guia Desempenho — métricas do champion fora da amostra (somente leitura). */
(() => {
  "use strict";
  const LWC = window.LightweightCharts;
  const $ = (id) => document.getElementById(id);
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const C = { surface: css("--surface"), muted: css("--muted"), grid: css("--grid"), axis: css("--axis"),
    text: css("--text-secondary"), h: { 1: css("--h1"), 2: css("--h2"), 3: css("--h3") } };
  const HLABEL = { 1: "+1 candle", 2: "+2 candles", 3: "+3 candles" };

  const num = (v, d) => (v === null || v === undefined ? "—" : v.toLocaleString("pt-BR", { minimumFractionDigits: d, maximumFractionDigits: d }));
  const signed = (v, d) => (v === null || v === undefined ? "—" : `${v > 0 ? "+" : v < 0 ? "−" : ""}${num(Math.abs(v), d)}`);
  const pct = (v, d = 1) => (v === null || v === undefined ? "—" : `${num(v * 100, d)}%`);
  const int = (v) => (v === null || v === undefined ? "—" : v.toLocaleString("pt-BR"));
  const pad = (n) => String(n).padStart(2, "0");
  const dt = (s) => { if (!s) return "—"; const [d, t] = s.split(" "); const [Y, M, D] = d.split("-"); return `${D}/${M}/${Y}${t ? " " + t.slice(0, 5) : ""}`; };
  const status = (cls, icon, text, title = "") => `<span class="status ${cls}" title="${title}"><span class="ic">${icon}</span>${text}</span>`;
  const hname = (n) => `<span class="hname"><span class="swatch" style="background:${C.h[n]}"></span>${HLABEL[n] ?? "+" + n}</span>`;

  function recipeLabel(r) {
    if (!r) return "—";
    const [head, rest] = r.split("__");
    if (head === "rede") { const [arch, L, h] = rest.split("_"); return `Rede ${arch.toUpperCase()} · ${L.slice(1)} candles · ${h.slice(1)} unidades`; }
    const names = { random_forest: "RandomForest", lightgbm: "LightGBM", taxa_constante: "Taxa constante", persistencia: "Persistência" };
    const weight = rest === "sem_peso" ? "sem peso" : rest.replace(/^window_(\d+)m$/, "janela $1 meses").replace(/^half_life_(\d+)m$/, "meia-vida $1 meses");
    return `${names[head] ?? head} · ${weight}`;
  }

  const state = { source: "reconstruido", report: null, stale: true, loading: false, evo: null, evoSeries: {} };

  // ------------------------------------------------------------------ abas
  const tabs = [...document.querySelectorAll(".tab[data-view]")];
  const perfVisible = () => !$("view-perf").hidden;
  tabs.forEach((tab) => tab.addEventListener("click", () => {
    tabs.forEach((t) => { const on = t === tab; t.classList.toggle("active", on); t.setAttribute("aria-selected", on); $(t.dataset.view).hidden = !on; });
    if (perfVisible() && state.stale) load();
    if (perfVisible() && state.report) renderEvolution();   // o gráfico precisa estar visível para medir o tamanho
    history.replaceState(null, "", location.pathname + location.search + (perfVisible() ? "#desempenho" : ""));
  }));
  if (location.hash === "#desempenho") tabs.find((t) => t.dataset.view === "view-perf")?.click();
  document.querySelectorAll(".seg-btn[data-source]").forEach((b) => b.addEventListener("click", () => {
    state.source = b.dataset.source;
    document.querySelectorAll(".seg-btn[data-source]").forEach((x) => { const on = x === b; x.classList.toggle("active", on); x.setAttribute("aria-checked", on); });
    render();
  }));

  // ------------------------------------------------------------------ dados
  let timer = null;
  window.addEventListener("ncp:event", (e) => {
    if (!["closed", "prediction", "predictions_updated"].includes(e.detail.type)) return;
    state.stale = true;
    if (perfVisible()) { clearTimeout(timer); timer = setTimeout(load, 1500); }
  });

  async function load() {
    if (state.loading) return;
    state.loading = true;
    $("perf-body").classList.add("loading");   // mantém o conteúdo anterior durante a atualização
    $("perf-updated").textContent = "calculando…";
    try {
      const inst = new URLSearchParams(location.search).get("instrumento");
      const r = await fetch(`/api/performance${inst ? `?instrumento=${encodeURIComponent(inst)}` : ""}`).then((x) => x.json());
      if (!r.ok) throw new Error(r.error || "erro ao calcular");
      state.report = r;
      state.stale = false;
      $("perf-error").hidden = true;
      $("perf-body").hidden = false;
      render();
    } catch (e) {
      $("perf-error").hidden = false;
      $("perf-error").innerHTML = `<div>Não foi possível calcular o desempenho: ${e.message}</div>`;
      if (!state.report) $("perf-body").hidden = true;
      $("perf-updated").textContent = "";
    } finally {
      state.loading = false;
      $("perf-body").classList.remove("loading");
    }
  }

  // ------------------------------------------------------------------ render
  const src = () => state.report.fontes[state.source];
  const horizons = () => Object.keys(state.report.fontes.reconstruido.horizontes).map(Number);

  function render() {
    const r = state.report;
    if (!r) return;
    const counts = r.previsoes;
    $("perf-updated").textContent = `dados até ${dt(r.dados_ate)} · ${int(counts.reconstruido)} previsões reconstruídas · ${int(counts.registrado)} registradas ao vivo`;
    renderVerdict(r);
    renderSummary(r);
    renderMetrics(r);
    renderEvolution();
    renderCalibration();
    renderCoverage(r);
  }

  function renderSummary(r) {
    $("perf-model-sub").textContent = `v${r.versao}`;
    const sk = r.skew;
    const skew = sk.ok === null ? status("idle", "–", "sem previsões ao vivo para comparar")
      : sk.ok ? status("good", "✓", `ok · ${int(sk.n)} candles comparados`, `diferença máxima ${sk.max_diff}`)
        : status("bad", "✗", `ao vivo ≠ reconstruída (máx. ${num(sk.max_diff, 4)})`, "As previsões gravadas ao vivo diferem das recalculadas com a base inteira: verifique as features ao vivo.");
    const ref = r.referencia;
    const link = !r.mlflow_link ? "—"
      : r.mlflow_online ? `<a href="${r.mlflow_link}" target="_blank" rel="noopener">abrir run no MLflow ↗</a>`
        : `MLflow desligado<small>rode scripts\\start_mlflow.bat para abrir a run</small>`;
    $("perf-facts").innerHTML = [
      ["Receita", recipeLabel(r.receita)],
      ["Treinado até", dt(r.treinado_ate), "Só candles fechados depois disso entram nas métricas desta guia."],
      ["Vantagem no holdout", r.vantagem_comprovada ? status("good", "✓", "comprovada") : status("warn", "⚠", "não comprovada"),
        "Venceu todas as linhas de base em log-loss no walk-forward e no holdout, com significância."],
      ["Linha de base comparada", recipeLabel(r.linha_de_base), "Treinada só com dados até o treino do modelo."],
      ["Skew treino × ao vivo", skew, "Previsões gravadas ao vivo comparadas com as recalculadas agora."],
      ["Referência", ref ? ref.origem : "indisponível<small>ligue o MLflow e reinicie o app</small>"],
      ["Run do modelo", link],
    ].map(([k, v, hint]) => `<div><dt${hint ? ` title="${hint}"` : ""}>${k}</dt><dd>${v}</dd></div>`).join("");
  }

  // ------------------------------------------------------------------ veredito: contra a linha de base e acerto x breakeven
  const item = (cls, icon, label, text) => `<span class="v-item ${cls}"><span class="ic">${icon}</span>${label} <small>${text}</small></span>`;
  function renderVerdict(r) {
    const hs = src().horizontes, ns = horizons(), el = $("perf-verdict");
    const n = ns.reduce((a, k) => a + (hs[k]?.n ?? 0), 0);
    const where = state.source === "reconstruido" ? "fora da amostra" : "ao vivo";
    if (!n) {
      el.className = "card verdict idle";
      el.innerHTML = `<div class="v-head"><b><span class="ic">–</span>Ainda sem candles com resultado ${where}</b></div>`;
      return;
    }
    const weeks = Math.max(...ns.map((k) => hs[k]?.semanas ?? 0));
    const vsBase = ns.map((k) => {
      const d = hs[k]?.diferenca;
      if (!hs[k]?.n || !d) return ["idle", item("idle", "–", `+${k}`, "sem resultados")];
      if (d.p_valor === null) return ["noci", item("idle", "–", `+${k}`, "sem intervalo ainda")];
      if (d.significativo_melhor) return ["good", item("good", "✓", `+${k}`, "melhor")];
      if (d.significativo_pior) return ["bad", item("bad", "✗", `+${k}`, "pior")];
      return ["idle", item("idle", "–", `+${k}`, "sem diferença")];
    });
    const covs = ns.flatMap((k) => hs[k]?.cobertura ?? []);
    const band = covs.length ? Math.min(...covs.map((c) => c.cobertura)) : null;
    const util = ns.map((k) => {
      const c = (hs[k]?.cobertura ?? []).find((x) => Math.abs(x.cobertura - band) < 1e-9);
      if (!c?.n) return ["idle", item("idle", "–", `+${k}`, "sem sinais")];
      const ok = c.taxa_acerto > c.breakeven;
      return [ok ? "good" : "bad", item(ok ? "good" : "bad", ok ? "✓" : "✗", `+${k}`, `${pct(c.taxa_acerto)} x ${pct(c.breakeven)}`)];
    });
    const count = (list, cls) => list.filter(([c]) => c === cls).length;
    const better = count(vsBase, "good"), worse = count(vsBase, "bad"), useful = count(util, "good"), all = ns.length;
    const list = (xs, cls) => ns.filter((_, i) => xs[i][0] === cls).map((k) => `+${k}`).join(", ");
    const [cls, icon, head] = count(vsBase, "noci") === all ? ["idle", "–", "Poucas semanas para comparar com a linha de base (o intervalo precisa de 2 ou mais)"]
      : worse ? ["bad", "✗", `Pior que a linha de base em ${list(vsBase, "bad")}`]
      : better === all && useful === all ? ["good", "✓", "Vence a linha de base e o acerto supera o breakeven nos horizontes"]
        : better === all ? ["warn", "⚠", `Vence a linha de base, mas o acerto não cobre o spread${useful ? ` em ${all - useful} de ${all}` : ""}`]
          : better ? ["warn", "⚠", `Melhor que a linha de base só em ${list(vsBase, "good")}`]
            : ["warn", "⚠", "Sem vantagem significativa sobre a linha de base"];
    el.className = `card verdict ${cls}`;
    el.innerHTML = `<div class="v-head"><b><span class="ic">${icon}</span>${head}</b><span>${where} · ${int(n)} avaliações · ${weeks} semana${weeks === 1 ? "" : "s"}</span></div>
      <div class="v-label">Contra a linha de base (log-loss)</div><div class="v-items">${vsBase.map((x) => x[1]).join("")}</div>
      <div class="v-label">Acerto x breakeven${band === null ? "" : ` · ${pct(band, 0)} mais confiantes`}</div><div class="v-items">${util.map((x) => x[1]).join("")}</div>`;
  }

  function verdict(d, weeks) {
    if (!d) return status("idle", "–", "sem dados");
    if (d.p_valor === null) return status("idle", "–", `${weeks} semana: sem intervalo ainda`, "O bootstrap por semanas precisa de pelo menos 2 semanas.");
    if (d.significativo_melhor) return status("good", "✓", "melhor (significativo)");
    if (d.significativo_pior) return status("bad", "✗", "pior (significativo)");
    return status("idle", "–", "sem diferença significativa");
  }

  function renderMetrics(r) {
    const ref = r.referencia;
    const hs = src().horizontes;
    const total = Object.values(hs).reduce((a, h) => a + h.n, 0);
    $("perf-metrics-sub").textContent = state.source === "reconstruido" ? "todos os candles fechados depois do treino" : "previsões mostradas ao vivo";
    const head = `<thead><tr><th>Horizonte</th><th>Avaliados</th><th>Log-loss modelo</th><th>Log-loss linha de base</th>
      <th>Diferença [IC 95%]</th><th>Resultado</th><th>AUC</th><th>Brier</th><th>Acerto</th>
      <th title="${ref?.origem ?? ""}">Referência: modelo · base</th></tr></thead>`;
    if (!total) {
      $("perf-metrics").innerHTML = head + `<tbody><tr><td colspan="10" class="sub">Ainda não há candles com resultado conhecido depois de ${dt(r.treinado_ate)}${state.source === "registrado" ? " entre as previsões registradas ao vivo" : ""}. O resultado de +n aparece quando o candle t+n fecha (na mesma semana).</td></tr></tbody>`;
      return;
    }
    $("perf-metrics").innerHTML = head + "<tbody>" + horizons().map((n) => {
      const h = hs[n], m = h.modelo, b = h.linha_de_base, d = h.diferenca;
      const rm = ref?.metricas?.[`logloss_n${n}`], rb = ref?.metricas_linha_de_base?.[`logloss_n${n}`];
      if (!h.n) return `<tr><td>${hname(n)}</td><td>0</td><td colspan="8" class="sub">sem resultados ainda</td></tr>`;
      return `<tr><td>${hname(n)}</td><td>${int(h.n)} <span class="ci">${h.semanas} sem.</span></td>
        <td>${num(m.logloss, 5)}</td><td>${num(b.logloss, 5)}</td>
        <td>${signed(d.diff_media, 5)}${d.ic95_inf === null ? "" : `<span class="ci">[${signed(d.ic95_inf, 5)}; ${signed(d.ic95_sup, 5)}]</span>`}</td>
        <td>${verdict(d, h.semanas)}</td><td>${num(m.auc, 3)}</td><td>${num(m.brier, 4)}</td><td>${pct(m.acerto)}</td>
        <td class="sub">${num(rm, 5)} · ${num(rb, 5)}</td></tr>`;
    }).join("") + "</tbody>";
  }

  // ------------------------------------------------------------------ evolução (Lightweight Charts)
  const weekLabel = (t) => (typeof t === "string" ? dt(t)
    : typeof t === "object" ? `${pad(t.day)}/${pad(t.month)}/${t.year}` : dt(new Date(t * 1000).toISOString().slice(0, 10)));
  function ensureEvoChart() {
    if (state.evo) return;
    state.evo = LWC.createChart($("evo-chart"), {
      autoSize: true,
      layout: { background: { type: "solid", color: C.surface }, textColor: C.muted, fontFamily: "system-ui, -apple-system, 'Segoe UI', sans-serif", fontSize: 12, attributionLogo: true },
      grid: { vertLines: { visible: false }, horzLines: { color: C.grid } },
      rightPriceScale: { borderColor: C.axis },
      timeScale: { borderColor: C.axis },
      crosshair: { mode: LWC.CrosshairMode.Magnet, vertLine: { color: C.axis, labelBackgroundColor: "#383835" }, horzLine: { color: C.axis, labelBackgroundColor: "#383835" } },
      localization: { locale: "pt-BR", priceFormatter: (p) => signed(p, 4) },
      handleScroll: false, handleScale: false,
    });
    for (const n of [1, 2, 3]) {
      state.evoSeries[n] = state.evo.addSeries(LWC.LineSeries, { color: C.h[n], lineWidth: 2, title: `+${n}`, priceLineVisible: false,
        crosshairMarkerRadius: 4, crosshairMarkerBorderColor: C.surface, crosshairMarkerBorderWidth: 2,
        autoscaleInfoProvider: (orig) => {   // o zero (empate com a linha de base) sempre visível
          const r = orig();
          return r && { ...r, priceRange: { minValue: Math.min(0, r.priceRange.minValue), maxValue: Math.max(0, r.priceRange.maxValue) } };
        } });
    }
    state.evoSeries[1].createPriceLine({ price: 0, color: C.axis, lineWidth: 1, lineStyle: LWC.LineStyle.Solid, axisLabelVisible: false });
    window.NCP.crosshairTip(state.evo, $("evo-chart"), $("evo-tip"), (param) => {
      const rows = horizons().map((n) => [n, param.seriesData.get(state.evoSeries[n])?.value]).filter(([, v]) => v !== undefined);
      return rows.length ? `<div class="tip-head">Semana de ${weekLabel(param.time)}</div>` + rows.map(([n, v]) =>
        `<div class="tip-row"><span class="tip-line" style="background:${C.h[n]}"></span><b>${signed(v, 5)}</b> ${HLABEL[n]}</div>`).join("") : null;
    });
  }

  function renderEvolution() {
    const evo = src().evolucao;
    const any = horizons().some((n) => (evo[n] ?? []).length);
    $("evo-empty").hidden = any;
    $("evo-chart").hidden = !any;
    if (!any) {
      $("evo-empty").innerHTML = "<div>Sem semanas avaliadas ainda.</div>";
      $("evo-table").innerHTML = "";
      return;
    }
    if (!perfVisible()) return;
    ensureEvoChart();
    for (const n of [1, 2, 3]) {
      const pts = evo[n] ?? [];
      state.evoSeries[n].applyOptions({ pointMarkersVisible: pts.length < 3 });   // 1–2 semanas: mostra os pontos
      state.evoSeries[n].setData(pts.map((p) => ({ time: p.time, value: p.value })));
    }
    state.evo.timeScale().fitContent();
    const weeks = [...new Set(horizons().flatMap((n) => (evo[n] ?? []).map((p) => p.time)))].sort();
    const val = (n, w) => (evo[n] ?? []).find((p) => p.time === w)?.value;
    $("evo-table").innerHTML = `<thead><tr><th>Semana (início)</th>${horizons().map((n) => `<th>${HLABEL[n]}</th>`).join("")}</tr></thead><tbody>` +
      weeks.map((w) => `<tr><td>${dt(w)}</td>${horizons().map((n) => `<td>${signed(val(n, w), 5)}</td>`).join("")}</tr>`).join("") + "</tbody>";
  }

  // ------------------------------------------------------------------ calibração (SVG)
  function renderCalibration() {
    const hs = src().horizontes;
    const series = horizons().map((n) => ({ n, pts: hs[n]?.calibracao ?? [] })).filter((s) => s.pts.length);
    if (!series.length) {
      $("cal-chart").innerHTML = `<div class="empty-state"><div>Sem previsões com resultado para montar a calibração.</div></div>`;
      $("cal-table").innerHTML = "";
      return;
    }
    const vals = series.flatMap((s) => s.pts.flatMap((p) => [p.p_media, p.alta_observada]));
    let lo = Math.min(0.45, ...vals), hi = Math.max(0.55, ...vals);
    const padv = (hi - lo) * 0.06; lo = Math.max(0, lo - padv); hi = Math.min(1, hi + padv);
    const W = 520, H = 340, m = { l: 48, r: 44, t: 12, b: 40 };
    const x = (v) => m.l + ((v - lo) / (hi - lo)) * (W - m.l - m.r);
    const y = (v) => H - m.b - ((v - lo) / (hi - lo)) * (H - m.t - m.b);
    const step = (hi - lo) > 0.3 ? 0.1 : 0.05;
    const ticks = []; for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-9; t += step) ticks.push(+t.toFixed(4));
    let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Calibração: probabilidade prevista versus frequência observada">`;
    for (const t of ticks) {
      svg += `<line x1="${m.l}" x2="${W - m.r}" y1="${y(t)}" y2="${y(t)}" stroke="${C.grid}" stroke-width="1"/>`;
      svg += `<text x="${m.l - 8}" y="${y(t) + 4}" fill="${C.muted}" font-size="11" text-anchor="end">${pct(t, 0)}</text>`;
      svg += `<text x="${x(t)}" y="${H - m.b + 18}" fill="${C.muted}" font-size="11" text-anchor="middle">${pct(t, 0)}</text>`;
    }
    svg += `<line x1="${m.l}" x2="${W - m.r}" y1="${H - m.b}" y2="${H - m.b}" stroke="${C.axis}"/>`;
    svg += `<line x1="${x(lo)}" y1="${y(lo)}" x2="${x(hi)}" y2="${y(hi)}" stroke="${C.muted}" stroke-width="1" stroke-dasharray="4 4"/>`;
    const ang = (Math.atan2(y(hi) - y(lo), x(hi) - x(lo)) * 180) / Math.PI, d0 = 0.12;   // nome da diagonal, perto do início
    svg += `<text transform="translate(${x(lo + (hi - lo) * d0)} ${y(lo + (hi - lo) * d0) - 6}) rotate(${ang})" fill="${C.muted}" font-size="11">calibração perfeita</text>`;
    svg += `<text x="${(m.l + W - m.r) / 2}" y="${H - 6}" fill="${C.muted}" font-size="11" text-anchor="middle">probabilidade de alta prevista</text>`;
    svg += `<text transform="translate(12 ${(m.t + H - m.b) / 2}) rotate(-90)" fill="${C.muted}" font-size="11" text-anchor="middle">alta observada</text>`;
    for (const s of series) {
      svg += `<polyline fill="none" stroke="${C.h[s.n]}" stroke-width="2" stroke-linejoin="round" points="${s.pts.map((p) => `${x(p.p_media)},${y(p.alta_observada)}`).join(" ")}"/>`;
    }
    const ends = series.map((s) => { const p = s.pts.reduce((a, b) => (b.p_media > a.p_media ? b : a)); return { n: s.n, x: x(p.p_media), y: y(p.alta_observada), y0: y(p.alta_observada) }; })
      .sort((a, b) => a.y - b.y);
    for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 14);   // rótulos afastados
    const lx = W - m.r + 10;
    for (const e of ends) {
      svg += `<line x1="${e.x + 6}" y1="${e.y0}" x2="${lx - 3}" y2="${e.y}" stroke="${C.h[e.n]}" stroke-opacity="0.45" stroke-width="1"/>`;
      svg += `<text x="${lx}" y="${e.y + 4}" fill="${C.text}" font-size="11" font-weight="600">+${e.n}</text>`;
    }
    for (const s of series) {
      for (const p of s.pts) {
        const tip = `${HLABEL[s.n]} · prevista ${pct(p.p_media)} · observada ${pct(p.alta_observada)} · ${int(p.n)} previsões`;
        svg += `<g class="cal-pt" tabindex="0" data-tip="${tip}" data-x="${x(p.p_media)}" data-y="${y(p.alta_observada)}">
          <circle cx="${x(p.p_media)}" cy="${y(p.alta_observada)}" r="12" fill="transparent"/>
          <circle cx="${x(p.p_media)}" cy="${y(p.alta_observada)}" r="4.5" fill="${C.h[s.n]}" stroke="${C.surface}" stroke-width="2"/></g>`;
      }
    }
    svg += "</svg>";
    $("cal-chart").innerHTML = svg + `<div class="cal-tip" hidden></div>`;
    const tipEl = $("cal-chart").querySelector(".cal-tip"), svgEl = $("cal-chart").querySelector("svg");
    const show = (g) => {
      const k = svgEl.clientWidth / W;
      tipEl.textContent = g.dataset.tip; tipEl.hidden = false;
      tipEl.style.left = `${g.dataset.x * k}px`; tipEl.style.top = `${g.dataset.y * k}px`;
    };
    $("cal-chart").querySelectorAll(".cal-pt").forEach((g) => {
      g.addEventListener("mouseenter", () => show(g)); g.addEventListener("focus", () => show(g));
      g.addEventListener("mouseleave", () => { tipEl.hidden = true; }); g.addEventListener("blur", () => { tipEl.hidden = true; });
    });
    $("cal-table").innerHTML = `<thead><tr><th>Horizonte</th><th>Prevista (média)</th><th>Alta observada</th><th>Previsões</th></tr></thead><tbody>` +
      series.flatMap((s) => s.pts.map((p) => `<tr><td>${HLABEL[s.n]}</td><td>${pct(p.p_media)}</td><td>${pct(p.alta_observada)}</td><td>${int(p.n)}</td></tr>`)).join("") + "</tbody>";
  }

  // ------------------------------------------------------------------ faixas de cobertura
  function renderCoverage(r) {
    const hs = src().horizontes;
    const ref = r.referencia?.cobertura ?? [];
    const head = `<thead><tr><th>Horizonte</th><th title="fração das previsões mais confiantes">Faixa</th><th>Limiar</th><th>Sinais</th><th>Cobertura</th><th>Acerto</th>
      <th>Breakeven</th><th>Pts líq. médio</th><th>Pts líq. total</th><th title="${r.referencia?.origem ?? ""}">Referência: acerto · pts médio</th></tr></thead>`;
    const rows = horizons().map((n) => {
      const cov = hs[n]?.cobertura;
      if (!cov) return `<tr class="group"><td>${hname(n)}</td><td colspan="9" class="sub">sem resultados ainda</td></tr>`;
      return cov.map((c, i) => {
        const rf = ref.find((x) => x.horizonte === n && Math.abs(x.cobertura - c.cobertura) < 1e-9);
        return `<tr class="${i === 0 ? "group" : ""}"><td>${i === 0 ? hname(n) : ""}</td><td>${pct(c.cobertura, 0)}</td>
          <td class="sub">≥ ${pct(c.p_minimo_alta)} ou ≤ ${pct(c.p_maximo_baixa)}</td><td>${int(c.n)}</td><td>${pct(c.cobertura_realizada)}</td>
          <td>${c.n ? pct(c.taxa_acerto) : "—"}</td><td>${c.n ? pct(c.breakeven) : "—"}</td>
          <td>${c.n ? signed(c.pontos_liquidos_medio, 2) : "—"}</td><td>${c.n ? signed(c.pontos_liquidos_total, 2) : "—"}</td>
          <td class="sub">${rf ? `${pct(rf.taxa_acerto)} · ${signed(rf.pontos_liquidos_medio, 2)}` : "—"}</td></tr>`;
      }).join("");
    }).join("");
    $("perf-coverage").innerHTML = head + "<tbody>" + rows + "</tbody>";
  }
})();
