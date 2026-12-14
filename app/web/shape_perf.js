/* Guia Desempenho — formato do candle (na tela, "Faixas de preço"): carrega o relatório, entrega ao cartão da nota
   (score.js) e desenha os detalhes técnicos. Nos detalhes, alterna com a direção (perf.js) pelo seletor "Modelo". */
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  // cor = componente (máxima, mínima, amplitude), igual em todos os candles: slots categóricos validados (os dos horizontes)
  const C = { muted: css("--muted"),
    comp: { maxima: css("--h1"), minima: css("--h2"), amplitude: css("--h3") } };
  const COMP = { maxima: "Máxima", minima: "Mínima", amplitude: "Amplitude" };

  const { num, signed, pct, int, dt } = window.NCP.fmt;
  const status = (cls, icon, text, title = "") => `<span class="status ${cls}" title="${title}"><span class="ic">${icon}</span>${text}</span>`;

  const state = { model: "direcao", source: "reconstruido", horizon: 1, report: null, stale: true, loading: false };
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
      amplitude_media: "Amplitude média recente", amplitude_hora: "Sazonal: mesma hora nos dias anteriores",
      media_3_prazos: "Amplitudes médias de 3 prazos (regressão linear)", correcao_media: "LightGBM sobre a amplitude média" };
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
    renderDetails();
    if (!active()) window.dispatchEvent(new Event("ncp:perf-direction"));
  }
  document.querySelectorAll(".seg-btn[data-model]").forEach((b) => b.addEventListener("click", () => {
    state.model = b.dataset.model;
    try { localStorage.setItem("ncp.perfModel", state.model); } catch { /* sem storage */ }
    applyModel();
  }));
  document.querySelectorAll(".seg-btn[data-source]").forEach((b) => b.addEventListener("click", () => {
    state.source = b.dataset.source;
    renderDetails();
  }));
  $("perf-more").addEventListener("toggle", () => renderDetails());
  document.querySelectorAll(".tab[data-view]").forEach((t) => t.addEventListener("click", () => {
    if (perfVisible() && state.stale) load();
  }));

  let timer = null;
  window.addEventListener("ncp:event", (e) => {
    if (!["closed", "candle_prediction", "candle_predictions_updated"].includes(e.detail.type)) return;
    state.stale = true;
    if (perfVisible()) { clearTimeout(timer); timer = setTimeout(load, 1500); }
  });

  async function load() {
    if (state.loading) return;
    state.loading = true;
    $("sp-body").classList.add("loading");
    $("sp-updated").textContent = "calculando…";
    window.NCP.score.loading($("score-shape"), "Faixas de preço");
    try {
      const inst = new URLSearchParams(location.search).get("instrumento");
      const r = await fetch(`/api/shape_performance${inst ? `?instrumento=${encodeURIComponent(inst)}` : ""}`).then((x) => x.json());
      if (!r.ok) throw Object.assign(new Error(r.error || "erro ao calcular"), { disabled: r.disabled });
      state.report = r;
      state.stale = false;
      $("sp-body").hidden = false;
      render();
    } catch (e) {
      window.NCP.score.failed($("score-shape"), "Faixas de preço", e.message, e.disabled);
      state.report = null;
      $("sp-body").hidden = true;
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
    $("sp-horizons").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => { state.horizon = Number(b.dataset.h); renderDetails(); }));
  }

  function render() {
    window.NCP.score.shape($("score-shape"), state.report);
    renderDetails();
  }
  function renderDetails() {
    const r = state.report;
    if (!r || !$("perf-more").open || !active()) return;
    renderHorizons();
    $("sp-updated").textContent = `dados até ${dt(r.dados_ate)} · ${int(r.previsoes.reconstruido)} previsões reconstruídas · ${int(r.previsoes.registrado)} registradas ao vivo`;
    renderSummary(r);
    renderMetrics(r);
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
      ["Receita", recipeLabel(r.receita), `Quantis ${r.quantis.map((q) => pct(q, 0)).join(" · ")}.`],
      ["Treinado até", dt(r.treinado_ate), "Só candles fechados depois disso entram nas métricas desta guia."],
      ["Calibração da faixa", r.calibracao_periodo ?? "—", "Meses usados para ajustar a largura da faixa."],
      ["Vantagem no holdout", edge(r)],
      ["Linha de base comparada", recipeLabel(r.linha_de_base), "Treinada só com dados até o treino do modelo."],
      ["Skew treino × ao vivo", skew, "Previsões gravadas ao vivo comparadas com as recalculadas agora."],
      ["Referência", ref ? ref.origem : "indisponível<small>ligue o MLflow e reinicie o app</small>"],
      ["Run de referência", link],
    ].map(([k, v, hint]) => `<div><dt${hint ? ` title="${hint}"` : ""}>${k}</dt><dd>${v}</dd></div>`).join("");
  }

  function edge(r) {
    if (r.vantagem_comprovada) return status("good", "✓", "comprovada no holdout") + (r.criterio_media ? `<small>na média das ${r.saidas.length} saídas</small>` : "");
    const rejected = r.saidas.filter((s) => !s.aprovada);
    if (rejected.length < r.saidas.length)   // aprovação parcial: o app só mostra as saídas aprovadas
      return status("good", "✓", "comprovada nas saídas mostradas") + `<small>não aprovada(s), não mostrada(s): ${rejected.map((s) => nameOf(s.saida)).join(", ")}</small>`;
    return status("warn", "⚠", "não comprovada");
  }

  function verdict(d) {
    const P = window.NCP.period(state.report);
    if (!d) return status("idle", "–", "sem dados");
    if (d.p_valor === null) return status("idle", "–", `1 ${P.one}: sem intervalo ainda`, `O bootstrap por ${P.many} precisa de pelo menos 2 ${P.many}.`);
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
      $("sp-metrics").innerHTML = head + `<tbody><tr><td colspan="10" class="sub">Ainda não há candles com resultado conhecido depois de ${dt(r.treinado_ate)}${state.source === "registrado" ? " entre as previsões registradas ao vivo" : ""}. O resultado aparece quando o candle seguinte fecha${r.periodo === "mes" ? "" : " (na mesma semana)"}.</td></tr></tbody>`;
      return;
    }
    $("sp-metrics").innerHTML = head + "<tbody>" + outputs().map((o) => {
      const s = ss[o], lab = labelOf(o);
      if (!s?.n) return `<tr><td>${oname(o)}</td><td>0</td><td colspan="8" class="sub">sem resultados ainda</td></tr>`;
      const m = s.modelo, b = s.linha_de_base, d = s.diferenca;
      const ci = d.ic95_inf === null ? "" : `<span class="ci">[${signed(d.ic95_inf, 5)}; ${signed(d.ic95_sup, 5)}]</span>`;
      const rm = ref?.metricas?.[`pinball_${lab}`], rb = ref?.metricas_linha_de_base?.[`pinball_${lab}`], rd = ref?.metricas?.[`dentro_faixa_${lab}`];
      return `<tr><td>${oname(o)}</td><td>${int(s.n)} <span class="ci">${s.semanas} ${s.semanas === 1 ? window.NCP.period(r).one : window.NCP.period(r).short}</span></td>
        <td>${num(m.pinball, 5)}</td><td>${num(b.pinball, 5)}</td><td>${signed(d.diff_media, 5)}${ci}</td><td>${verdict(d)}</td>
        <td>${pct(m.dentro_faixa)} <span class="ci">base ${pct(b.dentro_faixa)}</span></td>
        <td>${num(m.erro_mediana_pts, 1)} pts <span class="ci">base ${num(b.erro_mediana_pts, 1)}</span></td>
        <td>${num(m.largura_pts, 1)} pts <span class="ci">base ${num(b.largura_pts, 1)}</span></td>
        <td class="sub">${num(rm, 5)} · ${num(rb, 5)} · ${pct(rd)}</td></tr>`;
    }).join("") + "</tbody>";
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
  if (perfVisible()) load();    // página aberta direto em #desempenho (perf.js já trocou a guia)
})();
