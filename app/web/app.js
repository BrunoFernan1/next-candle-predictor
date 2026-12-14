/* Next Candle — front-end do app ao vivo (somente visualização; nenhuma ordem é enviada).
   Guia Gráfico: o gráfico ocupa o cartão inteiro (sem volume e sem textos acima); os detalhes de um candle aparecem numa
   caixa flutuante sob o cursor e as camadas (previsões, estrutura) num menu. À direita, o painel de decisão: o que está
   acontecendo agora, o próximo candle (preço em destaque), a direção com o veredito do modelo e o histórico. */
(() => {
  "use strict";
  const LWC = window.LightweightCharts;
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const C = {
    surface: css("--surface"), text: css("--text-secondary"), muted: css("--muted"), grid: css("--grid"),
    axis: css("--axis"), up: css("--up"), down: css("--down"), good: css("--good"), critical: css("--critical"),
    ghostLine: css("--ghost-line"), ghostWash: css("--ghost-wash"), ghostWashPast: css("--ghost-wash-past"),
    ema: css("--ema"), sma: css("--sma"),
  };
  const $ = (id) => document.getElementById(id);
  const { esc, info } = window.NCP;

  const nf2 = new Intl.NumberFormat("pt-BR", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const nf1 = new Intl.NumberFormat("pt-BR", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
  const pct = (p) => `${(p * 100).toLocaleString("pt-BR", { minimumFractionDigits: 1, maximumFractionDigits: 1 })}%`;
  const pad = (n) => String(n).padStart(2, "0");

  // Horários chegam no relógio do servidor (Berlim) sem fuso; o gráfico os exibe como estão (igual ao MT5).
  const toTs = (s) => { const [d, t] = s.split(" "); const [Y, M, D] = d.split("-").map(Number); const [h, m, sec] = t.split(":").map(Number); return Date.UTC(Y, M - 1, D, h, m, sec) / 1000; };
  const fmtTs = (ts, withYear = false) => { const d = new Date(ts * 1000); return `${pad(d.getUTCDate())}/${pad(d.getUTCMonth() + 1)}${withYear ? "/" + d.getUTCFullYear() : ""} ${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}`; };
  const fmtStr = (s, withYear) => fmtTs(toTs(s), withYear);
  const hm = (ts) => { const d = new Date(ts * 1000); return `${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}`; };
  const tfMinutes = () => state.meta?.timeframe_minutes ?? 60;
  // candle diário: identificado só pela data (a hora é sempre 00:00)
  const daily = () => tfMinutes() >= 1440;
  const fmtCandle = (ts, withYear = false) => (daily() ? fmtTs(ts, withYear).split(" ")[0] : fmtTs(ts, withYear));
  const fmtCandleStr = (s, withYear) => fmtCandle(toTs(s), withYear);
  const candleOf = (when) => `candle ${daily() ? "de" : "das"} ${when}`;
  const fmtMinutes = (m) => (m % 60 === 0 ? `${m / 60}h` : m > 60 ? `${Math.floor(m / 60)}h${pad(m % 60)}` : `${m}min`);
  // distância do candle t+n: no diário em pregões (o próximo depois de sexta é segunda), nos outros em tempo
  const stepLabel = (n) => (daily() ? `${n} ${n === 1 ? "pregão" : "pregões"}` : fmtMinutes(n * tfMinutes()));
  const STATUS = {
    acerto: { glyph: "✓", cls: "good", label: "acerto" },
    erro: { glyph: "✗", cls: "bad", label: "erro" },
    pendente: { glyph: "●", cls: "pending", label: "pendente" },
    sem_target: { glyph: "–", cls: "none", label: "sem resultado (fim de semana)" },
  };
  const statusOf = (h) => STATUS[h.status] || STATUS.pendente;
  const store = {
    get: (k, d) => { try { const v = localStorage.getItem(k); return v === null ? d : JSON.parse(v); } catch { return d; } },
    set: (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* sem storage */ } },
  };
  // preferência salva com tipo inesperado (outra versão do app, edição manual) volta ao padrão em vez de quebrar a página
  const savedBool = (k, d) => { const v = store.get(k, d); return typeof v === "boolean" ? v : d; };
  const savedList = (k, d) => { const v = store.get(k, d); return Array.isArray(v) && v.every((x) => typeof x === "string") ? v : d; };

  const state = { meta: null, status: null, bars: new Map(), avg: new Map(), times: [], predictions: [], predByTime: new Map(),
    clockOffset: null, ws: "connecting", nextClose: null, restart: null };
  // direção dada por uma regra simples (nenhum modelo treinado venceu; GOLD D1): aparece no painel, sem setas no gráfico
  const simpleRule = () => Boolean(state.status?.model?.simple_rule);

  // ------------------------------------------------------------------ gráfico
  const chart = LWC.createChart($("chart"), {
    autoSize: true,
    layout: { background: { type: "solid", color: C.surface }, textColor: C.muted, fontFamily: "system-ui, -apple-system, 'Segoe UI', sans-serif", fontSize: 12, attributionLogo: true },
    grid: { vertLines: { color: C.grid }, horzLines: { color: C.grid } },
    crosshair: { mode: LWC.CrosshairMode.Normal,
      vertLine: { color: C.axis, labelBackgroundColor: "#383835" }, horzLine: { color: C.axis, labelBackgroundColor: "#383835" } },
    rightPriceScale: { borderColor: C.axis, scaleMargins: { top: 0.08, bottom: 0.06 } },
    timeScale: { borderColor: C.axis, timeVisible: true, secondsVisible: false, rightOffset: 6, barSpacing: 9 },
    localization: { locale: "pt-BR", timeFormatter: (t) => fmtCandle(t, true), priceFormatter: (p) => nf2.format(p) },
  });
  const candles = chart.addSeries(LWC.CandlestickSeries, {
    upColor: C.up, downColor: C.down, borderUpColor: C.up, borderDownColor: C.down, wickUpColor: C.up, wickDownColor: C.down,
    priceLineColor: C.muted, priceLineStyle: 2,
  });
  const markers = LWC.createSeriesMarkers(candles, []);
  const structMarkers = LWC.createSeriesMarkers(candles, []);
  // médias pelo fechamento (períodos do settings.toml, via /api/meta); valores dos fechados vêm do servidor
  const lineOpts = { priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false, visible: false };
  const avgLines = { ema: chart.addSeries(LWC.LineSeries, { ...lineOpts, color: C.ema, lineWidth: 1 }),
                     sma: chart.addSeries(LWC.LineSeries, { ...lineOpts, color: C.sma, lineWidth: 2 }) };

  function toBar(c) { return { time: toTs(c.time), open: c.open, high: c.high, low: c.low, close: c.close }; }
  function upsertBar(c) {
    const b = toBar(c);
    const last = state.times[state.times.length - 1] ?? 0;
    if (b.time < last) return;   // a série só aceita atualizar o último candle ou anexar
    if (b.time > last) state.times.push(b.time);
    state.bars.set(b.time, b);
    candles.update(b);
    formingAverages(b.time);
  }
  function setAllBars(list) {
    const bars = list.map(toBar);
    state.bars = new Map(bars.map((b) => [b.time, b]));
    state.times = bars.map((b) => b.time);
    state.avg = new Map(list.filter((c) => c.ema !== undefined).map((c) => [toTs(c.time), { ema: c.ema, sma: c.sma }]));
    candles.setData(bars);
    for (const k of ["ema", "sma"]) {
      avgLines[k].setData(state.times.filter((t) => state.avg.get(t)?.[k] != null).map((t) => ({ time: t, value: state.avg.get(t)[k] })));
    }
    const lastT = state.times[state.times.length - 1];
    if (lastT !== undefined && !state.avg.has(lastT)) formingAverages(lastT);
  }
  // candle em formação: valor provisório das médias com o fechamento atual (some quando o candle fecha e o servidor
  // manda os valores finais). EMA: a·c + (1−a)·EMA anterior; SMA: SMA anterior + (c − fechamento de n candles atrás)/n.
  function formingAverages(time) {
    const ma = state.meta?.moving_averages, i = state.times.indexOf(time);
    const prev = i > 0 ? state.avg.get(state.times[i - 1]) : null;
    if (!ma || !prev || (state.avg.has(time) && !state.avg.get(time).provisional)) return;
    const c = state.bars.get(time).close, old = i >= ma.sma ? state.bars.get(state.times[i - ma.sma]) : null;
    const a = 2 / (ma.ema + 1);
    const v = { provisional: true, ema: prev.ema == null ? null : a * c + (1 - a) * prev.ema,
                sma: prev.sma == null || !old ? null : prev.sma + (c - old.close) / ma.sma };
    state.avg.set(time, v);
    for (const k of ["ema", "sma"]) if (v[k] != null) avgLines[k].update({ time, value: v[k] });
  }

  // ------------------------------------------------------------------ caixa flutuante sob o cursor
  const section = (title, rows) => (rows.length ? `<div class="tip-sec">${title}</div>${rows.join("")}` : "");
  function tipHtml(time) {
    const b = state.bars.get(time);
    if (!b) return null;
    const i = state.times.indexOf(time), prev = i > 0 ? state.bars.get(state.times[i - 1]) : null;
    const chg = prev ? (b.close / prev.close - 1) * 100 : null;
    const chgTxt = chg === null ? "" : `${chg >= 0 ? "+" : "−"}${Math.abs(chg).toLocaleString("pt-BR", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}%`;
    let h = `<div class="tip-head"><span>${fmtCandle(time, true)}</span><span class="tip-chg">${chgTxt}</span></div>
      <div class="tip-ohlc"><span><b>${nf2.format(b.open)}</b>abertura</span><span><b>${nf2.format(b.high)}</b>máxima</span>
      <span><b>${nf2.format(b.low)}</b>mínima</span><span><b>${nf2.format(b.close)}</b>fechamento</span></div>`;
    const av = state.avg.get(time), ma = state.meta?.moving_averages;
    const avRows = ma && av ? ["ema", "sma"].filter((k) => avg.on.has(k) && av[k] != null)
      .map((k) => `<span><i class="k-line${k === "sma" ? " sma" : ""}"></i>${k.toUpperCase()}${ma[k]} <b>${nf2.format(av[k])}</b></span>`) : [];
    if (avRows.length) h += `<div class="tip-avg">${avRows.join("")}</div>`;
    const p = layers.dir && !simpleRule() ? state.predByTime.get(time) : null;
    if (p) h += section(`Direção prevista neste candle (v${p.model_version})`, p.horizons.map((x) => {
      const up = x.prob_up > 0.5, st = statusOf(x);
      return `<div class="tip-row"><span class="tip-k">+${x.n}</span><span class="h-arrow ${up ? "up" : "down"}">${up ? "▲" : "▼"}</span>`
        + `<b>${pct(up ? x.prob_up : 1 - x.prob_up)}</b> ${up ? "alta" : "baixa"}<span class="st ${st.cls}">${st.glyph} ${st.label}</span></div>`;
    }));
    const sr = shape.on.size ? shapeRows(i) : [];
    if (sr.length) h += `<div class="tip-sec">Faixas previstas para este candle (80%)</div><table class="tip-table"><thead><tr><th></th><th>máxima</th><th>mínima</th></tr></thead><tbody>${sr.join("")}</tbody></table>`;
    return h;
  }
  window.NCP.crosshairTip(chart, $("chart"), $("tip"), (param) => tipHtml(param.time));

  // ------------------------------------------------------------------ camadas (menu)
  const layers = { dir: savedBool("ncp.dir", true) };
  // médias ligadas por padrão (chave própria: vale também para quem já tinha camadas de estrutura salvas)
  const avg = { on: new Set(savedList("ncp.ma", ["ema", "sma"])) };
  const struct = { rows: [], byTime: new Map(), on: new Set(savedList("ncp.struct", []).filter((k) => k !== "ema")), loaded: false };
  const shape = { list: [], byCandle: new Map(), on: new Set(savedList("ncp.shape", ["next", "past"])), lines: [] };
  // "Faixas anteriores" passou a vir ligada (2026-12-11): liga UMA vez também para quem já tinha a preferência salva;
  // depois vale o que o usuário escolher no menu
  if (!savedBool("ncp.shape_past_padrao", false)) {
    shape.on.add("past");
    store.set("ncp.shape", [...shape.on]);
    store.set("ncp.shape_past_padrao", true);
  }
  window.NCP.popover($("layers-btn"), $("layers-pop"));
  function syncLayerInputs() {
    document.querySelectorAll("input[data-layer]").forEach((x) => { x.checked = Boolean(layers[x.dataset.layer]); });
    document.querySelectorAll("input[data-k]").forEach((x) => { x.checked = struct.on.has(x.dataset.k); });
    document.querySelectorAll("input[data-s]").forEach((x) => { x.checked = shape.on.has(x.dataset.s); });
    document.querySelectorAll("input[data-ma]").forEach((x) => { x.checked = avg.on.has(x.dataset.ma); });
    for (const k of ["ema", "sma"]) avgLines[k].applyOptions({ visible: avg.on.has(k) });
    const n = Number(layers.dir && !simpleRule()) + avg.on.size + struct.on.size + shape.on.size;
    $("layers-btn").dataset.count = n;
  }
  document.querySelectorAll("input[data-layer]").forEach((x) => x.addEventListener("change", () => {
    layers[x.dataset.layer] = x.checked;
    store.set("ncp.dir", layers.dir);
    renderMarkers();
    syncLayerInputs();
  }));
  document.querySelectorAll("input[data-ma]").forEach((x) => x.addEventListener("change", () => {
    if (x.checked) avg.on.add(x.dataset.ma); else avg.on.delete(x.dataset.ma);
    store.set("ncp.ma", [...avg.on]);
    syncLayerInputs();
  }));
  document.querySelectorAll("input[data-k]").forEach((x) => x.addEventListener("change", () => {
    if (x.checked) struct.on.add(x.dataset.k); else struct.on.delete(x.dataset.k);
    store.set("ncp.struct", [...struct.on]);
    if (!struct.loaded) loadStructure().catch((e) => console.error(e)); else renderStructure();
    syncLayerInputs();
  }));
  document.querySelectorAll("input[data-s]").forEach((x) => x.addEventListener("change", () => {
    if (x.checked) shape.on.add(x.dataset.s); else shape.on.delete(x.dataset.s);
    store.set("ncp.shape", [...shape.on]);
    renderShape();
    syncLayerInputs();
  }));

  // ------------------------------------------------------------------ estrutura (Brooks): conferência das regras
  function renderStructure() {
    const ms = [], on = (k) => struct.on.has(k), min = Number($("mc-min").value) || 1;
    for (const r of struct.rows) {
      const time = toTs(r.time);
      if (on("swing") && r.swing) ms.push({ time, position: r.swing === "topo" ? "aboveBar" : "belowBar", shape: "circle", size: 0.5, color: C.text, text: r.swing === "topo" ? "T" : "F" });
      if (on("hl") && r.h) ms.push({ time, position: "belowBar", shape: "arrowUp", size: 0.6, color: C.up, text: `H${r.h}` });
      if (on("hl") && r.l) ms.push({ time, position: "aboveBar", shape: "arrowDown", size: 0.6, color: C.down, text: `L${r.l}` });
      if (on("mc") && r.mc_bull_end >= min) ms.push({ time, position: "aboveBar", shape: "square", size: 0.5, color: C.up, text: `MC${r.mc_bull_end}↑` });
      if (on("mc") && r.mc_bear_end >= min) ms.push({ time, position: "belowBar", shape: "square", size: 0.5, color: C.down, text: `MC${r.mc_bear_end}↓` });
      if (on("pattern") && r.pattern) ms.push({ time, position: "aboveBar", shape: "circle", size: 0.4, color: C.muted, text: r.pattern });
      if (on("rev") && r.reversal) ms.push({ time, position: r.reversal > 0 ? "belowBar" : "aboveBar", shape: "circle", size: 0.4, color: r.reversal > 0 ? C.up : C.down, text: r.reversal > 0 ? "R↑" : "R↓" });
    }
    structMarkers.setMarkers(ms);
  }
  async function loadStructure() {
    const d = await getJSON(`/api/structure?limit=${state.bars.size || 500}`);
    struct.rows = d.rows;
    struct.byTime = new Map(d.rows.map((r) => [toTs(r.time), r]));
    if (!struct.loaded && !$("mc-min").value) $("mc-min").value = d.mc_default_min;
    struct.loaded = true;
    renderStructure();
  }
  $("mc-min").addEventListener("input", renderStructure);

  // ------------------------------------------------------------------ formato do candle (faixas previstas)
  // Nas posições dos candles previstos (t+1, t+2, t+3): faixa de 80% da máxima e da mínima (lavado neutro, sem
  // direção) e as medianas (traços). Desenhadas ATRÁS dos candles: o candle real, quando existir, aparece por cima.
  // Só saídas aprovadas no holdout e que não atravessam o fim de semana (`aprovada` e `valido` da API).
  class ShapeBands {
    constructor() {
      this.items = [];
      this.views = [{ zOrder: () => "normal", renderer: () => ({ draw: () => {}, drawBackground: (t) => this.paint(t) }) }];
    }
    attached({ chart, series, requestUpdate }) { this.chart = chart; this.series = series; this.requestUpdate = requestUpdate; }
    detached() { this.chart = this.series = null; }
    setItems(items) { this.items = items; if (this.requestUpdate) this.requestUpdate(); }
    updateAllViews() {}
    paneViews() { return this.views; }
    paint(target) {
      if (!this.chart || !this.items.length) return;
      const ts = this.chart.timeScale(), series = this.series;
      target.useBitmapCoordinateSpace(({ context: ctx, horizontalPixelRatio: hr, verticalPixelRatio: vr }) => {
        const y = (p) => { const c = series.priceToCoordinate(p); return c === null ? null : c * vr; };
        for (const it of this.items) {
          const idx = ts.timeToIndex(it.time, false);   // candle de referência; a faixa vai n posições depois
          if (idx === null) continue;
          const x = ts.logicalToCoordinate(idx + it.n), x0 = ts.logicalToCoordinate(idx + it.n - 1);
          if (x === null || x0 === null) continue;
          // largura = a posição inteira menos 2px (aparece em volta do candle real; vizinhas não se tocam)
          const next = it.kind === "next", cx = x * hr, w = Math.max(next ? 7 : 1, Math.abs(x - x0) - 2) * hr;
          ctx.fillStyle = next ? C.ghostWash : C.ghostWashPast;
          for (const band of [it.hi, it.lo]) {
            const a = y(band[0]), b = y(band[2]);
            if (a !== null && b !== null) ctx.fillRect(Math.round(cx - w / 2), Math.min(a, b), Math.round(w), Math.max(1, Math.abs(b - a)));
          }
          const yh = y(it.hi[1]), yl = y(it.lo[1]);
          if (yh === null || yl === null) continue;
          ctx.fillStyle = next ? C.ghostLine : C.muted;
          if (next) ctx.fillRect(Math.round(cx - hr / 2), yh, Math.max(1, Math.round(hr)), yl - yh);   // liga as medianas
          const tw = Math.round(next ? w + 6 * hr : w), th = Math.max(1, Math.round((next ? 2 : 1) * vr));
          ctx.fillRect(Math.round(cx - tw / 2), Math.round(yh - th / 2), tw, th);
          ctx.fillRect(Math.round(cx - tw / 2), Math.round(yl - th / 2), tw, th);
        }
      });
    }
  }
  const shapeBands = new ShapeBands();
  candles.attachPrimitive(shapeBands);

  // pontos em relação ao fechamento: máxima acima (+), mínima abaixo (−). Em t+2/t+3 a máxima pode ficar abaixo
  // do fechamento (preço caiu) e a mínima acima (preço subiu): o sinal mostrado é o do valor real.
  const signed = (v, sign) => { const x = sign < 0 ? -v : v; return `${x < 0 ? "−" : "+"}${nf1.format(Math.abs(x))}`; };
  const outOf = (p, comp, n) => p.outputs.find((o) => o.component === comp && o.n === n);
  const usable = (o) => Boolean(o && o.aprovada && o.valido);
  const horizonsOf = (p) => [...new Set(p.outputs.map((o) => o.n))].sort((a, b) => a - b);
  const priceRange = (o) => { const [a, b] = [o.levels[0], o.levels[2]].sort((x, y) => x - y); return `${nf1.format(a)} – ${nf1.format(b)}`; };
  const insideBand = (o) => o.real_pct >= o.pct[0] && o.real_pct <= o.pct[2];   // real dentro da faixa de 80%
  const whyNot = (o) => (!o ? "" : !o.aprovada ? "não aprovada no holdout" : !o.valido ? "cairia na semana seguinte" : "");
  function currentShape() {
    const s = state.status, lp = s?.latest_candle_prediction;
    return lp && s.mt5_ok && s.last_closed === lp.candle_datetime ? lp : null;
  }
  function shapeItem(p, n, kind) {
    const hi = outOf(p, "maxima", n), lo = outOf(p, "minima", n);
    return usable(hi) && usable(lo) ? { time: toTs(p.candle_datetime), n, hi: hi.levels, lo: lo.levels, kind } : null;
  }
  function renderShape() {
    const cur = currentShape(), items = [];
    if (shape.on.has("past")) shape.list.filter((p) => !cur || p.candle_datetime !== cur.candle_datetime)
      .forEach((p) => items.push(shapeItem(p, 1, "past")));   // só t+1: as outras se sobreporiam no mesmo candle
    if (cur && shape.on.has("next")) horizonsOf(cur).forEach((n) => items.push(shapeItem(cur, n, "next")));
    shapeBands.setItems(items.filter(Boolean));
    shape.lines.forEach((l) => candles.removePriceLine(l));   // rótulos das medianas de t+1 no eixo de preço
    shape.lines = [];
    const hi = cur && shape.on.has("next") ? outOf(cur, "maxima", 1) : null, lo = cur ? outOf(cur, "minima", 1) : null;
    if (usable(hi) && usable(lo)) {
      shape.lines = [["máx", hi.levels[1]], ["mín", lo.levels[1]]].map(([title, price]) => candles.createPriceLine({
        price, title, color: C.muted, lineVisible: false, axisLabelVisible: true, axisLabelColor: "#383835", axisLabelTextColor: C.ghostLine }));
    }
    renderPrediction();
  }

  // faixas previstas 1, 2 e 3 candles antes para o candle na posição i (caixa flutuante)
  function shapeRows(i) {
    const cur = currentShape(), rows = [];
    const predAt = (t) => shape.byCandle.get(t) ?? (cur && toTs(cur.candle_datetime) === t ? cur : null);
    const check = (o) => {
      if (o.status !== "resolvido") return "";
      const inside = insideBand(o);
      return ` <span class="st ${inside ? "good" : "bad"}" title="${inside ? "dentro da faixa" : "fora da faixa"}">${inside ? "✓" : "✗"}</span>`;
    };
    for (let n = 1; n <= 3 && i - n >= 0; n++) {
      const p = predAt(state.times[i - n]);
      if (!p) continue;
      const hi = outOf(p, "maxima", n), lo = outOf(p, "minima", n);
      if (!usable(hi) || !usable(lo)) continue;
      rows.push(`<tr><th>${n} antes</th><td><b>${priceRange(hi)}</b>${check(hi)}</td><td><b>${priceRange(lo)}</b>${check(lo)}</td></tr>`);
    }
    return rows;
  }

  const loadShape = () => getJSON("/api/candle_predictions").then((d) => {
    shape.list = d.predictions;
    shape.byCandle = new Map(d.predictions.map((p) => [toTs(p.candle_datetime), p]));
    renderShape();
  });

  // ------------------------------------------------------------------ direção
  const topBand = () => Math.min(...(state.meta?.coverage_bands ?? [0.1]));
  // faixa mais confiante (contorno na tabela e seta no gráfico): não existe quando a direção é uma regra simples (GOLD D1)
  const isTop = (h) => !simpleRule() && h.band !== null && h.band !== undefined && h.band <= topBand() + 1e-9;
  function setPredictions(list) {
    state.predictions = list;
    state.predByTime = new Map(list.map((p) => [toTs(p.candle_datetime), p]));
    renderMarkers();
    renderPrediction();
  }
  // Uma seta por candle, só nas previsões da faixa mais confiante; cor = resultado (detalhes na caixa flutuante)
  function renderMarkers() {
    const ms = [];
    if (layers.dir) for (const p of state.predictions) {
      const top = p.horizons.filter(isTop);
      if (!top.length) continue;
      const dirs = new Set(top.map((h) => h.prob_up > 0.5));
      const statuses = new Set(top.map((h) => h.status));
      const color = statuses.size === 1 && statuses.has("acerto") ? C.good
        : statuses.size === 1 && statuses.has("erro") ? C.critical : C.muted;
      const up = dirs.size === 1 ? [...dirs][0] : null;
      ms.push({ time: toTs(p.candle_datetime), color, size: 1, position: up === false ? "aboveBar" : "belowBar",
        shape: up === null ? "circle" : up ? "arrowUp" : "arrowDown" });
    }
    ms.sort((a, b) => a.time - b.time);
    markers.setMarkers(ms);
  }

  // ------------------------------------------------------------------ previsão: um bloco (direção + formato do candle)
  // Linhas = próximos candles (Próximo, +2, +3); colunas = Direção | Máxima | Mínima | Amplitude. Faixa de 80% e
  // distância até o fechamento ao passar o mouse (NCP.hoverTips). Colunas de um modelo que o ativo não tem: ocultas.
  // Rodapé: veredito de cada modelo, sempre visível (detalhes no ⓘ).
  function dirVerdict(m) {
    if (m.simple_rule) return { cls: "warn", icon: "⚠", head: `só para acompanhar${m.always ? ` (sempre prevê ${m.always})` : ""}`,
      text: `Regra simples, porque nenhum modelo treinado foi melhor nos testes.${m.always ? ` Acerta o mesmo que apostar sempre em ${m.always}.` : ""} Sem setas no gráfico.` };
    const u = m.utility, hs = (u?.horizontes ?? []).filter((h) => h.acerto !== null && h.breakeven !== null);
    const span = (k) => { const v = hs.map((h) => h[k]); const a = Math.min(...v), b = Math.max(...v);
      return Math.abs(a - b) < 5e-4 ? pct(a) : `${nf1.format(a * 100)}–${pct(b)}`; };
    const below = hs.filter((h) => h.acerto < h.breakeven);
    const source = (u?.origem ?? "").split(/[\s:(]/)[0];   // "holdout" ou "retreino"
    const nums = hs.length ? ` Acerto ${span("acerto")} x breakeven ${span("breakeven")} nas ${Math.round(u.faixa * 100)}% mais confiantes${source ? ` (${source})` : ""}.` : "";
    if (!m.proven_edge) return { cls: "warn", icon: "⚠", head: "só para acompanhar", text: `Não venceu as linhas de base.${below.length ? nums : ""}` };
    if (below.length) return { cls: "warn", icon: "⚠", head: "só para acompanhar", text: `Venceu as linhas de base, mas o acerto não cobre o spread.${nums}` };
    return { cls: "good", icon: "✓", head: "vantagem comprovada",
      text: nums ? `Venceu as linhas de base e o acerto cobre o spread.${nums}` : "Venceu as linhas de base. Acerto x breakeven: ligue o MLflow e reinicie o app." };
  }
  function shapeVerdict(m) {
    const outs = m.outputs ?? [], approved = m.approved_outputs ?? outs, missing = outs.filter((o) => !approved.includes(o));
    if (m.proven_edge) return { cls: "good", icon: "✓", head: "vantagem comprovada",
      text: m.by_mean ? `Na média das ${outs.length} saídas, errou menos que os métodos simples no holdout.` : "Venceu as linhas de base no holdout." };
    if (missing.length < outs.length) return { cls: "good", icon: "✓", head: "vantagem comprovada nas mostradas",
      text: `Só as saídas mostradas venceram as linhas de base (fora: ${missing.join(", ")}).` };
    return { cls: "warn", icon: "⚠", head: "sem vantagem comprovada", text: "Não venceu as linhas de base." };
  }
  function predFoot(dm, cm, showDir, showShape) {
    const line = (label, v) => `<div class="pf ${v.cls}"><span class="b-ico">${v.icon}</span><span>${label}: <b>${v.head}</b></span>${info(v.text)}</div>`;
    const items = [];
    if (showDir && dm.ok) items.push(line("Direção", dirVerdict(dm)));
    if (showShape && cm.ok) items.push(line("Máxima, mínima e amplitude", shapeVerdict(cm)));
    return items.length ? `<div class="pred-foot">${items.join("")}</div>` : "";
  }
  function currentDirection() {
    const s = state.status, lp = s?.latest_prediction;
    return s?.model?.ok && lp && s.mt5_ok && s.last_closed === lp.candle_datetime ? lp : null;
  }
  function renderPrediction() {           // bloco Previsão + taxa de acerto + log (mesmas fontes de dados)
    renderPredictionBlock();
    renderHitRate();
    renderLog();
  }
  function renderPredictionBlock() {
    const s = state.status, dm = s?.model ?? {}, cm = s?.candle_model ?? {}, body = $("pred-body");
    const showDir = !dm.disabled, showShape = !cm.disabled;
    $("pred-card").hidden = !showDir && !showShape;
    const dir = showDir ? currentDirection() : null, shp = showShape && cm.ok ? currentShape() : null;
    if (!dir && !shp) {
      const failed = [showDir && !dm.ok && `Direção: ${dm.error ?? "modelo indisponível"}`,
        showShape && !cm.ok && `Formato do candle: ${cm.error ?? "modelo indisponível"}`].filter(Boolean);
      const reason = s?.mt5_ok && failed.length ? `Modelo indisponível. ${failed.join(" · ")}` : noPrediction();
      const last = [state.predictions[state.predictions.length - 1], shape.list[shape.list.length - 1]]
        .filter(Boolean).map((p) => p.candle_datetime).sort().pop();
      body.innerHTML = emptyState(esc(reason), last ? `Última previsão: ${candleOf(fmtCandleStr(last))}.` : "");
      return;
    }
    const ref = (dir ?? shp).candle_datetime, close = state.bars.get(toTs(ref))?.close ?? shp?.close;
    const ns = [...new Set([...(dir ? dir.horizons.map((h) => h.n) : []), ...(shp ? horizonsOf(shp) : [])])].sort((a, b) => a - b);
    const tip = (t) => `data-hint="${esc(t)}" tabindex="0"`;
    const na = (t) => `<td class="na" ${tip(t)}>—</td>`;
    const dirMissing = dm.ok ? "Sem previsão de direção para este candle." : `Modelo de direção indisponível: ${dm.error ?? ""}`;
    const shapeMissing = !cm.ok ? `Modelo do formato do candle indisponível: ${cm.error ?? ""}` : (s?.candle_note ?? "Sem previsão do formato para este candle.");
    const dirCell = (n) => {
      const h = dir?.horizons.find((x) => x.n === n);
      if (!h) return na(dirMissing);
      const up = h.prob_up > 0.5, top = isTop(h);
      const t = `${pct(up ? h.prob_up : 1 - h.prob_up)} de chance de fechar ${up ? "acima" : "abaixo"} de ${close ? nf2.format(close) : "o fechamento atual"}`
        + (top ? " · entre as mais confiantes (seta no gráfico)." : ".");
      return `<td class="dir${top ? " top" : ""}" ${tip(t)}><span class="v"><span class="h-arrow ${up ? "up" : "down"}">${up ? "▲" : "▼"}</span>${pct(up ? h.prob_up : 1 - h.prob_up)}</span></td>`;
    };
    const levelCell = (comp, n) => {
      const o = shp ? outOf(shp, comp, n) : null;
      if (!shp) return na(shapeMissing);
      if (!usable(o)) return na(o ? `Sem previsão: ${whyNot(o)}.` : "Sem previsão para este candle.");
      const t = `Faixa de 80%: ${priceRange(o)} · ${signed(o.points[1], comp === "maxima" ? 1 : -1)} pts do fechamento.`;
      return `<td ${tip(t)}>${nf1.format(o.levels[1])}</td>`;
    };
    const ampCell = (n) => {
      const o = shp ? outOf(shp, "amplitude", n) : null;
      if (!shp) return na(shapeMissing);
      if (!usable(o)) return na(o ? `Sem previsão: ${whyNot(o)}.` : "Sem previsão para este candle.");
      return `<td ${tip(`Faixa de 80%: ${nf1.format(o.points[0])} – ${nf1.format(o.points[2])} pts.`)}>${nf1.format(o.points[1])}</td>`;
    };
    const head = `<tr><th></th>${showDir ? "<th>Direção<small>chance</small></th>" : ""}${showShape
      ? "<th>Máxima<small>preço</small></th><th>Mínima<small>preço</small></th><th>Amplitude<small>pts</small></th>" : ""}</tr>`;
    const rows = ns.map((n) => `<tr><th scope="row">${n === 1 ? "Próximo" : `+${n}`}<small>${stepLabel(n)}</small></th>`
      + (showDir ? dirCell(n) : "") + (showShape ? levelCell("maxima", n) + levelCell("minima", n) + ampCell(n) : "") + "</tr>").join("");
    body.innerHTML = `<table class="pred-table"><thead>${head}</thead><tbody>${rows}</tbody></table>`;
  }
  // o motivo fica só na faixa "agora", no topo do painel; os cartões dizem só que não há previsão
  const noPrediction = () => (state.status || state.ws === "down" ? "Sem previsão para o último candle fechado (motivo acima)." : "Conectando ao app…");
  function emptyState(reason, extra = "") {
    return `<div class="empty-state">
      <svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" stroke-width="2"/><path d="M12 7v5l3 2" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>
      <div>${reason}${extra ? `<span class="last">${extra}</span>` : ""}</div></div>`;
  }

  // ------------------------------------------------------------------ taxa de acerto (painel) e log (abaixo do gráfico)
  // Os dois leem as previsões ao vivo já carregadas (/api/predictions e /api/candle_predictions: as 300 mais recentes
  // de cada registro, todas as versões do modelo; uma por candle). Direção: acerto = status do servidor ("acerto" /
  // "erro"; pendentes e sem resultado de fim de semana ficam de fora). Máxima, mínima e amplitude: acerto = o real caiu
  // dentro da faixa de 80% (mesma regra da caixa flutuante do gráfico); só saídas aprovadas e da mesma semana.
  const HIT_WINDOW = 20;          // pedido do usuário: últimas 20 previsões apuradas de cada linha
  const LOG_ROWS = 10;            // o título do log diz "Últimas 10 Previsões"
  const SHAPE_COMPS = ["maxima", "minima", "amplitude"];
  const byCandle = (list) => { const m = new Map(); for (const p of list) m.set(p.candle_datetime, p); return m; };
  const shapeResolved = (o) => usable(o) && o.status === "resolvido" && o.real_pct !== null && o.real_pct !== undefined;
  const horizonLabel = (n) => `${n === 1 ? "Próximo" : `+${n}`}<small>${stepLabel(n)}</small>`;
  function visibleModels() {
    const s = state.status;
    return { showDir: !s?.model?.disabled, showShape: !s?.candle_model?.disabled };
  }
  function horizonsIn(dirs, shapes) {
    const ns = new Set();
    for (const p of dirs) p.horizons.forEach((h) => ns.add(h.n));
    for (const p of shapes) p.outputs.forEach((o) => ns.add(o.n));
    return [...ns].sort((a, b) => a - b);
  }

  function renderHitRate() {
    const { showDir, showShape } = visibleModels(), body = $("hit-body");
    const foot = predFoot(state.status?.model ?? {}, state.status?.candle_model ?? {}, showDir, showShape);   // veredito de cada modelo
    $("hit-card").hidden = !showDir && !showShape;
    const dirs = [...byCandle(showDir ? state.predictions : []).values()].reverse();     // mais recente primeiro
    const shapes = [...byCandle(showShape ? shape.list : []).values()].reverse();
    const ns = horizonsIn(dirs, shapes);
    if (!ns.length) { body.innerHTML = emptyState("Nenhuma previsão apurada ainda neste ativo.") + foot; return; }
    const tip = (t) => `data-hint="${esc(t)}" tabindex="0"`;
    const cell = (hits) => {           // hits = [{t, ok}] do mais recente para o mais antigo
      if (!hits.length) return `<td class="na" ${tip("Nenhuma previsão apurada ainda.")}>—</td>`;
      const k = hits.filter((x) => x.ok).length, m = hits.length;
      const t = `${k} de ${m} acertos · candles de ${fmtCandleStr(hits[m - 1].t)} a ${fmtCandleStr(hits[0].t)}`
        + (m < HIT_WINDOW ? ` (só ${m} apuradas até agora).` : ".");
      return `<td ${tip(t)}>${Math.round((k / m) * 100)}% <small>(${k}/${m})</small></td>`;
    };
    const dirHits = (n) => dirs.flatMap((p) => {
      const h = p.horizons.find((x) => x.n === n);
      return h && (h.status === "acerto" || h.status === "erro") ? [{ t: p.candle_datetime, ok: h.status === "acerto" }] : [];
    }).slice(0, HIT_WINDOW);
    const shapeHits = (comp, n) => shapes.flatMap((p) => {
      const o = outOf(p, comp, n);
      return shapeResolved(o) ? [{ t: p.candle_datetime, ok: insideBand(o) }] : [];
    }).slice(0, HIT_WINDOW);
    const head = `<tr><th></th>${showDir ? "<th>Direção</th>" : ""}${showShape ? "<th>Máxima</th><th>Mínima</th><th>Amplitude</th>" : ""}</tr>`;
    const rows = ns.map((n) => `<tr><th scope="row">${horizonLabel(n)}</th>${showDir ? cell(dirHits(n)) : ""}`
      + (showShape ? SHAPE_COMPS.map((c) => cell(shapeHits(c, n))).join("") : "") + "</tr>").join("");
    body.innerHTML = `<table class="pred-table hit-table"><thead>${head}</thead><tbody>${rows}</tbody></table>${foot}`;
  }

  // o log começa sempre fechado (pedido do usuário): abre e fecha só durante a visita
  function renderLog() {
    const { showDir, showShape } = visibleModels();
    $("log-card").hidden = !showDir && !showShape;
    const dirs = byCandle(showDir ? state.predictions : []), shapes = byCandle(showShape ? shape.list : []);
    const times = [...new Set([...dirs.keys(), ...shapes.keys()])].sort().reverse().slice(0, LOG_ROWS);
    const ns = horizonsIn(times.map((t) => dirs.get(t)).filter(Boolean), times.map((t) => shapes.get(t)).filter(Boolean));
    const comps = [...(showDir ? ["dir"] : []), ...(showShape ? SHAPE_COMPS : [])];
    const NAMES = { dir: "Direção", maxima: "Máxima", minima: "Mínima", amplitude: "Amplitude" };
    $("log-head").innerHTML = `<tr><th rowspan="2" class="c-candle">Candle</th>${ns.map((n) => `<th colspan="${comps.length}" class="grp">${horizonLabel(n)}</th>`).join("")}</tr>`
      + `<tr>${ns.map(() => comps.map((c, i) => `<th class="${i === 0 ? "g0" : ""}">${NAMES[c]}</th>`).join("")).join("")}</tr>`;
    if (!times.length) {
      $("log-body").innerHTML = `<tr><td colspan="${1 + Math.max(1, ns.length * comps.length)}" class="empty">Nenhuma previsão registrada ainda. Elas aparecem aqui quando um candle fecha com o mercado aberto.</td></tr>`;
      return;
    }
    const tip = (t) => `data-hint="${esc(t)}" tabindex="0"`;
    const na = (t, g0) => `<td class="na${g0 ? " g0" : ""}" ${tip(t)}>—</td>`;
    const glyph = (st) => `<span class="st ${st.cls}">${st.glyph}</span>`;
    const SHAPE_ST = { dentro: { glyph: "✓", cls: "good", label: "dentro da faixa" }, fora: { glyph: "✗", cls: "bad", label: "fora da faixa" } };
    const dirCell = (p, n, g0) => {
      const h = p?.horizons.find((x) => x.n === n);
      if (!h) return na("Sem previsão de direção para este candle.", g0);
      const up = h.prob_up > 0.5, st = statusOf(h), top = isTop(h);
      const t = `${pct(up ? h.prob_up : 1 - h.prob_up)} de chance de ${up ? "alta" : "baixa"} · ${st.label}${top ? " · entre as mais confiantes (ganhou seta no gráfico)" : ""}.`;
      return `<td class="${g0 ? "g0" : ""}" ${tip(t)}><span class="cell${top ? " top" : ""}"><span class="arr ${up ? "up" : "down"}">${up ? "▲" : "▼"}</span><span class="pct">${Math.round((up ? h.prob_up : 1 - h.prob_up) * 100)}</span>${glyph(st)}</span></td>`;
    };
    const shapeCell = (p, comp, n, g0) => {
      if (!p) return na("Sem previsão do formato para este candle.", g0);
      const o = outOf(p, comp, n);
      if (!usable(o)) return na(o ? `Sem previsão: ${whyNot(o)}.` : "Sem previsão para este candle.", g0);
      const amp = comp === "amplitude", sign = comp === "maxima" ? 1 : -1;
      const value = amp ? o.points[1] : o.levels[1];
      const band = amp ? `${nf1.format(o.points[0])} – ${nf1.format(o.points[2])} pts` : priceRange(o);
      let st = STATUS.pendente, real = "real ainda pendente";
      if (shapeResolved(o)) {
        st = insideBand(o) ? SHAPE_ST.dentro : SHAPE_ST.fora;
        real = `real ${amp ? `${nf1.format(o.real_points)} pts` : nf1.format(p.close + sign * o.real_points)} (${st.label})`;
      }
      return `<td class="${g0 ? "g0" : ""}" ${tip(`Mediana ${nf1.format(value)}${amp ? " pts" : ""} · faixa de 80%: ${band} · ${real}.`)}><span class="cell"><span>${nf1.format(value)}</span>${glyph(st)}</span></td>`;
    };
    $("log-body").innerHTML = times.map((t) => {
      const d = dirs.get(t), s = shapes.get(t);
      const cells = ns.map((n) => comps.map((c, i) => (c === "dir" ? dirCell(d, n, i === 0) : shapeCell(s, c, n, i === 0))).join("")).join("");
      return `<tr data-t="${toTs(t)}"><td class="c-candle" title="Clique para ver no gráfico">${fmtCandleStr(t)}</td>${cells}</tr>`;
    }).join("");
  }
  $("log-body").addEventListener("click", (e) => {
    const tr = e.target.closest("tr[data-t]");
    if (!tr) return;
    const idx = state.times.indexOf(Number(tr.dataset.t));
    if (idx >= 0) chart.timeScale().setVisibleLogicalRange({ from: idx - 40, to: idx + 20 });
  });

  // ------------------------------------------------------------------ agora: o que está acontecendo
  function renderNow() {
    const s = state.status, el = $("now");
    let cls = "", main = "", sub = "", clock = "";
    const noModels = s?.model?.disabled && s?.candle_model?.disabled ? "Este ativo ainda não tem previsões." : "";
    const current = [s?.latest_prediction, s?.latest_candle_prediction].some((p) => p && p.candle_datetime === s.last_closed);
    const note = s?.prediction_note ?? s?.candle_note;
    const using = () => `Previsões com o ${candleOf(daily() ? fmtCandleStr(s.last_closed) : hm(toTs(s.last_closed)))}.`;
    state.nextClose = null;
    if (state.ws === "down") { cls = "bad"; main = "Sem conexão com o app"; sub = "Tentando reconectar… Nenhuma previsão até voltar."; }
    else if (!s) { main = "Conectando ao app…"; }
    else if (!s.mt5_ok) { cls = "bad"; main = "MT5 indisponível"; sub = `${s.mt5_error ?? "sem conexão"}. Nenhuma previsão até reconectar.`; }
    else if (!s.market_open) {
      cls = "idle"; main = "Mercado fechado";
      // diário: a previsão da sexta sai com o mercado fechado e vale para a semana seguinte
      sub = daily() && current ? using()
        : [s.last_closed && `Último candle fechado: ${fmtCandleStr(s.last_closed)}.`, noModels || (daily() && note)].filter(Boolean).join(" ");
    } else {
      if (s.forming) state.nextClose = toTs(s.forming.time) + tfMinutes() * 60;
      main = state.nextClose ? `Próximo fechamento às ${hm(state.nextClose)}` : "Aguardando o candle em formação…";
      if (current && s.last_closed) sub = using();
      else if (noModels) sub = noModels;
      else { cls = "warn"; sub = note ?? "Sem previsão para o último candle fechado."; }
      clock = `<span class="now-count tabular" id="now-count">${countdown()}</span>`;
    }
    el.className = `now ${cls}`;
    el.innerHTML = `<div class="now-text"><b>${main}</b>${sub ? `<span>${esc(sub)}</span>` : ""}</div>${clock}`;
  }
  const serverNow = () => (state.clockOffset === null ? null : (Date.now() + state.clockOffset) / 1000);
  function countdown() {
    const now = serverNow();
    if (state.nextClose === null || now === null) return "";
    const left = Math.round(state.nextClose - now);
    if (left <= 0) return "fechando…";
    const h = Math.floor(left / 3600), m = Math.floor((left % 3600) / 60), sec = left % 60;
    return h ? `${h}:${pad(m)}:${pad(sec)}` : `${pad(m)}:${pad(sec)}`;
  }

  // ------------------------------------------------------------------ status (um indicador + detalhes)
  window.NCP.popover($("status-btn"), $("status-pop"));
  const modelLine = (m, what) => (m?.disabled ? "não usado neste ativo"
    : !m?.ok ? `indisponível${m?.error ? `: ${m.error}` : ""}` : `v${m.version} · ${m.source} · treinado até ${fmtStr(m.trained_until, true)}`);
  // ------------------------------------------------------------------ reiniciar o app (botão no topo, com confirmação)
  // POST /api/restart com o cabeçalho X-NCP-Acao (outro site não consegue enviá-lo); o servidor abre o app de novo numa
  // janela nova (ncp.live.restart) e se encerra. Enquanto isso a página fica só com o fundo escuro e "Reiniciando o
  // app…" no centro (#restart-overlay); quando um processo novo responde (pid diferente em /api/meta), recarrega.
  // Desiste no mesmo limite da splash screen (90 s).
  const RESTART_TIMEOUT_MS = 90000;
  const setRestartPop = window.NCP.popover($("restart-btn"), $("restart-pop"), () => { $("restart-err").hidden = true; });
  $("restart-cancel").addEventListener("click", () => setRestartPop(false));
  $("restart-go").addEventListener("click", async () => {
    const go = $("restart-go");
    go.disabled = true;
    go.textContent = "Reiniciando…";
    try {
      const r = await fetch("/api/restart", { method: "POST", headers: { "X-NCP-Acao": "reiniciar" } });
      const d = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(d.detail ?? `resposta ${r.status}`);
      setRestartPop(false);
      state.restart = { since: Date.now(), pid: d.pid };
      $("restart-overlay").hidden = false;
      document.querySelectorAll("nav, header, main").forEach((el) => { el.inert = true; });   // nada por trás recebe foco
      document.title = "Reiniciando o app… · Next Candle";
      setTimeout(waitRestart, 1500);
    } catch (e) {
      $("restart-err").textContent = `Não foi possível reiniciar: ${e.message}`;
      $("restart-err").hidden = false;
    } finally {
      go.disabled = false;
      go.textContent = "Reiniciar";
    }
  });
  async function waitRestart() {
    if (Date.now() - state.restart.since > RESTART_TIMEOUT_MS) {
      $("restart-spin").style.display = "none";   // <svg> não tem a propriedade hidden
      $("restart-text").textContent = "O app não voltou";
      $("restart-sub").textContent = "Feche a janela do app (cmd), se ainda estiver aberta na barra de tarefas, e abra pelo atalho.";
      $("restart-sub").hidden = false;
      return;
    }
    try {
      const r = await fetch("/api/meta", { cache: "no-store" });
      if (r.ok && (await r.json()).pid !== state.restart.pid) { location.reload(); return; }
    } catch { /* fora do ar enquanto reinicia */ }
    setTimeout(waitRestart, 1000);
  }

  function renderStatus() {
    const s = state.status, m = s?.model, sm = s?.candle_model;
    const failed = (x) => x && !x.ok && !x.disabled;
    let cls, text;
    if (state.ws === "down") [cls, text] = ["bad", "Sem conexão"];
    else if (!s) [cls, text] = ["idle", "Conectando…"];
    else if (!s.mt5_ok) [cls, text] = ["bad", "MT5 desconectado"];
    else if (failed(m) || failed(sm)) [cls, text] = ["warn", "Modelo indisponível"];
    else if (!s.market_open) [cls, text] = ["idle", "Mercado fechado"];
    else [cls, text] = ["ok live", "Ao vivo"];
    $("status-btn").className = `status-pill ${cls}`;
    $("status-text").textContent = text;
    const warnings = [...(m?.warnings ?? []), ...(sm?.warnings ?? [])];
    const rows = [
      ["App", state.ws === "down" ? "sem conexão · reconectando…" : state.ws === "ok" ? "conectado" : "conectando…"],
      ["MT5", !s ? "—" : s.mt5_ok ? `conectado${s.last_tick ? ` · último tick ${fmtStr(s.last_tick)}` : ""}` : `desconectado${s.mt5_error ? `: ${s.mt5_error}` : ""}`],
      ["Mercado", !s?.mt5_ok ? "—" : s.market_open ? "aberto" : "fechado"],
      ["Direção", modelLine(m)],
      ["Formato do candle", modelLine(sm)],
    ];
    const offline = warnings.some((w) => w.startsWith("MLflow indisponível"));
    const others = [...new Set(warnings.filter((w) => !w.startsWith("MLflow indisponível")))];
    if (offline) rows.push(["MLflow", "desligado · modelos das cópias locais"]);
    if (others.length) rows.push(["Avisos", others.join(" ")]);
    $("status-list").innerHTML = rows.map(([k, v]) => `<div><dt>${k}</dt><dd>${esc(v)}</dd></div>`).join("");
  }

  function applyStatus(s) {
    state.status = s;
    if (s.server_now) state.clockOffset = toTs(s.server_now) * 1000 - Date.now();
    document.querySelector('input[data-layer="dir"]').closest("label").hidden = simpleRule();   // sem setas: sem a camada
    syncLayerInputs();
    renderStatus();
    renderNow();
    renderShape();   // também redesenha o bloco Previsão
  }
  setInterval(() => {
    const now = serverNow();
    if (now === null) return;
    const d = new Date(now * 1000);
    $("clock").textContent = `${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}:${pad(d.getUTCSeconds())}`;
    const c = $("now-count");
    if (c) c.textContent = countdown();
  }, 1000);

  // ------------------------------------------------------------------ dados e WebSocket
  // Instrumento (ativo + tempo gráfico) vem da URL (?instrumento=); sem ele, o servidor usa o padrão.
  const INST = new URLSearchParams(location.search).get("instrumento");
  const api = (p) => (INST ? `${p}${p.includes("?") ? "&" : "?"}instrumento=${encodeURIComponent(INST)}` : p);
  const getJSON = (url) => fetch(api(url)).then((r) => { if (!r.ok) throw new Error(`${url}: ${r.status}`); return r.json(); });
  const loadPredictions = () => getJSON("/api/predictions").then((d) => setPredictions(d.predictions));
  const setWs = (v) => { state.ws = v; renderStatus(); renderNow(); };

  function connect(delay = 1000) {
    const ws = new WebSocket(`ws://${location.host}${api("/ws")}`);
    ws.onopen = () => { setWs("ok"); delay = 1000; };
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      window.dispatchEvent(new CustomEvent("ncp:event", { detail: msg }));   // guia Desempenho (perf.js)
      if (msg.type === "candle") upsertBar(msg.candle);
      else if (msg.type === "closed") getJSON("/api/candles").then((d) => { setAllBars(d.candles); if (struct.loaded) loadStructure(); });   // valores finais dos fechados
      else if (msg.type === "status") applyStatus(msg.status);
      else if (msg.type === "prediction" || msg.type === "predictions_updated") loadPredictions();
      else if (msg.type === "candle_prediction" || msg.type === "candle_predictions_updated") loadShape();
    };
    ws.onclose = () => {
      setWs("down");
      setTimeout(() => connect(Math.min(delay * 2, 10000)), delay);
    };
  }

  function setupInstrument(meta) {
    const label = `${meta.symbol} ${meta.timeframe}`;
    $("symbol").textContent = meta.symbol;
    $("timeframe").textContent = meta.timeframe;
    document.title = `Next Candle · ${label}`;
    $("chart").setAttribute("aria-label", `Gráfico de candles do ${label}`);
    chart.applyOptions({ timeScale: { timeVisible: !daily() } });
    const ma = meta.moving_averages;   // ausente só com um servidor de versão anterior (até reiniciar o app)
    if (ma) {
      $("ema-name").firstChild.textContent = `EMA${ma.ema}`;
      $("sma-name").firstChild.textContent = `SMA${ma.sma}`;
      $("ema-sub").textContent = `exponencial de ${ma.ema} períodos pelo fechamento do ${meta.timeframe} · referência das barras de gap`;
      $("sma-sub").textContent = `simples de ${ma.sma} períodos pelo fechamento do ${meta.timeframe}`;
    }
    $("top-band").textContent = `${Math.round(topBand() * 100)}%`;
    const list = meta.instrumentos ?? [];
    // volta ao último instrumento escolhido quando a URL não diz qual (texto puro, como nas versões anteriores)
    let saved = null;
    try { saved = (localStorage.getItem("ncp.instrumento") || "").replace(/^"|"$/g, "") || null; } catch { /* sem storage */ }
    if (!INST && saved && saved !== meta.instrumento && list.some((i) => i.nome === saved)) {
      location.replace(`?instrumento=${encodeURIComponent(saved)}`);
      return false;
    }
    try { localStorage.setItem("ncp.instrumento", meta.instrumento); } catch { /* sem storage */ }
    if (list.length < 2) return true;
    const sw = $("inst-switch");
    sw.innerHTML = list.map((i) => `<button type="button" class="inst-btn${i.nome === meta.instrumento ? " active" : ""}" role="radio"
      aria-checked="${i.nome === meta.instrumento}" data-inst="${esc(i.nome)}">${esc(i.symbol)} <span>${esc(i.timeframe)}</span></button>`).join("");
    sw.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
      if (b.dataset.inst !== meta.instrumento) location.search = `?instrumento=${encodeURIComponent(b.dataset.inst)}`;   // mantém a guia (#desempenho)
    }));
    return true;
  }

  async function init() {
    syncLayerInputs();
    renderStatus();
    renderNow();
    state.meta = await getJSON("/api/meta");
    if (setupInstrument(state.meta) === false) return;   // indo para o instrumento salvo
    const [c, st] = await Promise.all([getJSON("/api/candles"), getJSON("/api/status")]);
    setAllBars(c.candles);
    chart.timeScale().setVisibleLogicalRange({ from: c.candles.length - 120, to: c.candles.length + 4 });
    applyStatus(st);
    await loadPredictions();
    await loadShape();
    if (struct.on.size) loadStructure().catch((e) => console.error(e));
    connect();
  }
  init().catch((e) => { state.ws = "down"; renderStatus(); $("now").innerHTML = emptyState(`Erro ao iniciar: ${esc(String(e))}`); console.error(e); })
    .finally(() => window.NCP.ready());
})();
