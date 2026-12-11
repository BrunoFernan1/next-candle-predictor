/* Next Candle — front-end do app ao vivo (somente visualização; nenhuma ordem é enviada). */
(() => {
  "use strict";
  const LWC = window.LightweightCharts;
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const C = {
    surface: css("--surface"), text: css("--text-secondary"), muted: css("--muted"), grid: css("--grid"),
    axis: css("--axis"), up: css("--up"), down: css("--down"), good: css("--good"), critical: css("--critical"),
    ghostLine: css("--ghost-line"), ghostWash: css("--ghost-wash"), ghostWashPast: css("--ghost-wash-past"),
  };
  const $ = (id) => document.getElementById(id);

  const nf2 = new Intl.NumberFormat("pt-BR", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const nf0 = new Intl.NumberFormat("pt-BR", { maximumFractionDigits: 0 });
  const nf1 = new Intl.NumberFormat("pt-BR", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
  const pct = (p) => `${(p * 100).toLocaleString("pt-BR", { minimumFractionDigits: 1, maximumFractionDigits: 1 })}%`;
  const pad = (n) => String(n).padStart(2, "0");

  // Horários chegam no relógio do servidor (Berlim) sem fuso; o gráfico os exibe como estão (igual ao MT5).
  const toTs = (s) => { const [d, t] = s.split(" "); const [Y, M, D] = d.split("-").map(Number); const [h, m, sec] = t.split(":").map(Number); return Date.UTC(Y, M - 1, D, h, m, sec) / 1000; };
  const fmtTs = (ts, withYear = false) => { const d = new Date(ts * 1000); return `${pad(d.getUTCDate())}/${pad(d.getUTCMonth() + 1)}${withYear ? "/" + d.getUTCFullYear() : ""} ${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}`; };
  const fmtStr = (s, withYear) => fmtTs(toTs(s), withYear);

  const HORIZON_NAME = { 1: "Próximo candle", 2: "Em 2 candles", 3: "Em 3 candles" };
  const fmtMinutes = (m) => (m % 60 === 0 ? `${m / 60}h` : m > 60 ? `${Math.floor(m / 60)}h${pad(m % 60)}` : `${m}min`);
  const horizonLabel = (n) => [HORIZON_NAME[n] || `Em ${n} candles`, `+${fmtMinutes(n * (state.meta?.timeframe_minutes ?? 60))}`];
  const STATUS = {
    acerto: { glyph: "✓", cls: "good", color: () => C.good, label: "acerto" },
    erro: { glyph: "✗", cls: "bad", color: () => C.critical, label: "erro" },
    pendente: { glyph: "●", cls: "pending", color: () => C.muted, label: "pendente" },
    sem_target: { glyph: "–", cls: "none", color: () => C.muted, label: "sem resultado (fim de semana)" },
  };

  const state = { meta: null, status: null, bars: new Map(), predictions: [], predByTime: new Map(), clockOffset: null };

  // ------------------------------------------------------------------ gráfico
  const chart = LWC.createChart($("chart"), {
    autoSize: true,
    layout: { background: { type: "solid", color: C.surface }, textColor: C.muted, fontFamily: "system-ui, -apple-system, 'Segoe UI', sans-serif", fontSize: 12, attributionLogo: true },
    grid: { vertLines: { color: C.grid }, horzLines: { color: C.grid } },
    crosshair: { mode: LWC.CrosshairMode.Normal,
      vertLine: { color: C.axis, labelBackgroundColor: "#383835" }, horzLine: { color: C.axis, labelBackgroundColor: "#383835" } },
    rightPriceScale: { borderColor: C.axis, scaleMargins: { top: 0.08, bottom: 0.24 } },
    timeScale: { borderColor: C.axis, timeVisible: true, secondsVisible: false, rightOffset: 6, barSpacing: 9 },
    localization: { locale: "pt-BR", timeFormatter: (t) => fmtTs(t, true), priceFormatter: (p) => nf2.format(p) },
  });
  const candles = chart.addSeries(LWC.CandlestickSeries, {
    upColor: C.up, downColor: C.down, borderUpColor: C.up, borderDownColor: C.down, wickUpColor: C.up, wickDownColor: C.down,
    priceLineColor: C.muted, priceLineStyle: 2,
  });
  const volume = chart.addSeries(LWC.HistogramSeries, { priceScaleId: "vol", priceFormat: { type: "volume" }, lastValueVisible: false, priceLineVisible: false });
  chart.priceScale("vol").applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } });
  const markers = LWC.createSeriesMarkers(candles, []);
  const structMarkers = LWC.createSeriesMarkers(candles, []);
  const emaLine = chart.addSeries(LWC.LineSeries, { color: C.text, lineWidth: 1, priceLineVisible: false,
    lastValueVisible: false, crosshairMarkerVisible: false, visible: false });

  const volColor = (b) => (b.close >= b.open ? "rgba(57,135,229,0.35)" : "rgba(230,103,103,0.35)");
  function toBar(c) { return { time: toTs(c.time), open: c.open, high: c.high, low: c.low, close: c.close, volume: c.volume }; }
  function upsertBar(c) {
    const b = toBar(c);
    const last = state.lastTime ?? 0;
    if (b.time < last) return;   // a série só aceita atualizar o último candle ou anexar
    state.bars.set(b.time, b);
    candles.update({ time: b.time, open: b.open, high: b.high, low: b.low, close: b.close });
    volume.update({ time: b.time, value: b.volume, color: volColor(b) });
    state.lastTime = b.time;
    if (!state.hovering) showReadout(b.time);
  }
  function setAllBars(list) {
    const bars = list.map(toBar);
    state.bars = new Map(bars.map((b) => [b.time, b]));
    candles.setData(bars.map(({ volume: _v, ...o }) => o));
    volume.setData(bars.map((b) => ({ time: b.time, value: b.volume, color: volColor(b) })));
    state.lastTime = bars.length ? bars[bars.length - 1].time : 0;
    showReadout(state.lastTime);
  }

  // ------------------------------------------------------------------ leitura sob o cursor
  function showReadout(time) {
    const b = state.bars.get(time);
    if (!b) return;
    const prev = state.bars.get([...state.bars.keys()].filter((t) => t < time).pop());
    const chg = prev ? (b.close / prev.close - 1) * 100 : null;
    $("ro-time").textContent = fmtTs(time, true);
    $("ro-o").textContent = nf2.format(b.open);
    $("ro-h").textContent = nf2.format(b.high);
    $("ro-l").textContent = nf2.format(b.low);
    $("ro-c").textContent = nf2.format(b.close);
    $("ro-chg").textContent = chg === null ? "—" : `${chg >= 0 ? "+" : ""}${chg.toLocaleString("pt-BR", { maximumFractionDigits: 2 })}%`;
    $("ro-v").textContent = nf0.format(b.volume);
    showStructure(time);
    showShape(time);
    const p = state.predByTime.get(time);
    const box = $("ro-pred");
    if (p) {
      box.hidden = false;
      box.innerHTML = `<span>Previsão feita neste candle (v${p.model_version}):</span>` + p.horizons.map((h) => {
        const up = h.prob_up > 0.5, st = STATUS[h.status] || STATUS.pendente;
        return `<span>+${h.n}: <b style="color:${up ? C.up : C.down}">${up ? "▲" : "▼"}</b> ${pct(h.prob_up)} <span style="color:${st.color()}">${st.glyph}</span> ${st.label}</span>`;
      }).join("");
    } else box.hidden = true;
  }
  chart.subscribeCrosshairMove((param) => {
    state.hovering = Boolean(param.time);
    showReadout(param.time ?? state.lastTime);
  });

  // ------------------------------------------------------------------ estrutura (Brooks): conferência das regras
  const struct = { rows: [], byTime: new Map(), on: new Set(), loaded: false };
  try { JSON.parse(localStorage.getItem("ncp.struct") || "[]").forEach((k) => struct.on.add(k)); } catch { /* sem storage */ }
  const saveStruct = () => { try { localStorage.setItem("ncp.struct", JSON.stringify([...struct.on])); } catch { /* sem storage */ } };

  function renderStructure() {
    document.querySelectorAll(".tg[data-k]").forEach((b) => b.setAttribute("aria-pressed", String(struct.on.has(b.dataset.k))));
    emaLine.applyOptions({ visible: struct.on.has("ema") });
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
    if (!state.hovering) showReadout(state.lastTime);
  }

  function showStructure(time) {
    const box = $("ro-struct"), r = struct.byTime.get(time);
    if (!struct.on.size || !r) { box.hidden = true; return; }
    const parts = [`<span>Estrutura:</span>`];
    if (r.swing) parts.push(`<span><b>${r.swing === "topo" ? "Topo" : "Fundo"} de swing</b> (conhecido no fechamento da barra seguinte)</span>`);
    if (r.h) parts.push(`<span>sinal <b>H${r.h}</b></span>`);
    if (r.l) parts.push(`<span>sinal <b>L${r.l}</b></span>`);
    parts.push(`<span>contagem H <b>${r.h_count}</b> · L <b>${r.l_count}</b></span>`);
    parts.push(`<span>micro canal ↑ <b>${r.mc_bull}</b> · ↓ <b>${r.mc_bear}</b> barras</span>`);
    if (r.ema_gap !== null) parts.push(`<span>gap da EMA20 <b>${r.ema_gap === 0 ? "toca a média" : `${Math.abs(r.ema_gap)} barra(s) ${r.ema_gap > 0 ? "acima" : "abaixo"}`}</b></span>`);
    if (r.reversal) parts.push(`<span>reversão <b>${r.reversal > 0 ? "de alta" : "de baixa"}</b></span>`);
    if (r.pattern) parts.push(`<span><b>${r.pattern}</b></span>`);
    box.innerHTML = parts.join("");
    box.hidden = false;
  }

  async function loadStructure() {
    const d = await getJSON(`/api/structure?limit=${state.bars.size || 500}`);
    struct.rows = d.rows;
    struct.byTime = new Map(d.rows.map((r) => [toTs(r.time), r]));
    if (!struct.loaded && !$("mc-min").value) $("mc-min").value = d.mc_default_min;
    struct.loaded = true;
    emaLine.setData(d.rows.map((r) => ({ time: toTs(r.time), value: r.ema })));
    renderStructure();
  }
  document.querySelectorAll(".tg[data-k]").forEach((b) => b.addEventListener("click", () => {
    const k = b.dataset.k;
    if (struct.on.has(k)) struct.on.delete(k); else struct.on.add(k);
    saveStruct();
    if (!struct.loaded) loadStructure().catch((e) => console.error(e)); else renderStructure();
  }));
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
  const shape = { list: [], byCandle: new Map(), on: new Set(["next"]), lines: [] };
  try { const saved = localStorage.getItem("ncp.shape"); if (saved) shape.on = new Set(JSON.parse(saved)); } catch { /* sem storage */ }

  // pontos em relação ao fechamento: máxima acima (+), mínima abaixo (−). Em t+2/t+3 a máxima pode ficar abaixo
  // do fechamento (preço caiu) e a mínima acima (preço subiu): o sinal mostrado é o do valor real.
  const signed = (v, sign) => { const x = sign < 0 ? -v : v; return `${x < 0 ? "−" : "+"}${nf1.format(Math.abs(x))}`; };
  const outOf = (p, comp, n) => p.outputs.find((o) => o.component === comp && o.n === n);
  const usable = (o) => Boolean(o && o.aprovada && o.valido);
  const horizonsOf = (p) => [...new Set(p.outputs.map((o) => o.n))].sort((a, b) => a - b);
  function currentShape() {
    const s = state.status, lp = s?.latest_candle_prediction;
    return lp && s.mt5_ok && s.last_closed === lp.candle_datetime ? lp : null;
  }
  function shapeItem(p, n, kind) {
    const hi = outOf(p, "maxima", n), lo = outOf(p, "minima", n);
    return usable(hi) && usable(lo) ? { time: toTs(p.candle_datetime), n, hi: hi.levels, lo: lo.levels, kind } : null;
  }
  function renderShape() {
    document.querySelectorAll(".tg[data-s]").forEach((b) => b.setAttribute("aria-pressed", String(shape.on.has(b.dataset.s))));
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
    renderShapeCard(cur);
  }

  function showShape(time) {
    const box = $("ro-shape");
    if (!shape.on.size) { box.hidden = true; return; }
    const times = [...state.bars.keys()], i = times.indexOf(time), cur = currentShape();
    const predAt = (t) => shape.byCandle.get(t) ?? (cur && toTs(cur.candle_datetime) === t ? cur : null);
    const range = (o, sign) => `${signed(o.points[0], sign)} a ${signed(o.points[2], sign)} (${signed(o.points[1], sign)})`;
    const check = (o) => {
      if (o.status !== "resolvido") return "";
      const inside = o.real_pct >= o.pct[0] && o.real_pct <= o.pct[2];
      return ` <span class="${inside ? "in" : "out"}">${inside ? "✓" : "✗"}</span>`;
    };
    const parts = [];
    for (let n = 1; n <= 3 && i - n >= 0; n++) {
      const p = predAt(times[i - n]);
      if (!p) continue;
      const hi = outOf(p, "maxima", n), lo = outOf(p, "minima", n);
      if (!usable(hi) || !usable(lo)) continue;
      const amp = outOf(p, "amplitude", n);
      const ampTxt = usable(amp) ? ` · amplitude ${nf1.format(amp.points[0])} a ${nf1.format(amp.points[2])}${check(amp)}` : "";
      parts.push(`<span>prevista ${n === 1 ? "1 candle" : `${n} candles`} antes (${fmtStr(p.candle_datetime)}, v${p.model_version}): `
        + `máx <b>${range(hi, 1)}</b>${check(hi)} · mín <b>${range(lo, -1)}</b>${check(lo)}${ampTxt} pts</span>`);
    }
    if (!parts.length) { box.hidden = true; return; }
    box.innerHTML = `<span>Faixas previstas para este candle (80%, mediana entre parênteses):</span>` + parts.join("");
    box.hidden = false;
  }

  function renderShapeCard(cur) {
    const m = state.status?.candle_model, body = $("shape-body");
    $("shape-title").textContent = (m?.horizons?.length ?? 1) > 1 ? "Próximos candles" : "Próximo candle";
    if (!m?.ok) {
      $("shape-sub").textContent = "indisponível";
      body.innerHTML = emptyState(m?.error ?? "Modelo do formato do candle não carregado.");
      return;
    }
    if (!cur) {
      const last = shape.list[shape.list.length - 1];
      $("shape-sub").textContent = "sem previsão para o candle atual";
      body.innerHTML = emptyState(state.status?.candle_note ?? noPredictionReason(state.status),
        last ? `Última previsão: candle das ${fmtStr(last.candle_datetime)}.` : "");
      return;
    }
    $("shape-sub").textContent = `candle das ${fmtStr(cur.candle_datetime)} · v${cur.model_version}`;
    const hs = horizonsOf(cur);
    const cell = (comp, n, sign) => {
      const o = outOf(cur, comp, n);
      if (!o) return `<td class="sc-none">—</td>`;
      if (!o.aprovada) return `<td class="sc-none" title="Não venceu todas as linhas de base no holdout: não é mostrada">—<small>não aprovada</small></td>`;
      if (!o.valido) return `<td class="sc-none" title="O candle cairia na semana seguinte (o modelo não foi treinado para isso)">—<small>fim de semana</small></td>`;
      const fmt = (v) => (sign ? signed(v, sign) : nf1.format(v));
      return `<td><b>${fmt(o.points[1])}</b>${o.levels ? `<small>${nf1.format(o.levels[1])}</small>` : ""}<small>${fmt(o.points[0])} a ${fmt(o.points[2])}</small></td>`;
    };
    const row = (comp, label, sub, sign) => `<tr><th scope="row">${label}<small>${sub}</small></th>${hs.map((n) => cell(comp, n, sign)).join("")}</tr>`;
    const outs = m.outputs ?? [], approved = m.approved_outputs ?? outs;
    const notApproved = outs.filter((o) => !approved.includes(o));
    body.innerHTML = `<table class="shape-table"><thead><tr><th></th>${hs.map((n) => `<th>${n === 1 ? "Próximo" : `+${n}`}</th>`).join("")}</tr></thead><tbody>`
      + row("maxima", "Máxima", "pts em relação ao fech.", 1) + row("minima", "Mínima", "pts em relação ao fech.", -1)
      + row("amplitude", "Amplitude", "pts (máx − mín)", 0) + "</tbody></table>"
      + (m.proven_edge ? `<span class="badge good" title="Treinado até ${m.trained_until}"><span class="b-ico">✓</span>Venceu as linhas de base no holdout</span>`
        : notApproved.length < outs.length
          ? `<span class="badge good" title="Não aprovada(s) e não mostrada(s): ${notApproved.join(", ")}. Treinado até ${m.trained_until}"><span class="b-ico">✓</span>As saídas mostradas venceram as linhas de base no holdout</span>`
          : `<span class="badge"><span class="b-dot"></span>Sem vantagem comprovada</span>`);
  }

  const loadShape = () => getJSON("/api/candle_predictions").then((d) => {
    shape.list = d.predictions;
    shape.byCandle = new Map(d.predictions.map((p) => [toTs(p.candle_datetime), p]));
    renderShape();
    if (!state.hovering) showReadout(state.lastTime);
  });
  document.querySelectorAll(".tg[data-s]").forEach((b) => b.addEventListener("click", () => {
    const k = b.dataset.s;
    if (shape.on.has(k)) shape.on.delete(k); else shape.on.add(k);
    try { localStorage.setItem("ncp.shape", JSON.stringify([...shape.on])); } catch { /* sem storage */ }
    renderShape();
    if (!state.hovering) showReadout(state.lastTime);
  }));

  // ------------------------------------------------------------------ previsões
  const topBand = () => Math.min(...(state.meta?.coverage_bands ?? [0.1]));
  function setPredictions(list) {
    state.predictions = list;
    state.predByTime = new Map(list.map((p) => [toTs(p.candle_datetime), p]));
    // Um marcador por candle (consolida os horizontes na faixa mais confiante para não amontoar)
    const ms = [];
    for (const p of list) {
      const top = p.horizons.filter((h) => h.band !== null && h.band <= topBand() + 1e-9);
      if (!top.length) continue;
      const dirs = new Set(top.map((h) => h.prob_up > 0.5));
      const statuses = new Set(top.map((h) => h.status));
      const color = statuses.size === 1 && statuses.has("acerto") ? C.good
        : statuses.size === 1 && statuses.has("erro") ? C.critical : C.muted;
      const up = dirs.size === 1 ? [...dirs][0] : null;
      ms.push({
        time: toTs(p.candle_datetime), color, size: 1,
        position: up === false ? "aboveBar" : "belowBar",
        shape: up === null ? "circle" : up ? "arrowUp" : "arrowDown",
        text: top.map((h) => { const g = (STATUS[h.status] || STATUS.pendente).glyph; return `+${h.n}${g === "●" ? "" : g}`; }).join(" "),
      });
    }
    ms.sort((a, b) => a.time - b.time);
    markers.setMarkers(ms);
    renderHistory();
    renderLatest();
  }

  function bandBadge(band) {
    if (band === null || band === undefined) return `<span class="badge"><span class="b-dot"></span>Confiança baixa · fora das faixas</span>`;
    const top = band <= topBand() + 1e-9;
    return `<span class="badge ${top ? "top" : ""}"><span class="b-dot"></span>Entre as ${Math.round(band * 100)}% mais confiantes</span>`;
  }

  function renderLatest() {
    const s = state.status, body = $("pred-body");
    const lp = s?.latest_prediction;
    const current = lp && s.mt5_ok && s.last_closed === lp.candle_datetime;
    if (current) {
      $("pred-sub").textContent = `candle das ${fmtStr(lp.candle_datetime)} · v${lp.model_version}`;
      body.innerHTML = lp.horizons.map((h) => {
        const up = h.prob_up > 0.5, [label, sub] = horizonLabel(h.n);
        const w = Math.min(Math.abs(h.prob_up - 0.5) / 0.15, 1) * 50;
        return `<div class="horizon">
          <div class="h-label">${label}<small>${sub}</small></div>
          <div class="h-value"><span class="h-arrow ${up ? "up" : "down"}">${up ? "▲" : "▼"}</span><span class="h-dir">${up ? "Alta" : "Baixa"}</span>
            <span class="h-pct">${pct(up ? h.prob_up : 1 - h.prob_up)}</span></div>
          <div class="h-bar" role="img" aria-label="Probabilidade de alta ${pct(h.prob_up)}"><div class="h-fill ${up ? "up" : "down"}" style="width:${w}%"></div></div>
          <div class="h-scale"><span>35%</span><span>50%</span><span>65% alta</span></div>
          ${bandBadge(h.band)}
        </div>`;
      }).join("");
      return;
    }
    $("pred-sub").textContent = "sem previsão para o candle atual";
    const reason = s?.mt5_ok && !s.model?.ok ? `Modelo indisponível: ${s.model?.error ?? ""}` : noPredictionReason(s);
    const last = state.predictions[state.predictions.length - 1];
    body.innerHTML = emptyState(reason, last ? `Última previsão registrada: candle das ${fmtStr(last.candle_datetime)} (veja o histórico).` : "");
  }
  function noPredictionReason(s) {
    return !s ? "Conectando ao app…" : !s.mt5_ok ? `MT5 indisponível: ${s.mt5_error ?? "sem conexão"}` :
      (s.prediction_note ?? "Aguardando o próximo candle fechar…");
  }
  function emptyState(reason, extra = "") {
    return `<div class="empty-state">
      <svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" stroke-width="2"/><path d="M12 7v5l3 2" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>
      <div>${reason}${extra ? `<span class="last">${extra}</span>` : ""}</div></div>`;
  }

  function renderHistory() {
    const rows = state.predictions.slice(-40).reverse();
    $("hist-sub").textContent = rows.length ? `${state.predictions.length} registradas` : "ao vivo";
    if (!rows.length) { $("hist-body").innerHTML = `<tr><td colspan="4" class="empty">Nenhuma previsão registrada ainda.<br>Elas aparecem aqui quando um candle fecha com o mercado aberto.</td></tr>`; return; }
    $("hist-body").innerHTML = rows.map((p) => `<tr data-t="${toTs(p.candle_datetime)}"><td>${fmtStr(p.candle_datetime)}</td>${p.horizons.map((h) => {
      const up = h.prob_up > 0.5, st = STATUS[h.status] || STATUS.pendente;
      const top = h.band !== null && h.band <= topBand() + 1e-9;
      return `<td><span class="cell ${top ? "top" : ""}" title="${st.label}${top ? " · entre as mais confiantes" : ""}"><span class="arr ${up ? "up" : "down"}">${up ? "▲" : "▼"}</span><span class="pct">${Math.round((up ? h.prob_up : 1 - h.prob_up) * 100)}</span><span class="st ${st.cls}">${st.glyph}</span></span></td>`;
    }).join("")}</tr>`).join("");
  }
  $("hist-body").addEventListener("click", (e) => {
    const tr = e.target.closest("tr[data-t]");
    if (!tr) return;
    const t = Number(tr.dataset.t);
    const idx = [...state.bars.keys()].indexOf(t);
    if (idx >= 0) chart.timeScale().setVisibleLogicalRange({ from: idx - 40, to: idx + 20 });
  });

  // ------------------------------------------------------------------ status / topo
  function chip(id, cls, value, title) {
    const el = $(id);
    el.className = `chip ${cls}`;
    el.querySelector(".chip-value").textContent = value;
    if (title) el.title = title;
  }
  function applyStatus(s) {
    state.status = s;
    chip("chip-mt5", s.mt5_ok ? "ok" : "bad", s.mt5_ok ? "conectado" : "desconectado", s.mt5_error ?? "");
    chip("chip-market", !s.mt5_ok ? "idle" : s.market_open ? "ok live" : "idle", !s.mt5_ok ? "—" : s.market_open ? "aberto" : "fechado",
      s.last_tick ? `Último tick: ${fmtStr(s.last_tick, true)}` : "");
    const m = s.model || {};
    chip("chip-model", m.ok ? "ok" : "bad", m.ok ? `v${m.version} · ${m.source}` : "indisponível",
      m.ok ? `Treinado até ${m.trained_until}${m.warnings?.length ? " — " + m.warnings.join(" ") : ""}` : m.error);
    const banner = $("banner");
    banner.hidden = !(m.ok && !m.proven_edge);
    $("banner-text").textContent = "Na avaliação fora da amostra (holdout abr–out/2026) ele não superou a linha de base ingênua. Use apenas para acompanhar — não como sinal de operação.";
    const sm = s.candle_model || {};
    chip("chip-shape", sm.ok ? "ok" : "idle", sm.ok ? `v${sm.version} · ${sm.source}` : "indisponível",
      sm.ok ? `Máxima/mínima do próximo candle · treinado até ${sm.trained_until}${sm.warnings?.length ? " — " + sm.warnings.join(" ") : ""}` : sm.error);
    if (s.server_now) state.clockOffset = toTs(s.server_now) * 1000 - Date.now();
    renderLatest();
    renderShape();
  }
  setInterval(() => {
    if (state.clockOffset === null) return;
    const d = new Date(Date.now() + state.clockOffset);
    $("clock").textContent = `${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}:${pad(d.getUTCSeconds())}`;
  }, 1000);

  // ------------------------------------------------------------------ dados e WebSocket
  // Instrumento (ativo + tempo gráfico) vem da URL (?instrumento=); sem ele, o servidor usa o padrão.
  const INST = new URLSearchParams(location.search).get("instrumento");
  const api = (p) => (INST ? `${p}${p.includes("?") ? "&" : "?"}instrumento=${encodeURIComponent(INST)}` : p);
  const getJSON = (url) => fetch(api(url)).then((r) => { if (!r.ok) throw new Error(`${url}: ${r.status}`); return r.json(); });
  const loadPredictions = () => getJSON("/api/predictions").then((d) => setPredictions(d.predictions));

  function connect(delay = 1000) {
    const ws = new WebSocket(`ws://${location.host}${api("/ws")}`);
    ws.onopen = () => { chip("chip-app", "ok", "conectado"); delay = 1000; };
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
      chip("chip-app", "bad", "reconectando…", "Sem conexão com o servidor do app");
      setTimeout(() => connect(Math.min(delay * 2, 10000)), delay);
    };
  }

  function setupInstrument(meta) {
    const label = `${meta.symbol} ${meta.timeframe}`;
    $("symbol").textContent = meta.symbol;
    $("timeframe").textContent = meta.timeframe;
    document.title = `Next Candle · ${label}`;
    $("chart").setAttribute("aria-label", `Gráfico de candles do ${label}`);
    const ema = document.querySelector('.tg[data-k="ema"]');
    if (ema) ema.title = `EMA20 do ${meta.timeframe} (referência das barras de gap)`;
    const list = meta.instrumentos ?? [];
    try {   // volta ao último instrumento escolhido quando a URL não diz qual
      const saved = localStorage.getItem("ncp.instrumento");
      if (!INST && saved && saved !== meta.instrumento && list.some((i) => i.nome === saved)) {
        location.replace(`?instrumento=${encodeURIComponent(saved)}`);
        return false;
      }
      localStorage.setItem("ncp.instrumento", meta.instrumento);
    } catch { /* sem storage */ }
    if (list.length < 2) return;
    const sel = $("instrument");
    sel.innerHTML = list.map((i) => `<option value="${i.nome}"${i.nome === meta.instrumento ? " selected" : ""}>${i.symbol} ${i.timeframe}</option>`).join("");
    sel.hidden = false;
    $("instrument-fixed").hidden = true;
    sel.onchange = () => { location.search = `?instrumento=${encodeURIComponent(sel.value)}`; };
  }

  async function init() {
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
  init().catch((e) => { chip("chip-app", "bad", "erro", String(e)); console.error(e); });
})();
