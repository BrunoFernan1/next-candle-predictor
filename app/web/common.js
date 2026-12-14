/* Next Candle — peças comuns às guias: ⓘ com explicação, menus suspensos e caixa flutuante sob o cursor dos gráficos. */
window.NCP = (() => {
  "use strict";
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  // números e datas da guia Desempenho (pt-BR)
  const num = (v, d) => (v === null || v === undefined ? "—" : v.toLocaleString("pt-BR", { minimumFractionDigits: d, maximumFractionDigits: d }));
  const fmt = {
    num,
    signed: (v, d) => (v === null || v === undefined ? "—" : `${v > 0 ? "+" : v < 0 ? "−" : ""}${num(Math.abs(v), d)}`),
    pct: (v, d = 1) => (v === null || v === undefined ? "—" : `${num(v * 100, d)}%`),
    int: (v) => (v === null || v === undefined ? "—" : v.toLocaleString("pt-BR")),
    dt: (s) => { if (!s) return "—"; const [d, t] = s.split(" "); const [Y, M, D] = d.split("-"); return `${D}/${M}/${Y}${t ? " " + t.slice(0, 5) : ""}`; },
  };

  // período dos relatórios da guia Desempenho (campo `periodo`): semana ou, no diário, mês
  const MONTHS = ["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto", "setembro", "outubro", "novembro", "dezembro"];
  const PERIODS = {
    semana: { one: "semana", many: "semanas", short: "sem.", title: "Semana a semana", of: "da semana", last: "das últimas", few: "Poucas semanas",
      tick: (iso) => `${iso.slice(8, 10)}/${iso.slice(5, 7)}`, name: (iso) => `Semana de ${iso.slice(8, 10)}/${iso.slice(5, 7)}` },
    mes: { one: "mês", many: "meses", short: "meses", title: "Mês a mês", of: "do mês", last: "dos últimos", few: "Poucos meses",
      tick: (iso) => MONTHS[Number(iso.slice(5, 7)) - 1].slice(0, 3), name: (iso) => `${MONTHS[Number(iso.slice(5, 7)) - 1]} de ${iso.slice(0, 4)}` },
  };
  const period = (r) => PERIODS[r?.periodo] ?? PERIODS.semana;

  // Erro de script antes de a página terminar de iniciar vira aviso na faixa "agora", nunca uma página vazia e muda
  // (ex.: um script antigo do cache do navegador junto com a página nova). Depois de iniciada, erros só vão ao console.
  let started = false;
  function startFailed(e) {
    const el = document.getElementById("now");
    if (started || !el) return;
    started = true;
    el.className = "now bad";
    el.innerHTML = `<div class="now-text"><b>A página não terminou de carregar</b><span>${esc(e && e.message ? e.message : e)}.
      Recarregue com Ctrl+F5; se continuar, reinicie o app.</span></div>`;
  }
  window.addEventListener("error", (ev) => startFailed(ev.error || ev.message));
  window.addEventListener("unhandledrejection", (ev) => startFailed(ev.reason));
  const ready = () => { started = true; };

  // ⓘ: explicação ao passar o mouse ou focar (teclado); substitui os parágrafos de ajuda sob os cartões
  const info = (text) => `<button type="button" class="info" aria-label="${esc(text)}" data-tip="${esc(text)}">i</button>`;
  function hydrateInfo(root = document) {
    root.querySelectorAll("[data-info]").forEach((el) => { el.outerHTML = info(el.dataset.info); });
  }

  // Menu suspenso: abre/fecha no botão; fecha com Esc ou clique fora
  function popover(btn, pop, onOpen) {
    const set = (open) => {
      pop.hidden = !open;
      btn.setAttribute("aria-expanded", String(open));
      if (open && onOpen) onOpen();
    };
    btn.addEventListener("click", (e) => { e.stopPropagation(); set(pop.hidden); });
    document.addEventListener("click", (e) => { if (!pop.hidden && !pop.contains(e.target) && !btn.contains(e.target)) set(false); });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !pop.hidden) { set(false); btn.focus(); } });
    return set;
  }

  // Explicação ao passar o mouse ou focar (teclado) em um ⓘ ou em um elemento com data-hint (células da Previsão):
  // uma caixa só, fixa na tela e presa às bordas da janela (dentro do painel com rolagem ela seria cortada).
  function hoverTips() {
    const box = document.createElement("div");
    box.className = "hover-tip";
    box.setAttribute("role", "tooltip");
    box.hidden = true;
    document.body.appendChild(box);
    const SEL = ".info[data-tip], [data-hint]";
    let cur = null;
    const show = (el) => {
      cur = el;
      box.textContent = el.dataset.hint ?? el.dataset.tip;
      box.hidden = false;
      const r = el.getBoundingClientRect(), w = box.offsetWidth, h = box.offsetHeight, m = 8;
      const x = Math.min(Math.max(m, r.left - 8), window.innerWidth - w - m);
      const y = r.bottom + 8 + h > window.innerHeight - m ? r.top - h - 8 : r.bottom + 8;
      box.style.left = `${x}px`;
      box.style.top = `${Math.max(m, y)}px`;
    };
    const hide = () => { cur = null; box.hidden = true; };
    document.addEventListener("mouseover", (e) => {
      const el = e.target.closest?.(SEL);
      if (el && el !== cur) show(el); else if (!el && cur && document.activeElement !== cur) hide();
    });
    document.addEventListener("focusin", (e) => { const el = e.target.closest?.(SEL); if (el) show(el); else hide(); });
    document.addEventListener("focusout", hide);
    document.addEventListener("scroll", hide, true);
  }

  // Caixa flutuante que segue o cursor de um gráfico do Lightweight Charts; `build(param)` devolve o HTML ou null
  function crosshairTip(chart, chartEl, tipEl, build) {
    const hide = () => { tipEl.hidden = true; };
    chart.subscribeCrosshairMove((param) => {
      const html = param.point && param.time !== undefined ? build(param) : null;
      if (!html) { hide(); return; }
      tipEl.innerHTML = html;
      tipEl.hidden = false;
      const plotW = chartEl.clientWidth - chart.priceScale("right").width();
      const plotH = chartEl.clientHeight - chart.timeScale().height();
      const w = tipEl.offsetWidth, h = tipEl.offsetHeight, gap = 16;
      let x = param.point.x + gap, y = param.point.y + gap;
      if (x + w > plotW) x = param.point.x - w - gap;      // não cobre o eixo de preço
      if (y + h > plotH) y = param.point.y - h - gap;
      tipEl.style.left = `${chartEl.offsetLeft + Math.max(4, x)}px`;
      tipEl.style.top = `${chartEl.offsetTop + Math.max(4, y)}px`;
    });
    chartEl.addEventListener("mouseleave", hide);
  }

  // menu lateral: recolher/expandir (só ícones), lembrado em localStorage ncp.nav; o <head> aplica antes de desenhar
  function sideNav() {
    const btn = document.getElementById("nav-toggle");
    if (!btn) return;
    const root = document.documentElement;
    const sync = () => {
      const open = !root.classList.contains("nav-collapsed");
      btn.setAttribute("aria-expanded", open);
      btn.title = open ? "Recolher menu" : "Expandir menu";
      btn.querySelector(".nav-label").textContent = open ? "Recolher menu" : "Expandir menu";
    };
    btn.addEventListener("click", () => {
      root.classList.toggle("nav-collapsed");
      try { localStorage.setItem("ncp.nav", JSON.stringify(!root.classList.contains("nav-collapsed"))); } catch { /* sem storage */ }
      sync();
    });
    sync();
  }

  const boot = () => { hydrateInfo(); hoverTips(); sideNav(); };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot); else boot();
  return { esc, fmt, info, hydrateInfo, period, popover, crosshairTip, ready };
})();
