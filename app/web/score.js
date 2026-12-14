/* Guia Desempenho — nota de cada modelo em linguagem simples: um cartão por modelo, com 2 perguntas (Sim / Não), cada uma
   com as barras dos próximos candles contra uma referência, e a evolução semana a semana (no diário, mês a mês). As respostas e a nota vêm do
   servidor (ncp.live.scorecard); aqui ficam só os textos e o desenho. Quem carrega os dados: perf.js e shape_perf.js. */
window.NCP.score = (() => {
  "use strict";
  const { esc, info, period, fmt: { num, pct, int, dt } } = window.NCP;
  const WEEKS_SHOWN = 12;     // colunas que cabem com a data legível
  const MIN_SPAN = 2;         // escala mínima das colunas (pontos percentuais): diferença minúscula não vira coluna alta

  const ICON = { good: "✓", warn: "⚠", bad: "✗", idle: "–" };
  const RESULT = { sim: ["good", "Sim"], nao: ["bad", "Não"], parte: ["warn", "Em parte"], incerto: ["idle", "Sem certeza"] };
  const GRADE = { bem: ["good", "Indo bem", "Bem nos testes"], atencao: ["warn", "Atenção", "Atenção"],
    mal: ["bad", "Indo mal", "Mal nos testes"], sem_nota: ["idle", "Sem nota ainda", "Sem nota ainda"] };
  const ic = (cls) => `<span class="ic">${ICON[cls]}</span>`;
  const candle = (n) => (n === 1 ? "Próximo" : `+${n}`);
  const p0 = (v) => pct(v, 0);

  // o que cada linha de base faz, em palavras
  const NAIVE = {
    taxa_constante: "apostar sempre no mesmo lado, o que mais aconteceu no passado",
    persistencia: "olhar só se o último candle subiu ou caiu e apostar no que costuma vir depois",
    quantil_constante: "usar sempre a mesma faixa, a mais comum no passado",
    amplitude_anterior: "repetir a amplitude do último candle",
    amplitude_media: "usar a amplitude média dos últimos candles",
    amplitude_hora: "usar a amplitude típica do mesmo horário nos dias anteriores",
  };
  const naive = (recipe) => NAIVE[(recipe ?? "").split("__")[0]] ?? recipe ?? "—";

  // ------------------------------------------------------------------ peças
  const at = (v) => `${Math.min(100, Math.max(0, v * 100))}%`;
  function bar(r) {        // r: {n, size, mark, zone, value, ref, cls, hint}; tamanhos de 0 a 1
    const zone = r.zone ? `<span class="zone" style="left:${at(r.zone[0])};right:${at(1 - r.zone[1])}"></span>` : "";
    return `<div class="sc-row" tabindex="0" data-hint="${esc(r.hint)}"><span class="l">${candle(r.n)}</span>
      <span class="sc-track">${zone}<span class="fill" style="width:${at(r.size)}"></span><span class="mark" style="left:${at(r.mark)}"></span></span>
      <span class="v">${r.value}</span><span class="r">${r.ref}</span><span class="s ${r.cls}" aria-label="${r.word}">${ic(r.cls)}</span></div>`;
  }
  function question({ title, help, reply, rows, text, refName, zoneName }) {
    const [cls, word] = RESULT[reply];
    const key = `<div class="sc-key"><span><i class="k-model"></i>modelo</span><span><i class="k-ref"></i>${refName}</span>`
      + (zoneName ? `<span><i class="k-zone"></i>${zoneName}</span>` : "")
      + (rows?.some((r) => r.cls === "idle") ? "<span>– sem certeza: pode ser sorte</span>" : "") + "</div>";
    return `<div class="sc-q"><div class="sc-qh"><h3>${title}</h3>${info(help)}<span class="sc-ans ${cls}">${ic(cls)}${word}</span></div>
      ${text ? `<p class="sc-text">${text}</p>` : rows.map(bar).join("") + key}</div>`;
  }
  const row = (r, extra) => ({ n: r.n, cls: RESULT[r.resultado][0], word: RESULT[r.resultado][1], ...extra });

  // Semana a semana (ou mês a mês; `P` = NCP.period): coluna para cima = melhor que a referência; para baixo = pior
  function weeks(P, list, { value, label, hint, help, better }) {
    const shown = list.slice(-WEEKS_SHOWN).map((w) => ({ ...w, v: value(w) }));
    const up = Math.max(0, ...shown.map((w) => w.v)), down = Math.max(0, ...shown.map((w) => -w.v));
    const k = 100 / Math.max(up + down, MIN_SPAN), zero = 50 + ((up - down) * k) / 2;     // zero: posição da linha de empate (% a partir do topo)
    const vals = shown.map((w) => w.v), tagged = new Set([vals.indexOf(Math.max(...vals)), vals.indexOf(Math.min(...vals)), vals.length - 1]);
    const cols = shown.map((w, i) => {
      const pos = w.v >= 0, h = Math.abs(w.v) * k;
      return `<div class="sc-col" tabindex="0" data-hint="${esc(hint(w))}"><div class="plot"><div class="area">
        <i class="${pos ? "up" : "down"}" style="${pos ? `bottom:${100 - zero}%` : `top:${zero}%`};height:max(2px, ${h}%)"></i>
        ${tagged.has(i) ? `<b style="${pos ? `bottom:calc(${100 - zero + h}% + 3px)` : `top:calc(${zero + h}% + 3px)`}">${label(w.v)}</b>` : ""}</div></div><small>${P.tick(w.semana)}</small></div>`;
    }).join("");
    const good = shown.filter((w) => w.v > 0).length, of = list.length > shown.length ? `${P.last} ${shown.length}` : `de ${shown.length}`;
    return `<div class="sc-weeks"><div class="sc-qh"><h3>${P.title}</h3>${info(help)}<span class="sc-sum">${better} em ${good} ${of} ${shown.length === 1 ? P.one : P.many}</span></div>
      <div class="sc-cols" style="--zero:${zero}%"><div class="sc-side" aria-hidden="true"><div class="plot"><div class="area">${zero > 12 ? `<span class="hi">melhor</span>` : ""}${zero < 88 ? `<span class="lo">pior</span>` : ""}</div></div></div>${cols}</div></div>`;
  }
  // regra que só aponta para um lado: os acertos são os mesmos do chute e as colunas seriam todas zero
  const sameAsNaive = (P, list, side) => `<div class="sc-weeks"><div class="sc-qh"><h3>${P.title}</h3></div><p class="sc-text">Como sempre prevê ${side},
    acerta o mesmo que o chute: ${list.slice(-WEEKS_SHOWN).map((w) => `${p0(w.acerto)} em ${P.tick(w.semana)}`).join(", ")}.</p></div>`;
  const firstDays = (text) => `<div class="sc-weeks"><div class="sc-qh"><h3>Primeiros dias em uso</h3></div><p class="sc-text">${text}</p></div>`;

  function card(el, r, { name, sub, why, todo, questions, weekly }) {
    const P = period(r), g = r.nota, tests = g.fonte === "testes", [cls, inUse, inTests] = GRADE[g.nota];
    const n = Math.max(0, ...Object.values(g.perguntas).flatMap((q) => q.linhas.map((l) => l.avaliados ?? 0)));
    const sample = tests ? `<span class="sc-pill">modelo novo · nota dos testes ${info(`A nota vem dos testes feitos antes de o modelo entrar em uso (${r.referencia?.origem ?? "—"}). Ela passa a valer pelo uso com ${g.semanas_minimas} ${P.many} depois do treino.`)}</span>`
      : g.fonte ? `<span class="sc-sample">${g.semanas} ${P.many} · ${int(n)} candles</span>` : "";
    const skew = r.skew?.ok === false ? `<p class="sc-alert"><span class="warn">${ic("warn")}</span>As previsões mostradas ao vivo não batem com as recalculadas: veja os detalhes técnicos.</p>` : "";
    const rt = r.retreino, due = !rt ? "" : rt.disponivel
      ? `<span class="sc-due"><span class="dot"></span>Já dá para retreinar ${info("Há um mês completo novo desde o treino. Com o MT5 aberto e o MLflow ligado, rode scripts\\retrain.bat.")}</span>`
      : `<span class="sc-due">Próximo retreino: a partir de ${dt(rt.a_partir_de)}</span>`;
    el.hidden = false;
    el.classList.remove("loading");
    el.innerHTML = `<div class="sc-head"><h2>${name}</h2><span class="sc-sub">${sub}</span>${sample}</div>
      <div class="sc-grade ${cls}"><span class="sc-state">${ic(cls)}${tests ? inTests : inUse}</span><span class="why">${why}</span><span class="todo">${todo}</span></div>
      ${skew}${questions.map(question).join("")}${weekly}
      <div class="sc-foot"><span>Versão ${esc(r.versao)} · treinado até ${dt(r.treinado_ate.slice(0, 10))}</span>${due}</div>`;
  }
  const noGrade = (P) => [`${P.few} depois do treino, e os testes desta versão não estão na cópia local.`, "Ligue o MLflow e reinicie o app para ver a nota dos testes."];
  const tooSoon = (P, g) => (g.fonte === "uso" ? "" : ` Ainda é cedo: a nota passa a valer pelo uso com ${g.semanas_minimas} ${P.many}.`);

  // ------------------------------------------------------------------ direção
  // custo de cada operação: o spread e, nos ativos em que ela passa a noite (GOLD D1), também o swap
  const costOf = (r) => (r.custo === "spread_swap" ? "o spread e o swap" : "o spread");
  function directionTexts(r) {
    const g = r.nota, cost = costOf(r);
    if (g.nota === "sem_nota") return noGrade(period(r));
    const a = g.perguntas.chute.resposta, b = g.perguntas.spread.resposta;
    if (g.nota === "mal") return ["Não acerta mais do que um chute simples.", "Ignore a direção na hora de decidir."];
    if (g.nota === "bem") return ["Acerta mais que o chute, e o acerto paga " + cost + ".", "Pode pesar na sua decisão."];
    const why = a === "incerto" ? "Não dá para dizer que acerta mais do que um chute." : a === "parte" ? "Só acerta mais que o chute em parte dos candles."
      : b === "nao" ? `Acerta mais que o chute, mas não paga ${cost}.` : b === "parte" ? `Acerta mais que o chute, mas só paga ${cost} em parte dos candles.`
        : `Acerta mais que o chute, mas pode não pagar ${cost}.`;
    return [why, "Não opere só por ela: serve para acompanhar."];
  }
  function direction(el, r) {
    const P = period(r), g = r.nota, q = g.perguntas, cost = costOf(r), [why0, todo] = directionTexts(r), questions = [];
    const why = r.regra_simples ? `${r.sempre ? `Sempre prevê ${r.sempre} (regra simples).` : "Regra simples."} ${why0}` : why0;
    if (q.chute) {
      const known = q.chute.linhas.every((l) => l.valor != null && l.referencia != null), k = q.chute.linhas.length;
      questions.push({ title: "Acerta mais que o chute?", help: `Chute simples: ${naive(r.linha_de_base)}. A resposta vem do teste estatístico das probabilidades, não só da porcentagem de acerto.`,
        reply: q.chute.resposta, refName: "chute simples",
        text: known ? "" : { sim: `Venceu o chute nos ${k} candles dos testes.`, nao: "Não venceu o chute nos testes.", parte: "Venceu o chute só em parte dos candles dos testes.", incerto: "Nos testes, não deu para separar o modelo do chute." }[q.chute.resposta],
        rows: known ? q.chute.linhas.map((l) => row(l, { size: l.valor, mark: l.referencia, value: p0(l.valor), ref: `chute ${p0(l.referencia)}`,
          hint: `O modelo acertou ${pct(l.valor)}; o chute, ${pct(l.referencia)}${l.avaliados ? `, em ${int(l.avaliados)} previsões` : ""}.` })) : null });
    }
    if (q.spread?.linhas.length) {
      questions.push({ title: `O acerto paga ${cost}?`, help: `Nos ${p0(q.spread.linhas[0].faixa)} de previsões em que o modelo tem mais confiança. O traço é o acerto mínimo para o ganho cobrir ${cost}.`,
        reply: q.spread.resposta, refName: `mínimo para pagar ${cost}`,
        rows: q.spread.linhas.map((l) => row(l, { size: l.valor, mark: l.referencia, value: p0(l.valor), ref: `precisa ${p0(l.referencia)}`,
          hint: `${pct(l.valor)} de acerto; precisava de ${pct(l.referencia)}. Resultado médio: ${num(l.pontos, 1)} pontos por operação, em ${int(l.avaliados)} previsões.` })) });
    }
    const list = r.fontes.reconstruido.por_semana;
    const weekly = r.sempre && list.length > 1 && list.every((w) => w.acerto === w.acerto_base) ? sameAsNaive(P, list, r.sempre)
      : list.length > 1 ? weeks(P, list, { better: "acima do chute", value: (w) => (w.acerto - w.acerto_base) * 100,
      label: (v) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${num(Math.abs(v), 1)}`,
      help: `Acertos a mais (para cima) ou a menos (para baixo) que o chute a cada 100 previsões ${P.of}.${tooSoon(P, g)}`,
      hint: (w) => `${P.name(w.semana)}: modelo ${pct(w.acerto)}, chute ${pct(w.acerto_base)} (${int(w.n)} candles).` })
      : firstDays(list.length ? `Acertou ${pct(list[0].acerto)}; o chute, ${pct(list[0].acerto_base)} (${int(list[0].n)} candles).${tooSoon(P, g)}` : "Ainda sem candles com resultado depois do treino.");
    card(el, r, { name: "Direção", sub: "vai subir ou cair", why, todo, questions, weekly });
  }

  // ------------------------------------------------------------------ formato do candle = faixas de preço
  function shapeTexts(r) {
    const g = r.nota;
    if (g.nota === "sem_nota") return noGrade(period(r));
    const a = g.perguntas.dentro.resposta, b = g.perguntas.erro.resposta;
    if (g.nota === "bem") return ["Seguram o preço e erram menos que o método simples.", "Use para saber até onde o preço costuma ir."];
    if (g.nota === "mal") return [a === "nao" ? "O preço não respeita as faixas como deveria." : "Erram mais do que o método simples.", "Não se baseie nas faixas por enquanto."];
    const why = b === "incerto" ? "Não dá para dizer que erram menos que o método simples." : b === "parte" ? "Só erram menos que o método simples em parte dos candles."
      : "As faixas estão fora do ideal em parte dos candles.";
    return [why, "Use com cautela, só como referência aproximada."];
  }
  function shape(el, r) {
    const P = period(r), g = r.nota, q = g.perguntas, [why, todo] = shapeTexts(r), questions = [], ideal = r.quantis[r.quantis.length - 1] - r.quantis[0];
    if (q.dentro) {
      const tol = g.tolerancia;
      questions.push({ title: "O preço fica dentro da faixa prevista?", help: `A faixa é feita para conter ${p0(ideal)} dos resultados. Muito abaixo disso, ela é estreita demais; muito acima, larga demais.`,
        reply: q.dentro.resposta, refName: `ideal ${p0(ideal)}`, zoneName: `perto do ideal (${num((ideal - tol) * 100, 0)} a ${p0(ideal + tol)})`,
        rows: q.dentro.linhas.map((l) => row(l, { size: l.valor, mark: ideal, zone: [ideal - tol, ideal + tol], value: p0(l.valor), ref: `ideal ${p0(ideal)}`,
          hint: `${pct(l.valor)} das máximas, mínimas e amplitudes ficaram dentro da faixa.` })) });
    }
    if (q.erro) {       // barra = erro do modelo com o do método simples valendo 100%
      const scale = Math.max(1, ...q.erro.linhas.map((l) => 1 - l.valor));
      questions.push({ title: "Erra menos que o método simples?", help: `Método simples: ${naive(r.linha_de_base)}. Barra mais curta que o traço = erro menor.`, reply: q.erro.resposta, refName: "erro do método simples",
        rows: q.erro.linhas.map((l) => row(l, { size: (1 - l.valor) / scale, mark: 1 / scale, value: `${l.valor >= 0 ? "−" : "+"}${p0(Math.abs(l.valor))}`, ref: "de erro",
          hint: `O erro das faixas foi ${pct(Math.abs(l.valor))} ${l.valor >= 0 ? "menor" : "maior"} que o do método simples.` })) });
    }
    const list = r.fontes.reconstruido.por_semana, side = (w) => `${pct(Math.abs(w.ganho))} ${w.ganho >= 0 ? "menor" : "maior"}`;
    const weekly = list.length > 1 ? weeks(P, list, { better: "melhor que o método simples", value: (w) => w.ganho * 100,
      label: (v) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${num(Math.abs(v), 1)}%`,
      help: `Quanto o erro foi menor (para cima) ou maior (para baixo) que o do método simples.${tooSoon(P, g)}`,
      hint: (w) => `${P.name(w.semana)}: erro ${side(w)} que o do método simples; ${p0(w.dentro)} dentro da faixa (${int(w.n)} candles).` })
      : firstDays(list.length ? `${p0(list[0].dentro)} dentro da faixa e erro ${side(list[0])} que o do método simples (${int(list[0].n)} candles).${tooSoon(P, g)}` : "Ainda sem candles com resultado depois do treino.");
    card(el, r, { name: "Faixas de preço", sub: "máxima, mínima e amplitude", why, todo, questions, weekly });
  }

  // ------------------------------------------------------------------ carregando / falha / ativo sem o modelo
  function loading(el, name) {
    if (el.childElementCount) { el.classList.add("loading"); return; }      // mantém o cartão anterior durante a atualização
    el.innerHTML = `<div class="sc-head"><h2>${name}</h2></div><p class="sc-text">Calculando…</p>`;
  }
  function failed(el, name, message, disabled) {
    el.hidden = Boolean(disabled);
    const none = ["score-dir", "score-shape"].every((id) => document.getElementById(id).hidden);   // ativo sem nenhum modelo
    document.getElementById("score-none").hidden = !none;
    document.getElementById("perf-more").hidden = none;
    el.classList.remove("loading");
    el.innerHTML = `<div class="sc-head"><h2>${name}</h2></div><div class="sc-grade idle"><span class="sc-state">${ic("idle")}Sem dados</span><span class="why">Não foi possível calcular o desempenho.</span><span class="todo">${esc(message)}</span></div>`;
  }
  return { direction, shape, loading, failed };
})();
