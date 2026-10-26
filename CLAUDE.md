# next-candle-predictor

Prevê a probabilidade de o preço do Ger40 subir nos próximos candles H1 e mostra isso
em um gráfico de candlesticks. A decisão de operar é sempre do usuário, manualmente no MT5.

## Regras invioláveis
- MetaTrader5 é SOMENTE LEITURA: usar apenas initialize, terminal_info, symbol_select,
  symbol_info, symbol_info_tick, symbols_get (autorizado em 2026-10-19), copy_rates_*.
  NUNCA chamar order_send, order_check ou qualquer função de negociação.
- Nunca inventar números (contagens, métricas, horários, limiares, hiperparâmetros).
  Todo número vem de execução real ou é proposto como opção para o usuário validar.
- Pedir validação do usuário antes de criar ou recriar qualquer componente; mostrar o
  plano de cada fase e esperar OK.
- Propor alternativas melhores quando existirem.
- Trabalhar em branch (nunca direto no master); commit só quando o usuário pedir.

## Escopo do MVP
- Ativo: Ger40 (DAX Cash Index). Timeframe: H1. Horizontes: n = 1, 2, 3.
- Target binário: close[t+n] > close[t] (empate/queda = 0). Excluir amostras cujo
  horizonte atravessa o fim de semana. Outros alvos (zona morta, horizontes maiores, formato do
  candle) só no laboratório por enquanto (ver "Alvos alternativos" em Comandos).
- Visão de longo prazo (usuário, 2026-10-24): prever o FORMATO dos próximos candles (direção, tamanho,
  máxima, mínima) para desenhar no gráfico o candle/sequência mais provável. Projetar código genérico
  no tipo de alvo, sem fixar "P(alta)" onde não for preciso.
- Período de treino: a partir de 2019-01-22 (antes disso, sessão 08–21h incompatível).

## Fatos dos dados (medidos em 2026-10-11)
- Relógio do servidor MT5 = Europe/Berlin (verificado por picos de tick_volume na
  abertura da Xetra e de NY). Hora do servidor pode ser usada como hora de mercado.
- Sessão: 01–21h no inverno europeu, 02–21h no verão (início ancorado em 00:00 UTC).
  Pausa diária de 4–5h é normal, não é buraco.
- real_volume = 0 sempre → usar só tick_volume. spread vem em points (point = 0,01).
- copy_rates_from_pos exige count < maxbars (terminal com maxbars = 100000).

## Modelagem e validação
- Ordem: linhas de base (ingênua, RandomForest, LightGBM) → PyTorch multi-saída
  (LSTM/GRU, uma saída sigmoide por horizonte). CPU.
- Walk-forward com passo mensal, purga de 3 candles, holdout final = últimos 6 meses
  (abr–out/2026) intocado até a avaliação final. Proibido split aleatório.
- Peso no recente: sample_weight com decaimento exponencial, meia-vida em
  {sem peso, 6m, 1a, 2a, 4a}, comparado com janela deslizante.
- Métrica principal: log-loss por horizonte. Apoio: AUC, Brier, curva de calibração.
- Relatório de utilidade (só avaliação): acerto e pontos líquidos de spread nas faixas
  de cobertura 10/20/30% mais confiantes vs breakeven calculado dos dados.
- Promoção: vencer TODAS as linhas de base em log-loss no walk-forward e no holdout,
  com significância (bootstrap por blocos). Sem metas absolutas fixas.

## Arquitetura
- Features: UM módulo Python usado por treino e pelo app ao vivo (evitar skew).
  Janelas atravessam dias. SQLite guarda bronze, features e log de previsões.
- MLflow local SEM Docker (servidor do venv, backend SQLite, porta 5000),
  URI via env MLFLOW_TRACKING_URI.
  Registry: alias `challenger` (candidato) e `champion` (em uso). Promoção MANUAL.
- App: FastAPI + TradingView Lightweight Charts (WebSocket), roda no Windows
  (lib MetaTrader5 só funciona no Windows com o terminal aberto).
- Ciclo ao vivo: prever só com candle FECHADO; polling do MT5 a cada 5 s; painel com as
  3 probabilidades e a faixa de cobertura; marcadores só na faixa mais confiante;
  histórico colorido como acerto/erro; em falha, aviso explícito e nenhuma previsão.
- Guia Desempenho: métricas ao vivo (log-loss, acerto por faixa vs breakeven,
  calibração, ao vivo vs holdout) + resumo/link da run do champion no MLflow.
- Retreino mensal via .bat manual; busca completa de hiperparâmetros só sob demanda.

## Estrutura
config/ · src/ncp/{data,features,training,live} · app/web/ · scripts/ · tests/ ·
infra/mlflow/ (banco e artefatos do MLflow, fora do git) · data/ (SQLite, fora do git)

## Fases
0 Base · 1 Dados · 2 Features + target · 3 Validação + linhas de base ·
4 App ao vivo (com linha de base) · 5 Deep learning · 6 Guia Desempenho + retreino ·
Laboratório de features e de alvos · 7 Formato do candle (7a registro + app, 7b gráfico, 7c Desempenho + retreino)

## Comandos
- Ambiente: `venv\Scripts\python.exe -m pip install -r requirements.txt` e `pip install -e .`
  (pacote `ncp` em `src/`).
- Configuração: valores em `config/settings.toml`, lidos por `ncp.config.get_settings()`;
  segredos/URIs em `.env` (modelo em `.env.example`).
- MLflow: `scripts\start_mlflow.bat` → UI em http://localhost:5000 (Ctrl+C para parar).
- Dados: `scripts\update_data.bat` (incremental) ou `scripts\update_data.bat --full`
  (MT5 aberto) → tabelas `bronze_ger40_h1` e `bronze_ger40_m30` (`data.extra_timeframes`) +
  relatório de qualidade. Só candles FECHADOS (start_pos=1): o último candle de sexta só entra na
  carga seguinte. M5/M15 ficaram fora (com maxbars = 100000 o MT5 só tem M5 desde 2025-02 e M15
  desde 2021-12); H4/D1/W1 são agregados do H1 (conferido: idênticos aos candles do MT5).
- Features: `scripts\build_features.bat` → tabela `features_ger40_h1` (inspeção) + contagem
  de targets. No código, sempre usar `ncp.features.build.build_features` / `build_dataset`.
  Modo ao vivo precisa da sessão inteira do candle + ≥ 10 candles antes (60 candles bastam).
  Grupos OPCIONAIS (`groups=`; padrão = só o conjunto base de 50 features do champion), cada um com
  prefixo próprio: `medias` (`ma_`: EMA20/SMA200 em M30/H1/H4/D1/W1, valor do candle em formação),
  `diario` (`day_`), e os de price action do Brooks em `ncp.features.brooks`: `barras` (`bar_`),
  `swings` (`swing_`), `micro_canais` (`mc_`), `pullbacks` (`pb_`), e os de outros ativos
  (`ncp.features.cross_assets`, grupos em `features.cross_assets`: `eua`, `europa`, `cambio`,
  `commodities`, `asia`, `cripto`; colunas `xa_<grupo>_<símbolo>_*`; bronzes H1 desses 11 ativos
  carregadas pelo `update_data.bat`; candle do ativo ausente = feature vazia). Colunas de grupo podem ficar
  vazias (ex.: SMA200 do W1 antes de 2020-12-07); `complete` olha só o conjunto base. O app ao vivo
  calcula os grupos do modelo do formato do candle (`groups_of` das colunas do modelo) que usam só a bronze H1
  (`barras`, `diario`, `swings`, `micro_canais`, `pullbacks`); `medias` e outros ativos ainda NÃO (aviso e sem previsão
  do formato; exigiriam M30/outras bronzes e histórico longo: SMA200 do W1 = 200 semanas). `live.features_lookback`
  = 500 desde 2026-10-26 (`bar_ema_gap_bars` é uma contagem sem limite sobre a EMA20: com 60 candles, 149 de 2.899
  ficavam diferentes do treino; com 120 ou mais, nenhum).
- Laboratório de features (MLflow rodando): `scripts\lab.bat --experimentos medias diario medias+diario`
  → receita `lab.recipe` com controle (conjunto base) x controle + grupos, nos `lab.folds` (=24)
  últimos folds ANTES do holdout, + linhas de base ingênuas; experimento MLflow `ger40_h1_laboratorio`;
  cache em `data/lab_cache/`. Funil: vencer o controle com significância nos 3 horizontes →
  walk-forward completo → holdout → dados ao vivo (depois de 2026-10-16).
  Resultado (2026-10-24, 15 experimentos): NENHUM grupo passou da 1ª etapa (controle 0,69054;
  `medias` e a combinação dos 6 grupos de outros ativos pioraram com significância; os demais
  empataram ou pioraram em n=1). Nenhum grupo promovido; próximo passo aprovado = mudar o target
  (zona morta / horizontes maiores). Detalhes no MLflow `ger40_h1_laboratorio`.
- Alvos alternativos (Etapa 0, 2026-10-24; `ncp.features.target.TargetSpec`): `scripts\lab.bat --alvo <nome>`
  roda controle x linhas de base para um alvo de `[targets.<nome>]` (sem `--experimentos`, registra só o
  controle; com grupos, também grupos x controle). Famílias: `direcao` (binário; horizonte n ou "fim_dia"),
  `direcao_zona_morta` (3 classes: neutro se |movimento| <= múltiplo x amplitude média dos últimos
  `reference_window` candles) e `formato_candle` (quantis da máxima, mínima e amplitude do candle t+n em %
  do close[t]; modelo `lightgbm` com objective quantile; ingênuos `quantil_constante`, `amplitude_anterior`,
  `amplitude_media`, que leem as colunas `aux_*`, nunca vistas pelos modelos). Perda: log-loss (binário e
  classes) ou pinball (quantis). Purga = max(`purge_candles`, maior horizonte). Saídas viram a coluna
  `horizon` das previsões e o sufixo das métricas (`n4`, `fim_dia`, `maxima_n1`). Sem `--alvo`, tudo
  continua igual ao alvo do champion (mesmas chaves de cache e métricas). `--folds todos` = walk-forward
  completo; `--calibracao 6 12` testa a calibração conformal (`ncp.training.calibration`: deslocamento por
  quantil, em larguras da faixa, estimado nas previsões fora da amostra dos K meses anteriores). Com grupos
  (`--calibracao 6 --experimentos barras diario`), UMA janela: controle e grupos calibrados com ela e comparados
  calibrados, como o modelo em produção (linhas de base ingênuas sem calibração).
  Linha de base sazonal `amplitude_hora` (mesma hora nos `seasonal_window_days` dias anteriores).
- Holdout de alvos (MLflow rodando): `scripts\holdout_alvo.bat --alvo <nome>` (`ncp.training.target_holdout`;
  UMA vez por alvo, `--force` para repetir): walk-forward mensal dentro do holdout (`holdout_start` até
  `holdout_end` = 2026-10-16), calibração com `calibration_months` do alvo; não registra modelo.
  Grupos de features: `holdout_alvo.bat --alvo candle_n123 --grupos barras` compara o modelo com base + grupos ao
  CONTROLE (base), os dois calibrados, pelo critério da média; UMA vez por alvo e grupos; run com
  `stage = holdout_grupos` (o registro continua lendo só o `stage = holdout` do alvo).
- Experimento A (`candle_n1`: máxima/mínima/amplitude do candle t+1, quantis 0,1/0,5/0,9, LightGBM, K=6):
  venceu as 4 linhas de base com significância no laboratório (24 folds), no walk-forward completo
  (63 folds, todos os anos) e no HOLDOUT (2026-10-24, run `holdout_candle_n1_20261024-1339`). É o primeiro
  alvo com vantagem comprovada.
- Experimento C (`direcao_longa`: direção binária em n = 4, 6, 8, 12 e "fim_dia", RF sem peso, 24 folds,
  2026-10-24): NÃO venceu as linhas de base em nenhuma saída (log-loss média 0,68936 x 0,68905 persistência
  e 0,68910 taxa constante; nenhuma diferença significativa). Não segue no funil.
- Experimento B (`direcao_3c`: baixa/neutro/alta, ~33% neutros, RF sem peso, 24 folds, 2026-10-24): a log-loss
  de 3 classes venceu as linhas de base (−0,036, p = 0), mas a decomposição mostrou que o ganho é TODO de acertar
  "neutro x movimento" (tamanho; −0,033 a −0,036); a direção dado que houve movimento NÃO venceu (−0,0008 a
  −0,0016, p = 0,065–0,14). Sem sinal de direção: não segue no funil (o tamanho já é coberto pelo candle_n123).
- Sequência de 3 candles (`candle_n123`: máxima/mínima/amplitude de t+1..t+3 em relação ao close[t], mesmos
  parâmetros do candle_n1; 2026-10-24): venceu as 4 linhas de base nas 9 saídas no laboratório e no walk-forward
  completo; no HOLDOUT falhou só a amplitude de t+3 x sazonal (p = 0,125). Com OK do usuário (aprovação parcial),
  registrada como v2 de `ger40_h1_candle` via `registrar_alvo.bat --alvo candle_n123 --aprovacao-parcial`: tags
  `saidas_aprovadas_holdout`/`saidas_nao_aprovadas`/`aprovacao_parcial`; o app só mostra as aprovadas. Sem a
  opção, o registro continua exigindo todas as saídas aprovadas.
- Laboratório de features do `candle_n123` (2026-10-24, 13 rodadas, 24 folds, sem calibração): critério da média
  (`vence_controle_media`: perda MÉDIA das 9 saídas melhor que o controle com Holm entre as rodadas da mesma execução e
  nenhuma saída significativamente pior) aprovou `barras` (pinball média −1,7%; venceu também as 9 saídas uma a uma;
  amplitude −4,6 a −5,3%), `diario` (−1,0%) e todos os grupos juntos (−1,1%, sem ganho em máx/mín de t+2/t+3). As médias,
  swings, micro_canais, pullbacks e os 6 grupos de outros ativos NÃO passaram.
  Walk-forward completo (2026-10-25, 63 folds, calibrado K=6, avaliado 2021-07..2026-03): controle 0,04967; `barras`
  0,04888 (9/9 saídas melhores), `barras+diario` 0,04893, `diario` 0,04914 (máx t+3 sem significância); os três passaram
  com Holm. Regra fixada antes (menor pinball; combinação só se for significativamente melhor que o grupo sozinho) →
  `barras` (melhor que o controle em todos os anos). HOLDOUT `barras` x controle (2026-10-26, UMA vez, run
  `holdout_candle_n123_barras_20261026-0848`, `stage = holdout_grupos`): APROVADO — pinball média 0,04842 x 0,04933
  (−1,8%, p = 0), as 9 saídas melhores com significância, todos os 7 meses melhores, e vence as 4 linhas de base nas 9
  saídas (inclusive amplitude de t+3 x sazonal, que a v2 não venceu); cobertura da faixa de 80% = 80,6%. Integrado
  (2026-10-26, OK do usuário): `ger40_h1_candle` v3 = `candle_n123` + `barras` (60 features), registrada sem aprovação
  parcial (9/9 saídas no app), treinada até 2026-10-16 20:00, calibração 2026-05 a 2026-10, PROMOVIDA a champion
  (v2 -> ex_champion). Features e previsões ao vivo x treino nos 100 candles depois do treino: diferença zero.
- Sequência no app: o alvo vem do modelo carregado (v1 = 1 candle, v2 e v3 = 3 candles, v3 com `barras`; trocar =
  promover). Gráfico
  com até 3 faixas (t+1..t+3) nas posições dos candles, rótulos máx/mín no eixo só de t+1, "Faixas anteriores"
  só de t+1; card "Próximos candles" (tabela por candle); leitura sob o cursor com as faixas previstas 1, 2 e 3
  candles antes. Saídas que cairiam na semana seguinte ficam ocultas (`valido`; hora do último candle de sexta
  medida na base = 21h). Guia Desempenho com seletor de candle (cor = componente). Retreino usa o alvo do
  champion (tag `alvo`) e herda a aprovação por saída.
- Registro de alvos (etapa 7a, MLflow rodando): `scripts\registrar_alvo.bat --alvo candle_n1`
  (`ncp.training.target_register`): exige holdout aprovado; treina até `holdout_end`; calibração FIXA com
  as previsões fora da amostra dos `calibration_months` meses até o fim do treino; registra
  `targets.<alvo>.registered_model_name` (`ger40_h1_candle`, pyfunc `CandleShapeModel`: colunas
  `<saída>_q<q>` em % do fechamento) com alias `challenger`. Promoção manual:
  `scripts\promote_model.bat <versão> --alvo candle_n1`. v1 registrada em 2026-10-24 (treinada até
  2026-10-16 20:00; features ao vivo x treino conferidas: diferença zero). Com grupos de features:
  `registrar_alvo.bat --alvo candle_n123 --grupos barras` exige o holdout `stage = holdout_grupos` desses grupos com
  `vence_controle_media=True` (aprovação por saída = linhas de base do mesmo holdout) e grava a tag `grupos`.
- App e formato do candle (7a): carrega o champion de `ger40_h1_candle` (`live.candle_model`; cópia local
  em `data/live_model/ger40_h1_candle/`) e, a cada candle fechado, prevê com a MESMA linha de features da
  direção; log em `predictions_ger40_h1_candle_n1` (uma por candle/versão; `real_*` resolvido pelo mesmo
  `TargetSpec.compute` do treino) e `GET /api/candle_predictions`. Sem esse modelo (ou com falha nele), a
  direção segue normal com aviso.
- Visual do formato do candle (7b): plugin `ShapeBands` (primitive do Lightweight Charts, em `app.js`) desenha
  na posição do candle previsto a faixa de 80% da máxima e da mínima (lavado neutro `--ghost-wash`, sem cor de
  direção) e as medianas (traços), ATRÁS dos candles; medianas também como rótulos "máx/mín" no eixo de preço.
  Botões "Formato": "Próximo candle" (ligado) e "Faixas anteriores" (localStorage `ncp.shape`); a leitura sob o
  cursor mostra a faixa prevista para o candle e, se resolvido, o real com ✓ dentro / ✗ fora. Card "Próximo
  candle" (pontos e níveis) e chip "Formato"; o card/chip/aviso do modelo de direção passaram a dizer "Direção".
- Marcadores de estrutura (Brooks) no gráfico do app: botões "Estrutura" (`GET /api/structure`,
  `ncp.live.structure`) usam as MESMAS funções das features; servem para o usuário conferir as regras.
- Testes: `venv\Scripts\python.exe -m pytest`.
- Linhas de base (MLflow rodando): `scripts\train_baselines.bat --stage walk-forward`
  (~3–3,5 h; retomável, cache em `data/walk_forward/`) e depois
  `scripts\train_baselines.bat --stage holdout` (UMA vez; registra o vencedor como
  `challenger`, retreinado com todos os dados). Experimento MLflow: `ger40_h1_baselines`.
- Rede (Fase 5, MLflow rodando): `scripts\train_dl.bat --stage select` (12 configs nos últimos
  24 folds) → `--stage walk-forward` (vencedora, 63 folds, média de 3 sementes + linhas de base)
  → `--stage holdout` (UMA vez; só registra `challenger` se vencer todas as linhas de base no
  walk-forward e no holdout). Cache em `data/dl_cache/`; experimento MLflow `ger40_h1_dl`.
  Grade e treino em `[dl]` do settings.toml.
- Modelos de sequência: o app passa ao modelo as últimas `sequence_length` linhas de features
  via `ncp.live.feed.live_feature_rows`, que lê o histórico SEMPRE a partir do início de um dia
  (acumulados da sessão ficam errados, sem virar NaN, se a leitura começar no meio do dia).
- Promoção: `scripts\promote_model.bat <versão>` (move `champion`, marca o anterior com tag
  `ex_champion`; preferir ao alias manual na UI, que não deixa histórico).
- Retenção: `scripts\cleanup_models.bat` (simula) / `--apply` (modelo de direção e modelos dos alvos, ex.:
  `ger40_h1_candle`). Mantém champion, challenger,
  os `models.retention.keep_ex_champions` (=2) últimos ex-champions e versões com tag
  `manter=true`; apaga só os arquivos de modelo das demais (runs e métricas ficam).
  Apaga o cache `data/walk_forward/*.pkl` só se o holdout daquele walk-forward já rodou.
  NUNCA usar `mlflow gc` sem `--run-ids`: ele esvazia também a lixeira de runs.
- Versões no MLflow vêm como int: comparar sempre com `str()`. `search_model_versions`
  não traz aliases (usar `get_registered_model(name).aliases`).
- App ao vivo: atalho "Next Candle" na Área de Trabalho → `scripts\open_app.bat` (sobe o app se
  preciso e abre o navegador; checagens em 127.0.0.1 porque "localhost" tenta IPv6 primeiro)
  ou `scripts\start_app.bat` → http://localhost:8000 (MT5 aberto). MLflow é
  opcional: o app usa a cópia local do champion em `data/live_model/` (baixada quando o
  MLflow está ligado; troca de champion vale ao reiniciar o app). Previsões ao vivo vão para
  `predictions_ger40_h1` (uma por candle/versão; nunca retroativas). Hora atual do servidor =
  relógio do PC em `market.server_timezone`. Front-end em `app/web/` (tema escuro, alta azul /
  baixa vermelho, validado com a skill dataviz); Lightweight Charts 5.2.1 em `app/web/vendor/`.
- Guia Desempenho (`#desempenho` no app; `ncp.live.performance`, `GET /api/performance`): métricas do
  champion carregado em duas fontes — **fora da amostra** (previsões recalculadas para TODOS os candles
  depois de `treinado_ate`, nunca gravadas) e **ao vivo** (log `predictions_*`). Linha de base
  `performance.baseline` treinada só até `treinado_ate`; diferença com bootstrap por semana; faixas com
  os limiares FIXOS do treino; checagem de skew (ao vivo × recalculada, tolerância
  `performance.skew_tolerance`). Referência (holdout ou retreino) vem do `meta.json` da cópia local,
  renovado sempre que o app sobe com o MLflow ligado.
- Retreino mensal (MT5 aberto + MLflow): `scripts\retrain.bat` → atualiza a bronze, lê a receita do
  champion (tag `receita`; versões antigas: tags da run do holdout), mini walk-forward dos últimos
  `retrain.folds` (=24) meses completos contra `retrain.baseline_rivals` (experimento `ger40_h1_retreino`),
  treina com todos os dados e registra `challenger` com tags `origem=retreino_mensal`, `receita`,
  `treinado_ate`, `vence_todas_linhas_de_base` (HERDADA da validação original da receita),
  `retreino_vence_linhas_de_base` e `referencia_*`; no fim simula a limpeza. Recusa se não houver mês
  completo novo desde o `treinado_ate` do champion (`--force` ignora; `--sem-atualizar` pula o MT5).
  Promoção continua manual (`promote_model.bat`) e vale ao reiniciar o app.
  Desde a 7c (2026-10-24) a mesma rodada retreina também o champion do formato do candle
  (`ncp.training.target_retrain`): mini walk-forward com o modelo CALIBRADO x as 4 linhas de base do alvo (nos
  meses em que a calibração tem histórico), treino com todos os dados, calibração recalculada com os últimos
  `calibration_months` meses do mini walk-forward, `challenger` de `ger40_h1_candle` (tags `referencia_*` com
  prefixo `modelo`). Cada modelo tem a sua regra de mês novo; erro em um não impede o outro. Os grupos de features
  vêm da tag `grupos` do champion (treino com base + grupos; o challenger herda a tag e `vence_controle_media`).
- Guia Desempenho do formato do candle (7c): seletor "Direção | Formato do candle" (`app/web/shape_perf.js`,
  `GET /api/shape_performance`, `ncp.live.shape_performance`): mesmas fontes (reconstruído/registrado) e skew;
  pinball modelo x `performance.candle_baseline` (sazonal, treinada até `treinado_ate`), diferença com bootstrap
  por semanas (intervalo e veredito SÓ com 2+ semanas), % dentro da faixa, erro da mediana e largura em pontos,
  calibração por quantil e referência do holdout/retreino (`registry.candle_reference`).
- uvicorn precisa do pacote `websockets` para o WebSocket (o TestClient não detecta a falta).
- Holdout é fixo a partir de 2026-04-01 (`validation.holdout_start`); nunca mover.
- Dados após 2026-10-16 (fim do holdout) servem para a avaliação ao vivo.
- Git: commits anteriores a e9a4d79 ainda versionam `database.db`; fazer checkout deles
  sobrescreve/apaga o banco local. Fazer backup de `data/` antes.
