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
  horizonte atravessa o fim de semana (`target.horizon_rule = "mesma_semana"`). Outros alvos (zona morta,
  horizontes maiores, formato do candle) só no laboratório por enquanto (ver "Alvos alternativos" em Comandos).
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
- copy_rates_from_pos exige count < maxbars (terminal com maxbars = 1.000.000 desde 2026-10-26; antes 100.000;
  mudar "Máx. barras no gráfico" só vale depois de reiniciar o MT5).

## Fatos dos dados do BTCUSD M5 (instrumento `btcusd_m5`, medidos em 2026-10-26)
- Bronze `bronze_btcusd_m5`: 845.537 candles de 2015-03-26 03:00 a 2026-10-26 22:00 (carga completa com maxbars =
  1.000.000; o novo valor só valeu depois de reiniciar o MT5; com 100.000 o M5 começava em 2025-10-20). 0 duplicados,
  0 OHLC inconsistente.
- Candles faltantes (buracos de 10 a 60 min) por ano: 2015 83%, 2016 67%, 2017 20% (spread 0 até 2017) -> inúteis;
  2018 0,7%; 2019 3,2%; 2020 0,5%; 2021 0,4%; de 2022 em diante <= 0,1%.
- Pregão: até 2024-03-23 fechava no fim de semana (último candle sexta 22:55, volta domingo 23:00); desde 2024-03-30
  negocia 7 dias, 288 candles/dia, pausa semanal sexta 23h -> sábado 09h (10 h; 11 h, de sexta 22h, nas semanas em que
  só os EUA já mudaram de horário: a pausa segue Nova York); 25/12 e 01/01 com pausa de 24 h.
- Horário de verão no relógio do servidor: na primavera pula de 02h para 03h (2025-03-30, 2026-03-29: buraco de 1 h);
  no outono o dia tem 288 candles, sem hora repetida (~1 h real some sem buraco visível); antes de 2024-03 as trocas
  caíam no fim de semana fechado. Falha real: 40 min no sábado 2026-10-24.
- tick_volume mudou de patamar em 2025-12 (mediana mensal 97 a 649 de 2024-01 a 2025-11; 739 a 3.273 desde 2025-12).
  As features base usam só o tick_volume relativo (razão sobre a média dos 10 candles).
- Spread (points): mediana 3.000 em 2018–2020 (maior que a amplitude mediana do candle); mediana mensal 4.019 a 9.500
  desde 2024 (9.150 em 2025-12 e 2026-01). De 2025-10-20 a 2026-10-26: spread mediano 4.568 x amplitude mediana do
  candle 10.211 points (spread/amplitude mediana 0,49).
- Custo medido: features base de 2019-12 a 2026-10 em 2 s (576.271 linhas completas, processo ~1 GB); 1 LightGBM de
  quantil com 505 mil linhas = 5 s; 1 RandomForest (`[models.random_forest]`) com 505 mil linhas = 134 s.
- Alvo e validação (M2, 2026-10-26): treino desde 2020-01-01, walk-forward desde 2022-01 (51 folds), MESMO holdout do
  Ger40 (2026-04-01 a 2026-10-16). Regra de validade `target.horizon_rule = "consecutivos"`: t+n só vale se
  datetime[t+n] - datetime[t] = n x 5 min (exclui pausas e buracos, não a virada de semana): 569.956 linhas desde 2020,
  sem alvo 0,14% (n=1) / 0,27% / 0,41% (n=3), a maioria às sextas; taxa de alta ~0,50.
- Laboratório da M2 (experimento MLflow `btcusd_m5_laboratorio`, receitas iguais às do Ger40, sem grupos):
  `candle_n123` (30 folds, avaliado calibrado K=6 em 2024-04..2026-03): o controle venceu as 4 linhas de base nas 9
  saídas com significância (pinball média 0,03187; calibrado 0,03179; melhor linha de base `amplitude_media` 0,03249;
  faixa de 80% calibrada com 79,4–80,4% dentro). Direção (RF sem peso, 24 folds, UMA vez): log-loss média 0,69227 x
  0,69315 (taxa constante) e 0,69324 (persistência), as 3 saídas significativas, AUC 0,525; mas SEM utilidade: nas
  faixas 10/20/30% mais confiantes o acerto é 53–56% x breakeven 71–84% (spread), pontos líquidos −53 a −62 por
  operação (pontos = USD por 1 BTC). Decisão do usuário (2026-10-27): MANTER o modelo de direção do BTC mesmo assim
  (segue para walk-forward/holdout na M3 e para o app na M4); o formato do candle também segue para a M3.
- M3 (2026-10-29 a 31; MLflow `btcusd_m5_laboratorio` e `btcusd_m5_baselines`): os grupos do próprio ativo (`barras`,
  `diario`, `swings`, `micro_canais`, `pullbacks`; `medias` e os de outros ativos ficaram de fora: exigem M30/bronzes
  H1) não têm vazios nem infinitos no BTC. Laboratório do `candle_n123` (30 folds, calibrado K=6, Holm entre 6): os 6
  passaram no critério da média (`barras` −1,7%, `swings` −0,6%, `diario` −0,5%, `pullbacks` −0,06%, `micro_canais`
  ~0% com p = 0,045, os 5 juntos −1,8%; `swings` não tinha passado no Ger40). Walk-forward completo (51 folds,
  calibrado K=6, avaliado 2022-07..2026-03; controle + os 6, decisão do usuário): controle 0,03332 (melhor linha de
  base `amplitude_media` 0,03413); passaram `barras` 0,03279, `diario` 0,03315, `swings` 0,03314, `pullbacks` 0,03330
  e os 5 juntos 0,03273 (9/9 saídas cada); `micro_canais` NÃO (p = 0,48); faixa de 80% com 79,6–80,1% dentro. Regra
  fixada antes -> os 5 juntos (87 features; −0,00007 x `barras` sozinho, p = 0; melhor que o controle em todos os
  anos de 2022 a 2026, −1,5% a −2,5%). Walk-forward da direção (grade completa, 36 combinações, 27h34): vencedor
  `random_forest__half_life_6m` 0,69148 x taxa constante 0,69315 e persistência 0,69279 (3 horizontes significativos,
  AUC 0,531), sem utilidade (acerto 54,5–57,1% x breakeven 81–101%; −54 a −60 pontos por operação). Para a M4:
  `pullbacks` exige `live.features_lookback` > 500 no BTC (`pb_l_count` chega a 564) e `diario` precisa do dia
  anterior inteiro (288 candles).
  HOLDOUTS (2026-10-31, UMA vez cada): controle (run `holdout_candle_n123_20261031-1859`; walk-forward mensal de
  2026-04-01 a 2026-10-16, calibrado K=6) venceu as 4 linhas de base nas 9 saídas (pinball média 0,02558 x
  `amplitude_media` 0,02602). Os 5 grupos x controle (run
  `holdout_candle_n123_barras+diario+swings+micro_canais+pullbacks_20261031-2049`, `stage = holdout_grupos`): APROVADO
  — 0,02510 x 0,02558 (−1,9%, p = 0), as 9 saídas melhores com significância, melhor que o controle em todos os 7
  meses (63/63 mês x saída) e vence as 4 linhas de base nas 9 saídas; faixa de 80% com 80,7–81,8% dentro. Direção
  (`run_baselines --stage holdout`): `random_forest__half_life_6m` 0,69218 x taxa constante 0,69316 e persistência
  0,69294, 3 horizontes significativos (AUC 0,524) -> `btcusd_m5_direction` v1 `challenger` (treinado até
  2026-10-26 22:00); sem utilidade (acerto 53,1–56,2% x breakeven 71–85%; −37 a −43 pontos por operação). O holdout
  da direção usa todos os candles desde `holdout_start` até o fim da bronze (aqui 2026-10-26 22:00, 56.561 linhas),
  não para em `holdout_end` como o do formato do candle (corrigido na M4: desde 2026-12-10 os holdouts da direção e da
  rede também param em `holdout_end`, `ncp.training.dataset.until_holdout_end`).
  M4 (2026-12-10): o app ficou desligado de 2026-10-26 22:00 a 2026-12-07 e a bronze ganhou um buraco de 41 dias (o
  feed lia só `data.incremental_candles` = 1.000 candles = 3,5 dias de M5, sem checar buraco) -> o feed agora lê do MT5
  o trecho que falta (`LiveFeed.fetch_closed`, mesma regra `needs_full_reload` do update) e a bronze foi recarregada com
  `--full` (857.701 candles até 2026-12-10 16:40, 0 duplicados, 0 OHLC inconsistente; desde 2026-10-01 só as pausas
  semanais e a falha de 10-24). `btcusd_m5_candle` v1 registrada com os 5 grupos (run
  `registro_candle_n123_20261210-1413`, treinada até 2026-10-16 22:50, calibração 2026-05 a 2026-10, 9/9 saídas
  aprovadas; 1h20 de registro) e PROMOVIDA a champion junto com `btcusd_m5_direction` v1 (`live.direction_model = true`,
  `live.candle_model = "btcusd_m5_candle"`). `live.features_lookback` = 900 no BTC (opções 600/900/1200/1500, a menor
  com diferença zero: com 600, 30 de 41 candles fora da amostra com `day_` diferente do treino; com 900, zero em 41
  sorteados e nos 155 piores casos = 1º candle de cada dia + maiores `bar_ema_gap_bars`, `swing_*_age`, `mc_*_len`,
  `pb_*_count` em relação ao histórico lido; ~3 s por previsão). App: previsões ao vivo x recalculadas com diferença 0
  (formato) e 2e-16 (direção). Fora da amostra até 2026-12-10 18:35: formato vence `amplitude_media` nas 9 saídas
  (14.799 candles, 9 semanas, p <= 0,001; faixa de 80% com 77,5–80,5% dentro); direção melhor que a persistência em
  n=1 e n=2 (p = 0,026 e 0,042), n=3 sem diferença, sem utilidade (acerto 53,5–57,3% x breakeven 64,5–73,7%; −34 a
  −42 pontos por operação). Desempenho: `performance.baseline` = `persistencia__half_life_6m`,
  `performance.candle_baseline` = `amplitude_media__sem_peso`; retreino contra `retrain.baseline_rivals` = as 2
  ingênuas do walk-forward da direção.
  1º retreino (2026-12-10, 6h30; experimento `btcusd_m5_retreino`, mini walk-forward de 24 meses 2024-12 a 2026-11):
  direção (RF, ~5 a 10 min por mês) log-loss média 0,69217 x taxa constante 0,69316 e
  persistência 0,69301, os 6 contrastes significativos (AUC 0,524) -> `btcusd_m5_direction` v2 `challenger`
  (treinado até 2026-12-10 18:45); formato do candle (calibrado K=6, avaliado de 2025-06; ~6 a 7 min por mês) pinball
  média 0,02729 x `amplitude_media` 0,02831 (melhor linha de base), as 36 comparações (9 saídas x 4 linhas de base)
  significativas, faixa de 80% com 80,4% dentro -> `btcusd_m5_candle` v2 `challenger` (treinado até 2026-12-10 22:20,
  calibração 2026-06 a 2026-11). Os dois `treinado_ate` diferem porque o app segue gravando a bronze durante o retreino.
  As duas v2 PROMOVIDAS a champion no mesmo dia (v1 -> `ex_champion`; OK do usuário) e o cache do walk-forward da
  direção do BTC apagado pelo `cleanup_models.bat --apply` (36 arquivos, 2.277,8 MB).

## Fatos dos dados do GOLD D1 (instrumento `gold_d1`, medidos em 2026-12-13)
- Plano aprovado (2026-12-13), uma fase por vez com OK do usuário: 1 = dados e gráfico (FEITA em 2026-12-13, branch
  `gold-d1`); 2 = alvo n = 1, 2, 3 e laboratório (RODADA em 2026-12-13 e 14, nenhum modelo passou no critério; ver abaixo);
  3 = walk-forward e holdout (FEITA em 2026-12-14: faixas APROVADAS, direção não); 4 = app (previsões, Desempenho e retreino
  adaptados ao diário; FEITA em 2026-12-14, ver "Fase 4"). Modelos: faixas de preço e direção. Regra do usuário: se NENHUM modelo vencer os testes, promover o
  melhor mesmo assim e sinalizar no app como no Ger40 ("só para acompanhar" / sem vantagem comprovada).
- Holdout PRÓPRIO, fixo: 2024-10-01 a 2026-10-16 (528 candles, margem de 95% de ±4,3 pontos num acerto de 50%; com as datas
  do Ger40 seriam 142 candles e ±8,2). Treino desde 2015-01-01 (2.516 candles até 2024-09-30): até 2014-12 o MT5 só tem 1
  candle H1 por dia e o diário não pode ser conferido.
- Bronze `bronze_gold_d1`: 3.444 candles de 2013-08-08 a 2026-12-10, só de segunda a sexta, 0 duplicados, 0 OHLC
  inconsistente; iguais ao agregado do H1 em todos os campos. 2 ou 3 dias úteis sem candle por ano (01/01, sexta-feira
  santa, 25/12; `dias_uteis_sem_candle` no relatório de qualidade dos diários).
- Domingo (`data.merge_sunday = true`, `ncp.data.sundays`): nas ~4 semanas por ano em que só os EUA já mudaram de horário o
  ouro reabre às 23h de domingo e o MT5 cria um candle "diário" de 1 hora (60 desde 2013); ele é somado ao da segunda na
  carga e no ciclo ao vivo. É a única diferença em relação ao gráfico do MT5.
- Pregão: 00h às 23h do servidor (último candle H1 = 22h). O MT5 só dá o candle de sexta por fechado quando o próximo abre
  (domingo 23h ou segunda 00h); por isso o GOLD usa `live.close_by_clock` (ver "Fase 4").
- Validade: `target.horizon_rule = "pregoes_seguidos"` (t+n = n-ésimo candle seguinte; sexta -> segunda vale), porque
  `mesma_semana` e `consecutivos` aproveitam só 80% / 60% / 40% dos candles em n = 1 / 2 / 3. `features.exclude` tira do
  conjunto base as 7 colunas constantes e as 6 repetidas no D1 (sobram 37); grupo `medias` só em D1/W1; sem a linha de base
  sazonal por hora (igual à `amplitude_media`). `report.bootstrap_block = "M"` (blocos de 1 mês; padrão = semana).
- Custo: spread mediano 25 points (US$ 0,25) x amplitude mediana US$ 98 no último ano; swap em 2026-12-13 (points por noite,
  quarta conta 3): compra −60,45, venda +29,12, MAIOR que o spread. Com spread de US$ 0,55 + swap, breakeven de ~50 a 51,5%.
  O MT5 só informa o swap de hoje, sem histórico: `swap_costs` (`ncp.training.dataset`) aplica-o como % do preço de cada dia,
  só no relatório de utilidade. A operação abre em t+1 e fecha em t+n: n = 1 não paga noite, n = 2 paga uma, n = 3 duas.
- Sinal antes do holdout (2016-01 a 2024-09): autocorrelação da amplitude 0,30 / 0,33 / 0,30 (t+1..t+3) e do retorno 0,02 /
  −0,03 / 0,01 (margem de 95%: 0,04); taxa de alta 0,53.
- Laboratório da fase 2 (2026-12-13; MLflow `gold_d1_laboratorio`; avaliado em 2018-01..2024-09, 1.739 dias; controle + `medias`,
  `barras`, `swings`, `micro_canais`, `pullbacks` e os 5 juntos, Holm entre 6; holdout NÃO usado): NENHUM modelo venceu as
  linhas de base e nenhum grupo passou no critério da média.
  `candle_n123` (LightGBM, calibrado K=12): `amplitude_media` 0,20904 (melhor de todos; 79,8% dentro da faixa de 80%, erro da
  mediana US$ 11,27) x `barras` 0,21736 (melhor modelo), controle 0,21907, `medias` 0,22359 (pior); o controle é pior que a
  `amplitude_media` nas 9 saídas e todas as versões são piores que ela em todos os anos de 2018 a 2024. Causa medida em 14
  meses: perda do LightGBM 0,114 no treino x 0,195 fora dele (`amplitude_media` 0,199 x 0,185) = excesso de ajuste com 771
  a 2.447 linhas de treino.
  Direção (RF sem peso, 81 folds): persistência 0,69160 e taxa constante 0,69270 x `swings` 0,70066 (melhor modelo) e controle
  0,70125 (pior que 0,69315 = moeda), AUC 0,48–0,49; acerto 47–52% (taxa constante 53%) e nenhuma faixa de confiança com
  lucro comprovado depois de spread e swap. Plano aprovado em 2026-12-14: não criar versões novas da direção.
- Dois modelos mais simples das faixas (2026-12-14, valores aprovados pelo usuário; mesmo período, K=12): `media_3_prazos`
  (`LinearQuantiles`: regressão quantílica linear sobre as amplitudes médias de 1, 5 e 20 dias, `mean_windows` do alvo, colunas
  `aux_amplitude_media_pct_<w>`) e `correcao_media` (`ScaledLightGBM`: LightGBM de alvo / média de 20 dias, 4 folhas, mínimo
  de 100 por folha, 100 árvores, taxa 0,03; `models.correcao_media`). Critério fixado antes (`lab.beats_rivals_mean`, tag
  `vence_linhas_de_base_media`): perda média menor que a de CADA linha de base, com Holm entre os 2, e nenhuma saída
  significativamente pior. NENHUM passou: `media_3_prazos` 0,20767 x `amplitude_media` 0,20904 (−0,7%, p = 0,031; Holm exige
  0,025), `correcao_media` 0,21033 (pior, p = 0,909; máxima de t+2 e t+3 significativamente piores). Os dois vencem o controle.
  Observação feita DEPOIS de ver o resultado (não vale como aprovação): a calibração mensal piora os modelos no D1;
  `media_3_prazos` SEM calibração = 0,20669 (−1,1% x `amplitude_media`, IC −0,00372 a −0,00109, p < 0,001; igual com blocos de
  semana ou trimestre; melhor em 6 dos 7 anos e em 52 de 81 meses; 9/9 saídas melhores, 6 com significância; 79,9% dentro da
  faixa). Se o ganho se repetir, a chance de o holdout (528 dias) confirmá-lo com p < 0,05 é de ~60% (aproximação normal).
- Fase 3, faixas (2026-12-14, UMA vez; run `holdout_candle_n123_20261214-0855`; retreino mensal de 2024-10 a 2026-10, 528 dias,
  `media_3_prazos` SEM calibração, agora a `recipe` do alvo): APROVADA pelo critério fixado antes (perda média menor que a de
  CADA linha de base com significância e nenhuma saída significativamente pior; tag `vence_linhas_de_base_media`): 0,33690 x
  `amplitude_media` 0,34709 (−2,9%, p = 0,015), `amplitude_anterior` 0,36566 e `quantil_constante` 0,39821 (p = 0). 9/9 saídas
  melhores que a `amplitude_media`, 6 com significância (as 3 mínimas não: p = 0,13 a 0,43); melhor em 20 de 25 meses e nos 3
  anos (+0,9% / +2,5% / +3,6%); sem os 10 dias de maior diferença o ganho segue (−0,0065). Faixa de 80%: 77,1% dentro (máxima e
  mínima de t+2 e t+3: 71–74%, estreitas; amplitude 82–83%); erro da mediana US$ 41,06 x 42,13; largura US$ 112 x 126.
  `vence_todas_linhas_de_base` = False (exige as 9 saídas x 3 linhas de base): o registro usou o critério da média
  (`--criterio-media`), com as 9 saídas no app. Por candle (média das 3 saídas, x `amplitude_media`; as mesmas previsões,
  conferidas com diferença zero, em `significancia_candle.csv` da run): t+1 −5,2% (p = 0), t+2 −2,5% (p = 0,033), t+3 −2,1%
  (p = 0,051, sem significância).
- Fase 3, direção (2026-12-14; MLflow `gold_d1_baselines`, 36 combinações, 81 folds 2018-01..2024-09): os 18 métodos simples
  ficaram à frente dos 18 modelos treinados; vencedor `persistencia__half_life_48m` 0,69138; melhor treinado
  `random_forest__sem_peso` 0,70125; LightGBM 0,82 a 0,97. HOLDOUT (UMA vez, com retreino mensal: `validation.holdout_monthly`,
  só do GOLD): 0,68836 x `taxa_constante__half_life_24m` 0,68951 (só n = 1 significativo, p = 0,047) e RF 0,69735; acerto
  55,1% / 54,4% / 55,5% = apostar sempre em alta (p entre 0,50 e 0,58: NUNCA prevê baixa); nenhuma faixa com lucro
  comprovado. Registrado `gold_d1_direction` v1 `challenger` (treinado até 2026-10-16; `vence_todas_linhas_de_base` = False: um
  método simples vencedor nunca é aprovado). `best_trained` no selection.json entra no holdout só para registro.
- Fase 4, app (2026-12-14, plano aprovado pelo usuário): `gold_d1_candle` v1 (`registrar_alvo.bat --alvo candle_n123
  --criterio-media`, treinado até 2026-10-16, tags `criterio_aprovacao = media` e `saidas_vencedoras_holdout` = as de t+1 e
  t+2) e `gold_d1_direction` v1.
  Candle fechado pelo relógio (`live.close_by_clock`, GOLD e Ger40; `LiveFeed.finished_by_clock`): o horário acabou e, há
  `stale_tick_seconds` (120 s), o terminal está conectado (`terminal_info().connected`) e os valores não mudam; o de sexta é
  previsto no sábado às ~00h04 (se o PC, o MT5 e o app estiverem ligados) e o atraso só conta com o próximo pregão aberto
  (app aberto na segunda ainda prevê com o candle de sexta; depois de meia-noite, espera o candle novo). Faixas da semana
  seguinte nunca ficam ocultas (`friday_close_of_table` = None com `pregoes_seguidos`).
  As colunas `aux_*` que a fórmula lê entram no modelo registrado (`run_baselines.input_columns`) e ao vivo saem do mesmo
  `TargetSpec.compute`. Conferido nos últimos 600 candles (2024-08-16 a 2026-12-11): features com diferença até 8,9e-16,
  faixas 1,8e-15, direção 0; 44 ms por leitura com `features_lookback` = 500.
  Direção = regra simples (`LiveModel.simple_rule`/`always`, de `possible_probs` dos modelos): no app sem setas, sem contorno
  e sem a opção "Direção" em Camadas; rodapé "só para acompanhar (sempre prevê alta)".
  Desempenho por mês (`periodo` = "mes" pelo `report.bootstrap_block`; `NCP.period` em `common.js`; os campos `semanas` e
  `por_semana` da API contam meses; `verdict_min_weeks` = 4 meses) e custo com swap (`custo` = "spread_swap"). Nota inicial
  (dos testes): direção = mal, faixas = atenção (t+3 "sem certeza").
  Retreino pelo critério da média (herda as tags do champion; `retreino_saidas_aprovadas` = saídas dos candles em que a média
  venceu). Ensaiado em 2026-12-14 numa cópia do MLflow (nada registrado de verdade; 24 meses, 2024-12 a 2026-11, ~7 min):
  faixas 0,35179 x `amplitude_media` 0,36182 (−2,8%, p = 0,014; t+3 de novo sem significância, p = 0,06; 76,8% dentro);
  direção 0,68877 x `taxa_constante` 0,69044 (só n = 1 significativo: não vence).
  As duas v1 PROMOVIDAS a champion em 2026-12-14 (autorizado pelo usuário no OK da fase 4); cópia local já baixada.

## Fatos dos dados do Usa500 M30 (instrumento `usa500_m30`, medidos em 2026-12-14)
- Plano aprovado (2026-12-14), uma fase por vez com OK do usuário: 1 = dados e gráfico (FEITA em 2026-12-14, branch
  `usa500-m30`); 2 = laboratório (faixas `candle_n123` e direção, n = 1, 2, 3, com os modelos e grupos do BTC; FEITA em
  2026-12-14: faixas passaram, direção não; ver abaixo); 3 =
  walk-forward e holdout (UMA vez; FEITA em 2026-12-15: faixas com `barras` APROVADAS, direção não); 4 = app (previsões, Desempenho, retreino;
  FEITA em 2026-12-16, ver "Fase 4" abaixo). Se nenhum modelo vencer, usar o melhor e
  sinalizar no app, como no GOLD.
- Validação aprovada: treino desde 2018-01-01, walk-forward desde 2020-01, MESMO holdout do Ger40 (2026-04-01 a 2026-10-16:
  6.527 candles, margem de 95% de ±1,21 ponto num acerto de 50%). 97.295 candles de 2018-01 a 2026-03.
- Bronze `bronze_usa500_m30`: 114.101 candles de 2017-04-03 a 2026-12-14, 0 duplicados, 0 OHLC inconsistente; agregado por
  hora = `bronze_usa500_h1` em todos os campos (55.953 horas comparadas, diferença zero). Buracos no pregão: 426 até
  2017-05-03 (falta um candle em cada hora) e só 6 depois (os maiores: 2020-03-18, 7,5 h; 2025-11-28, 11 h).
- Pregão: 46 candles por dia, 00:00 às 23:00 do servidor (último = 22:30), pausa de 1 h às 17h de Nova York. Nas ~4 semanas
  por ano em que só os EUA já mudaram de horário a pausa é das 22:00 às 23:00 e o mercado reabre no domingo às 23:00 (33
  domingos). `data.session_timezone = "America/New_York"` (`quality.session_day`) faz o relatório de qualidade separar essa
  pausa de um buraco.
- Validade: `mesma_semana` com a semana de DOMINGO a SÁBADO desde 2026-12-14 (`comparable`, `W-SAT`; antes segunda a domingo,
  que aceitaria sexta -> domingo 23:00 em 31 / 62 / 62 candles). Valem 99,56% / 99,12% / 98,67% dos candles de 2018-01 a
  2026-03 em n = 1 / 2 / 3. O Ger40 não tem candle no domingo: nenhum candle dele mudou (conferido).
- Custo: spread mediano US$ 0,45 x amplitude mediana US$ 9,54 no último ano (0,05; 23 points até 2025-10, 40 a 80 depois);
  breakeven aproximado 53,7% / 52,6% / 52,1% (n = 1 / 2 / 3). Swap em juros ao ano (modo 5 do MT5): compra −7,15%, venda
  +1,15%, só para operação aberta na pausa diária. tick_volume mudou de patamar em 2025-10 (mediana mensal 681 a 1.222 de
  2025-06 a 09; 1.662 a 11.046 depois).
- Sinal antes do holdout (2018-01 a 2026-03): autocorrelação da amplitude em % do preço 0,71 / 0,65 / 0,61 (t+1..t+3; mesma
  hora do dia anterior 0,62); do retorno −0,008 / −0,004 / −0,014 (margem 0,006); taxa de alta 0,517 / 0,524 / 0,530.
- Laboratório da fase 2 (2026-12-14; MLflow `usa500_m30_laboratorio`; avaliado em 2024-04..2026-03; holdout NÃO usado):
  `candle_n123` (LightGBM, 30 folds, calibrado K=6, Holm entre 6): o controle venceu as 4 linhas de base nas 9 saídas
  (pinball média 0,02812 x `amplitude_hora` 0,03183, a melhor delas, e `amplitude_anterior` 0,03195). Critério da média:
  passaram os 5 grupos juntos (0,02749, −2,2%), `barras` (0,02756, −2,0%), `diario` (−1,2%) e `swings` (−0,5%);
  `micro_canais` (+0,0%) e `pullbacks` (p = 0,136) NÃO. Os 5 juntos x `barras` sozinho: −0,00007, p = 0,052 (sem
  significância; melhor em 16 de 24 meses). Os 5 juntos x `amplitude_hora`: melhor nos 24 meses (−3,6% a −24,9%); faixa de
  80% com 79,5–80,0% dentro; erro médio da mediana em t+1 US$ 3,04 (máxima) e 3,34 (mínima) x 3,33 e 3,61.
  Direção (RF sem peso, 24 folds, só o conjunto base): NÃO venceu: log-loss média 0,69198 x persistência 0,69179 e taxa
  constante 0,69182 (nenhuma diferença significativa), AUC 0,506; acerto 52,0% / 52,4% / 53,1% = apostar sempre em alta
  (52,0% / 52,5% / 53,3%); 10% mais confiantes 53,6% / 53,4% / 53,1% x breakeven 54,5% / 54,3% / 53,5% (sem o swap).
- Fase 3 (OK do usuário em 2026-12-14). Regras FIXADAS ANTES de rodar. Faixas: walk-forward completo (75 folds, 2020-01 a
  2026-03, calibrado K=6, avaliado desde 2020-07) com controle, `barras` e os 5 grupos juntos (só os dois melhores do
  laboratório); concorre quem passar no critério da média contra o controle (Holm entre os 2); os 5 juntos só ganham se forem
  significativamente melhores que `barras` sozinho na perda média (p < 0,05), senão fica `barras`; se nenhum passar, o
  controle. Só o escolhido vai ao holdout, UMA vez. Direção: grade completa (36 combinações), menor log-loss média vence, e
  UM holdout com um treino só (como Ger40 e BTC).
- Fase 3, faixas (2026-12-14 e 15). Walk-forward completo (avaliado 2020-07..2026-03, 69 meses): controle 0,03087, `barras`
  0,03028, os 5 juntos 0,03025, melhor linha de base `amplitude_hora` 0,03384; os dois grupos passaram no critério da média
  (9/9 saídas melhores que o controle). Os 5 juntos x `barras`: −0,00003, p = 0,122 (melhores em 43 de 69 meses) -> pela regra,
  `barras`: −10,5% x `amplitude_hora` (melhor nos 69 meses e em todos os anos, −6,7% a −15,2%) e −1,9% x controle (69/69
  meses); faixa de 80% com 79,8–80,4% dentro. HOLDOUT `barras` (UMA vez, run `holdout_candle_n123_barras_20261215-0030`,
  `stage = holdout_grupos`, 4 h com a direção rodando ao lado): APROVADO — pinball média 0,02356 x `amplitude_hora` 0,02601
  (−9,4%), `amplitude_anterior` 0,02714, `amplitude_media` 0,02784, `quantil_constante` 0,02899: as 9 saídas x 4 linhas de
  base com significância (36/36) e x controle 0,02398 (−1,8%, 9/9 saídas, p <= 0,006). Faixa de 80% com 79,8–81,5% dentro.
  Por mês x melhor linha de base: 61 de 63 mês x saída melhores (2026-09: mínima de t+2 empatada, mínima de t+3 0,6% pior).
- Fase 3, direção (MLflow `usa500_m30_baselines`, 36 combinações, 75 folds, 7h17): vencedor `random_forest__half_life_48m`
  0,69198 x `persistencia__window_48m` 0,69203 e `taxa_constante__sem_peso` 0,69205, nenhuma diferença significativa (AUC
  0,513); prevê alta em 78,5% / 87,2% / 91,2% dos candles (p de 0,29 a 0,72); LightGBM 0,6952 a 0,7256 (todos piores que os
  métodos simples). HOLDOUT (UMA vez, treino só até 2026-03): 0,69134 x persistência 0,69137 e taxa constante 0,69147, nenhum
  horizonte significativo; acerto 51,9% / 52,5% / 54,0% x sempre alta 51,1% / 52,9% / 54,2%; nenhuma faixa de confiança com
  lucro comprovado depois do spread. Registrado `usa500_m30_direction` v1 `challenger` (treinado até 2026-10-16 22:30,
  `vence_todas_linhas_de_base` = False).
- Fase 4, app (2026-12-16, OK do usuário). `usa500_m30_candle` v1 (`registrar_alvo.bat --alvo candle_n123 --grupos barras
  --instrumento usa500_m30`, 7 min; run `registro_candle_n123_20261216-2103`; treinado até 2026-10-16 22:00, calibração 2026-05
  a 2026-10, 9/9 saídas aprovadas, tag `grupos = barras`) e `usa500_m30_direction` v1 PROMOVIDAS a champion
  (`live.direction_model = true`, `live.candle_model = "usa500_m30_candle"`; `performance.baseline` = `persistencia__window_48m`,
  `retrain.baseline_rivals` = os 2 ingênuos do walk-forward; `close_by_clock` e `features_lookback` = 500 herdados de [live]).
  Ao vivo x treino em 366 candles de 2026-10-19 a 12-14 (amostra + 1º candle de cada dia + 30 maiores `bar_ema_gap_bars`):
  features e faixas com diferença 0, direção 3,3e-16; 42 ms por leitura. Direção NÃO é regra simples (prevê baixa às vezes):
  setas no gráfico, como no Ger40, com o rodapé "só para acompanhar".
  Fim da semana no relógio do PREGÃO (`FridayClose.timezones`, `candle_predictions.session_clock`, a partir de
  `data.session_timezone`): no servidor a sexta do Usa500 termina às 22:30, mas às 21:30 nas semanas em que só os EUA já
  mudaram de horário (31 sextas desde 2018); em Nova York, sempre às 16:30. Com o horário do servidor, essas sextas mostrariam
  155 candle x saída da semana seguinte e preveriam o candle das 21:30. Ger40, BTC e GOLD sem `session_timezone`: nada muda.
  Noites reais repetidas (2026-03-02..04-03 e 10-19..12-11; último candle antes de cada pausa): segunda a quinta previstas na
  hora (22:30: 35 de 35; 21:30 nas semanas de horário diferente: 16 de 16); sextas sem previsão (22:30: 7; 21:30: 4); pregões
  encurtados por feriado (sexta 15:00 e 19:00, quinta 18:30) previstos (os de sexta terminam "sem resultado").
  App de teste (cópia do banco, 2026-12-17 01:06 do servidor): previsões ao vivo do candle das 00:30; Desempenho (9 semanas,
  1.956 candles): direção "Atenção" (acerta mais que o chute só em +2), faixas "Indo bem" (77–78% dentro; erro −13% / −8% /
  −6% x `amplitude_hora`); sem rolagem em 1366x768; 0 erros na página.
  Retreino ensaiado em 2026-12-16 numa CÓPIA do MLflow (porta 5001; nada registrado de verdade; `retrain --sem-atualizar
  --instrumento usa500_m30`, 1 h; 24 meses, 2024-12 a 2026-11; bronze até 2026-12-14 15:00): direção 0,69242 x persistência
  0,69230 e taxa constante 0,69233 (nenhum horizonte significativo: não vence); faixas (calibradas, avaliadas de 2025-06)
  0,02538 x `amplitude_hora` 0,02799 (−9,3%), as 36 comparações significativas, 80,3% dentro da faixa. A simulação de limpeza
  aponta o cache do walk-forward da direção (36 arquivos, 463,9 MB) como apagável (holdout já rodou).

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
  URI via env MLFLOW_TRACKING_URI (`http://127.0.0.1:5000` desde 2026-12-11: o servidor só escuta em IPv4 e
  "localhost" tenta o IPv6 antes; no Windows cada conexão recusada leva ~2 s).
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
config/ · src/ncp/{data,features,training,live} · app/web/ · scripts/ · tests/ · README.md + docs/images/ (capturas do app) · LICENSE (MIT) ·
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
- Vários instrumentos (ativo + tempo gráfico; M0 aprovada em 2026-10-26): as seções do settings.toml são as do
  instrumento padrão (`[instruments] default = "ger40_h1"`); cada outro instrumento terá `[instruments.<nome>]` só com o
  que muda (mesclado por cima; `targets` é só dele; experimentos do MLflow e modelos registrados próprios são
  obrigatórios; `storage`, `live.port`, `live.poll_seconds` e `features.cross_assets` valem para todos).
  `get_settings()` devolve a configuração do instrumento atual: `use_instrument(nome)` (app), variável
  `NCP_INSTRUMENTO` ou a opção `--instrumento <nome>` de todos os scripts .bat (sem ela = padrão, tudo como antes).
  Caches do padrão ficam onde estão; os dos outros em `data/instrumentos/<nome>/` (`ncp.config.instrument_path`).
  App: um posto por instrumento, todos na mesma thread do MT5 (`ncp.live.feed.FeedLoop`); rotas e WebSocket com
  `?instrumento=` (padrão = o padrão); seletor no cabeçalho só com 2+ instrumentos (lembrado em localStorage
  `ncp.instrumento`); rótulos de horizonte pelo tempo gráfico (`timeframe_minutes`). Ger40 conferido depois da M0:
  configuração idêntica, mesmas chaves de cache do laboratório, features e previsões da v3 com diferença zero.
  Instrumento em preparação: BTCUSD M5 (`[instruments.btcusd_m5]`; M1 = dados, FEITA em 2026-10-26: bronze desde
  2015 + gráfico ao vivo no app, sem modelos (`live.direction_model = false`, `live.candle_model = ""`;
  `data.cross_asset_history = false` não atualiza as bronzes dos outros ativos); M2 = alvo n = 1, 2, 3 e validação,
  FEITA em 2026-10-26 (`candle_n123` -> `btcusd_m5_candle`; direção testada UMA vez no laboratório, sem utilidade, e
  mantida pelo usuário; ver "Fatos dos dados do BTCUSD M5"); M3 = grupos, walk-forward e holdouts (FEITA em
  2026-10-31: `candle_n123` + os 5 grupos do próprio ativo aprovado no holdout; direção registrada como
  `btcusd_m5_direction` v1 `challenger`); M4 = registro do formato do candle, app e retreino, FEITA em 2026-12-10: `btcusd_m5_candle` v1 e `btcusd_m5_direction`
  v1 champions no app; depois do 1º retreino, as duas v2 champions).
  GOLD D1 (`[instruments.gold_d1]`; fases 1 a 4 feitas em 2026-12-13 e 14): ver "Fatos dos dados do GOLD D1". Usa500 M30
  (`[instruments.usa500_m30]`; fases 1 a 4 feitas de 2026-12-14 a 16): ver "Fatos dos dados do Usa500 M30". Candle diário no app: só a data, sem
  hora (`daily()` em `app.js`), horizontes em dias; ativo sem nenhum modelo: painel e guia Desempenho dizem isso, sem aviso
  de falha, e o log fica oculto.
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
  ficavam diferentes do treino; com 120 ou mais, nenhum); BTCUSD M5 = 900 (M4; ver "Fatos dos dados do BTCUSD M5").
- Laboratório de features (MLflow rodando): `scripts\lab.bat --experimentos medias diario medias+diario`
  → receita `lab.recipe` com controle (conjunto base) x controle + grupos, nos `lab.folds` (=24)
  últimos folds ANTES do holdout, + linhas de base ingênuas; experimento MLflow `ger40_h1_laboratorio`;
  cache em `data/lab_cache/` (desde 2026-10-30 cada experimento libera as suas previsões logo depois de registrado;
  saída idêntica, conferida refazendo do cache o laboratório de grupos do BTC). Funil: vencer o controle com
  significância nos 3 horizontes → walk-forward completo → holdout → dados ao vivo (depois de 2026-10-16).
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
  calibrados, como o modelo em produção (linhas de base ingênuas sem calibração). `--receitas <modelo>__<peso> ...`
  (2026-12-14): outros modelos com o conjunto base x controle e x linhas de base pelo critério da média.
  Linha de base sazonal `amplitude_hora` (mesmo horário, hora:minuto, nos `seasonal_window_days` dias anteriores).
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
  só de t+1; bloco "Previsão" do painel (máxima/mínima/amplitude de t+1..t+3); caixa flutuante sob o cursor com as
  faixas previstas 1, 2 e 3 candles antes. Saídas que cairiam na semana seguinte ficam ocultas (`valido`; `FridayClose` = horário mais comum do
  último candle de sexta na bronze + duração do candle: Ger40 21h, BTC 22:55, Usa500 16:30 de Nova York (relógio do pregão); t+n é da semana seguinte se o candle + n x
  duração passa desse horário; até 2026-12-10 só em horas inteiras). Guia Desempenho com seletor de candle (cor = componente). Retreino usa o alvo do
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
  Menu "Camadas": "Faixas dos próximos candles" e "Faixas anteriores", as duas ligadas por padrão (localStorage
  `ncp.shape`; as anteriores desde 2026-12-11, ligadas 1x também para quem já tinha salvo: `ncp.shape_past_padrao`); a caixa
  flutuante sob o cursor mostra a faixa prevista para o candle e, se resolvido, o real com ✓ dentro / ✗ fora.
- Marcadores de estrutura (Brooks) no gráfico do app: menu "Camadas", seção Estrutura (`GET /api/structure`,
  `ncp.live.structure`) usam as MESMAS funções das features; servem para o usuário conferir as regras (desde
  2026-12-11 só os marcadores: a caixa flutuante do gráfico não mostra mais a parte "Estrutura", pedido do usuário).
- Testes: `venv\Scripts\python.exe -m pytest`.
- Linhas de base (MLflow rodando): `scripts\train_baselines.bat --stage walk-forward`
  (~3–3,5 h; retomável, cache em `data/walk_forward/`) e depois
  `scripts\train_baselines.bat --stage holdout` (UMA vez; registra o vencedor como
  `challenger`, retreinado com todos os dados até `holdout_end`; até 2026-12-10, até o fim da bronze). Experimento
  MLflow: `ger40_h1_baselines`.
  Desde 2026-10-27 o walk-forward guarda na memória só as métricas de cada combinação e relê do cache o vencedor e
  os ingênuos no fim (as 36 combinações do BTCUSD M5 não cabem; resultado idêntico, conferido com o mesmo cache).
- Rede (Fase 5, MLflow rodando): `scripts\train_dl.bat --stage select` (12 configs nos últimos
  24 folds) → `--stage walk-forward` (vencedora, 63 folds, média de 3 sementes + linhas de base)
  → `--stage holdout` (UMA vez, dados até `holdout_end`; só registra `challenger` se vencer todas as linhas de base no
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
- App ao vivo: atalho "Next Candle" na Área de Trabalho → `scripts\open_app.bat` (se o app já responde, só abre o
  navegador; senão mostra a splash screen `ncp.live.splash`, janela tkinter com nome, versão do `pyproject.toml` e
  etapas do carregamento, e sobe o app; a splash abre o navegador quando o servidor responde em /api/meta e mostra o
  erro com botão "Fechar" se o início falhar; checagens em Python e em 127.0.0.1 porque "localhost" tenta IPv6 primeiro)
  ou `scripts\start_app.bat` → http://localhost:8000 (MT5 aberto). O start roda `ncp.live.startup`, que grava as
  etapas (bibliotecas, MLflow, direção/formato/histórico de cada instrumento, servidor web; `startup_steps`) em
  `data/app_inicio.json` (fora do git); o MLflow é checado UMA vez por início (`mlflow_available`: conexão com limite de
  0,5 s antes do /health) e o fechamento da sexta lê só as sextas da bronze (`friday_close_of_table`). Início medido em
  2026-12-11 com o MLflow desligado: antes ~34 s (soma das etapas: 4 checagens do MLflow x ~4,2 s, bronze inteira do
  BTC 5,7 s) + 3,5 s da checagem em PowerShell do open_app.bat; depois 13,7 a 14,4 s até o /api/meta (de ponta a ponta, 2 vezes, sem o laço do MT5; restam
  as bibliotecas ~6 s e o 1º modelo de direção ~6 s) + 0,7 s da checagem do open_app.bat.
  Recursos (branch `otimizacao-recursos`, 2026-12-11; máquina i5-10210U, 8 CPUs lógicas, 7,8 GB com ~1,5 GB livres):
  modelos abertos sem a checagem de dependências do MLflow (`suppress_warnings`; ela varria ~33 mil arquivos: 5–11 s
  no 1º modelo) e com `requirement_warnings` (versões do requirements.txt do modelo x instaladas, aviso no app);
  `live.model_threads` = 2 threads por previsão (RF tinha n_jobs=-2 = 7, LightGBM todas; previsões iguais);
  processo com prioridade "abaixo do normal" (`ncp.live.startup.lower_priority`); performance/shape_performance só
  importados quando a guia pede. A/B nas mesmas condições: início 15,4–15,8 s -> 10,4–10,7 s (o resto é importar
  pandas/mlflow/sklearn/LightGBM). Bronze com índice `ix_<tabela>_datetime` (criado no `bronze.ensure_table`; +25 MB
  no banco): sem ele toda consulta por datetime varria a tabela (BTC: 1,8 s nas features ao vivo, 2,2 s nos 500
  candles do gráfico; com ele, milissegundos). Ciclo de candle fechado: a resolução lê só o trecho desde a previsão
  pendente mais antiga (`LiveFeed.resolve_pending`, `bronze.read_bronze_range`) e o fechamento da sexta é recalculado
  1x por dia; antes a bronze inteira a cada candle custava no BTC ~14 s de CPU e +656 MB a cada 5 min (amostragem do
  app real), agora ~0,7 s no ciclo todo. MLflow é
  opcional: o app usa a cópia local do champion em `data/live_model/` (baixada quando o
  MLflow está ligado; troca de champion vale ao reiniciar o app). Previsões ao vivo vão para
  `predictions_ger40_h1` (uma por candle/versão; nunca retroativas: candle fechado detectado mais de
  `live.max_prediction_delay_candles` (=1) candles depois de fechar fica sem previsão; em horas até 2026-12-10).
  Candle das 21h do Ger40 (2026-12-14, pedido do usuário): o MT5 só o dá por fechado na abertura seguinte, 4–5 h depois, e
  a previsão era pulada toda noite (0 de 37 gravadas). Com `live.close_by_clock = true` em `[live]` (BTC = false explícito,
  porque herda a seção) ela sai às ~22h04 do servidor (18h04 no PC no inverno europeu), com o mercado fechado; aberto o
  pregão, o app ainda prevê com ele durante a 1ª hora. Sexta às 21h: sem previsão (`crosses_weekend`: o próximo candle é da
  semana seguinte, que o alvo não cobre), com o motivo na faixa "agora". Repetido com as 40 noites reais de 2026-10-19 a
  12-11: 32 de 32 de segunda a quinta previstas, 8 sextas sem; ao vivo x treino: diferença até 2,2e-16 (direção) e 0
  (faixas). Véspera de feriado que fecha até o fim da semana (15 desde 2019): a previsão sai e termina "sem resultado". Com o
  app desligado por mais que `data.incremental_candles`, o feed lê do MT5 o trecho que falta (`LiveFeed.fetch_closed`;
  antes ficava um buraco na bronze). Hora atual do servidor =
  relógio do PC em `market.server_timezone`. Front-end em `app/web/` (tema escuro, alta azul /
  baixa vermelho, validado com a skill dataviz); Lightweight Charts 5.2.1 em `app/web/vendor/`.
  UX (branch `ux-app`, 2026-12-11, aprovada pelo usuário: gráfico limpo, fácil de navegar e de decidir): menu lateral
  retrátil (marca Next Candle + guias Gráfico/Desempenho com ícones de contorno branco; recolhido = só os ícones, 56 px x
  184 px aberto; botão "Recolher menu" no pé; lembrado em localStorage `ncp.nav`, aplicado no <head> antes de desenhar;
  telas com até 1100 px: sempre recolhido); em 1366 px com o menu aberto o log abaixo do gráfico rola para o lado
  (precisa de 820 px, tem 726; recolhido cabe). Topo com os botões de ativo no CENTRO e, à direita, "Reiniciar app",
  UM indicador de status ("Ao vivo", "Mercado fechado", "MT5 desconectado",
  "Modelo indisponível"; detalhes, versões e avisos ao clicar) e o relógio. Gráfico SEM volume e sem textos acima ou
  abaixo da área plotada: detalhes do candle numa caixa flutuante sob o cursor (`NCP.crosshairTip` em
  `app/web/common.js`) e as camadas (setas de direção, faixas do formato,
  estrutura) num menu "Camadas" com a legenda (localStorage `ncp.dir`, `ncp.shape`, `ncp.struct`); setas de direção
  sem texto (cor = resultado). Painel à direita (380 px), sem rolar a página (compacto em telas com até 860 px de altura):
  faixa "agora" (próximo fechamento com contagem regressiva; em falha, o motivo, que só aparece ali), UM bloco "Previsão"
  (2026-12-11, pedido do usuário; substituiu os cartões "Próximos candles" e "Direção"): linhas Próximo/+2/+3, colunas
  Direção (seta + chance; contorno = faixa mais confiante, a que ganha seta no gráfico) | Máxima | Mínima (medianas em
  PREÇO, escolha do usuário) | Amplitude (pts); as 3 linhas com o mesmo estilo (pedido do usuário); faixa de 80% e distância até o fechamento
  ao passar o mouse (`data-hint`, `NCP.hoverTips`: caixa fixa na tela, também para os ⓘ); "—" com o motivo onde não há
  saída (não aprovada, semana seguinte, modelo fora) — e, logo abaixo, "Taxa de Acerto (últimas 20 previsões)"
  (2026-12-11, pedido do usuário): mesmas linhas e colunas, "65% (13/20)" = acertos nas últimas
  `HIT_WINDOW` (=20) previsões AO VIVO já apuradas de cada linha, só do ativo aberto, todas as versões do modelo (uma
  por candle); direção = status do servidor (pendentes e sem resultado de fim de semana fora); máxima/mínima/amplitude =
  real dentro da faixa de 80% (`insideBand`, mesma regra da caixa flutuante; só saídas aprovadas e da mesma semana;
  esperado ~80% por construção); calculado na página com as listas de /api/predictions e /api/candle_predictions
  (conferido com um cálculo independente em Python: iguais nos 2 ativos); no rodapé desse bloco, o veredito de cada
  modelo, sempre visível ("Direção: só para acompanhar" quando não há vantagem comprovada ou o acerto da faixa mais
  confiante da referência não cobre o breakeven: `/api/status` -> `model.utility`, `ncp.live.server.utility_of`;
  números no ⓘ). Textos dos ⓘ e das dicas do painel curtos e objetivos (pedido do usuário). Abaixo do gráfico,
  "Últimas 10 Previsões" (log recolhível, SEMPRE fechado ao abrir a página, sem lembrar; legenda mínima ✓ acerto ✗ erro
  ● pendente; substituiu "Últimas 10 Direções Previstas" do painel): 1 linha por
  candle, grupos Próximo/+2/+3 com Direção | Máxima | Mínima | Amplitude (medianas + ✓/✗/●; faixa e real ao passar o
  mouse; clique no candle leva o gráfico até ele). Em 1366x768 com o log aberto o gráfico fica com ~320 px. Explicações viram ⓘ (`data-info`). Instrumento sem modelo: `model.disabled` / `candle_model.disabled`
  escondem as colunas daquele modelo (não é falha). Botão "Reiniciar app" no topo (confirmação só com a pergunta):
  POST /api/restart (só com o cabeçalho `X-NCP-Acao: reiniciar`, que outro site não consegue enviar) ->
  `ncp.live.restart` (processo separado, sem janela) espera o app terminar e roda `start "Next Candle" /min cmd /c
  scripts\open_app.bat --sem-navegador` (janela nova MINIMIZADA, como a do atalho, que também abre minimizado; splash
  sem abrir outra aba); o servidor (`uvicorn.Server`, `app.state.exit_server`) se encerra limpo. A página fica só com o
  fundo escuro e "Reiniciando o app…" com ícone girando no centro (`#restart-overlay`), espera um `pid` novo em
  /api/meta e recarrega (limite de 90 s, o da splash; depois, "O app não voltou"). Janelas do cmd: `start` com um .bat
  direto usa `cmd /K` e a janela ficava aberta depois do app (uma a mais a cada reinício; 2026-12-11) -> `cmd /c` +
  `exit` no fim do open_app.bat. O Windows desta máquina abre o cmd no Windows Terminal; com `/min` a janela nova é a
  do console clássico, minimizada (conferido). Testado com um servidor de testes: o antigo terminou 0,3–0,7 s depois
  do pedido e a página voltou sozinha. Desempenho: nota de cada modelo no
  topo (ver "Guia Desempenho"); nos detalhes, "Modelo em uso" primeiro e Calibração sem legenda (rótulos na margem
  direita). `tests/test_web.py` confere que todo id usado
  pelos scripts existe na página. Página e /static com `Cache-Control: no-cache` e cada arquivo da página com
  `?v=<data do arquivo>` (`ncp.live.server.versioned_page`): antes, depois de uma atualização, o F5 trazia a página nova
  com o app.js velho do cache do navegador (gráfico vazio e "Conectando…"). Erro de script antes de a página terminar de
  iniciar aparece na faixa "agora" ("A página não terminou de carregar", `NCP.ready` em `common.js`) e preferências
  salvas com tipo inesperado voltam ao padrão. `localhost` e `127.0.0.1` têm cache e localStorage separados no navegador.
  Médias no gráfico (2026-12-11, pedido do usuário): seção "Médias" do menu Camadas, EMA20 (cinza, `--ema`) e SMA200
  (laranja `--sma` #ff9810, validado contra alta/baixa/EMA: CVD ΔE 13,6, normal 15,5) pelo fechamento, períodos de
  `features.moving_averages`, LIGADAS por padrão (localStorage `ncp.ma`, chave nova para valer também a quem já tinha
  camadas salvas); valores na caixa flutuante. Vêm em `/api/candles` (`ncp.live.feed.chart_candles`, mesmas fórmulas
  das features `medias`; lê `live.features_lookback` (>= sma) candles antes do trecho): iguais aos da bronze inteira nos
  2 ativos (EMA diferença 0, SMA até 1,5e-11), 57–68 ms. Candle em formação: valor provisório calculado no navegador.
  Antes a EMA vinha de `/api/structure`, que lê e calcula a bronze inteira (BTC ~8 s e +517 MB a cada candle novo;
  Ger40 0,5 s; continua assim para os marcadores de estrutura, desligados por padrão).
- Guia Desempenho (`#desempenho` no app; `ncp.live.performance`, `GET /api/performance`): métricas do
  champion carregado em duas fontes — **fora da amostra** (previsões recalculadas para TODOS os candles
  depois de `treinado_ate`, nunca gravadas) e **ao vivo** (log `predictions_*`). Linha de base
  `performance.baseline` treinada só até `treinado_ate`; diferença com bootstrap por semana; faixas com
  os limiares FIXOS do treino; checagem de skew (ao vivo × recalculada, tolerância
  `performance.skew_tolerance`). Referência (holdout ou retreino) vem do `meta.json` da cópia local,
  renovado sempre que o app sobe com o MLflow ligado. Desde 2026-12-11 as features das previsões reconstruídas saem
  só do trecho desde `performance.window_lookbacks` (=10) x `live.features_lookback` candles antes de `treinado_ate`
  (`oos_data`) e a linha de base é treinada UMA vez por versão (`baseline_data`, só o conjunto base se ela for
  ingênua) e guardada em `<cópia local>/linhas_de_base/` (`cached_baselines`, chave conferida ao ler). BTC: direção
  17,8 s e +2,1 GB -> 0,9 s; formato 32,6 s e +3,6 GB -> 1,2 s (refeitos a cada candle com a guia aberta); 1ª abertura
  por versão 13 s / 23 s (picos ~1,5–1,7 GB). Relatórios iguais aos de antes nos 2 instrumentos (dados cortados em
  2026-12-11 16:00): nenhuma contagem, p-valor, acerto ou veredito mudou; floats até 1,7e-12 relativo (médias móveis
  do pandas acumulam a soma desde o início da leitura; RF em 2 threads soma em outra ordem).
  Nota dos modelos (branch `ux-desempenho`, 2026-12-12, pedido do usuário: tela clara para quem não é cientista de dados;
  regras aprovadas por ele): a guia abre com um cartão por modelo (Direção | "Faixas de preço" = formato do candle), sem
  seletor e sem rolar em 1366x768: nota (Indo bem / Atenção / Indo mal) + o que fazer, 2 perguntas Sim/Não com barras dos
  3 candles contra a referência (barra = modelo, traço = referência) e "Semana a semana" (colunas de cada semana ISOLADA,
  até 12; altura de 150 a 280 px conforme a tela, para não parecerem achatadas). Todo o resto (modelo em uso, métricas,
  calibração, faixas e o filtro reconstruído/ao vivo) fica em "Detalhes técnicos", sempre fechado ao abrir; "Modelo em uso"
  vem primeiro, acima do filtro de candle, e o gráfico "Evolução da diferença" (acumulada) foi removido junto com o campo
  `evolucao` da API (2026-12-12, pedido do usuário). Sem jargão no cartão (`tests/test_web.py` confere). Regras no servidor (`ncp.live.scorecard`, campo `nota` dos
  dois relatórios; textos em `app/web/score.js`): linha "sim"/"não"/"sem certeza" pelo bootstrap por semanas. Direção:
  chute = `performance.baseline` (resposta pela LOG-LOSS, o acerto é só ilustração: 47% x 48% pode ser "não") e spread =
  faixa mais confiante, pelo intervalo dos pontos líquidos (`p_liquido`/`ic95_*_liquido` do `coverage_by_thresholds`;
  antes, comparar só acerto x breakeven dava ✓ no Ger40 em +2 e +3 com intervalo de cerca de −20 a +20 pontos); pior que o
  chute em algum candle = mal; vence e paga nos 3 = bem; o resto = atenção. Faixas: dentro da faixa a até
  `performance.band_tolerance` (=0,05) do ideal e erro menor que o do método simples (`performance.candle_baseline`) na
  MÉDIA das saídas mostradas de cada candle, sem nenhuma saída significativamente pior (critério da média; antes a tela
  exigia as 9 saídas). A nota vale pelo uso com `performance.verdict_min_weeks` (=4) semanas depois do treino; antes disso,
  a dos testes da versão (holdout/retreino, "Bem nos testes"; o acerto geral dos testes só existe nas versões treinadas
  desde 2026-12-12, `acerto_n*` no `evaluate`). Rodapé avisa "Já dá para retreinar" (regra do retrain.bat, em
  `ncp.training.months`). Em 2026-12-12: Ger40 direção v1 = mal, faixas v3 = bem; BTC direção v2 = atenção, faixas v2 = bem
  nos testes. Os números que a API já devolvia não mudaram (conferido no Ger40: zero diferenças).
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
