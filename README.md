# Next Candle

**Previsão dos próximos candles do Ger40 (H1), do BTCUSD (M5) e do GOLD (diário), ao vivo, num gráfico de candlesticks.**

Para os próximos 3 candles, o Next Candle mostra a direção provável (chance de alta ou de baixa), a máxima, a mínima e a amplitude,
as três com uma faixa onde devem cair 8 em cada 10 candles. Usa o MetaTrader 5 **somente para leitura**: a decisão de operar é
sempre sua, manualmente no MT5.

![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![Windows](https://img.shields.io/badge/plataforma-Windows-0078D6?logo=windows&logoColor=white)
![MetaTrader 5](https://img.shields.io/badge/MetaTrader%205-somente%20leitura-4B8BBE)
![MLflow](https://img.shields.io/badge/MLflow-registro%20de%20modelos-0194E2?logo=mlflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-app%20ao%20vivo-009688?logo=fastapi&logoColor=white)
[![Licença MIT](https://img.shields.io/badge/licen%C3%A7a-MIT-green)](LICENSE)

![Guia Gráfico do Next Candle: candles do Ger40 H1 com as médias, as faixas previstas, o bloco Previsão e a taxa de acerto](docs/images/app-grafico.png)

> [!WARNING]
> Projeto pessoal de estudo, **não é recomendação de investimento**. Os resultados abaixo mostram que a direção prevista
> não cobre o custo do spread: no app ela aparece como "só para acompanhar".

## Sumário

- [O que ele faz](#o-que-ele-faz)
- [Resultados](#resultados)
- [Como funciona](#como-funciona)
- [Metodologia de validação](#metodologia-de-validação)
- [Requisitos](#requisitos)
- [Instalação](#instalação)
- [Uso](#uso)
- [Configuração](#configuração)
- [Estrutura do projeto](#estrutura-do-projeto)
- [Testes](#testes)
- [Segurança](#segurança)
- [Créditos](#créditos)
- [Licença](#licença)

## O que ele faz

- **Previsão a cada candle fechado**, para os próximos 3 candles (Próximo, +2 e +3):
  - **Direção:** chance de o fechamento ficar acima (▲) ou abaixo (▼) do fechamento atual.
  - **Formato do candle:** máxima, mínima e amplitude mais prováveis (mediana), com a faixa de 80% (quantis 10% e 90%,
    calibrada com as previsões fora da amostra dos meses anteriores).
- **Gráfico ao vivo** (TradingView Lightweight Charts via WebSocket, atualizado a cada 5 s) com:
  - faixas previstas desenhadas na posição dos próximos candles e das previsões anteriores;
  - setas nas previsões de direção mais confiantes (cor = acerto ou erro);
  - EMA20 e SMA200;
  - marcadores de estrutura de price action (opcionais).
- **Taxa de acerto** das últimas 20 previsões ao vivo de cada horizonte e um **log** das últimas 10 previsões com o resultado.
- **Guia Desempenho:** diz em linguagem simples se cada modelo está indo bem, com o que fazer com isso. Cada modelo responde
  a duas perguntas contra uma referência (direção: acerta mais que um chute? paga o spread? faixas de preço: o preço fica
  dentro da faixa de 80%? erra menos que um método simples?) e mostra a evolução semana a semana. As métricas técnicas
  (log-loss, pinball, intervalos por bootstrap, calibração, acerto x breakeven) ficam em "Detalhes técnicos".
- **Vários instrumentos** no mesmo app (ativo + tempo gráfico), cada um com os seus modelos.
- **Em falha** (MT5 desconectado, modelo indisponível), o app avisa e **não mostra previsão**.

![Guia Desempenho: nota dos modelos do Ger40, direção indo mal e faixas de preço indo bem, contra referências simples](docs/images/app-desempenho.png)

## Resultados

Validação sem olhar o futuro: walk-forward mensal e um **holdout fixo de 2026-04-01 a 2026-10-16** (no GOLD, que só tem um
candle por dia, de 2024-10-01 a 2026-10-16), usado uma única vez por modelo (detalhes em [Metodologia](#metodologia-de-validação)). Números das runs registradas no MLflow.

| Instrumento | Modelo | Resultado no holdout |
|---|---|---|
| Ger40 H1 | Formato do candle (`ger40_h1_candle`, LightGBM de quantis) | Venceu as 4 linhas de base nas 9 saídas (máxima, mínima e amplitude de t+1..t+3). Pinball média 0,04842 x 0,04933 do mesmo modelo sem o grupo de features `barras` (−1,8%, p = 0). Faixa de 80% com 80,6% dos valores dentro. |
| BTCUSD M5 | Formato do candle (`btcusd_m5_candle`) | Venceu as 4 linhas de base nas 9 saídas. Pinball média 0,02510 x 0,02602 da melhor linha de base. Faixa de 80% com 80,7–81,8% dentro. |
| Ger40 H1 | Direção (`ger40_h1_direction`, RandomForest) | Sem vantagem comprovada sobre as linhas de base. Nas 10% previsões mais confiantes, acerto de 46,9–50,9% x breakeven de 50,8–51,6%. |
| BTCUSD M5 | Direção (`btcusd_m5_direction`, RandomForest) | Venceu as linhas de base em log-loss (0,69218 x 0,69294), mas sem utilidade prática. Nas 10% mais confiantes, acerto de 53,1–56,2% x breakeven de 71–85% por causa do spread. |
| GOLD D1 | Formato do candle (`gold_d1_candle`, regressão quantílica linear sobre as amplitudes médias de 1, 5 e 20 dias) | Venceu as 3 linhas de base na média das 9 saídas: pinball média 0,33690 x 0,34709 da melhor (−2,9%, p = 0,015); 6 das 9 saídas com significância sozinhas. Faixa de 80% com 77,1% dentro. |
| GOLD D1 | Direção (`gold_d1_direction`, persistência) | Nenhum modelo treinado venceu as regras simples. A regra em uso sempre prevê alta: acerto de 54,4–55,5%, o mesmo que apostar sempre em alta, sem lucro comprovado depois do spread e do swap. No app ela não ganha setas no gráfico. |

Conclusão: o **formato do candle** tem vantagem comprovada nos três ativos. A **direção** fica no app só para acompanhar.

## Como funciona

```mermaid
flowchart LR
    MT5[("MetaTrader 5<br/>somente leitura")] -->|candles fechados| BR[("SQLite<br/>tabelas bronze")]
    BR --> FE["Features<br/>(um módulo para treino e ao vivo)"]
    FE --> TR["Treino<br/>walk-forward + holdout"]
    TR -->|challenger / champion| ML[("MLflow<br/>registro de modelos")]
    ML -->|cópia local do champion| APP["App ao vivo<br/>FastAPI + WebSocket"]
    FE --> APP
    MT5 -->|polling de 5 s| APP
    APP --> UI["Navegador<br/>Lightweight Charts"]
```

- **Dados:** os candles fechados vão do MT5 para tabelas *bronze* no SQLite, com relatório de qualidade (buracos,
  duplicados, OHLC inconsistente).
- **Features:** um único módulo (`ncp.features`) é usado pelo treino e pelo app. Assim, a mesma linha de features sai nos
  dois lugares, e a diferença ao vivo x treino é conferida pela guia Desempenho.
- **Modelos:** linhas de base ingênuas, RandomForest e LightGBM (e uma rede LSTM/GRU testada na Fase 5). Os vencedores
  vão para o registro do MLflow como `challenger` e só viram `champion` por promoção manual.
- **App:** carrega o champion (ou a cópia local em `data/live_model/`, se o MLflow estiver desligado) e prevê só com
  candle **fechado**. As previsões ficam gravadas no SQLite e são conferidas quando os candles previstos fecham.

## Metodologia de validação

- **Proibido split aleatório:** walk-forward com passo mensal e purga de candles entre treino e teste.
- **Holdout fixo** (2026-04-01 a 2026-10-16), intocado até a avaliação final. Os dados depois dele servem para a avaliação
  ao vivo.
- **Peso no recente:** decaimento exponencial (meia-vida de 6 meses a 4 anos, ou sem peso) comparado com janela deslizante.
- **Métricas:** log-loss para a direção, pinball para os quantis do formato do candle; apoio com AUC, Brier e calibração.
- **Promoção:** o modelo precisa vencer **todas** as linhas de base, com significância (bootstrap por blocos), no
  walk-forward e no holdout. Não há metas absolutas fixas.
- **Utilidade:** acerto e pontos líquidos de spread nas 10/20/30% previsões mais confiantes, contra o breakeven
  calculado dos próprios dados.
- **Laboratório:** grupos de features (price action no estilo de Al Brooks, médias, perfil diário, outros ativos) e alvos
  alternativos passam por um funil: laboratório → walk-forward completo → holdout → ao vivo.

## Requisitos

- **Windows** 10 ou 11: a biblioteca `MetaTrader5` só funciona no Windows.
- **Terminal MetaTrader 5** aberto e conectado, com os símbolos `Ger40`, `BTCUSD`, `GOLD` e `Usa500`. Para carregar o histórico longo do M5,
  ajuste "Máx. barras no gráfico" e reinicie o MT5.
- **Python 3.13**.
- Só CPU: o PyTorch é instalado na versão para CPU.

## Instalação

```bat
git clone https://github.com/BrunoFernan1/next-candle-predictor.git
cd next-candle-predictor

py -3.13 -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt
venv\Scripts\python.exe -m pip install -e .

copy .env.example .env
```

O `.env` guarda o endereço do MLflow (`MLFLOW_TRACKING_URI=http://127.0.0.1:5000`) e fica fora do git.

## Uso

Todos os scripts ficam em `scripts\` e aceitam `--instrumento <nome>` (sem a opção = Ger40 H1). Exemplo:
`scripts\update_data.bat --instrumento btcusd_m5` (o mesmo vale para `gold_d1`, o GOLD diário, e
`usa500_m30`, o Usa500 de 30 minutos).

### 1. Dados

```bat
scripts\update_data.bat --full     :: primeira carga (MT5 aberto)
scripts\update_data.bat            :: atualização incremental
```

### 2. MLflow (registro e histórico de experimentos)

```bat
scripts\start_mlflow.bat           :: UI em http://127.0.0.1:5000 (Ctrl+C para parar)
```

### 3. Treino, validação e registro

| Script | O que faz |
|---|---|
| `train_baselines.bat --stage walk-forward` | Walk-forward das linhas de base da direção (retomável) |
| `train_baselines.bat --stage holdout` | Holdout (uma vez); registra o vencedor como `challenger` |
| `train_dl.bat --stage select\|walk-forward\|holdout` | Rede LSTM/GRU multi-saída (Fase 5) |
| `lab.bat --experimentos <grupos>` / `lab.bat --alvo <alvo>` | Laboratório de grupos de features e de alvos alternativos |
| `holdout_alvo.bat --alvo <alvo> [--grupos <grupos>]` | Holdout de um alvo (uma vez por alvo e grupos) |
| `registrar_alvo.bat --alvo <alvo> [--grupos <grupos>] [--criterio-media]` | Registra o formato do candle aprovado no holdout (`--criterio-media`: aprovado pela média das saídas) |
| `promote_model.bat <versão> [--alvo <alvo>]` | Promove a versão a `champion` (a anterior vira `ex_champion`) |
| `retrain.bat [--force] [--sem-atualizar]` | Retreino mensal dos dois modelos do champion; gera `challenger` |
| `cleanup_models.bat [--apply]` | Limpeza dos arquivos de modelos antigos (simula sem `--apply`) |
| `build_features.bat` | Gera a tabela de features para inspeção |

A promoção é sempre manual e passa a valer quando o app reinicia.

### 4. App ao vivo

```bat
scripts\open_app.bat               :: splash com o carregamento e abre o navegador
scripts\start_app.bat              :: só o servidor
```

O app abre em **http://localhost:8000** e só escuta nesta máquina. O MLflow é opcional para o app. O botão "Reiniciar app"
no topo recarrega o código, a configuração e os modelos sem fechar o navegador.

## Configuração

- **`config/settings.toml`:** todos os parâmetros (horizontes, datas da validação, grade de pesos, modelos, app). O código
  lê daqui via `ncp.config.get_settings()`; não há números fixos no código.
- **Instrumentos:** as seções do arquivo são as do instrumento padrão (`ger40_h1`). Cada outro instrumento tem
  `[instruments.<nome>]` só com o que muda, e experimentos e modelos registrados próprios.
- **`.env`:** segredos e URIs (modelo em `.env.example`).

## Estrutura do projeto

```text
next-candle-predictor/
├── app/web/              # front-end do app (HTML, CSS, JS; Lightweight Charts em vendor/)
├── config/settings.toml  # configuração central
├── docs/images/          # capturas usadas neste README
├── infra/mlflow/         # banco e artefatos do MLflow (fora do git)
├── data/                 # SQLite e caches (fora do git)
├── scripts/              # atalhos .bat de cada etapa
├── src/ncp/
│   ├── data/             # leitura do MT5, tabelas bronze, qualidade
│   ├── features/         # features (candles, janelas, diário, médias, Brooks, outros ativos) e alvos
│   ├── training/         # splits, pesos, modelos, métricas, laboratório, holdout, registro e retreino
│   └── live/             # app: servidor, feed do MT5, previsões, desempenho, splash e reinício
└── tests/                # pytest
```

## Testes

```bat
venv\Scripts\python.exe -m pytest
```

## Segurança

> [!IMPORTANT]
> O app **nunca envia ordens**. Do MetaTrader 5 ele usa só funções de leitura (`initialize`, `terminal_info`,
> `symbol_select`, `symbol_info`, `symbol_info_tick`, `symbols_get` e `copy_rates_*`). `order_send`, `order_check` e
> qualquer outra função de negociação estão fora do projeto.

- O servidor web escuta só em `127.0.0.1`. O botão de reinício exige um cabeçalho que só a página do app envia.
- Dados, modelos e o `.env` ficam na máquina, fora do git.

## Créditos

- [TradingView Lightweight Charts](https://github.com/tradingview/lightweight-charts): gráficos (licença em
  `app/web/vendor/LICENSE-lightweight-charts.txt`).
- [MLflow](https://mlflow.org/), [scikit-learn](https://scikit-learn.org/), [LightGBM](https://lightgbm.readthedocs.io/),
  [PyTorch](https://pytorch.org/), [FastAPI](https://fastapi.tiangolo.com/) e
  [MetaTrader5 para Python](https://www.mql5.com/en/docs/python_metatrader5).

## Licença

Distribuído sob a licença MIT. Veja [LICENSE](LICENSE).
