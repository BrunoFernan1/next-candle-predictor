"""Laço ao vivo: lê o MT5 (somente leitura) numa thread dedicada (FeedLoop) e publica eventos para o app.
Um LiveFeed por instrumento (ativo + tempo gráfico); a thread consulta todos, cada um com a sua configuração
(ncp.config.use_instrument).

A cada `poll_seconds`: publica o candle em formação. Quando um novo candle fecha:
grava na bronze -> resolve previsões pendentes -> calcula features -> prevê -> grava no log.
Com o modelo do formato do candle (etapa 7a), a MESMA linha de features também gera a previsão da máxima,
mínima e amplitude do próximo candle, com log e resolução próprios (ncp.live.candle_predictions); falha
nele não impede a previsão de direção. Grupos opcionais de features desse modelo (ex.: barras, desde 2026-10-26)
entram na mesma linha, calculados a partir das colunas do modelo; só os que usam apenas a bronze H1 do símbolo.
Só prevê candles que fecharam há no máximo `max_prediction_delay_candles` candles (sem retroativas).
Se o app ficou desligado por mais que `data.incremental_candles` candles, lê do MT5 tudo desde o último candle gravado
(a bronze nunca fica com buraco; mesma regra do update_data).
A resolução das previsões pendentes lê da bronze só o trecho que elas usam (`resolve_pending`), e o horário de fechamento
da sexta é recalculado só uma vez por dia: ler a bronze inteira a cada candle custava, no BTCUSD M5, ~10 s de CPU e
+656 MB de memória a cada 5 min (medido em 2026-12-11).
Com `live.close_by_clock` (GOLD D1 e Ger40 H1, 2026-12-14) o candle é dado por fechado pelo relógio, sem esperar o próximo
abrir (`finished_by_clock`): o último do pregão (Ger40: 21h; GOLD: sexta) é previsto ~4 minutos depois de terminar, não na
abertura seguinte. O atraso passa a contar da abertura do próximo pregão, então a pausa da noite, o fim de semana e o feriado
não anulam a previsão. Se o próximo candle só existe na semana seguinte e o alvo não atravessa o fim de semana (Ger40 na
sexta às 21h), não há previsão.
Todas as chamadas ao MT5 acontecem nesta thread (a lib não é thread-safe).
"""
import threading
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Callable
from zoneinfo import ZoneInfo

import MetaTrader5 as mt5
import pandas as pd
import sqlalchemy

from ncp.config import current_instrument, get_settings, use_instrument
from ncp.data import bronze, mt5_source
from ncp.data.quality import timeframe_hours
from ncp.data.sundays import merge_sundays, merges_sundays
from ncp.data.update import closed_candles, needs_full_reload
from ncp.features.build import asset_symbols, build_features, groups_of, needs_m30
from ncp.features.target import TargetSpec, target_spec
from ncp.live import candle_predictions, predictions
from ncp.live.model_loader import LiveCandleModel, LiveModel


@dataclass
class LiveState:
    mt5_ok: bool = False
    mt5_error: str | None = None
    market_open: bool = False
    last_tick: str | None = None
    server_now: str | None = None
    forming: dict | None = None
    last_closed: str | None = None
    latest_prediction: dict | None = None
    prediction_note: str | None = None
    model: dict = field(default_factory=dict)
    latest_candle_prediction: dict | None = None
    candle_note: str | None = None
    candle_model: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def chart_candles(engine, table: str, n: int, ema: int, sma: int, warmup: int) -> list[dict]:
    """Últimos `n` candles fechados para o gráfico, cada um com a EMA e a SMA pelo fechamento (mesmas fórmulas das
    features `medias`, ncp.features.moving_averages; None onde ainda não há histórico). Lê `warmup` (>= sma) candles a
    mais antes do trecho: a SMA fica exata e a EMA igual à calculada sobre a bronze inteira (a diferença do ponto de
    partida encolhe (1 - 2/(ema + 1)) a cada candle). Não lê a bronze inteira (no BTCUSD M5, 858 mil candles)."""
    df = pd.read_sql(f"SELECT * FROM {table} ORDER BY datetime DESC LIMIT :n", engine,
                     params={"n": int(n) + max(int(warmup), int(sma))}).iloc[::-1].reset_index(drop=True)
    close = df["close"]
    averages = pd.DataFrame({"ema": close.ewm(span=ema, adjust=False).mean().where(df.index + 1 >= ema),
                             "sma": close.rolling(sma, min_periods=sma).mean()})
    out = []
    for i in range(max(0, len(df) - int(n)), len(df)):
        c = candle_dict(df.iloc[i])
        for k in ("ema", "sma"):
            v = averages[k].iloc[i]
            c[k] = None if pd.isna(v) else float(v)
        out.append(c)
    return out


def candle_dict(row) -> dict:
    return {"time": pd.Timestamp(row["datetime"]).strftime("%Y-%m-%d %H:%M:%S"),
            "open": float(row["open"]), "high": float(row["high"]), "low": float(row["low"]),
            "close": float(row["close"]), "volume": int(row["tick_volume"])}


def live_feature_rows(engine, table: str, closed_dt: pd.Timestamp, read: int, length: int,
                      groups=(), target: TargetSpec | None = None, aux=()) -> pd.DataFrame | None:
    """Últimas `length` linhas de features (completas e corretas) terminando em closed_dt; `groups`: grupos
    opcionais de features que usam só esta bronze (ex.: barras). `aux`: colunas `aux_*` do alvo que o modelo lê (GOLD:
    amplitudes médias de 1, 5 e 20 dias), calculadas pelo mesmo `TargetSpec.compute` do treino.

    O histórico lido começa SEMPRE no início de um dia: os acumulados "desde o início da sessão"
    ficariam errados (sem virar NaN) se a leitura começasse no meio de um dia.
    """
    tail = pd.read_sql(f"SELECT * FROM {table} WHERE datetime <= :dt ORDER BY datetime DESC LIMIT :n",
                       engine, params={"dt": closed_dt.strftime("%Y-%m-%d %H:%M:%S"), "n": int(read)})
    tail["datetime"] = pd.to_datetime(tail["datetime"])
    tail = tail.sort_values("datetime").reset_index(drop=True)
    day = tail["datetime"].dt.normalize()
    if day.nunique() > 1:
        tail = tail[day > day.iloc[0]].reset_index(drop=True)   # descarta o 1º dia (parcial)
    feats = build_features(tail, groups)
    if aux:
        feats = pd.concat([feats, target.compute(tail)[list(aux)]], axis=1)
    rows = feats[feats["complete"]].tail(length)
    if len(rows) < length or rows["datetime"].iloc[-1] != closed_dt:
        return None
    return rows


def server_now(tz: str) -> pd.Timestamp:
    """Hora atual no relógio do servidor MT5 (sem fuso explícito, como os candles)."""
    return pd.Timestamp(datetime.now(ZoneInfo(tz)).replace(tzinfo=None))


class LiveFeed:
    def __init__(self, model: LiveModel | None, publish: Callable[[dict], None],
                 engine: sqlalchemy.Engine | None = None, now_fn: Callable[[], pd.Timestamp] | None = None,
                 candle_model: LiveCandleModel | None = None):
        s = get_settings()
        self.symbol, self.timeframe = s["market"]["symbol"], s["market"]["timeframe"]
        self.horizons = s["target"]["horizons"]
        self.live = s["live"]
        self.incremental = s["data"]["incremental_candles"]
        self.model = model
        self.publish = publish
        self.engine = engine or bronze.get_engine()
        self.now_fn = now_fn or (lambda: server_now(s["market"]["server_timezone"]))
        self.bronze_table = bronze.bronze_table(self.symbol, self.timeframe)
        self.pred_table = predictions.predictions_table(self.symbol, self.timeframe)
        bronze.ensure_table(self.engine, self.bronze_table)
        predictions.ensure_table(self.engine, self.pred_table, self.horizons)
        self.candle_model = candle_model
        self.candle_target, self.aux = None, []
        if candle_model is not None:
            self.candle_target = target_spec(candle_model.target)
            self.aux = [c for c in candle_model.feature_columns if c.startswith("aux_")]
            self.candle_table = candle_predictions.candle_table(self.symbol, self.timeframe, candle_model.target)
            candle_predictions.ensure_table(self.engine, self.candle_table, candle_model.outputs, candle_model.quantiles)
        groups = groups_of(candle_model.feature_columns) if candle_model is not None else []
        self.unsupported_groups = [g for g in groups if needs_m30([g]) or asset_symbols([g])]
        self.groups = [g for g in groups if g not in self.unsupported_groups]
        self.candle_duration = pd.Timedelta(hours=timeframe_hours(self.timeframe))
        self.friday_close = candle_predictions.friday_close_of_table(self.engine, self.bronze_table,
                                                                     self.candle_duration)
        self.friday_day = None     # dia do último cálculo do fechamento da sexta (recalculado 1x por dia)
        self.close_by_clock = bool(self.live.get("close_by_clock", False))
        self._still = None         # (valores do candle em formação, desde quando não mudam)
        self.instrument = current_instrument()
        self.state = LiveState()

    def _set_mt5_error(self, msg: str) -> None:
        changed = self.state.mt5_ok or self.state.mt5_error != msg
        self.state.mt5_ok, self.state.mt5_error, self.state.market_open = False, msg, False
        if changed:
            self.publish({"type": "status", "status": self.state.to_dict()})

    # ------------------------------------------------------------ um ciclo
    def poll(self) -> None:
        recent = mt5_source.fetch_recent_candles(self.symbol, self.timeframe, 3)
        if merges_sundays(self.timeframe):      # domingo em formação = começo do candle de segunda
            recent = merge_sundays(recent, forming=True)
        tick = mt5_source.last_tick_time(self.symbol)
        now = self.now_fn()

        was = (self.state.mt5_ok, self.state.market_open)
        self.state.mt5_ok, self.state.mt5_error = True, None
        self.state.server_now = now.strftime("%Y-%m-%d %H:%M:%S")
        self.state.last_tick = tick.strftime("%Y-%m-%d %H:%M:%S") if tick is not None else None
        self.state.market_open = tick is not None and (now - tick).total_seconds() < self.live["stale_tick_seconds"]

        self.state.forming = candle_dict(recent.iloc[-1])
        self.publish({"type": "candle", "candle": self.state.forming})

        last_closed, opened, final = pd.Timestamp(recent.iloc[-2]["datetime"]), pd.Timestamp(recent.iloc[-1]["datetime"]), None
        if self.close_by_clock and self.finished_by_clock(recent.iloc[-1], now):
            last_closed, opened, final = opened, None, recent.tail(1)
        if self.state.last_closed is None or last_closed > pd.Timestamp(self.state.last_closed):
            self.on_new_closed(last_closed, now, opened, final)
        if was != (self.state.mt5_ok, self.state.market_open):
            self.publish({"type": "status", "status": self.state.to_dict()})

    def finished_by_clock(self, candle: pd.Series, now: pd.Timestamp) -> bool:
        """O último candle do MT5 já terminou, mesmo sem o próximo ter aberto? O horário dele acabou e, há pelo menos
        `stale_tick_seconds`, o terminal está conectado e os valores não mudam (um terminal que acabou de reconectar ainda
        pode estar mostrando o candle pela metade)."""
        wait = pd.Timedelta(seconds=self.live["stale_tick_seconds"])
        if now < pd.Timestamp(candle["datetime"]) + self.candle_duration + wait or not mt5_source.terminal_connected():
            self._still = None
            return False
        values = tuple(candle[["datetime", "open", "high", "low", "close", "tick_volume"]])
        if self._still is None or self._still[0] != values:
            self._still = (values, now)
        return now - self._still[1] >= wait

    def candle_name(self, dt: pd.Timestamp) -> str:
        return f"{dt:%d/%m}" if self.candle_duration >= pd.Timedelta(days=1) else f"{dt:%d/%m %H:%M}"

    def fetch_closed(self) -> pd.DataFrame:
        """Os últimos `incremental` candles fechados ou, se o candle mais antigo deles for mais novo que o último gravado
        (app desligado por mais tempo que isso), todos desde o último gravado."""
        closed = closed_candles(self.symbol, self.timeframe, self.incremental)
        stored_last = bronze.last_datetime(self.engine, self.bronze_table)
        if closed.empty or not needs_full_reload(closed["datetime"].min(), stored_last):
            return closed
        missing = int((pd.Timestamp(closed["datetime"].max()) - stored_last) / self.candle_duration) + 1
        print(f"{self.bronze_table}: buraco depois de {stored_last}; lendo {missing} candles do MT5.")
        return closed_candles(self.symbol, self.timeframe, min(missing, mt5_source.max_closed_candles()))

    def on_new_closed(self, closed_dt: pd.Timestamp, now: pd.Timestamp, opened: pd.Timestamp | None = None,
                      final: pd.DataFrame | None = None) -> None:
        """`opened`: abertura do candle em formação; `final`: candle fechado pelo relógio (o MT5 ainda o dá como em
        formação, então ele não vem em `fetch_closed`)."""
        closed = self.fetch_closed()
        if final is not None:
            closed = pd.concat([closed, final], ignore_index=True)
        bronze.upsert(self.engine, self.bronze_table, closed, self.symbol, self.timeframe)
        self.state.last_closed = closed_dt.strftime("%Y-%m-%d %H:%M:%S")
        self.publish({"type": "closed", "candles": [candle_dict(r) for _, r in closed.tail(3).iterrows()]})

        if self.friday_day != closed_dt.normalize():    # depende da base inteira: muda (quase) nunca
            self.friday_close = candle_predictions.friday_close_of_table(self.engine, self.bronze_table,
                                                                         self.candle_duration)
            self.friday_day = closed_dt.normalize()
        self.resolve_pending()

        self.state.prediction_note = self.state.candle_note = None
        end = closed_dt + self.candle_duration
        if self.close_by_clock:         # o atraso só corre com o próximo pregão aberto
            end = now if opened is None else max(end, opened)
        delay = (now - end) / self.candle_duration     # em candles
        next_week = lambda dt: candle_predictions.crosses_weekend(dt, 1, self.friday_close)
        if self.model is None and self.candle_model is None:
            self.state.prediction_note = "Modelo indisponível: sem previsão."
        elif (self.close_by_clock and opened is not None and now >= opened + self.candle_duration
              and not next_week(opened)):
            self.state.prediction_note = (f"O candle de {self.candle_name(opened)} terminou: a previsão sai em cerca de "
                                          f"{self.live['stale_tick_seconds'] // 60} minutos, com o MT5 conectado à corretora.")
        elif delay > self.live["max_prediction_delay_candles"]:
            self.state.prediction_note = (f"Último candle fechado ({self.candle_name(closed_dt)}) é antigo: "
                                          "sem previsão nova (mercado fechado ou app iniciado depois).")
        elif next_week(closed_dt):
            self.state.prediction_note = "O próximo candle é na semana seguinte: sem previsão até a reabertura."
        else:
            self.predict(closed_dt)
        self.publish({"type": "status", "status": self.state.to_dict()})

    def resolve_pending(self) -> None:
        """Resolve as previsões pendentes com a bronze desde a pendente mais antiga (mais `reference_window` candles antes,
        para a referência de amplitude do alvo do formato do candle); os alvos só olham para a frente a partir daí."""
        starts = {"direcao": predictions.oldest_pending(self.engine, self.pred_table, self.horizons)}
        if self.candle_model is not None:
            starts["formato"] = candle_predictions.oldest_pending(self.engine, self.candle_table,
                                                                  self.candle_target.outputs)
        if all(v is None for v in starts.values()):
            return
        before = (self.candle_target.reference_window or 0) if self.candle_model is not None else 0
        history = bronze.read_bronze_range(self.engine, self.bronze_table,
                                           start=min(v for v in starts.values() if v is not None), before=before)
        if starts["direcao"] is not None and predictions.resolve(self.engine, self.pred_table, history, self.horizons):
            self.publish({"type": "predictions_updated"})
        if starts.get("formato") is not None and candle_predictions.resolve(self.engine, self.candle_table, history,
                                                                            self.candle_target):
            self.publish({"type": "candle_predictions_updated"})

    def predict(self, closed_dt: pd.Timestamp) -> None:
        length = max(m.sequence_length for m in (self.model, self.candle_model) if m is not None)
        rows = live_feature_rows(self.engine, self.bronze_table, closed_dt,
                                 self.live["features_lookback"] + length, length, self.groups, self.candle_target,
                                 self.aux)
        if rows is None:
            self.state.prediction_note = f"Features incompletas para {self.candle_name(closed_dt)}: sem previsão."
            return
        close = float(pd.read_sql(f"SELECT close FROM {self.bronze_table} WHERE datetime = :dt", self.engine,
                                  params={"dt": closed_dt.strftime("%Y-%m-%d %H:%M:%S")})["close"].iloc[0])
        if self.model is not None:
            self.predict_direction(rows, closed_dt, close)
        if self.candle_model is not None:
            self.predict_candle(rows.tail(1), closed_dt, close)

    def predict_candle(self, rows: pd.DataFrame, closed_dt: pd.Timestamp, close: float) -> None:
        m = self.candle_model
        if self.unsupported_groups:
            self.state.candle_note = (f"O modelo do formato do candle usa grupos de features sem cálculo ao vivo "
                                      f"({', '.join(self.unsupported_groups)}): sem previsão do formato.")
            return
        try:
            values = m.predict(rows)
        except Exception as e:
            traceback.print_exc()
            self.state.candle_note = f"Falha na previsão do formato do candle: {e}"
            return
        candle_predictions.insert_prediction(self.engine, self.candle_table, closed_dt, m.version, close, values,
                                             m.quantiles)
        self.state.latest_candle_prediction = candle_predictions.payload(
            closed_dt.strftime("%Y-%m-%d %H:%M:%S"), m.version, close, values, m.quantiles, self.state.server_now,
            approved=m.approved_outputs, friday=self.friday_close)
        self.publish({"type": "candle_prediction", "prediction": self.state.latest_candle_prediction})

    def predict_direction(self, rows: pd.DataFrame, closed_dt: pd.Timestamp, close: float) -> None:
        probs = self.model.predict(rows)
        bands = {n: self.model.band(n, p) for n, p in probs.items()}
        predictions.insert_prediction(self.engine, self.pred_table, closed_dt, self.model.version, close, probs, bands)
        self.state.latest_prediction = {
            "candle_datetime": closed_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "created_at": self.state.server_now, "model_version": self.model.version,
            "horizons": [{"n": n, "prob_up": probs[n], "band": bands[n]} for n in sorted(probs)],
        }
        self.publish({"type": "prediction", "prediction": self.state.latest_prediction})


class FeedLoop:
    """Thread única do MT5 (a lib não é thread-safe): a cada `poll_seconds`, um ciclo de cada instrumento."""

    def __init__(self, feeds: list[LiveFeed]):
        self.feeds = feeds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._initialized = False

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="mt5-feed", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.cycle()
            self._stop.wait(get_settings()["live"]["poll_seconds"])
        mt5.shutdown()

    def cycle(self) -> None:
        """Um ciclo de cada instrumento; com erro (em qualquer um), o MT5 é reiniciado no ciclo seguinte."""
        try:
            if not self._initialized:
                if not mt5.initialize():
                    raise RuntimeError(f"MT5 não inicializou (terminal aberto?): {mt5.last_error()}")
                self._initialized = True
        except Exception as e:
            for feed in self.feeds:
                with use_instrument(feed.instrument):
                    feed._set_mt5_error(str(e))
            traceback.print_exc()
            return
        failed = False
        for feed in self.feeds:
            with use_instrument(feed.instrument):
                try:
                    feed.poll()
                except Exception as e:
                    failed = True
                    feed._set_mt5_error(str(e))
                    traceback.print_exc()
        if failed:
            self._initialized = False
            mt5.shutdown()
