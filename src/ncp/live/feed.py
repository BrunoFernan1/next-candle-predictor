"""Laço ao vivo: lê o MT5 (somente leitura) numa thread dedicada e publica eventos para o app.

A cada `poll_seconds`: publica o candle em formação. Quando um novo candle fecha:
grava na bronze -> resolve previsões pendentes -> calcula features -> prevê -> grava no log.
Só prevê candles que fecharam há no máximo `max_prediction_delay_hours` (sem retroativas).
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

from ncp.config import get_settings
from ncp.data import bronze, mt5_source
from ncp.features.build import build_features
from ncp.live import predictions
from ncp.live.model_loader import LiveModel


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

    def to_dict(self) -> dict:
        return asdict(self)


def candle_dict(row) -> dict:
    return {"time": pd.Timestamp(row["datetime"]).strftime("%Y-%m-%d %H:%M:%S"),
            "open": float(row["open"]), "high": float(row["high"]), "low": float(row["low"]),
            "close": float(row["close"]), "volume": int(row["tick_volume"])}


def server_now(tz: str) -> pd.Timestamp:
    """Hora atual no relógio do servidor MT5 (sem fuso explícito, como os candles)."""
    return pd.Timestamp(datetime.now(ZoneInfo(tz)).replace(tzinfo=None))


class LiveFeed:
    def __init__(self, model: LiveModel | None, publish: Callable[[dict], None],
                 engine: sqlalchemy.Engine | None = None, now_fn: Callable[[], pd.Timestamp] | None = None):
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
        self.state = LiveState()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._initialized = False

    # ------------------------------------------------------------ ciclo de vida
    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="mt5-feed", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                if not self._initialized:
                    if not mt5.initialize():
                        raise RuntimeError(f"MT5 não inicializou (terminal aberto?): {mt5.last_error()}")
                    self._initialized = True
                self.poll()
            except Exception as e:
                self._initialized = False
                mt5.shutdown()
                self._set_mt5_error(str(e))
                traceback.print_exc()
            self._stop.wait(self.live["poll_seconds"])
        mt5.shutdown()

    def _set_mt5_error(self, msg: str) -> None:
        changed = self.state.mt5_ok or self.state.mt5_error != msg
        self.state.mt5_ok, self.state.mt5_error, self.state.market_open = False, msg, False
        if changed:
            self.publish({"type": "status", "status": self.state.to_dict()})

    # ------------------------------------------------------------ um ciclo
    def poll(self) -> None:
        recent = mt5_source.fetch_recent_candles(self.symbol, self.timeframe, 3)
        tick = mt5_source.last_tick_time(self.symbol)
        now = self.now_fn()

        was = (self.state.mt5_ok, self.state.market_open)
        self.state.mt5_ok, self.state.mt5_error = True, None
        self.state.server_now = now.strftime("%Y-%m-%d %H:%M:%S")
        self.state.last_tick = tick.strftime("%Y-%m-%d %H:%M:%S") if tick is not None else None
        self.state.market_open = tick is not None and (now - tick).total_seconds() < self.live["stale_tick_seconds"]

        self.state.forming = candle_dict(recent.iloc[-1])
        self.publish({"type": "candle", "candle": self.state.forming})

        last_closed = pd.Timestamp(recent.iloc[-2]["datetime"])
        if self.state.last_closed is None or last_closed > pd.Timestamp(self.state.last_closed):
            self.on_new_closed(last_closed, now)
        if was != (self.state.mt5_ok, self.state.market_open):
            self.publish({"type": "status", "status": self.state.to_dict()})

    def on_new_closed(self, closed_dt: pd.Timestamp, now: pd.Timestamp) -> None:
        closed = mt5_source.fetch_closed_candles(self.symbol, self.timeframe, self.incremental)
        bronze.upsert(self.engine, self.bronze_table, closed, self.symbol, self.timeframe)
        self.state.last_closed = closed_dt.strftime("%Y-%m-%d %H:%M:%S")
        self.publish({"type": "closed", "candles": [candle_dict(r) for _, r in closed.tail(3).iterrows()]})

        if predictions.resolve(self.engine, self.pred_table, bronze.read_bronze(self.engine, self.bronze_table),
                               self.horizons):
            self.publish({"type": "predictions_updated"})

        self.state.prediction_note = None
        delay_h = (now - (closed_dt + pd.Timedelta(hours=1))).total_seconds() / 3600
        if self.model is None:
            self.state.prediction_note = "Modelo indisponível: sem previsão."
        elif delay_h > self.live["max_prediction_delay_hours"]:
            self.state.prediction_note = (f"Último candle fechado ({closed_dt:%d/%m %H:%M}) é antigo: "
                                          "sem previsão nova (mercado fechado ou app iniciado depois).")
        else:
            self.predict(closed_dt)
        self.publish({"type": "status", "status": self.state.to_dict()})

    def predict(self, closed_dt: pd.Timestamp) -> None:
        tail = pd.read_sql(
            f"SELECT * FROM {self.bronze_table} WHERE datetime <= :dt ORDER BY datetime DESC LIMIT :n",
            self.engine, params={"dt": closed_dt.strftime("%Y-%m-%d %H:%M:%S"), "n": self.live["features_lookback"]},
        )
        tail["datetime"] = pd.to_datetime(tail["datetime"])
        feats = build_features(tail)
        row = feats.iloc[[-1]]
        if row["datetime"].iloc[0] != closed_dt or not bool(row["complete"].iloc[0]):
            self.state.prediction_note = f"Features incompletas para {closed_dt:%d/%m %H:%M}: sem previsão."
            return

        probs = self.model.predict(row)
        bands = {n: self.model.band(n, p) for n, p in probs.items()}
        close = float(tail.loc[tail["datetime"] == closed_dt, "close"].iloc[0])
        predictions.insert_prediction(self.engine, self.pred_table, closed_dt, self.model.version, close, probs, bands)
        self.state.latest_prediction = {
            "candle_datetime": closed_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "created_at": self.state.server_now, "model_version": self.model.version,
            "horizons": [{"n": n, "prob_up": probs[n], "band": bands[n]} for n in sorted(probs)],
        }
        self.publish({"type": "prediction", "prediction": self.state.latest_prediction})
