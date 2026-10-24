"""App ao vivo: FastAPI + WebSocket. Rode com scripts\\start_app.bat (http://localhost:8000)."""
import asyncio
import math
import os
import threading
from contextlib import asynccontextmanager

import pandas as pd
import sqlalchemy
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ncp.config import PROJECT_ROOT, get_settings
from ncp.data import bronze
from ncp.live import candle_predictions, performance, predictions, shape_performance, structure
from ncp.live.feed import LiveFeed, candle_dict
from ncp.live.model_loader import LiveCandleModel, LiveModel, load_candle_model, load_champion, mlflow_available

WEB_DIR = PROJECT_ROOT / "app" / "web"


class Hub:
    """Repassa eventos da thread do MT5 para todos os navegadores conectados."""

    def __init__(self):
        self.clients: set[WebSocket] = set()
        self.queue: asyncio.Queue = asyncio.Queue()

    async def pump(self) -> None:
        while True:
            msg = await self.queue.get()
            for ws in list(self.clients):
                try:
                    await ws.send_json(msg)
                except Exception:
                    self.clients.discard(ws)


def _clean(v):
    return None if isinstance(v, float) and math.isnan(v) else v


def model_info(model: LiveModel | None, error: str | None) -> dict:
    if model is None:
        return {"ok": False, "error": error}
    return {"ok": True, "version": model.version, "source": model.source, "proven_edge": model.proven_edge,
            "trained_until": model.trained_until, "warnings": model.warnings}


def candle_model_info(model: LiveCandleModel | None, error: str | None) -> dict:
    if model is None:
        return {"ok": False, "error": error}
    return {"ok": True, "version": model.version, "source": model.source, "proven_edge": model.proven_edge,
            "trained_until": model.trained_until, "target": model.target, "outputs": model.outputs,
            "approved_outputs": model.approved_outputs, "horizons": model.horizons,
            "quantiles": model.quantiles, "warnings": model.warnings}


def create_app(start_feed: bool = True, model: LiveModel | None = None,
               engine: sqlalchemy.Engine | None = None, candle_model: LiveCandleModel | None = None) -> FastAPI:
    settings = get_settings()
    symbol, tf = settings["market"]["symbol"], settings["market"]["timeframe"]
    horizons = settings["target"]["horizons"]
    engine = engine or bronze.get_engine()
    bronze_table = bronze.bronze_table(symbol, tf)
    pred_table = predictions.predictions_table(symbol, tf)
    hub = Hub()
    holder: dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        loop = asyncio.get_running_loop()
        live_model, error = model, None
        if live_model is None and start_feed:
            try:
                live_model = load_champion()
            except Exception as e:
                error = str(e)
        shape_model, shape_error = candle_model, None
        if shape_model is None:
            shape_model, shape_error = load_candle_model() if start_feed else (None, "Modelo do formato do candle não carregado.")
        feed = LiveFeed(live_model, lambda m: loop.call_soon_threadsafe(hub.queue.put_nowait, m), engine=engine,
                        candle_model=shape_model)
        feed.state.model = model_info(live_model, error)
        feed.state.candle_model = candle_model_info(shape_model, shape_error)
        holder["feed"] = feed
        pump = asyncio.create_task(hub.pump())
        if start_feed:
            feed.start()
        yield
        feed.stop()
        pump.cancel()

    app = FastAPI(title="Next Candle Predictor", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.get("/")
    def index():
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/api/meta")
    def meta():
        return {"symbol": symbol, "timeframe": tf, "horizons": horizons,
                "coverage_bands": settings["report"]["coverage_bands"],
                "poll_seconds": settings["live"]["poll_seconds"], "timezone": settings["market"]["server_timezone"]}

    @app.get("/api/status")
    def status():
        return holder["feed"].state.to_dict()

    @app.get("/api/candles")
    def candles(limit: int = settings["live"]["chart_candles"]):
        df = pd.read_sql(f"SELECT * FROM {bronze_table} ORDER BY datetime DESC LIMIT :n", engine,
                         params={"n": int(limit)}).iloc[::-1]
        out = [candle_dict(r) for _, r in df.iterrows()]
        forming = holder["feed"].state.forming
        if forming and (not out or forming["time"] > out[-1]["time"]):
            out.append(forming)
        return {"candles": out, "forming_time": forming["time"] if forming else None}

    @app.get("/api/predictions")
    def get_predictions(limit: int = 300):
        df = predictions.read_predictions(engine, pred_table, limit)
        rows = []
        for r in df.to_dict("records"):
            rows.append({
                "candle_datetime": r["candle_datetime"].strftime("%Y-%m-%d %H:%M:%S"),
                "created_at": r["created_at"], "model_version": r["model_version"], "close": r["close"],
                "horizons": [{"n": n, "prob_up": r[f"prob_up_{n}"], "band": _clean(r[f"band_{n}"]),
                              "outcome": _clean(r[f"outcome_{n}"]), "status": r[f"status_{n}"]} for n in horizons],
            })
        return {"predictions": rows}

    @app.get("/api/candle_predictions")
    def get_candle_predictions(limit: int = 300):
        """Previsões ao vivo do formato do candle (máxima, mínima e amplitude) e os valores reais já resolvidos."""
        feed = holder["feed"]
        m = feed.candle_model
        if m is None:
            return {"predictions": [], "note": feed.state.candle_model.get("error")}
        df = candle_predictions.read_predictions(engine, feed.candle_table, limit)
        return {"predictions": candle_predictions.rows_payload(df, m.outputs, m.quantiles, m.approved_outputs,
                                                               feed.friday_last_hour)}

    struct_cache: dict = {}

    @app.get("/api/structure")
    def get_structure(limit: int = settings["live"]["chart_candles"]):
        """Marcadores Brooks (validação visual das regras das features; não usados pelo modelo)."""
        with engine.connect() as con:
            last = con.execute(sqlalchemy.text(f"SELECT max(datetime) FROM {bronze_table}")).scalar()
        key = (last, int(limit))
        if struct_cache.get("key") != key:
            struct_cache.update(key=key, data=structure.structure_rows(bronze.read_bronze(engine, bronze_table), limit))
        return struct_cache["data"]

    perf_cache: dict = {}
    perf_lock = threading.Lock()

    @app.get("/api/performance")
    def get_performance():
        model = holder["feed"].model
        if model is None:
            return {"ok": False, "error": holder["feed"].state.model.get("error") or "Modelo indisponível."}
        with engine.connect() as con:   # recalcula só quando chega candle novo ou previsão nova/resolvida
            key = (model.version,
                   con.execute(sqlalchemy.text(f"SELECT max(datetime) FROM {bronze_table}")).scalar(),
                   con.execute(sqlalchemy.text(f"SELECT count(*) FROM {pred_table}")).scalar(),
                   con.execute(sqlalchemy.text(
                       f"SELECT count(*) FROM {pred_table} WHERE "
                       + " OR ".join(f"status_{n} = '{predictions.STATUS_PENDING}'" for n in horizons))).scalar())
        with perf_lock:
            if perf_cache.get("key") != key:
                perf_cache.update(key=key, report=performance.compute(model, engine))
            report = perf_cache["report"]
        uri = os.environ.get("MLFLOW_TRACKING_URI")
        ref = report.get("referencia") or {}
        link = (f"{uri}/#/experiments/{ref['experiment_id']}/runs/{ref['run_id']}"
                if uri and ref.get("run_id") else None)
        return {"ok": True, **report, "mlflow_link": link, "mlflow_online": mlflow_available(uri, timeout=0.5)}

    shape_cache: dict = {}

    @app.get("/api/shape_performance")
    def get_shape_performance():
        """Guia Desempenho do formato do candle (mesmas fontes e regras da direção; ver ncp.live.shape_performance)."""
        feed = holder["feed"]
        m = feed.candle_model
        if m is None:
            return {"ok": False, "error": feed.state.candle_model.get("error") or "Modelo do formato do candle indisponível."}
        with engine.connect() as con:   # recalcula só quando chega candle novo ou previsão nova/resolvida
            key = (m.version,
                   con.execute(sqlalchemy.text(f"SELECT max(datetime) FROM {bronze_table}")).scalar(),
                   con.execute(sqlalchemy.text(f"SELECT count(*) FROM {feed.candle_table}")).scalar(),
                   con.execute(sqlalchemy.text(
                       f"SELECT count(*) FROM {feed.candle_table} WHERE "
                       + " OR ".join(f"status_{o} = '{candle_predictions.STATUS_PENDING}'" for o in m.outputs))).scalar())
        with perf_lock:
            if shape_cache.get("key") != key:
                shape_cache.update(key=key, report=shape_performance.compute(m, engine))
            report = shape_cache["report"]
        uri = os.environ.get("MLFLOW_TRACKING_URI")
        ref = report.get("referencia") or {}
        link = (f"{uri}/#/experiments/{ref['experiment_id']}/runs/{ref['run_id']}"
                if uri and ref.get("run_id") else None)
        return {"ok": True, **report, "mlflow_link": link, "mlflow_online": mlflow_available(uri, timeout=0.5)}

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        await websocket.accept()
        hub.clients.add(websocket)
        await websocket.send_json({"type": "status", "status": holder["feed"].state.to_dict()})
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            hub.clients.discard(websocket)

    app.state.holder = holder
    return app


def main() -> None:
    import uvicorn
    uvicorn.run(create_app(), host="127.0.0.1", port=get_settings()["live"]["port"], log_level="warning")


if __name__ == "__main__":
    main()
