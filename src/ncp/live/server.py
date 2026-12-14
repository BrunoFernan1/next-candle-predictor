"""App ao vivo: FastAPI + WebSocket. Rode com scripts\\start_app.bat (http://localhost:8000).

Um posto (`Desk`) por instrumento de [instruments] (ativo + tempo gráfico), todos lidos pela mesma thread do MT5
(ncp.live.feed.FeedLoop). As rotas aceitam `?instrumento=<nome>` (padrão: o instrumento padrão) e respondem com a
configuração dele (ncp.config.use_instrument); o WebSocket (`/ws?instrumento=`) só recebe os eventos desse instrumento.
Cada etapa do carregamento (MLflow, modelos e histórico de cada instrumento) vai para o `Progress` da splash screen
(ncp.live.startup); o MLflow é checado UMA vez por início. O código da guia Desempenho (ncp.live.performance e
shape_performance, que trazem o treino das linhas de base) só é importado quando a guia pede.
"""
import asyncio
import math
import os
import re
import sys
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import pandas as pd
import sqlalchemy
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from ncp.config import PROJECT_ROOT, default_instrument, get_settings, instrument_settings, instruments, use_instrument
from ncp.data import bronze
from ncp.data.quality import timeframe_hours
from ncp.live import candle_predictions, predictions, structure
from ncp.live.feed import FeedLoop, LiveFeed, chart_candles, server_now
from ncp.live.model_loader import LiveCandleModel, LiveModel, load_candle_model, load_champion, mlflow_available
from ncp.live.startup import Progress

WEB_DIR = PROJECT_ROOT / "app" / "web"
# Página e arquivos do front-end sempre revalidados (ETag/Last-Modified -> 304 quando nada mudou). Sem isso o navegador
# reaproveita cópias antigas por heurística e, depois de uma atualização, mistura a página nova com scripts velhos
# (aconteceu em 2026-12-11: gráfico vazio e "Conectando…").
NO_CACHE = {"Cache-Control": "no-cache"}


class WebFiles(StaticFiles):
    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers.update(NO_CACHE)
        return response


def versioned_page(html: str, web_dir=None) -> str:
    """Cada /static/<arquivo> da página ganha ?v=<data do arquivo>: uma atualização muda a URL e nenhuma cópia antiga
    (nem as que o navegador guardou antes do no-cache) é usada."""
    web_dir = web_dir or WEB_DIR

    def version(match: re.Match) -> str:
        path = web_dir / match.group(2)
        return f'{match.group(1)}/static/{match.group(2)}?v={path.stat().st_mtime_ns}"' if path.is_file() else match.group(0)

    return re.sub(r'((?:src|href)=")/static/([^"?#]+)"', version, html)


class Hub:
    """Repassa eventos da thread do MT5 para os navegadores conectados (cada um vê só o seu instrumento)."""

    def __init__(self):
        self.clients: dict[WebSocket, str] = {}
        self.queue: asyncio.Queue = asyncio.Queue()

    async def pump(self) -> None:
        while True:
            msg = await self.queue.get()
            for ws, inst in list(self.clients.items()):
                if msg.get("instrumento", inst) != inst:
                    continue
                try:
                    await ws.send_json(msg)
                except Exception:
                    self.clients.pop(ws, None)


def _clean(v):
    return None if isinstance(v, float) and math.isnan(v) else v


def utility_of(reference: dict | None) -> dict | None:
    """Acerto x breakeven na faixa mais confiante, por horizonte, da referência fora da amostra da versão (holdout ou
    retreino; `cobertura` do meta.json). None sem referência (cópia local baixada com o MLflow desligado)."""
    cov = (reference or {}).get("cobertura") or []
    if not cov:
        return None
    top = min(c["cobertura"] for c in cov)
    rows = sorted((c for c in cov if abs(c["cobertura"] - top) < 1e-9), key=lambda c: c["horizonte"])
    return {"origem": reference.get("origem"), "faixa": top,
            "horizontes": [{"n": int(c["horizonte"]), "acerto": _clean(c.get("taxa_acerto")),
                            "breakeven": _clean(c.get("breakeven")), "pontos_medio": _clean(c.get("pontos_liquidos_medio"))}
                           for c in rows]}


def retrain_status(trained_until: str, now: pd.Timestamp) -> dict:
    """Já há mês completo novo para o retreino mensal (mesma regra do retrain.bat)? Senão, a partir de quando."""
    from ncp.training.months import has_new_month, retrain_available_from

    trained = pd.Timestamp(trained_until)
    return {"disponivel": has_new_month(trained, now), "a_partir_de": retrain_available_from(trained).strftime("%Y-%m-%d")}


def model_info(model: LiveModel | None, error: str | None, disabled: bool = False) -> dict:
    """`disabled`: o instrumento não usa este modelo (configuração), não é falha."""
    if model is None:
        return {"ok": False, "error": error} | ({"disabled": True} if disabled else {})
    return {"ok": True, "version": model.version, "source": model.source, "proven_edge": model.proven_edge,
            "trained_until": model.trained_until, "warnings": model.warnings, "utility": utility_of(model.reference),
            "simple_rule": model.simple_rule, "always": model.always}


def candle_model_info(model: LiveCandleModel | None, error: str | None, disabled: bool = False) -> dict:
    if model is None:
        return {"ok": False, "error": error} | ({"disabled": True} if disabled else {})
    return {"ok": True, "version": model.version, "source": model.source, "proven_edge": model.proven_edge,
            "trained_until": model.trained_until, "target": model.target, "outputs": model.outputs,
            "approved_outputs": model.approved_outputs, "horizons": model.horizons,
            "quantiles": model.quantiles, "warnings": model.warnings, "by_mean": model.by_mean}


def instrument_label(name: str) -> dict:
    m = instrument_settings(name)["market"]
    return {"nome": name, "symbol": m["symbol"], "timeframe": m["timeframe"]}


@dataclass
class Desk:
    """O que o app guarda de um instrumento: tabelas, laço ao vivo e caches da guia Desempenho."""
    name: str
    bronze_table: str
    pred_table: str
    feed: LiveFeed | None = None
    struct_cache: dict = field(default_factory=dict)
    perf_cache: dict = field(default_factory=dict)
    shape_cache: dict = field(default_factory=dict)


def create_app(start_feed: bool = True, model: LiveModel | None = None,
               engine: sqlalchemy.Engine | None = None, candle_model: LiveCandleModel | None = None,
               progress: Progress | None = None) -> FastAPI:
    """`model`/`candle_model` (testes): modelos do instrumento padrão; os outros carregam os seus champions.
    `progress`: etapas do carregamento para a splash screen (None = não grava)."""
    engine = engine or bronze.get_engine()
    progress = progress or Progress(path=None)
    hub = Hub()
    desks: dict[str, Desk] = {}
    for name in instruments():
        m = instrument_settings(name)["market"]
        desks[name] = Desk(name, bronze.bronze_table(m["symbol"], m["timeframe"]),
                           predictions.predictions_table(m["symbol"], m["timeframe"]))
    holder: dict = {"desks": desks}
    perf_lock = threading.Lock()

    def build_feed(name: str, loop, mlflow_online: bool) -> LiveFeed:
        injected = name == default_instrument()
        label = "{symbol} {timeframe}".format(**instrument_label(name))
        with use_instrument(name):
            progress.start(f"{label} · carregando o modelo de direção…")
            live_model, error = (model if injected else None), None
            if live_model is None and not get_settings()["live"].get("direction_model", True):
                error = "Este ativo não tem modelo de direção."
            elif live_model is None and start_feed:
                try:
                    live_model = load_champion(online=mlflow_online)
                except Exception as e:
                    error = str(e)
            progress.done(f"{label} · " + (f"direção v{live_model.version}" if live_model else "sem modelo de direção"))
            progress.start(f"{label} · carregando o modelo do formato do candle…")
            shape_model, shape_error = (candle_model if injected else None), None
            if shape_model is None:
                shape_model, shape_error = (load_candle_model(online=mlflow_online) if start_feed
                                            else (None, "Modelo do formato do candle não carregado."))
            progress.done(f"{label} · " + (f"formato do candle v{shape_model.version}" if shape_model
                                           else "sem modelo do formato do candle"))
            progress.start(f"{label} · lendo o histórico…")
            publish = lambda m, inst=name: loop.call_soon_threadsafe(hub.queue.put_nowait, m | {"instrumento": inst})
            feed = LiveFeed(live_model, publish, engine=engine, candle_model=shape_model)
            progress.done(f"{label} · histórico lido")
            live = get_settings()["live"]
            feed.state.model = model_info(live_model, error, disabled=not live.get("direction_model", True))
            feed.state.candle_model = candle_model_info(shape_model, shape_error,
                                                        disabled=not live.get("candle_model"))
            return feed

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        loop = asyncio.get_running_loop()
        try:
            progress.start("Verificando o MLflow…")
            online = start_feed and mlflow_available(os.environ.get("MLFLOW_TRACKING_URI"))
            progress.done("MLflow ligado: modelos conferidos no registro" if online
                          else "MLflow desligado: usando as cópias locais dos modelos")
            for name, desk in desks.items():
                desk.feed = build_feed(name, loop, online)
        except Exception as e:
            progress.fail(f"{type(e).__name__}: {e}")
            raise
        holder["feed"] = desks[default_instrument()].feed     # compatibilidade (testes)
        runner = FeedLoop([d.feed for d in desks.values()])
        pump = asyncio.create_task(hub.pump())
        if start_feed:
            runner.start()
        progress.serving(get_settings()["live"]["port"])
        yield
        runner.stop()
        pump.cancel()

    app = FastAPI(title="Next Candle Predictor", lifespan=lifespan)
    app.mount("/static", WebFiles(directory=WEB_DIR), name="static")

    def desk_of(instrumento: str | None) -> Desk:
        name = instrumento or default_instrument()
        if name not in desks:
            raise HTTPException(404, f"Instrumento desconhecido: {name} (configurados: {list(desks)})")
        return desks[name]

    @app.get("/")
    def index():
        return HTMLResponse(versioned_page((WEB_DIR / "index.html").read_text(encoding="utf-8")), headers=NO_CACHE)

    @app.get("/api/meta")
    def meta(instrumento: str | None = None):
        desk = desk_of(instrumento)
        with use_instrument(desk.name):
            settings = get_settings()
            tf = settings["market"]["timeframe"]
            return {"symbol": settings["market"]["symbol"], "timeframe": tf, "horizons": settings["target"]["horizons"],
                    "timeframe_minutes": timeframe_hours(tf) * 60, "instrumento": desk.name,
                    "instrumentos": [instrument_label(n) for n in desks],
                    "coverage_bands": settings["report"]["coverage_bands"],
                    "poll_seconds": settings["live"]["poll_seconds"], "timezone": settings["market"]["server_timezone"],
                    "moving_averages": {k: settings["features"]["moving_averages"][k] for k in ("ema", "sma")},
                    "pid": os.getpid()}   # muda a cada início: a página sabe quando o app reiniciado voltou

    @app.get("/api/status")
    def status(instrumento: str | None = None):
        return desk_of(instrumento).feed.state.to_dict()

    @app.get("/api/candles")
    def candles(instrumento: str | None = None, limit: int | None = None):
        desk = desk_of(instrumento)
        with use_instrument(desk.name):
            settings = get_settings()
            n = limit or settings["live"]["chart_candles"]
            ma = settings["features"]["moving_averages"]
            out = chart_candles(engine, desk.bronze_table, n, ma["ema"], ma["sma"], settings["live"]["features_lookback"])
        forming = desk.feed.state.forming
        if forming and (not out or forming["time"] > out[-1]["time"]):
            out.append(forming)
        return {"candles": out, "forming_time": forming["time"] if forming else None}

    @app.get("/api/predictions")
    def get_predictions(instrumento: str | None = None, limit: int = 300):
        desk = desk_of(instrumento)
        with use_instrument(desk.name):
            horizons = get_settings()["target"]["horizons"]
            df = predictions.read_predictions(engine, desk.pred_table, limit)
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
    def get_candle_predictions(instrumento: str | None = None, limit: int = 300):
        """Previsões ao vivo do formato do candle (máxima, mínima e amplitude) e os valores reais já resolvidos."""
        desk = desk_of(instrumento)
        feed = desk.feed
        m = feed.candle_model
        if m is None:
            return {"predictions": [], "note": feed.state.candle_model.get("error")}
        with use_instrument(desk.name):
            df = candle_predictions.read_predictions(engine, feed.candle_table, limit)
            return {"predictions": candle_predictions.rows_payload(df, m.outputs, m.quantiles, m.approved_outputs,
                                                                   feed.friday_close)}

    @app.get("/api/structure")
    def get_structure(instrumento: str | None = None, limit: int | None = None):
        """Marcadores Brooks (validação visual das regras das features; não usados pelo modelo)."""
        desk = desk_of(instrumento)
        with use_instrument(desk.name):
            n = limit or get_settings()["live"]["chart_candles"]
            with engine.connect() as con:
                last = con.execute(sqlalchemy.text(f"SELECT max(datetime) FROM {desk.bronze_table}")).scalar()
            key = (last, int(n))
            if desk.struct_cache.get("key") != key:
                desk.struct_cache.update(key=key, data=structure.structure_rows(
                    bronze.read_bronze(engine, desk.bronze_table), n))
            return desk.struct_cache["data"]

    def with_link(report: dict, instrument: str) -> dict:
        uri = os.environ.get("MLFLOW_TRACKING_URI")
        ref = report.get("referencia") or {}
        link = (f"{uri}/#/experiments/{ref['experiment_id']}/runs/{ref['run_id']}"
                if uri and ref.get("run_id") else None)
        return {"ok": True, **report, "mlflow_link": link, "mlflow_online": mlflow_available(uri),
                "retreino": retrain_status(report["treinado_ate"],
                                           server_now(instrument_settings(instrument)["market"]["server_timezone"]))}

    def unavailable(model_state: dict, default: str) -> dict:
        """`disabled`: o ativo não usa este modelo (a guia esconde o cartão); senão, é falha (a guia mostra o motivo)."""
        return {"ok": False, "error": model_state.get("error") or default, "disabled": bool(model_state.get("disabled"))}

    @app.get("/api/performance")
    def get_performance(instrumento: str | None = None):
        from ncp.live import performance

        desk = desk_of(instrumento)
        model = desk.feed.model
        if model is None:
            return unavailable(desk.feed.state.model, "Modelo indisponível.")
        with use_instrument(desk.name):
            horizons = get_settings()["target"]["horizons"]
            with engine.connect() as con:   # recalcula só quando chega candle novo ou previsão nova/resolvida
                key = (model.version,
                       con.execute(sqlalchemy.text(f"SELECT max(datetime) FROM {desk.bronze_table}")).scalar(),
                       con.execute(sqlalchemy.text(f"SELECT count(*) FROM {desk.pred_table}")).scalar(),
                       con.execute(sqlalchemy.text(
                           f"SELECT count(*) FROM {desk.pred_table} WHERE "
                           + " OR ".join(f"status_{n} = '{predictions.STATUS_PENDING}'" for n in horizons))).scalar())
            with perf_lock:
                if desk.perf_cache.get("key") != key:
                    desk.perf_cache.update(key=key, report=performance.compute(model, engine))
                report = desk.perf_cache["report"]
        return with_link(report, desk.name)

    @app.get("/api/shape_performance")
    def get_shape_performance(instrumento: str | None = None):
        """Guia Desempenho do formato do candle (mesmas fontes e regras da direção; ver ncp.live.shape_performance)."""
        from ncp.live import shape_performance

        desk = desk_of(instrumento)
        feed = desk.feed
        m = feed.candle_model
        if m is None:
            return unavailable(feed.state.candle_model, "Modelo do formato do candle indisponível.")
        with use_instrument(desk.name):
            with engine.connect() as con:   # recalcula só quando chega candle novo ou previsão nova/resolvida
                key = (m.version,
                       con.execute(sqlalchemy.text(f"SELECT max(datetime) FROM {desk.bronze_table}")).scalar(),
                       con.execute(sqlalchemy.text(f"SELECT count(*) FROM {feed.candle_table}")).scalar(),
                       con.execute(sqlalchemy.text(
                           f"SELECT count(*) FROM {feed.candle_table} WHERE "
                           + " OR ".join(f"status_{o} = '{candle_predictions.STATUS_PENDING}'" for o in m.outputs))).scalar())
            with perf_lock:
                if desk.shape_cache.get("key") != key:
                    desk.shape_cache.update(key=key, report=shape_performance.compute(m, engine))
                report = desk.shape_cache["report"]
        return with_link(report, desk.name)

    @app.post("/api/restart")
    async def restart_app(request: Request):
        """Botão "Reiniciar app": abre o app de novo numa janela nova (ncp.live.restart) e encerra este processo.
        Só aceita o pedido da própria página: o cabeçalho X-NCP-Acao exige permissão de CORS, que o app não dá."""
        if request.headers.get("x-ncp-acao") != "reiniciar":
            raise HTTPException(403, "Pedido de reinício sem o cabeçalho da página do app.")
        exit_server = getattr(app.state, "exit_server", None)
        if exit_server is None:
            raise HTTPException(409, "Reinício indisponível: o app não foi iniciado pelo atalho ou pelo start_app.bat.")
        from ncp.live import restart as relaunch

        relaunch.spawn(os.getpid())
        asyncio.get_running_loop().call_later(0.3, exit_server)   # depois de a resposta sair
        return {"ok": True, "pid": os.getpid()}

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        name = websocket.query_params.get("instrumento") or default_instrument()
        if name not in desks:
            await websocket.close(code=1008)
            return
        await websocket.accept()
        hub.clients[websocket] = name
        await websocket.send_json({"type": "status", "status": desks[name].feed.state.to_dict(), "instrumento": name})
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            hub.clients.pop(websocket, None)

    app.state.holder = holder
    return app


def main(progress: Progress | None = None) -> None:
    """Sobe o servidor. Com a splash (scripts\\start_app.bat -> ncp.live.startup), `progress` grava as etapas."""
    import uvicorn

    from ncp.live.startup import lower_priority

    lower_priority()
    progress = progress or Progress(path=None)
    app = create_app(progress=progress)
    # uvicorn.Server em vez de uvicorn.run: o botão "Reiniciar app" pede o encerramento limpo (lifespan: para o laço do
    # MT5) por app.state.exit_server. Como no uvicorn.run, início que falhou sai com SystemExit(3).
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=get_settings()["live"]["port"],
                                           log_level="warning", timeout_graceful_shutdown=5))
    app.state.exit_server = lambda: setattr(server, "should_exit", True)
    try:
        try:
            server.run()
        except KeyboardInterrupt:
            pass
        if not server.started:
            sys.exit(3)
    except SystemExit as e:     # o uvicorn sai assim se o início falhar: erro já gravado no lifespan ou porta em uso
        if e.code and progress.state["estado"] != "erro":
            progress.fail("O servidor web não iniciou (porta em uso?). Veja a janela do console.")
        raise


if __name__ == "__main__":
    main()
