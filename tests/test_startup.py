"""Splash screen e início do app: progresso gravado pelo servidor, checagem rápida do MLflow e leitura das sextas."""
import json
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd
import pytest
import sqlalchemy
from fastapi.testclient import TestClient

from ncp.config import instruments, use_instrument
from ncp.data import bronze
from ncp.live import candle_predictions, server, splash
from ncp.live.model_loader import mlflow_available
from ncp.live.startup import Progress, app_version, startup_steps
from tests.test_features import synthetic_bronze
from tests.test_live import fake_model


@pytest.fixture
def engine(tmp_path):
    return sqlalchemy.create_engine(f"sqlite:///{(tmp_path / 'live.db').as_posix()}")


def closed_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def http_server():
    """Servidor local que responde 200 a qualquer GET (faz o papel do /health do MLflow e do /api/meta do app)."""
    class Ok(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Ok)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_address[1]
    httpd.shutdown()


# ------------------------------------------------------------------ progresso
def test_progress_writes_each_step(tmp_path):
    path = tmp_path / "inicio.json"
    p = Progress(path)
    p.set_total(4)
    p.start("Carregando as bibliotecas…")
    assert json.loads(path.read_text(encoding="utf-8"))["etapa"] == "Carregando as bibliotecas…"
    p.done("Bibliotecas carregadas")
    p.serving(8000)
    st = json.loads(path.read_text(encoding="utf-8"))
    assert st["passo"] == 1 and st["total"] == 4 and st["concluidas"] == ["Bibliotecas carregadas"]
    assert st["porta"] == 8000 and st["pid"] == os.getpid() and st["versao"] == app_version() != "?"
    p.fail("deu ruim")
    st = json.loads(path.read_text(encoding="utf-8"))
    assert st["estado"] == "erro" and st["erro"] == "deu ruim"
    assert not (tmp_path / "inicio.json.tmp").exists()
    Progress(None).done("não grava nada")      # sem arquivo: só não grava


def test_server_reports_every_startup_step(engine, tmp_path):
    """As etapas gravadas pelo servidor batem com startup_steps (falta só a do servidor web, concluída pela splash)."""
    bronze.ensure_table(engine, "bronze_ger40_h1")
    bronze.upsert(engine, "bronze_ger40_h1", synthetic_bronze(weeks=2), "Ger40", "H1")
    progress = Progress(tmp_path / "inicio.json")
    progress.set_total(startup_steps(len(instruments())))
    progress.done("Bibliotecas carregadas")
    app = server.create_app(start_feed=False, model=fake_model(), engine=engine, progress=progress)
    with TestClient(app) as client:
        assert client.get("/api/meta").status_code == 200
        st = json.loads((tmp_path / "inicio.json").read_text(encoding="utf-8"))
    assert st["estado"] == "carregando" and st["passo"] == st["total"] - 1
    assert st["porta"] == 8000 and st["etapa"] == "Iniciando o servidor web…"
    assert st["concluidas"][1] == "MLflow desligado: usando as cópias locais dos modelos"
    assert st["concluidas"][2] == "Ger40 H1 · direção v9"
    assert "BTCUSD M5 · histórico lido" in st["concluidas"] and st["concluidas"][-1] == "Usa500 M30 · histórico lido"


def test_server_startup_failure_is_reported(engine, tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("banco indisponível")

    monkeypatch.setattr(server, "LiveFeed", boom)
    progress = Progress(tmp_path / "inicio.json")
    app = server.create_app(start_feed=False, model=fake_model(), engine=engine, progress=progress)
    with pytest.raises(RuntimeError):
        with TestClient(app):
            pass
    st = json.loads((tmp_path / "inicio.json").read_text(encoding="utf-8"))
    assert st["estado"] == "erro" and st["erro"] == "RuntimeError: banco indisponível"


# ------------------------------------------------------------------ A1 e A3
def test_mlflow_check_is_fast_when_off_and_true_when_on(http_server):
    assert not mlflow_available(None) and not mlflow_available("")
    t = time.perf_counter()
    assert not mlflow_available(f"http://127.0.0.1:{closed_port()}")
    assert time.perf_counter() - t < 1.5          # sem o limite, o Windows leva ~2 s por conexão recusada
    assert mlflow_available(f"http://127.0.0.1:{http_server}")


def test_friday_close_of_table_matches_full_bronze(engine):
    h1, m5 = pd.Timedelta(hours=1), pd.Timedelta(minutes=5)
    bronze.ensure_table(engine, "bronze_ger40_h1")
    assert candle_predictions.friday_close_of_table(engine, "bronze_ger40_h1", h1) is None    # tabela vazia
    bronze.upsert(engine, "bronze_ger40_h1", synthetic_bronze(weeks=3), "Ger40", "H1")
    full = candle_predictions.friday_close(bronze.read_bronze(engine, "bronze_ger40_h1"), h1)
    assert candle_predictions.friday_close_of_table(engine, "bronze_ger40_h1", h1) == full == (pd.Timedelta(hours=21), h1,
                                                                                                None)

    dt = pd.date_range("2026-09-24 00:00", "2026-09-25 22:55", freq="5min")        # quinta e sexta, M5
    df = pd.DataFrame({"datetime": dt, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0,
                       "tick_volume": 1, "spread": 1, "real_volume": 0})
    bronze.ensure_table(engine, "bronze_btcusd_m5")
    bronze.upsert(engine, "bronze_btcusd_m5", df, "BTCUSD", "M5")
    assert candle_predictions.friday_close_of_table(engine, "bronze_btcusd_m5", m5) == (
        pd.Timedelta(hours=22, minutes=55), m5, None)

    m30 = pd.Timedelta(minutes=30)                                                   # Usa500: relógio de Nova York
    dt = pd.date_range("2026-03-12 00:00", "2026-03-13 21:30", freq="30min")
    bronze.ensure_table(engine, "bronze_usa500_m30")
    bronze.upsert(engine, "bronze_usa500_m30", df.iloc[:len(dt)].assign(datetime=dt), "Usa500", "M30")
    with use_instrument("usa500_m30"):
        fri = candle_predictions.friday_close_of_table(engine, "bronze_usa500_m30", m30)
    assert fri == (pd.Timedelta(hours=16, minutes=30), m30, ("Europe/Berlin", "America/New_York"))


# ------------------------------------------------------------------ splash (sem janela)
def test_splash_reads_only_the_current_run(tmp_path):
    path = tmp_path / "inicio.json"
    assert splash.read_progress(path) is None                       # ainda não existe
    path.write_text("{incompleto", encoding="utf-8")
    assert splash.read_progress(path) is None                       # ilegível (meio da gravação)
    Progress(path).start("x")
    assert splash.read_progress(path)["etapa"] == "x"
    assert splash.read_progress(path, since=time.time() + 60) is None   # de uma execução anterior


def test_splash_lines_and_fraction():
    assert splash.lines_for(None) == [("current", "Iniciando o app…")] and splash.fraction(None) == 0
    st = {"concluidas": [f"etapa {i}" for i in range(7)], "etapa": "agora", "estado": "carregando",
          "passo": 7, "total": 10}
    assert splash.lines_for(st) == [("done", "etapa 3"), ("done", "etapa 4"), ("done", "etapa 5"),
                                    ("done", "etapa 6"), ("current", "agora")]
    assert splash.fraction(st) == pytest.approx(0.7)
    err = st | {"estado": "erro", "erro": "falhou"}
    assert splash.lines_for(err) == [("done", "etapa 5"), ("done", "etapa 6"),
                                     ("error", "falhou Detalhes na janela do console.")]
    long_err = splash.lines_for(err | {"erro": "x" * 500})[-1][1]
    assert long_err == "x" * splash.MAX_ERROR_CHARS + "… Detalhes na janela do console."
    assert splash.lines_for({"total": 9, "passo": 0, "concluidas": [], "etapa": None}) == [
        ("current", "Iniciando o app…")]
    assert splash.fraction({"passo": 3, "total": None}) == 0


def test_splash_checks_process_and_server(http_server):
    assert splash.pid_alive(os.getpid()) and not splash.pid_alive(None)
    finished = subprocess.Popen([sys.executable, "-c", "pass"])
    finished.wait()
    assert not splash.pid_alive(finished.pid)
    assert splash.app_responds(http_server)
    t = time.perf_counter()
    assert not splash.app_responds(closed_port())
    assert time.perf_counter() - t < 1.5


# ------------------------------------------------------------------ botão "Reiniciar app"
def test_restart_waits_for_the_old_process_and_reopens_like_the_shortcut():
    from ncp.live import restart

    quick = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.5)"])
    t0 = time.perf_counter()
    assert restart.wait_exit(quick.pid, timeout_s=10) is True and time.perf_counter() - t0 >= 0.3
    slow = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        assert restart.wait_exit(slow.pid, timeout_s=0.3) is False
    finally:
        slow.kill()
    cmd = restart.relaunch_command()
    assert cmd[:3] == ["cmd", "/c", "start"] and "/min" in cmd and cmd[5:7] == ["cmd", "/c"]   # minimizada, fecha no fim
    assert cmd[-2].endswith("open_app.bat") and cmd[-1] == "--sem-navegador"
    assert (restart.PROJECT_ROOT / cmd[-2]).is_file()
    # a janela antiga (inclusive uma aberta com cmd /K) fecha quando o app termina
    lines = [ln.strip() for ln in (restart.PROJECT_ROOT / cmd[-2]).read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert lines[-1].lower() == "exit"
    assert splash.ready_step(True) == "Abrindo o navegador…" and "recarrega sozinha" in splash.ready_step(False)


def test_restart_route_only_from_the_page_and_only_when_the_server_can_stop(engine, monkeypatch):
    from ncp.live import restart

    spawned, stopped = [], []
    monkeypatch.setattr(restart, "spawn", lambda pid: spawned.append(pid))
    app = server.create_app(start_feed=False, model=fake_model(), engine=engine)
    with TestClient(app) as client:
        pid = client.get("/api/meta").json()["pid"]
        assert pid == os.getpid()
        assert client.post("/api/restart").status_code == 403                  # sem o cabeçalho da página
        hdr = {"X-NCP-Acao": "reiniciar"}
        assert client.post("/api/restart", headers=hdr).status_code == 409      # sem servidor controlável (testes)
        app.state.exit_server = lambda: stopped.append(True)
        r = client.post("/api/restart", headers=hdr)
        assert r.status_code == 200 and r.json() == {"ok": True, "pid": pid}
        assert spawned == [pid]
        time.sleep(0.6)
        assert stopped == [True]                                                # encerra depois de responder
