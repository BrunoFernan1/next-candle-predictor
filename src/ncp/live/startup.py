"""Início do app ao vivo com progresso para a splash screen (ncp.live.splash).

`python -m ncp.live.startup` (scripts\\start_app.bat) grava cada etapa do carregamento em data/app_inicio.json
(etapa atual, etapas concluídas, passo/total, pid e estado), carrega as bibliotecas e sobe o servidor
(ncp.live.server, que grava as etapas dele pelo mesmo `Progress`). No topo só há biblioteca padrão e ncp.config: a
1ª etapa é gravada antes das bibliotecas pesadas (pandas, mlflow...).
O progresso nunca derruba o app: falha ao gravar o arquivo é ignorada.
"""
import json
import os
import time
import tomllib
from pathlib import Path

from ncp.config import PROJECT_ROOT, instruments

APP_NAME = "Next Candle Predictor"
PROGRESS_FILE = PROJECT_ROOT / "data" / "app_inicio.json"


def app_version() -> str:
    """Versão do app = a do pyproject.toml."""
    try:
        with open(PROJECT_ROOT / "pyproject.toml", "rb") as f:
            return tomllib.load(f)["project"]["version"]
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        return "?"


def startup_steps(n_instruments: int) -> int:
    """Etapas do início: bibliotecas, MLflow, 3 por instrumento (direção, formato do candle e histórico) e o servidor
    web (concluída pela splash quando o servidor responde)."""
    return 2 + 3 * n_instruments + 1


class Progress:
    """Etapas do carregamento, gravadas a cada mudança em `path` (None = não grava; testes e start sem splash)."""

    def __init__(self, path: Path | None = PROGRESS_FILE):
        self.path = path
        self.state = {"app": APP_NAME, "versao": app_version(), "pid": os.getpid(), "inicio": time.time(),
                      "estado": "carregando", "passo": 0, "total": None, "etapa": None, "concluidas": [],
                      "erro": None, "porta": None}

    def set_total(self, total: int) -> None:
        self.state["total"] = total
        self._write()

    def start(self, label: str) -> None:
        self.state["etapa"] = label
        self._write()

    def done(self, label: str) -> None:
        self.state["concluidas"].append(label)
        self.state["passo"] += 1
        self.state["etapa"] = None
        self._write()

    def serving(self, port: int) -> None:
        """Modelos e postos prontos; o servidor web vai abrir a porta (a splash espera ele responder)."""
        self.state["porta"] = port
        self.state["etapa"] = "Iniciando o servidor web…"
        self._write()

    def fail(self, message: str) -> None:
        self.state["estado"] = "erro"
        self.state["erro"] = message
        self._write()

    def _write(self) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(json.dumps(self.state, ensure_ascii=False), encoding="utf-8")
            for _ in range(20):
                try:
                    os.replace(tmp, self.path)
                    return
                except PermissionError:     # a splash pode estar lendo o arquivo neste instante (Windows)
                    time.sleep(0.01)
        except OSError:
            pass


def main() -> None:
    progress = Progress()
    progress.set_total(startup_steps(len(instruments())))
    progress.start("Carregando as bibliotecas…")
    try:
        from ncp.live import server
    except Exception as e:
        progress.fail(f"Falha ao carregar as bibliotecas: {e}")
        raise
    progress.done("Bibliotecas carregadas")
    server.main(progress)


if __name__ == "__main__":
    main()
