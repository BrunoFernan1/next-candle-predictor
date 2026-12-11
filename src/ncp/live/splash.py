"""Splash screen do app ao vivo: janela nativa (tkinter) com nome, versão e etapa do carregamento.

scripts\\open_app.bat (atalho "Next Candle"):
  `python -m ncp.live.splash --se-rodando` -> se o app já responde, abre o navegador e sai com 0 (sem splash);
  `pythonw -m ncp.live.splash` -> mostra a splash enquanto o servidor carrega. As etapas vêm de data/app_inicio.json
  (gravado pelo servidor, ncp.live.startup.Progress). Quando o servidor responde em /api/meta, abre o navegador e
  fecha. Se o servidor falhar ou for encerrado no meio do carregamento, mostra o erro e um botão "Fechar".
  `--sem-navegador` (botão "Reiniciar app", ncp.live.restart): igual, mas não abre o navegador (a página aberta
  recarrega sozinha).
Só biblioteca padrão e ncp.config: a janela aparece sem esperar as bibliotecas pesadas do app.
"""
import argparse
import ctypes
import json
import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

from ncp.config import get_settings
from ncp.live.startup import APP_NAME, PROGRESS_FILE, app_version

STARTED = time.time()           # o servidor começa depois da splash: arquivo com início anterior é de outra execução
STALE_MARGIN_S = 10
NO_SIGNAL_TIMEOUT_S = 90        # sem arquivo de progresso: mesmo limite da espera antiga do open_app.bat
POLL_MS = 150
CLOSE_AFTER_MS = 1000           # "Abrindo o navegador…" fica visível enquanto o navegador abre
MAX_LINES = 5
MAX_ERROR_CHARS = 160           # o erro completo fica na janela do console

# Tokens do tema escuro do app (app/web/style.css)
PAGE, SURFACE, SURFACE_3 = "#0d0d0d", "#1a1a19", "#2c2c2a"
TEXT, TEXT_2, MUTED, BORDER = "#f0efec", "#c3c2b7", "#898781", "#333332"
UP, DOWN, GOOD, CRITICAL = "#3987e5", "#e66767", "#0ca30c", "#d03b3b"


# ------------------------------------------------------------------ estado (sem tkinter; testado)
def read_progress(path: Path = PROGRESS_FILE, since: float | None = STARTED - STALE_MARGIN_S) -> dict | None:
    """Progresso gravado pelo servidor; None se não houver, estiver ilegível ou for de uma execução anterior."""
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if since is not None and state.get("inicio", 0) < since:
        return None
    return state


def lines_for(state: dict | None, max_lines: int = MAX_LINES) -> list[tuple[str, str]]:
    """Linhas da splash: [(tipo, texto)], tipo em done/current/error; as últimas `max_lines`."""
    if state is None:
        return [("current", "Iniciando o app…")]
    lines = [("done", t) for t in state.get("concluidas", [])]
    if state.get("estado") == "erro":           # menos etapas concluídas: a mensagem de erro pode ter várias linhas
        msg = state.get("erro") or "Erro no carregamento."
        if len(msg) > MAX_ERROR_CHARS:
            msg = msg[:MAX_ERROR_CHARS].rstrip() + "…"
        if "console" not in msg:
            msg += " Detalhes na janela do console."
        return lines[-(max_lines // 2):] + [("error", msg)]
    if state.get("etapa"):
        lines.append(("current", state["etapa"]))
    return lines[-max_lines:] or [("current", "Iniciando o app…")]


def fraction(state: dict | None) -> float:
    if not state or not state.get("total"):
        return 0.0
    return min(state.get("passo", 0) / state["total"], 1.0)


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    if sys.platform != "win32":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    k32 = ctypes.windll.kernel32
    handle = k32.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    code = ctypes.c_ulong()
    ok = k32.GetExitCodeProcess(handle, ctypes.byref(code))
    k32.CloseHandle(handle)
    return bool(ok) and code.value == 259               # STILL_ACTIVE


def app_responds(port: int, timeout: float = 0.5) -> bool:
    """O app responde em /api/meta? Conexão com limite curto antes (no Windows, conexão recusada leva ~2 s)."""
    try:
        socket.create_connection(("127.0.0.1", port), timeout=timeout).close()
        urllib.request.urlopen(f"http://127.0.0.1:{port}/api/meta", timeout=2)
        return True
    except Exception:
        return False


def open_browser(port: int) -> None:
    webbrowser.open(f"http://localhost:{port}")


def ready_step(browser: bool) -> str:
    return "Abrindo o navegador…" if browser else "Pronto: a página do app recarrega sozinha"


# ------------------------------------------------------------------ janela
class Splash:
    def __init__(self, root, port: int, path: Path = PROGRESS_FILE, browser: bool = True):
        import tkinter as tk
        from tkinter import font as tkfont

        self.tk, self.root, self.port, self.path, self.browser = tk, root, port, path, browser
        self.state: dict | None = None
        self.finished = False
        self.server_up = threading.Event()
        self.watching = False
        self.shown_lines: list | None = None
        self.scale = root.winfo_fpixels("1i") / 96

        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.configure(bg=BORDER)
        width, height = self.px(520), self.px(300)
        x, y = (root.winfo_screenwidth() - width) // 2, (root.winfo_screenheight() - height) // 2
        root.geometry(f"{width}x{height}+{x}+{y}")

        family = "Segoe UI" if "Segoe UI" in tkfont.families() else "TkDefaultFont"
        f_title = tkfont.Font(family=family, size=18, weight="bold")
        f_small = tkfont.Font(family=family, size=9)
        self.f_line = tkfont.Font(family=family, size=10)

        body = tk.Frame(root, bg=SURFACE, padx=self.px(28), pady=self.px(22))
        self.text_width = width - 2 - 2 * self.px(28) - self.px(30)       # menos a coluna do ícone
        body.place(x=1, y=1, width=width - 2, height=height - 2)     # borda de 1 px (cor BORDER)

        head = tk.Frame(body, bg=SURFACE)
        head.pack(fill="x")
        mark = self.px(52)
        logo = tk.Canvas(head, width=mark, height=mark, bg=SURFACE, highlightthickness=0)
        self.draw_mark(logo, mark)
        logo.pack(side="left")
        titles = tk.Frame(head, bg=SURFACE)
        titles.pack(side="left", padx=(self.px(14), 0))
        tk.Label(titles, text=APP_NAME, font=f_title, fg=TEXT, bg=SURFACE).pack(anchor="w")
        tk.Label(titles, text=f"versão {app_version()}", font=f_small, fg=MUTED, bg=SURFACE).pack(anchor="w")

        foot = tk.Frame(body, bg=SURFACE)        # antes das linhas: sem espaço, o pack corta o último empacotado
        foot.pack(fill="x", side="bottom")
        self.bar = tk.Canvas(foot, height=self.px(6), bg=SURFACE, highlightthickness=0)
        self.bar.pack(fill="x")
        info = tk.Frame(foot, bg=SURFACE)
        info.pack(fill="x", pady=(self.px(6), 0))
        self.steps_label = tk.Label(info, text="", font=f_small, fg=MUTED, bg=SURFACE)
        self.steps_label.pack(side="left")
        self.elapsed_label = tk.Label(info, text="", font=f_small, fg=MUTED, bg=SURFACE)
        self.elapsed_label.pack(side="right")
        self.close_button = tk.Button(info, text="Fechar", command=root.destroy, font=f_small, fg=TEXT, bg=SURFACE_3,
                                      activebackground=BORDER, activeforeground=TEXT, relief="flat",
                                      padx=self.px(12), cursor="hand2")

        self.lines_box = tk.Frame(body, bg=SURFACE)
        self.lines_box.pack(fill="both", expand=True, pady=(self.px(16), self.px(10)))

        self.render()
        root.after(POLL_MS, self.tick)

    def px(self, n: float) -> int:
        return int(round(n * self.scale))

    @staticmethod
    def draw_mark(c, size: int) -> None:
        """Marca do app (a mesma do cabeçalho: um candle de alta e um de baixa, viewBox 32)."""
        k = size / 32
        for color, wick, body in ((UP, (8.5, 4, 9.5, 28), (6, 9, 12, 23)), (DOWN, (22.5, 7, 23.5, 27), (20, 12, 26, 22))):
            c.create_rectangle(*(v * k for v in wick), fill=color, width=0)
            c.create_rectangle(*(v * k for v in body), fill=color, width=0)

    # -------------------------------------------------------------- ciclo
    def tick(self) -> None:
        if self.finished:
            return
        state = read_progress(self.path)
        if state is not None:
            self.state = state
        elapsed = time.time() - STARTED
        if self.state is None and elapsed > NO_SIGNAL_TIMEOUT_S:
            return self.fail(f"O app não deu sinal em {NO_SIGNAL_TIMEOUT_S} s. Veja a janela do console.")
        if self.state is not None and self.state.get("estado") == "erro":
            return self.fail(None)
        if self.state is not None and not pid_alive(self.state.get("pid")):
            return self.fail("O app foi encerrado durante o carregamento. Veja a janela do console.")
        if self.state is not None and self.state.get("porta") and not self.watching:
            self.watching = True
            threading.Thread(target=self.watch_server, daemon=True).start()
        if self.server_up.is_set():
            return self.ready()
        self.render()
        self.root.after(POLL_MS, self.tick)

    def watch_server(self) -> None:
        port = self.state.get("porta") or self.port
        while not self.finished:
            if app_responds(port):
                self.server_up.set()
                return
            time.sleep(0.25)

    def ready(self) -> None:
        self.finished = True
        state = self.state or {}
        self.state = {**state, "etapa": ready_step(self.browser), "passo": state.get("total") or 0}
        self.render()
        if self.browser:
            open_browser(state.get("porta") or self.port)
        self.root.after(CLOSE_AFTER_MS, self.root.destroy)

    def fail(self, message: str | None) -> None:
        self.finished = True
        state = dict(self.state or {})
        state["estado"] = "erro"
        state["erro"] = message or state.get("erro")
        self.state = state
        self.render()
        self.root.attributes("-topmost", False)
        self.close_button.pack(side="right", padx=(0, self.px(12)))

    # -------------------------------------------------------------- desenho
    def render(self) -> None:
        tk = self.tk
        lines = lines_for(self.state)
        if lines != self.shown_lines:           # recria as linhas só quando mudam (sem piscar a cada ciclo)
            self.shown_lines = lines
            for w in self.lines_box.winfo_children():
                w.destroy()
            icons = {"done": ("✓", GOOD, TEXT_2), "current": ("•", UP, TEXT), "error": ("✗", CRITICAL, TEXT)}
            for kind, text in lines:
                icon, icon_color, text_color = icons[kind]
                row = tk.Frame(self.lines_box, bg=SURFACE)
                row.pack(fill="x", anchor="w")
                tk.Label(row, text=icon, font=self.f_line, fg=icon_color, bg=SURFACE, width=2, anchor="w").pack(
                    side="left", anchor="n")
                tk.Label(row, text=text, font=self.f_line, fg=text_color, bg=SURFACE, anchor="w", justify="left",
                         wraplength=self.text_width).pack(side="left", fill="x")

        self.bar.update_idletasks()
        w, h = self.bar.winfo_width(), self.px(6)
        self.bar.delete("all")
        self.bar.create_rectangle(0, 0, w, h, fill=SURFACE_3, width=0)
        failed = self.state is not None and self.state.get("estado") == "erro"
        self.bar.create_rectangle(0, 0, w * fraction(self.state), h, fill=CRITICAL if failed else UP, width=0)

        st = self.state or {}
        self.steps_label.config(text=f"{st['passo']} de {st['total']} etapas" if st.get("total") else "")
        self.elapsed_label.config(text=f"{int(time.time() - STARTED)} s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Splash screen do app ao vivo.")
    parser.add_argument("--se-rodando", action="store_true",
                        help="Só checa: se o app já responde, abre o navegador e sai com 0; senão sai com 1.")
    parser.add_argument("--sem-navegador", action="store_true",
                        help="Não abre o navegador (reinício pelo botão do app: a página recarrega sozinha).")
    args = parser.parse_args()
    port = get_settings()["live"]["port"]
    if args.se_rodando:
        if app_responds(port):
            if not args.sem_navegador:
                open_browser(port)
            sys.exit(0)
        sys.exit(1)

    if sys.platform == "win32":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)     # nítida com escala do Windows acima de 100%
        except Exception:
            pass
    import tkinter as tk

    root = tk.Tk()
    root.title(APP_NAME)
    Splash(root, port, browser=not args.sem_navegador)
    root.mainloop()


if __name__ == "__main__":
    main()
