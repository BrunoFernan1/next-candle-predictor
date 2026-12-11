"""Botão "Reiniciar app" do cabeçalho (POST /api/restart): abre o app de novo, como o atalho, depois que este terminar.

O servidor chama `spawn(pid)`: um processo separado e sem janela (`pythonw -m ncp.live.restart <pid>`) espera o app
atual terminar (o servidor se encerra logo depois de responder; a janela antiga do cmd fecha sozinha com o `exit` do
fim do open_app.bat) e então roda scripts\\open_app.bat --sem-navegador numa janela nova do cmd, MINIMIZADA: splash
com as etapas do carregamento e o app de novo, sem abrir outra aba no navegador (a página recarrega sozinha).
Só biblioteca padrão (roda antes de qualquer import pesado).
"""
import ctypes
import subprocess
import sys
from pathlib import Path

from ncp.config import PROJECT_ROOT

OPEN_APP = Path("scripts") / "open_app.bat"     # relativo a PROJECT_ROOT (cwd do processo): sem espaços na linha
WAIT_EXIT_S = 90                # mesmo limite da splash screen e da página


def wait_exit(pid: int, timeout_s: float = WAIT_EXIT_S) -> bool:
    """Espera o processo `pid` terminar; True se terminou (ou já não existia) dentro do limite."""
    synchronize, wait_object_0 = 0x00100000, 0
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(synchronize, False, int(pid))
    if not handle:
        return True
    try:
        return kernel32.WaitForSingleObject(handle, int(timeout_s * 1000)) == wait_object_0
    finally:
        kernel32.CloseHandle(handle)


def relaunch_command() -> list[str]:
    """`start "título" /min cmd /c ...`: janela nova minimizada que fecha quando o app termina (com um .bat direto, o
    `start` usa cmd /K e a janela ficava aberta depois do app; conferido em `start /?` e no Gerenciador de Tarefas)."""
    return ["cmd", "/c", "start", "Next Candle", "/min", "cmd", "/c", str(OPEN_APP), "--sem-navegador"]


def spawn(pid: int) -> subprocess.Popen:
    """Dispara o processo que reabre o app quando `pid` terminar (desligado deste: sobrevive ao fim do servidor)."""
    pythonw = Path(sys.executable).with_name("pythonw.exe")
    exe = pythonw if pythonw.exists() else Path(sys.executable)
    flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    return subprocess.Popen([str(exe), "-m", "ncp.live.restart", str(pid)], cwd=PROJECT_ROOT,
                            creationflags=flags, close_fds=True)


def main() -> None:
    pid = int(sys.argv[1])
    wait_exit(pid)      # se não terminar no limite, o open_app.bat vê o app ainda rodando e não abre outro
    subprocess.Popen(relaunch_command(), cwd=PROJECT_ROOT, creationflags=subprocess.CREATE_NO_WINDOW)


if __name__ == "__main__":
    main()
