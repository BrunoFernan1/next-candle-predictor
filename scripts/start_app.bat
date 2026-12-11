@echo off
REM Sobe o app ao vivo em http://localhost:8000 (MT5 aberto). Ctrl+C para parar.
REM O MLflow é opcional: se estiver desligado, o app usa a cópia local do champion.
REM ncp.live.startup grava as etapas do carregamento em data\app_inicio.json (splash screen do open_app.bat).
cd /d "%~dp0.."
set PYTHONUTF8=1
echo App em http://localhost:8000  (Ctrl+C para parar)
venv\Scripts\python.exe -m ncp.live.startup
