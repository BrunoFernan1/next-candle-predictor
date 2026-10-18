@echo off
REM Atualiza a bronze (candles fechados) a partir do MT5. O terminal MT5 precisa estar aberto.
REM Uso: update_data.bat          (incremental)
REM      update_data.bat --full   (recarrega todo o histórico)
cd /d "%~dp0.."
set PYTHONUTF8=1
venv\Scripts\python.exe -m ncp.data.update %*
