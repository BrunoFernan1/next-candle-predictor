@echo off
REM Promove uma versão a champion e marca a anterior como ex_champion. Rode start_mlflow.bat antes.
REM Uso: promote_model.bat <versão>   (modelo de direção)
REM      promote_model.bat <versão> --alvo candle_n1   (formato do candle)
cd /d "%~dp0.."
set PYTHONUTF8=1
venv\Scripts\python.exe -m ncp.training.registry promote %*
