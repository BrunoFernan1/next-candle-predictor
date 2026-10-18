@echo off
REM Promove uma versão a champion e marca a anterior como ex_champion. Rode start_mlflow.bat antes.
REM Uso: promote_model.bat <versão>
cd /d "%~dp0.."
set PYTHONUTF8=1
venv\Scripts\python.exe -m ncp.training.registry promote %*
