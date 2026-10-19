@echo off
REM Retreino mensal do champion: atualiza dados (MT5 aberto), mini walk-forward e registra challenger.
REM Rode scripts\start_mlflow.bat antes. Promoção continua manual (promote_model.bat).
REM Uso: retrain.bat [--force] [--sem-atualizar]
cd /d "%~dp0.."
set PYTHONUTF8=1
venv\Scripts\python.exe -m ncp.training.retrain %*
