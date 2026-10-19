@echo off
REM Fase 5: rede recorrente. Rode scripts\start_mlflow.bat antes.
REM Uso: train_dl.bat --stage select | --stage walk-forward | --stage holdout
cd /d "%~dp0.."
set PYTHONUTF8=1
venv\Scripts\python.exe -m ncp.training.run_dl %*
