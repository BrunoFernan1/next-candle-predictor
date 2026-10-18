@echo off
REM Fase 3: walk-forward + holdout das linhas de base. Rode scripts\start_mlflow.bat antes.
REM Uso: train_baselines.bat --stage walk-forward
REM      train_baselines.bat --stage holdout
cd /d "%~dp0.."
set PYTHONUTF8=1
venv\Scripts\python.exe -m ncp.training.run_baselines %*
