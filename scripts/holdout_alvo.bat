@echo off
REM Holdout (UMA vez) de um alvo alternativo de [targets.<nome>]: walk-forward mensal dentro do holdout.
REM Rode scripts\start_mlflow.bat antes. Uso: holdout_alvo.bat --alvo candle_n1
REM Grupos de features x controle (UMA vez por alvo e grupos): holdout_alvo.bat --alvo candle_n123 --grupos barras
cd /d "%~dp0.."
set PYTHONUTF8=1
venv\Scripts\python.exe -m ncp.training.target_holdout %*
