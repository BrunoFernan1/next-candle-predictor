@echo off
REM Retenção de modelos: simula por padrão; use --apply para apagar. Rode start_mlflow.bat antes.
cd /d "%~dp0.."
set PYTHONUTF8=1
venv\Scripts\python.exe -m ncp.training.registry cleanup %*
