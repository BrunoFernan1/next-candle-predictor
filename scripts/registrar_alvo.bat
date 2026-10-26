@echo off
REM Registra um alvo aprovado no holdout (alias challenger). Rode scripts\start_mlflow.bat antes.
REM Uso: registrar_alvo.bat --alvo candle_n1   (depois: promote_model.bat <versao> --alvo candle_n1)
REM Com grupos de features aprovados no holdout x controle: registrar_alvo.bat --alvo candle_n123 --grupos barras
cd /d "%~dp0.."
set PYTHONUTF8=1
venv\Scripts\python.exe -m ncp.training.target_register %*
