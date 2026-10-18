@echo off
REM Sobe o servidor MLflow local (UI em http://localhost:5000). Ctrl+C para parar.
cd /d "%~dp0.."
if not exist infra\mlflow\artifacts mkdir infra\mlflow\artifacts
venv\Scripts\python.exe -m mlflow server ^
    --backend-store-uri sqlite:///infra/mlflow/mlflow.db ^
    --artifacts-destination infra/mlflow/artifacts ^
    --host 127.0.0.1 ^
    --port 5000
