@echo off
REM Laboratorio de features: grupos novos x controle (features atuais). Rode scripts\start_mlflow.bat antes.
REM Uso: lab.bat --experimentos medias diario medias+diario
cd /d "%~dp0.."
set PYTHONUTF8=1
venv\Scripts\python.exe -m ncp.training.lab %*
