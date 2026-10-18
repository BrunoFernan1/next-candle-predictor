@echo off
REM Recalcula features + targets a partir da bronze e grava features_ger40_h1 (inspeção).
cd /d "%~dp0.."
set PYTHONUTF8=1
venv\Scripts\python.exe -m ncp.features.build %*
