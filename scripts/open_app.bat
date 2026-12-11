@echo off
REM Lançador do atalho da Área de Trabalho. Se o app já estiver rodando, só abre http://localhost:8000; senão mostra a
REM splash screen (ncp.live.splash: nome, versão e etapa do carregamento, que o servidor grava em data\app_inicio.json),
REM sobe o app, e a splash abre o navegador assim que ele responder.
REM As checagens usam 127.0.0.1: "localhost" tenta IPv6 (::1) primeiro e o servidor só escuta em IPv4. São feitas em
REM Python (0,7 s com o app desligado, medido em 2026-12-11; a antiga, em PowerShell, levava 3,5 s).
cd /d "%~dp0.."
title Next Candle (feche esta janela para encerrar o app)

venv\Scripts\python.exe -m ncp.live.splash --se-rodando
if %errorlevel%==0 exit /b

if exist data\app_inicio.json del /q data\app_inicio.json
start "" venv\Scripts\pythonw.exe -m ncp.live.splash
call "%~dp0start_app.bat"
