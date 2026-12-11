@echo off
REM Lançador do atalho da Área de Trabalho. Se o app já estiver rodando, só abre http://localhost:8000; senão mostra a
REM splash screen (ncp.live.splash: nome, versão e etapa do carregamento, que o servidor grava em data\app_inicio.json),
REM sobe o app, e a splash abre o navegador assim que ele responder.
REM As checagens usam 127.0.0.1: "localhost" tenta IPv6 (::1) primeiro e o servidor só escuta em IPv4. São feitas em
REM Python (0,7 s com o app desligado, medido em 2026-12-11; a antiga, em PowerShell, levava 3,5 s).
REM --sem-navegador: usado pelo botão "Reiniciar app" (ncp.live.restart); a splash não abre o navegador, porque a página
REM já aberta recarrega sozinha.
cd /d "%~dp0.."
title Next Candle (feche esta janela para encerrar o app)

set SPLASH_OPTS=
if /i "%~1"=="--sem-navegador" set SPLASH_OPTS=--sem-navegador

venv\Scripts\python.exe -m ncp.live.splash --se-rodando %SPLASH_OPTS%
if %errorlevel%==0 exit /b

if exist data\app_inicio.json del /q data\app_inicio.json
start "" venv\Scripts\pythonw.exe -m ncp.live.splash %SPLASH_OPTS%
call "%~dp0start_app.bat"
REM exit (sem /b) fecha a janela quando o app termina, inclusive se ela foi aberta com cmd /K (o "start" abre .bat
REM assim). Só acrescentado no fim: o cmd lê o .bat aos poucos e uma janela já aberta também lê esta linha.
exit
