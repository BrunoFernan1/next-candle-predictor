@echo off
REM Lançador do atalho da Área de Trabalho: sobe o app (se ainda não estiver rodando)
REM e abre http://localhost:8000 no navegador assim que ele responder.
REM As checagens usam 127.0.0.1: "localhost" tenta IPv6 (::1) primeiro e o servidor só escuta em IPv4.
cd /d "%~dp0.."
title Next Candle (feche esta janela para encerrar o app)

powershell -NoProfile -Command "try { Invoke-WebRequest http://127.0.0.1:8000/api/meta -UseBasicParsing -TimeoutSec 2 | Out-Null; exit 0 } catch { exit 1 }"
if %errorlevel%==0 (
    start "" http://localhost:8000
    exit /b
)

REM /min (e não /b): a espera roda na PRÓPRIA janela; com /b ela compartilharia este console
REM e o -WindowStyle Hidden ocultaria também a janela do servidor.
start "" /min powershell -NoProfile -WindowStyle Hidden -Command "for ($i = 0; $i -lt 90; $i++) { try { Invoke-WebRequest http://127.0.0.1:8000/api/meta -UseBasicParsing -TimeoutSec 2 | Out-Null; Start-Process 'http://localhost:8000'; break } catch { Start-Sleep -Seconds 1 } }"
call "%~dp0start_app.bat"
