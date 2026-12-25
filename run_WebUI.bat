@echo off
title FaceLotus - Web UI
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] .venv not found in %~dp0
    pause
    exit /b 1
)

if not exist "scripts\web_ui.py" (
    echo [ERROR] scripts\web_ui.py not found in %~dp0
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -B scripts\web_ui.py
pause