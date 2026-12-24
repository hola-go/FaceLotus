@echo off
title FaceLotus - Check for Updates
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] .venv not found! Run setup.bat first.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -B scripts\update_all.py
echo.
pause
