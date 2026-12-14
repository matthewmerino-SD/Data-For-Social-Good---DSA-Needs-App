@echo off
cd /d "%~dp0"
.venv\Scripts\python scripts\fetch_puma_names.py
echo.
pause
