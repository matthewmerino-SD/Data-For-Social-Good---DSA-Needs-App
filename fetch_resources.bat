@echo off
cd /d "%~dp0"
echo Downloading Resource Finder data (a few minutes)...
.venv\Scripts\python scripts\fetch_resources.py %*
echo.
pause
