@echo off
REM Double-click to download real tract + PUMA boundaries (needs internet). Window stays open.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo Creating virtual environment...
    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
) else (
    .venv\Scripts\python -m pip install -q geopandas shapely
)
.venv\Scripts\python scripts\fetch_boundaries.py
echo.
pause
