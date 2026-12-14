@echo off
REM Double-click to start the app (Windows). First run installs packages.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo Creating virtual environment...
    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
)
if not exist data\geo\pumas.geojson .venv\Scripts\python scripts\make_mock_boundaries.py
.venv\Scripts\python -m streamlit run app.py
