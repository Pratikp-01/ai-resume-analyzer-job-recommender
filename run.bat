@echo off
title AI Resume Analyzer & Job Recommendation System (Pro)
cd /d "%~dp0"
echo ============================================================
echo   AI Resume Analyzer ^& Job Recommendation System (Pro)
echo ============================================================
if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        py -m venv .venv
    )
)
call .venv\Scripts\activate.bat
echo [2/3] Installing required packages...
python -m pip install -q --upgrade pip
pip install -q -r requirements.txt
echo [3/3] Starting application...
streamlit run app.py
pause
