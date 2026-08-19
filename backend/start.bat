@echo off
echo Starting MomentSearch backend on http://127.0.0.1:8000
cd /d "%~dp0"
call .venv\Scripts\activate
python run.py
