@echo off
title Second Look
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo First time here: follow "Run it" in README.md, then open this again.
  pause & exit /b 1
)
echo Second Look is opening in your browser. Close this window to stop it.
".venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1
if errorlevel 1 pause
