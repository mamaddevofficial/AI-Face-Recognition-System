@echo off
setlocal enableextensions
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo The application is not installed yet. Running install.bat first...
  call install.bat
)
if /i "%~1"=="debug" (
  ".venv\Scripts\python.exe" main.py
  pause
) else (
  start "" ".venv\Scripts\pythonw.exe" main.py
)
