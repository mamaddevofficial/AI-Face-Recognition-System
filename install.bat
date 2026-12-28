@echo off
setlocal enableextensions
cd /d "%~dp0"
title AI Face Recognition System - Installer
echo ==============================================================
echo   AI Face Recognition System - Installation
echo ==============================================================
echo.

set "PY="
for %%V in (3.12 3.11 3.13) do (
  if not defined PY (
    py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
  )
)
if not defined PY (
  python -c "import sys; sys.exit(0 if (3,11)<=sys.version_info[:2]<=(3,13) else 1)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
  echo [ERROR] Python 3.11, 3.12 or 3.13 was not found.
  echo         Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
  pause
  exit /b 1
)
echo Using Python: %PY%

if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  %PY% -m venv .venv
  if errorlevel 1 (
    echo [ERROR] Could not create the virtual environment.
    pause
    exit /b 1
  )
)
set "VPY=%~dp0.venv\Scripts\python.exe"

echo Updating pip...
"%VPY%" -m pip install --upgrade pip >nul
echo Installing dependencies (this can take a few minutes)...
"%VPY%" -m pip install -r requirements.txt
if errorlevel 1 (
  echo [ERROR] Installing the dependencies failed. Check your internet connection and run install.bat again.
  pause
  exit /b 1
)

nvidia-smi >nul 2>&1
if not errorlevel 1 (
  echo NVIDIA GPU detected. Installing GPU acceleration ^(CUDA 12^)...
  "%VPY%" -m pip uninstall -y onnxruntime >nul 2>&1
  "%VPY%" -m pip install -r requirements-gpu.txt
  if errorlevel 1 (
    echo [WARNING] GPU packages could not be installed. Falling back to the CPU version.
    "%VPY%" -m pip uninstall -y onnxruntime-gpu >nul 2>&1
    "%VPY%" -m pip install onnxruntime
  )
) else (
  echo No NVIDIA GPU detected. The application will run on the CPU.
)

echo.
echo Downloading AI models (first installation only, about 280 MB)...
"%VPY%" main.py --prepare
if errorlevel 1 (
  echo [WARNING] The models could not be downloaded now. The application will try again on first start.
)

echo.
echo System check:
"%VPY%" main.py --diagnose
echo.
echo ==============================================================
echo   Installation finished. Start the application with run.bat
echo ==============================================================
pause
