@echo off
setlocal
cd /d "%~dp0"
title Indic NMT - local app

rem ---- find Python 3.10+ -------------------------------------------------------
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (
  where python >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo Python 3.10 or newer was not found.
  echo Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH", then run this again.
  pause
  exit /b 1
)

rem ---- virtual environment -------------------------------------------------------
if not exist ".venv\Scripts\python.exe" (
  echo Creating a virtual environment in .venv ...
  %PY% -m venv .venv
  if errorlevel 1 (
    echo Could not create the virtual environment.
    pause
    exit /b 1
  )
)

rem ---- requirements (only the first time) ------------------------------------------
if not exist ".venv\.deps-installed" (
  echo Installing requirements. This can take several minutes the first time ...
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 (
    echo Installing the requirements failed. Check your internet connection and try again.
    pause
    exit /b 1
  )
  echo ok> ".venv\.deps-installed"
)

rem ---- start ----------------------------------------------------------------------
".venv\Scripts\python.exe" run.py %*
pause
