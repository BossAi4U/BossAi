@echo off
REM ============================================================
REM  BOSS AI MODEL V8 - local preview on a Windows laptop
REM  Double-click this file. It opens the dashboard at
REM  http://127.0.0.1:8713  (login: admin / admin123)
REM  No GPU needed. Chat answers need Ollama for Windows
REM  (https://ollama.com/download) - without it you still see
REM  the full design, the engine just reports "degraded".
REM  Close this window to stop the server.
REM ============================================================
setlocal
cd /d "%~dp0"
title BOSS AI - local preview

where python >nul 2>nul
if errorlevel 1 (
  echo.
  echo  Python is not installed. Install Python 3.10+ from https://www.python.org/downloads/
  echo  and tick "Add python.exe to PATH" during setup, then run this file again.
  echo.
  pause
  exit /b 1
)

if not exist "venv-win\Scripts\python.exe" (
  echo  Creating a Python environment - first run only...
  python -m venv venv-win
  if errorlevel 1 ( echo  Could not create venv-win & pause & exit /b 1 )
)

if not exist "venv-win\.deps-ok" (
  echo  Installing dependencies - first run only, takes a few minutes...
  "venv-win\Scripts\python.exe" -m pip install --upgrade pip
  "venv-win\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 ( echo  Dependency install failed - see the messages above & pause & exit /b 1 )
  echo ok> "venv-win\.deps-ok"
)

REM ---- local-only settings (the server listens on 127.0.0.1 only) ----
set "BOSS_HOME=%CD%"
set "BOSS_API_KEYS=boss-local-preview-key"
set "BOSS_ADMIN_USER=admin"
set "BOSS_ADMIN_PASSWORD=admin123"
set "BOSS_SERVER_HOST=127.0.0.1"
set "BOSS_SERVER_PORT=8713"
set "BOSS_GPU_ENABLED=false"
set "BOSS_AUTOPILOT_ENABLED=false"
set "BOSS_LOGGING_JSON=false"
set "PYTHONIOENCODING=utf-8"

echo.
echo  ==========================================================
echo    Dashboard : http://127.0.0.1:8713/dashboard
echo    Username  : admin
echo    Password  : admin123
echo    Close this window to stop the server.
echo  ==========================================================
echo.

REM open the browser a few seconds after the server starts
start "" /min cmd /c "timeout /t 8 /nobreak >nul & start "" http://127.0.0.1:8713/dashboard"

"venv-win\Scripts\python.exe" -m app.main

echo.
echo  The server stopped. If it was an error, the reason is printed above.
pause
