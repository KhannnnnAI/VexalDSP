@echo off
chcp 65001 >nul
setlocal
set "REPO_ROOT=%~dp0"
if "%REPO_ROOT:~-1%"=="\" set "REPO_ROOT=%REPO_ROOT:~0,-1%"
echo [VexalDSP] Starting Causal Stem Trainer Studio UI on http://127.0.0.1:8765 ...
"%REPO_ROOT%\venv\Scripts\python.exe" "%REPO_ROOT%\scripts\realtime_stem_model\trainer_ui.py"
pause
