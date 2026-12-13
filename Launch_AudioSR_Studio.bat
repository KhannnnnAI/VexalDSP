@echo off
chcp 65001 >nul
setlocal

set "REPO_ROOT=%~dp0"
if "%REPO_ROOT:~-1%"=="\" set "REPO_ROOT=%REPO_ROOT:~0,-1%"
set "SLN_PATH=%REPO_ROOT%\desktop_app\AudioSR.Studio.sln"
set "EXE_PATH=%REPO_ROOT%\desktop_app\AudioSR.Studio\bin\Release\net10.0\AudioSR.Studio.exe"
set "DLL_PATH=%REPO_ROOT%\desktop_app\AudioSR.Studio\bin\Release\net10.0\audiosr_ffi.dll"

if not exist "%EXE_PATH%" goto :do_build
if not exist "%DLL_PATH%" goto :do_build
goto :do_launch

:do_build
echo [AudioSR Studio Pro] Building Tri-Native Stack (Rust Core + C# Avalonia Release)...
powershell -ExecutionPolicy Bypass -File "%REPO_ROOT%\scripts\build_all.ps1"
if errorlevel 1 (
    echo [ERROR] Build failed. Check Rust / .NET 10 / Python venv installation.
    pause
    exit /b 1
)

:do_launch
set "AUDIOSR_REPO_ROOT=%REPO_ROOT%"
start "" "%EXE_PATH%"
endlocal
