@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m rsi.cli.main ui %*
) else (
    uv run rsi ui %*
)
if errorlevel 1 pause
