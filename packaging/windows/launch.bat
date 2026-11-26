@echo off
setlocal
cd /d "%~dp0..\.."

where uv >nul 2>nul
if %errorlevel% equ 0 (
    uv run --project "%cd%" subalign %*
) else (
    if exist ".venv\Scripts\python.exe" (
        ".venv\Scripts\python.exe" -m subalign %*
    ) else (
        python -m subalign %*
    )
)
