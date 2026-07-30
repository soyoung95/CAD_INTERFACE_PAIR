@echo off
setlocal
cd /d "%~dp0\.."
set "PYTHON_EXE=D:\soyoung\conda_envs\cad_uvnet_env\python.exe"
if not exist "%PYTHON_EXE%" (
    echo ERROR: Python environment not found: %PYTHON_EXE%
    exit /b 1
)
"%PYTHON_EXE%" tools\migrate_legacy_layout.py
endlocal
