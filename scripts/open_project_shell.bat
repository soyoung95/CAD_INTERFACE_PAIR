@echo off
call "%~dp0..\_activate_cad_env.bat"
if errorlevel 1 (
    pause
    exit /b 1
)
cd /d "%~dp0.."
title CAD_INTERFACE_PAIR - cad_uvnet_env
prompt (cad_uvnet_env) $P$G
"%CAD_PYTHON%" scripts\check_environment.py
if errorlevel 1 (
    pause
    exit /b 1
)
echo.
echo Project terminal is ready.
echo Run 01_COPY_REQUIRED_DATA_ONCE.bat first.
echo.
