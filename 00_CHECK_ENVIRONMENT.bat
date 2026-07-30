@echo off
setlocal
cd /d "%~dp0"
call "_activate_cad_env.bat"
if errorlevel 1 exit /b 1
"%CAD_PYTHON%" scripts\check_environment.py
if errorlevel 1 exit /b 1
endlocal
