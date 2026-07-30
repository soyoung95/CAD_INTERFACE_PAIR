@echo off
setlocal
cd /d "%~dp0\.."
set "PYTHON_EXE=D:\soyoung\conda_envs\cad_uvnet_env\python.exe"
"%PYTHON_EXE%" tools\check_environment.py
endlocal
