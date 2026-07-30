@echo off
setlocal
cd /d "%~dp0\.."
set "PYTHON_EXE=D:\soyoung\conda_envs\cad_uvnet_env\python.exe"
"%PYTHON_EXE%" train.py --dry_run --batch_size 2
endlocal
