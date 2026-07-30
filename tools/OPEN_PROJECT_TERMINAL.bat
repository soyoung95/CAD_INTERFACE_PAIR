@echo off
setlocal
cd /d "%~dp0\.."
set "PATH=D:\soyoung\conda_envs\cad_uvnet_env;%PATH%"
set "CONDA_DEFAULT_ENV=cad_uvnet_env"
cmd /k "title CAD_INTERFACE_PAIR && prompt (cad_uvnet_env) $P$G"
