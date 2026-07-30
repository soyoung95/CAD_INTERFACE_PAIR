@echo off
rem Keep environment variables available to the caller. Do not use SETLOCAL here.
set "CAD_ENV_NAME=cad_uvnet_env"
set "CAD_ENV_ROOT=D:\soyoung\conda_envs\cad_uvnet_env"
set "CAD_PYTHON=%CAD_ENV_ROOT%\python.exe"

if not exist "%CAD_PYTHON%" (
    echo.
    echo [ERROR] Environment Python was not found:
    echo         %CAD_PYTHON%
    echo.
    exit /b 1
)

rem Make DLLs and command-line tools from the environment available.
set "CONDA_DEFAULT_ENV=%CAD_ENV_NAME%"
set "CONDA_PREFIX=%CAD_ENV_ROOT%"
set "PATH=%CAD_ENV_ROOT%;%CAD_ENV_ROOT%\Scripts;%CAD_ENV_ROOT%\Library\bin;%CAD_ENV_ROOT%\Library\usr\bin;%PATH%"

"%CAD_PYTHON%" -c "import sys; assert sys.executable.lower() == r'%CAD_PYTHON%'.lower(), sys.executable" >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Failed to execute the cad_uvnet_env Python.
    exit /b 1
)
exit /b 0
