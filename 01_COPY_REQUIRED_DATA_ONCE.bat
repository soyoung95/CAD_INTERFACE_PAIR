@echo off
setlocal
cd /d "%~dp0"
call "_activate_cad_env.bat"
if errorlevel 1 exit /b 1

echo [Python] %CAD_PYTHON%
"%CAD_PYTHON%" scripts\check_environment.py
if errorlevel 1 exit /b 1

"%CAD_PYTHON%" scripts\setup_standalone_project.py --source_root D:\soyoung\cad_uvnet_pair
if errorlevel 1 exit /b 1

"%CAD_PYTHON%" scripts\ensure_local_manifest.py --project_config config\project_paths.json
if errorlevel 1 exit /b 1

"%CAD_PYTHON%" scripts\verify_standalone_project.py --project_config config\project_paths.json
if errorlevel 1 exit /b 1

echo.
echo Standalone project setup completed.
echo All graph paths now point inside CAD_INTERFACE_PAIR.
endlocal
