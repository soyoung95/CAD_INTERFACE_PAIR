@echo off
setlocal
cd /d "%~dp0"
call "_activate_cad_env.bat"
if errorlevel 1 exit /b 1

echo [Python] %CAD_PYTHON%
"%CAD_PYTHON%" scripts\repair_local_manifest.py --project_config config\project_paths.json
if errorlevel 1 exit /b 1

"%CAD_PYTHON%" scripts\verify_standalone_project.py --project_config config\project_paths.json
if errorlevel 1 exit /b 1

echo.
echo Local manifest repair and standalone verification completed.
endlocal
