@echo off
setlocal
cd /d "%~dp0"
call "_activate_cad_env.bat"
if errorlevel 1 exit /b 1

echo [Python] %CAD_PYTHON%
"%CAD_PYTHON%" scripts\check_environment.py
if errorlevel 1 exit /b 1

"%CAD_PYTHON%" scripts\ensure_local_manifest.py --project_config config\project_paths.json
if errorlevel 1 exit /b 1

"%CAD_PYTHON%" scripts\audit_graph_schema.py --project_config config\project_paths.json --max_graphs 0
if errorlevel 1 exit /b 1
endlocal
