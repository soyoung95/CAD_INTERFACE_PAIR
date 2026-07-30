@echo off
setlocal
cd /d "%~dp0"
call conda activate cad_interface_pair_env
python tools\preflight_check.py
python tools\check_reference_metrics.py
endlocal
pause
