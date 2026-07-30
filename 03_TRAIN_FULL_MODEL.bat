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

"%CAD_PYTHON%" scripts\check_interface_features.py --project_config config\project_paths.json
if errorlevel 1 exit /b 1

"%CAD_PYTHON%" scripts\train_cad_interface_pair.py --project_config config\project_paths.json --output_dir outputs\cad_interface_pair_full_v1 --epochs 60 --batch_size 8 --hidden_dim 128 --num_layers 3 --gat_heads 4 --cross_heads 4 --dropout 0.1 --lr 0.0003 --weight_decay 0.0001 --auxiliary_hidden_dim 128 --swap_probability 0.5 --threshold_metric acc --patience 10
if errorlevel 1 exit /b 1
endlocal
