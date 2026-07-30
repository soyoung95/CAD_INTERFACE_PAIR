@echo off
setlocal
cd /d "%~dp0\.."
set "PYTHON_EXE=D:\soyoung\conda_envs\cad_uvnet_env\python.exe"
"%PYTHON_EXE%" train.py --epochs 60 --batch_size 8 --hidden_dim 128 --num_layers 3 --gat_heads 4 --cross_heads 4 --dropout 0.1 --lr 0.0003 --weight_decay 0.0001 --auxiliary_hidden_dim 128 --swap_probability 0.5 --pooling_type mean --threshold_metric acc --patience 10
endlocal
