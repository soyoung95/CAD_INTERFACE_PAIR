@echo off
setlocal
cd /d "%~dp0"

REM Activate environment. If this fails, activate cad_interface_pair_env manually.
call conda activate cad_interface_pair_env

python tools\preflight_check.py

set OUTDIR=outputs\uvnet_gatv2_type_fusion_full_v2_retrain

python code\gnn\train_uvnet_gatv2_type_fusion_full.py ^
  --train_pairs data\pairs\train_pairs.json ^
  --val_pairs data\pairs\validation_pairs.json ^
  --test_pairs data\pairs\test_pairs.json ^
  --graph_manifest_csv data\manifest\graph_manifest_relative.csv ^
  --output_dir %OUTDIR% ^
  --epochs 30 ^
  --batch_size 8 ^
  --lr 0.0003 ^
  --weight_decay 0.0001 ^
  --hidden_dim 128 ^
  --num_layers 3 ^
  --gat_heads 4 ^
  --cross_heads 4 ^
  --dropout 0.1 ^
  --max_faces 512 ^
  --max_edges 10000 ^
  --graph_cache_size 128 ^
  --num_workers 0 ^
  --patience 8 ^
  --threshold_metric acc ^
  --balanced_sampling ^
  --swap_probability 0.0 ^
  --seed 42

python tools\summarize_run.py --run_dir %OUTDIR% --threshold 0.5

endlocal
pause
