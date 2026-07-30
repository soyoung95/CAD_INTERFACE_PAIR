@echo off
setlocal

REM Run these commands one at a time from D:\soyoung\CAD_INTERFACE_PAIR
REM Stop after the full experiment and verify that the baseline is reproduced.

python train_ablation.py --experiment full
REM python train_ablation.py --experiment no_input_features
REM python train_ablation.py --experiment no_edge_path
REM python train_ablation.py --experiment no_cross_attention
REM python train_ablation.py --experiment no_balanced_sampling
REM python compare_ablation.py --root outputs\cad_interface_pair_ablation_v1

endlocal
