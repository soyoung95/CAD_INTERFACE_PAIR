# CAD Interface Pair Ablation Study

## Scientific rule

All experiments use the same train/validation/test pair files, seed, hyperparameters, threshold-selection rule, and evaluation code. Each preset changes only one option.

| Experiment | Changed option | Meaning |
|---|---|---|
| `full` | None | Full model baseline |
| `no_input_features` | `use_type_features=False` | Removes `x` and `edge_attr` auxiliary/type/statistical features while retaining raw face and edge UV grids |
| `no_edge_path` | `use_edge_path=False` | Removes the edge-grid CNN and edge attributes from GATv2 message passing |
| `no_cross_attention` | `use_cross_attention=False` | Removes bidirectional part-to-part cross-attention |
| `no_balanced_sampling` | `balanced_sampling=False` | Replaces weighted class-balanced sampling with ordinary shuffled sampling |

## Files to copy

Copy these files into `D:\soyoung\CAD_INTERFACE_PAIR`:

- `train_ablation.py`
- `compare_ablation.py`
- `args\ablation_study.json`
- `run_ablation_one_by_one.bat`

The script also reads the current project files:

- `args\project_paths.json`
- `args\train_full.json`

`args\project_paths.json` must contain `pair_index_dir` and `graph_dir`.

## Run order

Run the full baseline first:

```bat
python train_ablation.py --experiment full
```

Do not interpret the remaining ablations until the full run reproduces the current result closely. The script blocks non-full experiments when the reproduced accuracy differs from 0.6748 by more than 0.015. The current reference is:

- Test accuracy selected: `0.6748`
- Test F1 selected: `0.6901`
- Test AUC: `0.7529`
- Assembly Hit@1: `0.8755`

Then run one experiment at a time:

```bat
python train_ablation.py --experiment no_input_features
python train_ablation.py --experiment no_edge_path
python train_ablation.py --experiment no_cross_attention
python train_ablation.py --experiment no_balanced_sampling
```

After all runs:

```bat
python compare_ablation.py --root outputs\cad_interface_pair_ablation_v1
```

The comparison table is saved as:

```text
outputs\cad_interface_pair_ablation_v1\ablation_summary.csv
```

## Output structure

```text
outputs\cad_interface_pair_ablation_v1\
├─ full\
├─ no_input_features\
├─ no_edge_path\
├─ no_cross_attention\
├─ no_balanced_sampling\
└─ ablation_summary.csv
```

Each experiment directory contains:

- `resolved_config.json`
- `data_files.json`
- `training_history.csv`
- `train_predictions.csv`
- `validation_predictions.csv`
- `test_predictions.csv`
- `final_metrics.json`
- `checkpoints\best_model.pt`
- `checkpoints\latest_model.pt`
- optional epoch checkpoints

## Interpretation

Use the difference from `full` as the contribution estimate of the removed component. For example, if `no_cross_attention` accuracy is lower than `full`, the performance difference supports the contribution of cross-attention under the fixed experimental setting.

Do not claim causality from a single result if the `full` run fails to reproduce the current baseline. In that case, compare implementation details before using the ablation values in the thesis.
