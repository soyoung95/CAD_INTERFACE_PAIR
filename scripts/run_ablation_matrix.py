from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


EXPERIMENTS = [
    ("full", []),
    ("no_auxiliary", ["--ablate_no_auxiliary"]),
    ("no_cross_attention", ["--ablate_no_cross_attention"]),
    ("no_edge_path", ["--ablate_no_edge_path"]),
    ("no_grid_cnn", ["--ablate_no_grid_cnn"]),
    ("max_pooling", ["--pooling_type", "max"]),
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the professor-required ablation matrix sequentially."
    )
    parser.add_argument(
        "--project_config",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "config" / "project_paths.json",
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--gat_heads", type=int, default=4)
    parser.add_argument("--cross_heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--auxiliary_hidden_dim", type=int, default=128)
    args = parser.parse_args()

    script_path = Path(__file__).with_name("train_cad_interface_pair.py")
    project_root = script_path.parent.parent
    project_config = args.project_config
    if not project_config.is_absolute():
        project_config = (project_root / project_config).resolve()

    for experiment_name, extra_args in EXPERIMENTS:
        output_dir = project_root / "outputs" / f"ablation_{experiment_name}"
        command = [
            sys.executable,
            str(script_path),
            "--project_config",
            str(project_config),
            "--output_dir",
            str(output_dir),
            "--epochs",
            str(args.epochs),
            "--batch_size",
            str(args.batch_size),
            "--hidden_dim",
            str(args.hidden_dim),
            "--num_layers",
            str(args.num_layers),
            "--gat_heads",
            str(args.gat_heads),
            "--cross_heads",
            str(args.cross_heads),
            "--dropout",
            str(args.dropout),
            "--lr",
            str(args.lr),
            "--auxiliary_hidden_dim",
            str(args.auxiliary_hidden_dim),
            *extra_args,
        ]
        print("=" * 100)
        print(f"Running ablation: {experiment_name}")
        print(" ".join(command))
        print("=" * 100)
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
