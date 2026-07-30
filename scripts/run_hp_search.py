from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from project_utils import load_project_config


SEARCH_CONFIGS = [
    {
        "name": "h128_l3_lr3e4_d01_aux128",
        "hidden_dim": 128,
        "num_layers": 3,
        "gat_heads": 4,
        "cross_heads": 4,
        "dropout": 0.1,
        "lr": 3e-4,
        "auxiliary_hidden_dim": 128,
    },
    {
        "name": "h128_l3_lr1e4_d02_aux256",
        "hidden_dim": 128,
        "num_layers": 3,
        "gat_heads": 4,
        "cross_heads": 4,
        "dropout": 0.2,
        "lr": 1e-4,
        "auxiliary_hidden_dim": 256,
    },
    {
        "name": "h128_l4_lr3e4_d02_aux256",
        "hidden_dim": 128,
        "num_layers": 4,
        "gat_heads": 4,
        "cross_heads": 4,
        "dropout": 0.2,
        "lr": 3e-4,
        "auxiliary_hidden_dim": 256,
    },
    {
        "name": "h256_l3_lr1e4_d02_aux256",
        "hidden_dim": 256,
        "num_layers": 3,
        "gat_heads": 8,
        "cross_heads": 8,
        "dropout": 0.2,
        "lr": 1e-4,
        "auxiliary_hidden_dim": 256,
    },
    {
        "name": "h256_l4_lr1e4_d03_aux256",
        "hidden_dim": 256,
        "num_layers": 4,
        "gat_heads": 8,
        "cross_heads": 8,
        "dropout": 0.3,
        "lr": 1e-4,
        "auxiliary_hidden_dim": 256,
    },
]


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run architecture and optimization tuning without seed sweeps."
    )
    parser.add_argument(
        "--project_config",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "config" / "project_paths.json",
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()

    script_path = Path(__file__).with_name("train_cad_interface_pair.py")
    project_config, _ = load_project_config(args.project_config)
    output_root = Path(project_config["output_root"]) / "hp_search"

    for config in SEARCH_CONFIGS:
        output_dir = output_root / config["name"]
        command = [
            sys.executable,
            str(script_path),
            "--project_config",
            str(args.project_config),
            "--output_dir",
            str(output_dir),
            "--epochs",
            str(args.epochs),
            "--batch_size",
            str(args.batch_size),
            "--hidden_dim",
            str(config["hidden_dim"]),
            "--num_layers",
            str(config["num_layers"]),
            "--gat_heads",
            str(config["gat_heads"]),
            "--cross_heads",
            str(config["cross_heads"]),
            "--dropout",
            str(config["dropout"]),
            "--lr",
            str(config["lr"]),
            "--auxiliary_hidden_dim",
            str(config["auxiliary_hidden_dim"]),
        ]
        print("=" * 100)
        print(f"Running hyperparameter configuration: {config['name']}")
        print(" ".join(command))
        print("=" * 100)
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
