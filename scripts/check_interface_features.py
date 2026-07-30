from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from project_utils import load_project_config


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate interface feature files.")
    parser.add_argument(
        "--project_config",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "config" / "project_paths.json",
    )
    args = parser.parse_args()

    project, project_root = load_project_config(args.project_config)
    feature_dir = Path(project["interface_feature_dir"])
    filenames = {
        "train": "train_interface_features.npz",
        "validation": "validation_interface_features.npz",
        "test": "test_interface_features.npz",
    }

    reference_names: list[str] | None = None
    print("=" * 100)
    print("INTERFACE FEATURE VALIDATION")
    print(f"Project root             : {project_root}")
    print("=" * 100)
    for split, filename in filenames.items():
        path = feature_dir / filename
        archive = np.load(path, allow_pickle=False)
        features = archive["features"]
        names = archive["feature_names"].astype(str).tolist()
        labels = archive["labels"]
        stable_keys = archive["stable_keys"].astype(str)

        if features.ndim != 2:
            raise ValueError(f"Invalid feature matrix for {split}: {features.shape}")
        if not np.isfinite(features).all():
            raise ValueError(f"Non-finite features found for {split}")
        if features.shape[0] != labels.shape[0] or features.shape[0] != stable_keys.shape[0]:
            raise ValueError(f"Row count mismatch for {split}")
        if reference_names is None:
            reference_names = names
        elif names != reference_names:
            raise ValueError(f"Feature name mismatch for {split}")
        if any("label" in name.lower() for name in names):
            raise ValueError(f"Label-derived feature name found for {split}")

        print(
            f"{split:10s} | rows={features.shape[0]:6d} | "
            f"dim={features.shape[1]:4d} | pos={int((labels == 1).sum()):6d} | "
            f"neg={int((labels == 0).sum()):6d}"
        )

    assert reference_names is not None
    rank_count = sum(name.startswith("rank_") for name in reference_names)
    print("-" * 100)
    print(f"Feature dimension       : {len(reference_names)}")
    print(f"Assembly rank features  : {rank_count}")
    print("Label-derived features  : 0")
    print("Validation status       : OK")
    print("=" * 100)


if __name__ == "__main__":
    main()
