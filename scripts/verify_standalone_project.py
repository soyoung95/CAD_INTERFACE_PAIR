from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from project_utils import load_project_config


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify that CAD_INTERFACE_PAIR has no external data-path dependencies."
    )
    parser.add_argument(
        "--project_config",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "config" / "project_paths.json",
    )
    args = parser.parse_args()

    config, project_root = load_project_config(args.project_config)
    errors: list[str] = []

    required_paths = {
        "train_pairs": Path(config["train_pairs"]),
        "val_pairs": Path(config["val_pairs"]),
        "test_pairs": Path(config["test_pairs"]),
        "graph_manifest_csv": Path(config["graph_manifest_csv"]),
        "interface_feature_dir": Path(config["interface_feature_dir"]),
        "output_root": Path(config["output_root"]),
    }

    baseline_checkpoint_raw = str(config.get("baseline_checkpoint", "")).strip()
    if baseline_checkpoint_raw:
        required_paths["baseline_checkpoint"] = Path(baseline_checkpoint_raw)

    for name, path in required_paths.items():
        try:
            path.resolve().relative_to(project_root.resolve())
        except ValueError:
            errors.append(f"External path detected for {name}: {path}")
        if name in {"interface_feature_dir", "output_root"}:
            if not path.exists():
                path.mkdir(parents=True, exist_ok=True)
        elif not path.exists():
            errors.append(f"Missing required path for {name}: {path}")

    pair_body_ids: set[str] = set()
    pair_counts: dict[str, int] = {}
    for split_name, config_key in [
        ("train", "train_pairs"),
        ("validation", "val_pairs"),
        ("test", "test_pairs"),
    ]:
        path = Path(config[config_key])
        if not path.exists():
            continue
        rows = load_json(path)
        if not isinstance(rows, list):
            errors.append(f"Pair file is not a list: {path}")
            continue
        pair_counts[split_name] = len(rows)
        for row in rows:
            body_one = str(row.get("body_one", "")).strip()
            body_two = str(row.get("body_two", "")).strip()
            if body_one:
                pair_body_ids.add(body_one)
            if body_two:
                pair_body_ids.add(body_two)

    manifest_path = Path(config["graph_manifest_csv"])
    manifest_body_ids: set[str] = set()
    graph_count = 0
    total_graph_bytes = 0
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            fieldnames = reader.fieldnames or []
            if "graph_path" not in fieldnames:
                errors.append(f"graph_path column is missing: {manifest_path}")
            if "body_id" not in fieldnames:
                errors.append(f"body_id column is missing: {manifest_path}")
            if "graph_path" in fieldnames and "body_id" in fieldnames:
                for row in reader:
                    body_id = str(row.get("body_id", "")).strip()
                    raw_graph_path = str(row.get("graph_path", "")).strip()
                    graph_path = Path(raw_graph_path)
                    if not graph_path.is_absolute():
                        graph_path = (manifest_path.parent / graph_path).resolve()
                    try:
                        graph_path.relative_to(project_root.resolve())
                    except ValueError:
                        errors.append(f"External graph path detected: {graph_path}")
                        continue
                    if not graph_path.exists():
                        errors.append(f"Missing graph tensor: {graph_path}")
                        continue
                    if not body_id:
                        errors.append(f"Empty body_id for graph tensor: {graph_path}")
                        continue
                    if body_id in manifest_body_ids:
                        errors.append(f"Duplicate body_id in manifest: {body_id}")
                        continue
                    manifest_body_ids.add(body_id)
                    graph_count += 1
                    total_graph_bytes += graph_path.stat().st_size

    missing_manifest_ids = sorted(pair_body_ids - manifest_body_ids)
    if missing_manifest_ids:
        errors.append(
            f"{len(missing_manifest_ids)} pair body IDs are absent from the local manifest. "
            f"Sample: {missing_manifest_ids[:20]}"
        )

    print("=" * 100)
    print("CAD_INTERFACE_PAIR STANDALONE VERIFICATION")
    print("=" * 100)
    print(f"Project root         : {project_root}")
    print(f"Train pair rows      : {pair_counts.get('train', 0)}")
    print(f"Validation pair rows : {pair_counts.get('validation', 0)}")
    print(f"Test pair rows       : {pair_counts.get('test', 0)}")
    print(f"Unique pair bodies   : {len(pair_body_ids)}")
    print(f"Local graph tensors  : {graph_count}")
    print(f"Local graph size     : {total_graph_bytes / (1024 ** 3):.3f} GiB")
    print(f"External dependencies: {sum('External' in error for error in errors)}")

    if errors:
        print("-" * 100)
        for error in errors[:100]:
            print(f"ERROR: {error}")
        if len(errors) > 100:
            print(f"... {len(errors) - 100} additional errors omitted")
        print("=" * 100)
        print("VERIFICATION STATUS  : FAILED")
        print("=" * 100)
        raise SystemExit(1)

    print("=" * 100)
    print("VERIFICATION STATUS  : OK")
    print("The project can run without reading data from cad_uvnet_pair.")
    print("=" * 100)


if __name__ == "__main__":
    main()
