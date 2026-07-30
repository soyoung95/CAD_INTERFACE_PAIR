from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def resolve_manifest_path(raw_path: str, manifest_path: Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path.resolve()
    return (manifest_path.parent / path).resolve()


def is_inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def print_section(title: str) -> None:
    print("=" * 100)
    print(title)
    print("=" * 100)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    errors: list[str] = []
    warnings: list[str] = []

    print_section("CAD_INTERFACE_PAIR PROJECT VERIFICATION")
    print(f"Project root          : {project_root}")
    print(f"Python executable     : {sys.executable}")
    print(f"Torch                 : {torch.__version__}")
    print(f"CUDA available        : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU                   : {torch.cuda.get_device_name(0)}")
    print("-" * 100)

    required_dirs = [
        "args",
        "data",
        "datasets",
        "evaluation",
        "geometry",
        "models",
        "outputs",
        "pretrained",
        "tools",
        "training",
        "utils",
    ]
    required_code_files = [
        "datasets/__init__.py",
        "datasets/graph_store.py",
        "datasets/pair_dataset.py",
        "geometry/__init__.py",
        "geometry/interface_features.py",
        "models/__init__.py",
        "models/grid_cnn.py",
        "models/encoder.py",
        "models/pooling.py",
        "models/cad_interface_pair.py",
        "training/__init__.py",
        "training/loaders.py",
        "training/train_full.py",
        "evaluation/__init__.py",
        "evaluation/metrics.py",
        "utils/__init__.py",
        "utils/io.py",
        "utils/paths.py",
        "utils/seed.py",
        "utils/manifest.py",
        "tools/__init__.py",
        "tools/audit_graph_schema.py",
        "tools/verify_project.py",
    ]

    required_root_files = [
        "train.py",
        "verify.py",
        "evaluate.py",
        "build_interface_features.py",
        "audit_graphs.py",
        "README.md",
        "requirements.txt",
    ]

    for relative in required_dirs:
        path = project_root / relative
        if not path.is_dir():
            errors.append(f"Missing directory: {path}")

    for relative in required_root_files:
        path = project_root / relative
        if not path.is_file():
            errors.append(f"Missing root file: {path}")

    for relative in required_code_files:
        path = project_root / relative
        if not path.is_file():
            errors.append(f"Missing code module: {path}")

    pair_paths = {
        "train": project_root / "data" / "pairs" / "train_pairs.json",
        "validation": project_root / "data" / "pairs" / "validation_pairs.json",
        "test": project_root / "data" / "pairs" / "test_pairs.json",
    }

    split_rows: dict[str, int] = {}
    split_labels: dict[str, Counter[int]] = {}
    pair_body_ids: set[str] = set()

    for split, path in pair_paths.items():
        if not path.is_file():
            errors.append(f"Missing pair file: {path}")
            continue

        rows = load_json(path)
        if not isinstance(rows, list):
            errors.append(f"Pair file is not a JSON list: {path}")
            continue

        split_rows[split] = len(rows)
        labels: Counter[int] = Counter()
        for row in rows:
            body_one = str(row.get("body_one", "")).strip()
            body_two = str(row.get("body_two", "")).strip()
            if body_one:
                pair_body_ids.add(body_one)
            if body_two:
                pair_body_ids.add(body_two)
            try:
                label = int(row.get("label"))
            except (TypeError, ValueError):
                continue
            labels[label] += 1
        split_labels[split] = labels

    manifest_path = project_root / "data" / "manifest" / "graph_manifest.csv"
    manifest_body_ids: set[str] = set()
    graph_paths: list[Path] = []
    external_paths: list[Path] = []
    duplicate_body_ids: set[str] = set()

    if not manifest_path.is_file():
        errors.append(f"Missing graph manifest: {manifest_path}")
    else:
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            columns = reader.fieldnames or []
            if "body_id" not in columns:
                errors.append(f"body_id column not found in manifest: {manifest_path}")
            if "graph_path" not in columns:
                errors.append(f"graph_path column not found in manifest: {manifest_path}")

            for row in reader:
                body_id = str(row.get("body_id", "")).strip()
                raw_graph_path = str(row.get("graph_path", "")).strip()
                if not body_id or not raw_graph_path:
                    continue
                if body_id in manifest_body_ids:
                    duplicate_body_ids.add(body_id)
                manifest_body_ids.add(body_id)

                graph_path = resolve_manifest_path(raw_graph_path, manifest_path)
                graph_paths.append(graph_path)
                if not is_inside(graph_path, project_root):
                    external_paths.append(graph_path)

    if duplicate_body_ids:
        errors.append(
            f"Duplicate body_id values in manifest: {len(duplicate_body_ids)}"
        )

    missing_body_ids = sorted(pair_body_ids - manifest_body_ids)
    if missing_body_ids:
        errors.append(
            f"Pair body IDs absent from manifest: {len(missing_body_ids)}; "
            f"sample={missing_body_ids[:10]}"
        )

    missing_graph_files = [path for path in graph_paths if not path.is_file()]
    if missing_graph_files:
        errors.append(
            f"Missing local graph files: {len(missing_graph_files)}; "
            f"sample={[str(path) for path in missing_graph_files[:5]]}"
        )

    if external_paths:
        errors.append(
            f"External graph paths found: {len(external_paths)}; "
            f"sample={[str(path) for path in external_paths[:5]]}"
        )

    graph_schema: dict[str, Any] = {}
    if graph_paths and not missing_graph_files:
        sample_path = graph_paths[0]
        try:
            graph = torch.load(sample_path, map_location="cpu", weights_only=False)
            required_graph_keys = [
                "face_uv_grid",
                "edge_u_grid",
                "edge_index",
                "x",
                "edge_attr",
            ]
            for key in required_graph_keys:
                if not hasattr(graph, key):
                    errors.append(f"Sample graph missing key '{key}': {sample_path}")

            if all(hasattr(graph, key) for key in required_graph_keys):
                graph_schema = {
                    "face_uv_grid": tuple(graph.face_uv_grid.shape),
                    "edge_u_grid": tuple(graph.edge_u_grid.shape),
                    "edge_index": tuple(graph.edge_index.shape),
                    "x": tuple(graph.x.shape),
                    "edge_attr": tuple(graph.edge_attr.shape),
                }

                if graph.face_uv_grid.ndim != 4 or tuple(graph.face_uv_grid.shape[1:]) != (10, 10, 7):
                    errors.append(
                        f"Invalid face_uv_grid shape in sample: {tuple(graph.face_uv_grid.shape)}"
                    )
                if graph.edge_u_grid.ndim != 3 or tuple(graph.edge_u_grid.shape[1:]) != (10, 6):
                    errors.append(
                        f"Invalid edge_u_grid shape in sample: {tuple(graph.edge_u_grid.shape)}"
                    )
                if graph.x.ndim != 2 or graph.x.shape[1] != 49:
                    errors.append(f"Invalid x shape in sample: {tuple(graph.x.shape)}")
                if graph.edge_attr.ndim != 2 or graph.edge_attr.shape[1] != 41:
                    errors.append(
                        f"Invalid edge_attr shape in sample: {tuple(graph.edge_attr.shape)}"
                    )
        except Exception as exc:
            errors.append(f"Failed to load sample graph {sample_path}: {exc}")

    feature_dir = project_root / "data" / "interface_features"
    feature_shapes: dict[str, tuple[int, ...]] = {}
    for split in ("train", "validation", "test"):
        path = feature_dir / f"{split}_interface_features.npz"
        if not path.is_file():
            errors.append(f"Missing interface feature file: {path}")
            continue
        try:
            with np.load(path, allow_pickle=False) as archive:
                candidate_keys = [
                    key for key in archive.files
                    if archive[key].ndim == 2
                ]
                if not candidate_keys:
                    errors.append(f"No 2D feature array found in: {path}")
                    continue
                feature_key = max(candidate_keys, key=lambda key: archive[key].shape[1])
                shape = tuple(archive[feature_key].shape)
                feature_shapes[split] = shape
                if shape[1] != 193:
                    errors.append(
                        f"Unexpected interface feature dimension for {split}: {shape}"
                    )
        except Exception as exc:
            errors.append(f"Failed to read interface feature file {path}: {exc}")

    baseline_checkpoint = (
        project_root
        / "pretrained"
        / "pure_uvnet_gatv2"
        / "best_model.pt"
    )
    if not baseline_checkpoint.is_file():
        warnings.append(
            "Optional baseline checkpoint not found: "
            f"{baseline_checkpoint}"
        )

    print("Pair data")
    for split in ("train", "validation", "test"):
        rows = split_rows.get(split, 0)
        labels = split_labels.get(split, Counter())
        print(
            f"  {split:10s}: rows={rows:6d} "
            f"pos={labels.get(1, 0):6d} neg={labels.get(0, 0):6d}"
        )
    print(f"  unique bodies: {len(pair_body_ids)}")
    print("-" * 100)

    print("Graph data")
    print(f"  manifest bodies     : {len(manifest_body_ids)}")
    print(f"  graph paths         : {len(graph_paths)}")
    print(f"  missing graph files : {len(missing_graph_files)}")
    print(f"  external paths      : {len(external_paths)}")
    if graph_schema:
        for key, shape in graph_schema.items():
            print(f"  {key:18s}: {shape}")
    print("-" * 100)

    print("Interface features")
    for split, shape in feature_shapes.items():
        print(f"  {split:10s}: {shape}")
    print("-" * 100)

    if warnings:
        print("Warnings")
        for warning in warnings:
            print(f"  WARNING: {warning}")
        print("-" * 100)

    if errors:
        print("Errors")
        for error in errors:
            print(f"  ERROR: {error}")
        print("=" * 100)
        print("VERIFICATION STATUS : FAILED")
        print("=" * 100)
        raise SystemExit(1)

    print("=" * 100)
    print("VERIFICATION STATUS : OK")
    print("=" * 100)


if __name__ == "__main__":
    main()
