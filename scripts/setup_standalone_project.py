from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from tqdm import tqdm

from project_utils import save_json


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def normalize_path(raw_path: str | Path) -> Path:
    text = str(raw_path).replace("\\", os.sep).replace("/", os.sep)
    return Path(text)


def resolve_source_path(raw_path: str, source_root: Path, reference_path: Path | None = None) -> Path:
    path = normalize_path(raw_path)
    if path.is_absolute():
        return path.resolve()

    candidates = [source_root / path]
    if reference_path is not None:
        candidates.append(reference_path.parent / path)

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0].resolve()


def copy_file(source: Path, destination: Path, overwrite: bool = False) -> bool:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        if destination.stat().st_size == source.stat().st_size:
            return False
    shutil.copy2(source, destination)
    return True


def safe_graph_filename(body_id: str, source_path: Path) -> str:
    safe = "".join(character if character.isalnum() or character in "-_." else "_" for character in body_id)
    digest = hashlib.sha1(str(source_path).encode("utf-8")).hexdigest()[:10]
    suffix = source_path.suffix or ".pt"
    return f"{safe}_{digest}{suffix}"


def collect_pair_body_ids(pair_paths: list[Path]) -> tuple[set[str], dict[str, dict[str, int]]]:
    body_ids: set[str] = set()
    summaries: dict[str, dict[str, int]] = {}

    for pair_path in pair_paths:
        rows = load_json(pair_path)
        if not isinstance(rows, list):
            raise TypeError(f"Pair file must contain a JSON list: {pair_path}")

        labels = Counter()
        for row in rows:
            body_one = str(row.get("body_one", "")).strip()
            body_two = str(row.get("body_two", "")).strip()
            if body_one:
                body_ids.add(body_one)
            if body_two:
                body_ids.add(body_two)
            try:
                labels[int(row.get("label", -1))] += 1
            except (TypeError, ValueError):
                labels[-1] += 1

        summaries[pair_path.name] = {
            "rows": len(rows),
            "positive": labels.get(1, 0),
            "negative": labels.get(0, 0),
            "invalid_label": labels.get(-1, 0),
        }

    return body_ids, summaries


def read_manifest(source_manifest: Path, source_root: Path) -> tuple[list[str], dict[str, dict[str, str]]]:
    with source_manifest.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        fieldnames = reader.fieldnames or []
        if "graph_path" not in fieldnames:
            raise KeyError(f"graph_path column not found: {fieldnames}")

        rows_by_body: dict[str, dict[str, str]] = {}
        for row in reader:
            if str(row.get("status", "OK")).upper() != "OK":
                continue
            raw_graph_path = str(row.get("graph_path", "")).strip()
            if not raw_graph_path:
                continue
            graph_path = resolve_source_path(raw_graph_path, source_root, source_manifest)
            body_id = str(row.get("body_id", "")).strip() or graph_path.stem
            copied = dict(row)
            copied["_resolved_graph_path"] = str(graph_path)
            rows_by_body[body_id] = copied

    if "body_id" not in fieldnames:
        graph_path_index = fieldnames.index("graph_path")
        fieldnames.insert(graph_path_index, "body_id")

    return fieldnames, rows_by_body


def write_relative_manifest(
    destination_manifest: Path,
    fieldnames: list[str],
    rows: list[dict[str, str]],
) -> None:
    destination_manifest.parent.mkdir(parents=True, exist_ok=True)
    with destination_manifest.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Copy all pair JSON files, referenced UV-Net graph tensors, baseline checkpoint, "
            "and reference metrics into CAD_INTERFACE_PAIR so the project no longer depends "
            "on the original cad_uvnet_pair directory."
        )
    )
    parser.add_argument(
        "--source_root",
        type=Path,
        default=Path("D:/soyoung/cad_uvnet_pair"),
    )
    parser.add_argument(
        "--baseline_output_dir",
        type=Path,
        default=Path("outputs/pure_uvnet_gatv2_full_v1"),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip_checkpoint", action="store_true")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    source_root = args.source_root.resolve()
    baseline_output_dir = args.baseline_output_dir
    if not baseline_output_dir.is_absolute():
        baseline_output_dir = (source_root / baseline_output_dir).resolve()

    final_metrics_path = baseline_output_dir / "final_metrics.json"
    if not final_metrics_path.exists():
        raise FileNotFoundError(f"Baseline final_metrics.json not found: {final_metrics_path}")

    final_metrics = load_json(final_metrics_path)
    source_config = final_metrics.get("config", {})
    required_keys = ["train_pairs", "val_pairs", "test_pairs", "graph_manifest_csv"]
    missing_keys = [key for key in required_keys if not str(source_config.get(key, "")).strip()]
    if missing_keys:
        raise KeyError(f"Missing baseline configuration keys: {missing_keys}")

    source_pair_paths = {
        "train": resolve_source_path(str(source_config["train_pairs"]), source_root),
        "validation": resolve_source_path(str(source_config["val_pairs"]), source_root),
        "test": resolve_source_path(str(source_config["test_pairs"]), source_root),
    }
    source_manifest = resolve_source_path(
        str(source_config["graph_manifest_csv"]), source_root
    )

    data_root = project_root / "data"
    pair_dir = data_root / "pairs"
    graph_dir = data_root / "graphs"
    manifest_dir = data_root / "manifest"
    feature_dir = data_root / "interface_features"
    reference_dir = project_root / "baseline_reference"
    output_dir = project_root / "outputs"

    pair_destinations = {
        "train": pair_dir / "train_pairs.json",
        "validation": pair_dir / "validation_pairs.json",
        "test": pair_dir / "test_pairs.json",
    }

    print("=" * 100)
    print("CAD_INTERFACE_PAIR STANDALONE PROJECT SETUP")
    print("=" * 100)
    print(f"Source project       : {source_root}")
    print(f"Baseline output      : {baseline_output_dir}")
    print(f"Destination project  : {project_root}")
    print("Graph storage mode   : physical copy")
    print("=" * 100)

    copied_pairs = 0
    for split_name, source_path in source_pair_paths.items():
        if not source_path.exists():
            raise FileNotFoundError(f"Pair JSON not found for {split_name}: {source_path}")
        copied_pairs += int(copy_file(source_path, pair_destinations[split_name], args.overwrite))

    body_ids, pair_summaries = collect_pair_body_ids(list(pair_destinations.values()))
    fieldnames, source_rows = read_manifest(source_manifest, source_root)

    missing_body_ids = sorted(body_ids - set(source_rows))
    if missing_body_ids:
        sample = missing_body_ids[:20]
        raise RuntimeError(
            f"Manifest does not contain {len(missing_body_ids)} body IDs referenced by pair files. "
            f"Sample: {sample}"
        )

    destination_rows: list[dict[str, str]] = []
    copied_graphs = 0
    skipped_graphs = 0
    total_graph_bytes = 0

    for body_id in tqdm(sorted(body_ids), desc="Copying graph tensors", dynamic_ncols=True):
        source_row = source_rows[body_id]
        source_graph = Path(source_row["_resolved_graph_path"])
        if not source_graph.exists():
            raise FileNotFoundError(f"Graph tensor not found for {body_id}: {source_graph}")

        graph_bucket = hashlib.sha1(body_id.encode("utf-8")).hexdigest()[:2]
        destination_graph = graph_dir / graph_bucket / safe_graph_filename(body_id, source_graph)
        was_copied = copy_file(source_graph, destination_graph, args.overwrite)
        copied_graphs += int(was_copied)
        skipped_graphs += int(not was_copied)
        total_graph_bytes += destination_graph.stat().st_size

        output_row = {key: source_row.get(key, "") for key in fieldnames}
        output_row["body_id"] = body_id
        relative_graph_path = os.path.relpath(destination_graph, manifest_dir)
        output_row["graph_path"] = relative_graph_path
        destination_rows.append(output_row)

    destination_manifest = manifest_dir / "graph_manifest.csv"
    write_relative_manifest(destination_manifest, fieldnames, destination_rows)

    reference_dir.mkdir(parents=True, exist_ok=True)
    copied_reference_files: dict[str, str] = {}
    for filename in ["final_metrics.json", "training_history.csv"]:
        source = baseline_output_dir / filename
        if source.exists():
            destination = reference_dir / filename
            copy_file(source, destination, args.overwrite)
            copied_reference_files[filename] = str(destination.relative_to(project_root))

    baseline_checkpoint = ""
    checkpoint_source = baseline_output_dir / "best_model.pt"
    if not args.skip_checkpoint and checkpoint_source.exists():
        checkpoint_destination = reference_dir / "best_model.pt"
        copy_file(checkpoint_source, checkpoint_destination, args.overwrite)
        baseline_checkpoint = str(checkpoint_destination.relative_to(project_root))

    feature_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    project_config = {
        "project_name": "CAD_INTERFACE_PAIR",
        "standalone": True,
        "train_pairs": str(pair_destinations["train"].relative_to(project_root)),
        "val_pairs": str(pair_destinations["validation"].relative_to(project_root)),
        "test_pairs": str(pair_destinations["test"].relative_to(project_root)),
        "graph_manifest_csv": str(destination_manifest.relative_to(project_root)),
        "baseline_checkpoint": baseline_checkpoint,
        "interface_feature_dir": str(feature_dir.relative_to(project_root)),
        "output_root": str(output_dir.relative_to(project_root)),
        "max_faces": int(source_config.get("max_faces", 512)),
        "max_edges": int(source_config.get("max_edges", 10000)),
        "baseline_hidden_dim": int(source_config.get("hidden_dim", 128)),
        "baseline_num_layers": int(source_config.get("num_layers", 3)),
        "baseline_gat_heads": int(source_config.get("gat_heads", 4)),
        "baseline_cross_heads": int(source_config.get("cross_heads", 4)),
    }
    config_path = project_root / "config" / "project_paths.json"
    save_json(config_path, project_config)

    inventory = {
        "project_root": str(project_root),
        "standalone": True,
        "pair_summaries": pair_summaries,
        "unique_body_count": len(body_ids),
        "manifest_row_count": len(destination_rows),
        "copied_graph_count": copied_graphs,
        "existing_graph_count": skipped_graphs,
        "total_graph_bytes": total_graph_bytes,
        "total_graph_gib": total_graph_bytes / (1024 ** 3),
        "baseline_checkpoint_copied": bool(baseline_checkpoint),
        "reference_files": copied_reference_files,
        "external_data_dependencies": [],
    }
    save_json(project_root / "config" / "standalone_inventory.json", inventory)

    print("-" * 100)
    print(f"Pair files copied    : {copied_pairs}")
    print(f"Unique bodies        : {len(body_ids)}")
    print(f"Graphs copied        : {copied_graphs}")
    print(f"Graphs already local : {skipped_graphs}")
    print(f"Graph data size      : {inventory['total_graph_gib']:.3f} GiB")
    print(f"Manifest             : {destination_manifest}")
    print(f"Project config       : {config_path}")
    print(f"Baseline checkpoint  : {baseline_checkpoint or 'Not copied'}")
    print("External data paths  : 0")
    print("=" * 100)
    print("STANDALONE SETUP DONE")
    print("Run: python scripts\\verify_standalone_project.py")
    print("=" * 100)


if __name__ == "__main__":
    main()
