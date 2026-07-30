from __future__ import annotations

import csv
import json
import re
import shutil
from pathlib import Path
from typing import Any

from project_utils import load_project_config

HASH_SUFFIX = re.compile(r"^(?P<body_id>.+)_[0-9a-fA-F]{10}$")


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def collect_pair_body_ids(pair_paths: list[Path]) -> set[str]:
    body_ids: set[str] = set()
    for path in pair_paths:
        if not path.exists():
            raise FileNotFoundError(f"Pair JSON not found: {path}")
        rows = load_json(path)
        if not isinstance(rows, list):
            raise TypeError(f"Pair file must contain a JSON list: {path}")
        for row in rows:
            for key in ("body_one", "body_two"):
                body_id = str(row.get(key, "")).strip()
                if body_id:
                    body_ids.add(body_id)
    if not body_ids:
        raise RuntimeError("No body IDs were found in the pair JSON files.")
    return body_ids


def resolve_graph_path(raw_path: str, manifest_path: Path) -> Path:
    graph_path = Path(raw_path)
    if graph_path.is_absolute():
        return graph_path.resolve()
    return (manifest_path.parent / graph_path).resolve()


def derive_body_id(
    row: dict[str, str],
    graph_path: Path,
    pair_body_ids: set[str],
) -> str:
    existing = str(row.get("body_id", "")).strip()
    if existing in pair_body_ids:
        return existing

    stem = graph_path.stem
    if stem in pair_body_ids:
        return stem

    match = HASH_SUFFIX.fullmatch(stem)
    if match:
        candidate = match.group("body_id")
        if candidate in pair_body_ids:
            return candidate

    raise ValueError(
        "Could not match graph filename to a body ID from pair JSON files: "
        f"{graph_path.name}"
    )


def ensure_manifest_ready(
    project_config_path: Path,
    verbose: bool = True,
) -> dict[str, int | str | bool]:
    config, project_root = load_project_config(project_config_path)
    manifest_path = Path(config["graph_manifest_csv"])
    pair_paths = [
        Path(config["train_pairs"]),
        Path(config["val_pairs"]),
        Path(config["test_pairs"]),
    ]

    if not manifest_path.exists():
        raise FileNotFoundError(f"Graph manifest not found: {manifest_path}")

    pair_body_ids = collect_pair_body_ids(pair_paths)

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        original_fieldnames = reader.fieldnames or []
        if "graph_path" not in original_fieldnames:
            raise KeyError(f"graph_path column not found: {original_fieldnames}")
        rows = list(reader)

    if not rows:
        raise RuntimeError(f"Graph manifest has no rows: {manifest_path}")

    fieldnames = list(original_fieldnames)
    if "body_id" not in fieldnames:
        graph_path_index = fieldnames.index("graph_path")
        fieldnames.insert(graph_path_index, "body_id")

    repaired_rows: list[dict[str, str]] = []
    seen_body_ids: set[str] = set()
    changed_count = 0

    for row in rows:
        raw_graph_path = str(row.get("graph_path", "")).strip()
        if not raw_graph_path:
            raise ValueError("Manifest row has an empty graph_path.")

        graph_path = resolve_graph_path(raw_graph_path, manifest_path)
        if not graph_path.exists():
            raise FileNotFoundError(f"Graph tensor not found: {graph_path}")

        body_id = derive_body_id(row, graph_path, pair_body_ids)
        previous_body_id = str(row.get("body_id", "")).strip()
        if previous_body_id != body_id:
            changed_count += 1

        if body_id in seen_body_ids:
            raise ValueError(f"Duplicate body_id in graph manifest: {body_id}")
        seen_body_ids.add(body_id)

        repaired = dict(row)
        repaired["body_id"] = body_id
        repaired_rows.append(repaired)

    missing = sorted(pair_body_ids - seen_body_ids)
    unexpected = sorted(seen_body_ids - pair_body_ids)
    if missing:
        raise RuntimeError(
            f"Manifest is missing {len(missing)} pair body IDs. Sample: {missing[:20]}"
        )
    if unexpected:
        raise RuntimeError(
            f"Manifest contains {len(unexpected)} unexpected body IDs. "
            f"Sample: {unexpected[:20]}"
        )

    needs_rewrite = "body_id" not in original_fieldnames or changed_count > 0
    backup_path = manifest_path.with_suffix(manifest_path.suffix + ".before_body_id_fix.bak")

    if needs_rewrite:
        if not backup_path.exists():
            shutil.copy2(manifest_path, backup_path)
        temporary_path = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
        with temporary_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(repaired_rows)
        temporary_path.replace(manifest_path)

    result: dict[str, int | str | bool] = {
        "project_root": str(project_root),
        "manifest": str(manifest_path),
        "pair_body_ids": len(pair_body_ids),
        "manifest_rows": len(repaired_rows),
        "changed_count": changed_count,
        "rewritten": needs_rewrite,
        "missing": len(missing),
        "unexpected": len(unexpected),
    }

    if verbose:
        print("=" * 100)
        print("CAD_INTERFACE_PAIR MANIFEST INTEGRITY CHECK")
        print("=" * 100)
        print(f"Project root          : {project_root}")
        print(f"Manifest              : {manifest_path}")
        print(f"Pair body IDs         : {len(pair_body_ids)}")
        print(f"Manifest rows         : {len(repaired_rows)}")
        print(f"body_id values fixed  : {changed_count}")
        print(f"Manifest rewritten    : {needs_rewrite}")
        print(f"Missing body IDs      : {len(missing)}")
        print(f"Unexpected body IDs   : {len(unexpected)}")
        print("-" * 100)
        print("MANIFEST STATUS       : OK")
        print("=" * 100)

    return result
