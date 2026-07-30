from __future__ import annotations

import argparse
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


def collect_pair_body_ids(paths: list[Path]) -> set[str]:
    body_ids: set[str] = set()
    for path in paths:
        rows = load_json(path)
        if not isinstance(rows, list):
            raise TypeError(f"Pair file must contain a JSON list: {path}")
        for row in rows:
            for key in ("body_one", "body_two"):
                body_id = str(row.get(key, "")).strip()
                if body_id:
                    body_ids.add(body_id)
    return body_ids


def derive_body_id(graph_path: Path, pair_body_ids: set[str]) -> str:
    stem = graph_path.stem
    match = HASH_SUFFIX.fullmatch(stem)
    candidate = match.group("body_id") if match else stem
    if candidate in pair_body_ids:
        return candidate
    if stem in pair_body_ids:
        return stem
    raise ValueError(
        f"Could not derive a pair body ID from graph filename: {graph_path.name}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Repair the standalone graph manifest by adding exact pair body IDs."
    )
    parser.add_argument(
        "--project_config",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "config" / "project_paths.json",
    )
    args = parser.parse_args()

    config, project_root = load_project_config(args.project_config)
    manifest_path = Path(config["graph_manifest_csv"])
    pair_paths = [
        Path(config["train_pairs"]),
        Path(config["val_pairs"]),
        Path(config["test_pairs"]),
    ]

    pair_body_ids = collect_pair_body_ids(pair_paths)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        original_fieldnames = reader.fieldnames or []
        if "graph_path" not in original_fieldnames:
            raise KeyError(f"graph_path column not found: {original_fieldnames}")
        rows = list(reader)

    fieldnames = list(original_fieldnames)
    if "body_id" not in fieldnames:
        graph_path_index = fieldnames.index("graph_path")
        fieldnames.insert(graph_path_index, "body_id")

    repaired_rows: list[dict[str, str]] = []
    derived_count = 0
    seen_body_ids: set[str] = set()

    for row in rows:
        raw_graph_path = str(row.get("graph_path", "")).strip()
        if not raw_graph_path:
            raise ValueError("Manifest row has an empty graph_path.")
        graph_path = Path(raw_graph_path)
        if not graph_path.is_absolute():
            graph_path = (manifest_path.parent / graph_path).resolve()
        if not graph_path.exists():
            raise FileNotFoundError(f"Graph tensor not found: {graph_path}")

        body_id = str(row.get("body_id", "")).strip()
        if body_id not in pair_body_ids:
            body_id = derive_body_id(graph_path, pair_body_ids)
            derived_count += 1

        if body_id in seen_body_ids:
            raise ValueError(f"Duplicate body_id in repaired manifest: {body_id}")
        seen_body_ids.add(body_id)

        repaired = dict(row)
        repaired["body_id"] = body_id
        repaired_rows.append(repaired)

    missing = sorted(pair_body_ids - seen_body_ids)
    extras = sorted(seen_body_ids - pair_body_ids)
    if missing:
        raise RuntimeError(
            f"Repaired manifest is still missing {len(missing)} body IDs. Sample: {missing[:20]}"
        )
    if extras:
        raise RuntimeError(
            f"Repaired manifest contains {len(extras)} unexpected body IDs. Sample: {extras[:20]}"
        )

    backup_path = manifest_path.with_suffix(manifest_path.suffix + ".before_body_id_fix.bak")
    if not backup_path.exists():
        shutil.copy2(manifest_path, backup_path)

    temporary_path = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(repaired_rows)
    temporary_path.replace(manifest_path)

    print("=" * 100)
    print("CAD_INTERFACE_PAIR LOCAL MANIFEST REPAIR")
    print("=" * 100)
    print(f"Project root          : {project_root}")
    print(f"Manifest              : {manifest_path}")
    print(f"Backup                : {backup_path}")
    print(f"Pair body IDs         : {len(pair_body_ids)}")
    print(f"Manifest rows         : {len(repaired_rows)}")
    print(f"body_id values fixed  : {derived_count}")
    print(f"Missing after repair  : {len(missing)}")
    print(f"Unexpected after repair: {len(extras)}")
    print("=" * 100)
    print("MANIFEST REPAIR STATUS: OK")
    print("=" * 100)


if __name__ == "__main__":
    main()
