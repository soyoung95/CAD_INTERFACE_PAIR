from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch


PROJECT_ROOT = Path(r"D:\soyoung\cad_uvnet_pair")

BASELINE_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "uvnet_gatv2_type_fusion_full_v2"
)

MANIFEST_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "uvnet_paper_brep_graphs_rawcoord_full_manifest.csv"
)

OUTPUT_DIR = (
    Path(r"D:\soyoung\CAD_INTERFACE_PAIR")
    / "assembly_dataset_audit"
)

SPLIT_FILES = {
    "train": BASELINE_DIR / "train_predictions.csv",
    "validation": BASELINE_DIR / "validation_predictions.csv",
    "test": BASELINE_DIR / "test_predictions.csv",
}


def load_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"CSV file was not found: {path}")

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        return list(csv.DictReader(file))


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str],
) -> None:
    with path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def normalize_id(value: Any) -> str:
    return str(value or "").strip()


def resolve_path(raw_path: str) -> Path:
    path = Path(raw_path)

    if path.is_absolute():
        return path

    return (PROJECT_ROOT / path).resolve()


def manifest_aliases(row: dict[str, str]) -> set[str]:
    aliases: set[str] = set()

    for key in ["graph_path", "source_path"]:
        raw_value = normalize_id(row.get(key))

        if raw_value:
            aliases.add(Path(raw_value).stem)
            aliases.add(Path(raw_value).name)

    return aliases


def load_manifest_lookup() -> dict[str, dict[str, str]]:
    rows = load_csv(MANIFEST_PATH)
    lookup: dict[str, dict[str, str]] = {}

    for row in rows:
        if normalize_id(row.get("status")).upper() != "OK":
            continue

        for alias in manifest_aliases(row):
            lookup.setdefault(alias, row)

    return lookup


def load_torch_graph(path: Path) -> Any:
    try:
        return torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        return torch.load(path, map_location="cpu")


def tensor_shape(value: Any) -> str:
    shape = getattr(value, "shape", None)

    if shape is None:
        return ""

    return str(list(shape))


def type_distribution(value: Any) -> str:
    if not isinstance(value, torch.Tensor):
        return ""

    flattened = value.detach().cpu().reshape(-1).tolist()
    counts = Counter(int(item) for item in flattened)

    return json.dumps(
        dict(sorted(counts.items())),
        ensure_ascii=False,
    )


def get_graph_attribute(graph: Any, name: str) -> Any:
    if hasattr(graph, name):
        return getattr(graph, name)

    if isinstance(graph, dict):
        return graph.get(name)

    try:
        return graph[name]
    except Exception:
        return None


def collect_pair_rows(
    selected_splits: set[str],
) -> list[dict[str, Any]]:
    combined_rows: list[dict[str, Any]] = []

    for split, path in SPLIT_FILES.items():
        if split not in selected_splits:
            continue

        for row in load_csv(path):
            combined_rows.append(
                {
                    "split": split,
                    "assembly_key": normalize_id(
                        row.get("assembly_key")
                    ),
                    "pair_key": normalize_id(row.get("pair_key")),
                    "body_one": normalize_id(row.get("body_one")),
                    "body_two": normalize_id(row.get("body_two")),
                    "label": normalize_id(row.get("label")),
                    "score": normalize_id(row.get("score")),
                    "prediction": normalize_id(
                        row.get("prediction")
                    ),
                }
            )

    return combined_rows


def build_assembly_data(
    pair_rows: list[dict[str, Any]],
) -> tuple[
    dict[str, set[str]],
    dict[str, list[dict[str, Any]]],
]:
    parts_by_assembly: dict[str, set[str]] = defaultdict(set)
    pairs_by_assembly: dict[str, list[dict[str, Any]]] = (
        defaultdict(list)
    )

    for row in pair_rows:
        assembly_key = str(row["assembly_key"])
        body_one = str(row["body_one"])
        body_two = str(row["body_two"])

        if not assembly_key:
            continue

        if body_one:
            parts_by_assembly[assembly_key].add(body_one)

        if body_two:
            parts_by_assembly[assembly_key].add(body_two)

        pairs_by_assembly[assembly_key].append(row)

    return parts_by_assembly, pairs_by_assembly


def create_assembly_summary(
    parts_by_assembly: dict[str, set[str]],
    pairs_by_assembly: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for assembly_key in sorted(parts_by_assembly):
        parts = parts_by_assembly[assembly_key]
        pairs = pairs_by_assembly[assembly_key]

        unique_pair_keys = {
            tuple(
                sorted(
                    [
                        str(row["body_one"]),
                        str(row["body_two"]),
                    ]
                )
            )
            for row in pairs
        }

        positive_pairs = sum(
            str(row["label"]) in {"1", "1.0"}
            for row in pairs
        )
        negative_pairs = sum(
            str(row["label"]) in {"0", "0.0"}
            for row in pairs
        )

        part_count = len(parts)
        possible_pairs = part_count * (part_count - 1) // 2
        observed_pairs = len(unique_pair_keys)

        coverage = (
            observed_pairs / possible_pairs
            if possible_pairs > 0
            else 0.0
        )

        rows.append(
            {
                "assembly_key": assembly_key,
                "part_count_in_processed_set": part_count,
                "observed_pair_count": observed_pairs,
                "possible_pair_count": possible_pairs,
                "pair_coverage": coverage,
                "positive_pair_count": positive_pairs,
                "negative_pair_count": negative_pairs,
            }
        )

    rows.sort(
        key=lambda row: (
            -int(row["part_count_in_processed_set"]),
            str(row["assembly_key"]),
        )
    )

    return rows


def create_part_inventory(
    parts_by_assembly: dict[str, set[str]],
    manifest_lookup: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for assembly_key in sorted(parts_by_assembly):
        for body_id in sorted(parts_by_assembly[assembly_key]):
            manifest_row = manifest_lookup.get(body_id)

            if manifest_row is None:
                rows.append(
                    {
                        "assembly_key": assembly_key,
                        "body_id": body_id,
                        "manifest_found": False,
                    }
                )
                continue

            graph_path_raw = normalize_id(
                manifest_row.get("graph_path")
            )
            source_path = normalize_id(
                manifest_row.get("source_path")
            )

            rows.append(
                {
                    "assembly_key": assembly_key,
                    "body_id": body_id,
                    "manifest_found": True,
                    "source_path": source_path,
                    "graph_path": str(
                        resolve_path(graph_path_raw)
                    ),
                    "num_faces": manifest_row.get("num_faces"),
                    "num_edges": manifest_row.get("num_edges"),
                    "x_dim": manifest_row.get("x_dim"),
                    "edge_attr_dim": manifest_row.get(
                        "edge_attr_dim"
                    ),
                    "face_uv_grid_shape": manifest_row.get(
                        "face_uv_grid_shape"
                    ),
                    "edge_u_grid_shape": manifest_row.get(
                        "edge_u_grid_shape"
                    ),
                    "coord_norm": manifest_row.get("coord_norm"),
                }
            )

    return rows


def inspect_target_assembly(
    assembly_key: str,
    parts: set[str],
    pair_rows: list[dict[str, Any]],
    manifest_lookup: dict[str, dict[str, str]],
) -> str:
    lines = [
        "ASSEMBLY PART AND GEOMETRY REPORT",
        "=" * 100,
        f"Assembly key: {assembly_key}",
        f"Parts found in processed set: {len(parts)}",
        f"Pair records: {len(pair_rows)}",
        "",
        "PART GEOMETRY",
        "-" * 100,
    ]

    for index, body_id in enumerate(sorted(parts), start=1):
        lines.append(f"[{index:03d}] Body: {body_id}")

        manifest_row = manifest_lookup.get(body_id)

        if manifest_row is None:
            lines.append("      Manifest: NOT FOUND")
            continue

        graph_path = resolve_path(
            normalize_id(manifest_row.get("graph_path"))
        )

        lines.extend(
            [
                f"      Source JSON : "
                f"{manifest_row.get('source_path', '')}",
                f"      Graph file  : {graph_path}",
                f"      Num faces   : "
                f"{manifest_row.get('num_faces', '')}",
                f"      Num edges   : "
                f"{manifest_row.get('num_edges', '')}",
                f"      Face grid   : "
                f"{manifest_row.get('face_uv_grid_shape', '')}",
                f"      Edge grid   : "
                f"{manifest_row.get('edge_u_grid_shape', '')}",
            ]
        )

        if not graph_path.exists():
            lines.append("      Graph load  : FILE NOT FOUND")
            continue

        try:
            graph = load_torch_graph(graph_path)

            lines.extend(
                [
                    f"      face_uv_grid: "
                    f"{tensor_shape(get_graph_attribute(graph, 'face_uv_grid'))}",
                    f"      edge_u_grid : "
                    f"{tensor_shape(get_graph_attribute(graph, 'edge_u_grid'))}",
                    f"      x           : "
                    f"{tensor_shape(get_graph_attribute(graph, 'x'))}",
                    f"      edge_attr   : "
                    f"{tensor_shape(get_graph_attribute(graph, 'edge_attr'))}",
                    f"      edge_index  : "
                    f"{tensor_shape(get_graph_attribute(graph, 'edge_index'))}",
                    f"      Surface type IDs: "
                    f"{type_distribution(get_graph_attribute(graph, 'surface_type_ids'))}",
                    f"      Curve type IDs  : "
                    f"{type_distribution(get_graph_attribute(graph, 'curve_type_ids'))}",
                ]
            )
        except Exception as error:
            lines.append(
                f"      Graph load error: "
                f"{type(error).__name__}: {error}"
            )

    lines.extend(
        [
            "",
            "PAIR RELATIONSHIPS",
            "-" * 100,
        ]
    )

    for row in sorted(
        pair_rows,
        key=lambda item: (
            str(item["body_one"]),
            str(item["body_two"]),
        ),
    ):
        relation = (
            "JOINT"
            if str(row["label"]) in {"1", "1.0"}
            else "NON-JOINT"
        )

        lines.append(
            f"{row['body_one']} <-> {row['body_two']} "
            f"| label={row['label']} ({relation}) "
            f"| split={row['split']}"
        )

    return "\n".join(lines)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--assembly_key",
        default="",
        help=(
            "Assembly key to inspect. "
            "If omitted, the assembly with the most parts is used."
        ),
    )

    parser.add_argument(
        "--split",
        choices=[
            "all",
            "train",
            "validation",
            "test",
        ],
        default="all",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    selected_splits = (
        set(SPLIT_FILES)
        if args.split == "all"
        else {args.split}
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest_lookup = load_manifest_lookup()
    pair_rows = collect_pair_rows(selected_splits)

    parts_by_assembly, pairs_by_assembly = build_assembly_data(
        pair_rows
    )

    if not parts_by_assembly:
        raise RuntimeError("No assembly records were found.")

    summary_rows = create_assembly_summary(
        parts_by_assembly,
        pairs_by_assembly,
    )

    part_rows = create_part_inventory(
        parts_by_assembly,
        manifest_lookup,
    )

    write_csv(
        OUTPUT_DIR / "assembly_summary.csv",
        summary_rows,
        [
            "assembly_key",
            "part_count_in_processed_set",
            "observed_pair_count",
            "possible_pair_count",
            "pair_coverage",
            "positive_pair_count",
            "negative_pair_count",
        ],
    )

    write_csv(
        OUTPUT_DIR / "assembly_parts.csv",
        part_rows,
        [
            "assembly_key",
            "body_id",
            "manifest_found",
            "source_path",
            "graph_path",
            "num_faces",
            "num_edges",
            "x_dim",
            "edge_attr_dim",
            "face_uv_grid_shape",
            "edge_u_grid_shape",
            "coord_norm",
        ],
    )

    write_csv(
        OUTPUT_DIR / "assembly_pairs.csv",
        pair_rows,
        [
            "split",
            "assembly_key",
            "pair_key",
            "body_one",
            "body_two",
            "label",
            "score",
            "prediction",
        ],
    )

    requested_key = normalize_id(args.assembly_key)

    if requested_key:
        if requested_key not in parts_by_assembly:
            raise KeyError(
                f"Assembly key was not found: {requested_key}"
            )

        target_key = requested_key
    else:
        target_key = str(summary_rows[0]["assembly_key"])

    report = inspect_target_assembly(
        assembly_key=target_key,
        parts=parts_by_assembly[target_key],
        pair_rows=pairs_by_assembly[target_key],
        manifest_lookup=manifest_lookup,
    )

    report_path = OUTPUT_DIR / "target_assembly_report.txt"
    report_path.write_text(report, encoding="utf-8")

    print("=" * 100)
    print("ASSEMBLY DATASET AUDIT COMPLETED")
    print("=" * 100)
    print(f"Splits checked  : {sorted(selected_splits)}")
    print(f"Assemblies found: {len(parts_by_assembly):,}")
    print(f"Target assembly : {target_key}")
    print(f"Target parts    : {len(parts_by_assembly[target_key])}")
    print(f"Output directory: {OUTPUT_DIR}")
    print()
    print(report)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print()
        print("=" * 100)
        print("AUDIT FAILED")
        print("=" * 100)
        print(f"{type(error).__name__}: {error}")
        sys.exit(1)