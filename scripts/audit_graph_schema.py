from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def resolve_project_path(raw_path: str, project_root: Path) -> Path:
    normalized = raw_path.replace("\\", "/")
    path = Path(normalized)
    if path.is_absolute():
        return path
    return (project_root / path).resolve()


def resolve_manifest_graph_path(raw_path: str, manifest_path: Path) -> Path:
    normalized = raw_path.replace("\\", "/")
    path = Path(normalized)
    if path.is_absolute():
        return path

    candidates = (
        manifest_path.parent / path,
        manifest_path.parent.parent / path,
        manifest_path.parent.parent.parent / path,
        Path.cwd() / path,
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0].resolve()


def graph_keys(graph: Any) -> list[str]:
    keys_value = getattr(graph, "keys", None)
    if callable(keys_value):
        return sorted(str(key) for key in keys_value())
    if keys_value is not None:
        return sorted(str(key) for key in keys_value)
    if hasattr(graph, "__dict__"):
        return sorted(str(key) for key in vars(graph).keys() if not str(key).startswith("_"))
    return []


def shape_text(value: Any) -> str:
    if torch.is_tensor(value):
        return "x".join(str(int(v)) for v in value.shape)
    return type(value).__name__


def dtype_text(value: Any) -> str:
    if torch.is_tensor(value):
        return str(value.dtype).replace("torch.", "")
    return type(value).__name__


def safe_preview(value: Any, max_length: int = 240) -> str:
    if torch.is_tensor(value):
        return f"Tensor(shape={tuple(value.shape)}, dtype={value.dtype})"
    text = repr(value)
    if len(text) > max_length:
        text = text[: max_length - 3] + "..."
    return text


def is_valid_face_grid(value: Any) -> bool:
    return (
        torch.is_tensor(value)
        and value.ndim == 4
        and tuple(value.shape[1:]) == (10, 10, 7)
    )


def is_valid_edge_grid(value: Any) -> bool:
    return (
        torch.is_tensor(value)
        and value.ndim == 3
        and tuple(value.shape[1:]) == (10, 6)
    )


def is_valid_edge_index(value: Any) -> bool:
    return torch.is_tensor(value) and value.ndim == 2 and value.shape[0] == 2


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit local CAD graph tensors for UV-Net raw grids and auxiliary graph features."
    )
    parser.add_argument(
        "--project_config",
        type=Path,
        default=Path("config/project_paths.json"),
    )
    parser.add_argument(
        "--max_graphs",
        type=int,
        default=0,
        help="Maximum graph count to scan. Use 0 to scan every graph.",
    )
    args = parser.parse_args()

    config_path = args.project_config.resolve()
    project_root = config_path.parent.parent
    config = load_json(config_path)
    manifest_path = resolve_project_path(str(config["graph_manifest_csv"]), project_root)
    output_dir = project_root / "outputs" / "graph_schema_audit"
    output_dir.mkdir(parents=True, exist_ok=True)

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    if args.max_graphs > 0:
        rows = rows[: args.max_graphs]

    if not rows:
        raise RuntimeError("The graph manifest contains no rows.")

    print("=" * 100)
    print("CAD_INTERFACE_PAIR GRAPH SCHEMA AUDIT")
    print("=" * 100)
    print(f"Project root       : {project_root}")
    print(f"Graph manifest     : {manifest_path}")
    print(f"Graphs to scan     : {len(rows)}")
    print(f"Output directory   : {output_dir}")
    print("=" * 100)

    key_counts: Counter[str] = Counter()
    shape_counts: dict[str, Counter[str]] = defaultdict(Counter)
    dtype_counts: dict[str, Counter[str]] = defaultdict(Counter)
    missing_files: list[str] = []
    load_errors: list[dict[str, str]] = []
    invalid_face_grid: list[str] = []
    invalid_edge_grid: list[str] = []
    invalid_edge_index: list[str] = []
    edge_count_mismatch: list[str] = []
    sample_details: dict[str, Any] | None = None

    candidate_name_keys = {
        "face_feature_names",
        "node_feature_names",
        "x_feature_names",
        "edge_feature_names",
        "edge_attr_feature_names",
        "feature_names",
        "metadata",
        "schema",
    }
    found_name_metadata: dict[str, str] = {}

    scanned = 0
    progress = tqdm(rows, desc="Auditing graph tensors", dynamic_ncols=True)
    for row in progress:
        body_id = str(row.get("body_id", "")).strip()
        raw_graph_path = str(row.get("graph_path", "")).strip()
        graph_path = resolve_manifest_graph_path(raw_graph_path, manifest_path)

        if not graph_path.exists():
            missing_files.append(body_id or raw_graph_path)
            continue

        try:
            graph = torch.load(graph_path, map_location="cpu", weights_only=False)
        except Exception as error:  # noqa: BLE001
            load_errors.append({"body_id": body_id, "error": repr(error)})
            continue

        scanned += 1
        keys = graph_keys(graph)
        for key in keys:
            key_counts[key] += 1
            value = getattr(graph, key, None)
            shape_counts[key][shape_text(value)] += 1
            dtype_counts[key][dtype_text(value)] += 1
            if key in candidate_name_keys and key not in found_name_metadata:
                found_name_metadata[key] = safe_preview(value)

        face_grid = getattr(graph, "face_uv_grid", None)
        edge_grid = getattr(graph, "edge_u_grid", None)
        edge_index = getattr(graph, "edge_index", None)

        if not is_valid_face_grid(face_grid):
            invalid_face_grid.append(body_id)
        if not is_valid_edge_grid(edge_grid):
            invalid_edge_grid.append(body_id)
        if not is_valid_edge_index(edge_index):
            invalid_edge_index.append(body_id)
        elif is_valid_edge_grid(edge_grid) and int(edge_index.shape[1]) != int(edge_grid.shape[0]):
            edge_count_mismatch.append(body_id)

        if sample_details is None:
            fields: dict[str, Any] = {}
            for key in keys:
                value = getattr(graph, key, None)
                fields[key] = {
                    "shape": shape_text(value),
                    "dtype": dtype_text(value),
                    "preview": safe_preview(value),
                }
            sample_details = {
                "body_id": body_id,
                "graph_path": str(graph_path),
                "keys": keys,
                "fields": fields,
            }

    mandatory_raw_ok = (
        scanned > 0
        and not invalid_face_grid
        and not invalid_edge_grid
        and not invalid_edge_index
        and not edge_count_mismatch
        and key_counts.get("face_uv_grid", 0) == scanned
        and key_counts.get("edge_u_grid", 0) == scanned
        and key_counts.get("edge_index", 0) == scanned
    )
    x_all = key_counts.get("x", 0) == scanned
    edge_attr_all = key_counts.get("edge_attr", 0) == scanned
    fusion_possible = mandatory_raw_ok and x_all and edge_attr_all
    semantic_mapping_available = bool(found_name_metadata)

    key_summary = []
    for key in sorted(key_counts):
        key_summary.append(
            {
                "key": key,
                "count": key_counts[key],
                "coverage": key_counts[key] / max(1, scanned),
                "shapes": dict(shape_counts[key]),
                "dtypes": dict(dtype_counts[key]),
            }
        )

    report = {
        "project_root": str(project_root),
        "manifest": str(manifest_path),
        "manifest_rows_requested": len(rows),
        "graphs_scanned": scanned,
        "missing_file_count": len(missing_files),
        "load_error_count": len(load_errors),
        "mandatory_raw_uv": {
            "status": "OK" if mandatory_raw_ok else "FAILED",
            "face_uv_grid_expected": "[num_faces, 10, 10, 7]",
            "edge_u_grid_expected": "[num_edges, 10, 6]",
            "invalid_face_grid_count": len(invalid_face_grid),
            "invalid_edge_grid_count": len(invalid_edge_grid),
            "invalid_edge_index_count": len(invalid_edge_index),
            "edge_count_mismatch_count": len(edge_count_mismatch),
        },
        "additional_features": {
            "x_available_for_all_graphs": x_all,
            "edge_attr_available_for_all_graphs": edge_attr_all,
            "cnn_output_plus_other_features_fusion_possible": fusion_possible,
            "semantic_feature_name_metadata_available": semantic_mapping_available,
            "feature_name_metadata": found_name_metadata,
        },
        "all_visible_information_verified": False,
        "all_visible_information_note": (
            "Tensor keys and dimensions can be verified automatically, but the claim that every visible raw "
            "JSON field was preserved requires the preprocessing schema or named feature mapping."
        ),
        "key_summary": key_summary,
        "sample_graph": sample_details,
        "missing_files_sample": missing_files[:20],
        "load_errors_sample": load_errors[:20],
        "invalid_face_grid_sample": invalid_face_grid[:20],
        "invalid_edge_grid_sample": invalid_edge_grid[:20],
        "invalid_edge_index_sample": invalid_edge_index[:20],
        "edge_count_mismatch_sample": edge_count_mismatch[:20],
    }
    save_json(output_dir / "graph_schema_audit.json", report)

    with (output_dir / "graph_key_coverage.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["key", "count", "coverage", "shapes", "dtypes"],
        )
        writer.writeheader()
        for row in key_summary:
            writer.writerow(
                {
                    "key": row["key"],
                    "count": row["count"],
                    "coverage": row["coverage"],
                    "shapes": json.dumps(row["shapes"], ensure_ascii=False),
                    "dtypes": json.dumps(row["dtypes"], ensure_ascii=False),
                }
            )

    print("-" * 100)
    print(f"Graphs scanned                    : {scanned}")
    print(f"Missing graph files               : {len(missing_files)}")
    print(f"Graph load errors                 : {len(load_errors)}")
    print(f"face_uv_grid coverage             : {key_counts.get('face_uv_grid', 0)}/{scanned}")
    print(f"edge_u_grid coverage              : {key_counts.get('edge_u_grid', 0)}/{scanned}")
    print(f"edge_index coverage               : {key_counts.get('edge_index', 0)}/{scanned}")
    print(f"x coverage                        : {key_counts.get('x', 0)}/{scanned}")
    print(f"edge_attr coverage                : {key_counts.get('edge_attr', 0)}/{scanned}")
    if "x" in shape_counts:
        print(f"x shape variants                  : {dict(shape_counts['x'])}")
    if "edge_attr" in shape_counts:
        print(f"edge_attr shape variants          : {dict(shape_counts['edge_attr'])}")
    print(f"Feature-name metadata keys        : {sorted(found_name_metadata)}")
    print("-" * 100)
    print(f"RAW UV INPUT STATUS               : {'OK' if mandatory_raw_ok else 'FAILED'}")
    print(
        "CNN + OTHER FEATURE FUSION STATUS: "
        + ("AVAILABLE" if fusion_possible else "NOT AVAILABLE OR NOT VERIFIED")
    )
    print(
        "ALL VISIBLE INFORMATION STATUS   : "
        + ("MAPPING AVAILABLE FOR REVIEW" if semantic_mapping_available else "NOT VERIFIED")
    )
    print(f"JSON report                       : {output_dir / 'graph_schema_audit.json'}")
    print(f"CSV key coverage                  : {output_dir / 'graph_key_coverage.csv'}")
    print("=" * 100)

    if not mandatory_raw_ok:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
