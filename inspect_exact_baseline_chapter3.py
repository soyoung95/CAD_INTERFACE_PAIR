from __future__ import annotations

import ast
import csv
import json
import sys
from pathlib import Path
from typing import Any

import torch


PROJECT_ROOT = Path(r"D:\soyoung\cad_uvnet_pair")

BASELINE_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "uvnet_gatv2_type_fusion_full_v2"
)

METRICS_PATH = BASELINE_DIR / "final_metrics.json"

SOURCE_PATH = (
    PROJECT_ROOT
    / "gnn"
    / "train_uvnet_gatv2_type_fusion_full.py"
)

OUTPUT_DIR = (
    Path(r"D:\soyoung\CAD_INTERFACE_PAIR")
    / "chapter3_exact_baseline_audit"
)


def load_torch_file(path: Path) -> Any:
    try:
        return torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        return torch.load(path, map_location="cpu")


def describe(value: Any) -> str:
    if hasattr(value, "shape"):
        return (
            f"type={type(value).__name__}, "
            f"shape={tuple(value.shape)}, "
            f"dtype={getattr(value, 'dtype', 'unknown')}"
        )

    if isinstance(value, (list, tuple)):
        return (
            f"type={type(value).__name__}, "
            f"length={len(value)}"
        )

    return f"type={type(value).__name__}, value={value}"


def get_object_items(value: Any) -> list[tuple[str, Any]]:
    if isinstance(value, dict):
        return list(value.items())

    keys_attribute = getattr(value, "keys", None)

    if callable(keys_attribute):
        try:
            keys = list(keys_attribute())
        except Exception:
            keys = []
    else:
        try:
            keys = list(keys_attribute)
        except Exception:
            keys = []

    items: list[tuple[str, Any]] = []

    for key in keys:
        try:
            items.append((str(key), value[key]))
        except Exception:
            try:
                items.append(
                    (str(key), getattr(value, str(key)))
                )
            except Exception:
                continue

    return items


def resolve_graph_path(
    manifest_path: Path,
) -> tuple[Path, dict[str, str]]:
    path_candidate_columns = [
        "graph_path",
        "path",
        "file_path",
        "absolute_path",
        "pt_path",
        "processed_path",
    ]

    with manifest_path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError(
                f"Manifest has no header: {manifest_path}"
            )

        print(f"Manifest columns: {reader.fieldnames}")

        selected_columns = [
            column
            for column in path_candidate_columns
            if column in reader.fieldnames
        ]

        if not selected_columns:
            selected_columns = [
                column
                for column in reader.fieldnames
                if "path" in column.lower()
            ]

        for row_index, row in enumerate(reader):
            if row_index >= 1000:
                break

            for column in selected_columns:
                raw_path = str(row.get(column, "")).strip()

                if not raw_path:
                    continue

                candidate = Path(raw_path)

                possible_paths = (
                    [candidate]
                    if candidate.is_absolute()
                    else [
                        manifest_path.parent / candidate,
                        PROJECT_ROOT / candidate,
                    ]
                )

                for possible_path in possible_paths:
                    resolved = possible_path.resolve()

                    if resolved.exists():
                        return resolved, row

    raise FileNotFoundError(
        "No valid graph file was found in the baseline manifest."
    )


def inspect_baseline_graph(
    manifest_path: Path,
) -> Path:
    output_path = OUTPUT_DIR / "exact_graph_shapes.txt"

    graph_path, manifest_row = resolve_graph_path(
        manifest_path
    )

    graph = load_torch_file(graph_path)
    items = get_object_items(graph)

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        file.write(f"MANIFEST: {manifest_path}\n")
        file.write(f"GRAPH: {graph_path}\n")
        file.write(
            "MANIFEST ROW:\n"
            + json.dumps(
                manifest_row,
                ensure_ascii=False,
                indent=2,
            )
            + "\n\n"
        )

        file.write("GRAPH ATTRIBUTES\n")
        file.write("=" * 100 + "\n")

        for key, value in items:
            file.write(f"{key}: {describe(value)}\n")

    print(f"Baseline graph: {graph_path}")
    print(f"Saved: {output_path}")

    return output_path


def extract_source_blocks() -> tuple[Path, Path]:
    source_text = SOURCE_PATH.read_text(
        encoding="utf-8"
    )
    source_lines = source_text.splitlines()

    keywords = [
        "face_uv_grid",
        "edge_u_grid",
        "face_cnn",
        "edge_cnn",
        "face_fusion",
        "edge_fusion",
        "surface_type_ids",
        "curve_type_ids",
        "GATv2Conv",
        "cross_attention",
        "global_mean_pool",
        "mean_pool",
        "torch.cat",
        "torch.abs",
        "abs(",
        "binary_cross_entropy_with_logits",
        "BCEWithLogitsLoss",
        "balanced_sampling",
    ]

    match_output_path = (
        OUTPUT_DIR / "exact_source_matches.txt"
    )

    with match_output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        for line_index, line in enumerate(source_lines):
            if not any(
                keyword.lower() in line.lower()
                for keyword in keywords
            ):
                continue

            start = max(0, line_index - 8)
            end = min(
                len(source_lines),
                line_index + 13,
            )

            file.write("=" * 100 + "\n")
            file.write(
                f"MATCH LINE: {line_index + 1}\n"
            )
            file.write("=" * 100 + "\n")

            for index in range(start, end):
                marker = (
                    ">>"
                    if index == line_index
                    else "  "
                )

                file.write(
                    f"{marker} {index + 1:5d}: "
                    f"{source_lines[index]}\n"
                )

            file.write("\n")

    forward_output_path = (
        OUTPUT_DIR / "exact_class_forward_blocks.txt"
    )

    tree = ast.parse(source_text)

    with forward_output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue

            forward_methods = [
                child
                for child in node.body
                if isinstance(child, ast.FunctionDef)
                and child.name == "forward"
            ]

            if not forward_methods:
                continue

            class_end = getattr(
                node,
                "end_lineno",
                node.lineno,
            )

            class_text = "\n".join(
                source_lines[
                    node.lineno - 1 : class_end
                ]
            )

            class_lower = class_text.lower()

            if not any(
                token in class_lower
                for token in [
                    "face",
                    "edge",
                    "gat",
                    "cross",
                    "pair",
                    "fusion",
                ]
            ):
                continue

            file.write("=" * 100 + "\n")
            file.write(
                f"CLASS: {node.name}\n"
                f"LINES: {node.lineno}-{class_end}\n"
            )
            file.write("=" * 100 + "\n")
            file.write(class_text)
            file.write("\n\n")

    print(f"Saved: {match_output_path}")
    print(f"Saved: {forward_output_path}")

    return match_output_path, forward_output_path


def main() -> None:
    print("=" * 100)
    print("EXACT BASELINE CHAPTER 3 AUDIT")
    print("=" * 100)

    for required_path in [
        METRICS_PATH,
        SOURCE_PATH,
    ]:
        if not required_path.exists():
            raise FileNotFoundError(required_path)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with METRICS_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        final_metrics = json.load(file)

    config = final_metrics.get("config", {})

    manifest_value = config.get(
        "graph_manifest_csv"
    )

    if not manifest_value:
        raise KeyError(
            "graph_manifest_csv was not found "
            "in final_metrics.json."
        )

    manifest_path = Path(manifest_value)

    if not manifest_path.is_absolute():
        manifest_path = (
            PROJECT_ROOT / manifest_path
        ).resolve()

    print(f"Source file : {SOURCE_PATH}")
    print(f"Manifest    : {manifest_path}")

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Baseline manifest does not exist: "
            f"{manifest_path}"
        )

    config_output_path = (
        OUTPUT_DIR / "exact_baseline_config.json"
    )

    config_output_path.write_text(
        json.dumps(
            config,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    graph_output = inspect_baseline_graph(
        manifest_path
    )

    match_output, forward_output = (
        extract_source_blocks()
    )

    print()
    print("=" * 100)
    print("AUDIT COMPLETED")
    print("=" * 100)
    print(f"Config : {config_output_path}")
    print(f"Graph  : {graph_output}")
    print(f"Matches: {match_output}")
    print(f"Classes: {forward_output}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print()
        print("=" * 100)
        print("AUDIT FAILED")
        print("=" * 100)
        print(
            f"{type(error).__name__}: {error}"
        )
        sys.exit(1)