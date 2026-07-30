from __future__ import annotations

import ast
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

import torch


PROJECT_ROOTS = [
    Path(r"D:\soyoung\cad_uvnet_pair"),
    Path(r"D:\soyoung\CAD_INTERFACE_PAIR"),
]

BASELINE_DIR = Path(
    r"D:\soyoung\cad_uvnet_pair\outputs\uvnet_gatv2_type_fusion_full_v2"
)

OUTPUT_DIR = Path.cwd() / "chapter3_model_pipeline_audit"

SKIP_DIRECTORY_NAMES = {
    ".git",
    ".idea",
    ".vscode",
    "__pycache__",
    "site-packages",
    "env",
    "venv",
    ".venv",
    "cad_interface_pair_env",
    "chapter3_model_pipeline_audit",
    "chapter4_baseline_audit",
    "chapter4_baseline_figures",
}

FILE_SCORE_TOKENS = {
    "type_fusion": 8,
    "face_cnn": 6,
    "edge_cnn": 6,
    "gatv2conv": 5,
    "cross_attention": 5,
    "cross_attn": 5,
    "multiheadattention": 5,
    "binary_cross_entropy_with_logits": 4,
    "bcewithlogitsloss": 4,
    "global_mean_pool": 4,
    "face_surface_grid": 4,
    "edge_curve_grid": 4,
    "edge_attr": 2,
    "data.x": 2,
    "torch.cat": 2,
    "pair_feature": 2,
    "pair_feat": 2,
}

ITEM_PATTERNS = {
    "1_face_uv_grid_shape": [
        r"face_surface_grid",
        r"face_uv_grid",
        r"face_grid",
        r"face_points",
        r"face_normals",
        r"trimming_mask",
        r"trim_mask",
        r"reshape\s*\(",
        r"view\s*\(",
        r"permute\s*\(",
    ],
    "2_edge_curve_sample_count": [
        r"edge_curve_grid",
        r"edge_uv_grid",
        r"edge_grid",
        r"edge_points",
        r"edge_tangents",
        r"curve_samples",
        r"edge_samples",
        r"num_edge_samples",
        r"sample_count",
        r"reshape\s*\(",
        r"view\s*\(",
    ],
    "3_cnn_output_dimensions": [
        r"face_cnn_dim",
        r"edge_cnn_dim",
        r"face_encoder",
        r"edge_encoder",
        r"conv2d",
        r"conv1d",
        r"adaptiveavgpool",
        r"linear\s*\(",
    ],
    "4_x48_edge_attr41_usage": [
        r"data\.x",
        r"\.x\b",
        r"edge_attr",
        r"node_dim",
        r"edge_dim",
        r"x_dim",
        r"in_channels",
        r"48",
        r"41",
    ],
    "5_type_fusion_features": [
        r"type_fusion",
        r"surface_type",
        r"curve_type",
        r"face_type",
        r"edge_type",
        r"type_embedding",
        r"type_embed",
        r"one_hot",
        r"categorical",
    ],
    "6_processing_order": [
        r"gatv2",
        r"cross_attention",
        r"cross_attn",
        r"multiheadattention",
        r"global_mean_pool",
        r"mean_pool",
        r"pool",
        r"forward\s*\(",
    ],
    "7_pair_fusion_formula": [
        r"pair_feature",
        r"pair_feat",
        r"torch\.cat",
        r"torch\.abs",
        r"\.abs\s*\(",
        r"abs\s*\(",
        r"elementwise",
        r"hadamard",
        r"z_a",
        r"z_b",
        r"emb_a",
        r"emb_b",
    ],
    "8_loss_function": [
        r"binary_cross_entropy_with_logits",
        r"bcewithlogitsloss",
        r"binary_cross_entropy",
        r"bceloss",
        r"criterion",
        r"loss_fn",
        r"loss\s*=",
    ],
}

CHECKPOINT_KEY_TOKENS = {
    "face",
    "edge",
    "cnn",
    "gat",
    "cross",
    "attention",
    "type",
    "fusion",
    "classifier",
    "mlp",
    "pool",
    "head",
}


def print_section(title: str) -> None:
    print()
    print("=" * 110)
    print(title)
    print("=" * 110)


def safe_read_text(path: Path) -> str:
    encodings = ["utf-8", "utf-8-sig", "cp949", "latin-1"]

    for encoding in encodings:
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
        except OSError:
            return ""

    return ""


def should_skip(path: Path) -> bool:
    return any(
        part.lower() in {name.lower() for name in SKIP_DIRECTORY_NAMES}
        for part in path.parts
    )


def collect_python_files() -> list[Path]:
    files: list[Path] = []

    for root in PROJECT_ROOTS:
        if not root.exists():
            continue

        for path in root.rglob("*.py"):
            if should_skip(path):
                continue

            if path.name.startswith("inspect_chapter3_model_pipeline"):
                continue

            files.append(path)

    return sorted(set(files))


def score_source_file(path: Path, text: str) -> int:
    lower_text = text.lower()
    score = 0

    for token, weight in FILE_SCORE_TOKENS.items():
        if token in lower_text:
            score += weight

    lower_name = path.name.lower()

    if "uvnet" in lower_name:
        score += 5

    if "pair" in lower_name:
        score += 3

    if "train" in lower_name:
        score += 2

    if "type" in lower_name or "fusion" in lower_name:
        score += 3

    return score


def build_candidate_file_table(
    python_files: list[Path],
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []

    for path in python_files:
        text = safe_read_text(path)

        if not text:
            continue

        score = score_source_file(path, text)

        if score <= 0:
            continue

        candidates.append(
            {
                "path": str(path),
                "score": score,
                "line_count": len(text.splitlines()),
            }
        )

    candidates.sort(
        key=lambda row: (-int(row["score"]), str(row["path"]))
    )

    return candidates


def write_candidate_csv(
    candidates: list[dict[str, Any]],
) -> Path:
    output_path = OUTPUT_DIR / "candidate_source_files.csv"

    with output_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["score", "line_count", "path"],
        )
        writer.writeheader()
        writer.writerows(candidates)

    return output_path


def collect_pattern_matches(
    python_files: list[Path],
    context_size: int = 7,
) -> dict[str, list[dict[str, Any]]]:
    results: dict[str, list[dict[str, Any]]] = {
        item_name: []
        for item_name in ITEM_PATTERNS
    }

    compiled_patterns = {
        item_name: [
            re.compile(pattern, re.IGNORECASE)
            for pattern in patterns
        ]
        for item_name, patterns in ITEM_PATTERNS.items()
    }

    for path in python_files:
        text = safe_read_text(path)

        if not text:
            continue

        lines = text.splitlines()

        for item_name, patterns in compiled_patterns.items():
            matched_line_numbers: set[int] = set()

            for line_index, line in enumerate(lines):
                if any(pattern.search(line) for pattern in patterns):
                    matched_line_numbers.add(line_index)

            for line_index in sorted(matched_line_numbers):
                start_index = max(0, line_index - context_size)
                end_index = min(
                    len(lines),
                    line_index + context_size + 1,
                )

                context_lines = []

                for index in range(start_index, end_index):
                    marker = ">>" if index == line_index else "  "
                    context_lines.append(
                        f"{marker} {index + 1:5d}: {lines[index]}"
                    )

                results[item_name].append(
                    {
                        "path": str(path),
                        "line": line_index + 1,
                        "matched_text": lines[line_index].strip(),
                        "context": "\n".join(context_lines),
                    }
                )

    return results


def rank_item_matches(
    item_matches: list[dict[str, Any]],
    candidate_scores: dict[str, int],
) -> list[dict[str, Any]]:
    return sorted(
        item_matches,
        key=lambda match: (
            -candidate_scores.get(str(match["path"]), 0),
            str(match["path"]),
            int(match["line"]),
        ),
    )


def write_source_evidence(
    matches: dict[str, list[dict[str, Any]]],
    candidate_scores: dict[str, int],
) -> Path:
    output_path = OUTPUT_DIR / "chapter3_source_evidence.txt"

    with output_path.open("w", encoding="utf-8") as file:
        for item_name, item_matches in matches.items():
            file.write("=" * 110 + "\n")
            file.write(item_name + "\n")
            file.write("=" * 110 + "\n")

            ranked_matches = rank_item_matches(
                item_matches,
                candidate_scores,
            )

            if not ranked_matches:
                file.write("No matches found.\n\n")
                continue

            for match in ranked_matches[:80]:
                path = str(match["path"])
                line = int(match["line"])
                score = candidate_scores.get(path, 0)

                file.write(
                    f"\nFILE: {path}\n"
                    f"LINE: {line}\n"
                    f"CANDIDATE SCORE: {score}\n"
                )
                file.write(str(match["context"]))
                file.write("\n")

            file.write("\n")

    return output_path


def extract_relevant_forward_blocks(
    candidates: list[dict[str, Any]],
) -> Path:
    output_path = OUTPUT_DIR / "candidate_forward_blocks.txt"

    with output_path.open("w", encoding="utf-8") as file:
        for candidate in candidates[:15]:
            path = Path(str(candidate["path"]))
            text = safe_read_text(path)

            if not text:
                continue

            try:
                tree = ast.parse(text)
            except SyntaxError:
                continue

            lines = text.splitlines()

            for node in ast.walk(tree):
                if not isinstance(node, ast.ClassDef):
                    continue

                forward_nodes = [
                    child
                    for child in node.body
                    if isinstance(
                        child,
                        (ast.FunctionDef, ast.AsyncFunctionDef),
                    )
                    and child.name == "forward"
                ]

                if not forward_nodes:
                    continue

                class_start = max(0, node.lineno - 1)
                class_end = getattr(node, "end_lineno", node.lineno)
                class_text = "\n".join(lines[class_start:class_end])
                lower_class_text = class_text.lower()

                relevant_tokens = [
                    "face",
                    "edge",
                    "gat",
                    "cross",
                    "attention",
                    "fusion",
                    "pair",
                ]

                if not any(
                    token in lower_class_text
                    for token in relevant_tokens
                ):
                    continue

                file.write("=" * 110 + "\n")
                file.write(f"FILE: {path}\n")
                file.write(f"CLASS: {node.name}\n")
                file.write(
                    f"LINES: {node.lineno}-{class_end}\n"
                )
                file.write("=" * 110 + "\n")
                file.write(class_text)
                file.write("\n\n")

    return output_path


def load_torch_file(path: Path) -> Any:
    try:
        return torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        return torch.load(path, map_location="cpu")


def find_checkpoint() -> Path | None:
    preferred_names = [
        "best_model.pt",
        "best_model.pth",
        "best.pt",
        "model_best.pt",
        "checkpoint_best.pt",
        "checkpoint.pt",
        "model.pt",
    ]

    for name in preferred_names:
        direct_path = BASELINE_DIR / name

        if direct_path.exists():
            return direct_path

    candidates = []

    for extension in ("*.pt", "*.pth"):
        for path in BASELINE_DIR.rglob(extension):
            lower_name = path.name.lower()

            if "prediction" in lower_name:
                continue

            candidates.append(path)

    if not candidates:
        return None

    candidates.sort(
        key=lambda path: (
            "best" not in path.name.lower(),
            path.name.lower(),
        )
    )

    return candidates[0]


def get_state_dict(checkpoint: Any) -> dict[str, Any] | None:
    if not isinstance(checkpoint, dict):
        return None

    possible_keys = [
        "model_state_dict",
        "state_dict",
        "model",
        "network",
        "net",
    ]

    for key in possible_keys:
        value = checkpoint.get(key)

        if isinstance(value, dict):
            return value

    tensor_count = sum(
        isinstance(value, torch.Tensor)
        for value in checkpoint.values()
    )

    if tensor_count > 0:
        return checkpoint

    return None


def inspect_checkpoint() -> Path:
    output_path = OUTPUT_DIR / "checkpoint_parameter_shapes.txt"
    checkpoint_path = find_checkpoint()

    with output_path.open("w", encoding="utf-8") as file:
        if checkpoint_path is None:
            file.write("No checkpoint file was found.\n")
            return output_path

        file.write(f"CHECKPOINT: {checkpoint_path}\n\n")

        try:
            checkpoint = load_torch_file(checkpoint_path)
        except Exception as error:
            file.write(
                f"Failed to load checkpoint: "
                f"{type(error).__name__}: {error}\n"
            )
            return output_path

        if isinstance(checkpoint, dict):
            file.write(
                "TOP-LEVEL KEYS:\n"
                + "\n".join(str(key) for key in checkpoint.keys())
                + "\n\n"
            )

        state_dict = get_state_dict(checkpoint)

        if state_dict is None:
            file.write("A model state dictionary was not found.\n")
            return output_path

        file.write("RELEVANT PARAMETER SHAPES\n")
        file.write("=" * 110 + "\n")

        for key, value in sorted(state_dict.items()):
            lower_key = str(key).lower()

            if not any(
                token in lower_key
                for token in CHECKPOINT_KEY_TOKENS
            ):
                continue

            shape = (
                tuple(value.shape)
                if hasattr(value, "shape")
                else "no shape"
            )

            dtype = getattr(value, "dtype", "unknown")

            file.write(
                f"{key}\n"
                f"    shape={shape}, dtype={dtype}\n"
            )

        file.write("\nALL PARAMETER SHAPES\n")
        file.write("=" * 110 + "\n")

        for key, value in sorted(state_dict.items()):
            shape = (
                tuple(value.shape)
                if hasattr(value, "shape")
                else "no shape"
            )

            dtype = getattr(value, "dtype", "unknown")

            file.write(
                f"{key}: shape={shape}, dtype={dtype}\n"
            )

    return output_path


def inspect_final_metrics_config() -> Path:
    output_path = OUTPUT_DIR / "baseline_config.json"
    metrics_path = BASELINE_DIR / "final_metrics.json"

    if not metrics_path.exists():
        output_path.write_text(
            json.dumps(
                {"error": "final_metrics.json was not found"},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return output_path

    with metrics_path.open("r", encoding="utf-8") as file:
        metrics = json.load(file)

    config = metrics.get("config", {})

    output_path.write_text(
        json.dumps(
            config,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return output_path


def find_manifest_candidates() -> list[Path]:
    candidates: list[Path] = []

    for root in PROJECT_ROOTS:
        if not root.exists():
            continue

        for pattern in (
            "*graph_manifest*.csv",
            "*manifest*.csv",
        ):
            for path in root.rglob(pattern):
                if should_skip(path):
                    continue

                candidates.append(path)

    return sorted(set(candidates))


def path_from_manifest(manifest_path: Path) -> Path | None:
    possible_columns = [
        "graph_path",
        "path",
        "file_path",
        "absolute_path",
        "pt_path",
        "processed_path",
    ]

    try:
        with manifest_path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as file:
            reader = csv.DictReader(file)

            if not reader.fieldnames:
                return None

            selected_columns = [
                column
                for column in possible_columns
                if column in reader.fieldnames
            ]

            if not selected_columns:
                selected_columns = [
                    column
                    for column in reader.fieldnames
                    if "path" in column.lower()
                ]

            for row_index, row in enumerate(reader):
                if row_index > 300:
                    break

                for column in selected_columns:
                    raw_value = str(row.get(column, "")).strip()

                    if not raw_value:
                        continue

                    candidate = Path(raw_value)

                    if not candidate.is_absolute():
                        candidates = [
                            manifest_path.parent / candidate,
                            PROJECT_ROOTS[0] / candidate,
                            PROJECT_ROOTS[1] / candidate,
                        ]
                    else:
                        candidates = [candidate]

                    for resolved_candidate in candidates:
                        if (
                            resolved_candidate.exists()
                            and resolved_candidate.suffix.lower()
                            in {".pt", ".pth"}
                        ):
                            return resolved_candidate

    except Exception:
        return None

    return None


def find_graph_sample() -> tuple[Path | None, Path | None]:
    manifests = find_manifest_candidates()

    for manifest in manifests:
        graph_path = path_from_manifest(manifest)

        if graph_path is not None:
            return graph_path, manifest

    likely_directories = [
        Path(r"D:\soyoung\cad_uvnet_pair\outputs\uvnet_paper_brep_graphs_full"),
        Path(r"D:\soyoung\cad_uvnet_pair\data"),
        Path(r"D:\soyoung\cad_uvnet_pair\graphs"),
        Path(r"D:\soyoung\CAD_INTERFACE_PAIR\data"),
    ]

    for directory in likely_directories:
        if not directory.exists():
            continue

        checked_count = 0

        for path in directory.rglob("*.pt"):
            checked_count += 1

            if checked_count > 2000:
                break

            lower_name = path.name.lower()

            if any(
                token in lower_name
                for token in ("model", "checkpoint", "best")
            ):
                continue

            return path, None

    return None, None


def object_items(value: Any) -> list[tuple[str, Any]]:
    if isinstance(value, dict):
        return list(value.items())

    keys_attribute = getattr(value, "keys", None)

    if callable(keys_attribute):
        try:
            keys = list(keys_attribute())
        except Exception:
            keys = []
    elif keys_attribute is not None:
        try:
            keys = list(keys_attribute)
        except Exception:
            keys = []
    else:
        keys = []

    items = []

    for key in keys:
        try:
            items.append((str(key), value[key]))
        except Exception:
            try:
                items.append((str(key), getattr(value, str(key))))
            except Exception:
                continue

    return items


def describe_value(value: Any) -> str:
    value_type = type(value).__name__

    if hasattr(value, "shape"):
        shape = tuple(value.shape)
        dtype = getattr(value, "dtype", "unknown")

        return (
            f"type={value_type}, shape={shape}, "
            f"dtype={dtype}"
        )

    if isinstance(value, (list, tuple)):
        return f"type={value_type}, length={len(value)}"

    if isinstance(value, dict):
        return (
            f"type=dict, keys={list(value.keys())[:20]}"
        )

    return f"type={value_type}, value={value}"


def inspect_graph_sample() -> Path:
    output_path = OUTPUT_DIR / "graph_sample_shapes.txt"
    graph_path, manifest_path = find_graph_sample()

    with output_path.open("w", encoding="utf-8") as file:
        if manifest_path is not None:
            file.write(f"MANIFEST: {manifest_path}\n")

        if graph_path is None:
            file.write("A graph sample could not be located.\n")
            return output_path

        file.write(f"GRAPH SAMPLE: {graph_path}\n\n")

        try:
            graph = load_torch_file(graph_path)
        except Exception as error:
            file.write(
                f"Failed to load graph: "
                f"{type(error).__name__}: {error}\n"
            )
            return output_path

        file.write(f"OBJECT TYPE: {type(graph).__name__}\n\n")

        items = object_items(graph)

        if not items:
            file.write(
                "No attributes could be enumerated from the graph object.\n"
            )
            return output_path

        file.write("ALL GRAPH ATTRIBUTES\n")
        file.write("=" * 110 + "\n")

        for key, value in items:
            file.write(
                f"{key}: {describe_value(value)}\n"
            )

        file.write("\nRELEVANT GRAPH ATTRIBUTES\n")
        file.write("=" * 110 + "\n")

        relevant_tokens = {
            "x",
            "edge_attr",
            "face",
            "edge",
            "grid",
            "uv",
            "point",
            "normal",
            "tangent",
            "mask",
            "type",
        }

        for key, value in items:
            lower_key = key.lower()

            if not any(
                token in lower_key
                for token in relevant_tokens
            ):
                continue

            file.write(
                f"{key}: {describe_value(value)}\n"
            )

    return output_path


def write_summary(
    candidates: list[dict[str, Any]],
    matches: dict[str, list[dict[str, Any]]],
    checkpoint_path: Path,
    graph_path: Path,
) -> Path:
    output_path = OUTPUT_DIR / "chapter3_audit_summary.txt"

    with output_path.open("w", encoding="utf-8") as file:
        file.write("CHAPTER 3 MODEL PIPELINE AUDIT SUMMARY\n")
        file.write("=" * 110 + "\n\n")

        file.write("TOP SOURCE CANDIDATES\n")
        file.write("-" * 110 + "\n")

        for index, candidate in enumerate(candidates[:20], start=1):
            file.write(
                f"[{index:02d}] score={candidate['score']:>3} "
                f"| lines={candidate['line_count']:>5} "
                f"| {candidate['path']}\n"
            )

        file.write("\nEVIDENCE COUNTS\n")
        file.write("-" * 110 + "\n")

        for item_name, item_matches in matches.items():
            file.write(
                f"{item_name}: {len(item_matches)} matches\n"
            )

        file.write("\nOUTPUT FILES\n")
        file.write("-" * 110 + "\n")
        file.write(
            f"checkpoint_parameter_shapes: {checkpoint_path}\n"
        )
        file.write(f"graph_sample_shapes: {graph_path}\n")

    return output_path


def main() -> None:
    print("=" * 110)
    print("CHAPTER 3 MODEL PIPELINE AUDIT")
    print("=" * 110)
    print(f"Current directory: {Path.cwd()}")
    print(f"Baseline directory: {BASELINE_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")

    if not BASELINE_DIR.exists():
        raise FileNotFoundError(
            f"Baseline directory does not exist: {BASELINE_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print_section("1. SEARCHING SOURCE FILES")
    python_files = collect_python_files()
    print(f"Python files checked: {len(python_files):,}")

    candidates = build_candidate_file_table(python_files)
    candidate_scores = {
        str(candidate["path"]): int(candidate["score"])
        for candidate in candidates
    }

    for index, candidate in enumerate(candidates[:20], start=1):
        print(
            f"[{index:02d}] score={candidate['score']:>3} "
            f"| {candidate['path']}"
        )

    candidate_csv_path = write_candidate_csv(candidates)

    print_section("2. COLLECTING EVIDENCE FOR THE EIGHT ITEMS")
    matches = collect_pattern_matches(python_files)

    for item_name, item_matches in matches.items():
        print(f"{item_name}: {len(item_matches):,} matches")

    source_evidence_path = write_source_evidence(
        matches,
        candidate_scores,
    )

    forward_blocks_path = extract_relevant_forward_blocks(
        candidates
    )

    print_section("3. INSPECTING BASELINE CONFIGURATION")
    config_path = inspect_final_metrics_config()
    print(f"Saved: {config_path}")

    print_section("4. INSPECTING MODEL CHECKPOINT")
    checkpoint_report_path = inspect_checkpoint()
    print(f"Saved: {checkpoint_report_path}")

    print_section("5. INSPECTING GRAPH SAMPLE")
    graph_report_path = inspect_graph_sample()
    print(f"Saved: {graph_report_path}")

    summary_path = write_summary(
        candidates=candidates,
        matches=matches,
        checkpoint_path=checkpoint_report_path,
        graph_path=graph_report_path,
    )

    print_section("6. AUDIT COMPLETED")
    print(f"Candidate files : {candidate_csv_path}")
    print(f"Source evidence : {source_evidence_path}")
    print(f"Forward blocks  : {forward_blocks_path}")
    print(f"Baseline config : {config_path}")
    print(f"Checkpoint info : {checkpoint_report_path}")
    print(f"Graph shapes    : {graph_report_path}")
    print(f"Summary         : {summary_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print()
        print("=" * 110)
        print("AUDIT FAILED")
        print("=" * 110)
        print(f"{type(error).__name__}: {error}")
        sys.exit(1)