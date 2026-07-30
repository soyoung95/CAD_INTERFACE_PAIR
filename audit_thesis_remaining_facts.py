from __future__ import annotations

import ast
import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(r"D:\soyoung\cad_uvnet_pair")
RUN_DIR = PROJECT_ROOT / r"outputs\uvnet_gatv2_type_fusion_full_v2"
REPORT_PATH = Path(r"D:\soyoung\CAD_INTERFACE_PAIR\thesis_remaining_facts_report.txt")

TARGET_SCRIPT_CANDIDATES = [
    PROJECT_ROOT / r"final_uvnet_gnn_code_package_20260607\01_core_pipeline\train_uvnet_gatv2_type_fusion_full.py",
    PROJECT_ROOT / r"github_uvnet_gnn_joint_prediction\gnn\train_uvnet_gatv2_type_fusion_full.py",
]

PREPROCESS_SCRIPT_CANDIDATES = [
    PROJECT_ROOT / r"final_uvnet_gnn_code_package_20260607\01_core_pipeline\preprocess_uvnet_paper_brep_graphs.py",
    PROJECT_ROOT / r"github_uvnet_gnn_joint_prediction\preprocess_uvnet_paper_brep_graphs.py",
]

WANTED_ARG_NAMES = {
    "epochs",
    "batch_size",
    "lr",
    "learning_rate",
    "weight_decay",
    "hidden_dim",
    "face_cnn_dim",
    "edge_cnn_dim",
    "num_layers",
    "heads",
    "cross_heads",
    "dropout",
    "patience",
    "threshold",
    "threshold_metric",
    "max_cross_nodes",
    "output_dir",
}

FIGURE_KEYWORDS = (
    "loss",
    "accuracy",
    "acc",
    "auc",
    "f1",
    "roc",
    "confusion",
    "score",
    "prediction",
    "training",
    "history",
)


class Reporter:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def write(self, text: str = "") -> None:
        print(text)
        self.lines.append(text)

    def section(self, title: str) -> None:
        self.write()
        self.write("=" * 100)
        self.write(title)
        self.write("=" * 100)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.lines), encoding="utf-8")


def safe_read_text(path: Path) -> str:
    for encoding in ("utf-8", "utf-8-sig", "cp949"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def first_existing(paths: Iterable[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def load_json(path: Path) -> Any:
    return json.loads(safe_read_text(path))


def find_json_with_vocab(root: Path, reporter: Reporter) -> list[tuple[Path, dict[str, Any]]]:
    found: list[tuple[Path, dict[str, Any]]] = []
    skip_parts = {
        ".git",
        "__pycache__",
        "node_modules",
        "site-packages",
        "Lib",
        "env",
        "venv",
    }

    for current_root, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in skip_parts]
        for name in files:
            if not name.lower().endswith(".json"):
                continue
            path = Path(current_root) / name
            try:
                text = safe_read_text(path)
            except OSError:
                continue
            if "surface_type_to_id" not in text and "curve_type_to_id" not in text:
                continue
            try:
                payload = json.loads(text)
            except Exception:
                continue

            candidates: list[dict[str, Any]] = []
            if isinstance(payload, dict):
                candidates.append(payload)
                for value in payload.values():
                    if isinstance(value, dict):
                        candidates.append(value)

            for candidate in candidates:
                if (
                    "surface_type_to_id" in candidate
                    or "curve_type_to_id" in candidate
                ):
                    found.append((path, candidate))
                    break
    return found


def extract_sequential_block(source: str, anchor: str) -> str | None:
    start = source.find(anchor)
    if start < 0:
        return None

    line_start = source.rfind("\n", 0, start) + 1
    paren_start = source.find("(", start)
    if paren_start < 0:
        return None

    depth = 0
    in_string: str | None = None
    escaped = False

    for idx in range(paren_start, len(source)):
        ch = source[idx]
        if in_string is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_string:
                in_string = None
            continue

        if ch in ("'", '"'):
            in_string = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                line_end = source.find("\n", idx)
                if line_end < 0:
                    line_end = len(source)
                return source[line_start:line_end].rstrip()
    return None


def node_source(source: str, node: ast.AST) -> str:
    segment = ast.get_source_segment(source, node)
    if segment:
        return segment
    if hasattr(node, "lineno"):
        lines = source.splitlines()
        start = max(0, int(node.lineno) - 1)
        end = min(len(lines), int(getattr(node, "end_lineno", node.lineno)))
        return "\n".join(lines[start:end])
    return repr(node)


def call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = call_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def actual_loss_nodes(source: str) -> list[tuple[int, str, str]]:
    tree = ast.parse(source)
    results: list[tuple[int, str, str]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = call_name(node.func).lower()
            if any(token in name for token in (
                "binary_cross_entropy",
                "bcewithlogitsloss",
                "triplet",
                "contrastive",
                "focal",
            )):
                results.append(
                    (int(getattr(node, "lineno", -1)), "CALL", node_source(source, node))
                )
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets: list[ast.AST] = []
            if isinstance(node, ast.Assign):
                targets = list(node.targets)
            else:
                targets = [node.target]

            target_names = []
            for target in targets:
                if isinstance(target, ast.Name):
                    target_names.append(target.id.lower())
                elif isinstance(target, ast.Attribute):
                    target_names.append(target.attr.lower())

            if any(name in {"loss", "total_loss", "classification_loss"} for name in target_names):
                results.append(
                    (int(getattr(node, "lineno", -1)), "ASSIGN", node_source(source, node))
                )

    unique: dict[tuple[int, str, str], None] = {}
    for item in sorted(results, key=lambda x: (x[0], x[1], x[2])):
        unique[item] = None
    return list(unique.keys())


def parser_defaults(source: str) -> dict[str, str]:
    defaults: dict[str, str] = {}
    tree = ast.parse(source)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Attribute) or node.func.attr != "add_argument":
            continue
        if not node.args:
            continue
        option_node = node.args[0]
        if not isinstance(option_node, ast.Constant) or not isinstance(option_node.value, str):
            continue
        option = option_node.value
        if not option.startswith("--"):
            continue
        name = option[2:].replace("-", "_")
        if name not in WANTED_ARG_NAMES:
            continue

        default_repr = "[not specified]"
        for keyword in node.keywords:
            if keyword.arg == "default":
                default_repr = ast.unparse(keyword.value)
                break
        defaults[name] = default_repr
    return defaults


def flatten_dict(payload: Any, prefix: str = "") -> list[tuple[str, Any]]:
    rows: list[tuple[str, Any]] = []
    if isinstance(payload, dict):
        for key, value in payload.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, dict):
                rows.extend(flatten_dict(value, path))
            else:
                rows.append((path, value))
    return rows


def inspect_checkpoint(path: Path, reporter: Reporter) -> None:
    try:
        import torch
    except Exception as exc:
        reporter.write(f"[ERROR] torch import failed: {exc}")
        return

    try:
        payload = torch.load(path, map_location="cpu")
    except Exception as exc:
        reporter.write(f"[ERROR] checkpoint read failed: {exc}")
        return

    if not isinstance(payload, dict):
        reporter.write(f"Checkpoint type: {type(payload).__name__}")
        return

    reporter.write(f"Checkpoint keys: {sorted(payload.keys())}")

    for key in ("args", "config", "hparams", "hyperparameters", "train_args"):
        if key not in payload:
            continue
        value = payload[key]
        reporter.write(f"{key} = {value}")

    for key in (
        "epoch",
        "best_epoch",
        "val_acc_05",
        "val_auc",
        "selected_threshold",
        "threshold",
    ):
        if key in payload:
            reporter.write(f"{key} = {payload[key]}")


def candidate_run_metadata(run_dir: Path) -> list[Path]:
    if not run_dir.exists():
        return []
    keywords = (
        "arg",
        "config",
        "command",
        "cmd",
        "run",
        "metric",
        "metadata",
        "setting",
        "hparam",
    )
    result: list[Path] = []
    for path in run_dir.iterdir():
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".json", ".txt", ".yaml", ".yml", ".bat", ".cmd", ".log"}:
            continue
        if any(keyword in path.name.lower() for keyword in keywords):
            result.append(path)
    return sorted(result)


def search_command_references(root: Path, output_dir_name: str) -> list[tuple[Path, int, str]]:
    matches: list[tuple[Path, int, str]] = []
    extensions = {".bat", ".cmd", ".ps1", ".txt", ".log", ".md", ".py", ".json"}
    skip_parts = {".git", "__pycache__", "node_modules", "site-packages", "Lib"}

    for current_root, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in skip_parts]
        for name in files:
            path = Path(current_root) / name
            if path.suffix.lower() not in extensions:
                continue
            try:
                text = safe_read_text(path)
            except OSError:
                continue
            if output_dir_name not in text:
                continue
            for lineno, line in enumerate(text.splitlines(), start=1):
                if output_dir_name in line:
                    matches.append((path, lineno, line.strip()))
                    if len(matches) >= 50:
                        return matches
    return matches


def csv_summary(path: Path) -> str:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, [])
            row_count = sum(1 for _ in reader)
        return f"rows={row_count}, columns={header}"
    except Exception as exc:
        return f"[ERROR] {exc}"


def image_dimensions(path: Path) -> str:
    if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}:
        return ""
    try:
        from PIL import Image
        with Image.open(path) as image:
            width, height = image.size
        return f"{width}x{height}"
    except Exception as exc:
        return f"[ERROR: {exc}]"


def figure_source_files(project_root: Path, run_dir: Path) -> list[Path]:
    result: list[Path] = []
    seen: set[Path] = set()

    search_roots = [run_dir]
    for child in project_root.iterdir() if project_root.exists() else []:
        if child.is_dir() and any(keyword in child.name.lower() for keyword in (
            "visual",
            "figure",
            "plot",
            "dashboard",
            "review",
            "roc",
            "result",
        )):
            search_roots.append(child)

    allowed = {".csv", ".png", ".jpg", ".jpeg", ".pdf", ".svg"}
    for root in search_roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in allowed:
                continue
            lower_name = path.name.lower()
            if path.suffix.lower() == ".csv" or any(keyword in lower_name for keyword in FIGURE_KEYWORDS):
                resolved = path.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    result.append(path)
    return sorted(result)


def main() -> int:
    reporter = Reporter()
    reporter.write("THESIS REMAINING FACTS AUDIT")
    reporter.write(f"Project root: {PROJECT_ROOT}")
    reporter.write(f"Run directory: {RUN_DIR}")

    target_script = first_existing(TARGET_SCRIPT_CANDIDATES)
    preprocess_script = first_existing(PREPROCESS_SCRIPT_CANDIDATES)

    reporter.section("1. SURFACE / CURVE VOCABULARY")
    vocab_hits = find_json_with_vocab(PROJECT_ROOT, reporter)
    if not vocab_hits:
        reporter.write("[NOT FOUND] No JSON containing surface_type_to_id or curve_type_to_id.")
        if preprocess_script:
            reporter.write(f"Preprocess script: {preprocess_script}")
            source = safe_read_text(preprocess_script)
            for key in ("surface_type_to_id", "curve_type_to_id"):
                for match in re.finditer(key, source):
                    line = source.count("\n", 0, match.start()) + 1
                    reporter.write(f"{key} source line: {line}")
    else:
        for path, payload in vocab_hits:
            reporter.write(f"File: {path}")
            if "surface_type_to_id" in payload:
                reporter.write(
                    "surface_type_to_id = "
                    + json.dumps(payload["surface_type_to_id"], ensure_ascii=False, indent=2)
                )
            if "curve_type_to_id" in payload:
                reporter.write(
                    "curve_type_to_id = "
                    + json.dumps(payload["curve_type_to_id"], ensure_ascii=False, indent=2)
                )

    reporter.section("2. FINAL MODEL CLASSIFIER")
    if target_script is None:
        reporter.write("[NOT FOUND] Final training script.")
    else:
        reporter.write(f"Script: {target_script}")
        source = safe_read_text(target_script)
        block = extract_sequential_block(source, "self.classifier = nn.Sequential")
        if block:
            reporter.write(block)
        else:
            reporter.write("[NOT FOUND] self.classifier block")

    reporter.section("3. FINAL TRAINING ARGS / COMMAND")
    if target_script is not None:
        defaults = parser_defaults(safe_read_text(target_script))
        reporter.write("Parser defaults:")
        for key in sorted(defaults):
            reporter.write(f"  {key} = {defaults[key]}")

    checkpoint_path = RUN_DIR / "best_model.pt"
    if checkpoint_path.exists():
        reporter.write()
        reporter.write(f"Checkpoint: {checkpoint_path}")
        inspect_checkpoint(checkpoint_path, reporter)
    else:
        reporter.write(f"[NOT FOUND] {checkpoint_path}")

    metadata_files = candidate_run_metadata(RUN_DIR)
    reporter.write()
    reporter.write("Run metadata candidates:")
    if not metadata_files:
        reporter.write("  [NONE]")
    for path in metadata_files:
        reporter.write(f"  {path}")
        if path.suffix.lower() == ".json":
            try:
                payload = load_json(path)
                for key, value in flatten_dict(payload):
                    simple_key = key.split(".")[-1]
                    if simple_key in WANTED_ARG_NAMES or simple_key in {
                        "best_epoch",
                        "best_metric",
                        "best_value",
                        "selected_threshold_from_validation",
                        "threshold_selection_metric",
                    }:
                        reporter.write(f"    {key} = {value}")
            except Exception as exc:
                reporter.write(f"    [ERROR] {exc}")

    command_hits = search_command_references(PROJECT_ROOT, RUN_DIR.name)
    reporter.write()
    reporter.write(f"Files referencing output directory '{RUN_DIR.name}':")
    if not command_hits:
        reporter.write("  [NONE]")
    for path, lineno, line in command_hits:
        reporter.write(f"  {path}:{lineno}: {line}")

    reporter.section("4. ACTUAL LOSS IMPLEMENTATION")
    if target_script is None:
        reporter.write("[NOT FOUND] Final training script.")
    else:
        source = safe_read_text(target_script)
        nodes = actual_loss_nodes(source)
        if not nodes:
            reporter.write("[NOT FOUND] Executable BCE / Triplet / loss assignment nodes.")
        for lineno, kind, segment in nodes:
            reporter.write(f"[{kind}] line {lineno}")
            reporter.write(segment)
            reporter.write("-" * 80)

    reporter.section("5. CSV AND HIGH-RES FIGURE SOURCES")
    source_files = figure_source_files(PROJECT_ROOT, RUN_DIR)
    if not source_files:
        reporter.write("[NOT FOUND] CSV or figure source files.")
    for path in source_files:
        suffix = path.suffix.lower()
        if suffix == ".csv":
            reporter.write(f"CSV: {path}")
            reporter.write(f"     {csv_summary(path)}")
        else:
            dims = image_dimensions(path)
            extra = f", dimensions={dims}" if dims else ""
            reporter.write(f"FIGURE: {path} (size={path.stat().st_size} bytes{extra})")

    reporter.section("6. FINAL STATUS CHECKLIST")
    reporter.write("Confirm the following from the sections above:")
    reporter.write("[ ] Exact surface_type_to_id mapping")
    reporter.write("[ ] Exact curve_type_to_id mapping")
    reporter.write("[ ] Classifier activation functions")
    reporter.write("[ ] Classifier dropout positions and probabilities")
    reporter.write("[ ] Actual final run --epochs and all CLI overrides")
    reporter.write("[ ] Actual loss contains BCE only")
    reporter.write("[ ] No Triplet / Contrastive / Focal term contributes to total loss")
    reporter.write("[ ] Original CSVs exist for every table and chart")
    reporter.write("[ ] High-resolution PNG/PDF/SVG files exist for thesis figures")

    reporter.save(REPORT_PATH)
    reporter.write()
    reporter.write(f"Saved report: {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[FATAL] {type(exc).__name__}: {exc}")
        raise
