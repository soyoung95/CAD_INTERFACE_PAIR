
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# =============================================================================
# PATHS
# =============================================================================

PROJECT_ROOT = Path(r"D:\soyoung\cad_uvnet_pair")
PAIR_ROOT = Path(r"D:\soyoung\CAD_INTERFACE_PAIR\data\pairs")
RUN_DIR = PROJECT_ROOT / r"outputs\uvnet_gatv2_type_fusion_full_v2"

MANIFEST_CANDIDATES = [
    Path(r"D:\soyoung\CAD_INTERFACE_PAIR\data\manifest\graph_manifest_absolute.csv"),
    Path(r"D:\soyoung\CAD_INTERFACE_PAIR\data\manifest\graph_manifest.csv"),
    PROJECT_ROOT / r"data\manifest\graph_manifest_absolute.csv",
    PROJECT_ROOT / r"data\manifest\graph_manifest.csv",
]

THRESHOLD = 0.5
REPORT_PATH = Path(r"D:\soyoung\CAD_INTERFACE_PAIR\thesis_audit_report.txt")

# =============================================================================
# CANDIDATE FIELD NAMES
# =============================================================================

BODY_A_KEYS = [
    "body_a", "part_a", "body1", "part1", "source", "left",
    "body_id_a", "part_id_a", "a_body", "a_part", "body_one", "part_one",
    "graph_a", "graph1", "path_a", "body_path_a", "id_a",
]
BODY_B_KEYS = [
    "body_b", "part_b", "body2", "part2", "target", "right",
    "body_id_b", "part_id_b", "b_body", "b_part", "body_two", "part_two",
    "graph_b", "graph2", "path_b", "body_path_b", "id_b",
]
LABEL_KEYS = ["label", "pair_label", "target_label", "y", "is_joint", "connected"]

ASSEMBLY_A_KEYS = [
    "assembly_a", "assembly_id_a", "assembly_key_a",
    "design_id_a", "source_assembly",
]
ASSEMBLY_B_KEYS = [
    "assembly_b", "assembly_id_b", "assembly_key_b",
    "design_id_b", "target_assembly",
]
COMMON_ASSEMBLY_KEYS = [
    "assembly", "assembly_id", "assembly_key", "design_id", "group_id",
]

BODY_COLUMNS = [
    "body_id", "body", "body_key", "part_id", "part",
    "component_id", "occurrence_id",
]
ASSEMBLY_COLUMNS = [
    "assembly_id", "assembly", "assembly_key", "design_id", "group_id",
]
GRAPH_PATH_COLUMNS = [
    "graph_path", "path", "file_path", "pt_path", "graph_file",
]


class Report:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def add(self, text: str = "") -> None:
        print(text)
        self.lines.append(text)

    def section(self, title: str) -> None:
        self.add()
        self.add("=" * 100)
        self.add(title)
        self.add("=" * 100)

    def save(self) -> None:
        REPORT_PATH.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


report = Report()


def normalize(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().replace("\\", "/")
    if not text:
        return ""
    name = text.rsplit("/", 1)[-1]
    return Path(name).stem


def recursive_find(obj: Any, keys: list[str]) -> Any:
    wanted = {key.lower() for key in keys}

    if isinstance(obj, dict):
        for key, value in obj.items():
            if str(key).lower() in wanted:
                return value
        for value in obj.values():
            found = recursive_find(value, keys)
            if found is not None:
                return found

    if isinstance(obj, (list, tuple)):
        for value in obj:
            found = recursive_find(value, keys)
            if found is not None:
                return found

    return None


def choose_column(columns: list[str], candidates: list[str]) -> str | None:
    lookup = {column.lower(): column for column in columns}

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    for column in columns:
        lower = column.lower()
        if any(candidate.lower() in lower for candidate in candidates):
            return column

    return None


def find_existing(candidates: list[Path]) -> Path | None:
    return next((path for path in candidates if path.exists()), None)


# =============================================================================
# 1. MANIFEST AND PAIR COMPOSITION
# =============================================================================

def load_manifest() -> tuple[dict[str, str], list[Path]]:
    manifest = find_existing(MANIFEST_CANDIDATES)

    if manifest is None:
        report.add("[WARN] Manifest CSV was not found.")
        return {}, []

    frame = pd.read_csv(manifest)
    columns = list(frame.columns)

    body_col = choose_column(columns, BODY_COLUMNS)
    assembly_col = choose_column(columns, ASSEMBLY_COLUMNS)
    path_col = choose_column(columns, GRAPH_PATH_COLUMNS)

    report.add(f"Manifest: {manifest}")
    report.add(f"Body column: {body_col}")
    report.add(f"Assembly column: {assembly_col}")
    report.add(f"Graph path column: {path_col}")

    mapping: dict[str, str] = {}
    graph_paths: list[Path] = []

    if body_col and assembly_col:
        for _, row in frame.iterrows():
            body = normalize(row[body_col])
            assembly = normalize(row[assembly_col])
            if body and assembly:
                mapping[body] = assembly

    if path_col:
        for value in frame[path_col].dropna().astype(str):
            path = Path(value)
            if not path.is_absolute():
                path = manifest.parent / path
            graph_paths.append(path)

    report.add(f"Body-to-assembly mappings: {len(mapping):,}")
    return mapping, graph_paths


def load_pair_records(path: Path) -> list[Any]:
    data = json.loads(path.read_text(encoding="utf-8"))

    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        for key in ["pairs", "records", "samples", "items", "data"]:
            if isinstance(data.get(key), list):
                return data[key]

    raise ValueError(f"Unsupported JSON structure: {path}")


def parse_pair(record: Any) -> tuple[str, str, int | None, str, str]:
    if isinstance(record, (list, tuple)) and len(record) >= 2:
        body_a = normalize(record[0])
        body_b = normalize(record[1])
        label = int(record[2]) if len(record) >= 3 else None
        return body_a, body_b, label, "", ""

    if not isinstance(record, dict):
        return "", "", None, "", ""

    body_a = normalize(recursive_find(record, BODY_A_KEYS))
    body_b = normalize(recursive_find(record, BODY_B_KEYS))

    raw_label = recursive_find(record, LABEL_KEYS)
    try:
        label = int(float(raw_label))
    except (TypeError, ValueError):
        label = None

    assembly_a = normalize(recursive_find(record, ASSEMBLY_A_KEYS))
    assembly_b = normalize(recursive_find(record, ASSEMBLY_B_KEYS))

    if not assembly_a and not assembly_b:
        common = normalize(recursive_find(record, COMMON_ASSEMBLY_KEYS))
        assembly_a = common
        assembly_b = common

    return body_a, body_b, label, assembly_a, assembly_b


def audit_pairs(path: Path, body_to_assembly: dict[str, str]) -> None:
    records = load_pair_records(path)
    counts = Counter()
    examples: list[tuple[str, str, int | None, str, str]] = []

    for record in records:
        body_a, body_b, label, assembly_a, assembly_b = parse_pair(record)

        assembly_a = assembly_a or body_to_assembly.get(body_a, "")
        assembly_b = assembly_b or body_to_assembly.get(body_b, "")

        if len(examples) < 3:
            examples.append((body_a, body_b, label, assembly_a, assembly_b))

        if label == 1:
            counts["positive"] += 1
        elif label == 0:
            counts["negative"] += 1
        else:
            counts["unknown_label"] += 1

        if not assembly_a or not assembly_b:
            counts["unresolved_assembly"] += 1
            continue

        if assembly_a == assembly_b:
            counts["same"] += 1
            counts[f"same_label_{label}"] += 1
        else:
            counts["cross"] += 1
            counts[f"cross_label_{label}"] += 1

    report.add(f"File: {path}")
    report.add(f"Total: {len(records):,}")
    report.add(
        f"Positive={counts['positive']:,}, Negative={counts['negative']:,}, "
        f"Unknown label={counts['unknown_label']:,}"
    )
    report.add(
        f"Same assembly={counts['same']:,} "
        f"(positive={counts['same_label_1']:,}, negative={counts['same_label_0']:,})"
    )
    report.add(
        f"Cross assembly={counts['cross']:,} "
        f"(positive={counts['cross_label_1']:,}, negative={counts['cross_label_0']:,})"
    )
    report.add(f"Unresolved assembly={counts['unresolved_assembly']:,}")
    report.add(f"Parsed examples={examples}")


# =============================================================================
# 2. METRICS
# =============================================================================

def detect_prediction_columns(frame: pd.DataFrame) -> tuple[str | None, str | None, str | None]:
    columns = list(frame.columns)

    label_col = choose_column(
        columns,
        ["label", "target", "y_true", "ground_truth", "gt"],
    )
    score_col = choose_column(
        columns,
        ["score", "probability", "prob", "y_score", "prediction_score"],
    )
    pred_col = choose_column(
        columns,
        ["prediction", "pred", "y_pred", "binary_prediction"],
    )

    return label_col, score_col, pred_col


def calculate_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    scores: np.ndarray | None,
) -> dict[str, float | int]:
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()

    specificity = tn / (tn + fp) if (tn + fp) else float("nan")
    auc = roc_auc_score(labels, scores) if scores is not None else float("nan")

    return {
        "n": len(labels),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "specificity": specificity,
        "f1": f1_score(labels, predictions, zero_division=0),
        "auc": auc,
    }


def audit_prediction_csv(path: Path) -> None:
    frame = pd.read_csv(path)
    label_col, score_col, pred_col = detect_prediction_columns(frame)

    report.add(f"File: {path}")
    report.add(f"Columns: {list(frame.columns)}")
    report.add(f"Detected: label={label_col}, score={score_col}, prediction={pred_col}")

    if label_col is None:
        report.add("[WARN] Label column was not detected.")
        return

    labels = pd.to_numeric(frame[label_col], errors="coerce")
    valid = labels.notna()
    labels_np = labels[valid].astype(int).to_numpy()

    if score_col:
        scores = pd.to_numeric(frame.loc[valid, score_col], errors="coerce")
        score_valid = scores.notna()

        labels_score = labels_np[score_valid.to_numpy()]
        scores_np = scores[score_valid].to_numpy(dtype=float)
        predictions = (scores_np >= THRESHOLD).astype(int)

        metrics = calculate_metrics(labels_score, predictions, scores_np)
        report.add(f"Metrics from score threshold {THRESHOLD}: {metrics}")

    if pred_col:
        predictions = pd.to_numeric(frame.loc[valid, pred_col], errors="coerce")
        pred_valid = predictions.notna()

        labels_pred = labels_np[pred_valid.to_numpy()]
        predictions_np = predictions[pred_valid].astype(int).to_numpy()

        scores_np = None
        if score_col:
            scores_all = pd.to_numeric(frame.loc[valid, score_col], errors="coerce")
            scores_np = scores_all[pred_valid].to_numpy(dtype=float)

        metrics = calculate_metrics(labels_pred, predictions_np, scores_np)
        report.add(f"Metrics from stored prediction: {metrics}")


def audit_final_metrics() -> None:
    path = RUN_DIR / "final_metrics.json"

    if not path.exists():
        report.add("[WARN] final_metrics.json was not found.")
        return

    data = json.loads(path.read_text(encoding="utf-8"))
    key_pattern = re.compile(
        r"(best_epoch|best_metric|best_value|threshold|accuracy|acc|precision|"
        r"recall|specificity|f1|auc|tp|tn|fp|fn|loss)$",
        re.IGNORECASE,
    )

    def walk(obj: Any, prefix: str = "") -> None:
        if isinstance(obj, dict):
            for key, value in obj.items():
                full_key = f"{prefix}.{key}" if prefix else key

                if key_pattern.search(full_key) and isinstance(
                    value, (str, int, float, bool)
                ):
                    report.add(f"{full_key} = {value}")

                walk(value, full_key)

    report.add(f"File: {path}")
    walk(data)


# =============================================================================
# 3. BEST EPOCH
# =============================================================================

def audit_training_history() -> None:
    path = RUN_DIR / "training_history.csv"

    if not path.exists():
        report.add("[WARN] training_history.csv was not found.")
        return

    frame = pd.read_csv(path)
    columns = list(frame.columns)

    epoch_col = choose_column(columns, ["epoch"])
    val_acc_col = choose_column(
        columns,
        ["val_acc", "validation_acc", "val_accuracy", "validation_accuracy"],
    )
    val_loss_col = choose_column(columns, ["val_loss", "validation_loss"])
    val_auc_col = choose_column(
        columns,
        ["val_auc", "validation_auc", "val_auroc", "validation_auroc"],
    )
    val_f1_col = choose_column(columns, ["val_f1", "validation_f1"])

    report.add(f"File: {path}")
    report.add(f"Columns: {columns}")

    for column, mode in [
        (val_acc_col, "max"),
        (val_loss_col, "min"),
        (val_auc_col, "max"),
        (val_f1_col, "max"),
    ]:
        if not column:
            continue

        values = pd.to_numeric(frame[column], errors="coerce")
        index = values.idxmax() if mode == "max" else values.idxmin()
        epoch = frame.loc[index, epoch_col] if epoch_col else index

        report.add(
            f"Best {column} ({mode}) = {values.loc[index]:.8f} at epoch {epoch}"
        )


# =============================================================================
# 4. CHECKPOINT AND MLP
# =============================================================================

def find_checkpoint() -> Path | None:
    patterns = [
        "best*.pt",
        "best*.pth",
        "*checkpoint*.pt",
        "*checkpoint*.pth",
        "model*.pt",
        "model*.pth",
    ]

    for pattern in patterns:
        matches = list(RUN_DIR.glob(pattern))
        if matches:
            return matches[0]

    return None


def get_state_dict(obj: Any) -> dict[str, Any] | None:
    if not isinstance(obj, dict):
        return None

    for key in ["state_dict", "model_state_dict", "model"]:
        if isinstance(obj.get(key), dict):
            return obj[key]

    tensor_values = [value for value in obj.values() if torch.is_tensor(value)]
    return obj if tensor_values else None


def audit_checkpoint() -> None:
    path = find_checkpoint()

    if path is None:
        report.add("[WARN] Checkpoint was not found.")
        return

    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        obj = torch.load(path, map_location="cpu")

    report.add(f"Checkpoint: {path}")

    if isinstance(obj, dict):
        for key in [
            "epoch",
            "best_epoch",
            "best_metric",
            "best_value",
            "threshold",
            "selected_threshold",
        ]:
            if key in obj:
                report.add(f"{key} = {obj[key]}")

    state_dict = get_state_dict(obj)

    if state_dict is None:
        report.add("[WARN] State dict was not detected.")
        return

    report.add("Classifier/MLP candidate weights:")

    found = False
    for key, value in state_dict.items():
        if not torch.is_tensor(value) or value.ndim != 2:
            continue

        if any(
            token in key.lower()
            for token in ["classifier", "mlp", "head", "fc", "pair", "output"]
        ):
            report.add(f"{key}: shape={tuple(value.shape)}")
            found = True

    if not found:
        report.add("[WARN] No classifier-like key was found. All 2D weights follow:")
        for key, value in state_dict.items():
            if torch.is_tensor(value) and value.ndim == 2:
                report.add(f"{key}: shape={tuple(value.shape)}")


# =============================================================================
# 5. GRAPH SAMPLE
# =============================================================================

def audit_graph_sample(graph_paths: list[Path]) -> None:
    path = next((candidate for candidate in graph_paths if candidate.exists()), None)

    if path is None:
        report.add("[WARN] No graph path from the manifest could be loaded.")
        return

    try:
        graph = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        graph = torch.load(path, map_location="cpu")

    report.add(f"Graph sample: {path}")

    if isinstance(graph, dict):
        items = graph.items()
    else:
        keys = list(graph.keys()) if callable(getattr(graph, "keys", None)) else []
        items = [(key, getattr(graph, key)) for key in keys]

    for key, value in items:
        if torch.is_tensor(value):
            report.add(
                f"{key}: shape={tuple(value.shape)}, dtype={value.dtype}"
            )
        elif isinstance(value, np.ndarray):
            report.add(
                f"{key}: shape={value.shape}, dtype={value.dtype}"
            )


# =============================================================================
# 6. SOURCE CODE SEARCH
# =============================================================================

def source_files() -> list[Path]:
    files = []

    for path in PROJECT_ROOT.rglob("*.py"):
        lower = str(path).lower()

        if any(
            text in lower
            for text in [
                "site-packages",
                "\\env\\",
                "\\venv\\",
                "__pycache__",
                "intrinsic_aux",
            ]
        ):
            continue

        files.append(path)

    return files


def search_source(title: str, patterns: list[str], limit: int = 100) -> None:
    report.add(title)
    compiled = [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
    count = 0

    for path in source_files():
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()

        for line_number, line in enumerate(lines, start=1):
            if any(pattern.search(line) for pattern in compiled):
                report.add(f"{path}:{line_number}: {line.strip()}")
                count += 1

                if count >= limit:
                    report.add(f"[INFO] Search result limit reached: {limit}")
                    return

    if count == 0:
        report.add("[WARN] No matching source lines were found.")


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    report.section("THESIS FINAL AUDIT")
    report.add(f"Project root: {PROJECT_ROOT}")
    report.add(f"Pair root: {PAIR_ROOT}")
    report.add(f"Run directory: {RUN_DIR}")
    report.add(f"Threshold: {THRESHOLD}")

    report.section("1. CROSS-ASSEMBLY NEGATIVE CHECK")
    body_to_assembly, graph_paths = load_manifest()

    for filename in [
        "train_pairs.json",
        "validation_pairs.json",
        "test_pairs.json",
    ]:
        path = PAIR_ROOT / filename
        report.add()

        if path.exists():
            audit_pairs(path, body_to_assembly)
        else:
            report.add(f"[WARN] File not found: {path}")

    report.section("2. FINAL METRICS JSON")
    audit_final_metrics()

    report.section("3. PREDICTION CSV METRICS")

    for filename in [
        "train_predictions.csv",
        "validation_predictions.csv",
        "test_predictions.csv",
    ]:
        path = RUN_DIR / filename
        report.add()

        if path.exists():
            audit_prediction_csv(path)
        else:
            report.add(f"[WARN] File not found: {path}")

    report.section("4. BEST EPOCH")
    audit_training_history()

    report.section("5. CHECKPOINT AND MLP STRUCTURE")
    audit_checkpoint()

    report.section("6. GRAPH INPUT SHAPES")
    audit_graph_sample(graph_paths)

    report.section("7. FACE AND EDGE TYPE DEFINITIONS")
    search_source(
        "Surface/curve type source lines:",
        [
            r"\bFACE_TYPES\b",
            r"\bSURFACE_TYPES\b",
            r"\bEDGE_TYPES\b",
            r"\bCURVE_TYPES\b",
            r"face_type",
            r"surface_type",
            r"edge_type",
            r"curve_type",
        ],
    )

    report.section("8. MODEL SELECTION AND THRESHOLD")
    search_source(
        "Checkpoint and threshold source lines:",
        [
            r"best_val",
            r"validation_accuracy",
            r"val_acc",
            r"best_metric",
            r"torch\.save",
            r"selected_threshold",
            r"threshold_selection",
            r"early_stop",
            r"patience",
        ],
    )

    report.section("9. MLP AND PAIR FUSION")
    search_source(
        "Classifier and pair-fusion source lines:",
        [
            r"pair_mlp",
            r"classifier",
            r"prediction_head",
            r"output_head",
            r"nn\.Sequential",
            r"nn\.Linear",
            r"torch\.abs",
            r"sigmoid",
        ],
    )

    report.section("10. MANUAL DECISION")
    report.add(
        "The thesis title cannot be verified from code. "
        "It must be decided from the actual prediction target."
    )

    report.save()
    print()
    print(f"Saved report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
