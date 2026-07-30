from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(r"D:\soyoung\cad_uvnet_pair")
WORK_ROOT = Path(r"D:\soyoung\CAD_INTERFACE_PAIR")
BASELINE_DIR = PROJECT_ROOT / "outputs" / "uvnet_gatv2_type_fusion_full_v2"
METRICS_PATH = BASELINE_DIR / "final_metrics.json"
SOURCE_PATH = PROJECT_ROOT / "gnn" / "train_uvnet_gatv2_type_fusion_full.py"
OUTPUT_DIR = WORK_ROOT / "thesis_comment_audit"
SEARCH_ROOTS = [PROJECT_ROOT / "outputs", WORK_ROOT / "outputs", WORK_ROOT / "pretrained"]

ASSEMBLY_KEYS = ["assembly_key", "assembly_id", "assembly", "group_id", "group"]
BODY_A_KEYS = ["body_one", "body_a", "part_a", "body1", "part1", "body_id_a"]
BODY_B_KEYS = ["body_two", "body_b", "part_b", "body2", "part2", "body_id_b"]
LABEL_KEYS = ["label", "target", "y", "is_joint", "joint"]

ABLATION_RULES = {
    "GATv2 제거": ["no_gatv2", "without_gat", "no_gat"],
    "Cross-Attention 제거": ["no_cross_attention", "no_cross", "without_cross"],
    "Edge 경로 제거": ["no_edge", "without_edge", "edge_removed"],
    "유형 특징 제거": ["no_type", "no_type_fusion", "pure_uvnet"],
    "Balanced Sampling 제거": ["no_balanced", "without_balanced"],
    "입력 순서 교환": ["swap05", "swap_05", "swap0.5"],
    "전체 특징 결합": ["feature_fusion_full", "full_feature_fusion"],
    "UV CNN 제거": ["no_cnn", "without_cnn", "raw_feature_only", "scalar_only"],
    "Pooling 비교": ["meanmax", "mean_max", "max_pool", "pooling"],
}


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def safe_float(value: Any) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def normalize_path(value: Any) -> str:
    return str(value or "").strip().replace("/", "\\").lower()


def resolve_path(value: Any) -> Path | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    path = Path(raw)
    candidates = [path] if path.is_absolute() else [
        PROJECT_ROOT / path,
        WORK_ROOT / path,
        BASELINE_DIR / path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return path if path.is_absolute() else None


def first(row: dict[str, Any], keys: list[str]) -> Any:
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return row[key]
    return None


def to_binary(value: Any) -> int | None:
    if isinstance(value, bool):
        return int(value)
    number = safe_float(value)
    if number is not None:
        return int(number >= 0.5)
    text = str(value or "").strip().lower()
    if text in {"positive", "pos", "joint", "true", "yes"}:
        return 1
    if text in {"negative", "neg", "non-joint", "false", "no"}:
        return 0
    return None


def load_pair_records(path: Path) -> list[dict[str, Any]]:
    data = load_json(path)
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict):
        for key in ["pairs", "records", "items", "data", "samples"]:
            value = data.get(key)
            if isinstance(value, list):
                return [x for x in value if isinstance(x, dict)]
        values = list(data.values())
        if values and all(isinstance(x, dict) for x in values):
            return values
    raise ValueError(f"Pair records not detected: {path}")


def canonical_pair(assembly: str, a: str, b: str) -> str:
    first_body, second_body = sorted([a, b])
    return f"{assembly}|{first_body}|{second_body}"


def pair_audit(split: str, path: Path) -> tuple[dict[str, Any], set[str], set[str], set[str]]:
    records = load_pair_records(path)
    assemblies: set[str] = set()
    bodies: set[str] = set()
    pairs: set[str] = set()
    oriented: set[tuple[str, str, str]] = set()
    duplicates = reversed_duplicates = missing_assembly = missing_body = 0
    labels: Counter[int] = Counter()
    parts_by_assembly: dict[str, set[str]] = defaultdict(set)
    pairs_by_assembly: dict[str, set[str]] = defaultdict(set)

    for row in records:
        assembly = str(first(row, ASSEMBLY_KEYS) or "").strip()
        a = str(first(row, BODY_A_KEYS) or "").strip()
        b = str(first(row, BODY_B_KEYS) or "").strip()
        label = to_binary(first(row, LABEL_KEYS))

        if not assembly:
            missing_assembly += 1
        if not a or not b:
            missing_body += 1
            continue

        key = canonical_pair(assembly, a, b)
        if key in pairs:
            duplicates += 1
        if (assembly, b, a) in oriented:
            reversed_duplicates += 1

        oriented.add((assembly, a, b))
        pairs.add(key)
        bodies.update([a, b])

        if assembly:
            assemblies.add(assembly)
            parts_by_assembly[assembly].update([a, b])
            pairs_by_assembly[assembly].add(key)

        if label is not None:
            labels[label] += 1

    coverage = []
    full_coverage = 0
    for assembly, parts in parts_by_assembly.items():
        possible = len(parts) * (len(parts) - 1) // 2
        observed = len(pairs_by_assembly[assembly])
        if possible:
            value = observed / possible
            coverage.append(value)
            full_coverage += int(observed == possible)

    summary = {
        "split": split,
        "path": str(path),
        "records": len(records),
        "unique_pairs": len(pairs),
        "positive": labels[1],
        "negative": labels[0],
        "assemblies": len(assemblies),
        "bodies": len(bodies),
        "missing_assembly_rows": missing_assembly,
        "missing_body_rows": missing_body,
        "duplicate_pairs": duplicates,
        "reversed_duplicates": reversed_duplicates,
        "full_nC2_assemblies": full_coverage,
        "median_pair_coverage": statistics.median(coverage) if coverage else None,
        "mean_pair_coverage": statistics.mean(coverage) if coverage else None,
    }
    return summary, assemblies, bodies, pairs


def get_config(metrics: dict[str, Any]) -> dict[str, Any]:
    config = metrics.get("config", {})
    return config if isinstance(config, dict) else {}


def pair_paths_from_config(config: dict[str, Any]) -> dict[str, Path]:
    aliases = {
        "train": ["train_pairs"],
        "validation": ["val_pairs", "validation_pairs"],
        "test": ["test_pairs"],
    }
    result = {}
    for split, keys in aliases.items():
        value = next((config[k] for k in keys if k in config), None)
        path = resolve_path(value)
        if path is None or not path.exists():
            raise FileNotFoundError(f"{split} pairs not resolved from: {value}")
        result[split] = path
    return result


def read_predictions(path: Path) -> tuple[list[int], list[float]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        lookup = {x.lower(): x for x in fields}
        label_col = next((lookup[x] for x in ["label", "target", "y_true"] if x in lookup), None)
        score_col = next((lookup[x] for x in ["score", "probability", "prob"] if x in lookup), None)
        if label_col is None or score_col is None:
            raise ValueError(f"label/score columns not found: {path} / {fields}")
        labels, scores = [], []
        for row in reader:
            label = to_binary(row[label_col])
            score = safe_float(row[score_col])
            if label is not None and score is not None:
                labels.append(label)
                scores.append(score)
    return labels, scores


def metrics_at(labels: list[int], scores: list[float], threshold: float) -> dict[str, Any]:
    tp = tn = fp = fn = 0
    for label, score in zip(labels, scores):
        pred = int(score >= threshold)
        if label == 1 and pred == 1: tp += 1
        elif label == 0 and pred == 0: tn += 1
        elif label == 0 and pred == 1: fp += 1
        else: fn += 1

    def div(a: int, b: int) -> float:
        return a / b if b else 0.0

    accuracy = div(tp + tn, tp + tn + fp + fn)
    precision = div(tp, tp + fp)
    recall = div(tp, tp + fn)
    specificity = div(tn, tn + fp)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "balanced_accuracy": (recall + specificity) / 2,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def threshold_audit() -> dict[str, Any]:
    val_labels, val_scores = read_predictions(BASELINE_DIR / "validation_predictions.csv")
    test_labels, test_scores = read_predictions(BASELINE_DIR / "test_predictions.csv")
    rows = [metrics_at(val_labels, val_scores, i / 1000) for i in range(1001)]

    with (OUTPUT_DIR / "validation_threshold_search.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    best_acc = max(row["accuracy"] for row in rows)
    best_acc_thresholds = [row["threshold"] for row in rows if abs(row["accuracy"] - best_acc) < 1e-12]
    near = [row["threshold"] for row in rows if row["accuracy"] >= best_acc - 0.001]
    best_f1 = max(rows, key=lambda row: row["f1"])
    best_balanced = max(rows, key=lambda row: row["balanced_accuracy"])

    compare = []
    for split, labels, scores in [
        ("validation", val_labels, val_scores),
        ("test", test_labels, test_scores),
    ]:
        for threshold in [0.47, 0.499, 0.5]:
            row = metrics_at(labels, scores, threshold)
            row["split"] = split
            compare.append(row)

    with (OUTPUT_DIR / "threshold_047_050_comparison.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(compare[0].keys()))
        writer.writeheader()
        writer.writerows(compare)

    return {
        "best_validation_accuracy": best_acc,
        "best_accuracy_thresholds": best_acc_thresholds,
        "near_best_min": min(near),
        "near_best_max": max(near),
        "best_f1_threshold": best_f1["threshold"],
        "best_balanced_accuracy_threshold": best_balanced["threshold"],
    }


def balanced_sampling_audit(config: dict[str, Any]) -> dict[str, Any]:
    text = SOURCE_PATH.read_text(encoding="utf-8")
    lines = text.splitlines()
    tokens = [
        "WeightedRandomSampler", "balanced_sampling", "sample_weights",
        "class_weights", "sampler=", "shuffle=", "pos_weight",
    ]
    matches = []
    for i, line in enumerate(lines):
        if any(token.lower() in line.lower() for token in tokens):
            start, end = max(0, i - 6), min(len(lines), i + 9)
            context = "\n".join(f"{j+1:5d}: {lines[j]}" for j in range(start, end))
            matches.append((i + 1, context))

    report = OUTPUT_DIR / "balanced_sampling_source_evidence.txt"
    with report.open("w", encoding="utf-8") as f:
        f.write(f"config balanced_sampling = {config.get('balanced_sampling')}\n")
        f.write(f"WeightedRandomSampler found = {'WeightedRandomSampler' in text}\n")
        for line_no, context in matches:
            f.write(f"\nMATCH LINE {line_no}\n{'-'*100}\n{context}\n")

    return {
        "config_balanced_sampling": config.get("balanced_sampling"),
        "weighted_random_sampler_found": "WeightedRandomSampler" in text,
        "evidence_matches": len(matches),
        "evidence_file": str(report),
    }


def discover_metrics() -> list[Path]:
    found = set()
    for root in SEARCH_ROOTS:
        if root.exists():
            found.update(path.resolve() for path in root.rglob("final_metrics.json"))
    return sorted(found)


def same_data(a: dict[str, Any], b: dict[str, Any]) -> bool:
    groups = [
        (["train_pairs"], ["train_pairs"]),
        (["val_pairs", "validation_pairs"], ["val_pairs", "validation_pairs"]),
        (["test_pairs"], ["test_pairs"]),
        (["graph_manifest_csv"], ["graph_manifest_csv"]),
    ]
    for left_keys, right_keys in groups:
        left = next((normalize_path(a[k]) for k in left_keys if k in a), "")
        right = next((normalize_path(b[k]) for k in right_keys if k in b), "")
        if not left or not right or left != right:
            return False
    return True


def run_signature(config: dict[str, Any]) -> tuple[Any, ...]:
    keys = [
        "train_pairs", "val_pairs", "validation_pairs", "test_pairs",
        "graph_manifest_csv", "epochs", "batch_size", "hidden_dim",
        "num_layers", "gat_heads", "cross_heads", "dropout", "lr",
        "weight_decay", "patience", "balanced_sampling", "swap_probability",
    ]
    return tuple(
        normalize_path(config.get(key)) if "pairs" in key or "manifest" in key
        else config.get(key)
        for key in keys
    )


def single_run_audit(baseline_metrics: dict[str, Any], files: list[Path]) -> dict[str, Any]:
    base_config = get_config(baseline_metrics)
    base_variant = str(baseline_metrics.get("model_variant", base_config.get("model_variant", "")))
    base_signature = run_signature(base_config)
    rows = []

    for path in files:
        try:
            metrics = load_json(path)
        except Exception:
            continue
        if not isinstance(metrics, dict):
            continue
        config = get_config(metrics)
        variant = str(metrics.get("model_variant", config.get("model_variant", "")))
        exact_signature = run_signature(config) == base_signature
        same_variant = bool(base_variant) and variant == base_variant and same_data(base_config, config)
        if exact_signature or same_variant:
            rows.append({
                "experiment": path.parent.name,
                "seed": config.get("seed"),
                "model_variant": variant,
                "best_epoch": metrics.get("best_epoch"),
                "metrics_path": str(path),
            })

    with (OUTPUT_DIR / "baseline_repeated_runs.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        fields = list(rows[0].keys()) if rows else ["experiment", "seed", "model_variant", "best_epoch", "metrics_path"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    seeds = sorted({str(row["seed"]) for row in rows if row["seed"] is not None})
    return {
        "matching_runs": len(rows),
        "unique_seeds": seeds,
        "single_run_only": len(rows) <= 1,
    }


def get_test_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    for key in ["test_metrics_selected_threshold", "test_metrics_threshold_05", "test_metrics"]:
        group = metrics.get(key)
        if isinstance(group, dict):
            return {
                "accuracy": safe_float(group.get("acc", group.get("accuracy"))),
                "precision": safe_float(group.get("precision")),
                "recall": safe_float(group.get("recall")),
                "f1": safe_float(group.get("f1", group.get("f1_score"))),
                "auc": safe_float(group.get("auc", group.get("auroc"))),
            }
    return {"accuracy": None, "precision": None, "recall": None, "f1": None, "auc": None}


def ablation_audit(baseline_metrics: dict[str, Any], files: list[Path]) -> dict[str, Any]:
    base_config = get_config(baseline_metrics)
    found: dict[str, list[str]] = defaultdict(list)
    rows = []

    for path in files:
        try:
            metrics = load_json(path)
        except Exception:
            continue
        if not isinstance(metrics, dict):
            continue
        config = get_config(metrics)
        if not same_data(base_config, config):
            continue

        variant = str(metrics.get("model_variant", config.get("model_variant", "")))
        text = f"{path.parent.name} {variant}".lower()

        for category, tokens in ABLATION_RULES.items():
            if any(token in text for token in tokens):
                found[category].append(path.parent.name)
                rows.append({
                    "category": category,
                    "experiment": path.parent.name,
                    "experiment_dir": str(path.parent),
                    **get_test_metrics(metrics),
                })

    with (OUTPUT_DIR / "comparable_ablation_inventory.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        fields = ["category", "experiment", "experiment_dir", "accuracy", "precision", "recall", "f1", "auc"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    checklist = []
    for category in ABLATION_RULES:
        experiments = found.get(category, [])
        checklist.append({
            "category": category,
            "status": "FOUND" if experiments else "MISSING",
            "experiments": " | ".join(experiments),
        })

    with (OUTPUT_DIR / "ablation_checklist.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=["category", "status", "experiments"])
        writer.writeheader()
        writer.writerows(checklist)

    return {
        "found": {key: value for key, value in found.items()},
        "missing": [row["category"] for row in checklist if row["status"] == "MISSING"],
    }


def extract_document_text(path: Path) -> str:
    if path.suffix.lower() in {".txt", ".md"}:
        for encoding in ["utf-8", "utf-8-sig", "cp949"]:
            try:
                return path.read_text(encoding=encoding)
            except UnicodeDecodeError:
                pass
        return path.read_text(encoding="latin-1")

    if path.suffix.lower() == ".docx":
        with zipfile.ZipFile(path, "r") as archive:
            root = ET.fromstring(archive.read("word/document.xml"))
        return "\n".join(node.text for node in root.iter() if node.text)

    raise ValueError("Document scan supports .txt, .md, .docx only.")


def canonical_test_values(metrics: dict[str, Any]) -> dict[str, float]:
    group = metrics.get("test_metrics_selected_threshold", {})
    return {
        "accuracy": float(group["acc"]) * 100,
        "precision": float(group["precision"]) * 100,
        "recall": float(group["recall"]) * 100,
        "specificity": float(group["specificity"]) * 100,
        "f1": float(group["f1"]) * 100,
        "auc": float(group["auc"]) * 100,
        "threshold": 0.5,
    }


def document_audit(paths: list[Path], expected: dict[str, float]) -> dict[str, Any]:
    labels = {
        "accuracy": ["Accuracy", "정확도"],
        "precision": ["Precision", "정밀도"],
        "recall": ["Recall", "재현율"],
        "specificity": ["Specificity", "특이도"],
        "f1": ["F1-score", "F1 score", "F1"],
        "auc": ["AUC", "AUROC"],
        "threshold": ["Selected threshold", "Threshold", "임계값"],
    }
    rows = []

    for path in paths:
        text = re.sub(r"\s+", " ", extract_document_text(path))
        for metric, names in labels.items():
            for name in names:
                pattern = re.compile(
                    rf"{re.escape(name)}[^0-9]{{0,30}}([0-9]+(?:\.[0-9]+)?)\s*(%)?",
                    re.IGNORECASE,
                )
                for match in pattern.finditer(text):
                    raw = float(match.group(1))
                    has_percent = bool(match.group(2))
                    normalized = raw if metric == "threshold" else (raw if has_percent or raw > 1 else raw * 100)
                    tolerance = 0.002 if metric == "threshold" else 0.03
                    rows.append({
                        "document": str(path),
                        "metric": metric,
                        "found": raw,
                        "normalized": normalized,
                        "expected": expected[metric],
                        "status": "MATCH" if abs(normalized - expected[metric]) <= tolerance else "REVIEW",
                        "context": text[max(0, match.start()-50):min(len(text), match.end()+50)],
                    })

    with (OUTPUT_DIR / "document_numeric_mentions.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        fields = ["document", "metric", "found", "normalized", "expected", "status", "context"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    return {
        "documents_scanned": len(paths),
        "mentions": len(rows),
        "review_items": sum(row["status"] == "REVIEW" for row in rows),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--document",
        action="append",
        default=[],
        help="Optional .txt/.md/.docx manuscript path. Can be repeated.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not METRICS_PATH.exists():
        raise FileNotFoundError(METRICS_PATH)
    if not SOURCE_PATH.exists():
        raise FileNotFoundError(SOURCE_PATH)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics = load_json(METRICS_PATH)
    config = get_config(metrics)

    pair_paths = pair_paths_from_config(config)
    pair_summaries = []
    split_sets = {}

    print("\n[1] Candidate pair generation and split overlap")
    for split, path in pair_paths.items():
        summary, assemblies, bodies, pairs = pair_audit(split, path)
        pair_summaries.append(summary)
        split_sets[split] = (assemblies, bodies, pairs)
        print(summary)

    with (OUTPUT_DIR / "pair_generation_summary.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(pair_summaries[0].keys()))
        writer.writeheader()
        writer.writerows(pair_summaries)

    overlaps = []
    names = ["train", "validation", "test"]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            left, right = names[i], names[j]
            la, lb, lp = split_sets[left]
            ra, rb, rp = split_sets[right]
            overlaps.append({
                "split_pair": f"{left} vs {right}",
                "assembly_overlap": len(la & ra),
                "body_overlap": len(lb & rb),
                "pair_overlap": len(lp & rp),
            })

    with (OUTPUT_DIR / "split_overlap_summary.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(overlaps[0].keys()))
        writer.writeheader()
        writer.writerows(overlaps)

    print("\n[2] Threshold 0.5 basis")
    threshold_result = threshold_audit()
    print(json.dumps(threshold_result, ensure_ascii=False, indent=2))

    print("\n[3] Balanced sampling implementation")
    sampler_result = balanced_sampling_audit(config)
    print(json.dumps(sampler_result, ensure_ascii=False, indent=2))

    metric_files = discover_metrics()

    print("\n[4] Single-run evidence")
    run_result = single_run_audit(metrics, metric_files)
    print(json.dumps(run_result, ensure_ascii=False, indent=2))

    print("\n[5] Ablation coverage")
    ablation_result = ablation_audit(metrics, metric_files)
    print(json.dumps(ablation_result, ensure_ascii=False, indent=2))

    expected = canonical_test_values(metrics)
    with (OUTPUT_DIR / "canonical_numbers.json").open("w", encoding="utf-8") as f:
        json.dump({
            **expected,
            "pair_summaries": pair_summaries,
            "threshold_result": threshold_result,
        }, f, ensure_ascii=False, indent=2)

    document_result = None
    document_paths = [Path(value) for value in args.document]
    if document_paths:
        for path in document_paths:
            if not path.exists():
                raise FileNotFoundError(path)
        print("\n[6] Table/body/summary numeric consistency")
        document_result = document_audit(document_paths, expected)
        print(json.dumps(document_result, ensure_ascii=False, indent=2))

    summary = {
        "candidate_pair_generation": pair_summaries,
        "split_overlap": overlaps,
        "threshold": threshold_result,
        "balanced_sampling": sampler_result,
        "single_run": run_result,
        "ablation": ablation_result,
        "document_consistency": document_result or "NOT RUN: use --document <txt/docx>",
    }

    with (OUTPUT_DIR / "thesis_review_comment_audit_summary.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 100)
    print("AUDIT COMPLETED")
    print("=" * 100)
    print(f"Output: {OUTPUT_DIR}")
    print(f"Summary: {OUTPUT_DIR / 'thesis_review_comment_audit_summary.json'}")
    print('Document check example:')
    print(r'python audit_thesis_review_comments.py --document "D:\path\thesis.docx"')


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nAUDIT FAILED: {type(error).__name__}: {error}")
        sys.exit(1)
