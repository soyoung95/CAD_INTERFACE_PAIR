from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


BASELINE_DIR = Path(
    r"D:\soyoung\cad_uvnet_pair\outputs\uvnet_gatv2_type_fusion_full_v2"
)

SEARCH_ROOTS = [
    Path(r"D:\soyoung\cad_uvnet_pair\outputs"),
    Path(r"D:\soyoung\CAD_INTERFACE_PAIR\outputs"),
    Path(r"D:\soyoung\CAD_INTERFACE_PAIR\pretrained"),
]

OUTPUT_DIR = (
    Path(r"D:\soyoung\CAD_INTERFACE_PAIR")
    / "chapter4_experiment_inventory"
)

DATA_CONFIG_KEYS = [
    "train_pairs",
    "val_pairs",
    "test_pairs",
    "graph_manifest_csv",
]

TRAIN_CONFIG_KEYS = [
    "epochs",
    "batch_size",
    "hidden_dim",
    "num_layers",
    "gat_heads",
    "cross_heads",
    "dropout",
    "lr",
    "weight_decay",
    "patience",
    "balanced_sampling",
    "swap_probability",
    "seed",
]


def safe_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None

    if not math.isfinite(result):
        return None

    return result


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        value = json.load(file)

    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")

    return value


def normalize_path(value: Any) -> str:
    if value is None:
        return ""

    return str(value).strip().replace("/", "\\").lower()


def extract_metric_group(
    metrics: dict[str, Any],
    split: str,
) -> dict[str, Any]:
    candidate_keys = [
        f"{split}_metrics_selected_threshold",
        f"{split}_metrics_threshold_05",
        f"{split}_metrics",
    ]

    for key in candidate_keys:
        value = metrics.get(key)

        if isinstance(value, dict):
            return value

    return {}


def get_metric(
    metrics: dict[str, Any],
    split: str,
    metric_name: str,
) -> float | None:
    group = extract_metric_group(metrics, split)

    key_candidates = {
        "accuracy": ["acc", "accuracy"],
        "precision": ["precision", "prec"],
        "recall": ["recall"],
        "specificity": ["specificity"],
        "f1": ["f1", "f1_score"],
        "auc": ["auc", "auroc"],
        "threshold": ["threshold"],
    }

    for key in key_candidates.get(metric_name, [metric_name]):
        if key in group:
            return safe_float(group[key])

    flat_candidates = [
        f"{split}_{metric_name}",
        f"{split}_{metric_name}_selected",
        f"{split}_{metric_name}_05",
    ]

    for key in flat_candidates:
        if key in metrics:
            return safe_float(metrics[key])

    return None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while True:
            block = file.read(1024 * 1024)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def prediction_summary(path: Path) -> dict[str, Any]:
    result = {
        "prediction_rows": None,
        "prediction_sha256": "",
        "tp_csv": None,
        "tn_csv": None,
        "fp_csv": None,
        "fn_csv": None,
    }

    if not path.exists():
        return result

    result["prediction_sha256"] = sha256_file(path)

    tp = tn = fp = fn = 0
    row_count = 0

    try:
        with path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as file:
            reader = csv.DictReader(file)

            for row in reader:
                row_count += 1

                if "label" not in row or "prediction" not in row:
                    continue

                try:
                    label = int(float(row["label"]))
                    prediction = int(float(row["prediction"]))
                except (TypeError, ValueError):
                    continue

                if label == 1 and prediction == 1:
                    tp += 1
                elif label == 0 and prediction == 0:
                    tn += 1
                elif label == 0 and prediction == 1:
                    fp += 1
                elif label == 1 and prediction == 0:
                    fn += 1
    except Exception:
        return result

    result.update(
        {
            "prediction_rows": row_count,
            "tp_csv": tp,
            "tn_csv": tn,
            "fp_csv": fp,
            "fn_csv": fn,
        }
    )

    return result


def classify_experiment(
    directory_name: str,
    metrics: dict[str, Any],
    config: dict[str, Any],
) -> str:
    text_parts = [
        directory_name,
        str(metrics.get("model_variant", "")),
        str(metrics.get("model_name", "")),
        str(config.get("model_variant", "")),
        str(config.get("model_name", "")),
    ]

    text = " ".join(text_parts).lower()

    if any(token in text for token in ["no_gatv2", "without_gat", "no_gat"]):
        return "ablation_no_gatv2"

    if any(
        token in text
        for token in [
            "no_cross_attention",
            "no_cross",
            "without_cross",
        ]
    ):
        return "ablation_no_cross_attention"

    if any(
        token in text
        for token in [
            "no_edge",
            "without_edge",
            "edge_removed",
            "remove_edge",
        ]
    ):
        return "ablation_no_edge"

    if any(
        token in text
        for token in [
            "no_type",
            "without_type",
            "type_removed",
            "no_type_fusion",
        ]
    ):
        return "ablation_no_type_fusion"

    if "pure_uvnet" in text:
        return "candidate_pure_uvnet"

    if any(
        token in text
        for token in [
            "intrinsic_aux48",
            "pair_aux",
            "aux_fusion",
            "interface_matching",
            "local_interface",
        ]
    ):
        return "improved_auxiliary_features"

    if "balanced" in text:
        return "sampling_experiment"

    if "professor_baseline" in text:
        return "candidate_professor_baseline"

    return "unclassified"


def compare_config_value(
    baseline_value: Any,
    candidate_value: Any,
    path_value: bool = False,
) -> str:
    if baseline_value is None or candidate_value is None:
        return "UNKNOWN"

    if path_value:
        left = normalize_path(baseline_value)
        right = normalize_path(candidate_value)
    else:
        left = str(baseline_value)
        right = str(candidate_value)

    return "YES" if left == right else "NO"


def compare_data_config(
    baseline_config: dict[str, Any],
    candidate_config: dict[str, Any],
) -> tuple[str, str, str, str, str]:
    comparisons = {}

    for key in DATA_CONFIG_KEYS:
        comparisons[key] = compare_config_value(
            baseline_config.get(key),
            candidate_config.get(key),
            path_value=True,
        )

    split_values = [
        comparisons["train_pairs"],
        comparisons["val_pairs"],
        comparisons["test_pairs"],
    ]

    if all(value == "YES" for value in split_values):
        same_split = "YES"
    elif any(value == "NO" for value in split_values):
        same_split = "NO"
    else:
        same_split = "UNKNOWN"

    same_manifest = comparisons["graph_manifest_csv"]

    return (
        same_split,
        same_manifest,
        comparisons["train_pairs"],
        comparisons["val_pairs"],
        comparisons["test_pairs"],
    )


def discover_metric_files() -> list[Path]:
    files: set[Path] = set()

    for root in SEARCH_ROOTS:
        if not root.exists():
            continue

        for path in root.rglob("final_metrics.json"):
            files.add(path.resolve())

    return sorted(files)


def inspect_experiment(
    metrics_path: Path,
    baseline_config: dict[str, Any],
    baseline_acc: float,
    baseline_f1: float,
) -> dict[str, Any]:
    metrics = load_json(metrics_path)
    config = metrics.get("config", {})

    if not isinstance(config, dict):
        config = {}

    directory = metrics_path.parent
    predictions_path = directory / "test_predictions.csv"

    test_acc = get_metric(metrics, "test", "accuracy")
    test_precision = get_metric(metrics, "test", "precision")
    test_recall = get_metric(metrics, "test", "recall")
    test_specificity = get_metric(metrics, "test", "specificity")
    test_f1 = get_metric(metrics, "test", "f1")
    test_auc = get_metric(metrics, "test", "auc")
    test_threshold = get_metric(metrics, "test", "threshold")

    val_acc = get_metric(metrics, "validation", "accuracy")
    val_f1 = get_metric(metrics, "validation", "f1")
    val_auc = get_metric(metrics, "validation", "auc")

    same_split, same_manifest, same_train, same_val, same_test = (
        compare_data_config(
            baseline_config=baseline_config,
            candidate_config=config,
        )
    )

    if same_split == "YES" and same_manifest == "YES":
        direct_comparison = "YES"
    elif same_split == "NO" or same_manifest == "NO":
        direct_comparison = "NO"
    else:
        direct_comparison = "REVIEW"

    prediction_info = prediction_summary(predictions_path)

    row = {
        "experiment": directory.name,
        "experiment_dir": str(directory),
        "metrics_path": str(metrics_path),
        "category_candidate": classify_experiment(
            directory.name,
            metrics,
            config,
        ),
        "model_variant": metrics.get(
            "model_variant",
            config.get("model_variant", ""),
        ),
        "best_epoch": metrics.get("best_epoch"),
        "test_accuracy": test_acc,
        "test_precision": test_precision,
        "test_recall": test_recall,
        "test_specificity": test_specificity,
        "test_f1": test_f1,
        "test_auc": test_auc,
        "test_threshold": test_threshold,
        "val_accuracy": val_acc,
        "val_f1": val_f1,
        "val_auc": val_auc,
        "delta_accuracy_vs_baseline": (
            test_acc - baseline_acc
            if test_acc is not None
            else None
        ),
        "delta_f1_vs_baseline": (
            test_f1 - baseline_f1
            if test_f1 is not None
            else None
        ),
        "same_data_split": same_split,
        "same_graph_manifest": same_manifest,
        "directly_comparable": direct_comparison,
        "same_train_pairs": same_train,
        "same_val_pairs": same_val,
        "same_test_pairs": same_test,
    }

    for key in DATA_CONFIG_KEYS + TRAIN_CONFIG_KEYS:
        row[f"config_{key}"] = config.get(key)

    row.update(prediction_info)

    return row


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


def metric_sort_value(row: dict[str, Any]) -> float:
    value = row.get("test_accuracy")

    return float(value) if value is not None else -1.0


def main() -> None:
    print("=" * 110)
    print("CHAPTER 4 EXPERIMENT INVENTORY")
    print("=" * 110)
    print(f"Baseline: {BASELINE_DIR}")
    print(f"Output  : {OUTPUT_DIR}")

    baseline_metrics_path = BASELINE_DIR / "final_metrics.json"

    if not baseline_metrics_path.exists():
        raise FileNotFoundError(
            f"Baseline metrics not found: {baseline_metrics_path}"
        )

    baseline_metrics = load_json(baseline_metrics_path)
    baseline_config = baseline_metrics.get("config", {})

    if not isinstance(baseline_config, dict):
        baseline_config = {}

    baseline_acc = get_metric(
        baseline_metrics,
        "test",
        "accuracy",
    )
    baseline_f1 = get_metric(
        baseline_metrics,
        "test",
        "f1",
    )

    if baseline_acc is None or baseline_f1 is None:
        raise ValueError(
            "Baseline accuracy or F1-score could not be detected."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    metric_files = discover_metric_files()
    rows: list[dict[str, Any]] = []

    print(f"final_metrics.json files found: {len(metric_files):,}")

    for index, metrics_path in enumerate(metric_files, start=1):
        try:
            row = inspect_experiment(
                metrics_path=metrics_path,
                baseline_config=baseline_config,
                baseline_acc=baseline_acc,
                baseline_f1=baseline_f1,
            )
            rows.append(row)
        except Exception as error:
            print(
                f"[SKIP] {metrics_path}: "
                f"{type(error).__name__}: {error}"
            )

        if index % 50 == 0:
            print(f"Checked: {index}/{len(metric_files)}")

    rows.sort(
        key=metric_sort_value,
        reverse=True,
    )

    if not rows:
        raise RuntimeError("No usable experiment results were found.")

    fieldnames = list(rows[0].keys())

    all_results_path = OUTPUT_DIR / "all_experiments.csv"
    write_csv(all_results_path, rows, fieldnames)

    ablation_rows = [
        row
        for row in rows
        if str(row["category_candidate"]).startswith("ablation_")
        or row["category_candidate"] == "candidate_pure_uvnet"
    ]

    ablation_path = OUTPUT_DIR / "candidate_ablation_results.csv"
    write_csv(ablation_path, ablation_rows, fieldnames)

    improved_rows = [
        row
        for row in rows
        if row["test_accuracy"] is not None
        and float(row["test_accuracy"]) > baseline_acc
    ]

    improved_path = OUTPUT_DIR / "better_than_baseline.csv"
    write_csv(improved_path, improved_rows, fieldnames)

    comparable_rows = [
        row
        for row in rows
        if row["directly_comparable"] == "YES"
    ]

    comparable_path = OUTPUT_DIR / "directly_comparable_results.csv"
    write_csv(comparable_path, comparable_rows, fieldnames)

    duplicate_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in rows:
        fingerprint = str(row.get("prediction_sha256", ""))

        if fingerprint:
            duplicate_groups[fingerprint].append(row)

    duplicate_rows: list[dict[str, Any]] = []

    for fingerprint, group in duplicate_groups.items():
        if len(group) <= 1:
            continue

        names = " | ".join(
            str(row["experiment"])
            for row in group
        )

        directories = " | ".join(
            str(row["experiment_dir"])
            for row in group
        )

        duplicate_rows.append(
            {
                "prediction_sha256": fingerprint,
                "duplicate_count": len(group),
                "experiments": names,
                "directories": directories,
            }
        )

    duplicate_path = OUTPUT_DIR / "exact_prediction_duplicates.csv"
    write_csv(
        duplicate_path,
        duplicate_rows,
        [
            "prediction_sha256",
            "duplicate_count",
            "experiments",
            "directories",
        ],
    )

    summary_path = OUTPUT_DIR / "inventory_summary.txt"

    with summary_path.open("w", encoding="utf-8") as file:
        file.write("CHAPTER 4 EXPERIMENT INVENTORY\n")
        file.write("=" * 110 + "\n")
        file.write(
            f"Baseline accuracy: {baseline_acc:.8f} "
            f"({baseline_acc * 100:.4f}%)\n"
        )
        file.write(
            f"Baseline F1-score: {baseline_f1:.8f} "
            f"({baseline_f1 * 100:.4f}%)\n"
        )
        file.write(f"Experiments checked: {len(rows)}\n")
        file.write(f"Ablation candidates: {len(ablation_rows)}\n")
        file.write(
            f"Better than baseline: {len(improved_rows)}\n"
        )
        file.write(
            f"Directly comparable: {len(comparable_rows)}\n"
        )
        file.write(
            f"Exact duplicate groups: {len(duplicate_rows)}\n"
        )

        file.write("\nTOP 30 RESULTS\n")
        file.write("-" * 110 + "\n")

        for index, row in enumerate(rows[:30], start=1):
            accuracy = row.get("test_accuracy")
            f1 = row.get("test_f1")

            accuracy_text = (
                f"{float(accuracy) * 100:.4f}%"
                if accuracy is not None
                else "N/A"
            )

            f1_text = (
                f"{float(f1) * 100:.4f}%"
                if f1 is not None
                else "N/A"
            )

            file.write(
                f"[{index:02d}] "
                f"acc={accuracy_text} "
                f"f1={f1_text} "
                f"comparable={row['directly_comparable']} "
                f"category={row['category_candidate']} "
                f"name={row['experiment']}\n"
                f"     {row['experiment_dir']}\n"
            )

    print()
    print("=" * 110)
    print("INVENTORY COMPLETED")
    print("=" * 110)
    print(f"All results       : {all_results_path}")
    print(f"Ablation candidates: {ablation_path}")
    print(f"Better than baseline: {improved_path}")
    print(f"Comparable results: {comparable_path}")
    print(f"Duplicate results : {duplicate_path}")
    print(f"Summary           : {summary_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print()
        print("=" * 110)
        print("INVENTORY FAILED")
        print("=" * 110)
        print(f"{type(error).__name__}: {error}")
        sys.exit(1)