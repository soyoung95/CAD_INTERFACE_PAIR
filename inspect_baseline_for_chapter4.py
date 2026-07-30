from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any


TARGET_DIR = Path(
    r"D:\soyoung\cad_uvnet_pair\outputs\uvnet_gatv2_type_fusion_full_v2"
)

OUTPUT_DIR = Path.cwd() / "chapter4_baseline_audit"

EXPECTED_METRICS = {
    "accuracy": 0.6082,
    "precision": 0.6065,
    "recall": 0.6168,
    "f1": 0.6116,
}

LABEL_CANDIDATES = [
    "label",
    "target",
    "y_true",
    "true_label",
    "ground_truth",
    "gt",
]

PREDICTION_CANDIDATES = [
    "prediction",
    "pred",
    "y_pred",
    "predicted_label",
    "binary_prediction",
]

SCORE_CANDIDATES = [
    "score",
    "probability",
    "prob",
    "positive_probability",
    "prediction_score",
    "positive_score",
]

INTERESTING_TOKENS = (
    "acc",
    "accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "auc",
    "loss",
    "epoch",
    "threshold",
    "elapsed",
    "time",
    "batch",
    "learning_rate",
    "lr",
    "weight_decay",
    "hidden",
    "head",
    "layer",
    "dropout",
    "patience",
    "min_delta",
    "face_cnn",
    "edge_cnn",
    "cross",
)


def print_section(title: str) -> None:
    print()
    print("=" * 110)
    print(title)
    print("=" * 110)


def safe_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None

    if not math.isfinite(result):
        return None

    return result


def to_binary(value: Any) -> int | None:
    numeric_value = safe_float(value)

    if numeric_value is None:
        text = str(value).strip().lower()

        if text in {"true", "positive", "pos", "yes"}:
            return 1

        if text in {"false", "negative", "neg", "no"}:
            return 0

        return None

    return 1 if numeric_value >= 0.5 else 0


def find_column(fieldnames: list[str], candidates: list[str]) -> str | None:
    lower_to_original = {
        field.strip().lower(): field
        for field in fieldnames
        if field is not None
    }

    for candidate in candidates:
        if candidate.lower() in lower_to_original:
            return lower_to_original[candidate.lower()]

    return None


def flatten_json(
    value: Any,
    prefix: str = "",
) -> list[tuple[str, Any]]:
    flattened: list[tuple[str, Any]] = []

    if isinstance(value, dict):
        for key, child_value in value.items():
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            flattened.extend(flatten_json(child_value, child_prefix))

    elif isinstance(value, list):
        if len(value) <= 20 and all(
            not isinstance(item, (dict, list)) for item in value
        ):
            flattened.append((prefix, value))
        else:
            flattened.append((f"{prefix}.length", len(value)))

    else:
        flattened.append((prefix, value))

    return flattened


def find_json_value(
    data: Any,
    candidate_keys: list[str],
) -> Any | None:
    candidate_keys_lower = [key.lower() for key in candidate_keys]

    if isinstance(data, dict):
        for key, value in data.items():
            key_lower = str(key).lower()

            if key_lower in candidate_keys_lower:
                return value

        for value in data.values():
            result = find_json_value(value, candidate_keys)

            if result is not None:
                return result

    elif isinstance(data, list):
        for value in data:
            result = find_json_value(value, candidate_keys)

            if result is not None:
                return result

    return None


def find_file_exact_or_recursive(filename: str) -> Path | None:
    direct_path = TARGET_DIR / filename

    if direct_path.exists():
        return direct_path

    matches = sorted(TARGET_DIR.rglob(filename))

    if matches:
        return matches[0]

    return None


def metric_divide(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0

    return numerator / denominator


def inspect_final_metrics(
    report_lines: list[str],
) -> tuple[Path | None, dict[str, Any] | None, float]:
    final_metrics_path = find_file_exact_or_recursive("final_metrics.json")
    selected_threshold = 0.5

    print_section("1. FINAL METRICS JSON")

    if final_metrics_path is None:
        message = "final_metrics.json was not found."
        print(message)
        report_lines.append(message)
        return None, None, selected_threshold

    print(f"File: {final_metrics_path}")
    report_lines.append(f"final_metrics_json: {final_metrics_path}")

    try:
        with final_metrics_path.open("r", encoding="utf-8") as file:
            final_metrics = json.load(file)
    except Exception as error:
        message = f"Failed to read final_metrics.json: {error}"
        print(message)
        report_lines.append(message)
        return final_metrics_path, None, selected_threshold

    threshold_value = find_json_value(
        final_metrics,
        [
            "selected_threshold",
            "best_threshold",
            "threshold",
        ],
    )

    threshold_float = safe_float(threshold_value)

    if threshold_float is not None:
        selected_threshold = threshold_float

    print(f"Detected threshold: {selected_threshold:.6f}")
    report_lines.append(f"detected_threshold: {selected_threshold:.6f}")

    flattened = flatten_json(final_metrics)

    interesting_values: list[tuple[str, Any]] = []

    for key, value in flattened:
        key_lower = key.lower()

        if any(token in key_lower for token in INTERESTING_TOKENS):
            interesting_values.append((key, value))

    if not interesting_values:
        print("No metric or training-setting keys were automatically detected.")
    else:
        for key, value in interesting_values:
            print(f"{key}: {value}")
            report_lines.append(f"{key}: {value}")

    copied_path = OUTPUT_DIR / "final_metrics_copy.json"

    with copied_path.open("w", encoding="utf-8") as file:
        json.dump(final_metrics, file, ensure_ascii=False, indent=2)

    return final_metrics_path, final_metrics, selected_threshold


def inspect_predictions(
    selected_threshold: float,
    report_lines: list[str],
) -> dict[str, Any] | None:
    predictions_path = find_file_exact_or_recursive("test_predictions.csv")

    print_section("2. TEST PREDICTIONS AND CONFUSION MATRIX")

    if predictions_path is None:
        message = "test_predictions.csv was not found."
        print(message)
        report_lines.append(message)
        return None

    print(f"File: {predictions_path}")
    report_lines.append(f"test_predictions_csv: {predictions_path}")

    with predictions_path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)
        fieldnames = reader.fieldnames or []
        rows = list(reader)

    print(f"Rows: {len(rows)}")
    print(f"Columns: {fieldnames}")

    report_lines.append(f"prediction_rows: {len(rows)}")
    report_lines.append(f"prediction_columns: {fieldnames}")

    label_column = find_column(fieldnames, LABEL_CANDIDATES)
    prediction_column = find_column(fieldnames, PREDICTION_CANDIDATES)
    score_column = find_column(fieldnames, SCORE_CANDIDATES)

    print(f"Detected label column     : {label_column}")
    print(f"Detected prediction column: {prediction_column}")
    print(f"Detected score column     : {score_column}")
    print(f"Threshold used            : {selected_threshold:.6f}")

    if label_column is None:
        message = "A label column could not be detected."
        print(message)
        report_lines.append(message)
        return None

    if prediction_column is None and score_column is None:
        message = "Neither a prediction column nor a score column could be detected."
        print(message)
        report_lines.append(message)
        return None

    case_counter: Counter[str] = Counter()
    valid_rows: list[dict[str, Any]] = []
    invalid_count = 0

    for row in rows:
        label = to_binary(row.get(label_column))

        prediction: int | None = None

        if prediction_column is not None:
            prediction = to_binary(row.get(prediction_column))

        if prediction is None and score_column is not None:
            score = safe_float(row.get(score_column))

            if score is not None:
                prediction = 1 if score >= selected_threshold else 0

        if label is None or prediction is None:
            invalid_count += 1
            continue

        if label == 1 and prediction == 1:
            case_name = "TP"
        elif label == 0 and prediction == 0:
            case_name = "TN"
        elif label == 0 and prediction == 1:
            case_name = "FP"
        else:
            case_name = "FN"

        case_counter[case_name] += 1

        enriched_row = dict(row)
        enriched_row["audit_label"] = label
        enriched_row["audit_prediction"] = prediction
        enriched_row["audit_case"] = case_name
        valid_rows.append(enriched_row)

    tp = case_counter["TP"]
    tn = case_counter["TN"]
    fp = case_counter["FP"]
    fn = case_counter["FN"]
    total = tp + tn + fp + fn

    accuracy = metric_divide(tp + tn, total)
    precision = metric_divide(tp, tp + fp)
    recall = metric_divide(tp, tp + fn)
    specificity = metric_divide(tn, tn + fp)

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2.0 * precision * recall / (precision + recall)

    print()
    print(f"Valid rows : {total}")
    print(f"Invalid rows: {invalid_count}")
    print(f"TP: {tp}")
    print(f"TN: {tn}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")
    print()
    print(f"Accuracy   : {accuracy:.8f} ({accuracy * 100:.4f}%)")
    print(f"Precision  : {precision:.8f} ({precision * 100:.4f}%)")
    print(f"Recall     : {recall:.8f} ({recall * 100:.4f}%)")
    print(f"Specificity: {specificity:.8f} ({specificity * 100:.4f}%)")
    print(f"F1-score   : {f1:.8f} ({f1 * 100:.4f}%)")

    report_lines.extend(
        [
            f"valid_rows: {total}",
            f"invalid_rows: {invalid_count}",
            f"tp: {tp}",
            f"tn: {tn}",
            f"fp: {fp}",
            f"fn: {fn}",
            f"accuracy: {accuracy:.8f}",
            f"precision: {precision:.8f}",
            f"recall: {recall:.8f}",
            f"specificity: {specificity:.8f}",
            f"f1: {f1:.8f}",
        ]
    )

    print()
    print("Comparison with the currently recorded baseline values")

    computed_metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }

    for metric_name, expected_value in EXPECTED_METRICS.items():
        computed_value = computed_metrics[metric_name]
        difference = computed_value - expected_value

        print(
            f"{metric_name:10s}: "
            f"computed={computed_value:.8f}, "
            f"recorded={expected_value:.8f}, "
            f"difference={difference:+.8f}"
        )

    enriched_output_path = (
        OUTPUT_DIR / "test_predictions_with_audit_case.csv"
    )

    output_fieldnames = list(fieldnames)

    for additional_column in [
        "audit_label",
        "audit_prediction",
        "audit_case",
    ]:
        if additional_column not in output_fieldnames:
            output_fieldnames.append(additional_column)

    with enriched_output_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=output_fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(valid_rows)

    print(f"Enriched CSV: {enriched_output_path}")

    result = {
        "prediction_csv": str(predictions_path),
        "label_column": label_column,
        "prediction_column": prediction_column,
        "score_column": score_column,
        "threshold": selected_threshold,
        "valid_rows": total,
        "invalid_rows": invalid_count,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "enriched_csv": str(enriched_output_path),
    }

    return result


def inspect_candidate_files(
    report_lines: list[str],
) -> list[dict[str, Any]]:
    print_section("3. HISTORY, CONFIG, LOG, AND RESULT FILE CANDIDATES")

    candidate_tokens = (
        "history",
        "epoch",
        "metric",
        "config",
        "arg",
        "train",
        "log",
        "result",
        "prediction",
    )

    candidate_extensions = {
        ".json",
        ".csv",
        ".jsonl",
        ".txt",
        ".log",
        ".yaml",
        ".yml",
    }

    candidates: list[Path] = []

    for path in sorted(TARGET_DIR.rglob("*")):
        if not path.is_file():
            continue

        name_lower = path.name.lower()

        if path.suffix.lower() not in candidate_extensions:
            continue

        if any(token in name_lower for token in candidate_tokens):
            candidates.append(path)

    candidate_records: list[dict[str, Any]] = []

    if not candidates:
        message = "No candidate history or configuration files were found."
        print(message)
        report_lines.append(message)
        return candidate_records

    for index, path in enumerate(candidates, start=1):
        stat = path.stat()
        modified_time = datetime.fromtimestamp(stat.st_mtime).isoformat(
            timespec="seconds"
        )
        relative_path = path.relative_to(TARGET_DIR)

        record = {
            "index": index,
            "relative_path": str(relative_path),
            "absolute_path": str(path),
            "size_bytes": stat.st_size,
            "modified_time": modified_time,
        }

        if path.suffix.lower() == ".csv":
            try:
                with path.open(
                    "r",
                    encoding="utf-8-sig",
                    newline="",
                ) as file:
                    reader = csv.reader(file)
                    header = next(reader, [])
                record["csv_header"] = header
            except Exception as error:
                record["csv_error"] = str(error)

        candidate_records.append(record)

        print(
            f"[{index:02d}] {relative_path} "
            f"| size={stat.st_size:,} "
            f"| modified={modified_time}"
        )

        if "csv_header" in record:
            print(f"     CSV header: {record['csv_header']}")

        report_lines.append(json.dumps(record, ensure_ascii=False))

    candidate_output_path = OUTPUT_DIR / "candidate_files.json"

    with candidate_output_path.open("w", encoding="utf-8") as file:
        json.dump(
            candidate_records,
            file,
            ensure_ascii=False,
            indent=2,
        )

    return candidate_records


def write_inventory() -> Path:
    inventory_path = OUTPUT_DIR / "full_file_inventory.txt"

    with inventory_path.open("w", encoding="utf-8") as file:
        for path in sorted(TARGET_DIR.rglob("*")):
            if not path.is_file():
                continue

            stat = path.stat()
            relative_path = path.relative_to(TARGET_DIR)
            modified_time = datetime.fromtimestamp(stat.st_mtime).isoformat(
                timespec="seconds"
            )

            file.write(
                f"{relative_path}\t"
                f"{stat.st_size}\t"
                f"{modified_time}\n"
            )

    return inventory_path


def main() -> None:
    print("=" * 110)
    print("CHAPTER 4 BASELINE RESULT AUDIT")
    print("=" * 110)
    print(f"Current directory: {Path.cwd()}")
    print(f"Target directory : {TARGET_DIR}")
    print(f"Output directory : {OUTPUT_DIR}")

    if not TARGET_DIR.exists():
        raise FileNotFoundError(
            f"Target directory does not exist: {TARGET_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report_lines: list[str] = [
        "CHAPTER 4 BASELINE RESULT AUDIT",
        f"current_directory: {Path.cwd()}",
        f"target_directory: {TARGET_DIR}",
        f"output_directory: {OUTPUT_DIR}",
    ]

    final_metrics_path, final_metrics, selected_threshold = (
        inspect_final_metrics(report_lines)
    )

    prediction_summary = inspect_predictions(
        selected_threshold=selected_threshold,
        report_lines=report_lines,
    )

    candidate_files = inspect_candidate_files(report_lines)
    inventory_path = write_inventory()

    summary = {
        "target_directory": str(TARGET_DIR),
        "final_metrics_json": (
            str(final_metrics_path)
            if final_metrics_path is not None
            else None
        ),
        "selected_threshold": selected_threshold,
        "prediction_summary": prediction_summary,
        "candidate_file_count": len(candidate_files),
        "candidate_files_json": str(
            OUTPUT_DIR / "candidate_files.json"
        ),
        "full_file_inventory": str(inventory_path),
    }

    summary_path = OUTPUT_DIR / "baseline_audit_summary.json"

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    report_path = OUTPUT_DIR / "baseline_audit_report.txt"

    with report_path.open("w", encoding="utf-8") as file:
        file.write("\n".join(report_lines))

    print_section("4. AUDIT COMPLETED")
    print(f"Summary JSON : {summary_path}")
    print(f"Text report  : {report_path}")
    print(f"Case CSV     : {OUTPUT_DIR / 'test_predictions_with_audit_case.csv'}")
    print(f"Candidates   : {OUTPUT_DIR / 'candidate_files.json'}")
    print(f"Inventory    : {inventory_path}")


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