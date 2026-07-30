from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterator

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


TARGET_METRICS = {
    "acc": 0.6082,
    "precision": 0.6065,
    "recall": 0.6168,
    "f1": 0.6116,
}

METRIC_ALIASES = {
    "acc": ("acc", "accuracy"),
    "precision": ("precision", "prec"),
    "recall": ("recall", "sensitivity"),
    "f1": ("f1", "f1_score", "f1-score"),
}

LABEL_COLUMN_CANDIDATES = (
    "label",
    "target",
    "y_true",
    "true_label",
    "ground_truth",
)

SCORE_COLUMN_CANDIDATES = (
    "score",
    "probability",
    "prob",
    "y_score",
    "pred_score",
    "prediction_score",
    "positive_probability",
    "joint_probability",
    "compatibility_score",
    "logit",
    "logits",
)

PREFERRED_PREDICTION_FILES = (
    "test_predictions.csv",
    "final_test_predictions.csv",
    "predictions_test.csv",
    "test_scores.csv",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Find the experiment matching target test metrics and "
            "plot ROC and precision-recall curves from test predictions."
        )
    )
    parser.add_argument(
        "--outputs_root",
        type=Path,
        default=Path("outputs"),
    )
    parser.add_argument(
        "--metrics_json",
        type=Path,
        default=None,
        help="Optional exact final_metrics.json path.",
    )
    parser.add_argument(
        "--prediction_csv",
        type=Path,
        default=None,
        help="Optional exact test prediction CSV path.",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.001,
        help="Maximum absolute difference for each target metric.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
    )
    return parser.parse_args()


def normalize_metric_value(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None

    if not math.isfinite(numeric):
        return None

    if 1.0 < numeric <= 100.0:
        numeric /= 100.0

    return numeric


def extract_metric(
    mapping: dict[str, Any],
    aliases: tuple[str, ...],
) -> float | None:
    lower_to_key = {
        str(key).lower(): key
        for key in mapping
    }

    for alias in aliases:
        original_key = lower_to_key.get(alias.lower())

        if original_key is not None:
            return normalize_metric_value(mapping[original_key])

    return None


def iter_metric_bundles(
    value: Any,
    path: tuple[str, ...] = (),
) -> Iterator[tuple[tuple[str, ...], dict[str, Any]]]:
    if isinstance(value, dict):
        metrics = {
            metric_name: extract_metric(value, aliases)
            for metric_name, aliases in METRIC_ALIASES.items()
        }

        if all(metric_value is not None for metric_value in metrics.values()):
            yield path, value

        for key, child in value.items():
            yield from iter_metric_bundles(
                child,
                path + (str(key),),
            )

    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from iter_metric_bundles(
                child,
                path + (str(index),),
            )


def evaluate_bundle(
    bundle: dict[str, Any],
) -> tuple[dict[str, float], dict[str, float], float]:
    values: dict[str, float] = {}
    differences: dict[str, float] = {}

    for metric_name, target_value in TARGET_METRICS.items():
        metric_value = extract_metric(
            bundle,
            METRIC_ALIASES[metric_name],
        )

        if metric_value is None:
            raise ValueError(
                f"Metric is missing from bundle: {metric_name}"
            )

        values[metric_name] = metric_value
        differences[metric_name] = abs(
            metric_value - target_value
        )

    error = max(differences.values())

    return values, differences, error


def find_matching_metrics(
    metrics_paths: list[Path],
    tolerance: float,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []

    for metrics_path in metrics_paths:
        try:
            with metrics_path.open("r", encoding="utf-8") as file:
                payload = json.load(file)
        except (OSError, json.JSONDecodeError):
            continue

        for bundle_path, bundle in iter_metric_bundles(payload):
            values, differences, error = evaluate_bundle(bundle)

            candidates.append(
                {
                    "metrics_path": metrics_path.resolve(),
                    "bundle_path": ".".join(bundle_path),
                    "bundle": bundle,
                    "values": values,
                    "differences": differences,
                    "error": error,
                    "mtime": metrics_path.stat().st_mtime,
                    "within_tolerance": error <= tolerance,
                }
            )

    candidates.sort(
        key=lambda item: (
            not item["within_tolerance"],
            item["error"],
            -item["mtime"],
        )
    )

    return candidates


def print_candidate_table(
    candidates: list[dict[str, Any]],
    limit: int = 10,
) -> None:
    print("=" * 110)
    print("MATCHING METRIC CANDIDATES")
    print("=" * 110)

    for index, candidate in enumerate(candidates[:limit], start=1):
        values = candidate["values"]

        print(
            f"[{index}] error={candidate['error']:.8f} | "
            f"acc={values['acc']:.6f} | "
            f"precision={values['precision']:.6f} | "
            f"recall={values['recall']:.6f} | "
            f"f1={values['f1']:.6f}"
        )
        print(f"    JSON   : {candidate['metrics_path']}")
        print(f"    Bundle : {candidate['bundle_path']}")


def find_prediction_csv(result_dir: Path) -> Path:
    for filename in PREFERRED_PREDICTION_FILES:
        candidate = result_dir / filename

        if candidate.exists():
            return candidate.resolve()

    recursive_candidates = sorted(
        (
            path
            for path in result_dir.rglob("*.csv")
            if "test" in path.name.lower()
            and (
                "pred" in path.name.lower()
                or "score" in path.name.lower()
            )
        ),
        key=lambda path: (
            len(path.parts),
            path.name.lower(),
        ),
    )

    if not recursive_candidates:
        raise FileNotFoundError(
            f"No test prediction CSV was found under: {result_dir}"
        )

    return recursive_candidates[0].resolve()


def find_column(
    columns: list[str],
    candidates: tuple[str, ...],
) -> str | None:
    lower_to_original = {
        column.lower(): column
        for column in columns
    }

    for candidate in candidates:
        matched = lower_to_original.get(candidate.lower())

        if matched is not None:
            return matched

    for column in columns:
        lowered = column.lower()

        for candidate in candidates:
            if candidate.lower() in lowered:
                return column

    return None


def load_labels_and_scores(
    prediction_csv: Path,
) -> tuple[np.ndarray, np.ndarray, str, str]:
    dataframe = pd.read_csv(prediction_csv)
    columns = dataframe.columns.astype(str).tolist()

    label_column = find_column(
        columns,
        LABEL_COLUMN_CANDIDATES,
    )
    score_column = find_column(
        columns,
        SCORE_COLUMN_CANDIDATES,
    )

    if label_column is None:
        raise KeyError(
            "Could not detect the ground-truth label column. "
            f"Available columns: {columns}"
        )

    if score_column is None:
        raise KeyError(
            "Could not detect the continuous prediction score column. "
            f"Available columns: {columns}"
        )

    labels = pd.to_numeric(
        dataframe[label_column],
        errors="coerce",
    ).to_numpy(dtype=np.float64)

    scores = pd.to_numeric(
        dataframe[score_column],
        errors="coerce",
    ).to_numpy(dtype=np.float64)

    valid_mask = (
        np.isfinite(labels)
        & np.isfinite(scores)
    )

    labels = labels[valid_mask].astype(np.int64)
    scores = scores[valid_mask].astype(np.float64)

    if "logit" in score_column.lower():
        scores = 1.0 / (1.0 + np.exp(-scores))

    if scores.min() < 0.0 or scores.max() > 1.0:
        raise ValueError(
            "The detected score column is outside [0, 1]. "
            f"Column={score_column}, "
            f"min={scores.min()}, max={scores.max()}"
        )

    if np.unique(labels).size != 2:
        raise ValueError(
            f"Binary labels are required: {np.unique(labels)}"
        )

    if np.unique(scores).size <= 2:
        raise ValueError(
            "The detected score column contains only binary predictions. "
            "ROC and PR curves require continuous probabilities or scores."
        )

    return labels, scores, label_column, score_column


def find_threshold(bundle: dict[str, Any]) -> float:
    for key in (
        "threshold",
        "selected_threshold",
        "decision_threshold",
    ):
        if key in bundle:
            value = normalize_metric_value(bundle[key])

            if value is not None:
                return float(value)

    return 0.5


def calculate_threshold_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    predictions = (scores >= threshold).astype(np.int64)

    return {
        "acc": float(accuracy_score(labels, predictions)),
        "precision": float(
            precision_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
    }


def create_figure(
    output_dir: Path,
    labels: np.ndarray,
    scores: np.ndarray,
    table_metrics: dict[str, float],
    result_name: str,
) -> dict[str, float]:
    fpr, tpr, roc_thresholds = roc_curve(
        labels,
        scores,
    )
    roc_auc_value = float(
        roc_auc_score(labels, scores)
    )

    precision_values, recall_values, pr_thresholds = (
        precision_recall_curve(
            labels,
            scores,
        )
    )

    pr_auc_value = float(
        auc(
            recall_values[::-1],
            precision_values[::-1],
        )
    )
    average_precision = float(
        average_precision_score(
            labels,
            scores,
        )
    )
    positive_ratio = float(labels.mean())

    figure = plt.figure(
        figsize=(13.5, 8.5),
        constrained_layout=True,
    )
    grid = figure.add_gridspec(
        2,
        2,
        height_ratios=(4.5, 1.2),
    )

    roc_axis = figure.add_subplot(grid[0, 0])
    pr_axis = figure.add_subplot(grid[0, 1])
    table_axis = figure.add_subplot(grid[1, :])

    roc_axis.plot(
        fpr,
        tpr,
        linewidth=2.5,
        label=f"ROC-AUC = {roc_auc_value:.4f}",
    )
    roc_axis.plot(
        [0.0, 1.0],
        [0.0, 1.0],
        linestyle="--",
        linewidth=1.2,
        label="Random baseline",
    )
    roc_axis.set_title("ROC Curve", fontsize=16, fontweight="bold")
    roc_axis.set_xlabel("False Positive Rate")
    roc_axis.set_ylabel("True Positive Rate")
    roc_axis.set_xlim(0.0, 1.0)
    roc_axis.set_ylim(0.0, 1.02)
    roc_axis.grid(alpha=0.25)
    roc_axis.legend(loc="lower right")

    pr_axis.plot(
        recall_values,
        precision_values,
        linewidth=2.5,
        label=(
            f"PR-AUC = {pr_auc_value:.4f}\n"
            f"AP = {average_precision:.4f}"
        ),
    )
    pr_axis.axhline(
        positive_ratio,
        linestyle="--",
        linewidth=1.2,
        label=f"Positive ratio = {positive_ratio:.4f}",
    )
    pr_axis.set_title(
        "Precision-Recall Curve",
        fontsize=16,
        fontweight="bold",
    )
    pr_axis.set_xlabel("Recall")
    pr_axis.set_ylabel("Precision")
    pr_axis.set_xlim(0.0, 1.0)
    pr_axis.set_ylim(0.0, 1.02)
    pr_axis.grid(alpha=0.25)
    pr_axis.legend(loc="lower left")

    figure.suptitle(
        f"ROC vs PR-AUC\n{result_name}",
        fontsize=19,
        fontweight="bold",
    )

    table_axis.axis("off")

    column_labels = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "ROC-AUC",
        "PR-AUC",
    ]
    row_values = [
        f"{table_metrics['acc'] * 100:.2f}%",
        f"{table_metrics['precision'] * 100:.2f}%",
        f"{table_metrics['recall'] * 100:.2f}%",
        f"{table_metrics['f1'] * 100:.2f}%",
        f"{roc_auc_value * 100:.2f}%",
        f"{pr_auc_value * 100:.2f}%",
    ]

    metric_table = table_axis.table(
        cellText=[row_values],
        colLabels=column_labels,
        cellLoc="center",
        loc="center",
    )
    metric_table.auto_set_font_size(False)
    metric_table.set_fontsize(12)
    metric_table.scale(1.0, 1.8)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    png_path = output_dir / "roc_pr_auc_with_metrics.png"
    pdf_path = output_dir / "roc_pr_auc_with_metrics.pdf"

    figure.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
    )
    figure.savefig(
        pdf_path,
        bbox_inches="tight",
    )
    plt.close(figure)

    pd.DataFrame(
        {
            "false_positive_rate": fpr,
            "true_positive_rate": tpr,
            "threshold": roc_thresholds,
        }
    ).to_csv(
        output_dir / "roc_curve_points.csv",
        index=False,
    )

    pr_threshold_column = np.concatenate(
        [
            pr_thresholds,
            np.asarray([np.nan]),
        ]
    )

    pd.DataFrame(
        {
            "recall": recall_values,
            "precision": precision_values,
            "threshold": pr_threshold_column,
        }
    ).to_csv(
        output_dir / "pr_curve_points.csv",
        index=False,
    )

    return {
        "roc_auc": roc_auc_value,
        "pr_auc": pr_auc_value,
        "average_precision": average_precision,
        "positive_ratio": positive_ratio,
        "png_path": str(png_path.resolve()),
        "pdf_path": str(pdf_path.resolve()),
    }


def main() -> None:
    args = parse_args()

    if args.metrics_json is not None:
        metrics_paths = [args.metrics_json]
    else:
        metrics_paths = sorted(
            args.outputs_root.rglob("final_metrics.json")
        )

    if not metrics_paths:
        raise FileNotFoundError(
            f"No final_metrics.json files found under: "
            f"{args.outputs_root}"
        )

    candidates = find_matching_metrics(
        metrics_paths=metrics_paths,
        tolerance=args.tolerance,
    )

    if not candidates:
        raise RuntimeError(
            "No metric bundles were found."
        )

    print_candidate_table(candidates)

    matching_candidates = [
        candidate
        for candidate in candidates
        if candidate["within_tolerance"]
    ]

    if not matching_candidates:
        raise RuntimeError(
            "No result matched all target metrics within the tolerance. "
            "Review the candidate table above."
        )

    selected = matching_candidates[0]
    metrics_path = selected["metrics_path"]
    result_dir = metrics_path.parent

    if args.prediction_csv is not None:
        prediction_csv = args.prediction_csv.resolve()
    else:
        prediction_csv = find_prediction_csv(result_dir)

    labels, scores, label_column, score_column = (
        load_labels_and_scores(prediction_csv)
    )

    threshold = find_threshold(selected["bundle"])
    recalculated_metrics = calculate_threshold_metrics(
        labels=labels,
        scores=scores,
        threshold=threshold,
    )

    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else result_dir / "roc_pr_curve"
    )

    curve_summary = create_figure(
        output_dir=output_dir,
        labels=labels,
        scores=scores,
        table_metrics=selected["values"],
        result_name=result_dir.name,
    )

    summary = {
        "target_metrics": TARGET_METRICS,
        "matched_metrics": selected["values"],
        "metric_differences": selected["differences"],
        "metrics_json": str(metrics_path),
        "metrics_bundle": selected["bundle_path"],
        "prediction_csv": str(prediction_csv),
        "label_column": label_column,
        "score_column": score_column,
        "test_row_count": int(len(labels)),
        "threshold_from_metrics": threshold,
        "recalculated_threshold_metrics": recalculated_metrics,
        **curve_summary,
    }

    summary_path = output_dir / "roc_pr_summary.json"

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print()
    print("=" * 110)
    print("ROC AND PR CURVE GENERATION DONE")
    print("=" * 110)
    print(f"Matched result dir : {result_dir}")
    print(f"Metrics JSON       : {metrics_path}")
    print(f"Prediction CSV     : {prediction_csv}")
    print(f"Label column       : {label_column}")
    print(f"Score column       : {score_column}")
    print(f"Test rows          : {len(labels)}")
    print(f"Threshold          : {threshold:.6f}")
    print(f"ROC-AUC            : {curve_summary['roc_auc']:.6f}")
    print(f"PR-AUC             : {curve_summary['pr_auc']:.6f}")
    print(f"Average Precision  : {curve_summary['average_precision']:.6f}")
    print(f"PNG                : {curve_summary['png_path']}")
    print(f"PDF                : {curve_summary['pdf_path']}")
    print(f"Summary JSON       : {summary_path.resolve()}")
    print("=" * 110)


if __name__ == "__main__":
    main()