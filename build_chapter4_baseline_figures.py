from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASELINE_DIR = Path(
    r"D:\soyoung\cad_uvnet_pair\outputs\uvnet_gatv2_type_fusion_full_v2"
)

OUTPUT_DIR = Path(
    r"D:\soyoung\CAD_INTERFACE_PAIR\chapter4_baseline_figures"
)

FINAL_METRICS_PATH = BASELINE_DIR / "final_metrics.json"
TRAINING_HISTORY_PATH = BASELINE_DIR / "training_history.csv"
TRAIN_PREDICTIONS_PATH = BASELINE_DIR / "train_predictions.csv"
VALIDATION_PREDICTIONS_PATH = BASELINE_DIR / "validation_predictions.csv"
TEST_PREDICTIONS_PATH = BASELINE_DIR / "test_predictions.csv"
RESOLUTION_SUMMARY_PATH = BASELINE_DIR / "train_resolution_summary.json"


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required file was not found: {path}")


def load_json(path: Path) -> dict[str, Any]:
    require_file(path)

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object: {path}")

    return data


def flatten_json(
    value: Any,
    prefix: str = "",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    if isinstance(value, dict):
        for key, child in value.items():
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            rows.extend(flatten_json(child, child_prefix))

    elif isinstance(value, list):
        if all(not isinstance(item, (dict, list)) for item in value):
            rows.append(
                {
                    "key": prefix,
                    "value": json.dumps(value, ensure_ascii=False),
                }
            )
        else:
            for index, child in enumerate(value):
                child_prefix = f"{prefix}[{index}]"
                rows.extend(flatten_json(child, child_prefix))

    else:
        rows.append(
            {
                "key": prefix,
                "value": value,
            }
        )

    return rows


def get_nested(
    data: dict[str, Any],
    *keys: str,
    default: Any = None,
) -> Any:
    value: Any = data

    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return default
        value = value[key]

    return value


def save_figure(
    figure: plt.Figure,
    filename: str,
) -> None:
    png_path = OUTPUT_DIR / f"{filename}.png"
    pdf_path = OUTPUT_DIR / f"{filename}.pdf"

    figure.tight_layout()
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

    print(f"Saved PNG: {png_path}")
    print(f"Saved PDF: {pdf_path}")


def validate_history_columns(history: pd.DataFrame) -> None:
    required_columns = {
        "epoch",
        "train_loss",
        "train_acc",
        "val_loss",
        "val_acc_05",
        "val_f1_05",
        "val_auc",
    }

    missing_columns = required_columns.difference(history.columns)

    if missing_columns:
        missing_text = ", ".join(sorted(missing_columns))
        raise ValueError(
            f"training_history.csv is missing columns: {missing_text}"
        )


def create_loss_figure(
    history: pd.DataFrame,
    best_epoch: int,
) -> None:
    figure, axis = plt.subplots(figsize=(8.0, 5.2))

    axis.plot(
        history["epoch"],
        history["train_loss"],
        marker="o",
        markersize=3,
        linewidth=1.5,
        label="Train loss",
    )
    axis.plot(
        history["epoch"],
        history["val_loss"],
        marker="s",
        markersize=3,
        linewidth=1.5,
        label="Validation loss",
    )
    axis.axvline(
        best_epoch,
        linestyle="--",
        linewidth=1.2,
        label=f"Best epoch ({best_epoch})",
    )

    axis.set_xlabel("Epoch")
    axis.set_ylabel("Loss")
    axis.set_title("Training and Validation Loss")
    axis.grid(True, alpha=0.3)
    axis.legend()

    save_figure(figure, "figure_4_1_training_validation_loss")


def create_accuracy_figure(
    history: pd.DataFrame,
    best_epoch: int,
) -> None:
    figure, axis = plt.subplots(figsize=(8.0, 5.2))

    axis.plot(
        history["epoch"],
        history["train_acc"],
        marker="o",
        markersize=3,
        linewidth=1.5,
        label="Train accuracy",
    )
    axis.plot(
        history["epoch"],
        history["val_acc_05"],
        marker="s",
        markersize=3,
        linewidth=1.5,
        label="Validation accuracy",
    )
    axis.axvline(
        best_epoch,
        linestyle="--",
        linewidth=1.2,
        label=f"Best epoch ({best_epoch})",
    )

    axis.set_xlabel("Epoch")
    axis.set_ylabel("Accuracy")
    axis.set_ylim(0.0, 1.0)
    axis.set_title("Training and Validation Accuracy")
    axis.grid(True, alpha=0.3)
    axis.legend()

    save_figure(figure, "figure_4_2_training_validation_accuracy")


def create_validation_metric_figure(
    history: pd.DataFrame,
    best_epoch: int,
) -> None:
    figure, axis = plt.subplots(figsize=(8.0, 5.2))

    axis.plot(
        history["epoch"],
        history["val_f1_05"],
        marker="o",
        markersize=3,
        linewidth=1.5,
        label="Validation F1-score",
    )
    axis.plot(
        history["epoch"],
        history["val_auc"],
        marker="s",
        markersize=3,
        linewidth=1.5,
        label="Validation AUC",
    )
    axis.axvline(
        best_epoch,
        linestyle="--",
        linewidth=1.2,
        label=f"Best epoch ({best_epoch})",
    )

    axis.set_xlabel("Epoch")
    axis.set_ylabel("Metric value")
    axis.set_ylim(0.0, 1.0)
    axis.set_title("Validation F1-score and AUC")
    axis.grid(True, alpha=0.3)
    axis.legend()

    save_figure(figure, "figure_4_3_validation_f1_auc")


def calculate_confusion_counts(
    predictions: pd.DataFrame,
) -> dict[str, int]:
    required_columns = {"label", "prediction"}
    missing_columns = required_columns.difference(predictions.columns)

    if missing_columns:
        missing_text = ", ".join(sorted(missing_columns))
        raise ValueError(
            f"Prediction CSV is missing columns: {missing_text}"
        )

    labels = predictions["label"].astype(int)
    predicted = predictions["prediction"].astype(int)

    tp = int(((labels == 1) & (predicted == 1)).sum())
    tn = int(((labels == 0) & (predicted == 0)).sum())
    fp = int(((labels == 0) & (predicted == 1)).sum())
    fn = int(((labels == 1) & (predicted == 0)).sum())

    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def create_confusion_matrix_figure(
    predictions: pd.DataFrame,
) -> dict[str, int]:
    counts = calculate_confusion_counts(predictions)

    matrix = np.array(
        [
            [counts["tn"], counts["fp"]],
            [counts["fn"], counts["tp"]],
        ],
        dtype=int,
    )

    figure, axis = plt.subplots(figsize=(6.2, 5.4))
    image = axis.imshow(matrix)

    axis.set_xticks([0, 1])
    axis.set_yticks([0, 1])
    axis.set_xticklabels(["Predicted negative", "Predicted positive"])
    axis.set_yticklabels(["Actual negative", "Actual positive"])
    axis.set_xlabel("Prediction")
    axis.set_ylabel("Ground truth")
    axis.set_title("Test Confusion Matrix")

    maximum_value = matrix.max()

    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            value = matrix[row_index, column_index]

            text_color = (
                "white"
                if value > maximum_value / 2
                else "black"
            )

            axis.text(
                column_index,
                row_index,
                f"{value:,}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=13,
            )

    figure.colorbar(image, ax=axis)

    save_figure(figure, "figure_4_4_test_confusion_matrix")

    return counts


def create_score_distribution_figure(
    predictions: pd.DataFrame,
    threshold: float,
) -> None:
    required_columns = {"label", "score"}
    missing_columns = required_columns.difference(predictions.columns)

    if missing_columns:
        missing_text = ", ".join(sorted(missing_columns))
        raise ValueError(
            f"Prediction CSV is missing columns: {missing_text}"
        )

    negative_scores = predictions.loc[
        predictions["label"].astype(int) == 0,
        "score",
    ].astype(float)

    positive_scores = predictions.loc[
        predictions["label"].astype(int) == 1,
        "score",
    ].astype(float)

    figure, axis = plt.subplots(figsize=(8.0, 5.2))

    axis.hist(
        negative_scores,
        bins=40,
        alpha=0.55,
        label="Actual negative",
    )
    axis.hist(
        positive_scores,
        bins=40,
        alpha=0.55,
        label="Actual positive",
    )
    axis.axvline(
        threshold,
        linestyle="--",
        linewidth=1.5,
        label=f"Threshold ({threshold:.2f})",
    )

    axis.set_xlabel("Prediction score")
    axis.set_ylabel("Number of part pairs")
    axis.set_title("Test Prediction Score Distribution")
    axis.grid(True, alpha=0.3)
    axis.legend()

    save_figure(figure, "figure_4_5_test_score_distribution")


def summarize_prediction_split(
    split_name: str,
    path: Path,
) -> dict[str, Any]:
    require_file(path)

    data = pd.read_csv(path)
    counts = calculate_confusion_counts(data)

    positive_count = int((data["label"].astype(int) == 1).sum())
    negative_count = int((data["label"].astype(int) == 0).sum())

    return {
        "split": split_name,
        "total_pairs": int(len(data)),
        "positive_pairs": positive_count,
        "negative_pairs": negative_count,
        "tp": counts["tp"],
        "tn": counts["tn"],
        "fp": counts["fp"],
        "fn": counts["fn"],
    }


def create_data_count_table() -> pd.DataFrame:
    rows = [
        summarize_prediction_split(
            "Train",
            TRAIN_PREDICTIONS_PATH,
        ),
        summarize_prediction_split(
            "Validation",
            VALIDATION_PREDICTIONS_PATH,
        ),
        summarize_prediction_split(
            "Test",
            TEST_PREDICTIONS_PATH,
        ),
    ]

    table = pd.DataFrame(rows)
    output_path = OUTPUT_DIR / "table_4_data_counts.csv"
    table.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"Saved table: {output_path}")

    return table


def create_training_config_table(
    metrics: dict[str, Any],
) -> pd.DataFrame:
    config = get_nested(metrics, "config", default={})

    if not isinstance(config, dict):
        config = {}

    rows = [
        {"item": "Maximum epochs", "value": config.get("epochs")},
        {"item": "Best epoch", "value": metrics.get("best_epoch")},
        {"item": "Batch size", "value": config.get("batch_size")},
        {"item": "Hidden dimension", "value": config.get("hidden_dim")},
        {"item": "GATv2 layers", "value": config.get("num_layers")},
        {"item": "GATv2 heads", "value": config.get("gat_heads")},
        {"item": "Cross-attention heads", "value": config.get("cross_heads")},
        {"item": "Dropout", "value": config.get("dropout")},
        {"item": "Learning rate", "value": config.get("lr")},
        {"item": "Weight decay", "value": config.get("weight_decay")},
        {"item": "Patience", "value": config.get("patience")},
        {
            "item": "Threshold metric",
            "value": config.get("threshold_metric"),
        },
        {
            "item": "Selected threshold",
            "value": metrics.get(
                "selected_threshold_from_validation"
            ),
        },
        {
            "item": "Training elapsed time",
            "value": metrics.get("training_elapsed_hms"),
        },
        {
            "item": "Total elapsed time",
            "value": metrics.get("total_elapsed_hms"),
        },
    ]

    table = pd.DataFrame(rows)
    output_path = OUTPUT_DIR / "table_4_training_config.csv"
    table.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"Saved table: {output_path}")

    return table


def create_metric_table(
    metrics: dict[str, Any],
) -> pd.DataFrame:
    split_definitions = [
        (
            "Train",
            "train_loss",
            "train_metrics_selected_threshold",
        ),
        (
            "Validation",
            "validation_loss",
            "validation_metrics_selected_threshold",
        ),
        (
            "Test",
            "test_loss",
            "test_metrics_selected_threshold",
        ),
    ]

    rows: list[dict[str, Any]] = []

    for split_name, loss_key, metric_key in split_definitions:
        split_metrics = metrics.get(metric_key, {})

        if not isinstance(split_metrics, dict):
            split_metrics = {}

        rows.append(
            {
                "split": split_name,
                "loss": metrics.get(loss_key),
                "accuracy": split_metrics.get("acc"),
                "precision": split_metrics.get("precision"),
                "recall": split_metrics.get("recall"),
                "specificity": split_metrics.get("specificity"),
                "f1_score": split_metrics.get("f1"),
                "auc": split_metrics.get("auc"),
                "tp": split_metrics.get("tp"),
                "tn": split_metrics.get("tn"),
                "fp": split_metrics.get("fp"),
                "fn": split_metrics.get("fn"),
            }
        )

    table = pd.DataFrame(rows)
    output_path = OUTPUT_DIR / "table_4_baseline_metrics.csv"
    table.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"Saved table: {output_path}")

    return table


def create_resolution_summary_table() -> pd.DataFrame:
    if not RESOLUTION_SUMMARY_PATH.exists():
        print(
            "Resolution summary was not found. "
            "The resolution table will not be generated."
        )
        return pd.DataFrame()

    resolution_summary = load_json(RESOLUTION_SUMMARY_PATH)
    flattened_rows = flatten_json(resolution_summary)
    table = pd.DataFrame(flattened_rows)

    output_path = OUTPUT_DIR / "table_4_resolution_summary_flat.csv"
    table.to_csv(output_path, index=False, encoding="utf-8-sig")

    copied_json_path = OUTPUT_DIR / "train_resolution_summary_copy.json"

    with copied_json_path.open("w", encoding="utf-8") as file:
        json.dump(
            resolution_summary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Saved table: {output_path}")
    print(f"Saved JSON copy: {copied_json_path}")

    return table


def write_text_summary(
    metrics: dict[str, Any],
    data_counts: pd.DataFrame,
    confusion_counts: dict[str, int],
    resolution_table: pd.DataFrame,
) -> None:
    test_metrics = metrics.get(
        "test_metrics_selected_threshold",
        {},
    )

    if not isinstance(test_metrics, dict):
        test_metrics = {}

    lines = [
        "CHAPTER 4 BASELINE SUMMARY",
        "=" * 80,
        f"Baseline directory: {BASELINE_DIR}",
        f"Best epoch: {metrics.get('best_epoch')}",
        (
            "Selected threshold: "
            f"{metrics.get('selected_threshold_from_validation')}"
        ),
        (
            "Training elapsed time: "
            f"{metrics.get('training_elapsed_hms')}"
        ),
        (
            "Total elapsed time: "
            f"{metrics.get('total_elapsed_hms')}"
        ),
        "",
        "TEST METRICS",
        "-" * 80,
        f"Accuracy: {test_metrics.get('acc')}",
        f"Precision: {test_metrics.get('precision')}",
        f"Recall: {test_metrics.get('recall')}",
        f"Specificity: {test_metrics.get('specificity')}",
        f"F1-score: {test_metrics.get('f1')}",
        f"AUC: {test_metrics.get('auc')}",
        "",
        "TEST CONFUSION MATRIX",
        "-" * 80,
        f"TP: {confusion_counts['tp']}",
        f"TN: {confusion_counts['tn']}",
        f"FP: {confusion_counts['fp']}",
        f"FN: {confusion_counts['fn']}",
        "",
        "DATA COUNTS",
        "-" * 80,
        data_counts.to_string(index=False),
    ]

    if not resolution_table.empty:
        lines.extend(
            [
                "",
                "RESOLUTION SUMMARY",
                "-" * 80,
                resolution_table.to_string(index=False),
            ]
        )

    output_path = OUTPUT_DIR / "chapter4_baseline_summary.txt"

    with output_path.open("w", encoding="utf-8") as file:
        file.write("\n".join(lines))

    print(f"Saved summary: {output_path}")


def main() -> None:
    print("=" * 100)
    print("CHAPTER 4 BASELINE FIGURE GENERATION")
    print("=" * 100)
    print(f"Baseline directory: {BASELINE_DIR}")
    print(f"Output directory  : {OUTPUT_DIR}")

    required_paths = [
        FINAL_METRICS_PATH,
        TRAINING_HISTORY_PATH,
        TRAIN_PREDICTIONS_PATH,
        VALIDATION_PREDICTIONS_PATH,
        TEST_PREDICTIONS_PATH,
    ]

    for path in required_paths:
        require_file(path)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    metrics = load_json(FINAL_METRICS_PATH)
    history = pd.read_csv(TRAINING_HISTORY_PATH)
    test_predictions = pd.read_csv(TEST_PREDICTIONS_PATH)

    validate_history_columns(history)

    best_epoch = int(metrics.get("best_epoch", 0))
    threshold = float(
        metrics.get("selected_threshold_from_validation", 0.5)
    )

    create_loss_figure(history, best_epoch)
    create_accuracy_figure(history, best_epoch)
    create_validation_metric_figure(history, best_epoch)

    confusion_counts = create_confusion_matrix_figure(
        test_predictions
    )

    create_score_distribution_figure(
        test_predictions,
        threshold,
    )

    data_counts = create_data_count_table()
    create_training_config_table(metrics)
    create_metric_table(metrics)
    resolution_table = create_resolution_summary_table()

    write_text_summary(
        metrics=metrics,
        data_counts=data_counts,
        confusion_counts=confusion_counts,
        resolution_table=resolution_table,
    )

    print()
    print("=" * 100)
    print("GENERATION COMPLETED")
    print("=" * 100)
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Best epoch      : {best_epoch}")
    print(f"Threshold       : {threshold:.4f}")
    print(f"TP              : {confusion_counts['tp']}")
    print(f"TN              : {confusion_counts['tn']}")
    print(f"FP              : {confusion_counts['fp']}")
    print(f"FN              : {confusion_counts['fn']}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print()
        print("=" * 100)
        print("GENERATION FAILED")
        print("=" * 100)
        print(f"{type(error).__name__}: {error}")
        sys.exit(1)