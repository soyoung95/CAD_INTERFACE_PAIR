from __future__ import annotations

import json
from pathlib import Path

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


PREDICTION_CSV = Path(
    r"D:\soyoung\cad_uvnet_pair"
    r"\outputs\uvnet_gatv2_type_fusion_full_v2"
    r"\test_predictions.csv"
)

OUTPUT_DIR = Path(
    r"D:\soyoung\CAD_INTERFACE_PAIR"
    r"\outputs\uvnet_gatv2_type_fusion_full_v2_roc_pr"
)


def main() -> None:
    if not PREDICTION_CSV.exists():
        raise FileNotFoundError(PREDICTION_CSV)

    dataframe = pd.read_csv(PREDICTION_CSV)

    required_columns = {
        "label",
        "prediction",
        "score",
    }
    missing_columns = required_columns.difference(
        dataframe.columns
    )

    if missing_columns:
        raise KeyError(
            f"Missing columns: {sorted(missing_columns)}"
        )

    labels = pd.to_numeric(
        dataframe["label"],
        errors="raise",
    ).to_numpy(dtype=np.int64)

    predictions = pd.to_numeric(
        dataframe["prediction"],
        errors="raise",
    ).to_numpy(dtype=np.int64)

    scores = pd.to_numeric(
        dataframe["score"],
        errors="raise",
    ).to_numpy(dtype=np.float64)

    if set(np.unique(labels).tolist()) != {0, 1}:
        raise ValueError(
            f"Unexpected labels: {np.unique(labels)}"
        )

    if not np.isfinite(scores).all():
        raise ValueError("Non-finite scores were detected.")

    accuracy = float(
        accuracy_score(labels, predictions)
    )
    precision = float(
        precision_score(
            labels,
            predictions,
            zero_division=0,
        )
    )
    recall = float(
        recall_score(
            labels,
            predictions,
            zero_division=0,
        )
    )
    f1 = float(
        f1_score(
            labels,
            predictions,
            zero_division=0,
        )
    )

    false_positive_rate, true_positive_rate, roc_thresholds = (
        roc_curve(labels, scores)
    )
    roc_auc_value = float(
        roc_auc_score(labels, scores)
    )

    precision_curve, recall_curve, pr_thresholds = (
        precision_recall_curve(labels, scores)
    )

    pr_auc_value = float(
        auc(
            recall_curve[::-1],
            precision_curve[::-1],
        )
    )
    average_precision = float(
        average_precision_score(labels, scores)
    )
    positive_ratio = float(labels.mean())

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure = plt.figure(
        figsize=(13, 8),
        constrained_layout=True,
    )

    grid = figure.add_gridspec(
        2,
        2,
        height_ratios=[4.5, 1.2],
    )

    roc_axis = figure.add_subplot(
        grid[0, 0]
    )
    pr_axis = figure.add_subplot(
        grid[0, 1]
    )
    table_axis = figure.add_subplot(
        grid[1, :]
    )

    roc_axis.plot(
        false_positive_rate,
        true_positive_rate,
        linewidth=2.5,
        label=f"ROC-AUC = {roc_auc_value:.4f}",
    )
    roc_axis.plot(
        [0.0, 1.0],
        [0.0, 1.0],
        linestyle="--",
        linewidth=1.2,
        label="Random classifier",
    )
    roc_axis.set_title(
        "ROC Curve",
        fontsize=17,
        fontweight="bold",
    )
    roc_axis.set_xlabel(
        "False Positive Rate",
        fontsize=12,
    )
    roc_axis.set_ylabel(
        "True Positive Rate",
        fontsize=12,
    )
    roc_axis.set_xlim(0.0, 1.0)
    roc_axis.set_ylim(0.0, 1.02)
    roc_axis.grid(alpha=0.25)
    roc_axis.legend(loc="lower right")

    pr_axis.plot(
        recall_curve,
        precision_curve,
        linewidth=2.5,
        label=f"PR-AUC = {pr_auc_value:.4f}",
    )
    pr_axis.axhline(
        positive_ratio,
        linestyle="--",
        linewidth=1.2,
        label=f"Positive ratio = {positive_ratio:.4f}",
    )
    pr_axis.set_title(
        "Precision-Recall Curve",
        fontsize=17,
        fontweight="bold",
    )
    pr_axis.set_xlabel(
        "Recall",
        fontsize=12,
    )
    pr_axis.set_ylabel(
        "Precision",
        fontsize=12,
    )
    pr_axis.set_xlim(0.0, 1.0)
    pr_axis.set_ylim(0.0, 1.02)
    pr_axis.grid(alpha=0.25)
    pr_axis.legend(loc="lower left")

    figure.suptitle(
        "ROC vs PR-AUC",
        fontsize=22,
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

    table_values = [[
        f"{accuracy * 100:.2f}%",
        f"{precision * 100:.2f}%",
        f"{recall * 100:.2f}%",
        f"{f1 * 100:.2f}%",
        f"{roc_auc_value * 100:.2f}%",
        f"{pr_auc_value * 100:.2f}%",
    ]]

    metric_table = table_axis.table(
        cellText=table_values,
        colLabels=column_labels,
        cellLoc="center",
        loc="center",
    )
    metric_table.auto_set_font_size(False)
    metric_table.set_fontsize(12)
    metric_table.scale(1.0, 1.9)

    png_path = (
        OUTPUT_DIR
        / "uvnet_type_fusion_roc_pr.png"
    )
    pdf_path = (
        OUTPUT_DIR
        / "uvnet_type_fusion_roc_pr.pdf"
    )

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
            "false_positive_rate": false_positive_rate,
            "true_positive_rate": true_positive_rate,
            "threshold": roc_thresholds,
        }
    ).to_csv(
        OUTPUT_DIR / "roc_curve_points.csv",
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
            "recall": recall_curve,
            "precision": precision_curve,
            "threshold": pr_threshold_column,
        }
    ).to_csv(
        OUTPUT_DIR / "pr_curve_points.csv",
        index=False,
    )

    summary = {
        "prediction_csv": str(
            PREDICTION_CSV.resolve()
        ),
        "test_rows": int(len(labels)),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc_value,
        "pr_auc": pr_auc_value,
        "average_precision": average_precision,
        "positive_ratio": positive_ratio,
        "png": str(png_path.resolve()),
        "pdf": str(pdf_path.resolve()),
    }

    with (
        OUTPUT_DIR / "roc_pr_summary.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("=" * 90)
    print("ROC AND PR CURVE GENERATION DONE")
    print("=" * 90)
    print(f"Prediction CSV : {PREDICTION_CSV}")
    print(f"Test rows      : {len(labels)}")
    print(f"Accuracy       : {accuracy:.6f}")
    print(f"Precision      : {precision:.6f}")
    print(f"Recall         : {recall:.6f}")
    print(f"F1-score       : {f1:.6f}")
    print(f"ROC-AUC        : {roc_auc_value:.6f}")
    print(f"PR-AUC         : {pr_auc_value:.6f}")
    print(f"Average Prec.  : {average_precision:.6f}")
    print(f"PNG            : {png_path}")
    print(f"PDF            : {pdf_path}")
    print("=" * 90)


if __name__ == "__main__":
    main()