from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PREDICTION_PATH = Path(
    r"D:\soyoung\cad_uvnet_pair\outputs"
    r"\uvnet_gatv2_type_fusion_full_v2"
    r"\validation_predictions.csv"
)

# Maximum accuracy difference allowed for the near-best interval.
# 0.001 = 0.1 percentage point.
TOLERANCE = 0.001


def safe_divide(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator > 0 else 0.0


def calculate_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    predictions = (scores >= threshold).astype(np.int64)

    tp = int(((labels == 1) & (predictions == 1)).sum())
    tn = int(((labels == 0) & (predictions == 0)).sum())
    fp = int(((labels == 0) & (predictions == 1)).sum())
    fn = int(((labels == 1) & (predictions == 0)).sum())

    accuracy = safe_divide(tp + tn, len(labels))
    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    specificity = safe_divide(tn, tn + fp)

    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    balanced_accuracy = (recall + specificity) / 2.0

    return {
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "balanced_accuracy": balanced_accuracy,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def find_contiguous_ranges(
    thresholds: np.ndarray,
    step: float,
) -> list[tuple[float, float]]:
    if len(thresholds) == 0:
        return []

    ranges: list[tuple[float, float]] = []
    start = float(thresholds[0])
    previous = float(thresholds[0])

    for value in thresholds[1:]:
        current = float(value)

        if current - previous > step * 1.5:
            ranges.append((start, previous))
            start = current

        previous = current

    ranges.append((start, previous))
    return ranges


def main() -> None:
    if not PREDICTION_PATH.exists():
        raise FileNotFoundError(PREDICTION_PATH)

    data = pd.read_csv(PREDICTION_PATH)

    required_columns = {"label", "score"}
    missing_columns = required_columns.difference(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {sorted(missing_columns)}\n"
            f"Available columns: {data.columns.tolist()}"
        )

    labels = data["label"].to_numpy(dtype=np.int64)
    scores = data["score"].to_numpy(dtype=np.float64)

    step = 0.001
    thresholds = np.arange(0.0, 1.0 + step, step)

    results = pd.DataFrame(
        [
            calculate_metrics(labels, scores, threshold)
            for threshold in thresholds
        ]
    )

    best_accuracy = float(results["accuracy"].max())

    best_accuracy_rows = results[
        np.isclose(results["accuracy"], best_accuracy)
    ]

    near_best_rows = results[
        results["accuracy"] >= best_accuracy - TOLERANCE
    ]

    near_best_ranges = find_contiguous_ranges(
        near_best_rows["threshold"].to_numpy(),
        step,
    )

    best_f1_row = results.loc[results["f1"].idxmax()]
    best_balanced_row = results.loc[
        results["balanced_accuracy"].idxmax()
    ]

    threshold_05_row = results.iloc[
        (results["threshold"] - 0.5).abs().argmin()
    ]

    print("=" * 100)
    print("VALIDATION THRESHOLD SEARCH")
    print("=" * 100)
    print(f"Prediction file : {PREDICTION_PATH}")
    print(f"Validation rows : {len(data):,}")
    print(f"Search step     : {step}")
    print()

    print("[Best validation accuracy]")
    print(f"Accuracy        : {best_accuracy:.8f}")
    print(
        "Best threshold(s): "
        + ", ".join(
            f"{value:.3f}"
            for value in best_accuracy_rows["threshold"]
        )
    )
    print()

    print(
        f"[Near-best accuracy ranges: "
        f"within {TOLERANCE * 100:.2f}%p of maximum]"
    )

    for start, end in near_best_ranges:
        print(f"{start:.3f} ~ {end:.3f}")

    print()
    print("[Threshold 0.500]")
    print(
        threshold_05_row[
            [
                "accuracy",
                "precision",
                "recall",
                "specificity",
                "f1",
                "balanced_accuracy",
            ]
        ].to_string()
    )

    print()
    print("[Best F1-score]")
    print(best_f1_row.to_string())

    print()
    print("[Best balanced accuracy]")
    print(best_balanced_row.to_string())

    output_path = Path.cwd() / "validation_threshold_search.csv"
    results.to_csv(output_path, index=False, encoding="utf-8-sig")

    print()
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()