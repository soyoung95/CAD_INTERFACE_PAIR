from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)


TARGET = {
    "accuracy": 0.6082,
    "precision": 0.6065,
    "recall": 0.6168,
    "f1": 0.6116,
}

LABEL_ALIASES = (
    "label",
    "y_true",
    "true_label",
    "target",
    "ground_truth",
    "actual",
)

PREDICTION_ALIASES = (
    "prediction",
    "pred",
    "y_pred",
    "predicted_label",
    "pred_label",
    "binary_prediction",
)

SCORE_ALIASES = (
    "score",
    "probability",
    "prob",
    "y_score",
    "pred_score",
    "prediction_score",
    "positive_probability",
    "compatibility_score",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--roots",
        nargs="+",
        default=[
            r"D:\soyoung\CAD_INTERFACE_PAIR",
            r"D:\soyoung\cad_uvnet_pair",
            r"D:\soyoung\cad_uvnet_pair_professor_package_20260604",
        ],
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.00015,
    )
    parser.add_argument(
        "--output_csv",
        type=Path,
        default=Path(
            r"D:\soyoung\CAD_INTERFACE_PAIR"
            r"\outputs\matching_test_prediction_candidates.csv"
        ),
    )
    return parser.parse_args()


def find_exact_column(
    columns: list[str],
    aliases: tuple[str, ...],
) -> str | None:
    lookup = {
        str(column).strip().lower(): str(column)
        for column in columns
    }

    for alias in aliases:
        if alias in lookup:
            return lookup[alias]

    return None


def find_binary_columns(
    dataframe: pd.DataFrame,
    excluded: set[str],
) -> list[str]:
    candidates: list[str] = []

    for column in dataframe.columns:
        column = str(column)

        if column in excluded:
            continue

        numeric = pd.to_numeric(
            dataframe[column],
            errors="coerce",
        ).dropna()

        if numeric.empty:
            continue

        unique_values = set(
            numeric.astype(float).unique().tolist()
        )

        if unique_values and unique_values.issubset({0.0, 1.0}):
            candidates.append(column)

    return candidates


def find_score_columns(
    dataframe: pd.DataFrame,
    excluded: set[str],
) -> list[str]:
    columns = [str(column) for column in dataframe.columns]
    found: list[str] = []

    for alias in SCORE_ALIASES:
        matched = find_exact_column(columns, (alias,))

        if matched is not None and matched not in excluded:
            found.append(matched)

    for column in columns:
        lowered = column.lower()

        if column in excluded or column in found:
            continue

        if any(
            token in lowered
            for token in ("score", "prob", "logit")
        ):
            found.append(column)

    return found


def compute_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
) -> dict[str, float]:
    return {
        "accuracy": float(
            accuracy_score(labels, predictions)
        ),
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


def metric_error(
    metrics: dict[str, float],
) -> tuple[float, float]:
    differences = [
        abs(metrics[name] - TARGET[name])
        for name in TARGET
    ]

    return max(differences), sum(differences)


def append_candidate(
    candidates: list[dict[str, object]],
    path: Path,
    label_column: str,
    prediction_column: str,
    method: str,
    threshold: float | None,
    labels: np.ndarray,
    predictions: np.ndarray,
    score_columns: list[str],
) -> None:
    metrics = compute_metrics(
        labels,
        predictions,
    )
    max_error, total_error = metric_error(metrics)

    candidates.append(
        {
            "max_error": max_error,
            "total_error": total_error,
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "rows": len(labels),
            "method": method,
            "threshold": threshold,
            "label_column": label_column,
            "prediction_column": prediction_column,
            "score_columns": "|".join(score_columns),
            "path": str(path.resolve()),
        }
    )


def inspect_prediction_file(
    path: Path,
    candidates: list[dict[str, object]],
) -> None:
    try:
        dataframe = pd.read_csv(path)
    except Exception:
        return

    if dataframe.empty:
        return

    columns = [str(column) for column in dataframe.columns]
    label_column = find_exact_column(
        columns,
        LABEL_ALIASES,
    )

    if label_column is None:
        return

    labels_series = pd.to_numeric(
        dataframe[label_column],
        errors="coerce",
    )

    valid_label_mask = labels_series.notna()
    dataframe = dataframe.loc[valid_label_mask].copy()

    labels = labels_series.loc[
        valid_label_mask
    ].astype(np.int64).to_numpy()

    if set(np.unique(labels).tolist()) != {0, 1}:
        return

    prediction_column = find_exact_column(
        columns,
        PREDICTION_ALIASES,
    )

    excluded = {label_column}
    score_columns = find_score_columns(
        dataframe,
        excluded=excluded,
    )

    binary_columns = find_binary_columns(
        dataframe,
        excluded=excluded,
    )

    if prediction_column is not None:
        binary_columns = [
            prediction_column,
            *[
                column
                for column in binary_columns
                if column != prediction_column
            ],
        ]

    for column in binary_columns:
        predictions_series = pd.to_numeric(
            dataframe[column],
            errors="coerce",
        )

        valid_mask = predictions_series.notna()

        if not valid_mask.all():
            continue

        predictions = predictions_series.astype(
            np.int64
        ).to_numpy()

        append_candidate(
            candidates=candidates,
            path=path,
            label_column=label_column,
            prediction_column=column,
            method="stored_binary_prediction",
            threshold=None,
            labels=labels,
            predictions=predictions,
            score_columns=score_columns,
        )

    for score_column in score_columns:
        score_series = pd.to_numeric(
            dataframe[score_column],
            errors="coerce",
        )

        if score_series.isna().any():
            continue

        scores = score_series.to_numpy(
            dtype=np.float64
        )

        if "logit" in score_column.lower():
            scores = 1.0 / (
                1.0 + np.exp(-np.clip(scores, -50.0, 50.0))
            )

        if (
            float(scores.min()) < 0.0
            or float(scores.max()) > 1.0
        ):
            continue

        predictions = (
            scores >= 0.5
        ).astype(np.int64)

        append_candidate(
            candidates=candidates,
            path=path,
            label_column=label_column,
            prediction_column=score_column,
            method="score_threshold",
            threshold=0.5,
            labels=labels,
            predictions=predictions,
            score_columns=score_columns,
        )


def collect_prediction_files(
    roots: list[Path],
) -> list[Path]:
    files: set[Path] = set()

    for root in roots:
        if not root.exists():
            continue

        for path in root.rglob("*.csv"):
            lowered = path.name.lower()

            if "test" not in lowered:
                continue

            if not any(
                token in lowered
                for token in (
                    "prediction",
                    "predictions",
                    "ensemble",
                    "fusion",
                    "score",
                )
            ):
                continue

            if "feature" in lowered:
                continue

            files.add(path)

    return sorted(files)


def main() -> None:
    args = parse_args()

    roots = [
        Path(root)
        for root in args.roots
    ]
    prediction_files = collect_prediction_files(
        roots
    )

    print("=" * 110)
    print("STRUCTURED TEST PREDICTION METRIC SEARCH")
    print("=" * 110)
    print(f"Prediction CSV files: {len(prediction_files)}")

    candidates: list[dict[str, object]] = []

    for index, path in enumerate(
        prediction_files,
        start=1,
    ):
        inspect_prediction_file(
            path,
            candidates,
        )

        if index % 100 == 0:
            print(
                f"Checked: {index}/{len(prediction_files)}"
            )

    if not candidates:
        raise RuntimeError(
            "No usable test prediction CSV was found."
        )

    result = pd.DataFrame(candidates).sort_values(
        ["max_error", "total_error"],
        ascending=True,
    )

    args.output_csv.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    result.to_csv(
        args.output_csv,
        index=False,
        encoding="utf-8-sig",
    )

    print()
    print("=" * 110)
    print("TOP MATCHING RESULTS")
    print("=" * 110)

    for rank, row in enumerate(
        result.head(20).itertuples(index=False),
        start=1,
    ):
        print(
            f"[{rank}] error={row.max_error:.8f} | "
            f"acc={row.accuracy:.6f} | "
            f"precision={row.precision:.6f} | "
            f"recall={row.recall:.6f} | "
            f"f1={row.f1:.6f}"
        )
        print(
            f"    Method : {row.method}"
        )
        print(
            f"    Label  : {row.label_column}"
        )
        print(
            f"    Pred   : {row.prediction_column}"
        )
        print(
            f"    Scores : {row.score_columns}"
        )
        print(
            f"    CSV    : {row.path}"
        )

    exact = result[
        result["max_error"] <= args.tolerance
    ]

    print()
    print("=" * 110)

    if exact.empty:
        print("EXACT MATCH: NOT FOUND")
        print(
            "The table values may have been manually entered, "
            "rounded from another result, or stored elsewhere."
        )
    else:
        print(f"EXACT MATCH COUNT: {len(exact)}")
        print(
            exact[
                [
                    "accuracy",
                    "precision",
                    "recall",
                    "f1",
                    "prediction_column",
                    "score_columns",
                    "path",
                ]
            ].to_string(index=False)
        )

    print(f"Full results: {args.output_csv}")
    print("=" * 110)


if __name__ == "__main__":
    main()