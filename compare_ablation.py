from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


EXPERIMENT_ORDER = (
    "full",
    "no_input_features",
    "no_edge_path",
    "no_cross_attention",
    "no_balanced_sampling",
)


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect CAD interface pair ablation results")
    parser.add_argument("--root", default="outputs/cad_interface_pair_ablation_v1")
    args = parser.parse_args()

    root = Path(args.root)
    rows: list[dict[str, Any]] = []
    full_accuracy: float | None = None
    full_auc: float | None = None

    raw_results: dict[str, dict[str, Any]] = {}
    for experiment in EXPERIMENT_ORDER:
        path = root / experiment / "final_metrics.json"
        if path.exists():
            raw_results[experiment] = read_json(path)

    if "full" in raw_results:
        full_accuracy = float(raw_results["full"]["test_selected"]["accuracy"])
        full_auc = float(raw_results["full"]["test_at_05"]["auc"])

    for experiment in EXPERIMENT_ORDER:
        result = raw_results.get(experiment)
        if result is None:
            continue
        selected = result["test_selected"]
        ranking = result["test_ranking"]
        accuracy = float(selected["accuracy"])
        auc = float(result["test_at_05"]["auc"])
        rows.append(
            {
                "experiment": experiment,
                "best_epoch": result["best_epoch"],
                "selected_threshold": result["selected_threshold"],
                "test_accuracy": accuracy,
                "accuracy_change_vs_full": "" if full_accuracy is None else accuracy - full_accuracy,
                "test_precision": selected["precision"],
                "test_recall": selected["recall"],
                "test_f1": selected["f1"],
                "test_auc": auc,
                "auc_change_vs_full": "" if full_auc is None else auc - full_auc,
                "assembly_hit_at_1": ranking["hit_at_1"],
                "assembly_hit_at_5": ranking["hit_at_5"],
                "positive_recall_at_5": ranking["positive_recall_at_5"],
                "mrr": ranking["mrr"],
            }
        )

    if not rows:
        raise FileNotFoundError(f"No final_metrics.json files found under {root}")

    output_path = root / "ablation_summary.csv"
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("ABLATION SUMMARY")
    print("=" * 120)
    for row in rows:
        print(
            f"{row['experiment']:<24} | Acc={float(row['test_accuracy']):.4f} | "
            f"F1={float(row['test_f1']):.4f} | AUC={float(row['test_auc']):.4f} | "
            f"Hit@1={float(row['assembly_hit_at_1']):.4f}"
        )
    print("=" * 120)
    print(f"CSV: {output_path}")


if __name__ == "__main__":
    main()
