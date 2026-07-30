from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def to_binary(value):
    try:
        return 1 if float(value) >= 0.5 else 0
    except Exception:
        text = str(value).strip().lower()
        if text in {"1", "true", "positive", "pos", "joint"}:
            return 1
        if text in {"0", "false", "negative", "neg", "non-joint"}:
            return 0
    raise ValueError(f"Cannot convert to binary: {value!r}")


def find_col(fieldnames, candidates):
    lookup = {x.strip().lower(): x for x in fieldnames or []}
    for c in candidates:
        if c in lookup:
            return lookup[c]
    return None


def read_predictions(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        label_col = find_col(reader.fieldnames, ("label", "target", "y_true", "true_label", "y"))
        score_col = find_col(reader.fieldnames, ("score", "probability", "prob", "positive_score"))
        if label_col is None or score_col is None:
            raise ValueError(f"Required columns not found in {path}. columns={reader.fieldnames}")
        labels, scores = [], []
        for row in reader:
            labels.append(to_binary(row[label_col]))
            scores.append(float(row[score_col]))
    return labels, scores


def metric(labels, scores, threshold):
    tp = tn = fp = fn = 0
    for y, s in zip(labels, scores):
        p = 1 if s >= threshold else 0
        if y == 1 and p == 1:
            tp += 1
        elif y == 0 and p == 0:
            tn += 1
        elif y == 0 and p == 1:
            fp += 1
        else:
            fn += 1
    total = tp + tn + fp + fn
    div = lambda a, b: a / b if b else 0.0
    precision = div(tp, tp + fp)
    recall = div(tp, tp + fn)
    specificity = div(tn, tn + fp)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": threshold,
        "rows": total,
        "accuracy": div(tp + tn, total),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    out_dir = run_dir / "00_result_summary"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    summary = {}
    for split in ("train", "validation", "test"):
        path = run_dir / f"{split}_predictions.csv"
        if not path.exists():
            continue
        labels, scores = read_predictions(path)
        m = metric(labels, scores, args.threshold)
        m["split"] = split
        all_rows.append(m)
        summary[split] = m

    with (out_dir / "metrics_at_threshold_0_5.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fieldnames = ["split", "rows", "threshold", "accuracy", "precision", "recall", "specificity", "f1", "tp", "tn", "fp", "fn"]
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)

    if (run_dir / "final_metrics.json").exists():
        summary["final_metrics"] = json.loads((run_dir / "final_metrics.json").read_text(encoding="utf-8"))

    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    lines = ["# Retrain Result Summary", ""]
    if "test" in summary:
        t = summary["test"]
        lines += [
            "## Test metrics at threshold 0.5",
            "",
            f"- Rows: {t['rows']}",
            f"- Accuracy: {t['accuracy']*100:.4f}%",
            f"- Precision: {t['precision']*100:.4f}%",
            f"- Recall: {t['recall']*100:.4f}%",
            f"- Specificity: {t['specificity']*100:.4f}%",
            f"- F1-score: {t['f1']*100:.4f}%",
            f"- TP/TN/FP/FN: {t['tp']} / {t['tn']} / {t['fp']} / {t['fn']}",
        ]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
