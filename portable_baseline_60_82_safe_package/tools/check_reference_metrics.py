from __future__ import annotations

import csv
import json
from pathlib import Path


REFERENCE_DIR = Path("outputs_reference/uvnet_gatv2_type_fusion_full_v2")
OUT_DIR = Path("outputs_reference/00_reference_check")
THRESHOLD = 0.5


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
        pred_col = find_col(reader.fieldnames, ("prediction", "pred", "y_pred", "binary_prediction"))
        if label_col is None or (score_col is None and pred_col is None):
            raise ValueError(f"Required columns not found in {path}. columns={reader.fieldnames}")
        labels, scores = [], []
        for row in reader:
            labels.append(to_binary(row[label_col]))
            if score_col:
                scores.append(float(row[score_col]))
            else:
                scores.append(float(to_binary(row[pred_col])))
    return labels, scores


def metrics(labels, scores, threshold=0.5):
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
        "rows": total,
        "threshold": threshold,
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


def auc_rank(labels, scores):
    pairs = sorted(zip(scores, labels), key=lambda x: x[0])
    n = len(pairs)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[k] = avg_rank
        i = j + 1
    n_pos = sum(label == 1 for _, label in pairs)
    n_neg = sum(label == 0 for _, label in pairs)
    if n_pos == 0 or n_neg == 0:
        return 0.0
    rank_sum_pos = sum(rank for rank, (_, label) in zip(ranks, pairs) if label == 1)
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    labels, scores = read_predictions(REFERENCE_DIR / "test_predictions.csv")
    result = metrics(labels, scores, THRESHOLD)
    result["auc"] = auc_rank(labels, scores)

    with (OUT_DIR / "reference_test_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    lines = [
        "# Reference 60.82 Check",
        "",
        f"- Rows: {result['rows']}",
        f"- Threshold: {result['threshold']}",
        f"- Accuracy: {result['accuracy'] * 100:.4f}%",
        f"- Precision: {result['precision'] * 100:.4f}%",
        f"- Recall: {result['recall'] * 100:.4f}%",
        f"- Specificity: {result['specificity'] * 100:.4f}%",
        f"- F1-score: {result['f1'] * 100:.4f}%",
        f"- AUC: {result['auc'] * 100:.4f}%",
        f"- TP/TN/FP/FN: {result['tp']} / {result['tn']} / {result['fp']} / {result['fn']}",
    ]
    (OUT_DIR / "reference_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
