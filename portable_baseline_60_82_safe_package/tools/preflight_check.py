from __future__ import annotations

import csv
from pathlib import Path


REQUIRED = [
    Path("code/gnn/train_uvnet_gatv2_type_fusion_full.py"),
    Path("data/pairs/train_pairs.json"),
    Path("data/pairs/validation_pairs.json"),
    Path("data/pairs/test_pairs.json"),
    Path("data/manifest/graph_manifest_relative.csv"),
    Path("outputs_reference/uvnet_gatv2_type_fusion_full_v2/final_metrics.json"),
    Path("outputs_reference/uvnet_gatv2_type_fusion_full_v2/validation_predictions.csv"),
    Path("outputs_reference/uvnet_gatv2_type_fusion_full_v2/test_predictions.csv"),
]

OPTIONAL_BUT_RECOMMENDED = [
    Path("outputs_reference/uvnet_gatv2_type_fusion_full_v2/best_model.pt"),
]


def main():
    rows = []
    ok = True
    for p in REQUIRED:
        exists = p.exists()
        rows.append((str(p), "required", exists))
        ok = ok and exists
    for p in OPTIONAL_BUT_RECOMMENDED:
        exists = p.exists()
        rows.append((str(p), "recommended", exists))

    graph_count = len(list(Path("data/graphs").glob("*.pt")))
    rows.append(("data/graphs/*.pt", "required", graph_count > 0))

    with Path("preflight_check.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "type", "exists"])
        writer.writerows(rows)

    print("graph .pt count:", graph_count)
    for row in rows:
        print(row[1], row[2], row[0])

    if not ok or graph_count == 0:
        raise SystemExit("Preflight failed. Check preflight_check.csv")


if __name__ == "__main__":
    main()
