from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any


DEFAULT_SOURCE_ROOT = Path(r"D:\soyoung\cad_uvnet_pair")
DEFAULT_WORK_ROOT = Path(r"D:\soyoung\CAD_INTERFACE_PAIR")

CONFIG = {
    "package_name": "portable_baseline_60_82_safe_package",
    "source_root": str(DEFAULT_SOURCE_ROOT),
    "work_root": str(DEFAULT_WORK_ROOT),
    "train_script": str(DEFAULT_SOURCE_ROOT / "gnn" / "train_uvnet_gatv2_type_fusion_full.py"),
    "pair_files": {
        "train": str(DEFAULT_SOURCE_ROOT / "outputs" / "pair_index_same_assembly_only" / "train_pairs.json"),
        "validation": str(DEFAULT_SOURCE_ROOT / "outputs" / "pair_index_same_assembly_only" / "validation_pairs.json"),
        "test": str(DEFAULT_SOURCE_ROOT / "outputs" / "pair_index_same_assembly_only" / "test_pairs.json"),
    },
    "graph_manifest": str(DEFAULT_SOURCE_ROOT / "outputs" / "uvnet_paper_brep_graphs_rawcoord_full_manifest.csv"),
    "reference_output_dir": str(DEFAULT_SOURCE_ROOT / "outputs" / "uvnet_gatv2_type_fusion_full_v2"),
    "training_args": {
        "epochs": 30,
        "batch_size": 8,
        "lr": 0.0003,
        "weight_decay": 0.0001,
        "hidden_dim": 128,
        "num_layers": 3,
        "gat_heads": 4,
        "cross_heads": 4,
        "dropout": 0.1,
        "max_faces": 512,
        "max_edges": 10000,
        "graph_cache_size": 128,
        "num_workers": 0,
        "patience": 8,
        "threshold_metric": "acc",
        "balanced_sampling": True,
        "swap_probability": 0.0,
        "seed": 42,
    },
    "reference_metrics": {
        "threshold": 0.5,
        "test_rows": 3287,
        "accuracy": 0.6081533313,
        "precision": 0.6064593301,
        "recall": 0.6167883212,
        "specificity": 0.5995130858,
        "f1": 0.6115802171,
        "auc": 0.639564,
        "tp": 1014,
        "tn": 985,
        "fp": 658,
        "fn": 630,
    },
}

ASSEMBLY_KEYS = ("assembly_key", "assembly_id", "assembly", "group_id", "group")
BODY_A_KEYS = ("body_one", "body_a", "part_a", "body1", "part1", "source_body", "body_id_a")
BODY_B_KEYS = ("body_two", "body_b", "part_b", "body2", "part2", "target_body", "body_id_b")
LABEL_KEYS = ("label", "target", "y", "is_joint", "joint")
BODY_ID_COLS = ("body_id", "body", "body_uuid", "part_id", "part", "id", "shape_id")
GRAPH_PATH_COLS = ("graph_path", "path", "pt_path", "file_path", "graph_file", "processed_path")


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def copy_file(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def copy_tree_if_exists(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(
        src,
        dst,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git", ".ipynb_checkpoints"),
    )


def first_present(row: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in row and row[key] not in ("", None):
            return row[key]
    return None


def to_binary(value: Any) -> int | None:
    if isinstance(value, bool):
        return int(value)
    try:
        number = float(value)
        return 1 if number >= 0.5 else 0
    except Exception:
        pass
    text = str(value or "").strip().lower()
    if text in {"1", "true", "positive", "pos", "joint", "yes"}:
        return 1
    if text in {"0", "false", "negative", "neg", "non-joint", "no"}:
        return 0
    return None


def load_pair_records(path: Path) -> list[dict[str, Any]]:
    data = read_json(path)
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict):
        for key in ("pairs", "records", "items", "data", "samples"):
            if isinstance(data.get(key), list):
                return [x for x in data[key] if isinstance(x, dict)]
        values = list(data.values())
        if values and all(isinstance(v, dict) for v in values):
            return values
    raise ValueError(f"Cannot detect pair records: {path}")


def collect_required_bodies(pair_paths: dict[str, Path]) -> tuple[set[str], list[dict[str, Any]]]:
    bodies: set[str] = set()
    summary: list[dict[str, Any]] = []

    for split, path in pair_paths.items():
        records = load_pair_records(path)
        labels = []
        assemblies = set()
        split_bodies = set()
        pair_keys = set()
        reversed_count = 0
        duplicates = 0
        oriented = set()

        for row in records:
            assembly = str(first_present(row, ASSEMBLY_KEYS) or "").strip()
            a = str(first_present(row, BODY_A_KEYS) or "").strip()
            b = str(first_present(row, BODY_B_KEYS) or "").strip()
            label = to_binary(first_present(row, LABEL_KEYS))

            if label is not None:
                labels.append(label)
            if assembly:
                assemblies.add(assembly)
            if a:
                split_bodies.add(a)
                bodies.add(a)
            if b:
                split_bodies.add(b)
                bodies.add(b)
            if a and b:
                x, y = sorted([a, b])
                key = f"{assembly}|{x}|{y}"
                if key in pair_keys:
                    duplicates += 1
                pair_keys.add(key)
                if (assembly, b, a) in oriented:
                    reversed_count += 1
                oriented.add((assembly, a, b))

        summary.append({
            "split": split,
            "records": len(records),
            "positive": sum(x == 1 for x in labels),
            "negative": sum(x == 0 for x in labels),
            "assemblies": len(assemblies),
            "bodies": len(split_bodies),
            "unique_pairs": len(pair_keys),
            "duplicate_pairs": duplicates,
            "reversed_duplicates": reversed_count,
            "source": str(path),
        })

    return bodies, summary


def sniff_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        rows = list(reader)
    return fieldnames, rows


def find_col(fieldnames: list[str], candidates: tuple[str, ...]) -> str | None:
    lookup = {x.strip().lower(): x for x in fieldnames}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    return None


def resolve_graph_path(raw: str, manifest_path: Path, source_root: Path) -> Path:
    p = Path(str(raw).strip())
    if p.is_absolute():
        return p

    candidates = [
        manifest_path.parent / p,
        source_root / p,
        source_root / "outputs" / p,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def copy_graphs_and_manifest(
    manifest_path: Path,
    source_root: Path,
    package_dir: Path,
    required_bodies: set[str],
) -> dict[str, Any]:
    fieldnames, rows = sniff_csv(manifest_path)
    body_col = find_col(fieldnames, BODY_ID_COLS)
    path_col = find_col(fieldnames, GRAPH_PATH_COLS)

    if path_col is None:
        raise ValueError(f"Graph path column not found in manifest. columns={fieldnames}")

    status_col = find_col(fieldnames, ("status", "state"))
    copy_all = body_col is None or len(required_bodies) == 0

    graph_dst_dir = package_dir / "data" / "graphs"
    graph_dst_dir.mkdir(parents=True, exist_ok=True)

    copied_rows: list[dict[str, str]] = []
    missing_graphs: list[str] = []
    required_body_hits = 0

    for row in rows:
        if status_col:
            status = str(row.get(status_col, "")).strip().upper()
            if status not in {"", "OK", "SUCCESS", "TRUE", "1"}:
                continue

        body_id = str(row.get(body_col, "")).strip() if body_col else ""
        should_copy = copy_all or body_id in required_bodies

        if body_col and body_id in required_bodies:
            required_body_hits += 1

        if not should_copy:
            continue

        raw_path = str(row.get(path_col, "")).strip()
        if not raw_path:
            continue

        src_graph = resolve_graph_path(raw_path, manifest_path, source_root)

        if body_id:
            dst_name = f"{body_id}{src_graph.suffix or '.pt'}"
        else:
            dst_name = src_graph.name

        dst_graph = graph_dst_dir / dst_name

        if not src_graph.exists():
            missing_graphs.append(str(src_graph))
            continue

        if not dst_graph.exists() or dst_graph.stat().st_size != src_graph.stat().st_size:
            shutil.copy2(src_graph, dst_graph)

        new_row = dict(row)
        new_row[path_col] = str(Path("data") / "graphs" / dst_graph.name).replace("\\", "/")
        copied_rows.append(new_row)

    manifest_out = package_dir / "data" / "manifest" / "graph_manifest_relative.csv"
    manifest_out.parent.mkdir(parents=True, exist_ok=True)

    with manifest_out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(copied_rows)

    return {
        "body_column": body_col,
        "graph_path_column": path_col,
        "copy_policy": "required_bodies_only" if not copy_all else "all_manifest_graphs",
        "required_bodies": len(required_bodies),
        "required_body_hits_in_manifest": required_body_hits,
        "manifest_rows_copied": len(copied_rows),
        "graph_files_copied": len(list(graph_dst_dir.glob("*.pt"))),
        "missing_graph_count": len(missing_graphs),
        "missing_graph_examples": missing_graphs[:20],
        "relative_manifest": str(manifest_out),
    }


def copy_reference_outputs(reference_dir: Path, package_dir: Path) -> dict[str, Any]:
    dst = package_dir / "outputs_reference" / "uvnet_gatv2_type_fusion_full_v2"
    dst.mkdir(parents=True, exist_ok=True)

    essential = [
        "best_model.pt",
        "final_metrics.json",
        "validation_predictions.csv",
        "test_predictions.csv",
        "train_predictions.csv",
        "training_history.csv",
        "history.csv",
        "args.json",
        "config.json",
    ]

    copied = []
    missing = []

    for name in essential:
        src = reference_dir / name
        if src.exists():
            copy_file(src, dst / name)
            copied.append(name)
        else:
            missing.append(name)

    if reference_dir.exists():
        for src in reference_dir.iterdir():
            if not src.is_file() or src.name in copied:
                continue
            if src.suffix.lower() in {".json", ".csv", ".txt", ".log", ".png", ".jpg"}:
                try:
                    if src.stat().st_size <= 50 * 1024 * 1024:
                        copy_file(src, dst / src.name)
                        copied.append(src.name)
                except OSError:
                    pass

    return {
        "source": str(reference_dir),
        "destination": str(dst),
        "copied": sorted(set(copied)),
        "missing_essential": missing,
    }


def create_runtime_files(package_dir: Path, train_script_name: str) -> None:
    tools = package_dir / "tools"
    tools.mkdir(parents=True, exist_ok=True)

    check_reference_py = '''from __future__ import annotations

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
    (OUT_DIR / "reference_check.md").write_text("\\n".join(lines) + "\\n", encoding="utf-8")
    print("\\n".join(lines))


if __name__ == "__main__":
    main()
'''

    summarize_run_py = '''from __future__ import annotations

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
    (out_dir / "summary.md").write_text("\\n".join(lines) + "\\n", encoding="utf-8")
    print("\\n".join(lines))


if __name__ == "__main__":
    main()
'''

    preflight_py = '''from __future__ import annotations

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
'''

    write_text(tools / "check_reference_metrics.py", check_reference_py)
    write_text(tools / "summarize_run.py", summarize_run_py)
    write_text(tools / "preflight_check.py", preflight_py)

    run_reference = '''@echo off
setlocal
cd /d "%~dp0"
call conda activate cad_interface_pair_env
python tools\\preflight_check.py
python tools\\check_reference_metrics.py
endlocal
pause
'''

    run_train = f'''@echo off
setlocal
cd /d "%~dp0"

REM Activate environment. If this fails, activate cad_interface_pair_env manually.
call conda activate cad_interface_pair_env

python tools\\preflight_check.py

set OUTDIR=outputs\\uvnet_gatv2_type_fusion_full_v2_retrain

python code\\gnn\\{train_script_name} ^
  --train_pairs data\\pairs\\train_pairs.json ^
  --val_pairs data\\pairs\\validation_pairs.json ^
  --test_pairs data\\pairs\\test_pairs.json ^
  --graph_manifest_csv data\\manifest\\graph_manifest_relative.csv ^
  --output_dir %OUTDIR% ^
  --epochs 30 ^
  --batch_size 8 ^
  --lr 0.0003 ^
  --weight_decay 0.0001 ^
  --hidden_dim 128 ^
  --num_layers 3 ^
  --gat_heads 4 ^
  --cross_heads 4 ^
  --dropout 0.1 ^
  --max_faces 512 ^
  --max_edges 10000 ^
  --graph_cache_size 128 ^
  --num_workers 0 ^
  --patience 8 ^
  --threshold_metric acc ^
  --balanced_sampling ^
  --swap_probability 0.0 ^
  --seed 42

python tools\\summarize_run.py --run_dir %OUTDIR% --threshold 0.5

endlocal
pause
'''
    write_text(package_dir / "run_reference_check.bat", run_reference)
    write_text(package_dir / "run_retrain_all.bat", run_train)
    write_text(package_dir / "run_all.bat", run_train)

    env_txt = '''Reference environment used in thesis

Python: 3.10.20
PyTorch: 2.4.0+cu121
PyTorch Geometric: 2.6.1
CUDA: 12.1
OS: Windows

Recommended:
Use the original cad_interface_pair_env if available.
If a new environment is needed, install PyTorch/PyG versions matching CUDA 12.1.
'''
    write_text(package_dir / "ENVIRONMENT_REFERENCE.txt", env_txt)


def create_readme(package_dir: Path) -> None:
    readme = '''# portable_baseline_60_82_safe_package

이 패키지는 기준 모델 `uvnet_gatv2_type_fusion_full_v2`를 보존하기 위한 안전 패키지입니다.

## 포함 목적

이 패키지는 두 가지를 모두 보존합니다.

1. 기존 60.82% 결과 검산
2. 동일 입력 데이터로 기준 모델 재학습

## 주요 구성

```text
code/
  gnn/
    train_uvnet_gatv2_type_fusion_full.py
data/
  pairs/
    train_pairs.json
    validation_pairs.json
    test_pairs.json
  manifest/
    graph_manifest_relative.csv
  graphs/
    *.pt
outputs_reference/
  uvnet_gatv2_type_fusion_full_v2/
    best_model.pt
    final_metrics.json
    validation_predictions.csv
    test_predictions.csv
tools/
  preflight_check.py
  check_reference_metrics.py
  summarize_run.py
run_reference_check.bat
run_retrain_all.bat
run_all.bat
ENVIRONMENT_REFERENCE.txt
```

## 먼저 해야 하는 검사

압축을 푼 뒤 다음을 실행합니다.

```bat
run_reference_check.bat
```

이 파일은 학습하지 않고 기존 `test_predictions.csv`를 이용해 60.82% 결과를 다시 계산합니다.

기대 결과:

```text
Accuracy 약 60.82%
Precision 약 60.65%
Recall 약 61.68%
F1-score 약 61.16%
TP/TN/FP/FN = 1014 / 985 / 658 / 630
```

## 재학습 실행

```bat
run_retrain_all.bat
```

또는

```bat
run_all.bat
```

실행 내용:

1. 필수 파일 확인
2. Train/Validation/Test pair JSON 로드
3. graph_manifest_relative.csv 로드
4. graph .pt 파일 로드
5. 기준 모델 학습
6. Validation 기준 threshold 선택
7. Test 예측 결과 저장
8. threshold 0.5 기준 요약 생성

## 결과 위치

재학습 결과:

```text
outputs/uvnet_gatv2_type_fusion_full_v2_retrain
```

요약:

```text
outputs/uvnet_gatv2_type_fusion_full_v2_retrain/00_result_summary/summary.md
outputs/uvnet_gatv2_type_fusion_full_v2_retrain/00_result_summary/summary.json
outputs/uvnet_gatv2_type_fusion_full_v2_retrain/00_result_summary/metrics_at_threshold_0_5.csv
```

## 주의

재학습 결과는 GPU, CUDA, PyTorch, AMP, sampler, random seed의 영향으로 기존 60.82%와 소수점 단위 또는 그 이상 차이가 날 수 있습니다.

정확한 60.82% 결과 보존은 `outputs_reference`의 `test_predictions.csv`, `validation_predictions.csv`, `final_metrics.json`, `best_model.pt`로 수행합니다.

따라서 원본 프로젝트 폴더를 삭제하기 전에는 반드시 다음 두 가지가 성공해야 합니다.

```bat
run_reference_check.bat
run_retrain_all.bat
```

## 논문 기록용 기준 문장

기준 모델은 동일 어셈블리 기반 부품쌍 데이터와 B-Rep 그래프 입력을 사용하여 학습하였다. 검증 데이터의 정확도를 기준으로 임계값을 탐색한 결과 0.499와 0.500에서 최고 정확도가 나타났으며, 최종 임계값은 0.500으로 설정하였다. 해당 임계값을 시험 데이터에 적용한 결과 정확도 60.82%, 정밀도 60.65%, 재현율 61.68%, F1-score 61.16%를 얻었다.
'''
    write_text(package_dir / "README_SAFE_PACKAGE.md", readme)


def zip_dir(source_dir: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
        for path in source_dir.rglob("*"):
            zf.write(path, path.relative_to(source_dir.parent))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_root", default=CONFIG["source_root"])
    parser.add_argument("--work_root", default=CONFIG["work_root"])
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--copy_all_graphs", action="store_true", help="Copy all OK graph files in manifest instead of only required bodies.")
    args = parser.parse_args()

    source_root = Path(args.source_root)
    work_root = Path(args.work_root)
    package_dir = work_root / CONFIG["package_name"]
    zip_path = work_root / f"{CONFIG['package_name']}.zip"

    if package_dir.exists():
        if not args.overwrite:
            raise SystemExit(f"Package already exists: {package_dir}\nUse --overwrite to replace.")
        shutil.rmtree(package_dir)

    package_dir.mkdir(parents=True, exist_ok=True)

    train_script = Path(CONFIG["train_script"])
    pair_paths = {k: Path(v) for k, v in CONFIG["pair_files"].items()}
    manifest = Path(CONFIG["graph_manifest"])
    reference_dir = Path(CONFIG["reference_output_dir"])

    copy_tree_if_exists(source_root / "gnn", package_dir / "code" / "gnn")
    if not (package_dir / "code" / "gnn" / train_script.name).exists():
        copy_file(train_script, package_dir / "code" / "gnn" / train_script.name)

    for dirname in ("scripts", "utils", "models"):
        copy_tree_if_exists(source_root / dirname, package_dir / "code" / dirname)

    pair_dst_dir = package_dir / "data" / "pairs"
    for split, src in pair_paths.items():
        copy_file(src, pair_dst_dir / f"{split}_pairs.json")

    required_bodies, pair_summary = collect_required_bodies(pair_paths)
    write_json(package_dir / "package_metadata" / "pair_summary.json", pair_summary)

    graph_summary = copy_graphs_and_manifest(
        manifest_path=manifest,
        source_root=source_root,
        package_dir=package_dir,
        required_bodies=required_bodies,
    )
    write_json(package_dir / "package_metadata" / "graph_copy_summary.json", graph_summary)

    if graph_summary["missing_graph_count"] > 0:
        raise SystemExit("Some graph files are missing. Check package_metadata/graph_copy_summary.json")

    ref_summary = copy_reference_outputs(reference_dir, package_dir)
    write_json(package_dir / "package_metadata" / "reference_output_summary.json", ref_summary)

    package_config = dict(CONFIG)
    package_config["created_at"] = dt.datetime.now().isoformat(timespec="seconds")
    package_config["portable_paths"] = {
        "train_script": "code/gnn/train_uvnet_gatv2_type_fusion_full.py",
        "train_pairs": "data/pairs/train_pairs.json",
        "validation_pairs": "data/pairs/validation_pairs.json",
        "test_pairs": "data/pairs/test_pairs.json",
        "graph_manifest": "data/manifest/graph_manifest_relative.csv",
        "reference_output_dir": "outputs_reference/uvnet_gatv2_type_fusion_full_v2",
    }
    write_json(package_dir / "package_metadata" / "package_config.json", package_config)

    create_runtime_files(package_dir, train_script.name)
    create_readme(package_dir)
    zip_dir(package_dir, zip_path)

    print("=" * 100)
    print("SAFE PACKAGE CREATED")
    print("=" * 100)
    print("Package folder:", package_dir)
    print("ZIP:", zip_path)
    print("Pair summary:", package_dir / "package_metadata" / "pair_summary.json")
    print("Graph summary:", package_dir / "package_metadata" / "graph_copy_summary.json")
    print("Reference summary:", package_dir / "package_metadata" / "reference_output_summary.json")
    print()
    print("Before deleting original files, extract the ZIP elsewhere and run:")
    print("1) run_reference_check.bat")
    print("2) run_retrain_all.bat")


if __name__ == "__main__":
    main()
