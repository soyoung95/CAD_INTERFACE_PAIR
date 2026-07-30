#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import shutil
from datetime import datetime
from pathlib import Path


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count == 0:
        raise RuntimeError(f"[FAIL] Target not found: {label}")
    if count > 1:
        raise RuntimeError(f"[FAIL] Ambiguous target ({count} matches): {label}")
    return text.replace(old, new, 1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Patch UV-Net trainer for clean output, epoch test metrics, and elapsed-time summary."
    )
    parser.add_argument("--target", required=True)
    args = parser.parse_args()

    target = Path(args.target).resolve()
    if not target.is_file():
        raise FileNotFoundError(f"Target not found: {target}")

    text = target.read_text(encoding="utf-8")

    # 1) Hide repetitive PyTorch warnings.
    if "import warnings\n" not in text:
        text = text.replace("import random\n", "import random\nimport warnings\n", 1)

    warning_block = (
        'warnings.filterwarnings("ignore", category=FutureWarning)\n'
        'warnings.filterwarnings(\n'
        '    "ignore",\n'
        '    category=UserWarning,\n'
        '    message=r".*flash attention.*",\n'
        ')\n\n'
    )
    if 'warnings.filterwarnings("ignore", category=FutureWarning)' not in text:
        text = replace_once(
            text,
            "from tqdm import tqdm\n\n",
            "from tqdm import tqdm\n\n" + warning_block,
            "warning filters",
        )

    text = text.replace(
        'torch.load(path, map_location="cpu")',
        'torch.load(path, map_location="cpu", weights_only=False)',
    )
    text = text.replace(
        "torch.load(best_path, map_location=device)",
        "torch.load(best_path, map_location=device, weights_only=False)",
    )

    # 2) Disable all progress bars in this script.
    tqdm_replacements = {
        'tqdm(ok_df.iterrows(), total=len(ok_df), desc="Indexing graphs", unit="graph", ncols=100)':
        'tqdm(ok_df.iterrows(), total=len(ok_df), desc="Indexing graphs", unit="graph", ncols=100, disable=True)',

        'tqdm(records, desc=f"Resolving {pair_json.name}", unit="pair", ncols=100)':
        'tqdm(records, desc=f"Resolving {pair_json.name}", unit="pair", ncols=100, disable=True)',

        'tqdm(loader, desc=desc, unit="batch", ncols=100)':
        'tqdm(loader, desc=desc, unit="batch", ncols=100, disable=True)',

        'tqdm(loader, desc="Training", unit="batch", ncols=100)':
        'tqdm(loader, desc="Training", unit="batch", ncols=100, disable=True)',
    }
    for old, new in tqdm_replacements.items():
        if new not in text:
            text = text.replace(old, new)

    # 3) Evaluate test accuracy every epoch for logging only.
    val_eval = (
        '        val_metrics, val_labels, val_scores, _ = evaluate('
        'model, val_loader, device, threshold=args.threshold, desc="Validation")\n'
    )
    test_eval = (
        '        test_metrics, _, _, _ = evaluate('
        'model, test_loader, device, threshold=args.threshold, desc="Test")\n'
    )
    if test_eval not in text:
        text = replace_once(
            text,
            val_eval,
            val_eval + test_eval,
            "per-epoch test evaluation",
        )

    old_row = (
        '        row = {\n'
        '            "epoch": epoch,\n'
        '            "train_loss": train_loss,\n'
        '            **{f"val_{k}": v for k, v in val_metrics.items()},\n'
        '            "best_epoch": best_epoch,\n'
        '            "best_value": best_value,\n'
        '        }\n'
    )
    new_row = (
        '        row = {\n'
        '            "epoch": epoch,\n'
        '            "train_loss": train_loss,\n'
        '            **{f"val_{k}": v for k, v in val_metrics.items()},\n'
        '            **{f"test_{k}": v for k, v in test_metrics.items()},\n'
        '            "best_epoch": best_epoch,\n'
        '            "best_value": best_value,\n'
        '        }\n'
    )
    if '**{f"test_{k}": v for k, v in test_metrics.items()}' not in text:
        text = replace_once(text, old_row, new_row, "epoch CSV row")

    old_print = (
        '        print(\n'
        '            f"Epoch {epoch:03d} | train_loss={train_loss:.6f} | "\n'
        '            f"val_acc={val_metrics[\'acc\']:.4f} | val_f1={val_metrics[\'f1\']:.4f} | "\n'
        '            f"val_auc={val_metrics[\'auc\']:.4f} | best_epoch={best_epoch}"\n'
        '        )\n'
    )
    new_print = (
        '        print(\n'
        '            f"Epoch {epoch:03d}/{args.epochs:03d} | "\n'
        '            f"loss={train_loss:.6f} | "\n'
        '            f"val_acc={val_metrics[\'acc\']:.4f} | "\n'
        '            f"test_acc={test_metrics[\'acc\']:.4f} | "\n'
        '            f"best={best_epoch:03d}"\n'
        '        )\n'
    )
    if "test_acc={test_metrics['acc']" not in text:
        text = replace_once(text, old_print, new_print, "compact epoch output")

    old_fields = (
        '                "val_acc", "val_precision", "val_recall", "val_specificity", "val_f1", "val_auc",\n'
        '                "val_tp", "val_tn", "val_fp", "val_fn", "val_threshold",\n'
        '                "best_epoch", "best_value",\n'
    )
    new_fields = (
        '                "val_acc", "val_precision", "val_recall", "val_specificity", "val_f1", "val_auc",\n'
        '                "val_tp", "val_tn", "val_fp", "val_fn", "val_threshold",\n'
        '                "test_acc", "test_precision", "test_recall", "test_specificity", "test_f1", "test_auc",\n'
        '                "test_tp", "test_tn", "test_fp", "test_fn", "test_threshold",\n'
        '                "best_epoch", "best_value",\n'
    )
    if '"test_acc", "test_precision"' not in text:
        text = replace_once(text, old_fields, new_fields, "training_log.csv fields")

    # Keep exactly one clean line per epoch.
    text = text.replace('        print(f"\\nEpoch {epoch}/{args.epochs}")\n', "")

    # 4) Replace the final output with a compact summary including elapsed time.
    final_start = text.find('    print("=" * 80)\n    print("TRAINING DONE")')
    final_end_marker = '    print("=" * 80)\n\n\nif __name__ == "__main__":'
    final_end = text.find(final_end_marker, final_start)

    if final_start == -1 or final_end == -1:
        raise RuntimeError("[FAIL] Final summary block not found.")

    final_summary = (
        '    print("=" * 100)\n'
        '    print(f"Best epoch              : {best_epoch}")\n'
        '    print(f"Selected threshold      : {best_threshold:.4f}")\n'
        '    print(f"Validation acc selected : {val_metrics_selected[\'acc\']:.4f}")\n'
        '    print(f"Validation auc          : {val_metrics_selected[\'auc\']:.4f}")\n'
        '    print(f"Test acc @0.5           : {test_metrics_05[\'acc\']:.4f}")\n'
        '    print(f"Test acc selected       : {test_metrics_selected[\'acc\']:.4f}")\n'
        '    print(f"Test f1 selected        : {test_metrics_selected[\'f1\']:.4f}")\n'
        '    print(f"Training time           : {training_elapsed_time}")\n'
        '    print(f"Total elapsed time      : {total_elapsed_time}")\n'
        '    print(f"Output dir              : {output_dir}")\n'
        '    print("=" * 100)\n'
    )

    text = text[:final_start] + final_summary + text[final_end + len('    print("=" * 80)\n'):]

    required = [
        "disable=True",
        "weights_only=False",
        "test_metrics, _, _, _ = evaluate(",
        '"test_acc", "test_precision"',
        "Training time",
        "Total elapsed time",
    ]
    missing = [token for token in required if token not in text]
    if missing:
        raise RuntimeError(f"[FAIL] Patch validation failed: {missing}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = target.with_name(f"{target.stem}_backup_clean_v3_{stamp}{target.suffix}")
    shutil.copy2(target, backup)
    target.write_text(text, encoding="utf-8")

    print("[OK] Patch applied")
    print(f"[OK] Target : {target}")
    print(f"[OK] Backup : {backup}")
    print("[OK] Warnings hidden")
    print("[OK] Progress bars hidden")
    print("[OK] Epoch test_acc saved to training_log.csv")
    print("[OK] Training time and total elapsed time added")
    print("[OK] best_model.pt remains validation-based")


if __name__ == "__main__":
    main()
