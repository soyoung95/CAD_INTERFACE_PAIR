#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import shutil
from datetime import datetime
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Remove per-epoch test evaluation from the UV-Net trainer while keeping final test evaluation."
    )
    parser.add_argument("--target", required=True)
    args = parser.parse_args()

    target = Path(args.target).resolve()
    if not target.is_file():
        raise FileNotFoundError(f"Target file not found: {target}")

    text = target.read_text(encoding="utf-8")

    backup = target.with_name(
        f"{target.stem}_backup_remove_epoch_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}{target.suffix}"
    )
    shutil.copy2(target, backup)

    changes = []

    pattern_eval = re.compile(
        r'^\s{8}test_metrics,\s*_,\s*_,\s*_\s*=\s*evaluate\('
        r'model,\s*test_loader,\s*device,\s*threshold=args\.threshold,\s*desc="Test"\)\s*\n',
        re.MULTILINE,
    )
    text, count = pattern_eval.subn("", text, count=1)
    if count != 1:
        raise RuntimeError("Per-epoch test evaluation line was not found.")
    changes.append("Removed per-epoch test evaluation")

    pattern_row = re.compile(
        r'^\s{12}\*\*\{f"test_\{k\}": v for k, v in test_metrics\.items\(\)\},\s*\n',
        re.MULTILINE,
    )
    text, count = pattern_row.subn("", text, count=1)
    if count != 1:
        raise RuntimeError("Per-epoch test metrics row was not found.")
    changes.append("Removed per-epoch test metrics from CSV rows")

    pattern_fields = re.compile(
        r'^\s{16}"test_acc",\s*"test_precision",\s*"test_recall",\s*"test_specificity",\s*"test_f1",\s*"test_auc",\s*\n'
        r'^\s{16}"test_tp",\s*"test_tn",\s*"test_fp",\s*"test_fn",\s*"test_threshold",\s*\n',
        re.MULTILINE,
    )
    text, count = pattern_fields.subn("", text, count=1)
    if count != 1:
        raise RuntimeError("Test CSV field list was not found.")
    changes.append("Removed test columns from training_log.csv")

    pattern_print = re.compile(
        r'^\s{8}print\(\s*\n'
        r'^\s{12}f"Epoch \{epoch:03d\}/\{args\.epochs:03d\} \| "\s*\n'
        r'^\s{12}f"loss=\{train_loss:\.6f\} \| "\s*\n'
        r'^\s{12}f"val_acc=\{val_metrics\[\'acc\'\]:\.4f\} \| "\s*\n'
        r'^\s{12}f"test_acc=\{test_metrics\[\'acc\'\]:\.4f\} \| "\s*\n'
        r'^\s{12}f"best=\{best_epoch:03d\}"\s*\n'
        r'^\s{8}\)\s*\n',
        re.MULTILINE,
    )
    replacement_print = (
        '        print(\n'
        '            f"Epoch {epoch:03d}/{args.epochs:03d} | "\n'
        '            f"loss={train_loss:.6f} | "\n'
        '            f"val_acc={val_metrics[\'acc\']:.4f} | "\n'
        '            f"val_f1={val_metrics[\'f1\']:.4f} | "\n'
        '            f"val_auc={val_metrics[\'auc\']:.4f} | "\n'
        '            f"best={best_epoch:03d}"\n'
        '        )\n'
    )
    text, count = pattern_print.subn(replacement_print, text, count=1)
    if count != 1:
        raise RuntimeError("Epoch print block containing test_acc was not found.")
    changes.append("Replaced epoch output with validation-only metrics")

    required_final_tokens = [
        "test_metrics_05",
        "test_metrics_selected",
        'desc="Final test @0.5"',
        'desc="Final test @selected"',
    ]
    missing = [token for token in required_final_tokens if token not in text]
    if missing:
        raise RuntimeError(f"Final test evaluation appears damaged. Missing: {missing}")

    target.write_text(text, encoding="utf-8")

    print("[OK] PER-EPOCH TEST REMOVED")
    print(f"[OK] Target : {target}")
    print(f"[OK] Backup : {backup}")
    for change in changes:
        print(f"[OK] {change}")
    print("[OK] Final test evaluation remains unchanged.")


if __name__ == "__main__":
    main()
