#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count == 0:
        raise RuntimeError(f"Patch target not found: {label}")
    if count > 1:
        raise RuntimeError(f"Patch target is ambiguous ({count} matches): {label}")
    return text.replace(old, new, 1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Clean UV-Net training output and record test metrics for every epoch. "
            "Best-model selection remains validation-based to avoid test leakage."
        )
    )
    parser.add_argument("--target", required=True, help="Path to train_uvnet_paper_pair_classifier.py")
    args = parser.parse_args()

    target = Path(args.target).resolve()
    if not target.is_file():
        raise FileNotFoundError(f"Target file not found: {target}")

    original = target.read_text(encoding="utf-8")
    updated = original

    if "import warnings\n" not in updated:
        updated = replace_once(
            updated,
            "import random\n",
            "import random\nimport warnings\n",
            "warnings import",
        )

    warning_block = '''
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message=r".*torch\\.load.*weights_only=False.*",
)
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message=r".*flash attention.*",
)

'''
    if 'message=r".*flash attention.*"' not in updated:
        marker = "from tqdm import tqdm\n\n"
        updated = replace_once(
            updated,
            marker,
            marker + warning_block,
            "warning filters",
        )

    updated = updated.replace(
        'torch.load(path, map_location="cpu")',
        'torch.load(path, map_location="cpu", weights_only=False)',
    )
    updated = updated.replace(
        "torch.load(best_path, map_location=device)",
        "torch.load(best_path, map_location=device, weights_only=False)",
    )

    updated = updated.replace(
        'tqdm(loader, desc=desc, unit="batch", ncols=100)',
        'tqdm(loader, desc=desc, unit="batch", ncols=100, leave=False)',
    )
    updated = updated.replace(
        'tqdm(loader, desc="Training", unit="batch", ncols=100)',
        'tqdm(loader, desc="Training", unit="batch", ncols=100, leave=False)',
    )

    val_eval = (
        '        val_metrics, val_labels, val_scores, _ = evaluate('
        'model, val_loader, device, threshold=args.threshold, desc="Validation")\n'
    )
    if "test_metrics, _, _, _ = evaluate(" not in updated:
        updated = replace_once(
            updated,
            val_eval,
            val_eval
            + '        test_metrics, _, _, _ = evaluate('
              'model, test_loader, device, threshold=args.threshold, desc="Test")\n',
            "per-epoch test evaluation",
        )

    old_row = '''        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            **{f"val_{k}": v for k, v in val_metrics.items()},
            "best_epoch": best_epoch,
            "best_value": best_value,
        }
'''
    new_row = '''        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            **{f"val_{k}": v for k, v in val_metrics.items()},
            **{f"test_{k}": v for k, v in test_metrics.items()},
            "best_epoch": best_epoch,
            "best_value": best_value,
        }
'''
    if '**{f"test_{k}": v for k, v in test_metrics.items()}' not in updated:
        updated = replace_once(updated, old_row, new_row, "training log row")

    old_print = '''        print(
            f"Epoch {epoch:03d} | train_loss={train_loss:.6f} | "
            f"val_acc={val_metrics['acc']:.4f} | val_f1={val_metrics['f1']:.4f} | "
            f"val_auc={val_metrics['auc']:.4f} | best_epoch={best_epoch}"
        )
'''
    new_print = '''        print(
            f"Epoch {epoch:03d} | "
            f"loss={train_loss:.6f} | "
            f"val_acc={val_metrics['acc']:.4f} | "
            f"test_acc={test_metrics['acc']:.4f} | "
            f"best_epoch={best_epoch}"
        )
'''
    if 'test_acc={test_metrics' not in updated:
        updated = replace_once(updated, old_print, new_print, "compact epoch print")

    old_fields = '''                "val_acc", "val_precision", "val_recall", "val_specificity", "val_f1", "val_auc",
                "val_tp", "val_tn", "val_fp", "val_fn", "val_threshold",
                "best_epoch", "best_value",
'''
    new_fields = '''                "val_acc", "val_precision", "val_recall", "val_specificity", "val_f1", "val_auc",
                "val_tp", "val_tn", "val_fp", "val_fn", "val_threshold",
                "test_acc", "test_precision", "test_recall", "test_specificity", "test_f1", "test_auc",
                "test_tp", "test_tn", "test_fp", "test_fn", "test_threshold",
                "best_epoch", "best_value",
'''
    if '"test_acc", "test_precision"' not in updated:
        updated = replace_once(updated, old_fields, new_fields, "training CSV fields")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = target.with_name(f"{target.stem}_backup_before_clean_epoch_test_{timestamp}{target.suffix}")
    shutil.copy2(target, backup)
    target.write_text(updated, encoding="utf-8")

    print(f"[OK] Patched : {target}")
    print(f"[OK] Backup  : {backup}")
    print("[OK] Best model remains selected by validation metric.")
    print("[OK] training_log.csv will contain test metrics for every epoch.")
    print("[OK] final_metrics.json will still contain the final test metrics.")


if __name__ == "__main__":
    main()
