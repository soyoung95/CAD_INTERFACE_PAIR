from __future__ import annotations

import shutil
from pathlib import Path


TARGET = Path(
    "gnn/train_uvnet_paper_pair_classifier_intrinsic_aux48.py"
)
BACKUP = Path(
    "gnn/train_uvnet_paper_pair_classifier_intrinsic_aux48_before_early_stopping.py"
)
MARKER = "PROFESSOR_AUX48_EARLY_STOPPING_V1"


def replace_once(
    source: str,
    old: str,
    new: str,
    description: str,
) -> str:
    count = source.count(old)

    if count != 1:
        raise RuntimeError(
            f"{description}: expected one match, found {count}"
        )

    return source.replace(old, new, 1)


def insert_after_write_csv(source: str) -> str:
    lines = source.splitlines()

    loop_index = next(
        (
            index
            for index, line in enumerate(lines)
            if line.strip()
            == "for epoch in range(1, args.epochs + 1):"
        ),
        None,
    )

    if loop_index is None:
        raise RuntimeError("Epoch loop was not found.")

    write_index = next(
        (
            index
            for index in range(loop_index + 1, len(lines))
            if lines[index].strip() == "write_csv("
        ),
        None,
    )

    if write_index is None:
        raise RuntimeError(
            "training_log.csv write_csv call was not found."
        )

    parenthesis_balance = 0
    end_index = None

    for index in range(write_index, len(lines)):
        parenthesis_balance += lines[index].count("(")
        parenthesis_balance -= lines[index].count(")")

        if parenthesis_balance == 0:
            end_index = index
            break

    if end_index is None:
        raise RuntimeError(
            "Could not determine the end of write_csv call."
        )

    early_stop_lines = [
        "",
        "        if (",
        "            args.patience > 0",
        "            and epochs_without_improvement >= args.patience",
        "        ):",
        "            early_stopped = True",
        "            print(",
        '                f"Early stopping at epoch {epoch}: "',
        '                f"{args.best_metric} did not improve for "',
        '                f"{args.patience} consecutive epochs."',
        "            )",
        "            break",
    ]

    lines[end_index + 1:end_index + 1] = early_stop_lines

    return "\n".join(lines) + "\n"


def main() -> None:
    if not TARGET.exists():
        raise FileNotFoundError(TARGET)

    source = TARGET.read_text(encoding="utf-8")

    if MARKER in source:
        raise RuntimeError(
            "Early stopping patch has already been applied."
        )

    shutil.copy2(TARGET, BACKUP)

    source = replace_once(
        source,
        '    parser.add_argument("--best_metric", choices=["auc", "f1", "acc"], default="auc")\n',
        (
            '    parser.add_argument("--best_metric", '
            'choices=["auc", "f1", "acc"], default="auc")\n'
            '    parser.add_argument("--patience", type=int, default=5)\n'
            '    parser.add_argument("--min_delta", type=float, default=0.0001)\n'
        ),
        "Add early stopping arguments",
    )

    source = replace_once(
        source,
        '    print(f"Max cross nodes     : {args.max_cross_nodes}")\n',
        (
            '    print(f"Max cross nodes     : {args.max_cross_nodes}")\n'
            '    print(f"Early stopping      : patience={args.patience}")\n'
            '    print(f"Minimum improvement : {args.min_delta}")\n'
        ),
        "Print early stopping configuration",
    )

    source = replace_once(
        source,
        '''    best_path = output_dir / "best_model.pt"

    if device.type == "cuda":
''',
        f'''    best_path = output_dir / "best_model.pt"
    epochs_without_improvement = 0
    epochs_completed = 0
    early_stopped = False

    # {MARKER}
    if device.type == "cuda":
''',
        "Initialize early stopping state",
    )

    old_improvement_block = '''        if current_value > best_value:
            best_value = current_value
            best_epoch = epoch
            torch.save({
                "model_state_dict": model.state_dict(),
                "config": config,
                "epoch": epoch,
                "best_metric": args.best_metric,
                "best_value": best_value,
            }, best_path)
'''

    new_improvement_block = '''        improved = (
            best_epoch < 0
            or current_value > best_value + args.min_delta
        )

        if improved:
            best_value = current_value
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "epoch": epoch,
                    "best_metric": args.best_metric,
                    "best_value": best_value,
                },
                best_path,
            )
        else:
            epochs_without_improvement += 1
'''

    source = replace_once(
        source,
        old_improvement_block,
        new_improvement_block,
        "Replace best-model update logic",
    )

    source = replace_once(
        source,
        '''        log_rows.append(row)

        print(
''',
        '''        log_rows.append(row)
        epochs_completed = epoch

        print(
''',
        "Record completed epoch",
    )

    source = replace_once(
        source,
        '''            f"val_auc={val_metrics['auc']:.4f} | best_epoch={best_epoch}"
''',
        '''            f"val_auc={val_metrics['auc']:.4f} | "
            f"best_epoch={best_epoch} | "
            f"no_improve={epochs_without_improvement}/{args.patience}"
''',
        "Add early stopping status to epoch output",
    )

    source = insert_after_write_csv(source)

    source = replace_once(
        source,
        '''        "training_elapsed_seconds": training_elapsed_seconds,
''',
        '''        "early_stopped": early_stopped,
        "epochs_completed": epochs_completed,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "training_elapsed_seconds": training_elapsed_seconds,
''',
        "Save early stopping results",
    )

    TARGET.write_text(source, encoding="utf-8")

    print("=" * 80)
    print("EARLY STOPPING PATCH DONE")
    print(f"Target : {TARGET}")
    print(f"Backup : {BACKUP}")
    print("Monitor: Validation best_metric")
    print("=" * 80)


if __name__ == "__main__":
    main()