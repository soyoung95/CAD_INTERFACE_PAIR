from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


RUN_DIR = Path(
    r"D:\soyoung\cad_uvnet_pair\outputs\uvnet_gatv2_type_fusion_full_v2"
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def find_column(columns: list[str], candidates: list[str]) -> str | None:
    lower_map = {column.lower(): column for column in columns}

    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]

    return None


def to_float_list(rows: list[dict[str, str]], column: str) -> list[float]:
    values = []

    for row in rows:
        values.append(float(row[column]))

    return values


def read_final_information(path: Path) -> tuple[int | None, float | None]:
    if not path.exists():
        return None, None

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    best_epoch = data.get("best_epoch")
    elapsed_seconds = data.get("total_elapsed_seconds")

    return best_epoch, elapsed_seconds


history_path = RUN_DIR / "training_history.csv"
metrics_path = RUN_DIR / "final_metrics.json"

if not history_path.exists():
    raise FileNotFoundError(f"File not found: {history_path}")

rows = read_csv(history_path)

if not rows:
    raise RuntimeError("training_history.csv is empty.")

columns = list(rows[0].keys())

print("=" * 80)
print("TRAINING PROGRESS GRAPH")
print("=" * 80)
print("Available columns:")
for column in columns:
    print(f"  - {column}")

epoch_column = find_column(columns, ["epoch"])

if epoch_column is None:
    raise KeyError("Epoch column was not found.")

epochs = to_float_list(rows, epoch_column)

best_epoch, elapsed_seconds = read_final_information(metrics_path)

metric_candidates = [
    (
        "Train Accuracy",
        [
            "train_acc",
            "train_accuracy",
            "train_acc_05",
            "train_metrics_threshold_05_acc",
        ],
    ),
    (
        "Validation Accuracy",
        [
            "val_acc",
            "validation_acc",
            "val_accuracy",
            "validation_accuracy",
            "val_acc_05",
            "val_acc_selected",
        ],
    ),
    (
        "Validation F1",
        [
            "val_f1",
            "validation_f1",
            "val_f1_05",
            "val_f1_selected",
        ],
    ),
    (
        "Validation AUC",
        [
            "val_auc",
            "validation_auc",
            "val_auroc",
            "validation_auroc",
        ],
    ),
]

selected_metrics = []

for label, candidates in metric_candidates:
    column = find_column(columns, candidates)

    if column is not None:
        selected_metrics.append((label, column))

if not selected_metrics:
    raise KeyError(
        "No accuracy, F1, or AUC columns were found in training_history.csv."
    )

plt.figure(figsize=(10, 5.5))

for label, column in selected_metrics:
    values = to_float_list(rows, column)
    plt.plot(
        epochs,
        values,
        marker="o",
        markersize=3,
        linewidth=1.8,
        label=label,
    )

if best_epoch is not None:
    plt.axvline(
        float(best_epoch),
        linestyle="--",
        linewidth=1.3,
        label=f"Best Epoch ({best_epoch})",
    )

title = "Training Progress"

if elapsed_seconds is not None:
    total_seconds = int(round(float(elapsed_seconds)))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    title += f" | Total Time {hours}h {minutes}m {seconds}s"

plt.title(title)
plt.xlabel("Epoch")
plt.ylabel("Metric Value")
plt.ylim(0.0, 1.0)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

metric_output = RUN_DIR / "ppt_training_metrics.png"
plt.savefig(metric_output, dpi=300, bbox_inches="tight")
plt.close()

loss_candidates = [
    (
        "Train Loss",
        [
            "train_loss",
            "training_loss",
            "loss",
        ],
    ),
    (
        "Validation Loss",
        [
            "val_loss",
            "validation_loss",
        ],
    ),
]

selected_losses = []

for label, candidates in loss_candidates:
    column = find_column(columns, candidates)

    if column is not None:
        selected_losses.append((label, column))

if selected_losses:
    plt.figure(figsize=(10, 5.5))

    for label, column in selected_losses:
        values = to_float_list(rows, column)
        plt.plot(
            epochs,
            values,
            marker="o",
            markersize=3,
            linewidth=1.8,
            label=label,
        )

    if best_epoch is not None:
        plt.axvline(
            float(best_epoch),
            linestyle="--",
            linewidth=1.3,
            label=f"Best Epoch ({best_epoch})",
        )

    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    loss_output = RUN_DIR / "ppt_training_loss.png"
    plt.savefig(loss_output, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Loss graph   : {loss_output}")
else:
    print("Loss graph   : Loss columns were not found.")

print(f"Metric graph : {metric_output}")
print(f"Best epoch   : {best_epoch}")
print("=" * 80)