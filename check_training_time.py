from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path


RUN_DIR = Path(
    r"D:\soyoung\cad_uvnet_pair\outputs\uvnet_gatv2_type_fusion_full_v2"
)


def format_seconds(seconds: float) -> str:
    total_seconds = int(round(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours}h {minutes}m {seconds}s"


def flatten_json(data, prefix=""):
    result = {}

    if isinstance(data, dict):
        for key, value in data.items():
            full_key = f"{prefix}.{key}" if prefix else key
            result.update(flatten_json(value, full_key))
    elif isinstance(data, list):
        for index, value in enumerate(data):
            full_key = f"{prefix}[{index}]"
            result.update(flatten_json(value, full_key))
    else:
        result[prefix] = data

    return result


def check_json_time(json_path: Path):
    if not json_path.exists():
        return None

    with json_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    flattened = flatten_json(data)

    exact_keys = [
        "training_time_seconds",
        "training_time_sec",
        "train_time_seconds",
        "train_time_sec",
        "elapsed_seconds",
        "elapsed_sec",
        "total_elapsed_seconds",
        "total_time_seconds",
        "duration_seconds",
    ]

    for full_key, value in flattened.items():
        key = full_key.lower().split(".")[-1]

        if key in exact_keys:
            try:
                return float(value), f"{json_path.name}: {full_key}"
            except (TypeError, ValueError):
                continue

    return None


def check_history_time(csv_path: Path):
    if not csv_path.exists():
        return None

    with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        return None

    columns = {column.lower(): column for column in rows[0].keys()}

    cumulative_columns = [
        "elapsed_seconds",
        "elapsed_sec",
        "total_elapsed_seconds",
        "total_elapsed_sec",
        "cumulative_time_sec",
    ]

    for name in cumulative_columns:
        if name in columns:
            column = columns[name]

            try:
                seconds = float(rows[-1][column])
                return seconds, f"{csv_path.name}: last {column}"
            except (TypeError, ValueError):
                pass

    epoch_columns = [
        "epoch_time_seconds",
        "epoch_time_sec",
        "epoch_seconds",
        "duration_seconds",
        "duration_sec",
        "time_sec",
    ]

    for name in epoch_columns:
        if name in columns:
            column = columns[name]
            values = []

            for row in rows:
                try:
                    values.append(float(row[column]))
                except (TypeError, ValueError):
                    pass

            if values:
                return sum(values), f"{csv_path.name}: sum {column}"

    return None


def approximate_from_file_times(run_dir: Path):
    final_files = [
        run_dir / "final_metrics.json",
        run_dir / "training_history.csv",
        run_dir / "best_model.pt",
    ]

    existing_files = [path for path in final_files if path.exists()]

    if not existing_files:
        return None

    start_timestamp = run_dir.stat().st_ctime
    end_timestamp = max(path.stat().st_mtime for path in existing_files)

    return max(0, end_timestamp - start_timestamp), start_timestamp, end_timestamp


result = None

for filename in ["final_metrics.json", "config.json", "run_config.json"]:
    result = check_json_time(RUN_DIR / filename)

    if result is not None:
        break

if result is None:
    result = check_history_time(RUN_DIR / "training_history.csv")

print("=" * 80)
print("TRAINING TIME CHECK")
print("=" * 80)
print(f"Run directory: {RUN_DIR}")

if result is not None:
    seconds, source = result

    print(f"Exact training time: {format_seconds(seconds)}")
    print(f"Seconds: {seconds:.2f}")
    print(f"Source: {source}")
else:
    print("Exact training time was not recorded in JSON or CSV files.")

    approximate = approximate_from_file_times(RUN_DIR)

    if approximate is not None:
        seconds, start_timestamp, end_timestamp = approximate

        print()
        print(f"Approximate elapsed time: {format_seconds(seconds)}")
        print(
            "Approximate start:",
            datetime.fromtimestamp(start_timestamp).strftime("%Y-%m-%d %H:%M:%S"),
        )
        print(
            "Approximate end  :",
            datetime.fromtimestamp(end_timestamp).strftime("%Y-%m-%d %H:%M:%S"),
        )
        print(
            "Warning: This estimate uses the folder creation time and result-file "
            "modification time, so it may include preprocessing or evaluation time."
        )

print("=" * 80)