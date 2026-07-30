#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import shutil
from datetime import datetime
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True)
    args = parser.parse_args()

    target = Path(args.target).resolve()
    if not target.is_file():
        raise FileNotFoundError(f"Target file not found: {target}")

    text = target.read_text(encoding="utf-8")
    backup = target.with_name(
        f"{target.stem}_backup_timefix_{datetime.now().strftime('%Y%m%d_%H%M%S')}{target.suffix}"
    )
    shutil.copy2(target, backup)

    if "import time\n" not in text:
        if "import warnings\n" in text:
            text = text.replace("import warnings\n", "import warnings\nimport time\n", 1)
        else:
            text = text.replace("import random\n", "import random\nimport time\n", 1)

    if "total_start_time = time.perf_counter()" not in text:
        marker = "    args = parser.parse_args()\n"
        if marker not in text:
            raise RuntimeError("Could not locate parser.parse_args().")
        text = text.replace(
            marker,
            marker + "    total_start_time = time.perf_counter()\n",
            1,
        )

    if "training_start_time = time.perf_counter()" not in text:
        marker = "    for epoch in range(1, args.epochs + 1):\n"
        if marker not in text:
            raise RuntimeError("Could not locate the epoch loop.")
        text = text.replace(
            marker,
            "    training_start_time = time.perf_counter()\n" + marker,
            1,
        )

    timing_block = (
        "    training_elapsed_seconds = time.perf_counter() - training_start_time\n"
        "    total_elapsed_seconds = time.perf_counter() - total_start_time\n"
        "    training_elapsed_time = time.strftime('%H:%M:%S', time.gmtime(training_elapsed_seconds))\n"
        "    total_elapsed_time = time.strftime('%H:%M:%S', time.gmtime(total_elapsed_seconds))\n"
    )

    # Remove any earlier incomplete duplicate timing assignments.
    text = re.sub(
        r"^\s*training_elapsed_seconds\s*=.*\n"
        r"^\s*total_elapsed_seconds\s*=.*\n"
        r"^\s*training_elapsed_time\s*=.*\n"
        r"^\s*total_elapsed_time\s*=.*\n",
        "",
        text,
        flags=re.MULTILINE,
    )

    print_match = re.search(
        r'^(?P<indent>\s*)print\(f"Training time\s*: \{training_elapsed_time\}"\)\s*$',
        text,
        flags=re.MULTILINE,
    )
    if not print_match:
        raise RuntimeError("Could not locate the Training time print line.")

    insert_at = print_match.start()
    text = text[:insert_at] + timing_block + text[insert_at:]

    # Save timing values into final_metrics.json before its write block.
    json_marker = '    with (output_dir / "final_metrics.json").open("w", encoding="utf-8") as f:\n'
    metrics_block = (
        '    final_metrics["training_elapsed_seconds"] = training_elapsed_seconds\n'
        '    final_metrics["total_elapsed_seconds"] = total_elapsed_seconds\n'
        '    final_metrics["training_elapsed_time"] = training_elapsed_time\n'
        '    final_metrics["total_elapsed_time"] = total_elapsed_time\n'
    )

    # Remove prior timing metric assignments to avoid duplicates.
    text = re.sub(
        r'^\s*final_metrics\["training_elapsed_seconds"\]\s*=.*\n'
        r'^\s*final_metrics\["total_elapsed_seconds"\]\s*=.*\n'
        r'^\s*final_metrics\["training_elapsed_time"\]\s*=.*\n'
        r'^\s*final_metrics\["total_elapsed_time"\]\s*=.*\n',
        "",
        text,
        flags=re.MULTILINE,
    )

    if json_marker in text:
        # Timing variables must be computed before writing final_metrics.json.
        current_timing_pos = text.find(timing_block)
        json_pos = text.find(json_marker)
        if current_timing_pos > json_pos:
            text = text.replace(timing_block, "", 1)
            text = text.replace(
                json_marker,
                timing_block + metrics_block + json_marker,
                1,
            )
        else:
            text = text.replace(
                json_marker,
                metrics_block + json_marker,
                1,
            )
    else:
        raise RuntimeError("Could not locate final_metrics.json write block.")

    target.write_text(text, encoding="utf-8")

    print("[OK] TIME FIX APPLIED")
    print(f"[OK] Target : {target}")
    print(f"[OK] Backup : {backup}")
    print("[OK] Training and total elapsed time will be printed and saved.")


if __name__ == "__main__":
    main()
