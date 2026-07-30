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
        f"{target.stem}_backup_progress_{datetime.now().strftime('%Y%m%d_%H%M%S')}{target.suffix}"
    )
    shutil.copy2(target, backup)

    # Remove any globally disabled tqdm wrapper.
    quiet_block = re.compile(
        r"from tqdm import tqdm as _tqdm\s*\n+"
        r"def quiet_tqdm\(\*args, \*\*kwargs\):\s*\n"
        r"\s*kwargs\['disable'\] = True\s*\n"
        r"\s*return _tqdm\(\*args, \*\*kwargs\)\s*\n+"
        r"tqdm = quiet_tqdm\s*\n*",
        re.MULTILINE,
    )

    clean_block = (
        "from tqdm import tqdm as _tqdm\n\n"
        "def clean_tqdm(*args, **kwargs):\n"
        "    kwargs.setdefault('dynamic_ncols', True)\n"
        "    kwargs.setdefault('leave', False)\n"
        "    return _tqdm(*args, **kwargs)\n\n"
        "tqdm = clean_tqdm\n\n"
    )

    if quiet_block.search(text):
        text = quiet_block.sub(clean_block, text, count=1)
    elif "from tqdm import tqdm\n" in text:
        text = text.replace("from tqdm import tqdm\n", clean_block, 1)
    elif "def clean_tqdm(" not in text:
        raise RuntimeError("Could not locate tqdm import or wrapper.")

    # Remove explicit disable=True added by earlier patches.
    text = re.sub(r",\s*disable=True", "", text)
    text = re.sub(r"disable=True,\s*", "", text)

    # Keep warning filters if they already exist.
    target.write_text(text, encoding="utf-8")

    print("[OK] PROGRESS BAR RESTORED")
    print(f"[OK] Target : {target}")
    print(f"[OK] Backup : {backup}")
    print("[OK] Progress bars are visible during execution.")
    print("[OK] Completed bars are cleared to keep the console clean.")
    print("[OK] Warning suppression remains enabled.")


if __name__ == "__main__":
    main()
