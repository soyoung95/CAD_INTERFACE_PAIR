from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
BACKUP = ROOT / f"_legacy_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

LEGACY_ROOT_FILES = [
    "00_CHECK_ENVIRONMENT.bat", "00_OPEN_PROJECT_TERMINAL.bat",
    "01_COPY_REQUIRED_DATA_ONCE.bat", "01B_REPAIR_LOCAL_MANIFEST.bat",
    "02_BUILD_INTERFACE_FEATURES.bat", "03_TRAIN_FULL_MODEL.bat",
    "04_VERIFY_STANDALONE.bat", "05_AUDIT_GRAPH_SCHEMA.bat",
    "06_CHECK_MODEL_INPUT_FUSION.bat", "_activate_cad_env.bat",
    "MODEL_PIPELINE.md",
]


def move_to_backup(path: Path) -> None:
    if not path.exists():
        return
    BACKUP.mkdir(parents=True, exist_ok=True)
    target = BACKUP / path.name
    if target.exists():
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
    shutil.move(str(path), str(target))


def main() -> None:
    print("=" * 100)
    print("CAD_INTERFACE_PAIR CLEAN TREE MIGRATION")
    print("=" * 100)
    print(f"Project root : {ROOT}")

    old_config = ROOT / "config" / "project_paths.json"
    new_config = ROOT / "args" / "project_paths.json"
    if old_config.exists():
        new_config.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(old_config, new_config)
        print(f"Config copied: {old_config} -> {new_config}")

    old_pretrained = ROOT / "baseline_reference"
    new_pretrained = ROOT / "pretrained" / "pure_uvnet_gatv2"
    new_pretrained.mkdir(parents=True, exist_ok=True)
    if old_pretrained.exists():
        for item in old_pretrained.iterdir():
            target = new_pretrained / item.name
            if item.is_file() and not target.exists():
                shutil.copy2(item, target)
        print(f"Baseline copied: {old_pretrained} -> {new_pretrained}")

    # Update baseline path in the migrated config.
    if new_config.exists():
        with new_config.open("r", encoding="utf-8") as file:
            cfg = json.load(file)
        cfg["baseline_checkpoint"] = "pretrained/pure_uvnet_gatv2/best_model.pt"
        with new_config.open("w", encoding="utf-8") as file:
            json.dump(cfg, file, ensure_ascii=False, indent=2)

    for name in LEGACY_ROOT_FILES:
        move_to_backup(ROOT / name)
    move_to_backup(ROOT / "scripts")
    move_to_backup(ROOT / "config")
    move_to_backup(ROOT / "baseline_reference")

    print(f"Legacy backup: {BACKUP if BACKUP.exists() else 'No legacy files found'}")
    print("Data preserved : data/")
    print("Outputs preserved: outputs/")
    print("=" * 100)
    print("MIGRATION STATUS: OK")
    print("Next: python verify.py")
    print("=" * 100)


if __name__ == "__main__":
    main()
