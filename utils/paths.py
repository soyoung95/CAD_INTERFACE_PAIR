from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


PATH_KEYS = {
    "train_pairs",
    "val_pairs",
    "test_pairs",
    "graph_manifest_csv",
    "baseline_checkpoint",
    "interface_feature_dir",
    "output_root",
}


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def project_root_from_config(config_path: Path) -> Path:
    config_path = config_path.resolve()
    return config_path.parent.parent


def normalize_path(raw_path: str | Path) -> Path:
    text = str(raw_path).replace("\\", os.sep).replace("/", os.sep)
    return Path(text)


def resolve_project_path(raw_path: str | Path, project_root: Path) -> Path:
    path = normalize_path(raw_path)
    if path.is_absolute():
        return path
    return (project_root / path).resolve()


def load_project_config(config_path: Path) -> tuple[dict[str, Any], Path]:
    config_path = config_path.resolve()
    project_root = project_root_from_config(config_path)
    config = load_json(config_path)
    resolved = dict(config)

    for key in PATH_KEYS:
        raw_value = str(config.get(key, "")).strip()
        if raw_value:
            resolved[key] = str(resolve_project_path(raw_value, project_root))
        else:
            resolved[key] = ""

    return resolved, project_root
