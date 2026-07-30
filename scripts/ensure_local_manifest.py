from __future__ import annotations

import argparse
from pathlib import Path

from manifest_integrity import ensure_manifest_ready


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate and automatically repair the local graph manifest."
    )
    parser.add_argument(
        "--project_config",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "config" / "project_paths.json",
    )
    args = parser.parse_args()
    ensure_manifest_ready(args.project_config, verbose=True)


if __name__ == "__main__":
    main()
