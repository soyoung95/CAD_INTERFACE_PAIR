from __future__ import annotations

import sys
from pathlib import Path

from geometry.interface_features import main


if __name__ == "__main__":
    default_config = Path(__file__).resolve().parent / "args" / "project_paths.json"
    if "--project_config" not in sys.argv:
        sys.argv.extend(["--project_config", str(default_config)])
    main()
