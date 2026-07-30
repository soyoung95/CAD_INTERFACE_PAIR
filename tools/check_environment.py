from __future__ import annotations

import os
import sys


def main() -> None:
    missing: list[str] = []
    versions: dict[str, str] = {}

    try:
        import numpy

        versions["numpy"] = numpy.__version__
    except ImportError:
        missing.append("numpy")

    try:
        import tqdm

        versions["tqdm"] = tqdm.__version__
    except ImportError:
        missing.append("tqdm")

    try:
        import torch

        versions["torch"] = torch.__version__
        versions["cuda_build"] = str(torch.version.cuda)
        versions["cuda_available"] = str(torch.cuda.is_available())
        if torch.cuda.is_available():
            versions["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        missing.append("torch")

    try:
        import torch_geometric

        versions["torch_geometric"] = torch_geometric.__version__
    except ImportError:
        missing.append("torch_geometric")

    print("=" * 100)
    print("CAD_INTERFACE_PAIR ENVIRONMENT CHECK")
    print("=" * 100)
    print(f"Conda environment : {os.environ.get('CONDA_DEFAULT_ENV', 'direct environment Python')}")
    print(f"Python executable  : {sys.executable}")
    print(f"Python version     : {sys.version.split()[0]}")
    for name, value in versions.items():
        print(f"{name:18s}: {value}")

    if missing:
        print("-" * 100)
        print(f"Missing packages   : {', '.join(missing)}")
        print("Activate cad_uvnet_env instead of installing a second PyTorch environment.")
        print("=" * 100)
        raise SystemExit(1)

    print("-" * 100)
    print("ENVIRONMENT STATUS : OK")
    print("=" * 100)


if __name__ == "__main__":
    main()
