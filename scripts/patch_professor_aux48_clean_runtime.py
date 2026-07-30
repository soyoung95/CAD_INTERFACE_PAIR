from __future__ import annotations

import re
import shutil
from pathlib import Path


TARGET = Path(
    "gnn/train_uvnet_paper_pair_classifier_intrinsic_aux48.py"
)
BACKUP = Path(
    "gnn/train_uvnet_paper_pair_classifier_intrinsic_aux48_before_runtime_patch.py"
)
MARKER = "PROFESSOR_AUX48_RUNTIME_CLEAN_PATCH_V1"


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


def insert_before_line(
    source: str,
    target_text: str,
    inserted_lines: list[str],
    description: str,
) -> str:
    lines = source.splitlines()
    matches = [
        index
        for index, line in enumerate(lines)
        if target_text in line
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"{description}: expected one line, found {len(matches)}"
        )

    index = matches[0]
    lines[index:index] = inserted_lines

    return "\n".join(lines) + "\n"


def main() -> None:
    if not TARGET.exists():
        raise FileNotFoundError(TARGET)

    source = TARGET.read_text(encoding="utf-8")

    if MARKER in source:
        raise RuntimeError(
            "Runtime cleanup patch has already been applied."
        )

    shutil.copy2(TARGET, BACKUP)

    if "import time\n" not in source:
        if "import math\n" not in source:
            raise RuntimeError("Could not find the math import.")

        source = source.replace(
            "import math\n",
            "import math\nimport time\nimport warnings\n",
            1,
        )

    warning_block = f'''
# {MARKER}
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message=r".*torch\\.load.*weights_only=False.*",
)
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message=r".*Torch was not compiled with flash attention.*",
)
'''

    if "from tqdm import tqdm\n" not in source:
        raise RuntimeError("Could not find the tqdm import.")

    source = source.replace(
        "from tqdm import tqdm\n",
        "from tqdm import tqdm\n" + warning_block,
        1,
    )

    source = source.replace(
        'torch.load(path, map_location="cpu")',
        'torch.load('
        'path, map_location="cpu", weights_only=False'
        ')',
    )
    source = source.replace(
        "torch.load(best_path, map_location=device)",
        "torch.load("
        "best_path, map_location=device, weights_only=False"
        ")",
    )

    old_alignment = '''        if max_pairs is not None:
            records = records[:max_pairs]

        print(
            f"Auxiliary alignment {pair_json.name}: "
            f"source={len(source_records)} "
            f"resolved={len(records)} "
            f"excluded={excluded_missing_auxiliary}"
        )
'''

    new_alignment = '''        aligned_count = len(records)

        if max_pairs is not None:
            records = records[:max_pairs]

        selected_count = len(records)

        print(
            f"Auxiliary alignment {pair_json.name}: "
            f"source={len(source_records)} "
            f"aligned={aligned_count} "
            f"selected={selected_count} "
            f"missing_aux={excluded_missing_auxiliary}"
        )
'''

    source = replace_once(
        source,
        old_alignment,
        new_alignment,
        "Update auxiliary alignment output",
    )

    source = re.sub(
        r"ncols=100\)",
        "ncols=100, leave=False)",
        source,
    )
    source = re.sub(
        r"(?m)^(\s*)ncols=100,\n(?!\s*leave=)",
        r"\1ncols=100,\n\1leave=False,\n",
        source,
    )

    helper_code = '''
def format_elapsed(seconds: float) -> str:
    total_seconds = max(int(round(seconds)), 0)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


'''

    if "def main() -> None:" not in source:
        raise RuntimeError("Could not find main().")

    source = source.replace(
        "def main() -> None:\n",
        helper_code + "def main() -> None:\n",
        1,
    )

    source = replace_once(
        source,
        '''    set_seed(args.seed)

    output_dir = Path(args.output_dir)
''',
        '''    set_seed(args.seed)
    total_start_time = time.perf_counter()

    output_dir = Path(args.output_dir)
''',
        "Add total runtime timer",
    )

    source = replace_once(
        source,
        '''    for epoch in range(1, args.epochs + 1):
''',
        '''    if device.type == "cuda":
        torch.cuda.synchronize()

    training_start_time = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
''',
        "Add training timer",
    )

    source = insert_before_line(
        source,
        "checkpoint = torch.load(best_path",
        [
            '    if device.type == "cuda":',
            "        torch.cuda.synchronize()",
            "",
            "    training_elapsed_seconds = (",
            "        time.perf_counter() - training_start_time",
            "    )",
            "",
        ],
        "Insert training elapsed time",
    )

    final_metrics_lines = source.splitlines()
    final_metrics_indices = [
        index
        for index, line in enumerate(final_metrics_lines)
        if line.strip() == "final_metrics = {"
    ]

    if len(final_metrics_indices) != 1:
        raise RuntimeError(
            "Could not uniquely find final_metrics dictionary."
        )

    final_metrics_index = final_metrics_indices[0]
    final_metrics_lines[final_metrics_index:final_metrics_index] = [
        '    if device.type == "cuda":',
        "        torch.cuda.synchronize()",
        "",
        "    total_elapsed_seconds = (",
        "        time.perf_counter() - total_start_time",
        "    )",
        "",
    ]

    final_metrics_index += 7
    final_metrics_lines[
        final_metrics_index + 1:final_metrics_index + 1
    ] = [
        '        "training_elapsed_seconds": '
        "training_elapsed_seconds,",
        '        "training_elapsed_hms": '
        "format_elapsed(training_elapsed_seconds),",
        '        "total_elapsed_seconds": '
        "total_elapsed_seconds,",
        '        "total_elapsed_hms": '
        "format_elapsed(total_elapsed_seconds),",
    ]

    source = "\n".join(final_metrics_lines) + "\n"

    source = insert_before_line(
        source,
        'print(f"Final metrics',
        [
            '    print(',
            '        f"Training elapsed                 : "',
            '        f"{format_elapsed(training_elapsed_seconds)}"',
            "    )",
            '    print(',
            '        f"Total elapsed                    : "',
            '        f"{format_elapsed(total_elapsed_seconds)}"',
            "    )",
        ],
        "Print elapsed times",
    )

    TARGET.write_text(source, encoding="utf-8")

    print("=" * 80)
    print("RUNTIME CLEANUP PATCH DONE")
    print(f"Target : {TARGET}")
    print(f"Backup : {BACKUP}")
    print("=" * 80)


if __name__ == "__main__":
    main()