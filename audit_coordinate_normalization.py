from pathlib import Path
import re

ROOTS = [
    Path(r"D:\soyoung\CAD_INTERFACE_PAIR"),
    Path(r"D:\soyoung\cad_uvnet_pair"),
]

SKIP_DIRS = {
    ".git", "__pycache__", ".venv", "venv", "env",
    "outputs", "runs", "wandb", "logs"
}

KEYWORDS = [
    "normalize", "normalization", "norm",
    "min", "amin", "max", "amax",
    "bbox", "bound", "center", "scale",
    "translate", "offset", "shift",
    "grid", "face", "edge", "point", "coord", "xyz",
]

IMPORTANT_PATTERNS = [
    r"\.min\s*\(",
    r"np\.min\s*\(",
    r"torch\.min\s*\(",
    r"\.amin\s*\(",
    r"np\.amin\s*\(",
    r"torch\.amin\s*\(",
    r"\.max\s*\(",
    r"np\.max\s*\(",
    r"torch\.max\s*\(",
    r"\.amax\s*\(",
    r"center",
    r"scale",
    r"bbox",
    r"bound",
    r"/",
    r"-",
]

def should_skip(path: Path) -> bool:
    return any(part in SKIP_DIRS for part in path.parts)

def has_coordinate_context(text: str) -> bool:
    lower = text.lower()
    coord_words = ["coord", "xyz", "point", "points", "grid", "face_grid", "edge_grid", "uv"]
    norm_words = ["normalize", "normalization", "min", "max", "amin", "amax", "bbox", "center", "scale", "shift", "offset"]
    return any(w in lower for w in coord_words) and any(w in lower for w in norm_words)

def line_is_relevant(line: str) -> bool:
    lower = line.lower()
    if not any(k in lower for k in KEYWORDS):
        return False
    return any(re.search(p, line) for p in IMPORTANT_PATTERNS) or any(k in lower for k in KEYWORDS)

def print_context(py_file: Path, lines, hit_indices, context=5):
    printed_ranges = []
    for idx in hit_indices:
        start = max(0, idx - context)
        end = min(len(lines), idx + context + 1)

        if printed_ranges and start <= printed_ranges[-1][1]:
            printed_ranges[-1] = (printed_ranges[-1][0], max(printed_ranges[-1][1], end))
        else:
            printed_ranges.append((start, end))

    print("=" * 100)
    print(py_file)
    print("=" * 100)

    for start, end in printed_ranges:
        for i in range(start, end):
            mark = ">>" if i in hit_indices else "  "
            print(f"{mark} L{i+1:04d}: {lines[i].rstrip()}")
        print("-" * 100)

def main():
    found_files = 0

    for root in ROOTS:
        if not root.exists():
            continue

        for py_file in root.rglob("*.py"):
            if should_skip(py_file):
                continue

            try:
                text = py_file.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue

            if not has_coordinate_context(text):
                continue

            lines = text.splitlines()
            hit_indices = [
                i for i, line in enumerate(lines)
                if line_is_relevant(line)
            ]

            if hit_indices:
                found_files += 1
                print_context(py_file, lines, hit_indices)

    if found_files == 0:
        print("No relevant Python files found. Try expanding ROOTS or checking preprocessing scripts outside these folders.")

if __name__ == "__main__":
    main()