from pathlib import Path
import re

ROOTS = [
    Path(r"D:\soyoung\cad_uvnet_pair"),
    Path(r"D:\soyoung\CAD_INTERFACE_PAIR"),
]

SKIP_DIRS = {
    ".git", "__pycache__", ".venv", "venv", "env",
    "outputs", "runs", "wandb", "logs"
}

KEYWORDS = [
    "normalize", "normalization", "min", "max", "amin", "amax",
    "bbox", "bound", "center", "scale",
    "shift", "offset", "translate",
    "point", "points", "coord", "xyz",
    "face_grid", "edge_grid", "uv"
]

PATTERNS = [
    r"\.min\s*\(",
    r"\.max\s*\(",
    r"\.amin\s*\(",
    r"\.amax\s*\(",
    r"np\.min\s*\(",
    r"np\.max\s*\(",
    r"torch\.min\s*\(",
    r"torch\.max\s*\(",
    r"center",
    r"scale",
    r"bbox",
    r"normalize",
    r"points\s*[-=]",
    r"coords\s*[-=]",
]

def skip_file(path: Path) -> bool:
    return any(part in SKIP_DIRS for part in path.parts)

def is_relevant_line(line: str) -> bool:
    lower = line.lower()
    if not any(k in lower for k in KEYWORDS):
        return False
    return any(re.search(p, line, re.IGNORECASE) for p in PATTERNS)

def main():
    total_hits = 0

    for root in ROOTS:
        if not root.exists():
            continue

        for py_file in root.rglob("*.py"):
            if skip_file(py_file):
                continue

            try:
                lines = py_file.read_text(encoding="utf-8", errors="ignore").splitlines()
            except Exception:
                continue

            hit_lines = []
            for idx, line in enumerate(lines):
                if is_relevant_line(line):
                    hit_lines.append(idx)

            if not hit_lines:
                continue

            total_hits += len(hit_lines)

            print("=" * 100)
            print(py_file)
            print("=" * 100)

            printed = set()
            for idx in hit_lines:
                start = max(0, idx - 5)
                end = min(len(lines), idx + 6)

                for i in range(start, end):
                    if i in printed:
                        continue
                    printed.add(i)
                    mark = ">>" if i == idx else "  "
                    print(f"{mark} L{i+1:04d}: {lines[i]}")
                print("-" * 100)

    print()
    print("=" * 100)
    print(f"TOTAL HITS: {total_hits}")
    print("=" * 100)

if __name__ == "__main__":
    main()