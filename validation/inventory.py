"""Index an extracted upstream tree without importing or executing its files."""

import re, sys, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from translate import parse


def inspect(project):
    found = accepted = 0
    for path in sorted(project.rglob("*")):
        if path.suffix not in {".cu", ".cuh", ".cpp", ".h", ".py", ".hpp", ".cc"}:
            continue
        text = path.read_text(errors="replace")
        text = re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.S)
        for m in re.finditer(r"__global__\s+void\s+\w+\s*\([^()]*\)\s*\{", text):
            depth = 1
            end = m.end()
            while depth and end < len(text):
                depth += (text[end] == "{") - (text[end] == "}")
                end += 1
            if depth:
                continue
            found += 1
            try:
                parse(text[m.start() : end])
            except ValueError:
                continue
            accepted += 1
    return found, accepted


def inventory(root):
    cpp = {f.parent for f in root.glob("cpp/*/*/**/CMakeLists.txt")}
    projects = [p for p in cpp if not any(p in q.parents for q in cpp)]
    projects.extend(f.parent for f in root.glob("python/*/*/README.md"))
    for p in sorted(projects):
        n, k = inspect(p)
        yield dict(path=p.relative_to(root).as_posix(), detected=n, parsed=k)


if __name__ == "__main__":
    print(json.dumps(list(inventory(Path(sys.argv[1]))), indent=2))
