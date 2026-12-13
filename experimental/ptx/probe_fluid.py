"""Inspect pinned fluidsGL projection PTX locally. No kernel execution or upload."""

import argparse
from collections import Counter
from pathlib import Path
import re, sys, tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experimental" / "fluids"))
from generate import FILES, FETCH, original
from ptx import lift
from unlock import command


def inspect(text):
    clean = re.sub(r"//[^\n]*|/\*.*?\*/", " ", text, flags=re.S)
    signature = clean.split("{", 1)[0]
    params = re.findall(r"\.param\s+\.(\w+)", signature)
    print("Header directives:", re.findall(r"(?m)^\s*(\.\w+)", signature))
    print("Parameters:", params)
    if len(params) not in (3, 4) or "f32" in params:
        print(
            "ABI blocker: expected one or two input pointers, one output pointer and u32 length."
        )
    if clean.count("{") > 1:
        print("Structure blocker: nested scopes or multiple bodies.")
    body = clean.split("{", 1)[1]
    print(
        "Coordinates:",
        sorted(set(re.findall(r"%(?:ctaid|tid|ntid|nctaid)\.[xyz]", body))),
    )
    ops = Counter(re.findall(r"(?m)^\s*(?:@!?%\w+\s+)?([a-z]\w*(?:\.\w+)*)\b", body))
    print("Instruction counts:", dict(sorted(ops.items())))
    if re.search(r"%(?:ctaid|tid|ntid)\.[yz]", body):
        print("Grid blocker: only x coordinates supported.")
    if any(".v2." in op for op in ops):
        print("Memory blocker: paired vector transfers unsupported.")
    if "rcp.rn.f32" in ops:
        print("Arithmetic blocker: rounded reciprocal unsupported.")
    try:
        lift(text)
    except ValueError as e:
        print("Frontend blocked:", e)
        return
    print("Parsed only. Numerical validation still required.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--fetch", action="store_true")
    g.add_argument("--samples", type=Path)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        root = args.samples or tmp
        if args.fetch:
            for file in FILES:
                dest = root / "cpp" / file
                dest.parent.mkdir(parents=True, exist_ok=True)
                print("Fetching", FETCH + file)
                with urlopen(FETCH + file, timeout=30) as r:
                    dest.write_bytes(r.read(1000000))
        notice, kernel = original(root)
        src = tmp / "projection.cu"
        src.write_text(notice + 'extern "C" ' + kernel)
        out = tmp / "projection.ptx"
        command(["nvcc", "-ptx", "-DcData=float2", "-arch=compute_80", src, "-o", out])
        inspect(out.read_text())
