"""Run from repository root. Only execute reviewed sources."""

import ctypes as ct
import math, random, sys, tempfile, json
from pathlib import Path
from array import array

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unlock import build, command, evaluate, compile_kernel


def vectors(op):
    rng = random.Random(337)
    for n in [1, 2, 3, 63, 64, 65, 257, 4099, 131071]:
        k = 2 if op == "add" else 1
        data = array("f", (rng.uniform(-8, 8) for _ in range(k * n)))
        expected = array("f", data)
        expected.extend(
            {
                "add": lambda i: data[i] + data[n + i],
                "square": lambda i: data[i] ** 2,
                "negative": lambda i: -data[i],
                "fused": lambda i: -(data[i] ** 2),
            }[op](i)
            for i in range(n)
        )
        expected.extend([math.nan] * 64)
        data.extend([math.nan] * (n + 64))
        yield list(map(str, (n, 64, k))), data.tobytes(), expected


def native(tmp, stem, suite, name):
    lib = tmp / (stem.name + ".so")
    command(
        [
            "g++",
            "-std=c++17",
            "-pthread",
            "-shared",
            "-fPIC",
            "-O3",
            stem.with_suffix(".cpp"),
            "-o",
            lib,
        ]
    )
    fn = getattr(ct.CDLL(str(lib)), name)
    fn.restype = None
    for args, raw, ref in suite:
        n, w, k = map(int, args)
        a = array("f", raw)
        fn(*[ct.c_void_p(a.buffer_info()[0] + i * n * 4) for i in range(k + 1)], n)
        if a[:-w] != ref[:-w] or not all(map(math.isnan, a[-w:])):
            raise ValueError((stem, n))


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    if set(sys.argv[1:]) - {"cpu", "cl", "vk"}:
        raise SystemExit("choose cpu, cl or vk")
    operations = json.loads((root / "operations.json").read_text())
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        engines = {
            t: build(tmp, t)
            for t in ["cl", "vk"]
            if len(sys.argv) == 1 or t in sys.argv[1:]
        }
        for entry, op in operations.items():
            stem = root / "CPU" / entry
            name = stem.name
            suite = list(vectors(op))
            if len(sys.argv) == 1 or "cpu" in sys.argv[1:]:
                native(tmp, stem, suite, name)
                print(entry, "C++ passed", flush=True)
            for t, exe in engines.items():
                path = (
                    root / ("OpenCL" if t == "cl" else "Vulkan") / entry
                ).with_suffix(".cl" if t == "cl" else ".comp")
                copy = tmp / path.name
                copy.write_bytes(path.read_bytes())
                print(
                    entry, t, *evaluate(exe, compile_kernel(copy, t), suite), flush=True
                )
    print(f"PASS — {len(operations)} kernel cases × 9 lengths × {len(engines)+int(len(sys.argv)==1 or 'cpu' in sys.argv[1:])} backends")
