"""Original workgroup experiments independent of the NVIDIA sample ports."""

import math, sys, tempfile, random
from pathlib import Path
from array import array

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unlock import build, compile_kernel, command


from translate import lower


def shader(kind, backend):
    source = Path(__file__).with_name("cuda") / (kind + ".cu")
    return lower(source.read_text(), backend, 64, workgroup=True)


devices = set()


def run(exe, path, x, expected, k=1):
    n = len(x) // k
    buf = array("f", x + [math.nan] * (n + 64))
    raw, device = command([exe, path, str(n), "64", str(k)], buf.tobytes())
    if device and path not in devices:
        print(path.stem, device, flush=True)
        devices.add(path)
    result = array("f", raw)
    offset = len(x)
    if (
        len(result) != len(buf)
        or result[:offset] != buf[:offset]
        or list(result[offset : offset + len(expected)]) != expected
        or not all(map(math.isnan, result[offset + len(expected) :]))
    ):
        raise ValueError(f"output mismatch or damaged guard at n={n}")
    return list(result[offset : offset + len(expected)])


def scan(exe, path, offset, x):
    from itertools import accumulate

    local = []
    for j in range(0, len(x), 64):
        local.extend(accumulate(x[j : j + 64]))
    partial = run(exe, path, x, local)
    if len(x) <= 64:
        return partial
    # Derive block totals from verified device output, including a short tail.
    sums = [partial[min(j + 64, len(x)) - 1] for j in range(0, len(x), 64)]
    prefixes = scan(exe, path, offset, sums)
    offsets = [0] + prefixes[:-1] + [0] * (len(x) - len(prefixes))
    return run(exe, offset, partial + offsets, list(accumulate(x)), 2)


def test(exe, path, kind, offset=None):
    rng = random.Random(91)
    if kind in ("scan", "bitonic"):
        for n in [1, 2, 63, 64, 65, 257, 4097]:
            x = [rng.randrange(-8, 9) for _ in range(n)]
            if kind == "scan":
                scan(exe, path, offset, x)
            else:
                ref = [v for j in range(0, n, 64) for v in sorted(x[j : j + 64])]
                run(exe, path, x, ref)
    elif kind == "reduction":
        for n in [1, 2, 63, 64, 65, 257, 4097]:
            x = [rng.randrange(-8, 9) for _ in range(n)]
            ref = sum(x)
            while True:
                x = run(
                    exe, path, x, [sum(x[j : j + 64]) for j in range(0, len(x), 64)]
                )
                if len(x) == 1:
                    break
            if x[0] != ref:
                raise ValueError("wrong sum")
    else:
        for n in [1, 7, 8, 9, 16, 23, 33]:
            s = (n + 7) // 8 * 8

            def matrix():
                return [
                    rng.randrange(-4, 5) if max(i, j) < n else 0
                    for i in range(s)
                    for j in range(s)
                ]

            a, b = matrix(), matrix()
            if kind == "transpose":
                run(exe, path, a, [a[j * s + i] for i in range(s) for j in range(s)])
            else:
                ref = [
                    sum(a[i * s + k] * b[k * s + j] for k in range(s))
                    for i in range(s)
                    for j in range(s)
                ]
                run(exe, path, a + b, ref, 2)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for backend in sys.argv[1:] or ["cl", "vk"]:
            if backend not in ("cl", "vk"):
                raise SystemExit("choose cl or vk")
            import os

            bridge = os.getenv("UCC_VK_RUNNER") if backend == "vk" else None
            engine = bridge or build(folder, backend)
            extra = folder / ("offset.cl" if backend == "cl" else "offset.comp")
            extra.write_text(shader("offset", backend))
            offset = compile_kernel(extra, backend)
            for kind in ("transpose", "matrixMul", "reduction", "scan", "bitonic"):
                path = folder / (kind + (".cl" if backend == "cl" else ".comp"))
                path.write_text(shader(kind, backend))
                test(engine, compile_kernel(path, backend), kind, offset)
                print("PASS", backend, kind, "7 sizes", flush=True)
