"""Exercise the public zipapp. All test inputs are local."""

import argparse, ctypes, os, random, sys, tempfile
from pathlib import Path
from array import array

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from unlock import build, command, compile_kernel, evaluate
from ptx import lift, compile_ptx

BLOCK = Path(__file__).with_name("blocksum.ptx").read_text()

ENERGY = Path(__file__).with_name("energy.ptx").read_text()
LENGTHS = (1, 31, 32, 63, 64, 65, 257, 65537)


def fixtures():
    yield "energy", ENERGY, 2, lambda a, b: (a - b) ** 2 + a
    transformed = ENERGY.replace("sub.rn.f32", "add.rn.f32").replace(
        "add.rn.f32 \t%f5, %f4, %f1", "sub.rn.f32 \t%f5, %f1, %f4"
    )
    yield "residual", transformed, 2, lambda a, b: a - (a + b) ** 2
    for name, k, formula in [
        ("add", 2, lambda a, b: a + b),
        ("affine", 1, lambda a, b: a * 1.5 - 0.25),
    ]:
        src = (ROOT / "patterns" / (name + ".ptx")).read_text()
        yield name, ".version 8.7\n.target sm_80\n.address_size 64\n.visible .entry " + src, k, formula


def conditional():
    body = ENERGY.replace("%p<2>", "%p<4>").replace("%r<6>", "%r<7>")
    a = body.index("sub.rn.f32")
    b = body.index("st.global.f32")
    return body[:a] + """setp.lt.f32 %p2, %f1, %f2;
    selp.f32 %f5, %f1, %f2, %p2;
    mov.u32 %r6, 0;
repeat:
    add.rn.f32 %f5, %f5, %f1;
    add.u32 %r6, %r6, 1;
    setp.lt.u32 %p3, %r6, 3;
    @%p3 bra repeat;
    """ + body[b:]


def rejection_tests():
    for old, new in [
        ("ld.global.f32", "atom.global.add.f32"),
        ("sub.rn.f32", "div.rn.f32"),
        ("[%rd5]", "[%rd5+4]"),
        ("setp.ge", "setp.lt"),
        ("bra ", "bra.uni "),
        ("[%rd7]", "[%rd6]"),
        ("mul.wide.u32", "mul.hi.u32"),
        ("ret;", "bar.sync 0; ret;"),
        ("[%rd5]", "[%rd7]"),
        ("%tid.x", "%tid.y"),
        ("0_2:", "0_3:"),
    ]:
        bad = ENERGY.replace(old, new)
        if bad == ENERGY:
            raise AssertionError(old)
        try:
            lift(bad)
        except ValueError:
            continue
        raise AssertionError("incorrectly accepted " + new)
    for old, new in [
        ("bar.sync 0;", ""),
        ("bar.sync 0;", "@%p1 bar.sync 0;"),
        ("tile[256]", "tile[128]"),
        ("@%p2 bra", "@%p1 bra"),
        ("mov.u32 %r9, 1", "mov.u32 %r9, 64"),
        ("@%p1 ld.global", "ld.global"),
        ("st.shared.f32 [%r8]", "st.shared.f32 [%r6]"),
    ]:
        try:
            lift(BLOCK.replace(old, new))
        except ValueError:
            continue
        raise AssertionError(new)
    for t, w in [("cpu", 64), ("vk", 32), ("cl", 128)]:
        try:
            compile_ptx(BLOCK, t, w)
        except ValueError:
            continue
        raise AssertionError("bad shared target")
    for t in ("vk", "cl"):
        old = compile_ptx(BLOCK, t, 64, optimize=False)
        new = compile_ptx(BLOCK, t, 64)
        fence = "memoryBarrierBuffer" if t == "vk" else "CLK_GLOBAL_MEM_FENCE"
        assert old.count("barrier(") == 12 and fence in old
        assert new.count("barrier(") == 6 and fence not in new
        for tile in ("scratch", "scratchB"):
            assert new.count(tile + "[lane] =") == 3
            assert new.count(tile + "[lane ^") == 3
        assert compile_ptx(ENERGY, t, 64) == compile_ptx(ENERGY, t, 64, optimize=False)
    print("PASS 21 rejection cases and shared-memory code checks")


def suite(k, formula, lengths=LENGTHS):
    rng = random.Random(19)
    for n in lengths:
        a, b = ([rng.randint(-64, 64) / 8 for _ in range(n)] for _ in range(2))
        inputs = a + b if k == 2 else a
        if formula is None:
            expected = []
            for start in range(0, n, 64):
                group = a[start : start + 64]
                expected.extend([sum(group)] * len(group))
        else:
            expected = [formula(x, y) for x, y in zip(a, b)]
        guard = [float("nan")] * 64
        yield [str(n), "64", str(k)], array(
            "f", inputs + [float("nan")] * n + guard
        ).tobytes(), array("f", inputs + expected + guard)


def check_cpu(folder, path, cases):
    lib = folder / (path.stem + ".so")
    command(
        ["g++", "-std=c++17", "-O2", "-shared", "-pthread", "-fPIC", path, "-o", lib]
    )
    fn = ctypes.CDLL(str(lib)).ptx_kernel
    fn.restype = None
    for args, raw, ref in cases:
        n, w, k = map(int, args)
        buf = array("f", raw)
        fn(
            *[ctypes.c_void_p(buf.buffer_info()[0] + 4 * n * j) for j in range(k + 1)],
            n
        )
        if buf[:-w] != ref[:-w] or buf[-w:].tobytes() != raw[-4 * w :]:
            raise ValueError("C++ output or guard mismatch")
    return "C++"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("backend", nargs="?", choices=("cpu", "vk", "cl"))
    p.add_argument(
        "--nvcc",
        action="store_true",
        help="also compile the project's add and affine examples to fresh PTX",
    )
    p.add_argument(
        "--cuda",
        action="store_true",
        help="run the trusted bundled energy and blocksum PTX on NVIDIA device 0 against the same reference",
    )
    args = p.parse_args()
    rejection_tests()
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        kernels = list(fixtures())
        kernels.append(
            ("conditional", conditional(), 2, lambda a, b: min(a, b) + 3 * a)
        )
        kernels.append(("blocksum", BLOCK, 1, None))
        if args.cuda:
            from native_ptx import check_energy

            check_energy(ENERGY, list(suite(2, kernels[0][3])))
            check_energy(BLOCK, list(suite(1, None)), b"blocksum")
        if args.nvcc:
            for name, _, k, formula in kernels[2:4]:
                file = folder / (name + "-nvcc.ptx")
                command(
                    [
                        "nvcc",
                        "-ptx",
                        "-arch=compute_80",
                        ROOT / (name + ".cu"),
                        "-o",
                        file,
                    ]
                )
                kernels.append((file.stem, file.read_text(), k, formula))
        for backend in ([args.backend] if args.backend else ["cpu", "vk", "cl"]):
            if backend != "cpu":
                exe = (
                    os.getenv("UCC_VK_RUNNER") if backend == "vk" else None
                ) or build(folder, backend)
            for name, text, k, formula in kernels:
                if name == "blocksum" and backend == "cpu":
                    continue
                src = folder / (name + ".ptx")
                src.write_text(text)
                path = src.with_suffix(
                    {"vk": ".comp", "cl": ".cl", "cpu": ".cpp"}[backend]
                )
                command([sys.executable, "-S", ROOT / "ucc.pyz", src, "-o", path])
                cases = list(suite(k, formula))
                device = (
                    check_cpu(folder, path, cases)
                    if backend == "cpu"
                    else evaluate(exe, compile_kernel(path, backend), cases)[0]
                )
                print("PASS", backend, name, len(cases), "sizes", device, flush=True)


if __name__ == "__main__":
    main()
