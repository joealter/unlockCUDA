"""Build real device images and compare ports with independent original-source runs."""

from binary import recover, lift
from unlock import *
import tempfile

with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    backends = {t: build(folder, t) for t in ["cl", "vk"]}
    for name in ["affine", "add"]:
        source = Path(name + ".cu")
        suite = list(cases(folder, source.read_text(), 64, 323))
        for ext, flags in [
            ("cubin", ["-cubin", "-arch=sm_80"]),
            (
                "fatbin",
                ["--fatbin", "-gencode", "arch=compute_80,code=[sm_80,compute_80]"],
            ),
        ]:
            image = folder / (name + "." + ext)
            command(
                [
                    "nvcc",
                    *os.getenv("NVCC_EXTRA", "").split(),
                    *flags,
                    source,
                    "-o",
                    image,
                ]
            )
            port = folder / (name + ext)
            recover(image, port)
            command(
                [
                    "g++",
                    "-pthread",
                    "-std=c++17",
                    "-c",
                    port / "recovered.cpp",
                    "-o",
                    port / "check.o",
                ]
            )
            recovered = list(
                cases(folder, (port / "recovered.cu").read_text(), 64, 323)
            )
            for original, new in zip(suite, recovered):
                if original[2].tobytes() != new[2].tobytes():
                    raise ValueError("incorrect recovery")
            for t, exe in backends.items():
                path = port / ("recovered.cl" if t == "cl" else "recovered.comp")
                print(
                    name,
                    ext,
                    t,
                    evaluate(exe, compile_kernel(path, t), suite),
                    flush=True,
                )
    try:
        lift((port / "inspection.ptx").read_text().replace("add.f32", "div.f32"), "ptx")
    except ValueError:
        print("unsupported opcode rejected")
    else:
        raise AssertionError()
