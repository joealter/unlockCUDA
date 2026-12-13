"""Compare the same bundled PTX with NVIDIA graph replay and Vulkan batches."""

import argparse, json, math, os, sys, tempfile
from pathlib import Path
from array import array
from check import ROOT, ENERGY, BLOCK, fixtures, suite
from native_ptx import check_energy

sys.path.insert(0, str(ROOT / "experimental" / "fluids"))
from native import graph_batch
from unlock import build, command, compile_kernel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vk-only", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    rows = []
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        exe = os.getenv("UCC_VK_RUNNER") or build(folder, "vk")
        for name, text, k, formula in [
            ("energy", ENERGY, 2, next(fixtures())[3]),
            ("blocksum", BLOCK, 1, None),
        ]:
            src = folder / (name + ".ptx")
            src.write_text(text)
            comp = src.with_suffix(".comp")
            command([sys.executable, "-S", ROOT / "ucc.pyz", src, "-o", comp])
            shader = compile_kernel(comp, "vk")
            for case in suite(k, formula, (65536, 262144)):
                params, raw, ref = case
                output, log = command([exe, shader, *params, "batch16"], raw)
                got = array("f", output)
                if got[:-64] != ref[:-64] or got[-64:].tobytes() != raw[-256:]:
                    raise ValueError(name + " Vulkan reference or guard mismatch")
                line = next(
                    (
                        s
                        for s in log.splitlines()
                        if s.startswith("Vulkan policy=batch16 ")
                    ),
                    None,
                )
                if not line:
                    raise ValueError("Rebuild Vulkan runner with batch support")
                fields = dict(x.split("=", 1) for x in line.split()[1:])
                device, host = log.splitlines()[-1].rsplit("\t", 1)
                if fields["gpu_median_us"] == "unavailable":
                    raise ValueError("Vulkan timestamps unavailable")
                gpu = float(fields["gpu_median_us"])
                row = dict(
                    kernel=name,
                    n=int(params[0]),
                    batch=16,
                    vulkan=dict(
                        device=device,
                        host_median_us=float(host),
                        gpu_median_us=gpu,
                        device_local=fields["device_local"] == "1",
                        staged=fields["staged"] == "1",
                    ),
                )
                if not args.vk_only:
                    cu = check_energy(text, [case], name.encode(), batch=graph_batch)
                    if device.rsplit(" ", 1)[0] != cu["device"]:
                        raise ValueError(
                            f"Check device selection: Vulkan {device}, CUDA {cu['device']}"
                        )
                    row["cuda"] = cu
                    if not all(
                        math.isfinite(t) and t > 0 for t in (gpu, cu["gpu_median_us"])
                    ):
                        raise ValueError("invalid timer")
                    row["throughput_percent"] = 100 * cu["gpu_median_us"] / gpu
                rows.append(row)
                print(
                    "PASS",
                    name,
                    params[0],
                    device,
                    "local",
                    fields["device_local"],
                    flush=True,
                )
                for key in ("vulkan", "cuda"):
                    if key in row:
                        print(
                            f"  {key}: GPU {row[key]['gpu_median_us']:.4f} us, host {row[key]['host_median_us']:.4f} us per dispatch",
                            flush=True,
                        )
                if "cuda" in row:
                    print(
                        f"  Vulkan / CUDA GPU throughput: {row['throughput_percent']:.1f}%",
                        flush=True,
                    )
    if args.report:
        with args.report.open("x") as f:
            json.dump(rows, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
