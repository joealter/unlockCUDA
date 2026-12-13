"""Compare the same bundled PTX with NVIDIA graph replay and Vulkan or OpenCL batches."""

import argparse, json, math, os, sys, tempfile
from statistics import median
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
    parser.add_argument("--opencl", action="store_true")
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--rounds", type=int, default=1, help="Full repetitions (1 to 1000)"
    )
    args = parser.parse_args()
    if not 1 <= args.rounds <= 1000:
        parser.error("--rounds must be between 1 and 1000")
    if args.report and args.report.exists():
        parser.error("Choose a new report filename")
    rows = []
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        exe = os.getenv("UCC_VK_RUNNER") or build(folder, "vk")
        if args.opencl:
            cl = os.getenv("UCC_CL_RUNNER")
            if not cl:
                cl = folder / "clbatch"
                command(
                    [
                        os.getenv("CXX", "g++"),
                        "-std=c++17",
                        "-O2",
                        "-DUCC_CL_BATCH",
                        '-DBACKEND="opencl.h"',
                        ROOT / "runner.cpp",
                        "-l:libOpenCL.so.1",
                        "-o",
                        cl,
                    ]
                )
        for iteration in range(1, args.rounds + 1):
            if args.rounds > 1:
                print(f"Round {iteration}/{args.rounds}", flush=True)
            for name, text, k, formula in [
                ("energy", ENERGY, 2, next(fixtures())[3]),
                ("blocksum", BLOCK, 1, None),
            ]:
                src = folder / (name + ".ptx")
                src.write_text(text)
                comp = src.with_suffix(".comp")
                command([sys.executable, "-S", ROOT / "ucc.pyz", src, "-o", comp])
                shader = compile_kernel(comp, "vk")
                if args.opencl:
                    source = src.with_suffix(".cl")
                    command([sys.executable, "-S", ROOT / "ucc.pyz", src, "-o", source])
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
                        cu = check_energy(
                            text, [case], name.encode(), batch=graph_batch
                        )
                        if device.rsplit(" ", 1)[0] != cu["device"]:
                            raise ValueError(
                                f"Check device selection: Vulkan {device}, CUDA {cu['device']}"
                            )
                        row["cuda"] = cu
                        if not all(
                            math.isfinite(t) and t > 0
                            for t in (gpu, cu["gpu_median_us"])
                        ):
                            raise ValueError("invalid timer")
                        row["throughput_percent"] = 100 * cu["gpu_median_us"] / gpu
                    if args.opencl:
                        result, info = command([cl, source, *params], raw)
                        values = array("f", result)
                        if values[:-64] != ref[:-64] or result[-256:] != raw[-256:]:
                            raise ValueError(
                                name + " OpenCL reference or guard mismatch"
                            )
                        tag, model, driver, span, elapsed, active, gap = (
                            info.splitlines()[-1].split("\t")
                        )
                        span, elapsed = float(span), float(elapsed)
                        if tag != "OpenCL16" or not all(
                            math.isfinite(x) and x > 0 for x in (span, elapsed)
                        ):
                            raise ValueError("invalid OpenCL timing")
                        row["opencl"] = dict(
                            device=model,
                            driver=driver,
                            event_us=float(active),
                            gap_us=float(gap),
                            gpu_median_us=span,
                            host_median_us=elapsed,
                        )
                        if "cuda" in row:
                            if model != cu["device"]:
                                raise ValueError(f"OpenCL device mismatch: {model}")
                            row["opencl_throughput_percent"] = (
                                100 * cu["gpu_median_us"] / span
                            )
                    if args.rounds > 1:
                        row["round"] = iteration
                        rows.append(row)
                        continue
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
                    for key in ("vulkan", "cuda", "opencl"):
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
                    if "opencl_throughput_percent" in row:
                        print(
                            f"  OpenCL / CUDA GPU throughput: {row['opencl_throughput_percent']:.1f}%"
                        )
    if args.rounds > 1:
        for i in range(4):
            group = rows[i::4]
            print(
                "PASS",
                group[0]["kernel"],
                group[0]["n"],
                args.rounds,
                "rounds",
                group[0]["vulkan"]["device"],
            )
            for key in ("vulkan", "cuda", "opencl"):
                if key not in group[0]:
                    continue
                data = [r[key] for r in group]
                if len({d["device"] for d in data}) != 1:
                    raise ValueError("device changed between rounds")
                times = [d["gpu_median_us"] for d in data]
                host = median(d["host_median_us"] for d in data)
                line = f"  {key} GPU {median(times):.4f} [{min(times):.4f}, {max(times):.4f}] host {host:.4f} us"
                if key == "opencl":
                    line += f" event {median(d['event_us'] for d in data):.4f} gap {median(d['gap_us'] for d in data):.4f} us"
                if key != "cuda" and "cuda" in group[0]:
                    ratios = [
                        100 * r["cuda"]["gpu_median_us"] / r[key]["gpu_median_us"]
                        for r in group
                    ]
                    line += f" {median(ratios):.1f}% of CUDA throughput"
                print(line)
    if args.report:
        with args.report.open("x") as f:
            json.dump(rows, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
