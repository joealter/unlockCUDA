"""Compare the same bundled PTX with NVIDIA graph replay and Vulkan or OpenCL batches."""

import argparse, json, math, os, sys, tempfile
from statistics import median
from functools import partial
from sweep import lengths, plot
from pathlib import Path
from array import array
from check import ROOT, ENERGY, BLOCK, fixtures, suite
from native_ptx import check_energy

sys.path.insert(0, str(ROOT / "experimental" / "fluids"))
from native import graph_batch
from unlock import build, command, compile_kernel


def main(argv=None, export=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vk-only", action="store_true")
    parser.add_argument("--opencl", action="store_true")
    parser.add_argument(
        "--baseline", action="store_true", help="Use original 12-barrier translation"
    )
    parser.add_argument(
        "--large", action="store_true", help="Also test 1,048,576 elements"
    )
    parser.add_argument(
        "--subgroup",
        action="store_true",
        help="Try Vulkan 1.1 compute shuffle for blocksum",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Compare 8 and 16 slots across the cache boundary",
    )
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--rounds", type=int, default=1, help="Full repetitions (1 to 1000)"
    )
    parser.add_argument(
        "--tune-build",
        type=Path,
        help="Build and select verified kernels locally in a new directory",
    )
    parser.add_argument(
        "--community",
        action="store_true",
        help="Write a local shareable sweep or tuning summary",
    )
    parser.add_argument(
        "--min-gain",
        type=float,
        default=0,
        help="Minimum percent time reduction to replace optimized defaults",
    )
    args = parser.parse_args(argv)
    if not 0 <= args.min_gain < 100 or (args.min_gain and not args.tune_build):
        parser.error("--min-gain requires --tune-build and a percentage in [0,100)")
    if args.tune_build:
        if args.report or args.baseline or args.sweep:
            parser.error(
                "Use --tune-build with --rounds, --large, --opencl or --subgroup"
            )
        from build_loop.tuning import tune

        return tune(args, main)
    if args.community and not args.sweep:
        parser.error("--community requires --sweep")

    if args.sweep:
        if args.large or not args.report or args.report.suffix != ".json":
            parser.error("--sweep needs --report NAME.json and replaces --large")
        chart = args.report.with_suffix(".svg")
        if args.community and chart.with_suffix(".md").exists():
            parser.error("Choose a new summary filename")
        if chart.exists():
            parser.error("Choose a new chart filename")
    if args.baseline and args.subgroup:
        parser.error("Choose either baseline or subgroup")
    if not 1 <= args.rounds <= 1000:
        parser.error("--rounds must be between 1 and 1000")
    if args.report and args.report.exists():
        parser.error("Choose a new report filename")
    sizes = (65536, 262144, 1048576) if args.large else (65536, 262144)
    flags = ["--ptx-baseline"] if args.baseline else []
    variant = "baseline" if args.baseline else "optimized"
    print(
        "PTX translation",
        variant,
        "Vulkan subgroup requested" if args.subgroup else "",
        flush=True,
    )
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
                command(
                    [sys.executable, "-S", ROOT / "ucc.pyz", *flags, src, "-o", comp]
                )
                mode = "host144"
                if args.subgroup and name == "blocksum":
                    from ptx import subgroup_glsl

                    mode = "shuffle144"
                    comp.write_text(subgroup_glsl(comp.read_text()))
                    shader = comp.with_suffix(".spv")
                    command(
                        [
                            "glslangValidator",
                            "-V",
                            "--target-env",
                            "vulkan1.1",
                            comp,
                            "-o",
                            shader,
                        ]
                    )
                else:
                    shader = compile_kernel(comp, "vk")
                if args.opencl:
                    source = src.with_suffix(".cl")
                    command(
                        [
                            sys.executable,
                            "-S",
                            ROOT / "ucc.pyz",
                            *flags,
                            src,
                            "-o",
                            source,
                        ]
                    )
                if export is not None:
                    export[name, "vulkan"] = shader.read_bytes()
                    if args.opencl:
                        export[name, "opencl"] = source.read_bytes()
                for index, case in enumerate(
                    suite(k, formula, lengths(k) if args.sweep else sizes)
                ):
                    order = (8, 16) if (iteration + index) % 2 else (16, 8)
                    for slots in (order if args.sweep else (16,)):
                        extra = [f"slots{slots}"] if args.sweep else []
                        params, raw, ref = case
                        output, log = command([exe, shader, *params, mode, *extra], raw)
                        got = array("f", output)
                        if got[:-64] != ref[:-64] or got[-64:].tobytes() != raw[-256:]:
                            raise ValueError(
                                name + " Vulkan reference or guard mismatch"
                            )
                        line = next(
                            (
                                s
                                for s in log.splitlines()
                                if s.startswith(f"Vulkan policy={mode} ")
                            ),
                            None,
                        )
                        if not line:
                            raise ValueError("Rebuild Vulkan runner with batch support")
                        fields = dict(x.split("=", 1) for x in line.split()[1:])
                        device, host = log.splitlines()[-1].rsplit("\t", 1)
                        row = dict(
                            translation=variant,
                            kernel=name,
                            n=int(params[0]),
                            batch=16,
                            slots=slots,
                            working_set_mib=slots
                            * (k + 1)
                            * 4
                            * int(params[0])
                            / 2**20,
                            vulkan=dict(
                                mode=mode,
                                device=device,
                                dispatches=144,
                                host_mean_us=float(host),
                                host_total_us=144 * float(host),
                                device_local=fields["device_local"] == "1",
                                staged=fields["staged"] == "1",
                            ),
                        )
                        if not args.vk_only:
                            cu = check_energy(
                                text,
                                [case],
                                name.encode(),
                                batch=partial(graph_batch, slots=slots),
                            )
                            if device.rsplit(" ", 1)[0] != cu["device"]:
                                raise ValueError(
                                    f"Check device selection: Vulkan {device}, CUDA {cu['device']}"
                                )
                            row["cuda"] = cu
                        if args.opencl:
                            result, info = command([cl, source, *params, *extra], raw)
                            values = array("f", result)
                            if values[:-64] != ref[:-64] or result[-256:] != raw[-256:]:
                                raise ValueError(
                                    name + " OpenCL reference or guard mismatch"
                                )
                            tag, model, driver, elapsed = info.splitlines()[-1].split(
                                "\t"
                            )
                            total = float(elapsed)
                            if (
                                tag != "OpenCLHost144"
                                or not math.isfinite(total)
                                or total <= 0
                            ):
                                raise ValueError("invalid OpenCL timing")
                            if "cuda" in row and model != cu["device"]:
                                raise ValueError(f"OpenCL device mismatch: {model}")
                            row["opencl"] = dict(
                                device=model,
                                driver=driver,
                                dispatches=144,
                                host_total_us=total,
                                host_mean_us=total / 144,
                            )
                        row["round"] = iteration
                        for key in ("vulkan", "cuda", "opencl"):
                            if key in row:
                                t = row[key]["host_mean_us"]
                                if not math.isfinite(t) or t <= 0:
                                    raise ValueError("invalid host timer")
                                if "cuda" in row:
                                    row[key]["host_throughput_percent"] = (
                                        100 * cu["host_mean_us"] / t
                                    )
                        rows.append(row)
    if args.sweep:
        with args.report.open("x") as f:
            json.dump(rows, f, indent=2, allow_nan=False)
        plot(rows, chart)
        print("Saved", args.report, chart)
        if args.community:
            from sweep import share

            share(rows, chart.with_suffix(".md"))
        return
    if export is not None:
        return rows
    stride = 2 * len(sizes)
    for i in range(stride):
        group = rows[i::stride]
        first = group[0]
        print(
            "PASS",
            first["kernel"],
            first["n"],
            args.rounds,
            "rounds",
            first["vulkan"]["device"],
            "144 dispatches per interval",
        )
        for key in ("vulkan", "cuda", "opencl"):
            if key not in first:
                continue
            data = [r[key] for r in group]
            if len({d["device"] for d in data}) != 1:
                raise ValueError("device changed between rounds")
            times = [d["host_mean_us"] for d in data]
            line = f"  {key} host {median(times):.4f} [{min(times):.4f}, {max(times):.4f}] us per dispatch"
            if key != "cuda" and "cuda" in first:
                line += f" {median(d['host_throughput_percent'] for d in data):.1f}% of CUDA host throughput"
            print(line)
    if args.report:
        with args.report.open("x") as f:
            json.dump(rows, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
