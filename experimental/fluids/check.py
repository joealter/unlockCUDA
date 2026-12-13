"""Validate NVIDIA's spectral diffusion/projection stage, without a display."""

import hashlib, json
import argparse, os, sys, tempfile, math, random
from array import array
from pathlib import Path
from generate import FETCH, FILES, HERE, original, translate

sys.path.insert(0, str(HERE.parents[1]))
from unlock import build, command, compile_kernel

BINS = 257 * 512


def reference(root, tmp, x):
    # Compile the actual pinned function in a serial CUDA indexing shim.
    notice, kernel = original(root)
    cpp = tmp / "reference.cpp"
    cpp.write_text(
        notice
        + """
#include <cstdio>
#define __global__
struct cData {float x,y;};
struct Id {int x,y;} threadIdx,blockIdx,blockDim={64,4};
"""
        + kernel
        + """
int main(){
    static cData u[257*512],v[257*512];
    for(int j=0;j<257*512;++j){
        if(fread(u+j,sizeof(cData),1,stdin)!=1 || fread(v+j,sizeof(cData),1,stdin)!=1)return 1;
    }
    for(blockIdx.y=0;blockIdx.y<8;++blockIdx.y)
    for(blockIdx.x=0;blockIdx.x<5;++blockIdx.x)
    for(threadIdx.y=0;threadIdx.y<4;++threadIdx.y)
    for(threadIdx.x=0;threadIdx.x<64;++threadIdx.x)
        diffuseProject_k(u,v,257,512,0.09f,0.0025f,16);
    for(int j=0;j<257*512;++j){
        fwrite(u+j,sizeof(cData),1,stdout);
        fwrite(v+j,sizeof(cData),1,stdout);
    }
}
"""
    )
    exe = tmp / "oracle"
    command(["g++", "-O2", "-ffp-contract=off", cpp, "-o", exe])
    return array("f", command([exe], x.tobytes())[0])


def verify(x, y, ref, tolerance):
    delta = None
    if len(y) != len(x) or not all(map(math.isfinite, y)):
        raise ValueError("missing or nonfinite output")
    if y[:4] != x[:4]:
        raise ValueError("zero mode changed")
    error = residual = 0.0
    # Independent transverse-basis projection, for real and imaginary components.
    for j in range(1, BINS):
        b, a = divmod(j, 257)
        if b > 256:
            b -= 512
        k2 = a * a + b * b
        for i in (4 * j, 4 * j + 1):
            v = (a * x[i + 2] - b * x[i]) / (k2 * (1 + 0.0025 * 0.09 * k2))
            error = max(error, abs(y[i] + b * v), abs(y[i + 2] - a * v))
            residual = max(residual, abs(a * y[i] + b * y[i + 2]) / math.sqrt(k2))
    if max(error, residual) > tolerance:
        raise ValueError((error, residual))
    print(f"max analytic error {error:.3g}, max longitudinal velocity {residual:.3g}")
    if ref is not None:
        if len(ref) != len(y) or not all(map(math.isfinite, ref)):
            raise ValueError("bad reference")
        delta = max(abs(a - b) for a, b in zip(y, ref))
        if delta > tolerance:
            raise ValueError(f"NVIDIA mismatch {delta}")
        print(f"max difference from NVIDIA kernel on CPU {delta:.3g}")

    return dict(
        max_analytic_error=error,
        max_longitudinal_speed=residual,
        max_nvidia_cpu_difference=delta,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("backend", choices=["cl", "vk"])
    profiles = json.loads((HERE / "settings.json").read_text())
    p.add_argument("--profile", choices=profiles, default="baseline")
    p.add_argument(
        "--report", type=Path, help="write a new local JSON file after passing"
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--fetch",
        action="store_true",
        help="download both pinned sources from GitHub into a temporary directory and verify before use",
    )
    group.add_argument(
        "--samples",
        type=Path,
        help="local pinned NVIDIA cuda-samples checkout for original CPU comparison",
    )
    p.add_argument(
        "--compare-cuda",
        action="store_true",
        help="also run the original NVIDIA kernel on CUDA device 0 (Linux/WSL, nvcc)",
    )
    p.add_argument(
        "--profile-gpu",
        action="store_true",
        help="compare Vulkan first-fit and device-local memory using timestamps",
    )
    args = p.parse_args()
    if args.profile_gpu and args.backend != "vk":
        p.error("--profile-gpu needs vk")
    if args.compare_cuda and not (args.fetch or args.samples):
        p.error("--compare-cuda requires --fetch or --samples")
    for name in FILES:
        url = FETCH + name
        link = f"\033]8;;{url}\033\\{url}\033]8;;\033\\" if sys.stdout.isatty() else url
        print(name.split("/")[-2], link, flush=True)
    backend = args.backend
    source = HERE / ("project.cl" if backend == "cl" else "project.comp")
    settings = profiles[args.profile]
    amp = settings["amplitude"]
    tolerance = settings["absolute_tolerance"]
    if not all(math.isfinite(v) and v > 0 for v in (amp, tolerance)):
        p.error("amplitude and tolerance must be finite and positive")
    fixed = dict(grid=[512, 512], dt=0.09, viscosity=0.0025, lanes=64, bins=BINS)
    print(args.profile, settings, fixed)
    rng = random.Random(settings["seed"])
    x = array("f", (rng.uniform(-amp, amp) for _ in range(4 * BINS)))
    n = len(x)
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        if args.fetch:
            from urllib.request import urlopen

            args.samples = tmp / "samples"
            for name in FILES:
                dest = args.samples / "cpp" / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                with urlopen(FETCH + name, timeout=30) as response:
                    dest.write_bytes(response.read(1000000))
        ref = None
        if args.samples:
            if source.read_text() != translate(args.samples, backend):
                raise ValueError("regenerated shader differs")
            ref = reference(args.samples, tmp, x)
        else:
            print(
                "Analytic check only. Supply --samples for the pinned NVIDIA CPU comparison."
            )
        path = tmp / source.name
        path.write_bytes(source.read_bytes())
        shader = compile_kernel(path, backend)
        bridge = os.getenv("UCC_VK_RUNNER") if backend == "vk" else None
        exe = bridge or build(tmp, backend)
        payload = x + array("f", [math.nan]) * (n + 64)
        timings = {}
        outputs = {}
        for policy in (["first", "local", "batch16"] if args.profile_gpu else [None]):
            cmd = [exe, shader, str(n), "64", "1"]
            if policy:
                cmd.append(policy)
            raw, device = command(cmd, payload.tobytes())
            if policy == "batch16":
                print("Vulkan batch of 16, microseconds per projection")
            print(device)
            result = array("f", raw)
            if (
                len(result) != len(payload)
                or result[:n] != x
                or not all(map(math.isnan, result[2 * n :]))
            ):
                raise ValueError("input or guard damaged")
            outputs[policy] = result[n : 2 * n]
            metrics = verify(x, outputs[policy], ref, tolerance)
            if policy:
                line = next(
                    (s for s in device.splitlines() if s.startswith("Vulkan policy=")),
                    None,
                )
                if not line:
                    raise ValueError("Rebuild Vulkan runner with timestamp support")
                fields = dict(item.split("=", 1) for item in line.split()[1:])
                if fields["policy"] != policy:
                    raise ValueError("unexpected memory policy")
                timings[policy] = dict(
                    device=device.splitlines()[-1].split("\t")[0],
                    host_median_us=float(device.splitlines()[-1].split("\t")[-1]),
                    gpu_median_us=(
                        None
                        if fields["gpu_median_us"] == "unavailable"
                        else float(fields["gpu_median_us"])
                    ),
                    device_local=bool(int(fields["device_local"])),
                    staged=bool(int(fields["staged"])),
                    memory_type=int(fields["type"]),
                    errors=metrics.copy(),
                )
        if timings:
            if len({trial["device"] for trial in timings.values()}) != 1:
                raise ValueError("device changed")
            metrics["vulkan"] = timings
        if args.compare_cuda:
            from native import benchmark

            native, stats = benchmark(args.samples, tmp, x, args.profile_gpu)
            verify(x, native, ref, tolerance)
            delta = max(
                abs(a - b)
                for output in outputs.values()
                for a, b in zip(native, output)
            )
            if delta > tolerance:
                raise ValueError(f"native CUDA comparison failed {delta}")
            stats["max_backend_difference"] = delta
            metrics["native_cuda"] = stats
            print("Native CUDA", stats)
            if args.profile_gpu:
                for label, row in [
                    ("Vulkan", timings["batch16"]),
                    ("CUDA", stats["batch16"]),
                ]:
                    print(
                        label,
                        "batch16 us/projection: GPU",
                        row["gpu_median_us"],
                        "host",
                        row["host_median_us"],
                    )
            if backend == "vk":
                print(
                    (
                        "Vulkan host median (us per projection, batch of 16)"
                        if args.profile_gpu
                        else "Vulkan submit/wait median (us)"
                    ),
                    float(device.splitlines()[-1].split("\t")[-1]),
                )
        if args.report:
            report = dict(
                status="PASS",
                kernel="diffuseProject_k",
                profile=args.profile,
                settings={**settings, **fixed},
                backend=backend,
                runner_output=device,
                source_sha256={FETCH + name: digest for name, digest in FILES.items()},
                shader_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                input_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                original_cpu_checked=ref is not None,
                metrics=metrics,
            )
            path = args.report
            index = 0
            while True:
                try:
                    with path.open("x") as output:
                        json.dump(report, output, indent=2, allow_nan=False)
                    print("Saved", path)
                    break
                except FileExistsError:
                    index += 1
                    path = args.report.with_name(
                        f"{args.report.stem}-{index}{args.report.suffix}"
                    )
        print("PASS", backend, "diffuseProject_k", BINS, "complex velocity bins")


if __name__ == "__main__":
    main()
