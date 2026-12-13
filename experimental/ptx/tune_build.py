"""Local build-time trials for the bundled PTX fixtures only."""

from collections import defaultdict
import hashlib
import json
from statistics import median


def tune(args, run):
    folder = args.tune_build
    folder.mkdir(parents=True, exist_ok=False)
    variants = {"optimized": [], "baseline": ["--baseline"]}
    if args.subgroup:
        variants["subgroup"] = ["--subgroup"]
    samples = defaultdict(lambda: defaultdict(list))
    binaries = {}
    devices = {}
    disabled = set()
    verified = []
    for iteration in range(args.rounds):
        order = list(variants)
        if iteration % 2:
            order.reverse()
        for variant in order:
            if variant in disabled:
                continue
            flags = ["--vk-only", *variants[variant]]
            if args.large:
                flags.append("--large")
            if args.opencl and variant != "subgroup":
                flags.append("--opencl")
            artifacts = {}
            try:
                rows = run(flags, export=artifacts)
            except ValueError as e:
                if variant != "subgroup":
                    raise
                print("Skipping subgroup candidate:", e)
                disabled.add(variant)
                continue
            for row in rows:
                name = row["kernel"]
                for backend in ("vulkan", "opencl"):
                    if backend not in row or (
                        variant != "optimized" and name == "energy"
                    ):
                        continue
                    timing = row[backend]
                    verified.append(
                        dict(
                            kernel=name,
                            n=row["n"],
                            slots=16,
                            working_set_mib=row["working_set_mib"],
                            translation=row["translation"],
                            candidate=variant,
                            **{backend: timing},
                        )
                    )
                    device = (timing["device"], timing.get("driver"))
                    if devices.setdefault(backend, device) != device:
                        raise ValueError("device changed during tuning")
                    code = artifacts[name, backend]
                    key = name, backend, variant
                    if binaries.setdefault(key, code) != code:
                        raise ValueError("candidate changed between rounds")
                    samples[name, backend, row["n"]][variant].append(
                        timing["host_mean_us"]
                    )
    selections = []
    for (name, backend, n), trials in samples.items():
        medians = {
            v: median(t)
            for v, t in trials.items()
            if v not in disabled and len(t) == args.rounds
        }
        winner = min(medians, key=medians.get)
        ext = "spv" if backend == "vulkan" else "cl"
        path = folder / f"{name}-{n}.{ext}"
        code = binaries[name, backend, winner]
        path.write_bytes(code)
        selections.append(
            dict(
                kernel=name,
                backend=backend,
                n=n,
                variant=winner,
                artifact=path.name,
                sha256=hashlib.sha256(code).hexdigest(),
                median_host_us=medians,
            )
        )
        print(path.name, winner, medians)
    (folder / "manifest.json").write_text(
        json.dumps(
            dict(devices=devices, rounds=args.rounds, selections=selections),
            indent=2,
            allow_nan=False,
        )
    )
    if args.community:
        from sweep import share

        share(
            [r for r in verified if r["candidate"] not in disabled],
            folder / "community.md",
        )
