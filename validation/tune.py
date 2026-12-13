"""Opt-in model tuning of all implemented OpenCL and Vulkan ports."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from check import build, command, compile_kernel, evaluate, vectors

ROOT = Path(__file__).resolve().parent
TARGETS = {"cl": ("OpenCL", ".cl"), "vk": ("Vulkan", ".comp")}


def tune(entry, op, target, exe, args):
    from build_loop import reporting

    folder, ext = TARGETS[target]
    original = (ROOT / folder / entry).with_suffix(ext).read_text()
    notice, marker, baseline = original.partition("*/")
    if not marker or not notice.startswith("/*"):
        raise ValueError("missing source notice")
    dest = args.out / folder / entry
    dest.mkdir(parents=True)
    state = dict(
        task="Return only revised kernel source. Preserve bindings, kernel name, "
        "workgroup size and arithmetic. Fix failures, then minimize median_us.",
        target=target,
        width=64,
        baseline=baseline,
        trials=[],
    )
    suite = list(vectors(op))
    best = float("inf")
    for attempt in range(args.rounds + 1):
        code = baseline
        if attempt:
            # Stop the batch on transport errors instead of repeating bad requests.
            code = command(
                [sys.executable, "-S", ROOT.parent / "local_model.py"],
                json.dumps(state).encode(),
            )[0].decode()
        trial = dict(code=code)
        path = dest / (str(attempt) + ext)
        path.write_text(notice + marker + "\n" + code)
        try:
            binary = compile_kernel(path, target)
            device, us = evaluate(exe, binary, suite)
            state["device"] = device
            trial["median_us"] = us
            if us < best:
                best = us
                state["winner"] = attempt
                (dest / ("best" + ext)).write_bytes(path.read_bytes())
        except (ValueError, subprocess.TimeoutExpired) as exc:
            trial["error"] = str(exc)[-1500:]
        state["trials"].append(trial)
        (dest / "report.json").write_text(json.dumps(state, indent=2))
        print(folder, entry, attempt, trial.get("median_us", "rejected"), flush=True)
        if not attempt and "error" in trial:
            if args.active:
                reporting.finish(args.active, [reporting.trial_summary(state, op)])
            raise SystemExit(f"Baseline failed. See {dest}/report.json")

    if args.active:
        reporting.finish(args.active, [reporting.trial_summary(state, op)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=TARGETS)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", type=Path, default=Path("ai-test"))
    parser.add_argument(
        "--run",
        action="store_true",
        help="contact the local endpoint and execute candidates",
    )
    parser.add_argument("--max-requests", type=int, default=0)
    args = parser.parse_args()
    if args.rounds < 1 or (args.limit is not None and args.limit < 1):
        parser.error("rounds and limit must be positive")
    cases = list(json.loads((ROOT / "operations.json").read_text()).items())[
        : args.limit
    ]
    targets = [args.target] if args.target else list(TARGETS)
    count = len(cases) * len(targets) * args.rounds
    print(
        f"{len(cases)} cases x {len(targets)} backends x {args.rounds} rounds = {count} model requests"
    )
    if not args.run:
        print("Dry run. No requests sent.")
        return
    if count > args.max_requests:
        parser.error("request count exceeds --max-requests")
    if not os.getenv("LOCAL_MODEL"):
        parser.error("set LOCAL_MODEL to your local server's model ID")
    from build_loop import reporting

    args.active = reporting.begin()
    args.out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as d:
        engines = {t: build(Path(d), t) for t in targets}
        for entry, op in cases:
            for target, exe in engines.items():
                tune(entry, op, target, exe, args)


if __name__ == "__main__":
    main()
