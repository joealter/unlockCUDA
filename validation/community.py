"""Create a shareable compatibility report without collecting raw diagnostic logs."""

import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import hashlib
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
# Set only in a reviewed release after the receiving service is deployed.
ENDPOINT = ""
ALGORITHMS = ("transpose", "matrixMul", "reduction", "scan", "bitonic")


def device_label(text):
    # Only accept the final device + driver + timing line, never arbitrary stderr.
    if not text:
        return "unknown"
    match = re.fullmatch(r"([^\t\n]{1,150})\t[0-9.eE+-]+", text.splitlines()[-1])
    if not match:
        return "unknown"
    name = match[1]
    if re.search(r"llvmpipe|lavapipe|swiftshader|cpu-|pocl|software|cpu\b", name, re.I):
        return "software or CPU"
    if not re.fullmatch(
        r"(NVIDIA|AMD|Intel|Radeon|GeForce|Apple|Qualcomm|Adreno|Mali)[A-Za-z0-9 ._()+:-]*",
        name,
        re.I,
    ):
        return "unknown"
    return name


def run(args):
    try:
        return subprocess.run(
            [sys.executable, "-S", *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=600,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def collect(backend):
    system = {"linux": "Linux", "darwin": "macOS", "win32": "Windows"}.get(
        sys.platform, "other"
    )
    if system == "Linux" and "WSL_DISTRO_NAME" in os.environ:
        system = "WSL"
    report = {
        "suite": "unlockCUDA community v1",
        "os": system,
        "backend": backend,
        "external_runner": bool(backend == "vk" and os.getenv("UCC_VK_RUNNER")),
    }
    print("Checking standard kernels...", flush=True)
    r = run(["validation/check.py", backend])
    report["standard"] = (
        "138/138"
        if r
        and r.returncode == 0
        and "PASS — 138 comparisons across 14 kernel cases" in r.stdout
        else "failed or incomplete"
    )
    print("Checking workgroups...", flush=True)
    r = run(["experimental/tiles.py", backend])
    report["workgroups"] = {
        a: (
            "7/7"
            if r and f"PASS {backend} {a} 7 sizes" in r.stdout.splitlines()
            else "failed or incomplete"
        )
        for a in ALGORITHMS
    }
    good = bool(
        r
        and r.returncode == 0
        and all(s == "7/7" for s in report["workgroups"].values())
        and report["standard"] == "138/138"
    )
    for profile in ("baseline", "stress"):
        print("Checking fluids", profile, flush=True)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "local.json"
            r = run(
                [
                    "experimental/fluids/check.py",
                    backend,
                    "--profile",
                    profile,
                    "--report",
                    str(path),
                ]
            )
            report[profile] = "failed or incomplete"
            if r and r.returncode == 0 and path.is_file():
                data = json.loads(path.read_text())
                error = data["metrics"]["max_analytic_error"]
                if math.isfinite(error) and data["status"] == "PASS":
                    report[profile] = {
                        "analytic_max_error": error,
                        "device_driver": device_label(data["runner_output"]),
                    }
            if isinstance(report[profile], str):
                good = False
    report["status"] = "passed" if good else "failed or incomplete"
    return report


def accepted(terms):
    """Record only the hash of the exact notice approved on this account."""
    digest = hashlib.sha256(terms.encode()).hexdigest()
    path = Path.home() / ".config" / "unlockCUDA" / "community.accepted"
    try:
        if path.read_text().strip() == digest:
            print(
                "Community reporting terms previously accepted. Type 'reset consent' in ucc to clear."
            )
            return True
    except FileNotFoundError:
        pass
    print(terms)
    try:
        answer = input("Type ACCEPT to agree and continue, or press Enter to cancel: ")
    except EOFError:
        return False
    if answer.strip() != "ACCEPT":
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        f.write(digest)
    os.replace(f.name, path)
    return True


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def deliver(text):
    if not re.fullmatch(r"https://[a-zA-Z0-9.-]+/[a-zA-Z0-9/_-]+", ENDPOINT):
        raise ValueError("No valid reporting destination")
    req = urllib.request.Request(
        ENDPOINT, data=text.encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.build_opener(NoRedirect()).open(req, timeout=15) as response:
        if response.status not in (200, 201, 204):
            raise OSError("No acknowledgement")


def main():
    if ENDPOINT:
        terms = f"""Unlock CUDA community test reporting terms v1
Every community run automatically sends its result, including failures, to {ENDPOINT}
for compatibility tracking. The report includes suite version, OS family, backend,
external runner flag, recognized device and driver label, pass status and fluid
error metrics. The server sees your network address. No raw logs, code or chat
are included. A local copy is saved. Acceptance covers future runs on this OS
account until the notice changes or you type reset consent in ucc.
Decline to cancel community testing. Offline tools remain available."""
        if not accepted(terms):
            return 1
    else:
        print("Local preview. No reporting service configured. Nothing will be sent.")
    backend = input("Choose vk or cl (Enter to cancel): ").strip().lower()
    if backend not in ("vk", "cl"):
        return 0
    report = collect(backend)
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    with tempfile.NamedTemporaryFile(
        mode="w", prefix="unlockCUDA-", suffix=".json", delete=False, dir=Path.cwd()
    ) as f:
        f.write(text + "\n")
        print("Report saved:", f.name)
    if ENDPOINT:
        try:
            deliver(text)
        except (OSError, ValueError):
            print("Delivery unconfirmed. Local report retained.")
            return 2
        print("Report acknowledged.")
    return int(report["status"] != "passed")


if __name__ == "__main__":
    sys.exit(main())
