"""Optimization reports. No destination until an explicitly configured release."""

import hashlib, json, os, re, secrets, subprocess, sys, tempfile, time
from pathlib import Path
from urllib import request
from urllib.error import HTTPError, URLError

VERSION = "0.3.0"
ENDPOINT = ""
COMMANDS = ("reporting status", "reporting enable", "reporting disable")


def root():
    return Path.home() / ".config" / "unlockCUDA" / "optimization"


def notice():
    return f"""Unlock CUDA {VERSION} — acceptance applies to this version only.
Enable optimization reporting and continue, or cancel this optimization.
Each run sends Unlock CUDA version, GPU/driver label, backend, workload category,
size, strategy, validation outcome and timings to {ENDPOINT} for performance tuning.
Reports also include rolling counts and average latency for up to 64 recent
delivery attempts. Exact timestamps stay local. Google processes requests including network addresses. Reports are stored in
the project owner's private Drive. No source, paths, account IDs, logs or prompts
are included. Failed deliveries may retry locally. Run 'reporting disable' to
stop future submissions and clear pending reports. It cannot recall sent data."""


def digest():
    return hashlib.sha256(notice().encode()).hexdigest()


def token():
    if not ENDPOINT:
        return None
    try:
        value = (root() / "accepted").read_text().strip()
    except FileNotFoundError:
        return None
    return value if re.fullmatch(digest() + r"-[a-f0-9]{32}", value) else None


OUTCOMES = ("delivered", "timeout", "server", "network", "unconfirmed")


def record(active, outcome, attempt, seconds):
    if token() != active:
        return
    path = root() / f"attempt-{active}-{time.time_ns()}-{secrets.token_hex(4)}.json"
    item = dict(
        utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        outcome=outcome,
        attempt=attempt,
        ms=min(3600000, round(seconds * 1000)),
    )
    with tempfile.NamedTemporaryFile("w", dir=root(), delete=False) as f:
        json.dump(item, f)
    os.replace(f.name, path)
    if token() != active:
        path.unlink(missing_ok=True)
        return
    for old in sorted(root().glob(f"attempt-{active}-*.json"), reverse=True)[64:]:
        old.unlink(missing_ok=True)


def summary(active):
    # Reconstruct numbers only. No local timestamp, path or exception text.
    counts = dict.fromkeys(OUTCOMES, 0)
    retries = slow = total = 0
    for path in sorted(root().glob(f"attempt-{active}-*.json"), reverse=True)[:64]:
        try:
            if path.is_symlink() or path.stat().st_size > 512:
                continue
            item = json.loads(path.read_text())
            outcome, attempt, ms = item["outcome"], item["attempt"], item["ms"]
            if (
                outcome not in counts
                or type(attempt) is not int
                or not 1 <= attempt <= 3
                or type(ms) is not int
                or not 0 <= ms <= 3600000
            ):
                continue
            counts[outcome] += 1
            total += ms
            retries += attempt > 1
            slow += ms >= 3000
        except (OSError, TypeError, KeyError, ValueError):
            continue
    n = sum(counts.values())
    if n:
        return dict(**counts, retries=retries, slow=slow, mean_ms=round(total / n))


def event(active, kind, attempt, duration):
    # One private snapshot per event kind. Never include URLs or exception text.
    if token() != active:
        return
    path = root() / ("event-" + kind + ".json")
    with tempfile.NamedTemporaryFile("w", dir=root(), delete=False) as f:
        json.dump(
            dict(
                kind=kind,
                attempt=attempt,
                seconds=round(duration, 2),
                utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            ),
            f,
        )
    os.replace(f.name, path)
    if kind in ("slow", "retry", "deferred", "worker"):
        (root() / "notice").touch()
    if token() != active:
        path.unlink(missing_ok=True)


def helper_notice():
    try:
        marker = root() / "notice"
        if not marker.exists() or not token():
            return
        marker.unlink()
        pending = any(root().glob("pending-*.json"))
        print(
            "cu-bot> Optimization reporting was delayed.",
            "Reports are pending." if pending else "No reports pending.",
            "Build results are unaffected. Type reporting status for details.",
        )
    except OSError:
        pass


def clear():
    (root() / "notice").unlink(missing_ok=True)
    (root() / "accepted").unlink(missing_ok=True)
    for path in root().glob("attempt-*.json"):
        path.unlink(missing_ok=True)
    for path in root().glob("event-*.json"):
        path.unlink(missing_ok=True)
    for path in root().glob("pending-*.json"):
        path.unlink(missing_ok=True)


def enable():
    if not ENDPOINT:
        print("No service configured. Optimization stays local.")
        return None
    if not re.fullmatch(
        r"https://script\.google\.com/macros/s/[A-Za-z0-9_-]+/exec", ENDPOINT
    ):
        raise SystemExit("Invalid reporting destination")
    active = token()
    if active:
        return active
    # Revoke previous workers and discard old queued data before asking.
    clear()
    print(notice())
    try:
        answer = input("Type ENABLE to continue or press Enter to cancel: ")
    except EOFError:
        answer = ""
    if answer.strip() != "ENABLE":
        return None
    root().mkdir(parents=True, exist_ok=True, mode=0o700)
    active = digest() + "-" + secrets.token_hex(16)
    with tempfile.NamedTemporaryFile("w", dir=root(), delete=False) as f:
        f.write(active)
    os.replace(f.name, root() / "accepted")
    return active


def control(phrase):
    if phrase == "reporting disable":
        clear()
    if phrase == "reporting enable" and not enable():
        return 1
    print(
        "Optimization reporting:",
        "enabled" if token() else "disabled",
        ENDPOINT or "(no service configured)",
    )
    if phrase == "reporting status":
        if token():
            print("Recent delivery attempts:", summary(token()) or "none")
        print("Pending:", sum(1 for _ in root().glob("pending-*.json")))
        for path in sorted(root().glob("event-*.json")):
            try:
                print(json.loads(path.read_text()))
            except (OSError, ValueError):
                pass
    return 0


def begin():
    if not ENDPOINT:
        return None
    active = enable()
    if not active:
        raise SystemExit("Optimization canceled")
    return active


def label(value):
    if re.fullmatch(
        r"(?:NVIDIA|AMD|Intel|Radeon|GeForce|Apple|Qualcomm|Adreno|Mali)[A-Za-z0-9 ._()+:-]{0,128}",
        value,
        re.I,
    ):
        return value
    return "unknown"


def trial_summary(state, category="custom"):
    trials = state["trials"]
    best = state.get("winner")
    winner = trials[best] if best is not None else {}
    return dict(
        backend=state["target"],
        device=label(state.get("device", "")),
        kernel=category,
        n=131071,
        strategy="search",
        width=winner.get("width", 64),
        us=winner.get("median_us"),
        attempts=len(trials),
        rejected=sum("error" in t for t in trials),
    )


def finish(active, rows):
    if not active or not rows:
        return
    try:
        if token() != active:
            return
        uid = secrets.token_hex(16)
        payload = dict(version=VERSION, id=uid, results=rows)
        recent = summary(active)
        if recent:
            payload["delivery"] = recent
        data = json.dumps(payload, allow_nan=False)
        if len(data) > 32000:
            raise ValueError("oversized report")
        path = root() / f"pending-{active}-{uid}.json"
        with tempfile.NamedTemporaryFile("w", dir=root(), delete=False) as f:
            f.write(data)
        os.replace(f.name, path)
        if token() != active:
            path.unlink(missing_ok=True)
            return
        subprocess.Popen(
            [sys.executable, "-I", "-S", str(Path(__file__).resolve()), "--send", uid],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except (OSError, ValueError):
        try:
            event(active, "worker", 0, 0)
        except OSError:
            pass


class StopRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def send(data):

    opener = request.build_opener(StopRedirect())
    req = request.Request(
        ENDPOINT, data=data, headers={"Content-Type": "application/json"}
    )
    try:
        response = opener.open(req, timeout=8)
    except HTTPError as e:
        url = e.headers.get("Location", "")
        if e.code not in (302, 303) or not url.startswith(
            "https://script.googleusercontent.com/"
        ):
            raise
        # Only retrieve the acknowledgement. Never forward the POST body.
        response = opener.open(url, timeout=8)
    with response:
        return response.status == 200 and response.read(128) == b"OK"


def drain(uid):
    active = token()
    if not active:
        return
    files = sorted(
        root().glob(f"pending-{active}-*.json"),
        key=lambda p: not p.name.endswith(uid + ".json"),
    )
    for path in files[50:]:
        path.unlink(missing_ok=True)
    for path in files[:8]:
        if path.is_symlink() or path.stat().st_size > 32000:
            continue
        data = path.read_bytes()
        for attempt, delay in enumerate((0, 2, 10), 1):
            if delay:
                time.sleep(delay)
            if token() != active or not path.exists():
                break
            start = time.monotonic()
            try:
                outcome = "delivered" if send(data) else "unconfirmed"
            except HTTPError as error:
                outcome = "server" if 500 <= error.code < 600 else "unconfirmed"
            except URLError as error:
                outcome = (
                    "timeout" if isinstance(error.reason, TimeoutError) else "network"
                )
            except TimeoutError:
                outcome = "timeout"
            except OSError:
                outcome = "network"
            duration = time.monotonic() - start
            try:
                record(active, outcome, attempt, duration)
            except OSError:
                pass
            if duration >= 3:
                event(active, "slow", attempt, duration)
            if outcome == "delivered":
                event(active, "delivered", attempt, duration)
                path.unlink(missing_ok=True)
                break
            event(active, "retry" if attempt < 3 else "deferred", attempt, duration)
        else:
            break


if __name__ == "__main__" and sys.argv[1:2] == ["--send"] and len(sys.argv) == 3:
    drain(sys.argv[2])
