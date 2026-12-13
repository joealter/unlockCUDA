"""Content-addressed, git-friendly records. Only run on trusted reports."""

import hashlib, json, sys, tempfile
from pathlib import Path
from unlock import build, cases, compile_kernel, evaluate


def register(report, dest, license_id):
    state = json.loads(report.read_text())
    t = state["target"]
    assert t in ("cl", "vk")
    trial = state["trials"][state["winner"]]
    src, code, w = state["cuda"], trial["code"], trial["width"]
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        path = folder / ("kernel.cl" if t == "cl" else "kernel.comp")
        path.write_text(code)
        device, us = evaluate(
            build(folder, t), compile_kernel(path, t), cases(folder, src, w, 8801)
        )
    record = dict(
        version=state["version"],
        target=t,
        width=w,
        cuda=src,
        code=code,
        device=device,
        seed=8801,
        reference="serial C++",
        license=license_id,
    )
    key = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    dest.mkdir(exist_ok=True, parents=True)
    file = dest / (key + ".json")
    data = json.dumps(record, indent=2) + "\n"
    if file.exists() and file.read_text() != data:
        raise ValueError("record mismatch")
    file.write_text(data)
    print("revalidated", file)


if __name__ == "__main__":
    register(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
