"""Working-set sweep and standalone SVG chart, standard library only."""

from statistics import median
from html import escape

# Multiples of three MiB allow both kernel layouts to use whole workgroups.
MIB = (24, 48, 60, 63, 66, 72, 96, 120, 126, 132, 144, 192)


def lengths(inputs):
    return tuple(m * 2**20 // (16 * (inputs + 1) * 4) for m in MIB)


def plot(rows, path):
    colors = {"cuda": "#087655", "vulkan": "#3555c6", "opencl": "#bd4e13"}
    keys = [k for k in colors if k in rows[0]]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 790" font-family="sans-serif" fill="#152841" font-size="14">',
        '<rect width="100%" height="100%" fill="#f7f9fc"/>',
    ]

    def label(x, y, s, size=14, color="#152841", anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    label(44, 42, "PTX throughput by working set", 26)
    label(
        44,
        70,
        rows[0]["vulkan"]["device"]
        + "  ·  "
        + str(max(r["round"] for r in rows))
        + " rounds  ·  144 dispatches per interval",
    )
    for i, key in enumerate(keys):
        label(773 + 110 * i, 42, key.upper(), 16, colors[key])
    for j, name in enumerate(("energy", "blocksum")):
        data = [r for r in rows if r["kernel"] == name]

        def speed(row, key):
            return row["n"] / row[key]["host_mean_us"] / 1000

        top = max(speed(r, key) for r in data for key in keys) * 1.06
        for col, slots in enumerate((8, 16)):
            x0, y0 = 82 + 530 * col, 135 + 296 * j
            group = [r for r in data if r["slots"] == slots]
            xs = sorted({r["working_set_mib"] for r in group})

            def x(m):
                return x0 + 440 * m / 192

            def y(v):
                return y0 + 210 * (1 - v / top)

            label(x0, y0 - 21, f"{name}  /  {slots} buffers", 18)
            for t in range(5):
                yy = y(top * t / 4)
                svg.append(f'<path d="M{x0} {yy}h440" stroke="#d0dae7"/>')
                label(x0 - 9, yy + 4, f"{top*t/4:.1f}", 12, anchor="end")
            for m in (0, 32, 64, 96, 128, 160, 192):
                label(x(m), y0 + 230, m, 12, anchor="middle")
            svg.append(
                f'<path d="M{x(64)} {y0}v210" stroke="#657a97" stroke-dasharray="4 4"/>'
            )
            series = {key: [] for key in keys}
            print("PASS", name, slots, "slots | MiB |", *keys, "(G elements/s)")
            for m in xs:
                samples = [r for r in group if r["working_set_mib"] == m]
                values = []
                for key in keys:
                    v = median(speed(r, key) for r in samples)
                    values.append(f"{v:6.2f}")
                    series[key].append(f"{x(m)},{y(v)}")
                    svg.append(
                        f'<circle cx="{x(m)}" cy="{y(v)}" r="3" fill="{colors[key]}"><title>{key} · {samples[0]["n"]} elements · {m:g} MiB · {v:.2f} G/s</title></circle>'
                    )
                print(f"{m:6g}", *values)
            for key, points in series.items():
                svg.append(
                    f'<polyline points="{" ".join(points)}" fill="none" stroke="{colors[key]}" stroke-width="2"/>'
                )
    label(
        44,
        725,
        "Horizontal axis   Active input and output data (MiB)      ·      Vertical axis   Median billion elements per second (host timing)",
    )
    label(
        44,
        754,
        "Dashed line   64 MiB reference only. Hover over a point for its element count and throughput.",
    )
    with path.open("x") as f:
        f.write("\n".join(svg + ["</svg>"]))


def share(rows, path):
    """Write only aggregate measurements from the in-process sweep."""
    import re, sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "validation"))
    from community import device_label

    lines = [
        "# Unlock CUDA PTX "
        + ("tuning" if "candidate" in rows[0] else "sweep")
        + " v1",
        "",
        "144 dispatches per interval. Median host microseconds per dispatch.",
        "",
        "|Backend|Device and driver|Kernel|Variant|Elements|Slots|MiB|Rounds|Median us|",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    groups = {}
    for row in rows:
        for backend in ("cuda", "vulkan", "opencl"):
            if backend not in row:
                continue
            data = row[backend]
            label = device_label(data["device"] + "\t1")
            if backend == "opencl" and re.fullmatch(r"[0-9.]{1,32}", data["driver"]):
                label += " " + data["driver"]
            mode = "native" if backend == "cuda" else row["translation"]
            if data.get("mode") == "shuffle144":
                mode = "subgroup"
            if backend == "vulkan":
                mode += " " + (
                    "staged"
                    if data["staged"]
                    else "local" if data["device_local"] else "nonlocal"
                )
            key = (
                backend,
                label,
                row["kernel"],
                mode,
                row["n"],
                row["slots"],
                row["working_set_mib"],
            )
            groups.setdefault(key, []).append(data["host_mean_us"])
    for key, vals in sorted(groups.items()):
        lines.append(
            "|" + "|".join(map(str, key)) + f"|{len(vals)}|{median(vals):.4f}|"
        )
    with path.open("x") as out:
        out.write("\n".join(lines) + "\n")
    print("Local preview only:", path)
    print("Review before sharing. GitHub issues and your account name are public.")
    print(
        "Optional: paste the Markdown into https://github.com/joealter/unlockCUDA/issues/new?title=PTX%20benchmark"
    )
