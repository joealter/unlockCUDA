"""Regenerate all ports or verify they match the standalone compiler."""

from pathlib import Path
import hashlib, argparse, subprocess, sys, tempfile, json

root = Path(__file__).resolve().parent


def run(upstream, write=False):
    manifest = json.loads((root / "upstream.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        for entry, task in json.loads((root / "operations.json").read_text()).items():
            # The optional fused variant is authored separately.
            if task == "fused":
                continue
            item = manifest[entry]
            source = upstream / item["file"]
            if hashlib.sha256(source.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError(f"Unexpected revision of {source}")
            lines = source.read_text().splitlines()
            src = Path(tmp) / "input.cu"
            src.write_text("\n".join(lines[item["start"] - 1 : item["end"]]) + "\n")
            for target, ext in [
                ("OpenCL", ".cl"),
                ("Vulkan", ".comp"),
                ("CPU", ".cpp"),
            ]:
                dest = root / target / (entry + ext)
                artifact = Path(tmp) / ("export" + ext)
                options = [] if task == "fused" else ["--elementwise"]
                subprocess.run(
                    [
                        sys.executable,
                        "-S",
                        root.parent / "ucc.pyz",
                        *options,
                        "-c",
                        src,
                        "-o",
                        artifact,
                    ],
                    check=True,
                )
                header = (
                    dest.read_text().split("*/", 1)[0]
                    + "*/\n// Adapted by Unlock CUDA. See adjacent README.md.\n"
                )
                data = header + artifact.read_text()
                if write:
                    dest.write_text(data)
                elif data != dest.read_text():
                    raise ValueError(str(dest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("upstream", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    run(args.upstream, args.write)
