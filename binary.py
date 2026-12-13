"""Restricted CUDA device image importer. Never launches the supplied binary."""

import argparse, re, struct, math
from pathlib import Path
from unlock import command
from translate import lower


def unpack_float(h):
    v = struct.unpack(">f", bytes.fromhex(h))[0]
    if not math.isfinite(v):
        raise ValueError("non-finite literal")
    return repr(v) + "f"


def normalize(text, kind):
    if kind == "sass":
        if text.count("Function :") != 1 or "code for sm_80" not in text:
            raise ValueError("expected one sm_80 function")
        return "\n".join(
            " ".join(x.split())
            for x in re.findall(r"/\*[0-9a-fA-F]+\*/\s*([^/;]+);", text)
        )
    if (
        text.count(".entry ") != 1
        or ".target sm_80" not in text
        or ".version 8.7" not in text
    ):
        raise ValueError("expected one PTX 8.7 sm_80 entry")
    body = text.split(".entry ")[1]
    symbol = body[: body.index("(")].strip()
    return " ".join(body.replace(symbol, "KERNEL").split())


def lift(text, kind):
    normalized = normalize(text, kind)
    for signature in sorted(Path(__file__).with_name("patterns").glob("*." + kind)):
        pattern = signature.read_text().strip()
        if signature.stem == "add":
            token = "add.f32" if kind == "ptx" else "FADD"
            match = re.fullmatch(
                re.escape(pattern).replace(
                    re.escape(token),
                    r"(add\.f32|mul\.f32)" if kind == "ptx" else "(FADD|FMUL)",
                ),
                normalized,
            )
            if not match:
                continue
            op = "+" if match[1] == token else "*"
            params = "const float *x, const float *y"
            expr = "x[i] " + op + " y[i]"
        else:
            if kind == "ptx":
                regex = re.escape(pattern)
                for literal in ["3FC00000", "BE800000"]:
                    regex = regex.replace(literal, "([0-9a-fA-F]{8})")
                match = re.fullmatch(regex, normalized)
                if not match:
                    continue
                a, b = map(unpack_float, match.groups())
            else:
                if normalized != pattern:
                    continue
                a, b = "1.5f", "-0.25f"
            params = "const float *x"
            expr = f"x[i] * {a} + ({b})"
        return f"""__global__ void recovered({params}, float *out, int n) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = {expr};
}}
"""
    raise ValueError("unsupported instruction sequence, no port emitted")


def recover(file, out):
    out.mkdir(parents=True)
    if file.suffix == ".ptx":
        text = file.read_text()
    else:
        text = command(["cuobjdump", "-ptx", file.resolve()])[0].decode()
    kind = "ptx" if ".entry " in text else "sass"
    if kind == "sass":
        if file.suffix == ".ptx":
            raise ValueError("expected PTX entry")
        text = command(["cuobjdump", "-sass", file.resolve()])[0].decode()
    (out / ("inspection." + kind)).write_text(text)
    src = lift(text, kind)
    (out / "recovered.cu").write_text(src)
    for t, ext in [("cl", "cl"), ("vk", "comp")]:
        (out / ("recovered." + ext)).write_text(lower(src, t, 64))
    from translate import parallel

    (out / "recovered.cpp").write_text(parallel(src, 64))
    print(file, kind, "->", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    recover(args.binary, args.out)
