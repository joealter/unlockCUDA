"""Experimental instruction frontend for single-entry, disjoint float32 maps."""

import math
import re
import struct
from translate import lower, parallel

ID = r"[A-Za-z_$][A-Za-z0-9_$]*"


def literal(token):
    if re.fullmatch("0[fF][0-9A-Fa-f]{8}", token):
        x = struct.unpack(">f", bytes.fromhex(token[2:]))[0]
        if math.isfinite(x):
            return "(" + repr(x) + "f)"
    raise ValueError("expected finite binary32 immediate or float register")


def lift(text):
    """Track index and pointer provenance symbolically. Only emit float temporaries."""
    clean = re.sub(r"//[^\n]*|/\*.*?\*/", " ", text, flags=re.S)
    header = re.fullmatch(
        r"\s*\.version\s+[89]\.\d+\s+\.target\s+sm_\d+[af]?\s+\.address_size\s+64\s+"
        rf"(?:\.visible\s+)?\.entry\s+{ID}\s*\(([^()]*)\)\s*\{{([^{{}}]*)\}}\s*",
        clean,
    )
    if not header:
        raise ValueError("expected a single 64-bit PTX 8.x/9.x entry")
    args = header[1].split(",")
    if len(args) not in (3, 4):
        raise ValueError("expected one or two inputs, output, length")
    params = {}
    for j, arg in enumerate(args):
        bits = 32 if j == len(args) - 1 else 64
        m = re.fullmatch(rf"\s*\.param\s+\.u{bits}\s+({ID})\s*", arg)
        if not m or m[1] in params:
            raise ValueError("expected distinct u64 pointers then u32 length")
        params[m[1]] = ("len", None) if bits == 32 else ("ptr", j)
    count = len(args) - 2
    types = {}
    values = {
        "%tid.x": ("lane", None),
        "%ctaid.x": ("block", None),
        "%ntid.x": ("width", None),
    }
    out = []
    target = None
    returned = stored = False

    def value(name, kind):
        if name not in values or values[name][0] != kind:
            raise ValueError(f"expected {kind} at {name}")
        return values[name][1]

    def put(name, kind, data=None):
        typ = {
            "ptr": "b64",
            "addr": "b64",
            "offset": "b64",
            "float": "f32",
            "guard": "pred",
        }.get(kind, "b32")
        if types.get(name) != typ:
            raise ValueError(f"expected declared {typ} register {name}")
        values[name] = (kind, data)

    def address(token):
        if not token.startswith("[") or not token.endswith("]"):
            raise ValueError("expected bracketed address")
        return value(token[1:-1].strip(), "addr")

    def operand(token):
        return value(token, "float") if token.startswith("%") else literal(token)

    def emit(dst, expr):
        temp = f"v{len(out)}"
        put(dst, "float", temp)
        out.append(f"float {temp} = {expr};")

    def instruction(line):
        nonlocal returned, stored, target
        if returned:
            raise ValueError("instruction after return")
        decl = re.fullmatch(r"\.reg\s+\.(pred|b32|b64|f32)\s+(%\w+)(?:<(\d+)>)?", line)
        if decl:
            n = int(decl[3] or 1)
            if not 0 < n <= 1024 or len(types) + n > 4096:
                raise ValueError("register limit")
            for i in range(n):
                name = decl[2] + (str(i) if decl[3] else "")
                if name in types:
                    raise ValueError("duplicate register")
                types[name] = decl[1]
            return
        branch = re.fullmatch(rf"@(%\w+)\s+bra\s+({ID})", line)
        if branch and target is None:
            value(branch[1], "guard")
            target = branch[2]
            return
        if target and re.fullmatch(re.escape(target) + r"\s*:\s*ret", line):
            returned = True
            return
        parts = line.split(None, 1)
        if len(parts) != 2 or stored:
            raise ValueError("unexpected instruction or exit label")
        op = parts[0]
        dst, *a = [s.strip() for s in parts[1].split(",")]
        if op in ("ld.param.u64", "ld.param.u32"):
            [src] = a
            param = re.fullmatch(rf"\[\s*({ID})\s*\]", src)
            if not param or param[1] not in params:
                raise ValueError("unknown parameter")
            kind, j = params[param[1]]
            if (kind == "ptr") != op.endswith("64"):
                raise ValueError("wrong load width")
            put(dst, kind, j)
        elif op in ("mov.u32", "mov.b32"):
            [src] = a
            if src not in values or values[src][0] not in (
                "block",
                "width",
                "lane",
                "len",
                "index",
            ):
                raise ValueError("invalid coordinate")
            put(dst, *values[src])
        elif op in ("mad.lo.s32", "mad.lo.u32"):
            x, y, z = a
            if {values.get(x, (None,))[0], values.get(y, (None,))[0]} != {
                "block",
                "width",
            }:
                raise ValueError("unsupported grid calculation")
            value(z, "lane")
            put(dst, "index")
        elif op in ("setp.ge.s32", "setp.ge.u32"):
            i, n = a
            value(i, "index")
            value(n, "len")
            put(dst, "guard")
        elif op == "cvta.to.global.u64":
            [src] = a
            put(dst, "ptr", value(src, "ptr"))
        elif op in ("mul.wide.s32", "mul.wide.u32"):
            i, scale = a
            value(i, "index")
            if scale != "4":
                raise ValueError("unsupported stride")
            put(dst, "offset")
        elif op in ("add.s64", "add.u64"):
            x, y = a
            if values.get(x, (None,))[0] == "offset":
                x, y = y, x
            value(y, "offset")
            put(dst, "addr", value(x, "ptr"))
        elif op == "ld.global.f32" and target:
            [src] = a
            j = address(src)
            if j >= count:
                raise ValueError("cannot read output")
            emit(dst, f"src{j}[i]")
        elif op == "st.global.f32" and target:
            [src] = a
            if address(dst) != count:
                raise ValueError("last pointer must be sole output")
            out.append(f"dst[i] = {operand(src)};")
            stored = True
        elif re.fullmatch(r"(add|mul|sub)(\.rn)?\.f32", op):
            x, y = map(operand, a)
            symbol = {"add": "+", "mul": "*", "sub": "-"}[op.split(".")[0]]
            emit(dst, f"{x} {symbol} {y}")
        elif op == "fma.rn.f32":
            x, y, z = map(operand, a)
            emit(dst, f"fma({x}, {y}, {z})")
        elif op == "neg.f32":
            [x] = a
            emit(dst, "-" + operand(x))
        elif op == "mov.f32":
            [x] = a
            emit(dst, operand(x))
        else:
            raise ValueError(f"unsupported or unguarded instruction {op}")

    statements = header[2].split(";")
    if statements.pop().strip():
        raise ValueError("missing final semicolon")
    for num, line in enumerate(statements, 1):
        try:
            instruction(line.strip())
        except ValueError as e:
            raise ValueError(f"PTX statement {num}: {e}") from e
    if not (stored and returned):
        raise ValueError("missing guarded store or labeled return")
    inputs = ", ".join(f"const float *src{i}" for i in range(count))
    return f"""__global__ void ptx_kernel({inputs}, float *dst, int n) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {{
        """ + "\n        ".join(out) + "\n    }\n}\n"


def compile_ptx(text, target, width):
    src = lift(text)
    if target == "cpu":
        return "#include <cmath>\n" + parallel(src, width).replace("fma(", "std::fma(")
    code = lower(src, target, width)
    if target == "vk":
        return re.sub(r"\bfloat (v\d+) =", r"precise float \1 =", code)
    return "#pragma OPENCL FP_CONTRACT OFF\n" + code
