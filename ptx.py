"""Experimental PTX frontend for disjoint float32 maps and 64-lane exchanges."""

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


def lift(text, *, alternate=False):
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
    shared = None
    tile_index = 0
    phase = "empty"
    steps = 0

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
            "valid": "pred",
            "test": "pred",
            "uniform": "pred",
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
        nonlocal returned, stored, target, shared, phase, tile_index
        if stored and not returned and shared and line == "ret":
            returned = True
            return
        tile = re.fullmatch(rf"\.shared\s+\.align\s+4\s+\.b8\s+({ID})\[256\]", line)
        if tile and not types and not shared and tile[1] not in params:
            shared = tile[1]
            return
        if shared and line == "bar.sync 0" and not stored:
            if phase not in ("written", "read"):
                raise ValueError("misplaced barrier")
            phase = "ready" if phase == "written" else "empty"
            # The following stage writes a different tile. Its producer
            # barrier also protects the previous tile before reuse.
            if alternate and phase == "empty":
                tile_index ^= 1
            else:
                out.append("__syncthreads();")
            return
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
        if branch and target is None and not shared:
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
        pred = None
        if op.startswith("@"):
            pred = op[1:]
            value(pred, "valid")
            if not shared:
                raise ValueError("predicated memory requires workgroup")
            op, dst = dst.split()
            if op not in ("ld.global.f32", "st.global.f32"):
                raise ValueError("unsupported predication")
        if op == "mov.u32" and shared and a == [shared]:
            put(dst, "tile")
        elif op == "mov.u32" and len(a) == 1 and a[0].isdigit() and int(a[0]) <= 64:
            put(dst, "constant", int(a[0]))
        elif op in ("shl.b32", "add.u32") and len(a) == 2 and a[1].isdigit():
            x, imm = a
            if (
                op == "shl.b32"
                and imm == "2"
                and values.get(x, (None,))[0] in ("lane", "peer")
            ):
                put(dst, "bytes", values[x][1] or 0)
            else:
                v = value(x, "constant")
                if imm != "1":
                    raise ValueError("only unit increments or doubling")
                if v >= 64:
                    raise ValueError("counter limit")
                put(dst, "constant", v * 2 if op == "shl.b32" else v + 1)
        elif op == "setp.lt.u32":
            x, y = a
            if y.isdigit() and int(y) <= 64:
                put(dst, "uniform", value(x, "constant") < int(y))
            else:
                value(x, "index")
                value(y, "len")
                put(dst, "valid")
        elif op == "xor.b32" and shared:
            x, y = a
            value(x, "lane")
            mask = value(y, "constant")
            if not 0 < mask < 64:
                raise ValueError("peer outside block")
            put(dst, "peer", mask)
        elif op == "add.u32" and shared:
            base, delta = a
            value(base, "tile")
            put(dst, "slot", value(delta, "bytes"))
        elif op in ("ld.shared.f32", "st.shared.f32") and shared:
            [arg] = a
            store = op.startswith("st")
            token = dst if store else arg
            if not re.fullmatch(r"\[%\w+\]", token):
                raise ValueError("expected shared address")
            mask = value(token[1:-1], "slot")
            scratch = "scratchB" if tile_index else "scratch"
            if store:
                if mask or phase != "empty":
                    raise ValueError("unsafe shared store")
                out.append(f"{scratch}[lane] = {operand(arg)};")
                phase = "written"
            else:
                if phase != "ready":
                    raise ValueError("shared load needs barrier")
                emit(dst, f"{scratch}[lane ^ {mask}]")
                phase = "read"
        elif op == "setp.lt.f32":
            x, y = map(operand, a)
            put(dst, "test", f"({x} < {y})")
        elif op == "selp.f32":
            x, y, p = a
            emit(dst, f"{value(p,'test')} ? {operand(x)} : {operand(y)}")
        elif op in ("ld.param.u64", "ld.param.u32"):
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
        elif op == "ld.global.f32" and (target or pred):
            [src] = a
            j = address(src)
            if j >= count:
                raise ValueError("cannot read output")
            emit(
                dst,
                f"i < n ? src{j}[i] : {value(dst,'float')}" if pred else f"src{j}[i]",
            )
        elif op == "st.global.f32" and (target or pred):
            [src] = a
            if address(dst) != count:
                raise ValueError("last pointer must be sole output")
            out.append(("if (i < n) " if pred else "") + f"dst[i] = {operand(src)};")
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
    pc = 0
    labels = {}
    while pc < len(statements):
        steps += 1
        if steps > 4096:
            raise ValueError("instruction expansion limit")
        line = statements[pc].strip()
        num = pc + 1
        label = re.fullmatch(rf"({ID})\s*:\s*(.+)", line, re.S)
        if label and label[1] != target:
            name, line = label.groups()
            if name in labels and labels[name] != pc:
                raise ValueError("duplicate label")
            labels[name] = pc
        jump = re.fullmatch(rf"@(%\w+)\s+bra\s+({ID})", line)
        if jump and jump[2] in labels:
            if stored or returned or phase != "empty":
                raise ValueError("invalid loop boundary")
            if value(jump[1], "uniform"):
                pc = labels[jump[2]]
                continue
        else:
            try:
                instruction(line.strip())
            except ValueError as e:
                raise ValueError(f"PTX statement {num}: {e}") from e
        pc += 1
    if phase != "empty":
        raise ValueError("unfinished barrier sequence")
    if not (stored and returned):
        raise ValueError("missing guarded store or labeled return")
    inputs = ", ".join(f"const float *src{i}" for i in range(count))
    if shared:
        extra = "__shared__ float scratchB[64];" if alternate else ""
        return f"""__global__ void ptx_kernel({inputs}, float *dst, int n) {{
    __shared__ float scratch[64];{extra}
    int lane = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    """ + "\n    ".join(out) + "\n}\n"
    return f"""__global__ void ptx_kernel({inputs}, float *dst, int n) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {{
        """ + "\n        ".join(out) + "\n    }\n}\n"


def compile_ptx(text, target, width, *, optimize=True):
    src = lift(text, alternate=optimize)
    group = "__shared__" in src
    if group and (target == "cpu" or width != 64):
        raise ValueError("PTX shared storage requires a 64-lane GPU backend")
    if target == "cpu":
        return "#include <cmath>\n" + parallel(src, width).replace("fma(", "std::fma(")
    code = lower(src, target, width, workgroup=group, local_only=group and optimize)
    if target == "vk":
        return re.sub(r"\bfloat (v\d+) =", r"precise float \1 =", code)
    return "#pragma OPENCL FP_CONTRACT OFF\n" + code

def subgroup_glsl(code):
    """Specialize validated 64-lane exchanges for Vulkan 1.1 compute."""
    # Vulkan need not assign consecutive local IDs to a subgroup. Give
    # each invocation a logical PTX lane based on its subgroup coordinates
    # only if all subgroups are full. Otherwise retain local IDs and tiles.
    code = code.replace("#version 450", """#version 450
#extension GL_KHR_shader_subgroup_shuffle : require""")
    code = code.replace("int lane = int(gl_LocalInvocationID.x);", """bool fullGroups = gl_NumSubgroups * gl_SubgroupSize == 64u;
    int lane = fullGroups ? int(gl_SubgroupID * gl_SubgroupSize + gl_SubgroupInvocationID)
                          : int(gl_LocalInvocationID.x);""")
    code = code.replace("int(gl_GlobalInvocationID.x)", "int(gl_WorkGroupID.x) * 64 + lane")
    def exchange(m):
        tile, value, dst, mask = m.groups()
        return f"""precise float {dst};
    if (fullGroups && gl_SubgroupSize > {mask}u) {{
        {dst} = subgroupShuffleXor({value}, {mask}u);
    }} else {{
        {tile}[lane] = {value};
        barrier();
        {dst} = {tile}[lane ^ {mask}];
        barrier();
    }}"""
    # A skipped tile exchange cannot protect the previous tile, so keep
    # both barriers in each cross-subgroup exchange.
    pattern = (r"(scratchB?)\[lane\] = (v\d+);\s*barrier\(\);\s*"
               r"precise float (v\d+) = \1\[lane \^ (\d+)\];")
    result, count = re.subn(pattern, exchange, code)
    if not count or count != code.count("barrier();"):
        raise ValueError("unsupported subgroup exchange sequence")
    return result
