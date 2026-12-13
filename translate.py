"""Small, deliberately constrained CUDA frontend."""

import re


def parse(src, *, workgroup=False):
    src = re.sub(r"//[^\n]*|/\*.*?\*/", "", src, flags=re.S)
    m = re.fullmatch(
        r'\s*(?:extern\s+"C"\s+)?__global__\s+void\s+(\w+)\s*\(([^()]*)\)\s*\{(.*)\}\s*',
        src,
        re.S,
    )
    if not m:
        raise ValueError("expected one CUDA kernel")
    name, args, body = m.groups()
    args = [s.strip() for s in args.split(",")]
    patterns = [r"const\s+float\s*\*\s*(\w+)"] * (len(args) - 2) + [
        r"float\s*\*\s*(\w+)",
        r"int\s+(\w+)",
    ]
    if len(args) not in (3, 4) or not all(
        re.fullmatch(p, a) for p, a in zip(patterns, args)
    ):
        raise ValueError(
            "expected one or two const float inputs, float output, int length"
        )
    if workgroup:
        check = re.sub(r"__shared__\s+float\s+\w+\s*\[64\]\s*;", "", body)
        check = re.sub(r"__syncthreads\s*\(\s*\)\s*;", "", check)
        if re.search(
            r"__|#|\batomic|\bwarp|\bgridDim|\.[yz]\b|\b(while|do|return|break|continue|goto|switch)\b",
            check,
        ):
            raise ValueError("unsupported workgroup construct")
        # Only allow standalone barriers at kernel scope or inside braced loops.
        stack = []
        # Recognize the uniform loops used by the experimental CUDA fixtures.
        loops = {
            "for(intwidth=2;width<=64;width*=2)",
            "for(intstride=width/2;stride>0;stride/=2)",
            "for(intstride=1;stride<64;stride*=2)",
            "for(intstepSize=32;stepSize>0;stepSize/=2)",
            "for(intk=0;k<side;k+=8)",
            "for(intj=0;j<8;j++)",
        }

        def loop_marker(match):
            if re.sub(r"\s+", "", match[0]) not in loops:
                raise ValueError("unsupported workgroup loop")
            return "__uniform_loop"

        control = re.sub(r"\bfor\s*\([^()]*\)", loop_marker, body)
        prev = ""
        for part in re.split(r"([{};])", control):
            if part == "{":
                stack.append(prev.strip() == "__uniform_loop")
            elif part == "}":
                if not stack:
                    raise ValueError("unbalanced braces")
                stack.pop()
            elif "__syncthreads" in part:
                if not all(stack) or not re.fullmatch(
                    r"\s*__syncthreads\s*\(\s*\)\s*", part
                ):
                    raise ValueError("conditional barrier")
            prev = part
        if stack:
            raise ValueError("unbalanced braces")
    elif re.search(
        r"__|\batomic|\bwarp|\bgridDim|\.[yz]\b|#|\b(?:for|while|do)\b", body
    ):
        raise ValueError("unsupported CUDA construct")
    return name, [re.fullmatch(p, a)[1] for p, a in zip(patterns, args)], body


def lower(src, target, w, *, workgroup=False, local_only=False):
    if workgroup and (w != 64 or target not in ("cl", "vk")):
        raise ValueError("workgroups require 64 lanes and OpenCL or Vulkan")
    name, args, body = parse(src, workgroup=workgroup)
    storage = ""
    if workgroup:
        decl = r"__shared__\s+float\s+(\w+)\s*\[64\]\s*;"
        if target == "vk":
            storage = "".join(
                f"shared float {v}[64];\n" for v in re.findall(decl, body)
            )
            body = re.sub(decl, "", body)
            body = body.replace("(int)sqrt((float)n)", "int(sqrt(float(n)))")
        else:
            body = re.sub(decl, r"__local float \1[64];", body)
        barrier = (
            "barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);"
            if target == "cl"
            else "memoryBarrierBuffer(); barrier();"
        )
        if local_only:
            # Only the PTX frontend proves lane-private global access.
            barrier = "barrier(CLK_LOCAL_MEM_FENCE);" if target == "cl" else "barrier();"
        body = re.sub(r"__syncthreads\s*\(\s*\)\s*;", barrier, body)
    n = args[-1]
    if target == "cpu":
        call = ",".join(f"d+{j}*n" for j in range(len(args) - 1))
        return (
            """
#define __global__
struct Dim {int x;};
Dim threadIdx,blockIdx,blockDim;
"""
            + src
            + f"""
void run(float *d,int n){{
    blockDim.x={w};
    for(int i=0;i<((n+{w}-1)/{w})*{w};++i){{
        threadIdx.x=i%{w}; blockIdx.x=i/{w};
        {name}({call},n);
    }}
}}
"""
        )
    body = body.replace(
        " = blockIdx.x * blockDim.x + threadIdx.x;",
        (
            " = (int)get_global_id(0);"
            if target == "cl"
            else " = int(gl_GlobalInvocationID.x);"
        ),
    )
    ids = (
        ("get_local_id(0)", "get_group_id(0)", "get_local_size(0)")
        if target == "cl"
        else ("gl_LocalInvocationID.x", "gl_WorkGroupID.x", "gl_WorkGroupSize.x")
    )
    for token, value in zip(("threadIdx", "blockIdx", "blockDim"), ids):
        body = re.sub(
            r"\b" + token + r"\.x\b",
            "int(" + value + ")" if target == "vk" else "(int)" + value,
            body,
        )
    for j, arg in enumerate(args[:-1]):
        body = re.sub(
            r"\b" + arg + r"\s*\[([^\[\]]+)\]",
            lambda m: f"ucdata[{j}*{n}+({m[1]})]",
            body,
        )
    if target == "cl":
        head = f"__kernel void execute(__global float *ucdata,int {n}){{"
    else:
        head = f"""#version 450
layout(local_size_x={w}) in;
layout(set=0,binding=0,std430) buffer Storage {{ float ucdata[]; }};
layout(push_constant) uniform Params {{ int {n}; }};
{storage}void main(){{"""
    return head + body + "}\n"


def parallel(src, w):
    """Generate an independent C ABI, using plain C++17 worker threads."""
    name, args, body = parse(src)
    params = ", ".join(
        ("const " if i < len(args) - 2 else "") + "float *" + arg
        for i, arg in enumerate(args[:-1])
    )
    n = args[-1]
    body = body.replace(" = blockIdx.x * blockDim.x + threadIdx.x;", " = uc_i;")
    for k, v in [
        ("blockIdx.x", f"(uc_i/{w})"),
        ("threadIdx.x", f"(uc_i%{w})"),
        ("blockDim.x", str(w)),
    ]:
        body = body.replace(k, v)
    return f"""#include <thread>
#include <vector>
#include <algorithm>
// Valid length range 1 through 16777216. Buffers must not overlap.
extern "C" void {name}({params}, int {n}) {{
    if ({n}<1 || {n}>16777216) return;
    const int workers=std::min({{int(std::max(1u,std::thread::hardware_concurrency())),16,1+({n}-1)/16384}});
    auto one=[&](int uc_i) {{
        {body}
    }};
    auto chunk=[&](int j){{
        for (int k=j*{n}/workers;k<(j+1)*{n}/workers;++k) one(k);
    }};
    std::vector<std::thread> pool;
    for(int j=1;j<workers;++j) pool.emplace_back(chunk,j);
    chunk(0);
    for(auto &worker:pool) worker.join();
}}
"""


def elementwise(src):
    """Opt-in float32 specialization for guarded, independent maps only."""
    clean = re.sub(r"//[^\n]*|/\*.*?\*/", "", src, flags=re.S).strip()
    if clean.startswith("template<typename T>"):
        clean = re.sub(r"\bT\b", "float", clean[len("template<typename T>") :]).strip()
    m = re.fullmatch(
        r'(?:extern\s+"C"\s+)?__global__\s+void\s+(\w+)\s*\(([^()]*)\)\s*\{(.*)\}',
        clean,
        re.S,
    )
    if not m:
        raise ValueError("expected one isolated elementwise kernel")
    name, params, body = m.groups()
    args = params.split(",")
    length = re.fullmatch(r"\s*int\s+(\w+)\s*", args.pop())
    pointers = [re.fullmatch(r"\s*(const\s+)?float\s*\*\s*(\w+)\s*", a) for a in args]
    if not length or len(args) not in (2, 3) or not all(pointers):
        raise ValueError("expected float pointers followed by int length")
    n = length[1]
    names = [p[2] for p in pointers]
    compact = re.sub(r"\s+", "", body)
    index = r"(?:blockIdx\.x\*blockDim\.x\+threadIdx\.x|blockDim\.x\*blockIdx\.x\+threadIdx\.x|threadIdx\.x\+blockIdx\.x\*blockDim\.x)"
    direct = re.fullmatch(
        r"int(\w+)=" + index + r";if\(\1<" + n + r"\)(\{?)([^{};]+);(\}?)", compact
    )
    grid = re.fullmatch(
        r"(?:constunsignedint|size_t)tid="
        + index
        + r";(size_tstride=gridDim\.x\*blockDim\.x;)?for\((?:size_t|int)i=tid;i<"
        + n
        + r";i\+=(stride|gridDim\.x\*blockDim\.x)\)\{([^{};]+);\}",
        compact,
    )
    if direct and bool(direct[2]) == bool(direct[4]):
        idx, store = direct[1], direct[3]
    elif grid and bool(grid[1]) == (grid[2] == "stride"):
        idx, store = "i", grid[3]
    else:
        raise ValueError("unrecognized index or loop bounds")
    if len(set([*names, n, idx])) != len(names) + 2:
        raise ValueError("ambiguous names")
    parts = store.split("=")
    if len(parts) != 2:
        raise ValueError("expected one assignment")
    lhs, rhs = parts
    outputs = [p[2] for p in pointers if not p[1] and lhs == p[2] + "[" + idx + "]"]
    if len(outputs) != 1:
        raise ValueError("expected one writable output")
    out = outputs[0]
    inputs = [v for v in names if v != out]
    reads = [v + "[" + idx + "]" for v in inputs]
    allowed = {a + op + b for a in reads for b in reads for op in ("+", "-", "*")}
    allowed.update(a + "*-1" for a in reads)
    if rhs not in allowed:
        raise ValueError("unsupported expression or alias")
    params = ", ".join("const float *" + v for v in inputs)
    return f"""__global__ void {name}({params}, float *{out}, int {n}) {{
    int {idx} = blockIdx.x * blockDim.x + threadIdx.x;
    if ({idx} < {n}) {lhs} = {rhs};
}}
"""
