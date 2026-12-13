"""Small, deliberately constrained CUDA frontend."""

import re


def parse(src):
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
    if re.search(r"__|\batomic|\bwarp|\bgridDim|\.[yz]\b|#|\b(?:for|while|do)\b", body):
        raise ValueError("unsupported CUDA construct")
    return name, [re.fullmatch(p, a)[1] for p, a in zip(patterns, args)], body


def lower(src, target, w):
    name, args, body = parse(src)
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
void main(){{"""
    return head + body + "}\n"


def parallel(src, w):
    """Generate an independent C ABI, using plain C++17 worker threads."""
    name, args, body = parse(src)
    params = ", ".join(
        ("const " if i < len(args) - 2 else "") + "float *" + arg
        for i, arg in enumerate(args[:-1])
    )
    n = args[-1]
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
