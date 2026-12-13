"""Rebuild the two shader translations from the pinned external CUDA samples."""

import hashlib
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
REV = "0ec046d5e99d7214cc8e9fbac2cc1e66f3019878"
FETCH = f"https://raw.githubusercontent.com/NVIDIA/cuda-samples/{REV}/cpp/"
FILES = {
    "5_Domain_Specific/fluidsGL/fluidsGL_kernels.cu": "956da01211dfc88e486fa7f86399d445d010dafab1124f77f42fb19cf01360dc",
    "8_Platform_Specific/Tegra/fluidsGLES/fluidsGLES_kernels.cu": "8bd610a15e5a462a3517c7ffaff34239b58e3bc79e9929ca4f005f3c5f3d4099",
}


def original(root):
    functions = []
    for name, digest in FILES.items():
        src = (root / "cpp" / name).read_text(encoding="utf-8")
        if hashlib.sha256(src.encode()).hexdigest() != digest:
            raise ValueError("Sample changed: " + name)
        functions.append(
            re.search(r"__global__ void diffuseProject_k.*?\n}", src, re.S)[0]
        )
    if functions[0] != functions[1]:
        raise ValueError("NVIDIA kernels no longer match")
    return src.split("*/", 1)[0] + "*/\n", functions[0]


def translate(root, backend):
    notice, kernel = original(root)
    # Specialize the launch for CPADW=257 and DIM=512. One lane per Fourier bin.
    math = (
        kernel.split("// Compute the index", 1)[1]
        .split("int iix =", 1)[1]
        .split("vx[fj] =", 1)[0]
    )
    math = "                int iix =" + math
    math = re.sub(r"//[^\n]*", "", math)
    math = "\n".join(
        "    " + line[16:].rstrip()
        for line in math.splitlines()
        if line.strip() and line.startswith("                ")
    )
    body = """
    int gtidx = j % 257, fi = j / 257, dy = 512;
    float visc = 0.0025f, dt = 0.09f;
    int baseIndex = 4*j;
    float xr=d[baseIndex], xi=d[baseIndex+1], yr=d[baseIndex+2], yi=d[baseIndex+3];
"""
    for old, new in zip(
        ("xterm.x", "xterm.y", "yterm.x", "yterm.y"), ("xr", "xi", "yr", "yi")
    ):
        math = math.replace(old, new)
    if backend == "vk":
        math = math.replace("(float)(", "float(")
        index = math.index("float kk")
        math = math[:index] + re.sub(r"\b(iix|iiy)\b", r"float(\1)", math[index:])

        head = """#version 450
layout(local_size_x=64) in;
layout(set=0,binding=0,std430) buffer Storage {float d[];};
layout(push_constant) uniform Params {int n;};
void main(){
    int j=int(gl_GlobalInvocationID.x);"""
    else:
        head = """__kernel void execute(__global float *d,int n){
    int j=(int)get_global_id(0);"""
    return (
        notice
        + "// Adapted from NVIDIA fluidsGL and fluidsGLES diffuseProject_k. Fixed 512-square domain.\n"
        + head
        + """
    if(j>=n/4) return;
"""
        + body
        + math
        + """
    d[n+baseIndex]=xr; d[n+baseIndex+1]=xi;
    d[n+baseIndex+2]=yr; d[n+baseIndex+3]=yi;
}
"""
    )


if __name__ == "__main__":
    for backend, ext in (("cl", "cl"), ("vk", "comp")):
        (HERE / ("project." + ext)).write_text(translate(Path(sys.argv[1]), backend))
