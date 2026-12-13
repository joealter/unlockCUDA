"""Headless fluidsGL comparison. Requires NumPy only for this experiment."""

import argparse, ctypes, os, re, tempfile
from pathlib import Path
import numpy as np
from check import (
    HERE,
    FILES,
    FETCH,
    original,
    build,
    compile_kernel,
    command,
    translate,
)
from stages import shader, FIELDS


def samples(args, tmp):
    if args.samples:
        root = args.samples
    else:
        from urllib.request import urlopen

        root = tmp / "samples"
        for file in FILES:
            dest = root / "cpp" / file
            dest.parent.mkdir(parents=True, exist_ok=True)
            print("Fetching", FETCH + file, flush=True)
            with urlopen(FETCH + file, timeout=30) as r:
                dest.write_bytes(r.read(1000000))
    original(root)
    return root


def oracle(root, tmp):
    src = (root / "cpp" / next(iter(FILES))).read_text()
    kernels = re.findall(r"__global__ void \w+_k\(.*?\n}", src, re.S)
    if len(kernels) != 5:
        raise ValueError("Expected five sample kernels")
    cpp = tmp / "original.cpp"
    cpp.write_text(
        original(root)[0]
        + """
#include <cstddef>
#include <algorithm>
#define __global__
struct cData {float x,y;};
using cudaTextureObject_t=cData*;
struct Id {int x,y;} threadIdx,blockIdx,blockDim={64,4};
template<class T> T tex2D(cData *v,float x,float y){
 x=std::clamp(x-0.5f,0.f,511.f); y=std::clamp(y-0.5f,0.f,511.f);
 int a=int(x),b=int(y),e=std::min(a+1,511),f=std::min(b+1,511);
 float u=x-a,w=y-b;
 auto mix=[](T l,T r,float t){return T{l.x+t*(r.x-l.x),l.y+t*(r.y-l.y)};};
 return mix(mix(v[b*512+a],v[b*512+e],u),mix(v[f*512+a],v[f*512+e],u),w);
}
"""
        + "\n".join(kernels)
        + """
extern "C" void stage(int which,cData *v,cData *p,float *x,float *y){
 if(which==0){
   for(threadIdx.y=0;threadIdx.y<9;++threadIdx.y)
   for(threadIdx.x=0;threadIdx.x<9;++threadIdx.x)
    addForces_k(v,512,512,252,252,0.012f,-0.007f,4,512*sizeof(cData));
   return;
 }
 for(blockIdx.y=0;blockIdx.y<8;++blockIdx.y)
 for(blockIdx.x=0;blockIdx.x<8;++blockIdx.x)
 for(threadIdx.y=0;threadIdx.y<4;++threadIdx.y)
 for(threadIdx.x=0;threadIdx.x<64;++threadIdx.x){
   if(which==1)advectVelocity_k(v,x,y,512,514,512,0.09f,16,v);
   if(which==2)diffuseProject_k((cData*)x,(cData*)y,257,512,0.09f,0.0025f,16);
   if(which==3)updateVelocity_k(v,x,y,512,514,512,16,512*sizeof(cData));
   if(which==4)advectParticles_k(p,v,512,512,0.09f,16,512*sizeof(cData));
 }
}
"""
    )
    so = tmp / "original.so"
    command(
        [
            "g++",
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-shared",
            "-fno-strict-aliasing",
            cpp,
            "-o",
            so,
        ]
    )
    f = ctypes.CDLL(str(so)).stage
    f.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 4
    f.restype = None
    return f


def engine(tmp, root, backend):
    exe = (os.getenv("UCC_VK_RUNNER") if backend == "vk" else None) or build(
        tmp, backend
    )
    paths = {}
    for name in [*FIELDS, "forward", "inverse", "project"]:
        ext = ".cl" if backend == "cl" else ".comp"
        path = tmp / (name + ext)
        if name == "project":
            code = translate(root, backend)
            if code != (HERE / path.name).read_text():
                raise ValueError("Changed projection")
        else:
            code = original(root)[0] + shader(name, backend)
        path.write_text(code)
        paths[name] = compile_kernel(path, backend)
    devices = set()

    def dispatch(name, *inputs):
        n = inputs[0].nbytes // 4
        src = b"".join(a.tobytes() for a in inputs)
        payload = src + np.full(n + 64, np.nan, np.float32).tobytes()
        raw, log = command([exe, paths[name], str(n), "64", str(len(inputs))], payload)
        device = log.splitlines()[-1].split("\t")[0]
        if device not in devices:
            print(device, flush=True)
            devices.add(device)
        if (
            len(raw) != len(payload)
            or raw[: len(src)] != src
            or raw[-256:] != payload[-256:]
        ):
            raise ValueError(name + " guard failed")
        out = np.frombuffer(raw[len(src) : -256], inputs[0].dtype).reshape(
            inputs[0].shape
        )
        if not np.isfinite(out).all():
            raise ValueError(name + " nonfinite")
        return out

    return dispatch


def compare(label, a, b, limit):
    error = float(np.max(np.abs(a - b)))
    print(f"{label} {error:.3g}", end="  ", flush=True)
    if not error <= limit:
        raise ValueError(label + " exceeds " + str(limit))


def solve(root, tmp, backend, steps):
    ref = oracle(root, tmp)
    run = engine(tmp, root, backend)
    v = np.zeros((512, 512, 2), np.float32)
    p = (
        np.indices((512, 512), dtype=np.float32)[::-1].transpose(1, 2, 0).copy() + 0.5
    ) / 512
    initial_particles = p.copy()
    velocity, particles = v.copy(), p.copy()
    xy = np.zeros((2, 512, 514), np.float32)

    def stage(i):
        ref(i, v.ctypes.data, p.ctypes.data, xy[0].ctypes.data, xy[1].ctypes.data)

    for i in range(steps):
        print("Step", i + 1, "max absolute errors", flush=True)
        stage(0)
        velocity = run("force", velocity)
        compare("force", velocity, v, 2e-6)
        stage(1)
        adv = run("advect", velocity)
        compare("advection", adv, xy[:, :, :512].transpose(1, 2, 0), 2e-6)
        xy.view(np.complex64)[:] = np.fft.rfft2(xy[:, :, :512].astype(np.float64))
        z = adv.transpose(2, 0, 1).astype(np.complex64)
        spectrum = run("forward", run("forward", z))[:, :, :257]
        compare("FFT", spectrum, xy.view(np.complex64), 2e-4)
        stage(2)
        packed = spectrum.transpose(1, 2, 0).copy()
        projected = run("project", packed).transpose(2, 0, 1)
        compare("projection", projected, xy.view(np.complex64), 2e-4)
        xy[:, :, :512] = np.fft.irfft2(
            xy.view(np.complex64).astype(np.complex128), norm="forward"
        )
        stage(3)
        # Reconstruct omitted negative x frequencies with conjugate symmetry.
        full = np.concatenate(
            [projected, projected[:, (-np.arange(512)) % 512, 255:0:-1].conj()], axis=2
        )
        inv = run("inverse", run("inverse", full)).real.transpose(1, 2, 0).copy()
        velocity = run("update", inv)
        compare("velocity", velocity, v, 2e-6)
        stage(4)
        particles = run("particles", particles, velocity)
        compare("particles", particles, p, 2e-6)
        print()
    if (
        not np.any(v)
        or not np.any(velocity)
        or not np.any(particles != initial_particles)
    ):
        raise ValueError("empty result")
    print("PASS", backend, steps, "headless steps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["vk", "cl"])
    parser.add_argument("--steps", type=int, choices=range(1, 11), default=3)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--samples", type=Path)
    source.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        solve(samples(args, tmp), tmp, args.backend, args.steps)
