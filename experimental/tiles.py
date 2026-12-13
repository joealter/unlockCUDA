"""Original workgroup experiments independent of the NVIDIA sample ports."""

import math, sys, tempfile, random
from pathlib import Path
from array import array

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unlock import build, compile_kernel, command


# One workgroup per 8x8 tile. The host zero pads square matrices.
def shader(kind, backend):
    if backend == "cl":
        start = """__kernel void execute(__global float *d,int n){
        __local float a[64], b[64];
        int i=get_local_id(0), g=get_group_id(0);
        """
        barrier = "barrier(CLK_LOCAL_MEM_FENCE);"
    else:
        start = """#version 450
        layout(local_size_x=64) in;
        layout(set=0,binding=0,std430) buffer Storage {float d[];};
        layout(push_constant) uniform Params {int n;};
        shared float a[64], b[64];
        void main(){
        int i=int(gl_LocalInvocationID.x),g=int(gl_WorkGroupID.x);
        """
        barrier = "barrier();"
    if kind == "scan":
        body = """
        int k=g*64+i;
        a[i]=k<n?d[k]:0.0f;
        SYNC
        for(int stride=1;stride<64;stride*=2){
          float value=a[i];
          if(i>=stride) value+=a[i-stride];
          SYNC
          a[i]=value;
          SYNC
        }
        if(k<n) d[n+k]=a[i];
        """
    elif kind == "offset":
        body = """
        int k=g*64+i;
        if(k<n) d[2*n+k]=d[k]+d[n+g];
        """
    elif kind == "bitonic":
        body = """
        int k=g*64+i;
        a[i]=k<n?d[k]:1.0e30f;
        SYNC
        for(int width=2;width<=64;width*=2){
          for(int stride=width/2;stride>0;stride/=2){
            int peer=i^stride;
            if(i<peer){
              float x=a[i], y=a[peer];
              bool up=(i&width)==0;
              a[i]=up?min(x,y):max(x,y);
              a[peer]=up?max(x,y):min(x,y);
            }
            SYNC
          }
        }
        if(k<n) d[n+k]=a[i];
        """
    elif kind == "reduction":
        body = """
        int k=g*64+i;
        a[i]=k<n?d[k]:0.0f;
        SYNC
        for(int stepSize=32;stepSize>0;stepSize/=2){
          if(i<stepSize) a[i]+=a[i+stepSize];
          SYNC
        }
        if(i==0) d[n+g]=a[0];
        """
    else:
        body = """
        int side=intSqrt, x=i%8, y=i/8;
        int row=(g/(side/8))*8, col=(g%(side/8))*8;
        """
        body = body.replace(
            "intSqrt",
            "(int)sqrt((float)n)" if backend == "cl" else "int(sqrt(float(n)))",
        )
        if kind == "transpose":
            body += """
            a[i]=d[(row+y)*side+col+x];
            SYNC
            d[n+(col+y)*side+row+x]=a[x*8+y];
            """
        else:
            body += """
            float acc=0.0f;
            for(int k=0;k<side;k+=8){
              a[i]=d[(row+y)*side+k+x];
              b[i]=d[n+(k+y)*side+col+x];
              SYNC
              for(int j=0;j<8;j++) acc+=a[y*8+j]*b[j*8+x];
              SYNC
            }
            d[2*n+(row+y)*side+col+x]=acc;
            """
    return start + body.replace("SYNC", barrier) + "}\n"


def run(exe, path, x, expected, k=1):
    n = len(x) // k
    buf = array("f", x + [math.nan] * (n + 64))
    result = array("f", command([exe, path, str(n), "64", str(k)], buf.tobytes())[0])
    offset = len(x)
    if (
        len(result) != len(buf)
        or result[:offset] != buf[:offset]
        or list(result[offset : offset + len(expected)]) != expected
        or not all(map(math.isnan, result[offset + len(expected) :]))
    ):
        raise ValueError(f"output mismatch or damaged guard at n={n}")
    return list(result[offset : offset + len(expected)])


def scan(exe, path, offset, x):
    from itertools import accumulate

    local = []
    for j in range(0, len(x), 64):
        local.extend(accumulate(x[j:j+64]))
    partial = run(exe, path, x, local)
    if len(x) <= 64:
        return partial
    # Derive block totals from verified device output, including a short tail.
    sums = [partial[min(j+64, len(x))-1] for j in range(0, len(x), 64)]
    prefixes = scan(exe, path, offset, sums)
    offsets = [0] + prefixes[:-1] + [0] * (len(x)-len(prefixes))
    return run(exe, offset, partial + offsets, list(accumulate(x)), 2)


def test(exe, path, kind, offset=None):
    rng = random.Random(91)
    if kind in ("scan", "bitonic"):
        for n in [1, 2, 63, 64, 65, 257, 4097]:
            x = [rng.randrange(-8, 9) for _ in range(n)]
            if kind == "scan":
                scan(exe, path, offset, x)
            else:
                ref = [v for j in range(0, n, 64) for v in sorted(x[j:j+64])]
                run(exe, path, x, ref)
    elif kind == "reduction":
        for n in [1, 2, 63, 64, 65, 257, 4097]:
            x = [rng.randrange(-8, 9) for _ in range(n)]
            ref = sum(x)
            while True:
                x = run(
                    exe, path, x, [sum(x[j : j + 64]) for j in range(0, len(x), 64)]
                )
                if len(x) == 1:
                    break
            if x[0] != ref:
                raise ValueError("wrong sum")
    else:
        for n in [1, 7, 8, 9, 16, 23, 33]:
            s = (n + 7) // 8 * 8

            def matrix():
                return [
                    rng.randrange(-4, 5) if max(i, j) < n else 0
                    for i in range(s)
                    for j in range(s)
                ]

            a, b = matrix(), matrix()
            if kind == "transpose":
                run(exe, path, a, [a[j * s + i] for i in range(s) for j in range(s)])
            else:
                ref = [
                    sum(a[i * s + k] * b[k * s + j] for k in range(s))
                    for i in range(s)
                    for j in range(s)
                ]
                run(exe, path, a + b, ref, 2)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for backend in sys.argv[1:] or ["cl", "vk"]:
            if backend not in ("cl", "vk"):
                raise SystemExit("choose cl or vk")
            engine = build(folder, backend)
            extra = folder / ("offset.cl" if backend == "cl" else "offset.comp")
            extra.write_text(shader("offset", backend))
            offset = compile_kernel(extra, backend)
            for kind in ("transpose", "matrixMul", "reduction", "scan", "bitonic"):
                path = folder / (kind + (".cl" if backend == "cl" else ".comp"))
                path.write_text(shader(kind, backend))
                test(engine, compile_kernel(path, backend), kind, offset)
                print("PASS", backend, kind, "7 sizes", flush=True)
