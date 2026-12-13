"""Build and validate the pinned NVIDIA sample operation using the Vulkan runner."""
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import urllib.request

import gemm
import project_mode

URL = ('https://raw.githubusercontent.com/NVIDIA/cuda-samples/'
       '0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/'
       'cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu')


def case(n):
    rng = random.Random(n)
    size = n*n
    a, b, c = [[rng.randrange(-16,17)/8 for _ in range(size)] for _ in range(3)]
    buf = (struct.pack(f'<{2*size}e', *a, *b) + struct.pack(f'<{size}f', *c)
           + struct.pack('<f',float('nan'))*size + b'\xa5'*1024)
    expected = []
    for i in range(n):
        for j in range(n):
            dot = sum(a[i*n+k]*b[j*n+k] for k in range(n))
            expected.append(1.1*dot+1.2*c[i*n+j])
    return buf, expected


def check(buf, expected, output):
    size = len(expected)
    if len(output)!=len(buf) or output[:8*size]!=buf[:8*size] or output[-1024:]!=buf[-1024:]:
        raise ValueError('buffer size, input or guard changed')
    values = struct.unpack_from(f'<{size}f',output,8*size)
    worst = 0
    for i,(v,ref) in enumerate(zip(values,expected)):
        error = abs(v-ref)
        if not error <= 0.00005:
            raise ValueError(f'output {i}: {v} expected {ref}')
        worst = max(worst,error)
    return worst


def main(tmp):
    src = tmp/'sample'
    src.mkdir()
    path = src/'cudaTensorCoreGemm.cu'
    if len(sys.argv)==2:
        path.write_bytes(Path(sys.argv[1]).read_bytes())
    else:
        with urllib.request.urlopen(URL,timeout=30) as r:
            path.write_bytes(r.read())
    if not gemm.matches(path.read_text()):
        raise ValueError('unexpected sample revision')
    out = tmp/'build'
    if project_mode.main([str(src),'--target','vulkan','--build','-o',str(out)]):
        raise RuntimeError((out/'report.json').read_text())
    runner = os.environ.get('UCC_VK_RUNNER')
    if not runner:
        import unlock
        runner = unlock.build(tmp,'vk')
    for n in (16,32,48,128):
        buf, expected = case(n)
        result = subprocess.run([runner,out/path.name/'gemm.spv',str(n*n),'256','2'],
                                input=buf,stdout=subprocess.PIPE,check=True,timeout=90)
        error = check(buf,expected,result.stdout)
        print(f'PASS Vulkan GEMM {n}x{n} max absolute error {error:.3g}',flush=True)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as folder:
        main(Path(folder))
