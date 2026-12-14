"""Exercise PyTorch's extension-cpp with translated kernels and upstream autograd."""
import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import re
import tempfile
from urllib.request import urlopen

import torch
import project_mode
import translate
import unlock

REV = '9f8446e25710c83d85ec26fc55f3ebed2b937767'
BASE = f'https://raw.githubusercontent.com/pytorch/extension-cpp/{REV}/extension_cpp/extension_cpp/'
FILES = {
    'ops.py':'0ad8db89bb14e0ae499f70b172c8da877fc6368d48beb428f74d38a9b472180e',
    'csrc/muladd.cpp':'f242aa3bcf62343fa217355a610eddf1a06fba81fb13ccfa05c0922dd88ad97a',
    'csrc/cuda/muladd.cu':'45fd292b9cdb7afd06b6e94495772e942014de2759414b0dee8a96c129064400',
}


def lower_entry(src):
    head, body = src.split('{',1)
    m = re.fullmatch(r'__global__\s+void\s+(\w+)\(int (\w+), const float\* (\w+), '
                     r'const float\* (\w+), (?:float (\w+), )?float\* (\w+)\)\s*',head)
    if not m:
        raise ValueError('unexpected extension ABI')
    name,n,a,b,scalar,out = m.groups()
    # The first word after the output is read-only scalar storage.
    if scalar:
        body = re.sub(r'\b'+scalar+r'\b',f'ucdata[3*{n}]',body)
    normalized = (f'__global__ void {name}(const float *{a}, const float *{b}, '
                  f'float *{out}, int {n}) {{'+body)
    return translate.lower(normalized,'vk',64),bool(scalar)


def run(tmp,local):
    for name,digest in FILES.items():
        if local:
            data = (local/name).read_bytes()
        else:
            print('Fetching', BASE+name,flush=True)
            with urlopen(BASE+name,timeout=30) as response:
                data = response.read(200000)
        if hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError('unexpected source revision: '+name)
        dest = tmp/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(data)
    cpp = (tmp/'csrc/muladd.cpp').read_text()
    cu = (tmp/'csrc/cuda/muladd.cu').read_text()
    runner = os.getenv('UCC_VK_RUNNER') or unlock.build(tmp,'vk')
    shaders = {}
    for name,start,end in project_mode.entries(project_mode.mask(cu)):
        code,scalar = lower_entry(cu[start:end])
        shader = tmp/(name+'.comp')
        shader.write_text(code)
        shaders[name] = unlock.compile_kernel(shader,'vk'),scalar
    calls = {name:0 for name in shaders}

    def implementation(kernel):
        spv,scalar = shaders[kernel]
        def dispatch(a,b,*extra):
            if a.dtype!=torch.float32 or b.dtype!=torch.float32 or a.shape!=b.shape:
                raise ValueError('expected equal shape float32 tensors')
            n = a.numel()
            if not 1<=n<=16777216:
                raise ValueError('unsupported size')
            tail = torch.full((64,),-17.)
            if scalar:
                tail[0] = extra[0]
            data = torch.cat((a.flatten(),b.flatten(),torch.zeros(n),tail))
            raw,device = unlock.command([runner,spv,str(n),'64','2'],data.detach().numpy().tobytes())
            result = torch.frombuffer(bytearray(raw),dtype=torch.float32)
            if (len(result)!=len(data) or not torch.equal(result[-64:],tail)
                    or not torch.equal(result[:2*n],data[:2*n])):
                raise RuntimeError('input or guard overwritten')
            if not any(calls.values()):
                print('Vulkan:',device)
            calls[kernel]+=1
            y = result[2*n:3*n].view_as(a)
            if extra and not scalar:
                out, = extra
                if out.shape!=a.shape or out.dtype!=a.dtype or not out.is_contiguous():
                    raise ValueError('invalid output')
                out.copy_(y)
                return None
            return y
        return dispatch

    lib = torch.library.Library('extension_cpp','DEF')
    for schema in re.findall(r'm\.def\("([^"]+)"\)',cpp):
        lib.define(schema)
    for op,wrapper in re.findall(r'm\.impl\("(\w+)", &(\w+)\)',cu):
        body = cu.split(wrapper+'(',1)[1].split('}',1)[0]
        kernel = re.search(r'(\w+)<<<',body)[1]
        lib.impl(op,implementation(kernel),'CPU')
    spec = importlib.util.spec_from_file_location('extension_ops',tmp/'ops.py')
    ops = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ops)
    torch.manual_seed(42)
    for n,c in [(1,1.),(3,-123.),(63,.2),(64,3.14),(65,-.3),(4097,0.)]:
        a,b = [torch.randn(n,2).T.requires_grad_() for _ in range(2)]
        actual = ops.mymuladd(a,b,c)
        expected = a*b+c
        torch.testing.assert_close(actual,expected)
        grad = torch.randn_like(actual)
        for x,y in zip(torch.autograd.grad(actual,(a,b),grad),torch.autograd.grad(expected,(a,b),grad)):
            torch.testing.assert_close(x,y)
        out = torch.empty(a.shape)
        ops.myadd_out(a.detach(),b.detach(),out)
        torch.testing.assert_close(out,a+b)
    if sorted(calls.values()) != [6,6,12]:
        raise RuntimeError(calls)
    print('PASS forward, two gradients and out tensor across six cases',calls)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--fetch',action='store_true')
    source.add_argument('--local',type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        run(Path(folder),args.local)
