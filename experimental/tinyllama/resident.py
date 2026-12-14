"""Synchronous single-model client. Slots are valid only for immutable weights."""
from array import array
from contextlib import contextmanager
import os
from pathlib import Path
import struct
import subprocess

HERE = Path(__file__).resolve().parent


class Client:
    def __init__(self, proc, bulk=None):
        self.bulk = bulk
        self.proc = proc
        self.slots = {}
        self.calls = 0
        self.pending = 'host processing'

    def request(self, op, slot, rows, cols, channels, *chunks):
        if not 1<=rows<=32:
            raise ValueError('invalid row count')
        label = ('RMSNorm','attention','SwiGLU','projection')[op]
        transfer = None
        if self.bulk and op==3 and len(chunks)==2:
            self.pending = f'staging weights for slot {slot}'
            transfer = Path(f'{self.bulk}-{slot}')
            with transfer.open('xb') as out:
                out.write(chunks[0])
            chunks = chunks[1:]
        self.pending = f'sending {label} slot {slot}'
        stream = self.proc.stdin
        stream.write(struct.pack('<5I',op,slot,rows,cols,channels))
        for data in chunks:
            stream.write(data)
        stream.flush()
        self.pending = f'waiting for {label} slot {slot}'
        data = self.proc.stdout.read(4*rows*channels)
        if transfer:
            transfer.unlink()
        if len(data)!=4*rows*channels:
            raise RuntimeError('short Vulkan reply, check device memory and driver')
        self.pending = 'host processing'
        self.calls += 1
        out = array('f')
        out.frombytes(data)
        return out

    def operation(self,name,a,b,width):
        op = {'rms':0,'attention':1,'swiglu':2}[name]
        cols = 5632 if op==2 else 2048
        if len(a)!=len(b) or len(a)%cols or width!=(64 if op==1 else 256):
            raise ValueError('invalid activation shape')
        return self.request(op,0,len(a)//cols,cols,cols,array('f',a),array('f',b))

    def norm(self,a,w):
        return self.operation('rms',a,array('f',w)*(len(a)//2048),256)

    def linear(self,module,x):
        import torch
        channels,cols = module.weight.shape
        rows = x.shape[1]
        if (module.bias is not None or x.shape!=(1,rows,cols) or
                module.weight.dtype!=torch.float32 or x.dtype!=torch.float32 or
                max(cols,channels)>5632):
            raise ValueError('expected bias-free FP32 decoder projection')
        chunks = []
        if module not in self.slots:
            if len(self.slots)>=154:
                raise ValueError('too many matrices')
            self.slots[module] = len(self.slots)+1
            chunks.append(memoryview(module.weight.detach().contiguous().numpy()).cast('B'))
        chunks.append(memoryview(x.detach().contiguous().numpy()).cast('B'))
        result = self.request(3,self.slots[module],rows,cols,channels,*chunks)
        return torch.frombuffer(result,dtype=torch.float32).reshape(1,rows,channels)

    def probe(self):
        # Two rows, odd inner width to exercise the tail, then reuse the slot.
        w = array('f',((i%7)-3 for i in range(3*67)))
        for rows in (2,1):
            a = array('f',range(rows*67))
            actual = self.request(3,155,rows,67,3,*([w,a] if rows==2 else [a]))
            expected = [sum(a[i*67+k]*w[j*67+k] for k in range(67))
                        for i in range(rows) for j in range(3)]
            if list(actual)!=expected:
                raise ValueError('projection or weight reuse failed')
        print('PASS Vulkan projection and slot reuse',flush=True)


@contextmanager
def session(tmp):
    exe = os.environ.get('UCC_RESIDENT')
    if not exe:
        exe = tmp/'resident'
        subprocess.run(['g++','-std=c++17','-O2',HERE/'resident.cpp',
                        '-l:libvulkan.so.1','-o',exe],check=True)
    cmd = [exe]
    for name in ('rms','attention','swiglu','linear'):
        spv = tmp/(name+'.spv')
        subprocess.run(['glslangValidator','-V',HERE/(name+'.comp'),'-o',spv],check=True)
        cmd.append(subprocess.check_output(['wslpath','-w',spv],text=True).strip()
                   if str(exe).endswith('.exe') else spv)
    bulk = None
    if str(exe).endswith('.exe') and os.getenv('UCC_PIPE_WEIGHTS')!='1':
        bulk = tmp/'weights'
        cmd.append(subprocess.check_output(['wslpath','-w',tmp],text=True).strip()+r'\weights')
        print('WSL bulk weight transfer enabled',flush=True)
    proc = subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        client = Client(proc,bulk)
        client.probe()
        yield client
    finally:
        try:
            proc.stdin.close()
            proc.wait(timeout=15)
        except (BrokenPipeError,subprocess.TimeoutExpired):
            proc.kill()
            proc.wait()
        proc.stdout.close()
    if proc.returncode:
        raise RuntimeError(f'Vulkan worker exited {proc.returncode}')
