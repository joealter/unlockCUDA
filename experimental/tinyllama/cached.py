"""Experimental TinyLlama incremental decoder. One worker per loaded checkpoint."""
from contextlib import contextmanager
from pathlib import Path
import os
import struct
import subprocess

HERE = Path(__file__).resolve().parent
LIMIT = 256


def weights(model):
    for layer in model.model.layers:
        a,m = layer.self_attn,layer.mlp
        for module in (layer.input_layernorm,a.q_proj,a.k_proj,a.v_proj,a.o_proj,
                       layer.post_attention_layernorm,m.gate_proj,m.up_proj,m.down_proj):
            if getattr(module,'bias',None) is not None:
                raise ValueError('unexpected bias')
            yield module.weight


class Cache:
    def __init__(self,forward):
        self.forward = forward
        self.prefix = ()
        self.result = None

    def __call__(self,ids):
        ids = tuple(ids)
        if not 1<=len(ids)<=LIMIT:
            raise ValueError('expected 1–256 tokens')
        if ids[:len(self.prefix)]!=self.prefix:
            self.prefix = ()
        for pos in range(len(self.prefix),len(ids)):
            self.result = self.forward(pos,ids[pos])
            self.prefix = ids[:pos+1]
        return self.result


@contextmanager
def worker(tmp,model,torch,binary=None,variants=False):
    hsize = model.config.hidden_size
    d = model.config.num_key_value_heads*64
    fsize = model.config.intermediate_size
    if not binary and (hsize,d,fsize,model.config.num_hidden_layers) != (2048,256,5632,22):
        raise ValueError('use the project compiler for other decoder shapes')
    exe = binary or os.getenv('UCC_CACHED')
    if not exe:
        exe = tmp/'cached'
        subprocess.run(['g++','-std=c++17','-O3',HERE/'cached.cpp','-l:libvulkan.so.1','-o',exe],check=True)
    spv = tmp/'cached.spv'
    if binary:
        spv = HERE/'cached.spv'
    else:
        subprocess.run(['glslangValidator','--quiet','-V',HERE/'cached.comp','-o',spv],check=True)
    shaders = [spv]
    if variants == 'pyramid':
        shader = tmp/'pyramid.spv'
        subprocess.run(['glslangValidator','--quiet','-V','-DPYRAMID=1',HERE/'cached.comp','-o',shader],check=True)
        shaders.append(shader)
    elif variants:
        for rows in (2,4,"vec4"):
            shader = HERE/f'rows{rows}.spv'
            if not shader.exists() or shader.stat().st_mtime_ns < (HERE/'cached.comp').stat().st_mtime_ns:
                subprocess.run(['glslangValidator','--quiet','-V',('-DVECTOR_WEIGHT=1' if rows=='vec4' else f'-DROWS={rows}'),HERE/'cached.comp','-o',shader],check=True)
            shaders.append(shader)
    base = str(tmp/'weight')
    if str(exe).endswith('.exe'):
        base = subprocess.check_output(['wslpath','-w',tmp],text=True).strip()+r'\weight'
        shaders = [subprocess.check_output(['wslpath','-w',s],text=True).strip() for s in shaders]
    proc = subprocess.Popen([exe,*shaders,base],stdin=-1,stdout=-1)
    try:
        shapes = [(hsize,),(hsize,hsize),(d,hsize),(d,hsize),(hsize,hsize),
                  (hsize,),(fsize,hsize),(fsize,hsize),(hsize,fsize)]
        for i,w in enumerate(weights(model),1):
            if tuple(w.shape)!=shapes[(i-1)%9] or w.dtype!=torch.float32:
                raise ValueError(f'unexpected weight at {i}')
            path = tmp/f'weight-{i}'
            with path.open('xb') as f:
                f.write(memoryview(w.detach().contiguous().numpy()).cast('B'))
            proc.stdin.write(b'W')
            proc.stdin.flush()
            if proc.stdout.read(1)!=b'K':
                raise RuntimeError(f'worker stopped at weight {i}')
            path.unlink()
        def forward(pos,token,variant=0,timings=None):
            h = model.model.embed_tokens(torch.tensor([token]))
            proc.stdin.write(struct.pack('<I',pos | (variant<<16) | ((timings is not None)<<31))+h.detach().numpy().tobytes())
            proc.stdin.flush()
            if timings is not None:
                timings.append(struct.unpack('<d',proc.stdout.read(8))[0])
            data = proc.stdout.read(4*hsize)
            if len(data)!=4*hsize:
                raise RuntimeError(f'worker stopped at position {pos}')
            return torch.frombuffer(bytearray(data),dtype=torch.float32).reshape(1,hsize)

        yield forward
    finally:
        try:
            proc.stdin.close()
            proc.wait(timeout=15)
        except (BrokenPipeError,subprocess.TimeoutExpired):
            proc.kill()
            proc.wait()
        proc.stdout.close()
    if proc.returncode:
        raise RuntimeError(f'worker exited {proc.returncode}')


def run(tmp,model,tok,torch,args):
    cfg = model.config
    if (cfg.num_attention_heads,cfg.num_key_value_heads,cfg.rope_theta,cfg.hidden_act,
        cfg.rope_scaling)!=(32,4,10000,'silu',None):
        raise ValueError('unsupported attention configuration')
    with torch.inference_mode(), worker(tmp,model,torch) as forward:
        if args.benchmark:
            import benchmark
            return benchmark.run(forward,model,tok,torch,args)
        cache = Cache(forward)
        def logits(ids):
            y = model.lm_head(model.model.norm(cache(ids)))[0]
            if not torch.isfinite(y).all():
                raise ValueError('nonfinite logits')
            return y
        ids = tok(args.prompt).input_ids
        if not 1<=args.tokens<=LIMIT or not ids or len(ids)+args.tokens>LIMIT+1:
            raise ValueError('prompt and generation exceed cache')
        # Gate interactive use on three matched tokens, including incremental decode.
        count = min(3,args.tokens) if args.chatrtx else args.tokens
        for step in range(count):
            baseline = model(input_ids=torch.tensor([ids]),use_cache=False).logits[0,-1]
            actual = logits(ids)
            token = int(actual.argmax())
            torch.testing.assert_close(actual,baseline,atol=.005,rtol=.001)
            if token!=int(baseline.argmax()):
                raise ValueError('greedy token mismatch')
            ids.append(token)
            if token==tok.eos_token_id:
                break
        if not args.chatrtx:
            print('PASS cached Vulkan',tok.decode(ids),flush=True)
        if args.chatrtx:
            import chatrtx
            def predict(prefix):
                return int(logits(prefix).argmax())
            if args.test_entry:
                def checked(prefix):
                    reference = model(input_ids=torch.tensor([prefix]),use_cache=False).logits[0,-1]
                    actual = logits(prefix)
                    torch.testing.assert_close(actual,reference,atol=.005,rtol=.001)
                    token = int(actual.argmax())
                    if token != int(reference.argmax()):
                        raise ValueError('chat token mismatch')
                    return token
                return chatrtx.replay(args.test_entry.read_bytes(),tok,checked,args.tokens,LIMIT)
            chatrtx.interact(tok,predict,args.tokens,LIMIT)
