"""TinyLlama all-layer Vulkan test. Optional local-only hybrid model check."""
from array import array
import argparse
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
WIDTH = 2048


def dispatch(runner, shader, values, weights):
    n = len(values)
    if not 0 < n <= WIDTH*2048 or n % WIDTH or len(weights) != WIDTH:
        raise ValueError('expected complete 2048-wide rows and one weight vector')
    return execute(runner,shader,values,array('f',weights)*(n//WIDTH),256)


def execute(runner,shader,values,second,width):
    n = len(values)
    if n!=len(second) or not n or n%width or (width==64 and (n%2048 or n>32*2048)):
        raise ValueError('invalid dispatch geometry')
    inputs = array('f',values) + array('f',second)
    prefix = inputs.tobytes()
    guard = b'\xa5'*(4*width)
    payload = prefix + array('f',[math.nan]).tobytes()*n + guard
    result = subprocess.run([runner, shader, str(n), str(width), '2'], input=payload,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=90)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors='replace') or f'runner failed {result.returncode}')
    if not getattr(execute,'device_seen',False):
        print(result.stderr.decode(errors='replace').strip(),flush=True)
        execute.device_seen = True
    result = result.stdout
    if len(result)!=len(payload) or not result.startswith(prefix) or not result.endswith(guard):
        raise ValueError('runner changed input, guard or output length')
    output = array('f')
    output.frombytes(result[len(prefix):-len(guard)])
    return output


def fixtures(run):
    rng = random.Random(757)
    w = array('f',(rng.uniform(-2,2) for _ in range(WIDTH)))
    rows = [array('f',(scale*rng.uniform(-1,1) for _ in range(WIDTH)))
            for scale in (0, 1e-6, 1, 100)]
    rows.append(array('f',[0])*(WIDTH-1)+array('f',[1]))
    out = run(sum_rows(rows), w)
    worst = 0
    for k,row in enumerate(rows):
        rms = math.sqrt(math.fsum(x*x for x in row)/WIDTH+1e-5)
        for j,x in enumerate(row):
            ref = x/rms*w[j]
            v = out[k*WIDTH+j]
            if not math.isclose(v,ref,abs_tol=2e-5,rel_tol=2e-5):
                raise ValueError(f'row {k} column {j}: {v} expected {ref}')
            worst = max(worst,abs(v-ref))
    print(f'PASS RMSNorm {len(out)} values, max error {worst:.3g}')


def sum_rows(rows):
    return array('f',(x for row in rows for x in row))


def hybrid(run, operation, folder, prompt, steps, client, chat, cached_args=None, tmp=None):
    import decoder
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(folder, local_files_only=True,
        use_safetensors=True, attn_implementation='eager', dtype=torch.float32).cpu().eval()
    cfg = model.config
    if (cfg.model_type,cfg.hidden_size,cfg.num_hidden_layers,cfg.rms_norm_eps)!=('llama',WIDTH,22,1e-5):
        raise ValueError('expected TinyLlama-1.1B-Chat-v1.0')
    if cached_args is not None:
        import cached
        return cached.run(tmp,model,tokenizer,torch,cached_args)
    if chat:
        import chatrtx
        return chatrtx.start(model,tokenizer,client,torch,steps)
    ids = tokenizer(prompt,return_tensors='pt').input_ids
    if not 1 <= ids.shape[1] <= 32:
        raise ValueError('use 1 to 32 prompt tokens')
    generated = []
    def predict(prefix):
        print(f'Step {len(generated)+1}/{steps}',flush=True)
        return decoder.compare(model,torch.tensor([prefix]),run,operation,torch,client)
    with torch.inference_mode():
        for token in decoder.generate(ids[0].tolist(),steps,tokenizer.eos_token_id,predict):
            generated.append(token)
            print('PASS token',token,repr(tokenizer.decode([token])),flush=True)
    print('PASS 22-layer hybrid',tokenizer.decode(ids[0].tolist()+generated))


def main():
    parser = argparse.ArgumentParser()
    models = parser.add_mutually_exclusive_group()
    models.add_argument('--model',type=Path)
    models.add_argument('--fetch-model',action='store_true',help='cache TinyLlama weights and tokenizer from Hugging Face')
    parser.add_argument('--resident',action='store_true')
    parser.add_argument('--tokens',type=int,default=4)
    parser.add_argument('--prompt',default='The capital of France is')
    parser.add_argument('--chatrtx', action='store_true')
    parser.add_argument('--cached',action='store_true')
    parser.add_argument('--benchmark',action='store_true')
    parser.add_argument('--rounds',type=int,default=5)
    parser.add_argument('--report',type=Path)
    parser.add_argument('--test-entry',type=Path)
    args = parser.parse_args()
    if args.test_entry and not (args.cached and args.chatrtx):
        parser.error('--test-entry requires cached ChatRTX')
    if args.benchmark and (not args.cached or args.chatrtx):
        parser.error('--benchmark requires --cached without --chatrtx')
    if args.report and (not args.benchmark or args.report.exists()):
        parser.error('use a new --report path with --benchmark')
    if args.cached and (args.resident or not (args.model or args.fetch_model)):
        parser.error('--cached needs model weights and replaces --resident')
    if args.chatrtx and not ((args.resident or args.cached) and (args.model or args.fetch_model)):
        parser.error('--chatrtx requires --resident and a model')
    from contextlib import ExitStack
    import ops
    with tempfile.TemporaryDirectory() as d, ExitStack() as stack:
        tmp = Path(d)
        client = None
        if args.cached:
            run = operation = None
        elif args.resident:
            import resident
            client = stack.enter_context(resident.session(tmp))
            run, operation = client.norm, client.operation
        else:
            runner = os.getenv('UCC_VK_RUNNER')
            if not runner:
                sys.path.insert(0,str(HERE.parents[1]))
                import unlock
                runner = unlock.build(tmp,'vk')
            shader = tmp/'rms.spv'
            subprocess.run(['glslangValidator','--quiet','-V',HERE/'rms.comp','-o',shader],check=True)
            def run(x,w):
                return dispatch(runner,shader,x,w)
            shaders = {}
            def operation(name,a,b,width):
                if name not in shaders:
                    shaders[name] = tmp/(name+'.spv')
                    subprocess.run(['glslangValidator','--quiet','-V',HERE/(name+'.comp'),
                                    '-o',shaders[name]],check=True)
                return execute(runner,shaders[name],a,b,width)
        if not args.cached:
            import contextlib,io
            with (contextlib.redirect_stdout(io.StringIO()) if args.chatrtx else contextlib.nullcontext()):
                fixtures(run)
                ops.test(operation)
        if args.fetch_model:
            os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS","1")
            from huggingface_hub import snapshot_download
            args.model = snapshot_download('TinyLlama/TinyLlama-1.1B-Chat-v1.0',
                revision='fe8a4ea1ffedaf415f4da2f062534de366a451e6',
                allow_patterns=['*.json','*.safetensors','tokenizer.model'])

        if args.model:
            hybrid(run,operation,args.model,args.prompt,args.tokens,client,args.chatrtx,args if args.cached else None,tmp)


if __name__=='__main__':
    main()
