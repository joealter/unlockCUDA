"""TinyLlama first RMSNorm Vulkan test. Optional local-only hybrid model check."""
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
                            stdout=subprocess.PIPE, check=True, timeout=90).stdout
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


def hybrid(run, folder, prompt):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(folder, local_files_only=True,
        use_safetensors=True, torch_dtype=torch.float32).cpu().eval()
    cfg = model.config
    if (cfg.model_type,cfg.hidden_size,cfg.num_hidden_layers,cfg.rms_norm_eps)!=('llama',WIDTH,22,1e-5):
        raise ValueError('expected TinyLlama-1.1B-Chat-v1.0')
    ids = tokenizer(prompt,return_tensors='pt').input_ids
    if not 1 <= ids.shape[1] <= 2048:
        raise ValueError('use 1 to 2048 prompt tokens')
    norm = model.model.layers[0].input_layernorm
    calls = []
    def replace(x):
        y = run(x.flatten().tolist(), norm.weight.tolist())
        result = torch.tensor(list(y),dtype=torch.float32).reshape_as(x)
        torch.testing.assert_close(result,original(x),atol=2e-5,rtol=2e-5)
        calls.append(True)
        return result
    def logits():
        return model(input_ids=ids,use_cache=False).logits[0,-1].float()
    with torch.inference_mode():
        baseline = logits()
        original = norm.forward
        norm.forward = replace
        try:
            actual = logits()
        finally:
            norm.forward = original
        if len(calls)!=1 or not torch.isfinite(actual).all():
            raise ValueError('missing Vulkan invocation or invalid logits')
        token = int(actual.argmax())
        print('CPU / hybrid top IDs',int(baseline.argmax()),token,
              'max logit difference',float((actual-baseline).abs().max()))
        torch.testing.assert_close(actual,baseline,atol=0.005,rtol=0.001)
        if token != int(baseline.argmax()):
            raise ValueError('next token mismatch')
        print('PASS hybrid next token',repr(tokenizer.decode([token])))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',type=Path)
    parser.add_argument('--prompt',default='The capital of France is')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        runner = os.getenv('UCC_VK_RUNNER')
        if not runner:
            sys.path.insert(0,str(HERE.parents[1]))
            import unlock
            runner = unlock.build(tmp,'vk')
        shader = tmp/'rms.spv'
        subprocess.run(['glslangValidator','-V',HERE/'rms.comp','-o',shader],check=True)
        def run(x,w):
            return dispatch(runner,shader,x,w)
        fixtures(run)
        import ops
        shaders = {}
        def operation(name,a,b,width):
            if name not in shaders:
                shaders[name] = tmp/(name+'.spv')
                subprocess.run(['glslangValidator','-V',HERE/(name+'.comp'),
                                '-o',shaders[name]],check=True)
            return execute(runner,shaders[name],a,b,width)
        ops.test(operation)
        if args.model:
            hybrid(run,args.model,args.prompt)


if __name__=='__main__':
    main()
