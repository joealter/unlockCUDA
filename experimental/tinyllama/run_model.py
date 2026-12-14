"""CPU-checked greedy decoding with a generated Vulkan worker."""
import argparse
import json
import tempfile
from pathlib import Path

from cached import Cache, HERE, worker


def select(samples):
    from statistics import median
    base = samples[0]
    eligible = [0]
    for v,values in samples.items():
        if v and median(values)<.98*median(base) and sum(x<y for x,y in zip(values,base))>=4:
            eligible.append(v)
    return min(eligible,key=lambda v:median(samples[v]))


def tune(step, model, torch, ids, count):
    from itertools import permutations
    from statistics import median
    from time import perf_counter
    if count < 4:
        raise ValueError('use at least four tokens for tuning')
    # Fixed length even after EOS so every candidate sees identical work.
    prefix = list(ids)
    refs = []
    for _ in range(count):
        ref = model(input_ids=torch.tensor([prefix]),use_cache=False).logits[0,-1].clone()
        refs.append(ref)
        prefix.append(int(ref.argmax()))
    def decode(v):
        for pos,token in enumerate(ids):
            h = step(pos,token,v)
        outputs = []
        start = perf_counter()
        for i in range(count):
            if i:
                h = step(len(ids)+i-1,token,v)
            logits = model.lm_head(model.model.norm(h))[0]
            token = int(logits.argmax())
            if not i:
                start = perf_counter()
            outputs.append(logits)
        elapsed = perf_counter()-start
        for i,(value,ref) in enumerate(zip(outputs,refs)):
            torch.testing.assert_close(value,ref,atol=.005,rtol=.001)
            if not torch.isfinite(value).all() or int(value.argmax()) != prefix[len(ids)+i]:
                raise AssertionError('token mismatch')
        return elapsed*1000/(count-1)

    samples = {}
    for v in range(3):
        try:
            decode(v)
            samples[v] = []
        except AssertionError:
            if v==0:
                raise
            print('Rejected numerically different variant',1<<v,flush=True)
    for order in permutations(range(3)):
        for v in order:
            if v in samples:
                samples[v].append(decode(v))
    winner = select(samples)
    for v,values in samples.items():
        print(f'PASS {1<<v} rows/group: {median(values):.3f} ms/token, {1000/median(values):.2f} tokens/s')
    result = dict(rows=1<<winner,tokens=count,rounds=6,
                  ms_per_token={1<<v:values for v,values in samples.items()},
                  speedup=median(samples[0])/median(samples[winner]))
    (HERE/'tuning.json').write_text(json.dumps(result,indent=2))
    print(f"Selected {1<<winner} rows/group ({result['speedup']:.3f}x vs baseline)")
    return winner


def main():
    import torch
    from transformers import AutoTokenizer, LlamaForCausalLM
    parser = argparse.ArgumentParser()
    parser.add_argument('--prompt',default='The capital of France is')
    parser.add_argument('--tokens',type=int,default=4)
    parser.add_argument('--tune-memory',action='store_true')
    args = parser.parse_args()
    report = json.loads((HERE/'report.json').read_text())
    if not report['built']:
        parser.error('rebuild with --build')
    (HERE/'validation.json').unlink(missing_ok=True)
    folder = report['model']
    tok = AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=False)
    ids = tok(args.prompt).input_ids
    if not ids or args.tokens < 1 or len(ids)+args.tokens > 257:
        parser.error('supply a nonempty prompt and fit within the 256-position cache')
    model = LlamaForCausalLM.from_pretrained(folder,local_files_only=True,use_safetensors=True,
                                            attn_implementation='eager',dtype=torch.float32).cpu().eval()
    c = model.config
    if (dict(hidden=c.hidden_size, intermediate=c.intermediate_size, layers=c.num_hidden_layers,
             heads=c.num_attention_heads, kv_heads=c.num_key_value_heads, context=256) != report['layout']
            or c.head_dim != 64 or c.rope_theta != 10000 or c.rope_scaling or c.hidden_act != 'silu'
            or c.rms_norm_eps != 1e-5 or c.attention_bias or c.mlp_bias):
        raise ValueError('model changed since build')
    binary = HERE/'cached.exe' if (HERE/'cached.exe').exists() else HERE/'cached'
    generated = []
    worst = 0.
    choice = HERE/'tuning.json'
    variant = 0
    if choice.exists() and not args.tune_memory:
        variant = (1,2,4).index(json.loads(choice.read_text())['rows'])
    with tempfile.TemporaryDirectory() as tmp, torch.inference_mode(), worker(
            Path(tmp),model,torch,binary,args.tune_memory or variant!=0) as step:
        if args.tune_memory:
            variant = tune(step,model,torch,ids,args.tokens)
        report['rows_per_group'] = 1<<variant
        cache = Cache(lambda pos,token: step(pos,token,variant))
        for _ in range(args.tokens):
            ref = model(input_ids=torch.tensor([ids]),use_cache=False).logits[0,-1]
            actual = model.lm_head(model.model.norm(cache(ids)))[0]
            torch.testing.assert_close(actual,ref,atol=.005,rtol=.001)
            token = int(actual.argmax())
            if not torch.isfinite(actual).all() or token != int(ref.argmax()):
                raise ValueError('invalid logits or greedy mismatch')
            worst = max(worst,float((actual-ref).abs().max()))
            ids.append(token)
            generated.append(token)
            if token == tok.eos_token_id:
                break
    print(tok.decode(ids))
    report.update(validation='passed',token_ids=generated,max_logit_error=worst)
    (HERE/'validation.json').write_text(json.dumps(report,indent=2))
    print('PASS CPU vs hybrid Vulkan:',len(generated),'tokens, max logit error',worst)


if __name__ == '__main__':
    main()
