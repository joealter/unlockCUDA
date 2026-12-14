"""CPU-checked greedy decoding with a generated Vulkan worker."""
import argparse
import json
import tempfile
from pathlib import Path

from cached import Cache, HERE, worker


NAMES = ('baseline','rows2','rows4','vec4')


def choose(cases):
    from statistics import median
    from math import prod
    scores = {0:1.}
    for v in range(1,4):
        if any(v not in case for case in cases):
            continue
        ratios = [median(c[v])/median(c[0]) for c in cases]
        score = prod(ratios)**(1/len(ratios))
        if max(ratios)<=1.02 and score<.98:
            scores[v] = score
    return min(scores,key=scores.get)


def workloads(tok, ids, count, path):
    if not 4<=count<=64:
        raise ValueError('tune with 4–64 generated tokens')
    if path:
        texts = json.loads(path.read_text())
        if not isinstance(texts,list) or not 3<=len(texts)<=12 or not all(
                isinstance(t,str) and t.strip() for t in texts):
            raise ValueError('supply 3–12 nonempty prompts as a JSON array, last held out')
        cases = [tok(t).input_ids for t in texts]
    else:
        def fill(text,n):
            tokens = tok(text).input_ids
            return (tokens*((n+len(tokens)-1)//len(tokens)))[:n]
        cases = [ids,fill('def distance(x, y): return (x*x + y*y)**0.5\n',96),
                 fill('The river crosses a valley before reaching the coastal plain. ',257-count),
                 fill('Question: How many days are in a week? Answer: Seven. ',144)]
    if any(not x or len(x)+count>257 for x in cases):
        raise ValueError('prompt exceeds the decoder context budget')
    return cases


def tune(step,model,torch,cases,count):
    from statistics import median
    from time import perf_counter
    reports,training = [],[]
    winner = 0
    for index,ids in enumerate(cases):
        held = index==len(cases)-1
        if held:
            winner = choose(training)
        variants = [0,winner] if held and winner else ([0] if held else list(range(4)))
        print('Holdout' if held else 'Tune',index+1,'prompt tokens',len(ids),flush=True)
        prefix = list(ids)
        refs = []
        for _ in range(count):
            ref = model(input_ids=torch.tensor([prefix]),use_cache=False).logits[0,-1].clone()
            refs.append(ref)
            prefix.append(int(ref.argmax()))

        def decode(v,timings=None):
            for pos,token in enumerate(ids):
                h = step(pos,token,v)
            outputs = []
            for i in range(count):
                if i:
                    h = step(len(ids)+i-1,token,v,timings)
                logits = model.lm_head(model.model.norm(h))[0]
                token = int(logits.argmax())
                outputs.append(logits)
                if not i:
                    start = perf_counter()
            elapsed = perf_counter()-start
            for i,(value,ref) in enumerate(zip(outputs,refs)):
                torch.testing.assert_close(value,ref,atol=.005,rtol=.001)
                if not torch.isfinite(value).all() or int(value.argmax()) != prefix[len(ids)+i]:
                    raise AssertionError('token mismatch')
            return elapsed*1000/(count-1)

        samples,gpu = {},{}
        for v in variants:
            times = []
            try:
                decode(v,times)
            except AssertionError:
                if not v:
                    raise
                print('Rejected',NAMES[v],'on correctness',flush=True)
                continue
            samples[v] = []
            gpu[v] = median(times) if min(times)>=0 else None
        order = list(samples)
        for r in range(4):
            offset = r%len(order)
            for v in order[offset:]+order[:offset]:
                samples[v].append(decode(v))
        for v,values in samples.items():
            print(f'PASS {NAMES[v]} hybrid {median(values):.3f} ms/token, decoder GPU {gpu[v]} ms',flush=True)
        reports.append(dict(holdout=held,prompt_tokens=len(ids),
                            hybrid_ms={NAMES[k]:v for k,v in samples.items()},
                            decoder_gpu_ms={NAMES[k]:v for k,v in gpu.items()}))
        if not held:
            training.append(samples)
        elif winner and (winner not in samples or median(samples[winner])>median(samples[0])):
            print('Holdout veto. Keeping baseline.')
            winner = 0
    result = dict(variant=NAMES[winner],tokens=count,rounds=4,cases=reports)
    (HERE/'tuning.json').write_text(json.dumps(result,indent=2))
    print('Selected',NAMES[winner])
    return winner


def pyramid_test(step,model,torch,cases,count):
    """Compare both paths on identical CPU-generated prefixes, without selecting a winner."""
    from statistics import median
    from time import perf_counter
    results = []
    for ids in cases:
        print('Pyramid test, prompt tokens',len(ids),flush=True)
        sequence = list(ids)
        refs = []
        for _ in range(count):
            ref = model(input_ids=torch.tensor([sequence]),use_cache=False).logits[0,-1].clone()
            refs.append(ref)
            sequence.append(int(ref.argmax()))
        def run(v):
            logits = []
            for pos,token in enumerate(sequence[:-1]):
                h = step(pos,token,v)
                if pos>=len(ids)-1:
                    output = model.lm_head(model.model.norm(h))[0]
                    logits.append(output)
                    if pos==len(ids)-1:
                        start = perf_counter()
            elapsed = (perf_counter()-start)*1000/(count-1)
            values = torch.stack(logits)
            if not torch.isfinite(values).all():
                raise ValueError('nonfinite logits')
            return elapsed,values

        reference = torch.stack(refs)
        _,dense = run(0)
        torch.testing.assert_close(dense,reference,atol=.005,rtol=.001)
        if not torch.equal(dense.argmax(-1),reference.argmax(-1)):
            raise ValueError('dense CPU/Vulkan token mismatch')
        _,tree = run(1)
        matches = int((tree.argmax(-1)==dense.argmax(-1)).sum())
        error = float((tree-dense).abs().max())
        samples = [[],[]]
        for v in (0,1,1,0,1,0,0,1):
            elapsed,values = run(v)
            torch.testing.assert_close(values,tree if v else dense,atol=.005,rtol=.001)
            samples[v].append(elapsed)
        a,b = map(median,samples)
        positions = range(len(ids),len(sequence)-1)
        skipped = sum(32+8*(p//32-3) for p in positions if p>=128 and p%8)
        fraction = skipped/sum(p+1 for p in positions)
        print(f'Dense {a:.3f} vs pyramid {b:.3f} ms/token, {a/b:.3f}x, '
              f'{fraction:.1%} logical KV positions skipped, top IDs {matches}/{count}, '
              f'max logit delta {error:.4g}',flush=True)
        results.append(dict(prompt_length=len(ids),tokens=count,matched=matches,
                            max_logit_delta=error,logical_skip_fraction=fraction,
                            dense_ms=samples[0],pyramid_ms=samples[1]))
        (HERE/'pyramid.json').write_text(json.dumps(results,indent=2))
    print('Experiment complete. Dense attention remains the default.')


def main():
    import torch
    from transformers import AutoTokenizer, LlamaForCausalLM
    parser = argparse.ArgumentParser()
    parser.add_argument('--prompt',default='The capital of France is')
    parser.add_argument('--tokens',type=int,default=4)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--tune-memory',action='store_true')
    modes.add_argument('--pyramid',action='store_true')
    parser.add_argument('--workloads',type=Path)
    args = parser.parse_args()
    if args.workloads and not (args.tune_memory or args.pyramid):
        parser.error('--workloads requires --tune-memory or --pyramid')
    report = json.loads((HERE/'report.json').read_text())
    if not report['built']:
        parser.error('rebuild with --build')
    if not args.pyramid:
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
    if args.pyramid:
        cases = workloads(tok,ids,args.tokens,args.workloads)
        if not args.workloads:
            cases = [cases[1],cases[3],cases[2]]
        with tempfile.TemporaryDirectory() as tmp, torch.inference_mode(), worker(
                Path(tmp),model,torch,binary,'pyramid') as step:
            return pyramid_test(step,model,torch,cases,args.tokens)
    generated = []
    worst = 0.
    choice = HERE/'tuning.json'
    variant = 0
    if choice.exists() and not args.tune_memory:
        variant = NAMES.index(json.loads(choice.read_text()).get('variant','baseline'))
    with tempfile.TemporaryDirectory() as tmp, torch.inference_mode(), worker(
            Path(tmp),model,torch,binary,args.tune_memory or variant!=0) as step:
        if args.tune_memory:
            variant = tune(step,model,torch,workloads(tok,ids,args.tokens,args.workloads),args.tokens)
        report['variant'] = NAMES[variant]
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
