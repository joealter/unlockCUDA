"""Fixed-length batch-one greedy benchmark, plus untimed same-prefix checks."""
import json
from pathlib import Path
from statistics import median
from time import perf_counter as clock


def measure(step, prompt, count, sync):
    # Each fresh step function starts with an empty KV cache.
    sync()
    start = clock()
    token = step(prompt).argmax().reshape(1,1)
    sync()
    first = clock()
    tokens = [token]
    for _ in range(count-1):
        token = step(token).argmax().reshape(1,1)
        tokens.append(token)
    sync()
    end = clock()
    return dict(first_ms=(first-start)*1000,decode_s=end-first,
                tokens_per_s=(count-1)/(end-first)), tokens


def run(forward, model, tok, torch, args):
    from transformers import AutoModelForCausalLM
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Use bash tinyllama-bench-wsl.sh')
    torch.backends.cuda.matmul.allow_tf32 = False
    cuda_name = torch.cuda.get_device_name()
    print('PyTorch CUDA',cuda_name,torch.__version__,torch.version.cuda,flush=True)
    ids = tok.apply_chat_template([dict(role='user',content='hello there')],
                                  tokenize=True,add_generation_prompt=True)
    n = args.tokens
    if not 2<=n<=257-len(ids) or not 1<=args.rounds<=50:
        raise ValueError('use 2 to 257 minus prompt length tokens and 1–50 rounds')
    start = clock()
    gpu = AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,
        use_safetensors=True,attn_implementation='eager',dtype=torch.float32,
        device_map=None).eval().to('cuda')
    torch.cuda.synchronize()
    print(f'CUDA reference load {clock()-start:.2f}s, prompt {len(ids)} tokens',flush=True)

    def native(net):
        past = None
        def step(tokens):
            nonlocal past
            y = net(input_ids=tokens,past_key_values=past,use_cache=True,logits_to_keep=1)
            past = y.past_key_values
            if past is None:
                raise RuntimeError('reference did not return KV cache')
            return y.logits[0,-1]
        return step

    def vulkan():
        pos = 0
        def step(tokens):
            nonlocal pos
            for token in tokens[0].tolist():
                state = forward(pos,token)
                pos += 1
            return model.lm_head(model.model.norm(state))[0]
        return step

    prompt = torch.tensor([ids])
    prompts = {'cuda':prompt.cuda(),'vulkan':prompt}
    factories = {'cuda':lambda:native(gpu),'vulkan':vulkan}
    sync = {'cuda':torch.cuda.synchronize,'vulkan':lambda:None}
    report = dict(model_revision=Path(args.model).name,device=cuda_name,
                  torch=str(torch.__version__),cuda=torch.version.cuda,
                  prompt_ids=ids,count=n,rounds=[],validation={})
    # All paths consume identical CPU-selected tokens, including after EOS.
    cpu = native(model)
    steps = {k:f() for k,f in factories.items()}
    errors = dict(cuda=0.,vulkan=0.)
    history = []
    inputs = prompt
    for i in range(n):
        ref = cpu(inputs)
        token = int(ref.argmax())
        for name,step in steps.items():
            got = step(inputs.cuda() if name=='cuda' else inputs).cpu()
            err = float((ref-got).abs().max())
            errors[name] = max(errors[name],err)
            if int(got.argmax())!=token:
                raise ValueError(f'{name} first mismatch at output {i+1}: CPU {token}, got {int(got.argmax())}, error {err}')
            torch.testing.assert_close(got,ref,atol=.005,rtol=.001,equal_nan=False)
        history.append(token)
        inputs = torch.tensor([[token]])
        if i+1==min(32,n):
            print('Matched reply:',repr(tok.decode(history)),flush=True)
        if (i+1)%32==0:
            print('Validated',i+1,'positions',flush=True)
    print('PASS CPU, CUDA and hybrid Vulkan',n,'tokens, max logit errors',errors,flush=True)
    report['validation'] = dict(ids=history,max_logit_errors=errors)
    for r in range(args.rounds+1):
        row = {}
        for name in (('cuda','vulkan') if r%2==0 else ('vulkan','cuda')):
            stats,tokens = measure(factories[name](),prompts[name],n,sync[name])
            if torch.cat(tokens,dim=1)[0].tolist()!=history:
                raise ValueError(f'{name} timed greedy sequence diverged in round {r}')
            row[name] = stats
        if r:
            report['rounds'].append(row)
            print(f'Round {r}: '+', '.join(f"{k} {v['tokens_per_s']:.2f} tok/s" for k,v in row.items()),flush=True)
        else:
            print('Warmup complete',flush=True)
    for name in factories:
        rows = [r[name] for r in report['rounds']]
        print(f"{name} median first token {median(r['first_ms'] for r in rows):.2f} ms, "
              f"decode {median(r['tokens_per_s'] for r in rows):.2f} tok/s")
    if args.report:
        with open(args.report,'x') as f:
            json.dump(report,f,indent=2)
        print('Saved',args.report)
