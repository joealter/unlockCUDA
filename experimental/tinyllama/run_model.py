"""CPU-checked greedy decoding with a generated Vulkan worker."""
import argparse
import json
import tempfile
from pathlib import Path

from cached import Cache, HERE, worker


def main():
    import torch
    from transformers import AutoTokenizer, LlamaForCausalLM
    parser = argparse.ArgumentParser()
    parser.add_argument('--prompt',default='The capital of France is')
    parser.add_argument('--tokens',type=int,default=4)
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
    with tempfile.TemporaryDirectory() as tmp, torch.inference_mode(), worker(Path(tmp),model,torch,binary) as step:
        cache = Cache(step)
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
