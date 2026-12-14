"""Lower a restricted Hugging Face Llama architecture to a Vulkan decoder."""
import json
import os
import platform
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent / 'experimental/tinyllama'


def layout(c):
    if (c.get('architectures') != ['LlamaForCausalLM'] or c.get('model_type') != 'llama'
            or c.get('hidden_act') != 'silu' or c.get('rope_theta',10000) != 10000
            or c.get('rms_norm_eps') != 1e-5 or c.get('head_dim',64) != 64
            or c.get('pretraining_tp',1) != 1 or any(c.get(key) for key in
            ('attention_bias','mlp_bias','rope_scaling','sliding_window','quantization_config','auto_map'))):
        raise ValueError('requires standard dense Llama, 64-wide heads, SiLU, unscaled RoPE 10000 and RMS epsilon 1e-5')
    h,f,l,q,k,t = (c.get(key) for key in ('hidden_size','intermediate_size','num_hidden_layers',
                    'num_attention_heads','num_key_value_heads','max_position_embeddings'))
    if (not all(type(v) is int and v>0 for v in (h,f,l,q,k,t)) or h != 64*q or q%k
            or f%64 or h>4096 or f>16384 or l>48 or t<256):
        raise ValueError('unsupported decoder dimensions or context')
    return dict(hidden=h, intermediate=f, layers=l, heads=q, kv_heads=k, context=256)


def emit(root, out, build):
    config = root/'config.json'
    if config.is_symlink() or config.stat().st_size > 1000000:
        raise ValueError('use a local regular config.json under 1 MB')
    spec = layout(json.loads(config.read_text()))
    h,f,l,q,k = (spec[key] for key in ('hidden','intermediate','layers','heads','kv_heads'))
    d = 64*k
    out.mkdir(parents=True)
    defs = f'#define MODEL_H {h}\n#define MODEL_F {f}\n#define MODEL_L {l}\n#define MODEL_D {d}\n'
    (out/'cached.cpp').write_text(defs + (HERE/'cached.cpp').read_text())
    shader = (HERE/'cached.comp').read_text()
    (out/'cached.comp').write_text(shader.replace('#version 450','#version 450\n'+defs,1))
    for name in ('cached.py','run_model.py'):
        (out/name).write_bytes((HERE/name).read_bytes())
    report = dict(layout=spec, model=str(root), target='vulkan', validation='not run',
                  device_calls_per_token=l*12, weight_slots=l*9, built=False)
    path = out/'report.json'
    path.write_text(json.dumps(report,indent=2))
    if build:
        subprocess.run(['glslangValidator','-V','cached.comp','-o','cached.spv'],cwd=out,check=True)
        if 'microsoft' in platform.release().lower():
            sdk = os.getenv('UCC_WINDOWS_SDK')
            paths = sorted(Path('/mnt/c/VulkanSDK').glob('*/Lib/vulkan-1.lib'),
                           key=lambda p: list(map(int,re.findall(r'\d+',p.parents[1].name))))
            if not sdk and not paths:
                raise ValueError('Set UCC_WINDOWS_SDK to your Windows SDK folder')
            folder = Path(sdk).resolve() if sdk else paths[-1].parents[1]
            cmd = ['x86_64-w64-mingw32-g++','-static','-I'+str(folder/'Include'),
                   'cached.cpp',str(folder/'Lib/vulkan-1.lib'),'-o','cached.exe']
        else:
            cmd = ['g++','cached.cpp','-l:libvulkan.so.1','-o','cached']
        subprocess.run(cmd[:1]+['-O3','-std=c++17']+cmd[1:],cwd=out,check=True)
        report['built'] = True
        path.write_text(json.dumps(report,indent=2))
    print(f"Vulkan decoder: {l} layers, {q} query / {k} KV heads. Output: {out}")
    return 0
