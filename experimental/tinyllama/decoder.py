"""Single unpadded prompt, positions starting at zero, no KV cache."""
from array import array


def decoder_layer(layer, x, norm, operation, tensor, linear=None):
    if linear is None:
        linear = lambda module,x: module(x)
    if len(x.shape)!=3 or x.shape[0]!=1 or not 1<=x.shape[1]<=32 or x.shape[2]!=2048:
        raise ValueError('need a single prompt of 1 to 32 tokens')
    def flat(v):
        return v.flatten().tolist()
    def normalize(v, module):
        return tensor(norm(flat(v),module.weight.tolist())).reshape(v.shape)

    h = normalize(x,layer.input_layernorm)
    attn = layer.self_attn
    q,k,v = (flat(linear(proj,h)) for proj in (attn.q_proj,attn.k_proj,attn.v_proj))
    if len(q)!=x.shape[1]*2048 or len(k)!=len(q)//8 or len(v)!=len(k):
        raise ValueError('unexpected projection layout')
    kv = array('f',k+v)+array('f',[0])*(len(q)-len(k)-len(v))
    out = tensor(operation('attention',q,kv,64)).reshape(x.shape)
    residual = x + linear(attn.o_proj,out)
    h = normalize(residual,layer.post_attention_layernorm)
    mlp = layer.mlp
    gate,up = linear(mlp.gate_proj,h),linear(mlp.up_proj,h)
    if gate.shape!=up.shape or gate.shape[-1]!=5632:
        raise ValueError('unexpected FFN width')
    mixed = tensor(operation('swiglu',flat(gate),flat(up),256)).reshape(gate.shape)
    return residual + linear(mlp.down_proj,mixed)


def compare(model, ids, norm, operation, torch, client=None):
    before = client.calls if client else 0
    layers = model.model.layers
    if len(layers)!=22:
        raise ValueError('expected 22 decoder layers')
    captured = []
    def observe(module, args, output):
        state = output[0] if isinstance(output,tuple) else output
        captured.append((module,state.clone()))

    hooks = []
    try:
        for layer in layers:
            hooks.append(layer.register_forward_hook(observe))
        baseline = model(input_ids=ids,use_cache=False).logits[0,-1].float()
    finally:
        for hook in hooks:
            hook.remove()
    if len(captured)!=len(layers):
        raise RuntimeError('missing reference activation')

    calls = []
    def rms(x,w):
        y = norm(x,w)
        calls.append('rms')
        return y
    def op(name,*args):
        y = operation(name,*args)
        calls.append(name)
        return y
    state = model.model.embed_tokens(ids)
    worst = 0.0
    for i,layer in enumerate(layers):
        original,reference = captured[i]
        if layer is not original:
            raise RuntimeError('unexpected CPU layer order')
        state = decoder_layer(layer,state,rms,op,
                              lambda a: torch.tensor(list(a),dtype=torch.float32),
                              client.linear if client else None)
        error = float((state-reference).abs().max())
        worst = max(worst,error)
        try:
            torch.testing.assert_close(state,reference,atol=0.0005,rtol=0.0005)
        except AssertionError as exc:
            raise AssertionError(f'layer {i} failed, max error {error}') from exc
        if i in (0,5,10,15,21):
            print(f'Layer {i+1}/22 max difference {error:.3g}',flush=True)
    if calls!=['rms','attention','rms','swiglu']*22:
        raise RuntimeError('unexpected Vulkan operation sequence')
    if client:
        if client.calls-before!=242 or len(client.slots)!=154:
            raise RuntimeError('incomplete projection coverage')
        print('154 resident matrices, 242 Vulkan calls including projections')
    actual = model.lm_head(model.model.norm(state))[0,-1].float()
    if not torch.isfinite(actual).all():
        raise ValueError('invalid logits')
    token = int(actual.argmax())
    print(f'{len(calls)} non-projection calls, worst layer error {worst:.3g}, '
          f'CPU/hybrid IDs {int(baseline.argmax())}/{token}, '
          f'max logit difference {float((actual-baseline).abs().max()):.3g}',flush=True)
    torch.testing.assert_close(actual,baseline,atol=0.005,rtol=0.001)
    if token!=int(baseline.argmax()):
        raise ValueError('next token mismatch')
    return token


def generate(prefix, steps, eos, predict):
    ids = list(prefix)
    if not ids or steps < 1 or len(ids)+steps-1>32:
        raise ValueError('prompt length plus requested tokens must be at most 33')
    for _ in range(steps):
        token = predict(ids.copy())
        ids.append(token)
        yield token
        if token==eos:
            break
