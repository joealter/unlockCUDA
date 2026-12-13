"""Single unpadded prompt, positions starting at zero, no KV cache."""
from array import array


def first_layer(layer, x, norm, operation, tensor):
    if len(x.shape)!=3 or x.shape[0]!=1 or not 1<=x.shape[1]<=32 or x.shape[2]!=2048:
        raise ValueError('need a single prompt of 1 to 32 tokens')
    def flat(v):
        return v.flatten().tolist()
    def normalize(v, module):
        return tensor(norm(flat(v),module.weight.tolist())).reshape(v.shape)

    h = normalize(x,layer.input_layernorm)
    attn = layer.self_attn
    q,k,v = (flat(proj(h)) for proj in (attn.q_proj,attn.k_proj,attn.v_proj))
    if len(q)!=x.shape[1]*2048 or len(k)!=len(q)//8 or len(v)!=len(k):
        raise ValueError('unexpected projection layout')
    kv = array('f',k+v)+array('f',[0])*(len(q)-len(k)-len(v))
    out = tensor(operation('attention',q,kv,64)).reshape(x.shape)
    residual = x + attn.o_proj(out)
    h = normalize(residual,layer.post_attention_layernorm)
    mlp = layer.mlp
    gate,up = mlp.gate_proj(h),mlp.up_proj(h)
    if gate.shape!=up.shape or gate.shape[-1]!=5632:
        raise ValueError('unexpected FFN width')
    mixed = tensor(operation('swiglu',flat(gate),flat(up),256)).reshape(gate.shape)
    return residual + mlp.down_proj(mixed)


def compare(model, ids, norm, operation):
    import torch
    layer = model.model.layers[0]
    captured = []
    def observe(module, args, output):
        state = output[0] if isinstance(output,tuple) else output
        captured.append((state.clone(),isinstance(output,tuple)))
    def logits():
        return model(input_ids=ids,use_cache=False).logits[0,-1].float()
    hook = layer.register_forward_hook(observe)
    try:
        baseline = logits()
    finally:
        hook.remove()
    if len(captured)!=1:
        raise RuntimeError('expected one reference layer invocation')
    reference,wrapped = captured[0]
    invoked = []
    def replacement(hidden_states,*args,**kwargs):
        result = first_layer(layer,hidden_states,norm,operation,
                             lambda a: torch.tensor(list(a),dtype=torch.float32))
        print('Layer 0 max absolute difference',float((result-reference).abs().max()))
        torch.testing.assert_close(result,reference,atol=0.0005,rtol=0.0005)
        invoked.append(True)
        return (result,) if wrapped else result
    original = layer.forward
    layer.forward = replacement
    try:
        actual = logits()
    finally:
        layer.forward = original
    if len(invoked)!=1 or not torch.isfinite(actual).all():
        raise RuntimeError('missing hybrid layer invocation or invalid logits')
    token = int(actual.argmax())
    print('CPU / hybrid top IDs',int(baseline.argmax()),token,
          'max logit difference',float((actual-baseline).abs().max()))
    torch.testing.assert_close(actual,baseline,atol=0.005,rtol=0.001)
    if token!=int(baseline.argmax()):
        raise ValueError('next token mismatch')
    return token
