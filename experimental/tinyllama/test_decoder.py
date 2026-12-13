"""Check layer assembly without torch or weights. NumPy is test-only."""
from types import SimpleNamespace as Obj
import numpy as np
import decoder
import ops


def test():
    rng = np.random.default_rng(757)
    x = rng.normal(size=(1,7,2048)).astype('f')
    w = rng.uniform(.5,1.5,size=2048).astype('f')
    def norm(a,b):
        h = np.asarray(a).reshape(-1,2048)
        return (h*b/np.sqrt(1e-5+(h*h).mean(-1,keepdims=True))).flatten()
    def operation(name,a,b,width):
        if name=='attention':
            assert width==64
            m = 256*7
            return list(ops.attention(a,b[:m],b[m:2*m],7))
        assert name=='swiglu' and width==256
        return np.asarray(a)*b/(1+np.exp(-np.asarray(a)))
    layer = Obj(input_layernorm=Obj(weight=w),post_attention_layernorm=Obj(weight=w),
        self_attn=Obj(q_proj=lambda h:h*0,k_proj=lambda h:h[:,:,:256],
                      v_proj=lambda h:h[:,:,256:512],o_proj=lambda h:h*.5),
        mlp=Obj(gate_proj=lambda h:np.resize(h,(1,7,5632)),
                up_proj=lambda h:np.resize(h*2,(1,7,5632)),down_proj=lambda h:h[:,:,:2048]))
    actual = decoder.first_layer(layer,x,norm,operation,np.asarray)
    # With zero queries attention is the running mean of each value head.
    h = norm(x,w).reshape(x.shape)
    means = h[:,:,256:512].cumsum(axis=1)/np.arange(1,8)[None,:,None]
    residual = x+.5*np.repeat(means.reshape(7,4,64),8,axis=1).reshape(x.shape)
    h = norm(residual,w).reshape(x.shape)
    expected = residual+np.resize(2*h*h/(1+np.exp(-h)),(1,7,5632))[:,:,:2048]
    np.testing.assert_allclose(actual,expected,atol=1e-6)
    print('PASS decoder assembly, 7 positions')


if __name__=='__main__':
    test()
