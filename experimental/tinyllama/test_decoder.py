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
    actual = decoder.decoder_layer(layer,x,norm,operation,np.asarray)
    # With zero queries attention is the running mean of each value head.
    h = norm(x,w).reshape(x.shape)
    means = h[:,:,256:512].cumsum(axis=1)/np.arange(1,8)[None,:,None]
    residual = x+.5*np.repeat(means.reshape(7,4,64),8,axis=1).reshape(x.shape)
    h = norm(residual,w).reshape(x.shape)
    expected = residual+np.resize(2*h*h/(1+np.exp(-h)),(1,7,5632))[:,:,:2048]
    np.testing.assert_allclose(actual,expected,atol=1e-6)
    print('PASS decoder assembly, 7 positions')


def test_sequence():
    prefixes = []
    def predict(ids):
        prefixes.append(ids)
        return len(ids)
    assert list(decoder.generate([7],4,99,predict))==[1,2,3,4]
    assert prefixes[-1]==[7,1,2,3]
    assert list(decoder.generate([7],4,2,predict))==[1,2]
    try:
        list(decoder.generate([7]*32,2,2,predict))
    except ValueError:
        pass
    else:
        raise AssertionError('accepted too many tokens')
    print('PASS prompt growth, EOS and context guard')


def test_stack():
    # A deterministic CPU stand-in. Each layer adds 1 via its output projection.
    class Tensor(np.ndarray):
        def clone(self): return self.copy()
        def abs(self): return np.abs(self)
        def float(self): return self
    def tensor(a,dtype=np.float32):
        return np.asarray(a,dtype=dtype).view(Tensor)
    def identity(x): return x
    def embed(ids): return tensor(np.zeros((1,len(ids),2048)))
    def head(x): return x[:,:,:3]*tensor([0,1,2])
    class Layer:
        input_layernorm = post_attention_layernorm = Obj(weight=np.ones(2048))
        self_attn = Obj(q_proj=identity,k_proj=lambda h:h[:,:,:256],
                        v_proj=lambda h:h[:,:,:256],o_proj=lambda h:h+1)
        mlp = Obj(gate_proj=lambda h:np.zeros((1,h.shape[1],5632)),
                  up_proj=lambda h:np.zeros((1,h.shape[1],5632)),down_proj=lambda h:h[:,:,:2048])
        def register_forward_hook(self,hook):
            self.hook=hook
            return Obj(remove=lambda:delattr(self,'hook'))
    class Model:
        model = Obj(layers=[Layer() for _ in range(22)],embed_tokens=embed,norm=identity)
        lm_head = staticmethod(head)
        def __call__(self,input_ids,use_cache):
            x=embed(input_ids)
            for layer in self.model.layers:
                x=x+1
                layer.hook(layer,(),x)
            return Obj(logits=head(x))
    fake = Obj(tensor=tensor,float32=np.float32,isfinite=np.isfinite,
               testing=Obj(assert_close=np.testing.assert_allclose))
    model = Model()
    def op(name,a,b,w): return np.zeros(len(a))
    token = decoder.compare(model,[1,2],lambda a,b:a,op,fake)
    assert token==2 and not any(hasattr(layer,'hook') for layer in model.model.layers)
    print('PASS simulated stack and hook cleanup')


if __name__=='__main__':
    test()
    test_sequence()
    test_stack()
