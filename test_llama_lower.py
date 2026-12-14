"""End-to-end generated Vulkan test with independent NumPy reference."""
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import llama_lower

CONFIG = dict(architectures=['LlamaForCausalLM'],model_type='llama',hidden_act='silu',
              rms_norm_eps=1e-5,hidden_size=128,intermediate_size=256,num_hidden_layers=2,
              num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=256)


def reference(x, weights, pyramid=False):
    def norm(a, w):
        return a*w/np.sqrt(np.mean(a*a,axis=1,keepdims=True)+1e-5)

    def rotate(a):
        a = a.reshape(len(x),-1,64)
        angle = np.arange(len(x))[:,None,None]*10000.**(-np.arange(32)/32)
        p,r = np.split(a,2,axis=-1)
        return np.concatenate([p*np.cos(angle)-r*np.sin(angle),r*np.cos(angle)+p*np.sin(angle)],axis=-1)

    for n,q,k,v,o,m,g,u,d in weights:
        h = norm(x,n)
        scores = np.einsum('thd,sd->ths',rotate(h@q.T),rotate(h@k.T)[:,0])/8
        scores = np.where(np.tri(len(x))[:,None,:],scores,-np.inf)
        prob = np.exp(scores-scores.max(axis=-1,keepdims=True))
        prob /= prob.sum(axis=-1,keepdims=True)
        if pyramid:
            for pos in range(128,len(x),8):
                for head in range(2):
                    groups = prob[pos,head,32:(pos//32-1)*32].reshape(-1,4,8).sum(axis=2)
                    cold = groups.sum(axis=1).argmin()
                    following = prob[pos+1:pos+8,head]
                    for group,leaf in enumerate(groups.argmin(axis=1)):
                        start = (group+1)*32
                        if group==cold:
                            following[:,start:start+32] = 0
                        else:
                            following[:,start+leaf*8:start+leaf*8+8] = 0
                    following /= following.sum(axis=1,keepdims=True)
        x = x + (prob @ (h@v.T)).reshape(len(x),128) @ o.T
        h = norm(x,m)
        gate = h@g.T
        x = x + ((gate/(1+np.exp(-gate)))*(h@u.T))@d.T
    return x


def test_generated():
    for change in [dict(hidden_size=129),dict(num_key_value_heads=3),dict(rope_scaling={'factor':2})]:
        try:
            llama_lower.layout({**CONFIG,**change})
        except ValueError:
            continue
        raise AssertionError(change)
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        root = tmp/'arbitrary'
        root.mkdir()
        (root/'config.json').write_text(json.dumps(CONFIG))
        subprocess.run([Path(__file__).resolve().parent/'ucc',root,'--build'],check=True)
        out = tmp/'arbitrary-ucc-vulkan'
        rng = np.random.default_rng(42)
        shapes = [(128,), (128,128),(64,128),(64,128),(128,128),(128,),(256,128),(256,128),(128,256)]
        weights = [[np.ones(s) if len(s)==1 else rng.normal(0,.05,s) for s in shapes] for _ in range(2)]
        for i,w in enumerate(sum(weights,[]),1):
            w.astype('<f4').tofile(tmp/f'w-{i}')
        x = rng.normal(size=(5,128)).astype('<f4')
        shaders = [out/'cached.spv']
        for rows in (2,4,"vec4"):
            shaders.append(out/f'{rows}.spv')
            subprocess.run(['glslangValidator','-V',('-DVECTOR_WEIGHT=1' if rows=='vec4' else f'-DROWS={rows}'),out/'cached.comp','-o',shaders[-1]],check=True)
        data = b'W'*18+b''.join(((v<<16)+i).to_bytes(4,'little')+row.tobytes()
                                for v in range(4) for i,row in enumerate(x))
        data += (0x80030000).to_bytes(4,"little")+x[0].tobytes()
        reply = subprocess.check_output([out/'cached',*shaders,tmp/'w'],input=data,timeout=60)
        assert reply[:18] == b'K'*18
        extra = x.shape[1]*4+8
        timing = np.frombuffer(reply[-extra:-extra+8],dtype='<f8')[0]
        assert timing==-1 or timing>=0
        print('Decoder GPU ms (-1 unavailable)', timing)
        actual = np.frombuffer(reply[18:-extra],dtype='<f4').reshape(4,*x.shape)
        expected = reference(x,weights)
        np.testing.assert_allclose(np.frombuffer(reply[-extra+8:],dtype='<f4'),expected[0],rtol=1e-4,atol=1e-5)
        for result in actual:
            np.testing.assert_allclose(result,expected,rtol=1e-4,atol=1e-5)
        print('PASS generated decoder, max error',abs(actual-expected).max())
        pyramid = out/'pyramid.spv'
        subprocess.run(['glslangValidator','-V','-DPYRAMID=1',out/'cached.comp','-o',pyramid],check=True)
        x = rng.normal(size=(256,128)).astype('<f4')
        payload = b'W'*18+b''.join((65536+i).to_bytes(4,'little')+row.tobytes()
                                     for i,row in enumerate(x))
        raw = subprocess.check_output([out/'cached',shaders[0],pyramid,tmp/'w'],input=payload,timeout=90)
        actual = np.frombuffer(raw[18:],dtype='<f4').reshape(x.shape)
        expected = reference(x,weights,pyramid=True)
        np.testing.assert_allclose(actual,expected,rtol=1e-4,atol=1e-5)
        print('PASS pyramid, 256 positions, max error',abs(actual-expected).max())


if __name__ == '__main__':
    test_generated()
