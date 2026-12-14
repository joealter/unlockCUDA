"""CPU-only harness checks. Does not measure hardware performance."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch
import numpy as np
import benchmark


class Tensor(np.ndarray):
    def cpu(self): return self
    def cuda(self): return self
    def abs(self): return abs(self)


def tensor(x):
    return np.asarray(x).view(Tensor)


class Fake:
    def eval(self): return self
    def to(self, device): return self
    def __call__(self,input_ids,past_key_values,**kwargs):
        p = (past_key_values or 0)+input_ids.shape[1]
        return Obj(logits=tensor([[[p%2,1-p%2]]]),past_key_values=p)


class TestBench(unittest.TestCase):
    def simulate(self,path,wrong=False):
        cuda = Obj(is_available=lambda:True,get_device_name=lambda:'simulation',synchronize=lambda:None)
        torch = Obj(cuda=cuda,__version__='test',version=Obj(cuda=None),float32=None,
            backends=Obj(cuda=Obj(matmul=Obj())),tensor=tensor,
            cat=lambda xs,dim:tensor(np.concatenate(xs,axis=dim)),
            testing=Obj(assert_close=lambda a,b,**kw:np.testing.assert_allclose(a,b)))
        net = Fake()
        net.model = Obj(norm=lambda x:x)
        net.lm_head = lambda x:x
        tok = Obj(apply_chat_template=lambda *a,**k:[1,2],decode=lambda x:str(x))
        args = Obj(model='simulation',tokens=128,rounds=5,report=path)
        def forward(p,t):
            if wrong and p==10: return tensor([[0,1]])
            return tensor([[(p+1)%2,p%2]])
        module = Obj(AutoModelForCausalLM=Obj(from_pretrained=lambda *a,**k:Fake()))
        with patch.dict(sys.modules,transformers=module), redirect_stdout(StringIO()):
            benchmark.run(forward,net,tok,torch,args)

    def test_rounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'test.json'
            self.simulate(path)
            data = json.loads(path.read_text())
            self.assertEqual(len(data['validation']['ids']),128)
            self.assertEqual(len(data['rounds']),5)
            self.assertEqual([next(iter(r)) for r in data['rounds']],['vulkan','cuda']*2+['vulkan'])
            with self.assertRaisesRegex(ValueError,'mismatch'):
                self.simulate(path,True)


if __name__=='__main__':
    unittest.main()
