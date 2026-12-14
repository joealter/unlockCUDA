"""Exercise real torch.export graphs through the normal Vulkan runner."""
import os
from pathlib import Path
import tempfile
import torch
import unlock
from torch_frontend import compile_graph


class Gate(torch.nn.Module):
    def forward(self,x,y):
        return torch.nn.functional.silu(x)*y


class Residual(torch.nn.Module):
    def forward(self,x,y):
        z = x-y
        return x + z*z*0.25


def main():
    torch.manual_seed(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('PyTorch',torch.__version__,'reference:',device)
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        runner = os.getenv('UCC_VK_RUNNER') or unlock.build(tmp,'vk')
        for model in (Gate(),Residual()):
            for n in (1,63,64,65,5632,65537):
                args = (torch.randn(n),torch.randn(n))
                program = torch.export.export(model,args)
                shader = tmp/'graph.comp'
                shader.write_text(compile_graph(program))
                spv = unlock.compile_kernel(shader,'vk')
                data = torch.cat((*args,torch.zeros(n),torch.full((64,),-17.)))
                raw,log = unlock.command([runner,spv,str(n),'64','2'],data.numpy().tobytes())
                out = torch.frombuffer(bytearray(raw),dtype=torch.float32)
                if len(out)!=len(data) or not torch.equal(out[:2*n],data[:2*n]) or not torch.equal(out[-64:],data[-64:]):
                    raise RuntimeError('input or guard corrupted')
                expected = model(*(x.to(device) for x in args)).cpu()
                torch.testing.assert_close(out[2*n:3*n],expected,atol=2e-6,rtol=1e-5)
            print('PASS',type(model).__name__,'6 sizes',log)
        x = torch.randn(8)
        for model,args in [(torch.nn.Sigmoid(),(x,)),(Gate(),(x,x[:1])),
                           (Gate(),(x.double(),x.double())),(torch.nn.Linear(8,8),(x,))]:
            program = torch.export.export(model,args)
            try:
                compile_graph(program)
            except ValueError:
                continue
            raise AssertionError('accepted unsupported graph')
        print('PASS 4 unsupported graphs rejected')


if __name__=='__main__':
    main()
