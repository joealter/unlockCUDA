"""Project-mode tests. All fixtures are local and all builds use temporary trees."""
import ctypes
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent


class Project(unittest.TestCase):
    def test_bridge(self):
        for p in ['ui','engine','api','api/pkg']:
            (self.root/p).mkdir()
        for p,s in {'ui/main.js':"require('./config')",'ui/config.js':"join('engine','Engine.py')",
                    'engine/Engine.py':'from pkg.service import Answer','api/setup.py':'',
                    'api/pkg/service.py':'import tensorrt_llm'}.items():
            (self.root/p).write_text(s)
        g=json.loads(self.run_cli('--trace','ui/main.js',file='ucc.pyz'))
        self.assertEqual(g['nodes']['api/pkg/service.py']['via'],'engine/Engine.py')
        (self.root/'Engine.py').touch()
        g=json.loads(self.run_cli('--trace','ui/main.js'))
        self.assertEqual(g['unresolved_count'],1)
        self.assertNotIn('engine/Engine.py',g['nodes'])

    def test_architecture(self):
        (self.root/'net.py').write_text(
            'from layer import Attention\n@register_auto_model("LlamaForCausalLM")\n'
            'class Demo:\n    def init(self): return Attention()\n')
        (self.root/'layer.py').write_text('class Attention: pass\ntorch.ops.demo.forward()')
        g = json.loads(self.run_cli('--architecture','LlamaForCausalLM',file='ucc.pyz'))
        self.assertEqual(g['registration']['symbol'],'Demo')
        self.assertEqual(g['nodes']['net.py']['model_components']['Demo'],['Attention'])
        self.assertEqual(g['nodes']['layer.py']['native_ops'],['torch.ops.demo.forward'])
        self.run_cli('--architecture','Missing',status=2)
        shutil.copy(self.root/'net.py',self.root/'copy.py')
        self.run_cli('--architecture','LlamaForCausalLM',status=2)

    def test_trace(self):
        (self.root/'Main.py').write_text('from pkg import Model\nimport missing\nraise RuntimeError()')
        pkg = self.root/'pkg'
        pkg.mkdir()
        (pkg/'__init__.py').write_text('from .engine import Model')
        (pkg/'engine.py').write_text('import pkg\nclass Model: pass\nCUDAExtension("x",sources=["add.cu"])')
        self.src.write_text('#include "defs.cuh"\n'+self.src.read_text())
        (self.root/'defs.cuh').write_text('#include "add.cu"')
        g = json.loads(self.run_cli('--trace','Main.py',file='ucc.pyz'))
        self.assertEqual(len(g['nodes']),5)
        self.assertEqual(g['nodes']['add.cu']['kernels'],['add'])
        self.assertEqual(g['unresolved_count'],1)
        self.run_cli('--trace','../outside',status=2)
        self.assertIn('pkg/engine.py',self.run_cli(stdin='trace Main.py\nexit\n'))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)/'Case Sensitive'
        self.root.mkdir()
        self.out = self.root.parent/'out'
        self.src = self.root/'add.cu'
        shutil.copy(HERE/'add.cu', self.src)

    def run_cli(self, *args, status=0, stdin='', file='ucc'):
        p = subprocess.run([sys.executable, '-S', HERE/file, *args], cwd=self.root,
                           input=stdin, text=True, capture_output=True, timeout=45)
        self.assertEqual(p.returncode, status, p.stderr + p.stdout)
        return p.stdout

    def test_everything(self):
        self.run_cli('--all', '.', '-o', self.out, file='ucc.pyz')
        results = json.loads((self.out/'report.json').read_text())
        for target,ext in [('vulkan','comp'),('opencl','cl'),('cpu','cpp')]:
            self.assertTrue((self.out/target/'add.cu'/('0-add.'+ext)).exists())
            self.assertEqual(results[target]['validation'], 'not run')
        self.run_cli('--all','--target','cpu',status=2)
        log = self.run_cli(stdin='Crawl this project and build it for everything.\nn\nexit\n')
        self.assertIn('Cancelled',log)

    def test_scan_and_symlink(self):
        (self.root/'loop').symlink_to(self.root, target_is_directory=True)
        (self.root/'copy.cu').symlink_to(self.src)
        data = json.loads(self.run_cli('--scan'))
        self.assertEqual([r['path'] for r in data['files']], ['add.cu'])
        self.assertFalse(self.out.exists())

    def test_ai_blockers(self):
        (self.root/'model.cpp').write_text('#include <NvInfer.h>\nvoid step(){cublasSgemm();}')
        self.run_cli('.', '-o', self.out, status=1)
        row = json.loads((self.out/'report.json').read_text())['files'][1]
        self.assertTrue(row['blockers'])
        self.assertEqual(set(row['dependencies']), {'NvInfer', 'cublasSgemm'})
        self.assertTrue((self.out/'add.cu/0-add.comp').exists())

    def test_tensor_diagnostic(self):
        self.src.write_text('__global__ void gemm(){ wmma::mma_sync(a,b,c,d); }')
        self.run_cli('.', '-o', self.out, status=1)
        row = json.loads((self.out/'report.json').read_text())['files'][0]
        self.assertIn('wmma::mma_sync', row['dependencies'])
        self.assertIn('WMMA', row['blockers'][0])
        self.assertFalse(row['artifacts'])

    def test_refuse_overwrite(self):
        for dest in [self.root, self.root/'child', self.root.parent]:
            self.run_cli('.', '-o', dest, status=2)
        self.assertEqual(self.src.read_bytes(), (HERE/'add.cu').read_bytes())

    def test_multiple_kernels(self):
        self.src.write_text(self.src.read_text() + (HERE/'affine.cu').read_text())
        for target, ext in [('vulkan','comp'),('opencl','cl')]:
            dest = self.out/target
            self.run_cli('port', '.', '--target', target, '-o', dest)
            self.assertEqual(len(list(dest.rglob('*.' + ext))), 2)

    def test_ptx(self):
        shutil.copy(HERE/'experimental/ptx/energy.ptx', self.root)
        self.run_cli('.', '-o', self.out, file='ucc.pyz')
        self.assertEqual(len(list(self.out.rglob('*.comp'))), 2)

    def test_console(self):
        log = self.run_cli(stdin=f'open {self.root}\nbuild this project\nn\nexit\n')
        self.assertIn('Cancelled', log)
        self.assertFalse(list(self.root.parent.glob('*-ucc-*')))
        self.run_cli(stdin='port my project to Vulkan\nexit\n', file='ucc.pyz')
        self.assertEqual(len(list(self.root.parent.rglob('*.comp'))), 1)

    @unittest.skipUnless(shutil.which('g++'), 'needs g++')
    def test_host(self):
        self.src.write_text(self.src.read_text().replace('const ', '') + """
int main() {
    int n = 257;
    float *a, *b, *c;
    cudaMallocManaged(&a, n*sizeof(float));
    cudaMallocManaged(&b, n*sizeof(float));
    cudaMallocManaged(&c, n*sizeof(float));
    for(int i=0;i<n;++i){a[i]=i;b[i]=2*i;}
    int t = 256;
    int blocks = cuda::ceil_div(n, t);
    add<<<blocks, t>>>(a,b,c,n);
    cudaDeviceSynchronize();
    bool ok = c[256] == 768;
    cudaFree(a); cudaFree(b); cudaFree(c);
    return !ok;
}
""")
        self.run_cli('.', '--target', 'cpu', '--build', '-o', self.out, file='ucc.pyz')
        subprocess.run([self.out/'add.cu/host.exe'], check=True, timeout=10)

    def test_legacy(self):
        self.run_cli('-c',self.src,'-o',self.out.with_suffix('.cpp'))

    @unittest.skipUnless(shutil.which('g++'), 'needs g++')
    def test_cpu(self):
        self.run_cli('.', '--target', 'cpu', '--build', '-o', self.out)
        lib = ctypes.CDLL(str(self.out/'add.cu/0-add.so'))
        lib.add.restype = None
        for n in (1, 63, 64, 65, 16385):
            array = ctypes.c_float*n
            dst = array()
            lib.add(array(*range(n)), array(*range(n)), dst, n)
            self.assertTrue(all(x == i*2 for i,x in enumerate(dst)))


if __name__ == '__main__':
    unittest.main()
