import json
import zipfile
from pathlib import Path
import subprocess
import tempfile
import unittest


class Dependencies(unittest.TestCase):
    def test_cross_project(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            app,lib,inc = root/'app',root/'lib',root/'inc'
            app.mkdir()
            (lib/'pkg').mkdir(parents=True)
            inc.mkdir()
            (app/'start.py').write_text('import pkg.ops')
            (lib/'pkg/ops.py').write_text('raise RuntimeError()\nfrom . import helper')
            (lib/'pkg/helper.py').write_text('load("op", sources=["op.cu"])')
            (lib/'pkg/op.cu').write_text('#include <common.h>\n__global__ void op() {}')
            (inc/'common.h').write_text('#include "missing.h"')
            (inc/'missing.h').symlink_to(app/'start.py')
            graph = json.loads(subprocess.check_output([Path(__file__).resolve().parent/'ucc',app,
                '--trace','start.py','--dependency-root',lib,'--dependency-root',inc]))
            self.assertEqual(len(graph['nodes']),5)
            self.assertEqual(graph['nodes']['@dependency-1/common.h']['unresolved'][0]['name'],'missing.h')


    def test_package(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            app,lib = root/'app',root/'vendor'
            app.mkdir()
            lib.mkdir()
            (app/'entry.py').write_text('import ops')
            (lib/'ops.py').write_text('load("op", sources=["op.cu"])')
            kernel = (Path(__file__).parent/'affine.cu').read_text()
            (lib/'op.cu').write_text(kernel)
            (lib/'unused.cu').write_text(kernel)
            cmd = [Path(__file__).resolve().parent/'ucc',app,'--package','entry.py',
                   '--dependency-root',lib,'-o',root/'bundle']
            subprocess.run(cmd,check=True)
            with zipfile.ZipFile(root/'bundle.zip') as z:
                name = 'dependencies/0/vulkan/op.cu/0-affine.comp'
                self.assertEqual(set(z.namelist()),{'manifest.json',name})
                self.assertIn(b'gl_GlobalInvocationID',z.read(name))
                self.assertNotIn(str(root).encode(),z.read('manifest.json'))
                self.assertEqual(json.loads(z.read('manifest.json'))['status'],'kernels packaged')
            (app/'entry.py').write_text('import ops, unknown')
            self.assertEqual(subprocess.run(cmd[:-1]+[root/'partial']).returncode,1)
            self.assertEqual(json.loads((root/'partial/manifest.json').read_text())['status'],'partial')


if __name__=='__main__':
    unittest.main()
