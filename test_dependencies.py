import json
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


if __name__=='__main__':
    unittest.main()
