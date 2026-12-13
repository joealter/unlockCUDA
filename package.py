"""Create the portable translator. No native code or third-party modules."""
import tempfile,shutil,zipapp
from pathlib import Path
with tempfile.TemporaryDirectory() as tmp:
    for name in ['translate.py','ptx.py','unlock.py','project_mode.py','gemm.py','crawl.py','LICENSE']:
        shutil.copy(name,tmp)
    shutil.copy('ucc',Path(tmp)/'__main__.py')
    zipapp.create_archive(tmp,'ucc.pyz',interpreter='/usr/bin/env python3',compressed=True)
