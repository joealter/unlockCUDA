"""Fetch a fixed public checkpoint and exercise the normal project CLI."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from huggingface_hub import snapshot_download

repo = Path(__file__).resolve().parent
snapshot = Path(snapshot_download('TinyLlama/TinyLlama-1.1B-Chat-v1.0',
                revision='fe8a4ea1ffedaf415f4da2f062534de366a451e6',
                allow_patterns=['*.json','*.safetensors','tokenizer.model']))
work = Path(tempfile.mkdtemp(prefix='ucc-',dir=Path.home()/'.cache'))
model = work/'checkpoint'
model.mkdir()
for path in snapshot.iterdir():
    if path.name == 'config.json':
        shutil.copyfile(path,model/path.name)
    elif path.is_file() and path.suffix in ('.json','.safetensors','.model'):
        (model/path.name).symlink_to(path.resolve())
print('Local test directory:', work, flush=True)
subprocess.run([repo/'ucc',model,'--build'],check=True)
subprocess.run([sys.executable,work/'checkpoint-ucc-vulkan/run_model.py',*sys.argv[1:]],check=True)
