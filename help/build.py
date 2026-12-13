"""Refresh the offline catalog after the manifest changes."""
import json
import re
from pathlib import Path

page = Path(__file__).with_name('index.html')
root = page.parent.parent / 'validation'
ports = {key.rsplit('/',1)[0] for key in json.loads((root/'operations.json').read_text())}
entries = [[row['path'],row['path'] in ports] for row in json.loads((root/'inventory.json').read_text())]
assert all(re.fullmatch(r'[A-Za-z0-9_./-]+',p) and '..' not in p for p,_ in entries)
s = page.read_text()
prefix='const catalog=/* catalog */'
start=s.index(prefix)+len(prefix)
page.write_text(s[:start]+json.dumps(entries,separators=(',',':'))+s[s.index(';',start):])
