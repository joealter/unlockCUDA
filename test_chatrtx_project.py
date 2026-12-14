"""Reproduce the pinned ChatRTX project-crawler experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import crawl
import project_mode
from experimental.tinyllama import chatrtx

ROOT = Path(__file__).resolve().parent
REV, ENTRY = chatrtx.URL.split('/NVIDIA/ChatRTX/')[1].split('/', 1)


def discover(root):
    data = project_mode.inventory(root)
    hits = [r['path'] for r in data['files']
            if Path(r['path']).name == 'inference_streaming.py'
            and (root/r['path']).stat().st_size <= 65536
            and hashlib.sha256((root/r['path']).read_bytes()).hexdigest() == chatrtx.DIGEST]
    if len(hits) != 1:
        raise ValueError('Expected one verified ChatRTX streaming entry. Check the revision.')
    graph = crawl.trace(root, data, hits[0])
    return dict(files=len(data['files']), graph=graph, sha256=chatrtx.DIGEST,
                adapter='TinyLlama cached Vulkan', validation='not run')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--fetch', action='store_true')
    source.add_argument('--project', type=Path)
    p.add_argument('--run', action='store_true', help='Install model dependencies and run WSL Vulkan checks')
    p.add_argument('-o', type=Path)
    args = p.parse_args()
    out = args.o or Path(tempfile.mkdtemp(prefix='chatrtx-', dir='.'))
    if args.o:
        out.mkdir(parents=True, exist_ok=False)
    out = out.resolve()
    print('Reports:', out, flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = args.project.resolve() if args.project else Path(tmp)
        if args.fetch:
            subprocess.run(['git','init','-q'], cwd=root, check=True)
            subprocess.run(['git','fetch','--depth=1','https://github.com/NVIDIA/ChatRTX.git',REV],
                           cwd=root, check=True)
            subprocess.run(['git','checkout','-q','--detach',REV], cwd=root, check=True)
        report = discover(root)
        report['revision'] = REV if args.fetch else 'local checkout'
        graph = report['graph']
        print(report['files'], 'files scanned,', len(graph['nodes']), 'reachable candidates,',
              graph['entry'], flush=True)
        path = out/'report.json'
        path.write_text(json.dumps(report, indent=2))
        if args.run:
            report['validation'] = 'incomplete'
            path.write_text(json.dumps(report, indent=2))
            subprocess.run(['bash', ROOT/'tinyllama-model-wsl.sh','--cached','--chatrtx',
                            '--tokens','32','--test-entry',root/graph['entry']], cwd=ROOT, check=True)
            report['validation'] = 'passed'
            path.write_text(json.dumps(report, indent=2))
            print('PASS ChatRTX streaming adapter and CPU/Vulkan comparison')


if __name__ == '__main__':
    main()
