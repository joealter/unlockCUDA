"""Conservative local project inventory and independent kernel builds."""
import argparse
import copy
import gemm
import json
import os
from pathlib import Path
import re
import subprocess

from translate import lower, parallel
from ptx import compile_ptx

SKIP = {'.git', '.hg', '.svn', '.venv', 'node_modules', '__pycache__'}
SOURCE = {'.js', '.cjs', '.jsx', '.cu', '.cuh', '.ptx', '.c', '.cc', '.cpp', '.cxx', '.h', '.hpp',
          '.cmake', '.py', '.inl', '.hh'}
TOKEN = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', re.S)
API = re.compile(r'\b(?:cuda[A-Z]\w*|cu[A-Z]\w*|(?:cublas|cudnn|cufft|curand|cusparse|'
                 r'cusolver|nccl|nvrtc|nvinfer|tensorrt|thrust)\w*)\b')
HEADER = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)', re.M)
ENTRY = re.compile(r'\b__global__\s+void\s+(\w+)\s*\([^()]*\)\s*\{')


def mask(text):
    return TOKEN.sub(lambda m: re.sub(r'[^\n]', ' ', m[0]), text)


def entries(code):
    for m in ENTRY.finditer(code):
        depth = 1
        for i in range(m.end(), len(code)):
            depth += (code[i] == '{') - (code[i] == '}')
            if not depth:
                yield m[1], m.start(), i + 1
                break
        else:
            raise ValueError('unclosed kernel body')


def inventory(root):
    errors = []
    records = []
    def failed(e):
        errors.append(str(e))
    for folder, dirs, names in os.walk(root, onerror=failed):
        base = Path(folder)
        dirs[:] = sorted(n for n in dirs if n not in SKIP and not (base/n).is_symlink())
        for name in sorted(names):
            path = base/name
            if path.is_symlink() or not path.is_file():
                continue
            if path.suffix.lower() not in SOURCE and name not in ('CMakeLists.txt', 'Makefile'):
                continue
            row = dict(path=path.relative_to(root).as_posix(), blockers=[], artifacts=[])
            records.append(row)
            try:
                if path.stat().st_size > 4_000_000:
                    raise ValueError('source exceeds 4 MB scan limit')
                text = path.read_text(encoding='utf-8')
                code = mask(text)
                row.update(includes=HEADER.findall(text), dependencies=sorted(set(API.findall(code))),
                           launches=re.findall(r'\b(\w+)\s*<<<', code),
                           kernels=[n for n, _, _ in entries(code)])
                libs = set(re.findall(
                    r'(?i)\b(?:cublas(?:lt)?|cudnn|cufft|nvinfer|tensorrt|nccl|nvrtc|torch\.cuda|cupy)\b',
                    ' '.join(row['includes']) + ' ' + code))
                tensor_ops = set(re.findall(r'\bwmma::(?:mma_sync|load_matrix_sync|store_matrix_sync|fill_fragment)\b', code))
                row['dependencies'] = sorted(libs.union(row['dependencies'], tensor_ops))
                row['host_main'] = bool(re.search(r'\bint\s+main\s*\(', code))
                if path.suffix == '.ptx':
                    row['kernels'] = re.findall(r'\.entry\s+([\w$]+)', code)
                elif code.count('__global__') != len(row['kernels']):
                    row['blockers'].append('unrecognized kernel declaration')
                if path.suffix in ('.cu', '.ptx') and not row['kernels']:
                    row['blockers'].append('no supported entry found')
            except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
                row['blockers'].append(str(exc))
    return dict(files=records, errors=errors)


def normalize(src):
    """Infer read-only inputs only on a guarded, single-store array map."""
    head, body = src.split('{', 1)
    params = head.split('(', 1)[1].split(')')[0].split(',')
    if len(params) in (3, 4) and not all('const' in p for p in params[:-2]):
        arrays = [re.fullmatch(r'\s*(?:const\s+)?float\s*\*\s*(\w+)\s*', p) for p in params[:-1]]
        if not all(arrays):
            raise ValueError('unsupported parameter layout')
        store = re.fullmatch(r'\s*int\s+\w+\s*=\s*[\w.+* ]+;\s*if\s*\([\w <>=]+\)\s*'
                             r'\{?\s*(\w+)\[\w+\]\s*=\s*([\w.\[\] +*/()-]+);\s*\}?\s*\}\s*', body)
        if (not store or store[1] != arrays[-1][1] or
                re.search(r'\+\+|--|\b\w+\s*\(', store[2])):
            raise ValueError('cannot infer read-only inputs')
        params[:-2] = ['const float *' + m[1] for m in arrays[:-1]]
        src = head.split('(', 1)[0] + '(' + ', '.join(params) + '){' + body
    return src


def host_cpp(text, name, start, end, cpp):
    """One synchronous unified-memory host with a full, 1D launch."""
    code = mask(text)
    if code.count('<<<') != 1 or code.count('cudaMallocManaged') != code.count('cudaFree'):
        raise ValueError('unsupported launch or allocation layout')
    layout = re.search(
        r'int\s+(\w+)\s*=\s*(\d+)\s*;\s*int\s+(\w+)\s*=\s*cuda::ceil_div\(\s*(\w+)\s*,\s*\1\s*\)\s*;'
        r'\s*' + re.escape(name) + r'\s*<<<\s*\3\s*,\s*\1\s*>>>\s*\(([\w,\s]+)\)\s*;'
        r'\s*cudaDeviceSynchronize\s*\(\s*\)\s*;', code)
    if not layout or layout.start() < end or layout[2] != '256':
        raise ValueError('requires one 256-thread ceil_div launch and immediate synchronization')
    args = [a.strip() for a in layout[5].split(',')]
    if args[-1] != layout[4] or not all(a.isidentifier() for a in args):
        raise ValueError('unsupported launch arguments')
    # Work with offsets into the original file and preserve its notices.
    edits = [(start, end, cpp), (layout.start(), layout.end(),
             f'if ({args[-1]} < 1 || {args[-1]} > 16777216) return 2;\n    {name}({layout[5]});')]
    for m in re.finditer(r'(?m)^[ \t]*cudaMallocManaged\(&([a-zA-Z_]\w*),\s*(\w+)\s*\*\s*sizeof\(float\)\);', code):
        if m[1] not in args[:-1] or m[2] != args[-1]:
            raise ValueError('unsupported managed allocation')
        edits.append((m.start(), m.end(), f'    {m[1]} = static_cast<float*>(std::malloc({m[2]} * sizeof(float)));\n    if (!{m[1]}) return 2;'))
    for m in re.finditer(r'\bcudaFree\((\w+)\);', code):
        if m[1] in args[:-1]:
            edits.append((m.start(), m.end(), f'std::free({m[1]});'))
    for a, b, replacement in sorted(edits, reverse=True):
        text = text[:a] + replacement + text[b:]
    text = re.sub(r'(?m)^\s*#include\s*<(?:cuda_runtime_api.h|cuda_runtime.h|cuda/cmath)>', '', text)
    if re.search(r'\bcuda\w*|<<<|__global__', mask(text)) or API.search(mask(text)):
        raise ValueError('untranslated host dependencies')
    text = text.replace('CPU and GPU answers', 'Serial and translated CPU answers')
    return '#include <cmath>\n#include <cstdlib>\n' + text


def build(source, target, app=False):
    if target == 'cpu':
        output = source.with_suffix('.exe' if app else '.so')
        cmd = ['g++', '-std=c++17', '-O2', '-pthread']
        if not app:
            cmd += ['-shared', '-fPIC']
        cmd += [str(source), '-o', str(output)]
    elif target == 'vulkan':
        output = source.with_suffix('.spv')
        cmd = ['glslangValidator', '-V', str(source), '-o', str(output)]
    else:
        output = source.with_suffix('.bc')
        cmd = ['clang', '-x', 'cl', '-cl-std=CL1.2', '-emit-llvm', '-c', str(source), '-o', str(output)]
    p = subprocess.run(cmd, capture_output=True, timeout=60)
    if p.returncode:
        raise ValueError((p.stderr or p.stdout).decode(errors='replace')[:1600])
    return output


def convert(root, out, row, target, compile_outputs):
    path = root/row['path']
    issues = row['blockers']
    host = bool(row['launches'] or row['dependencies'])
    if not row['kernels']:
        if host:
            issues.append('review host dependencies')
        return
    host = host or row['host_main']
    dest = out/row['path']
    dest.mkdir(parents=True)
    text = path.read_text(encoding='utf-8')
    code = mask(text)
    is_ptx = path.suffix == '.ptx'
    units = [(row['kernels'][0], 0, len(text))] if is_ptx else list(entries(code))
    ext = {'cpu':'.cpp', 'vulkan':'.comp', 'opencl':'.cl'}[target]
    backend = {'cpu':'cpu', 'vulkan':'vk', 'opencl':'cl'}[target]

    def emit(filename, content, app=False):
        f = dest/filename
        f.write_text(content, encoding='utf-8')
        row['artifacts'].append(str(f.relative_to(out)))
        if compile_outputs:
            result = build(f, target, app)
            row['artifacts'].append(str(result.relative_to(out)))

    if gemm.matches(text):
        row['adapter'] = 'cudaTensorCoreGemm: sample-specific GEMM replacement, kernel only'
        print(row['adapter'])
        emit('gemm'+ext, {'vulkan':gemm.SHADER,'cpu':gemm.CPU,'opencl':gemm.OPENCL}[target])
        return

    for index, (name, start, end) in enumerate(units):
        try:
            if is_ptx:
                generated = compile_ptx(text, backend, 64)
            else:
                if 'wmma::' in code[start:end]:
                    raise ValueError('Tensor Core WMMA requires a matrix backend or tiled fallback')
                src = normalize(code[start:end])
                group = '__shared__' in src or '__syncthreads' in src
                generated = (parallel(src, 64) if target == 'cpu'
                             else lower(src, backend, 64, workgroup=group))
            emit(f'{index}-{name}{ext}', generated)
            if host and target == 'cpu' and len(units) == 1 and not is_ptx and row['host_main'] and row['launches'] == [name]:
                emit('host.cpp', host_cpp(text, name, start, end, parallel(src, 256)), True)
                host = False
        except (ValueError, OSError, subprocess.TimeoutExpired, RecursionError) as exc:
            issues.append(f'{name}: {exc}')
    if host:
        issues.append('host integration required')


def bundle(root, data, deps, args, out):
    import crawl
    import hashlib
    import zipfile

    archive = out.with_name(out.name+'.zip')
    if archive.exists() or archive.is_symlink():
        raise ValueError('choose a new ZIP destination')
    groups = [(root,data)] + deps
    if any(out == base or base in out.parents for base,_ in groups):
        raise ValueError('output must be outside all source directories')
    graph = crawl.trace(root,data,args.package,deps)
    out.mkdir(parents=True)
    manifest = dict(entry=args.package, kind='kernel artifacts only', build=args.build,
                    scan_error_count=len(graph['scan_errors']), files={}, sha256={})
    targets = ('vulkan','opencl','cpu') if args.target=='all' else (args.target,)
    failed = bool(graph['scan_errors'] or graph['unresolved_count'])
    for index,(base,inventory_data) in enumerate(groups):
        prefix = f'@dependency-{index-1}/' if index else ''
        folder = Path('dependencies')/str(index-1) if index else Path('project')
        for original in inventory_data['files']:
            key = prefix+original['path']
            if key not in graph['nodes']:
                continue
            node = graph['nodes'][key]
            record = manifest['files'][key] = dict(edges=node['edges'], unresolved=node['unresolved'],
                                                  blockers=node['blockers'], outputs={})
            if node['blockers']:
                failed = True
                continue
            if not original.get('kernels'):
                record['status'] = 'reference only'
                if original.get('launches') or original.get('dependencies') or node.get('native_ops'):
                    record['blockers'].append('host integration required')
                    failed = True
                continue
            for target in targets:
                dest = out/folder/target
                row = copy.deepcopy(original)
                try:
                    convert(base,dest,row,target,args.build)
                except (OSError,ValueError,subprocess.TimeoutExpired) as exc:
                    row['blockers'].append(str(exc))
                if row['blockers'] or not row['artifacts']:
                    failed = True
                    record['blockers'].append(target+' incomplete (see local console)')
                    print(key,target,row['blockers'])
                paths = record['outputs'][target] = []
                for rel in row['artifacts']:
                    path = dest/rel
                    if not path.is_file():
                        raise ValueError('missing generated artifact')
                    name = path.relative_to(out).as_posix()
                    paths.append(name)
                    manifest['sha256'][name] = hashlib.sha256(path.read_bytes()).hexdigest()
    failed = failed or not manifest['sha256']
    manifest['status'] = 'partial' if failed else 'kernels packaged'
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
        for name in ['manifest.json',*sorted(manifest['sha256'])]:
            z.write(out/name,name)
    print(manifest['status'],archive)
    return int(failed)


def main(argv):
    parser = argparse.ArgumentParser(prog='ucc project-crawler', description=__doc__)
    parser.add_argument('root', nargs='?', default='.', type=Path)
    parser.add_argument('-o', '--output', type=Path)
    targets = parser.add_mutually_exclusive_group()
    targets.add_argument('--target', choices=('cpu','opencl','vulkan'), default='vulkan')
    targets.add_argument('--all', action='store_const', dest='target', const='all')
    parser.add_argument('--dependency-root', type=Path, action='append',default=[],
                        help='additional import/include root for --trace, repeatable')
    parser.add_argument('--package',metavar='ENTRY',help='bundle reachable translations and a manifest')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--architecture',help='trace a registered TensorRT model class')
    modes.add_argument('--trace', metavar='ENTRY', help='trace local dependencies without running code')
    modes.add_argument('--scan', action='store_true', help='print inventory JSON without writing files')
    modes.add_argument('--build', action='store_true', help='compile generated files from trusted sources')
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.dependency_root and args.trace is None and not args.package:
        parser.error('--dependency-root requires --trace or --package')
    deps = []
    for folder in args.dependency_root:
        folder = folder.resolve()
        if not folder.is_dir() or folder == folder.parent:
            parser.error('choose an existing dependency directory')
        deps.append((folder,inventory(folder)))
    if not root.is_dir():
        parser.error('expected a project directory')
    scan = args.scan or args.trace is not None or args.architecture is not None
    if root == root.parent and not scan and not args.output:
        parser.error("choose a project directory")
    if scan and args.output:
        parser.error('--scan writes only to stdout')
    out = (args.output or root.parent / (root.name + '-ucc-' + args.target)).resolve()
    if not scan and (out == root or root in out.parents or out.exists()):
        parser.error('choose a new output directory outside the source tree')
    if args.package:
        if scan:
            parser.error('--package cannot be combined with a scan mode')
        try:
            return bundle(root,inventory(root),deps,args,out)
        except (ValueError,OSError) as exc:
            parser.error(str(exc))
    if not scan and args.target == 'vulkan' and (root/'config.json').is_file():
        config = root/'config.json'
        if not config.is_symlink() and config.stat().st_size <= 1000000:
            try:
                metadata = json.loads(config.read_text())
            except (ValueError, UnicodeError):
                metadata = None
            if isinstance(metadata,dict) and metadata.get('model_type') == 'llama':
                try:
                    import llama_lower
                    return llama_lower.emit(root,out,args.build)
                except (ImportError, ValueError, OSError, subprocess.CalledProcessError) as exc:
                    parser.error(str(exc))
    data = inventory(root)
    if args.trace is not None or args.architecture is not None:
        import crawl
        try:
            graph = (crawl.architecture_trace(root,data,args.architecture) if args.architecture is not None
                     else crawl.trace(root,data,args.trace,deps))
        except ValueError as exc:
            parser.error(str(exc))
        print(json.dumps(graph,indent=2))
        return int(bool(graph.get('scan_errors',data['errors']) or any(n['blockers'] for n in graph['nodes'].values())))
    if scan:
        print(json.dumps(data, indent=2))
        return int(bool(data['errors']))
    out.mkdir(parents=True)
    if args.target != 'all':
        return process(root, out, data, args.target, args.build)['failed']
    results = {}
    for target in ('vulkan', 'opencl', 'cpu'):
        dest = out/target
        dest.mkdir()
        results[target] = process(root, dest, copy.deepcopy(data), target, args.build)
    (out/'report.json').write_text(json.dumps(results, indent=2)+'\n')
    print('Compatibility report', out/'report.json', '(numerical validation not run)')
    return int(any(r['failed'] for r in results.values()))


def process(root, out, data, target, compile_outputs):
    data.update(target=target, build_requested=compile_outputs, validation='not run')
    for row in data['files']:
        if row['blockers']:
            continue
        try:
            convert(root, out, row, target, compile_outputs)
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            row['blockers'].append(str(exc))
    count = sum(len(r['artifacts']) for r in data['files'])
    problems = sum(len(r['blockers']) for r in data['files']) + len(data['errors'])
    report = out/'report.json'
    report.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    for row in [r for r in data['files'] if r['blockers']][:5]:
        print(row['path'], '-', row['blockers'][0][:180])
    print(f"{len(data['files'])} files scanned, {count} artifacts, {problems} blockers. Report: {report}")
    compiled = [a for r in data['files'] for a in r['artifacts']
                if a.endswith(('.exe','.so','.bc','.spv'))]
    return dict(failed=int(bool(problems or not count)), blockers=problems,
                generated=count-len(compiled), compiled=compiled, validation='not run',
                build_requested=compile_outputs)


def summary(root):
    data = inventory(root)
    rows = data['files']
    count = sum(len(r.get('kernels', [])) for r in rows)
    print(f'{root}: {len(rows)} source/build files, {count} kernel candidates.')
    deps = sorted({d for row in rows for d in row.get('dependencies', [])})
    if 'wmma::mma_sync' in deps:
        print('WMMA detected. Adapters support the pinned cudaTensorCoreGemm operation only.')
    if deps:
        print('Check dependencies:', ', '.join(deps[:12]))
    if data['errors'] or any(r['blockers'] for r in rows):
        print('Some files need review. Use ucc --scan for a JSON inventory.')


def guide(root, phrase):
    if phrase in ('scan', 'scan project', 'scan this project', 'scan my project'):
        summary(root)
        return 0
    if phrase.rstrip('.') == 'crawl this project and build it for everything':
        phrase = 'build project for all'
    m = re.fullmatch(r'(port|build|translate)(?: (?:my |this |the )?project)?'
                     r'(?: (?:to |for )?(cpu|opencl|vulkan|all|everything))?', phrase)
    if not m:
        return None
    target = 'all' if m[2]=='everything' else m[2] or 'vulkan'
    args = [str(root)] + (['--all'] if target=='all' else ['--target',target])
    if m[1] == 'build':
        print(f'Compile generated {target} files from {root}. Only build trusted code.')
        if input('Continue? [y/N] ').strip().lower() not in ('y','yes'):
            print('Cancelled.')
            return 0
        args.append('--build')
    if root.parent == root:
        print('Choose a project directory with open PATH.')
        return 2
    out = root.with_name(root.name + '-ucc-' + target)
    base = out
    index = 1
    while out.exists() or out.is_symlink():
        index += 1
        out = base.with_name(base.name + '-' + str(index))
    try:
        return main(args + ['-o', str(out)])
    except OSError as exc:
        print(exc)
        return 1
