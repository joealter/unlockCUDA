"""Static candidate dependency graph. Never import or run project code."""
import ast
from collections import deque
import posixpath
import re


def trace(root, data, entry, dependencies=()):
    rows = {r['path']:r for r in data['files']}
    file_paths = {name: root/name for name in rows}
    roots = {}
    scan_errors = list(data['errors'])
    if entry not in rows:
        raise ValueError('entry must be a scanned file relative to the project root')
    for index,(folder,inventory) in enumerate(dependencies):
        prefix = f'@dependency-{index}/'
        if any(path.startswith(prefix) for path in rows):
            raise ValueError('reserved dependency prefix collision')
        roots[prefix] = str(folder)
        scan_errors.extend(inventory['errors'])
        for item in inventory['files']:
            key = prefix+item['path']
            file_paths[key] = folder/item['path']
            rows[key] = item
    from collections import defaultdict
    aliases = defaultdict(set)
    for candidate in rows:
        if candidate.endswith('.py'):
            aliases[posixpath.basename(candidate)].add(candidate)
            parts = candidate.split('/')
            for i in range(1,len(parts)-1):
                if '/'.join(parts[:i])+'/setup.py' in rows:
                    aliases['/'.join(parts[i:])].add(candidate)
    todo = deque([entry])
    parent = {entry:None}
    nodes = {}
    while todo:
        path = todo.popleft()
        row = rows[path]
        folder = posixpath.dirname(path)
        node = nodes[path] = dict(via=parent[path], edges=[], unresolved=[],
                                  kernels=row.get('kernels',[]), blockers=list(row['blockers']))
        if 'dependencies' not in row:
            continue

        def link(name, candidates, line, required=True):
            for dest in candidates:
                dest = posixpath.normpath(dest)
                if dest in rows:
                    node['edges'].append(dict(name=name,path=dest,line=line))
                    if dest not in parent:
                        parent[dest] = path
                        todo.append(dest)
                    return
            if required:
                node['unresolved'].append(dict(name=name,line=line))

        def module(name,line,required=True):
            base = name.replace('.', '/')
            suffixes = ('.py','/__init__.py')
            candidates = [p+base+s for p in ('','src/',folder+'/') for s in suffixes]
            candidates.extend(p+base+s for prefix in roots for p in (prefix,prefix+'src/') for s in suffixes)
            if '/' in base:
                matches = set().union(*(aliases[base+s] for s in suffixes))
                if len(matches)==1:
                    candidates.extend(matches)
            link(name,candidates,line,required)

        try:
            text = file_paths[path].read_text(encoding='utf-8')
            if path.endswith(('.js','.jsx','.cjs')):
                for line,src in enumerate(text.splitlines(),1):
                    for name in re.findall(r"""(?:\brequire\s*\(\s*|\bfrom\s+|\bimport\s+)['"]([^'"]+)['"]""",src):
                        candidates = [posixpath.join(folder,name)+s for s in ('','.js','.cjs','.jsx','/index.js')] if name.startswith('.') else []
                        link(name,candidates,line)
                    for name in re.findall(r"""['"]([\w.-]+\.py)['"]""",src):
                        matches = aliases[name]
                        link(name,matches if len(matches)==1 else [],line)
            elif path.endswith('.py'):
                package = folder.split('/') if folder else []
                if package and package[0]+'/' in roots:
                    package = package[1:]
                if package[:1]==['src']:
                    package = package[1:]
                tree = ast.parse(text)
                node['native_ops'] = sorted(set(re.findall(
                    r'\btorch\.ops\.\w+\.\w+',text)))
                node['model_components'] = {}
                for cls in tree.body:
                    if isinstance(cls,ast.ClassDef):
                        calls = {call.func.id for call in ast.walk(cls)
                                 if isinstance(call,ast.Call) and isinstance(call.func,ast.Name)
                                 and call.func.id[:1].isupper()}
                        if calls:
                            node['model_components'][cls.name] = sorted(calls)
                node['definitions'] = [n.name for n in tree.body if isinstance(n,
                    (ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef))]
                for n in ast.walk(tree):
                    if isinstance(n,ast.Import):
                        for a in n.names:
                            module(a.name,n.lineno)
                    elif isinstance(n,ast.ImportFrom):
                        parts = []
                        if n.level:
                            if n.level>len(package):
                                node['blockers'].append(f'outside package at line {n.lineno}')
                                continue
                            parts = package[:len(package)-n.level+1]
                        base = '.'.join(parts+([n.module] if n.module else []))
                        module(base,n.lineno,bool(n.module))
                        for a in n.names:
                            if a.name!='*':
                                module(base+'.'+a.name,n.lineno,not n.module)
                    elif isinstance(n,ast.Call):
                        func = getattr(n.func,'attr',getattr(n.func,'id',''))
                        if func in ('load','CUDAExtension','CppExtension'):
                            sources = next((k.value for k in n.keywords if k.arg=='sources'),
                                           n.args[1] if len(n.args)>1 else None)
                            if isinstance(sources,(ast.List,ast.Tuple)):
                                for item in sources.elts:
                                    if isinstance(item,ast.Constant) and isinstance(item.value,str):
                                        link(item.value,[posixpath.join(folder,item.value),item.value],item.lineno)
                                    else:
                                        node['unresolved'].append(dict(name='computed source',line=item.lineno))
                            elif sources is not None or func!='load':
                                node['unresolved'].append(dict(name='computed sources',line=n.lineno))
                        if func in ('import_module','__import__','load_library','CDLL','load_inline'):
                            if (func in ('import_module','__import__') and n.args and
                                isinstance(n.args[0],ast.Constant) and isinstance(n.args[0].value,str)):
                                module(n.args[0].value,n.lineno)
                            else:
                                node['unresolved'].append(dict(name=func,line=n.lineno))
            else:
                for line,s in enumerate(text.splitlines(),1):
                    match = re.match(r'^\s*#\s*include\s*["<]([^">]+)',s)
                    if match:
                        name = match[1]
                        link(name,[posixpath.join(folder,name),name,'include/'+name]+
                             [prefix+sub+name for prefix in roots for sub in ('','include/')],line)
                    if path.endswith(('CMakeLists.txt','.cmake','Makefile')):
                        for name in re.findall(r'[\w./+-]+\.(?:cu|cpp|cc|cxx|c|cmake)\b',s.split('#')[0]):
                            link(name,[posixpath.join(folder,name),name],line)
        except (OSError,ValueError,SyntaxError,RecursionError) as e:
            node['blockers'].append(str(e))
    return dict(entry=entry, nodes=nodes, dependency_roots=roots, scan_errors=scan_errors,
                unresolved_count=sum(len(n['unresolved']) for n in nodes.values()))


def architecture_trace(root, data, arch):
    """Find literal TensorRT model registrations, independent of lazy imports."""
    matches = []
    skipped = []
    for row in data['files']:
        path = row['path']
        if not path.endswith('.py') or row['blockers']:
            continue
        try:
            source = (root/path).read_text(encoding='utf-8')
            if 'register_auto_model' not in source or arch not in source:
                continue
            for cls in ast.walk(ast.parse(source)):
                if not isinstance(cls,ast.ClassDef):
                    continue
                for dec in cls.decorator_list:
                    if (isinstance(dec,ast.Call) and dec.args and
                        getattr(dec.func,'id',getattr(dec.func,'attr',None))=='register_auto_model'
                        and isinstance(dec.args[0],ast.Constant) and dec.args[0].value==arch):
                        matches.append(dict(path=path,line=dec.lineno,symbol=cls.name))
        except (OSError,ValueError,SyntaxError,RecursionError) as exc:
            skipped.append([path,str(exc)])
    if len(matches)!=1:
        raise ValueError(f'{arch}: expected one registration, found {matches}, scan errors {skipped}')
    graph = trace(root,data,matches[0]['path'])
    graph.update(architecture=arch,registration=matches[0],registration_errors=skipped)
    return graph
