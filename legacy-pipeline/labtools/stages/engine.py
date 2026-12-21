"""A small dependency runner. Recipe identities exclude experiment names, owners and paths.

Each worker gets explicit files, parameters and output destinations. This is provenance and
private output isolation, not an OS sandbox. Custom producers must declare dynamic imports
and non-Python source assets in ``code`` and all data dependencies in ``inputs``.
"""
from __future__ import annotations

import ast
import importlib.util
import os
import platform
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import uuid

from labtools.artifacts import (atomic_json, environment_identity, file_hash, identity,
                               locked, read_json, source_identity, tree_hashes)

ROOT = Path(__file__).resolve().parents[2]
BUILTINS = {name: f'labtools.stages.{name}:run' for name in ('snapshot', 'score', 'fit', 'predict', 'evaluate')}
OUTPUT_CONTRACTS = {'score': {'features': 'features/v1'},
                    'fit': {'model': 'tree-model/v1', 'oof': 'oof/v1'},
                    'predict': {'predictions': 'candidate-order/v1'},
                    'evaluate': {'evaluation': 'evaluation/v1'}}


def relative(value):
    p = Path(value)
    if not value or p.is_absolute() or '..' in p.parts or str(p) == '.':
        raise ValueError(f'expected a private relative path: {value}')
    return p


def fields(value, required, optional=()):
    if not isinstance(value, dict) or set(required) - value.keys() or value.keys() - set(required) - set(optional):
        raise ValueError(f'invalid fields; expected {required}, optional {optional}: {value}')


def module_path(name, root):
    base = root.joinpath(*name.split('.'))
    for p in (base.with_suffix('.py'), base / '__init__.py'):
        if p.is_file():
            return p
    return None


def source_files(entrypoint, extra, root=ROOT):
    """Hash local static import closure, package initializers, and declared dynamic dependencies."""
    module, sep, function = entrypoint.partition(':')
    if not sep or not re.fullmatch(r'[A-Za-z_]\w*', function):
        raise ValueError('producer must be a module:function')
    entry = module_path(module, root)
    if entry is None or entry.relative_to(root).parts[0] in ('data', 'build'):
        raise ValueError(f'producer must be repository source: {entrypoint}')
    # Infrastructure dispatches many unrelated commands. Bind its source, but do not
    # mistake every command's imports for dependencies of this producer.
    infrastructure = {'labtools/stages/engine.py', 'labtools/stages/worker.py', 'labtools/artifacts.py',
                      'labtools/control.py', 'labtools/paths.py', 'predict/paths.py'}
    todo = [entry] + [root / p for p in infrastructure]
    for value in extra:
        path = root / relative(value)
        if not path.exists():
            raise ValueError(f'missing declared code dependency: {value}')
        todo.extend(sorted(p for p in path.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
                    if path.is_dir() else [path])
    seen = {}
    while todo:
        p = todo.pop()
        rel = p.relative_to(root).as_posix()
        if rel in seen:
            continue
        if p.is_symlink():
            raise ValueError(f'code dependency is a symlink: {rel}')
        seen[rel] = file_hash(p)
        if p.suffix != '.py' or rel in infrastructure:
            continue
        parts = list(p.relative_to(root).with_suffix('').parts)
        package = '.'.join(parts[:-1])
        for parent in p.relative_to(root).parents:
            init = root / parent / '__init__.py'
            if init.is_file():
                todo.append(init)
        for node in ast.walk(ast.parse(p.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ''
                if node.level:
                    base = importlib.util.resolve_name('.' * node.level + base, package)
                names = [base] + [base + '.' + a.name for a in node.names if a.name != '*']
            for name in names:
                candidate = module_path(name, root)
                if candidate is not None:
                    todo.append(candidate)
    return seen


def load_pipeline(path, target=None, input_root=None):
    doc = read_json(path)
    if 'recipe' in doc:
        from labtools.recipes import resolve_experiment
        doc = resolve_experiment(path, doc, input_root)
    elif 'bundle' in doc:
        from labtools.bundles import resolve_experiment
        doc = resolve_experiment(path, doc, input_root)
    fields(doc, ('version', 'name', 'stages'), ('target',))
    if doc['version'] != 1 or not re.fullmatch(r'[A-Za-z0-9_-]+', doc['name']):
        raise ValueError('unsupported pipeline version or invalid name')
    stages = doc['stages']
    if not isinstance(stages, dict) or not stages:
        raise ValueError('pipeline requires stages')
    for name, s in stages.items():
        if not re.fullmatch(r'[A-Za-z0-9_-]+', name):
            raise ValueError(f'invalid stage name: {name}')
        fields(s, ('producer', 'inputs', 'outputs'), ('parameters', 'code'))
        if not isinstance(s['producer'], str) or not isinstance(s.get('parameters', {}), dict):
            raise ValueError('producer must be a string and parameters an object')
        if not isinstance(s.get('code', []), list) or not all(isinstance(p, str) for p in s.get('code', [])):
            raise ValueError('code must be a list of repository-relative paths')
        if not isinstance(s['inputs'], dict) or not isinstance(s['outputs'], dict) or not s['outputs']:
            raise ValueError('inputs and outputs must be objects; outputs cannot be empty')
        destinations = []
        for out in s['outputs'].values():
            fields(out, ('path', 'contract'))
            destinations.append(relative(out['path']))
            if not isinstance(out['contract'], str) or not out['contract']:
                raise ValueError('outputs require a versioned contract name')
        builtin = next((k for k, entry in BUILTINS.items() if s['producer'] in (k, entry)), None)
        if builtin in OUTPUT_CONTRACTS:
            actual = {name: out['contract'] for name, out in s['outputs'].items()}
            allowed = [OUTPUT_CONTRACTS[builtin]]
            if builtin == 'fit':
                allowed.append({**OUTPUT_CONTRACTS[builtin], 'lineage': 'competition-training/v1'})
            if actual not in allowed:
                raise ValueError(f'unsupported {s["producer"]} output contracts: {actual}')
        for i, a in enumerate(destinations):
            for b in destinations[i + 1:]:
                if a == b or a in b.parents or b in a.parents:
                    raise ValueError('overlapping output paths')
        for alias, inp in s['inputs'].items():
            if not isinstance(inp, dict):
                raise ValueError('each input must be a file or stage-output object')
            if 'file' in inp:
                fields(inp, ('file', 'contract'))
                if not isinstance(inp['file'], str) or not inp['file']:
                    raise ValueError('file inputs require a nonempty path')
            else:
                fields(inp, ('stage', 'output', 'contract'))
                upstream = stages.get(inp['stage'], {}).get('outputs', {}).get(inp['output'])
                if upstream is None or upstream['contract'] != inp['contract']:
                    raise ValueError(f'missing output or incompatible contract: {inp}')
            if not isinstance(inp['contract'], str) or not inp['contract']:
                raise ValueError('inputs require a versioned contract name')
            expected = None
            if builtin in ('score', 'fit', 'predict'):
                if alias == 'candidates':
                    expected = 'candidates/v1'
                elif alias.startswith('features_') or (builtin == 'fit' and alias.startswith('fold_features_')):
                    expected = 'features/v1'
                elif builtin == 'predict' and alias == 'model':
                    expected = 'tree-model/v1'
            elif builtin == 'evaluate':
                if alias in ('candidates_ordinary', 'candidates_kept', 'candidates_resampled'):
                    expected = 'candidates/v1'
                elif alias in ('candidate_ordinary', 'candidate_kept', 'candidate_resampled',
                               'baseline_ordinary', 'baseline_kept', 'baseline_resampled'):
                    expected = 'candidate-order/v1'
            if expected and inp['contract'] != expected:
                raise ValueError(f'{builtin} input {alias} requires {expected}, received {inp["contract"]}')
        if builtin == 'snapshot':
            if s['inputs'].keys() != s['outputs'].keys() or any(
                    inp['contract'] != s['outputs'][name]['contract'] for name, inp in s['inputs'].items()):
                raise ValueError('snapshot must preserve input names and contracts')
    target = target or doc.get('target')
    if target is None or target not in stages:
        raise ValueError('choose an existing --target (or pipeline target)')
    order, active, visited = [], set(), set()
    def visit(name):
        if name in active:
            raise ValueError(f'cycle at stage {name}')
        if name in visited:
            return
        active.add(name)
        for inp in stages[name]['inputs'].values():
            if 'stage' in inp:
                visit(inp['stage'])
        active.remove(name)
        visited.add(name)
        order.append(name)
    # Validate unused branches too, but run only the target's dependency closure.
    for name in stages:
        visit(name)
    order.clear(); visited.clear()
    visit(target)
    return doc, order


def verify_object(path, expected):
    record = read_json(path / 'artifact.json')
    if record.get('recipe') != expected or record.get('key') != identity(expected):
        raise ValueError(f'cached stage identity mismatch: {path}')
    validate_outputs(path / 'outputs', expected['outputs'])
    if tree_hashes(path / 'outputs') != record['files']:
        raise ValueError(f'cached stage output changed: {path}')
    return record


def validate_outputs(root, outputs):
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f'missing or linked stage output directory: {root}')
    for name, description in outputs.items():
        path = root / description['path']
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError(f'missing or linked stage output: {name}')


def plan(path, *, input_root=ROOT, store=None, target=None, representation_store=None):
    input_root = Path(input_root).resolve()
    doc, order = load_pipeline(path, target, input_root)
    from labtools.startup import stores
    configured = stores(ROOT, store, representation_store)
    store = Path(configured['stages'])
    environment = environment_identity()
    # Cross-worktree reuse is supported. Cross-machine floating-point equivalence is
    # not assumed; a portable environment policy can be added after certification.
    environment['host'] = platform.node()
    records, external = {}, {}
    estimates = {}
    if (store / 'timings').exists():
        for p in (store / 'timings').glob('*.json'):
            event = read_json(p)
            estimates.setdefault(event['producer'], []).append(event['seconds'])
    for name in order:
        s = doc['stages'][name]
        producer = BUILTINS.get(s['producer'], s['producer'])
        parameters = dict(s.get('parameters', {}))
        if producer == 'labtools.representations.stage:run':
            parameters.setdefault('object_store', configured['representations'])
        extra = list(s.get('code', []))
        if producer == BUILTINS['score']:
            scorer = s.get('parameters', {}).get('scorer', '')
            if not re.fullmatch(r'[a-z][a-z0-9_]*', scorer):
                raise ValueError('score stage requires a scorer name')
            plugin = module_path('predict.scorers.' + scorer, ROOT)
            if plugin is None:
                raise ValueError(f'unknown scorer: {scorer}')
            extra.append(str((plugin.parent if plugin.name == '__init__.py' else plugin).relative_to(ROOT)))
            if s.get('parameters', {}).get('representations'):
                extra.append('labtools/representations')
            # Shipped loss tables and calibration files are runtime assets, not Python imports.
            extra.extend(str(p.relative_to(ROOT)) for p in (ROOT / 'predict/scorers').rglob('*.json'))
        code = source_files(producer, extra)
        inputs, locations, blocked = {}, {}, []
        for alias, inp in s['inputs'].items():
            if 'file' in inp:
                p = Path(inp['file'])
                p = (p if p.is_absolute() else input_root / p).resolve()
                locations[alias] = str(p)
                if not p.is_file():
                    blocked.append(f'missing input {alias}: {p}')
                    inputs[alias] = {'missing': True, 'contract': inp['contract']}
                else:
                    if str(p) not in external:
                        external[str(p)] = {'sha256': file_hash(p), 'bytes': p.stat().st_size}
                    inputs[alias] = {**external[str(p)], 'contract': inp['contract']}
            else:
                parent = records[inp['stage']]
                output = doc['stages'][inp['stage']]['outputs'][inp['output']]
                inputs[alias] = {'stage_key': parent['key'], 'output': output}
                locations[alias] = str(store / 'objects' / parent['key'] / 'outputs' / output['path'])
                if parent['status'] == 'blocked':
                    blocked.append(f'upstream {inp["stage"]} is blocked')
        recipe = {'format': 1, 'producer': producer, 'code': code, 'environment': environment,
                  'parameters': parameters, 'inputs': inputs, 'outputs': s['outputs']}
        key = identity(recipe)
        cached = store / 'objects' / key
        artifact = verify_object(cached, recipe) if not blocked and cached.exists() else None
        status = 'blocked' if blocked else 'reuse' if artifact else 'run'
        estimate = statistics.median(estimates[producer]) if producer in estimates else None
        records[name] = {'name': name, 'key': key, 'status': status,
                         'reason': '; '.join(blocked) if blocked else 'verified completed artifact' if artifact else 'no completed artifact for these dependencies',
                         'estimated_seconds': 0 if artifact else estimate,
                         'saved_seconds': artifact['seconds'] if artifact else 0,
                         'recipe': recipe, 'locations': locations, 'artifact': str(cached)}
    return {'format': 1, 'name': doc['name'], 'target': order[-1], 'store': str(store), 'stores': configured,
            'stages': list(records.values()), 'external_inputs': external}


def validate_files(paths):
    for path, record in paths.items():
        p = Path(path)
        if not p.is_file() or file_hash(p) != record['sha256']:
            raise ValueError(f'input changed during execution: {p}')


def execute(path, *, input_root=ROOT, store=None, target=None, runs_root=None, representation_store=None):
    from labtools.registry import validate_assignment
    validate_assignment(ROOT)
    input_root = Path(input_root).resolve()
    planned = plan(path, input_root=input_root, store=store, target=target, representation_store=representation_store)
    if any(s['status'] == 'blocked' for s in planned['stages']):
        raise ValueError('pipeline blocked: ' + '; '.join(s['reason'] for s in planned['stages'] if s['status'] == 'blocked'))
    store = Path(planned['store'])
    run = Path(runs_root or os.environ.get('MASS_SPEC_RUNS_ROOT') or ROOT / 'build/lab').resolve() / planned['name'] / ('pipeline-' + uuid.uuid4().hex)
    if (ROOT / 'build').is_symlink() and run.is_relative_to((ROOT / 'build').resolve()):
        raise ValueError('whole build symlink is unsupported; use --runs-root and --input-root')
    run.mkdir(parents=True)
    source = source_identity()
    record = {'format': 1, 'name': planned['name'], 'target': planned['target'], 'status': 'running',
              'source': source, 'stages': [], 'plan': planned}
    atomic_json(run / 'run.json', record)
    from labtools.control import assignment, job
    manifest = {'format': 1, 'experiment': {'name': planned['name']}, 'source': source,
                'assignment': assignment(owner=os.environ.get('MASS_SPEC_OWNER')),
                'inputs': planned['external_inputs'], 'environment': environment_identity()}
    atomic_json(run / 'manifest.json', manifest)
    with locked(run / '.run.lock'), job(run, manifest, 'pipeline') as activity:
        try:
            for s in planned['stages']:
                validate_assignment(ROOT)
                key, recipe = s['key'], s['recipe']
                dest = store / 'objects' / key
                with locked(store / 'locks' / (key + '.lock')):
                    validate_assignment(ROOT)
                    if dest.exists():
                        artifact = verify_object(dest, recipe)
                        action = 'reused'
                    else:
                        work = run / s['name']
                        work.mkdir()
                        outputs = work / 'outputs'
                        outputs.mkdir()
                        request = {'inputs': s['locations'], 'outputs': {k: str(outputs / v['path']) for k, v in recipe['outputs'].items()},
                                   'parameters': recipe['parameters'], 'producer': recipe['producer'],
                                   'workspace': str(work), 'input_root': str(Path(input_root).resolve()),
                                   'contracts': {k: v['contract'] for k, v in recipe['outputs'].items()},
                                   'stores': planned['stores']}
                        for p in request['outputs'].values():
                            Path(p).parent.mkdir(parents=True, exist_ok=True)
                        request_path = work / 'request.json'
                        atomic_json(request_path, request)
                        # All producer data reads are declared; private caches never inherit a previous lab run.
                        env = {k: v for k, v in os.environ.items() if not k.startswith('MASS_SPEC_')}
                        env.update(MASS_SPEC_RUN=str(work), MASS_SPEC_IDENTITY=key, MASS_SPEC_INPUT_ROOT=str(input_root),
                                   GLACIER_SIM_CACHE=str(work / 'cache/glacier'), ICEBERG_SIM_CACHE=str(work / 'cache/iceberg'),
                                   NUMBA_CACHE_DIR=str(work / 'cache/numba'))
                        start = time.monotonic()
                        with (work / 'producer.log').open('w') as log:
                            result = subprocess.run([sys.executable, '-I', '-X', f'pycache_prefix={work / "cache/pycache"}',
                                                     str(Path(__file__).with_name('worker.py')), str(request_path)],
                                                    cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                        if result.returncode:
                            raise ValueError(f'stage {s["name"]} failed; see {work / "producer.log"}')
                        validate_assignment(ROOT)
                        validate_outputs(outputs, recipe['outputs'])
                        validate_files({s['locations'][alias]: spec for alias, spec in recipe['inputs'].items()
                                        if 'sha256' in spec})
                        for rel, digest in recipe['code'].items():
                            if file_hash(ROOT / rel) != digest:
                                raise ValueError(f'producer code changed during execution: {rel}')
                        # Recheck upstream artifacts before accepting a result, including during parallel readers.
                        parent_keys = {inp['stage_key'] for inp in recipe['inputs'].values() if 'stage_key' in inp}
                        for parent in planned['stages']:
                            if parent['key'] in parent_keys:
                                verify_object(Path(parent['artifact']), parent['recipe'])
                        artifact = {'format': 1, 'key': key, 'recipe': recipe, 'files': tree_hashes(outputs),
                                    'seconds': time.monotonic() - start, 'source': source, 'producer_log': str(work / 'producer.log')}
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        temp = Path(tempfile.mkdtemp(prefix='.publish-', dir=dest.parent))
                        try:
                            shutil.copytree(outputs, temp / 'outputs')
                            atomic_json(temp / 'artifact.json', artifact)
                            verify_object(temp, recipe)
                            for p in temp.rglob('*'):
                                p.chmod(0o555 if p.is_dir() else 0o444)
                            temp.chmod(0o555)
                            os.rename(temp, dest)
                        finally:
                            if temp.exists():
                                temp.chmod(0o755)
                                for p in temp.rglob('*'):
                                    p.chmod(0o755 if p.is_dir() else 0o644)
                                shutil.rmtree(temp)
                        atomic_json(store / 'timings' / (uuid.uuid4().hex + '.json'),
                                    {'producer': recipe['producer'], 'seconds': artifact['seconds']})
                        action = 'executed'
                    record['stages'].append({'name': s['name'], 'key': key, 'action': action, 'artifact': str(dest)})
                    if s['name'] == planned['target']:
                        for desc in recipe['outputs'].values():
                            if desc['contract'] == 'evaluation/v1':
                                result = read_json(dest / 'outputs' / desc['path'] / 'result.json')
                                record['promotion'] = result['promotion']['status']
                                activity['result_path'] = str(dest / 'outputs' / desc['path'])
                    atomic_json(run / 'run.json', record)
                    print(f'{action.upper()} {s["name"]}: {dest}', flush=True)
            validate_files(planned['external_inputs'])
            record['status'] = 'completed'
            activity['exit_code'] = 0
        except BaseException as error:
            record.update(status='failed', error=str(error))
            raise
        finally:
            atomic_json(run / 'run.json', record)
    return run, record


def display(report):
    for stage in report['stages']:
        seconds = stage['estimated_seconds']
        cost = 'unknown cost' if seconds is None else f'~{seconds:.1f}s'
        print(f'{stage["status"].upper():7} {stage["name"]}: {stage["reason"]} ({cost})')
    print(f'Target: {report["target"]}; store: {report["store"]}')
