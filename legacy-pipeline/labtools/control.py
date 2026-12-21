"""Worktree assignments and observable lab jobs. No process launching or process killing."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import getpass
import os
from pathlib import Path
import socket
import subprocess

from .artifacts import atomic_json, locked, read_json
from .paths import ROOT

# The launch template's outcome section: a note that still holds it has not been written by the experimenter.
PENDING_OUTCOME = '## Outcome\n\nPending.\n'


def now():
    return datetime.now(timezone.utc).isoformat()


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()


def worktrees(root=ROOT):
    return [Path(line[9:]) for line in git(root, 'worktree', 'list', '--porcelain').splitlines()
            if line.startswith('worktree ')]


def assignment(root=ROOT, owner=None):
    path = Path(root) / 'build/lab/assignment.json'
    context = read_json(path) if path.exists() else {}
    return {**context, 'owner': owner or context.get('owner') or getpass.getuser()}


def new_experiment(name, owner=None, hypothesis=None, owns=None, *, root=ROOT, path=None, base=None,
                   input_root=None, recipe=None, template=None, bundle=None, stage_store=None,
                   representation_store=None, stages=None, acceptance=None, revisit=None, task_id=None, claim=None,
                   learning=None):
    from copy import deepcopy
    from .startup import common_dir, definition, primary_root, safe_name
    from .registry import Registry
    root = Path(root).resolve()
    safe_name(name)
    registry = Registry(root)
    if task_id:
        if any(v is not None for v in (owner, hypothesis, owns, base, input_root, recipe, template, bundle,
                                       stage_store, representation_store, stages, acceptance, revisit, learning)):
            raise ValueError('claimed tasks supply their pinned definition; only name/path/task/claim may be supplied')
        task = registry.show('task', task_id)
        registry.check_claim(task, claim)
        spec, owner = task['definition'], task['owner']
    else:
        if claim:
            raise ValueError('--claim requires --task')
        if not owner or not owner.strip():
            raise ValueError('an owner is required')
        spec = definition(name, hypothesis, owns, root=root, base=base or 'HEAD', input_root=input_root,
                          recipe=recipe, template=template, bundle=bundle, stage_store=stage_store,
                          representation_store=representation_store, stages=stages, acceptance=acceptance,
                          revisit=revisit or '', learning=learning)
    main = primary_root(root)
    path = Path(path or main.parent / f'{main.name}-{name}').resolve()
    if any(path == checkout or path.is_relative_to(checkout) for checkout in worktrees(root)):
        # Existing registered worktrees can be resumed below; never nest a new one.
        if path not in worktrees(root):
            raise ValueError('worktree path must be new and outside the current checkout')
        if not any(e.get('worktree') == str(path) for e in registry.list('experiment')):
            raise ValueError('worktree path must be new and outside the current checkout')
    config = deepcopy(spec['config']); config['name'] = name
    branch = f'lab/{name}'
    with locked(common_dir(root) / 'lab-new.lock'):
        existing = [e for e in registry.list('experiment') if e.get('worktree') == str(path)]
        if path.exists() and not existing:
            raise ValueError('worktree path must be new and outside the current checkout')
        branch_exists = subprocess.run(['git', '-C', str(root), 'show-ref', '--verify', '--quiet',
                                        'refs/heads/' + branch]).returncode == 0
        if branch_exists and not any(e.get('name') == name for e in existing):
            raise ValueError('branch already exists outside this launch; choose a new experiment name')
        for suffix in ('json', 'md', 'result.json', 'learning.json'):
            found = subprocess.run(['git', '-C', str(root), 'cat-file', '-e',
                                    f"{spec['base_commit']}:experiments/{name}.{suffix}"], capture_output=True)
            if found.returncode == 0:
                raise ValueError('experiment name already exists at the selected base')
        exp = registry.reserve(name, owner, str(path), spec, task_id, claim)
        if not path.exists():
            # A crash can leave the branch behind before Git registers its worktree.
            if branch_exists and git(root, 'rev-parse', branch) != spec['base_commit']:
                raise ValueError('reserved branch has unexpected commits; inspect it before resuming')
            args = [str(path), branch] if branch_exists else ['-b', branch, str(path), spec['base_commit']]
            subprocess.run(['git', '-C', str(root), 'worktree', 'add', *args],
                           check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if git(path, 'branch', '--show-current') != branch:
            raise ValueError('reserved worktree is on a different branch')
        context_path = path / 'build/lab/assignment.json'
        if exp['state'] == 'active':
            context = read_json(context_path)
            if context.get('experiment_id') != exp['id']:
                raise ValueError('worktree assignment differs from its registry record')
            registry.validate(exp['id'])
        else:
            if git(path, 'rev-parse', 'HEAD') != spec['base_commit']:
                raise ValueError('incomplete launch has unexpected commits; inspect the reserved worktree')
            context = {'format': 2, 'name': name, 'owner': owner, 'owns': spec['owns'],
                       'created_at': exp['created_at'], 'base_commit': spec['base_commit'],
                       'input_root': spec['input_root'], 'champion': spec['champion'], 'state': 'active',
                       'stores': spec['stores'], 'recipe': spec['recipe'], 'bundle': spec['bundle'],
                       'hypothesis': spec['hypothesis'], 'stages': spec['stages'], 'acceptance': spec['acceptance'],
                       **({'learning': spec['learning']} if spec.get('learning') else {}),
                       'experiment_id': exp['id'], 'task_id': task_id, 'claim': claim,
                       'registry': str(registry.path)}
            experiment_path = path / f'experiments/{name}.json'
            if experiment_path.exists() and read_json(experiment_path) != config:
                raise ValueError('incomplete launch config was edited; refusing to overwrite it')
            atomic_json(experiment_path, config)
            if spec.get('learning'):
                learning_path = path / f'experiments/{name}.learning.json'
                if learning_path.exists() and read_json(learning_path) != spec['learning']:
                    raise ValueError('incomplete launch learning was edited; refusing to overwrite it')
                atomic_json(learning_path, spec['learning'])
            note = path / f'experiments/{name}.md'
            if not note.exists():
                note.write_text(f"# {name}\n\n## Hypothesis\n\n{spec['hypothesis']}\n\n"
                                f'{PENDING_OUTCOME}\n## Evidence\n\nRecord commit/result/manifest.\n\n'
                                f"## Revisit when\n\n{spec['revisit'] or 'Record the condition after the experiment.'}\n")
            atomic_json(context_path, context)
            registry.activate(exp['id'])
    return {'worktree': str(path), 'branch': branch, 'experiment': f'experiments/{name}.json',
            'runs_root': str(path / 'build/lab'), 'assignment': context,
            'next': ('Read POLICY.md and docs/agents/independent.md; bootstrap, doctor, check; then '
                     f"lab plan --experiment experiments/{name}.json and lab run --experiment experiments/{name}.json"
                     if spec['recipe'] != 'legacy' else 'Use the explicit legacy scoring/evaluation workflow.')}


def finish_experiment(outcome, revisit, evidence=(), commit='HEAD', *, root=ROOT):
    from .registry import Registry
    from .artifacts import file_hash, identity, source_identity
    from .learning import read as read_learning
    root = Path(root).resolve()
    context = assignment(root)
    if not context.get('experiment_id'):
        raise ValueError('this worktree has no registry-backed assignment; index historical notes with lab experiments index')
    if not outcome.strip() or not revisit.strip():
        raise ValueError('completion requires an outcome and a revisit condition')
    revision = git(root, 'rev-parse', '--verify', f'{commit}^{{commit}}')
    subprocess.run(['git', '-C', str(root), 'merge-base', '--is-ancestor', revision, 'HEAD'], check=True)
    files = []
    for value in evidence:
        path = Path(value)
        path = (path if path.is_absolute() else root / path).resolve()
        if not path.is_file():
            raise ValueError(f'evidence must be an existing file: {path}')
        files.append({'path': str(path), 'sha256': file_hash(path), 'bytes': path.stat().st_size})
    config = root / f"experiments/{context['name']}.json"
    source = source_identity(root)
    # Our own completion receipt must not make an identical interrupted finish differ.
    source['files'].pop(f"experiments/{context['name']}.result.json", None)
    source['sha256'] = identity(source['files'])
    result = {'outcome': outcome.strip(), 'revisit': revisit.strip(), 'commit': revision, 'source': source, 'evidence': files,
              'config': {'path': str(config), 'sha256': file_hash(config), 'document': read_json(config)}}
    learning_path = root / f"experiments/{context['name']}.learning.json"
    if learning_path.exists():
        result['learning'] = read_learning(learning_path)
    elif context.get('learning'):
        raise ValueError('assignment learning file is missing; restore it or record an explicit empty object')
    summary = root / f"experiments/{context['name']}.result.json"
    registry = Registry(root)
    if summary.exists():
        existing = registry.show('experiment', context['experiment_id'])
        existing.pop('history')
        if read_json(summary) != existing:
            raise ValueError('completion summary exists with different evidence; it will not be overwritten')
    record = registry.finish(context['experiment_id'], result)
    atomic_json(summary, record)
    details = '\n'.join(f"- `{x['path']}` — SHA256 `{x['sha256']}`" for x in files) or 'No artifact files supplied.'
    note = root / f"experiments/{context['name']}.md"
    text = note.read_text() if note.is_file() else ''
    if not text.strip() or PENDING_OUTCOME in text:
        # Missing, or still the launch template: write the generated memory.
        note.write_text(
            f"# {context['name']}\n\n## Hypothesis\n\n{context['hypothesis']}\n\n"
            f"## Outcome\n\n{result['outcome']}\n\n## Evidence\n\nCommit `{revision}`.\n\n{details}\n\n"
            f"## Revisit when\n\n{result['revisit']}\n")
    else:
        # The experimenter wrote the memory: keep it and append the receipt once (a repeated finish adds nothing).
        receipt = (f"## Completion receipt\n\nRecorded by `lab finish` at commit `{revision}` "
                   f"(`experiments/{context['name']}.result.json`).\n\n{details}\n")
        if receipt not in text:
            note.write_text(text.rstrip('\n') + '\n\n' + receipt)
    atomic_json(root / 'build/lab/assignment.json', {**context, 'state': 'completed', 'result_commit': revision})
    return record


def process_start(pid):
    try:
        with subprocess.Popen(['ps', '-p', str(pid), '-o', 'lstart='], text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as process:
            out, _ = process.communicate()
            return out.strip() if process.returncode == 0 else ''
    except OSError:
        return ''


@contextmanager
def job(root, manifest, kind, result_path=None):
    """Call while holding .run.lock. job.json is mutable observation, excluded from output hashes."""
    record = {'format': 1, 'kind': kind, 'status': 'running', 'pid': os.getpid(),
              'host': socket.gethostname(), 'process_start': process_start(os.getpid()), 'started_at': now(),
              'owner': manifest.get('assignment', {}).get('owner', getpass.getuser()),
              'source_revision': manifest.get('source', {}).get('git_commit', 'unrecorded'),
              'base_revision': manifest.get('assignment', {}).get('base_commit'),
              'champion': manifest.get('assignment', {}).get('champion'),
              'result_path': str(Path(result_path).resolve()) if result_path else None}
    atomic_json(Path(root) / 'job.json', record)
    try:
        yield record
        completed = record.get('exit_code') == 0 or (kind == 'evaluate' and record.get('exit_code') == 2)
        record['status'] = 'completed' if completed else 'failed'
    except BaseException:
        record.update(status='failed', exit_code=1)
        raise
    finally:
        record['finished_at'] = now()
        atomic_json(Path(root) / 'job.json', record)


def observed_state(record):
    if record.get('status') != 'running':
        return record.get('status', 'unknown')
    if record.get('host') != socket.gethostname():
        return 'unknown (other host)'
    if not record.get('process_start'):
        return 'unknown (no process identity)'
    start = process_start(record.get('pid', -1))
    return 'running' if start and start == record.get('process_start') else 'interrupted'


def status(root=ROOT, runs_root=None, local=False):
    from .registry import Registry
    registry = Registry(root)
    tasks = registry.list('task')
    recorded = {e['id']: e for e in registry.list('experiment')}
    roots = [Path(root)] if local or runs_root else worktrees(root)
    entries, assignments, errors = [], [], []
    seen_stores = set()
    for checkout in roots:
        store = Path(runs_root) if runs_root else checkout / 'build/lab'
        context_path = checkout / 'build/lab/assignment.json'
        try:
            context = read_json(context_path) if context_path.exists() else {}
            if context.get('experiment_id') in recorded:
                context['state'] = recorded[context['experiment_id']]['state']
            if context:
                assignments.append({'worktree': str(checkout), **context})
        except (OSError, ValueError) as error:
            errors.append({'path': str(context_path), 'error': str(error)})
            context = {}
        if store.resolve() in seen_stores:
            continue  # legacy worktrees can still point at the same shared build; report its jobs once
        seen_stores.add(store.resolve())
        # Only manifests at the documented depth; never traverse multi-GB cache/weight directories.
        for path in sorted(store.glob('*/*/manifest.json')):
            try:
                manifest = read_json(path)
                if not isinstance(manifest, dict):
                    raise ValueError('manifest must be an object')
                # Sealed scientific bundles can occupy the same directory depth.
                # Their contracts describe artifacts, not registered job activity.
                if 'experiment' not in manifest and isinstance(manifest.get('contract'), str):
                    continue
                run = path.parent
                activity = read_json(run / 'job.json') if (run / 'job.json').exists() else {}
                legacy = read_json(run / 'run.json') if (run / 'run.json').exists() else {}
                result_path = Path(activity.get('result_path') or run / 'evaluation') / 'result.json'
                result = read_json(result_path) if result_path.exists() else {}
                state = observed_state(activity) if activity else ('completed' if result else legacy.get('status', 'prepared'))
                if state == 'running' and not activity:
                    state = 'unknown (no job record)'
                assigned = manifest.get('assignment', context)
                entries.append({'workspace': str(run), 'name': manifest['experiment']['name'], 'status': state,
                                'owner': activity.get('owner', assigned.get('owner', 'unrecorded')),
                                'pid': activity.get('pid'), 'host': activity.get('host'),
                                'source_revision': manifest['source']['git_commit'],
                                'base_revision': assigned.get('base_commit'), 'champion': assigned.get('champion'),
                                'task_id': assigned.get('task_id'), 'experiment_id': assigned.get('experiment_id'),
                                'baseline': manifest['experiment'].get('baseline'),
                                'promotion': result.get('promotion', {}).get('status'),
                                'result': str(result_path) if result else None})
            except (OSError, ValueError, KeyError) as error:
                errors.append({'path': str(path), 'error': str(error)})
    overlaps = []
    active = [a for a in assignments if a.get('state') in ('active', 'creating')]
    represented = {a.get('experiment_id') for a in active}
    active.extend({'owner': t['owner'], 'owns': t['definition']['owns']} for t in tasks
                  if t['state'] == 'claimed' and (not t['experiment_id'] or t['experiment_id'] not in represented))
    active.extend({'owner': e['owner'], 'owns': e['definition']['owns']} for e in recorded.values()
                  if e['state'] in ('creating', 'active') and not e.get('task_id') and e['id'] not in represented)
    for i, a in enumerate(active):
        for b in active[i + 1:]:
            for x in a['owns']:
                for y in b['owns']:
                    if Path(x).is_relative_to(y) or Path(y).is_relative_to(x):
                        overlaps.append({'owners': [a['owner'], b['owner']], 'paths': [x, y]})
    return {'format': 1, 'scope': 'lab-managed jobs only; legacy jobs are not registered',
            'assignments': assignments, 'jobs': entries, 'tasks': tasks,
            'registry': str(registry.path), 'ownership_overlaps': overlaps, 'errors': errors}
