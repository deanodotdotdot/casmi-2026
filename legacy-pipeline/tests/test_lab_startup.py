"""Staged defaults, immutable startup pins and cross-worktree cache use."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from test_lab_control import project, git
from labtools.artifacts import atomic_json, file_hash
from labtools.control import new_experiment
from labtools.startup import stores


def test_recipe_store_and_input_inheritance(project, tmp_path):
    a = new_experiment('first', 'one', 'h', ['one.py'], root=project, recipe='champion-training',
                       stage_store=tmp_path / 'stages', representation_store=tmp_path / 'molecules')
    b = new_experiment('second', 'two', 'h', ['two.py'], root=Path(a['worktree']))
    assert a['assignment']['stores'] == b['assignment']['stores']
    assert b['assignment']['input_root'] == str(project)
    doc = json.loads(Path(a['worktree'], 'experiments/first.json').read_text())
    assert doc['recipe'] == 'champion-training'
    assert doc['bundle'] == str(project / 'build/bundle.json')
    assert doc['bundle_sha256'] == file_hash(project / 'build/bundle.json')
    assert stores(Path(a['worktree']), stage=tmp_path / 'override')['stages'] == str(tmp_path / 'override')


def test_committed_template_and_legacy_are_explicit(project):
    before = git(project, 'rev-parse', 'HEAD')
    atomic_json(project / 'experiments/champion-pipeline.json', {'uncommitted': True})
    a = new_experiment('committed', 'one', 'h', ['one.py'], root=project, base=before)
    assert json.loads(Path(a['worktree'], 'experiments/committed.json').read_text())['recipe'] == 'champion-inference'
    b = new_experiment('old', 'two', 'h', ['two.py'], root=project, recipe='legacy')
    doc = json.loads(Path(b['worktree'], 'experiments/old.json').read_text())
    assert doc['method'] == 'baseline' and 'recipe' not in doc


def test_invalid_bundle_does_not_create_worktree_or_branch(project, tmp_path):
    (project / 'build/bundle.json').write_text('{}')
    with pytest.raises(ValueError, match='pinned identity'):
        new_experiment('bad', 'one', 'h', ['one.py'], root=project)
    assert not (tmp_path / 'repo-bad').exists()
    assert 'lab/bad' not in git(project, 'branch', '--list')


def install_lab(project):
    """A real tiny repository executable by subprocesses, with no production data."""
    source = Path(__file__).resolve().parents[1]
    shutil.copytree(source / 'labtools', project / 'labtools', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copyfile(source / 'predict/paths.py', project / 'predict/paths.py')
    shutil.copyfile(source / 'lab', project / 'lab')
    pipeline = {'version': 1, 'name': 'template', 'target': 'snapshot', 'stages': {
        'snapshot': {'producer': 'snapshot',
                     'inputs': {'value': {'file': 'build/table', 'contract': 'text/v1'}},
                     'outputs': {'value': {'path': 'value.txt', 'contract': 'text/v1'}}}}}
    atomic_json(project / 'experiments/tiny-pipeline.json', pipeline)
    git(project, 'add', '.'); git(project, 'commit', '-m', 'executable test lab')


def cli(root, *args, check=True):
    p = subprocess.run([sys.executable, str(root / 'lab'), *args], cwd=root, capture_output=True, text=True)
    if check:
        assert p.returncode == 0, p.stdout + p.stderr
    return p


def test_two_fresh_agents_share_cache_without_manual_flags(project):
    install_lab(project)
    a = json.loads(cli(project, 'new', 'worker-a', '--owner', 'one', '--hypothesis', 'same data', '--owns', 'a.py',
                       '--template', 'experiments/tiny-pipeline.json').stdout)
    b = json.loads(cli(project, 'new', 'worker-b', '--owner', 'two', '--hypothesis', 'same data', '--owns', 'b.py',
                       '--template', 'experiments/tiny-pipeline.json').stdout)
    ra, rb = Path(a['worktree']), Path(b['worktree'])
    assert 'EXECUTED snapshot' in cli(ra, 'run', '--experiment', 'experiments/worker-a.json').stdout
    assert 'REUSED snapshot' in cli(rb, 'run', '--experiment', 'experiments/worker-b.json').stdout
    planned = json.loads(cli(rb, 'plan', '--experiment', 'experiments/worker-b.json', '--json').stdout)
    assert planned['store'] == str(project / 'build/lab/stage-store')
    assert planned['stages'][0]['status'] == 'reuse'
    assert not (ra / 'build/lab/stage-store').exists()


def test_pinned_bundle_is_checked_by_both_resolvers(tmp_path, monkeypatch):
    from labtools.bundles import resolve_experiment as bundle
    from labtools.recipes import resolve_experiment as named
    p = tmp_path / 'bundle.json'; p.write_text('{}')
    base = {'version': 1, 'name': 'test', 'bundle': str(p), 'bundle_sha256': file_hash(p)}
    p.write_text('{"changed":true}')
    for resolver, doc in [(bundle, base), (named, {**base, 'recipe': 'champion-inference'})]:
        with pytest.raises(ValueError, match='experiment pin'):
            resolver(tmp_path / 'config.json', doc)


def test_declared_molecular_store_under_shared_root_is_used_exactly(tmp_path):
    import pandas as pd
    from labtools.representations.stage import run
    from labtools.representations.store import CONTRACT
    work = tmp_path / 'work'; work.mkdir()
    pd.DataFrame({'smiles': ['CCO']}).to_parquet(work / 'requests.parquet')
    shared = tmp_path / 'main'
    configured = shared / 'build/lab/molecules'
    request = {'parameters': {'kind': 'ranker-fingerprints'},
               'inputs': {'requests': str(work / 'requests.parquet')},
               'outputs': {'representations': str(work / 'fingerprints.json')},
               'workspace': str(work), 'input_root': str(shared),
               'contracts': {'representations': CONTRACT}, 'stores': {'representations': str(configured)}}
    assert run(request)['computed'] == 1
    assert run(request)['reused'] == 1
    assert configured.is_dir() and not (work / 'representations-store').exists()
    request['parameters']['object_store'] = str(shared / 'unassigned')
    with pytest.raises(ValueError, match='read-only'):
        run(request)
