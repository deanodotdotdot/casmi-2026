import copy
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

import pytest

from labtools.stages.engine import ROOT, execute, plan, source_files


def file_input(path, contract='text/v1'):
    return {'file': str(path), 'contract': contract}


def edge(stage, output='value', contract='text/v1'):
    return {'stage': stage, 'output': output, 'contract': contract}


def output(path='value.txt', contract='text/v1'):
    return {'path': path, 'contract': contract}


def recipe(tmp):
    (tmp / 'input.txt').write_text('base')
    a = {'producer': 'snapshot', 'inputs': {'value': file_input('input.txt')}, 'outputs': {'value': output()}}
    b = {'producer': 'labtools.stage_tests.producers:transform', 'inputs': {'value': edge('a')},
         'outputs': {'value': output()}, 'parameters': {'append': '+b'}}
    c = copy.deepcopy(b)
    c['inputs']['value'] = edge('b')
    c['parameters']['append'] = '+c'
    doc = {'version': 1, 'name': 'first', 'target': 'c', 'stages': {'a': a, 'b': b, 'c': c}}
    path = tmp / 'pipeline.json'
    path.write_text(json.dumps(doc))
    kw = {'input_root': tmp, 'store': tmp / 'store', 'runs_root': tmp / 'runs'}
    return path, doc, kw


def plans(path, kw):
    return plan(path, **{k: v for k, v in kw.items() if k != 'runs_root'})


def test_plan_is_read_only_and_reuse_survives_experiment_and_path_changes(tmp_path):
    path, doc, kw = recipe(tmp_path)
    before = sorted(str(p) for p in tmp_path.rglob('*'))
    initial = plans(path, kw)
    assert [s['status'] for s in initial['stages']] == ['run'] * 3
    assert sorted(str(p) for p in tmp_path.rglob('*')) == before
    _, run = execute(path, **kw)
    assert [s['action'] for s in run['stages']] == ['executed'] * 3
    assert Path(run['stages'][-1]['artifact'], 'outputs/value.txt').read_text() == 'base+b+c'
    doc['name'] = 'another-experiment'
    (tmp_path / 'identical.txt').write_text('base')
    doc['stages']['a']['inputs']['value']['file'] = 'identical.txt'
    path.write_text(json.dumps(doc))
    assert [s['status'] for s in plans(path, kw)['stages']] == ['reuse'] * 3
    _, rerun = execute(path, **kw)
    assert all(s['action'] == 'reused' for s in rerun['stages'])


def test_only_affected_downstream_stages_change(tmp_path):
    path, doc, kw = recipe(tmp_path)
    execute(path, **kw)
    doc['stages']['c']['parameters']['append'] = '+different'
    path.write_text(json.dumps(doc))
    assert [s['status'] for s in plans(path, kw)['stages']] == ['reuse', 'reuse', 'run']
    (tmp_path / 'input.txt').write_text('new-data')
    assert [s['status'] for s in plans(path, kw)['stages']] == ['run'] * 3


def test_missing_inputs_cycles_contracts_and_target_selection(tmp_path):
    path, doc, kw = recipe(tmp_path)
    (tmp_path / 'input.txt').unlink()
    assert [s['status'] for s in plans(path, kw)['stages']] == ['blocked'] * 3
    with pytest.raises(ValueError, match='blocked'):
        execute(path, **kw)
    doc['stages']['a']['inputs']['value'] = edge('c')
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='cycle'):
        plans(path, kw)
    doc['stages']['a']['inputs']['value'] = file_input('input.txt')
    doc['stages']['b']['inputs']['value']['contract'] = 'incompatible/v2'
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='incompatible contract'):
        plans(path, kw)
    doc['stages']['b']['inputs']['value']['contract'] = 'text/v1'
    path.write_text(json.dumps(doc))
    p = plan(path, input_root=tmp_path, store=kw['store'], target='a')
    assert [s['name'] for s in p['stages']] == ['a']


def test_failed_stage_never_publishes_and_finished_upstream_is_resumable(tmp_path):
    path, doc, kw = recipe(tmp_path)
    doc['stages']['b']['parameters']['fail'] = True
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='stage b failed'):
        execute(path, **kw)
    p = plans(path, kw)
    assert [s['status'] for s in p['stages']] == ['reuse', 'run', 'run']
    assert not Path(p['stages'][1]['artifact']).exists()
    assert json.loads(next((tmp_path / 'runs').rglob('run.json')).read_text())['status'] == 'failed'


def test_corruption_fails_instead_of_silently_rebuilding(tmp_path):
    path, _, kw = recipe(tmp_path)
    _, run = execute(path, **kw)
    product = Path(run['stages'][0]['artifact'], 'outputs/value.txt')
    product.chmod(0o644)
    product.write_text('tampered')
    with pytest.raises(ValueError, match='output changed'):
        plans(path, kw)


def test_cached_empty_directory_must_still_exist(tmp_path):
    path, doc, kw = recipe(tmp_path)
    doc['stages']['a']['producer'] = 'labtools.stage_tests.producers:empty_directory'
    doc['target'] = 'a'
    path.write_text(json.dumps(doc))
    _, run = execute(path, **kw)
    outputs = Path(run['stages'][0]['artifact'], 'outputs')
    outputs.chmod(0o755)
    (outputs / 'value.txt').rmdir()
    with pytest.raises(ValueError, match='missing or linked stage output'):
        plans(path, kw)


def test_relative_run_root_and_owner_override(tmp_path, monkeypatch):
    path, doc, kw = recipe(tmp_path)
    doc['target'] = 'b'
    path.write_text(json.dumps(doc))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('MASS_SPEC_OWNER', 'explicit-owner')
    kw['runs_root'] = Path('relative-runs')
    run, record = execute(path, **kw)
    assert run.is_absolute() and run.is_relative_to(tmp_path / 'relative-runs')
    assert Path(record['stages'][-1]['artifact'], 'outputs/value.txt').read_text() == 'base+b'
    assert json.loads((run / 'manifest.json').read_text())['assignment']['owner'] == 'explicit-owner'
    assert json.loads((run / 'job.json').read_text())['owner'] == 'explicit-owner'


def test_two_experiments_publish_one_artifact(tmp_path):
    path, doc, kw = recipe(tmp_path)
    doc['target'] = 'b'
    doc['stages']['b']['parameters']['delay'] = .2
    path.write_text(json.dumps(doc))
    with ThreadPoolExecutor(2) as pool:
        runs = list(pool.map(lambda _: execute(path, **kw)[1], range(2)))
    assert runs[0]['stages'][-1]['artifact'] == runs[1]['stages'][-1]['artifact']
    assert sorted(r['stages'][-1]['action'] for r in runs) == ['executed', 'reused']


def test_undeclared_mutation_of_bound_input_fails(tmp_path):
    path, doc, kw = recipe(tmp_path)
    doc['stages']['a']['producer'] = 'labtools.stage_tests.producers:mutate_input'
    doc['target'] = 'a'
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='input changed'):
        execute(path, **kw)
    assert not list((tmp_path / 'store/objects').glob('*'))


def test_source_closure_contains_shared_helpers_but_not_other_scorers():
    files = source_files('labtools.stages.score:run', ['predict/scorers/example.py'])
    assert 'predict/scorers/example.py' in files
    assert 'predict/scorers/__init__.py' in files
    assert 'predict/scorers/frag3.py' not in files
    assert 'labtools/stages/fit.py' not in files
    assert 'predict/rerank.py' not in files


def test_cli_plan_and_run(tmp_path):
    path, _, kw = recipe(tmp_path)
    args = ['--experiment', str(path), '--input-root', str(tmp_path), '--store', str(kw['store'])]
    p = subprocess.run([sys.executable, str(ROOT / 'lab'), 'plan', *args, '--json'], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert json.loads(p.stdout)['target'] == 'c'
    r = subprocess.run([sys.executable, str(ROOT / 'lab'), 'run', *args, '--runs-root', str(kw['runs_root'])], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize('producer', ['predict', 'labtools.stages.predict:run'])
def test_builtin_adapter_rejects_unknown_input_contract(tmp_path, producer):
    path, doc, kw = recipe(tmp_path)
    doc['stages']['a'] = {
        'producer': producer, 'inputs': {'candidates': file_input('input.txt', 'candidates/v2')},
        'outputs': {'predictions': output('predictions.parquet', 'candidate-order/v1')}}
    doc['stages'] = {'a': doc['stages']['a']}
    doc['target'] = 'a'
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='requires candidates/v1'):
        plans(path, kw)


def test_score_module_entrypoint_binds_the_dynamic_scorer_source(tmp_path):
    path, doc, kw = recipe(tmp_path)
    doc['stages'] = {'features': {
        'producer': 'labtools.stages.score:run', 'parameters': {'scorer': 'example'},
        'inputs': {'candidates': file_input('input.txt', 'candidates/v1')},
        'outputs': {'features': output('features.parquet', 'features/v1')}}}
    doc['target'] = 'features'
    path.write_text(json.dumps(doc))
    stage = plans(path, kw)['stages'][0]
    assert 'predict/scorers/example.py' in stage['recipe']['code']
