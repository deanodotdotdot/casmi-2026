"""Readiness, ownership and lifecycle contracts on temporary repositories and tiny artifacts."""
import json
import os
from pathlib import Path
import socket
import subprocess

import pytest

from labtools.artifacts import atomic_json, file_hash, identity, producer_outputs
from labtools.control import job, new_experiment, observed_state, process_start, status
from labtools.preflight import doctor


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args], text=True, stderr=subprocess.DEVNULL).strip()


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = tmp_path / 'repo'
    root.mkdir()
    git(root, 'init')
    git(root, 'config', 'user.name', 'Lab test')
    git(root, 'config', 'user.email', 'lab-test@example.invalid')
    files = {
        '.gitignore': '/build\n',
        'predict/merge_params.json': json.dumps({'variants': {'baseline': {'rerank': {'model': 'model.json'}}}}),
        'predict/model.json': '{}', 'clean/__init__.py': '', 'pool/__init__.py': '', 'ranker/__init__.py': '',
        'experiments/champion.json': json.dumps({'version': 1, 'name': 'champion', 'method': 'baseline', 'training_exclusions': []}),
        'suites/tiny.json': '{}', 'benchmark/frozen/keep.txt': 'fixture\n',
        'uv.lock': 'version = 1\n', 'pyproject.toml': '[project]\nname = "fixture"\n',
        'results/origin.json': '{}', 'build/table': 'data',
    }
    for relative, contents in files.items():
        p = root / relative
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(contents)
    bundle = {'format': 'baseline-bundle/v1', 'champion_id': 'fixture', 'assets': {}, 'target': 'model'}
    bundle['id'] = identity(bundle)
    atomic_json(root / 'build/bundle.json', bundle)
    atomic_json(root / 'results/stages/bundles/published.json',
                {'manifest': str(root / 'build/bundle.json'), 'manifest_sha256': file_hash(root / 'build/bundle.json')})
    for name, recipe in [('champion-pipeline', 'champion-inference'), ('champion-training-pipeline', 'champion-training')]:
        atomic_json(root / f'experiments/{name}.json',
                    {'version': 1, 'name': name, 'recipe': recipe, 'bundle': 'champion-baseline', 'target': 'evaluate'})
    git(root, 'add', '.')
    git(root, 'commit', '-m', 'fixture base')
    revision = git(root, 'rev-parse', 'HEAD')
    def rec(path):
        return {'path': path, 'sha256': file_hash(root / path)}
    data = {'build/table': {'bytes': 4, 'sha256': file_hash(root / 'build/table')}}
    champion = {'format': 1, 'id': 'fixture', 'method': 'baseline',
                'experiment': rec('experiments/champion.json'), 'model': rec('predict/model.json'),
                'parameters': rec('predict/merge_params.json'),
                'environment': {'uv_lock': rec('uv.lock'), 'pyproject': rec('pyproject.toml')},
                'code': {'git_commit': revision, 'trees': {p: git(root, 'rev-parse', f'{revision}:{p}') for p in ['predict', 'clean', 'pool', 'ranker']}},
                'evaluation': {'suite': rec('suites/tiny.json'), 'frozen': {'benchmark/frozen/keep.txt': rec('benchmark/frozen/keep.txt')}},
                'data': {'version': identity(data), 'files': data, 'origin_record': rec('results/origin.json')}, 'evidence': []}
    atomic_json(root / 'champion.json', champion)
    git(root, 'add', 'champion.json')
    git(root, 'commit', '-m', 'pin baseline')
    monkeypatch.setattr('labtools.preflight.environment_checks', lambda root: [])
    return root


def test_doctor_pins_model_suite_and_data_without_repair(project):
    assert doctor(project)['status'] == 'ready'
    (project / 'build/table').write_text('stale')
    report = doctor(project)
    assert report['status'] == 'failed'
    assert any(c['name'] == 'data:build/table' and c['status'] == 'error' for c in report['checks'])
    assert (project / 'build/table').read_text() == 'stale'
    assert doctor(project, code_only=True)['status'] == 'ready'
    (project / 'suites/tiny.json').write_text('{"changed":true}')
    assert doctor(project, code_only=True)['status'] == 'failed'


def test_doctor_checks_same_size_hash_and_missing_files(project):
    (project / 'build/table').write_text('evil')
    assert any('hash mismatch' in c['detail'] for c in doctor(project)['checks'])
    (project / 'build/table').unlink()
    assert any('missing:' in c['detail'] for c in doctor(project)['checks'])
    (project / 'predict/model.json').write_text('{"changed":1}')
    assert doctor(project, code_only=True)['status'] == 'failed'


def test_doctor_code_drift_is_explicit_and_data_manifest_cannot_drift(project):
    (project / 'predict/new.py').write_text('candidate = True\n')
    git(project, 'add', 'predict/new.py')
    report = doctor(project, code_only=True)
    assert report['status'] == 'ready'
    assert any(c['name'] == 'champion:code' and c['status'] == 'warning' for c in report['checks'])
    c = json.loads((project / 'champion.json').read_text())
    c['data']['version'] = 'stale'
    atomic_json(project / 'champion.json', c)
    assert doctor(project)['status'] == 'failed'


def test_new_worktree_has_private_assignment_and_concise_memory(project):
    result = new_experiment('trial', 'agent-a', 'Try a different feature.', ['predict/trial.py'], root=project)
    worktree = Path(result['worktree'])
    assert git(worktree, 'branch', '--show-current') == 'lab/trial'
    context = json.loads((worktree / 'build/lab/assignment.json').read_text())
    assert context['input_root'] == str(project) and context['owner'] == 'agent-a'
    assert context['base_commit'] == git(project, 'rev-parse', 'HEAD')
    assert context['recipe'] == 'champion-inference'
    assert context['stores']['stages'] == str(project / 'build/lab/stage-store')
    assert not (worktree / 'build').is_symlink() and not (worktree / '.venv').exists()
    assert not (project / 'build/lab/assignment.json').exists()
    assert json.loads((worktree / 'experiments/trial.json').read_text())['name'] == 'trial'
    note = (worktree / 'experiments/trial.md').read_text()
    assert all(s in note for s in ['Hypothesis', 'Outcome', 'Evidence', 'Revisit when'])
    assert status(project)['assignments'][0]['owner'] == 'agent-a'


def test_new_refuses_existing_path_and_invalid_ownership(project):
    with pytest.raises(ValueError, match='new and outside'):
        new_experiment('x', 'a', 'h', ['predict/x.py'], root=project, path=project)
    with pytest.raises(ValueError, match='relative'):
        new_experiment('x', 'a', 'h', ['../elsewhere'], root=project)
    with pytest.raises(ValueError, match='safe'):
        new_experiment('../x', 'a', 'h', ['predict/x.py'], root=project)


def test_status_reports_overlap_until_assignment_closed(project):
    a = new_experiment('a', 'agent-a', 'h', ['predict'], root=project)
    b = new_experiment('b', 'agent-b', 'h', ['predict/feature.py'], root=project)
    assert status(project)['ownership_overlaps'] == [{'owners': ['agent-a', 'agent-b'], 'paths': ['predict', 'predict/feature.py']}]
    from labtools.control import finish_experiment
    finish_experiment('Ownership check complete', 'Scope changes', root=Path(a['worktree']))
    assert not status(project)['ownership_overlaps']


def test_jobs_track_completion_independent_of_promotion_and_output_hashes(tmp_path):
    manifest = {'source': {'git_commit': 'abc'}, 'assignment': {'owner': 'agent-a', 'base_commit': 'base'}}
    atomic_json(tmp_path / 'manifest.json', manifest)
    before = producer_outputs(tmp_path)
    with job(tmp_path, manifest, 'evaluate', tmp_path / 'result') as record:
        assert observed_state(record) == 'running'
        record['exit_code'] = 2  # a complete evaluation whose promotion gate failed
    assert json.loads((tmp_path / 'job.json').read_text())['status'] == 'completed'
    assert producer_outputs(tmp_path) == before
    with pytest.raises(RuntimeError):
        with job(tmp_path, manifest, 'score'):
            raise RuntimeError('interrupted')
    assert json.loads((tmp_path / 'job.json').read_text())['status'] == 'failed'


def test_status_distinguishes_reused_pid_and_remote_host():
    record = {'status': 'running', 'host': socket.gethostname(), 'pid': os.getpid(), 'process_start': 'old process'}
    assert observed_state(record) == 'interrupted'
    record['process_start'] = process_start(os.getpid())
    assert observed_state(record) == 'running'
    record['host'] = 'another-host'
    assert observed_state(record) == 'unknown (other host)'


def test_status_links_custom_output_and_reports_malformed_run(project):
    run = project / 'build/lab/trial/hash'
    manifest = {'experiment': {'name': 'trial', 'baseline': {'method': 'baseline'}},
                'source': {'git_commit': 'abc'}, 'assignment': {'owner': 'agent-a', 'base_commit': 'base'}}
    atomic_json(run / 'manifest.json', manifest)
    output = project / 'build/custom-evaluation'
    atomic_json(output / 'result.json', {'evaluation_status': 'completed', 'promotion': {'status': 'failed'}})
    with job(run, manifest, 'evaluate', output) as record:
        record['exit_code'] = 2
    report = status(project, local=True)
    assert report['jobs'][0]['status'] == 'completed' and report['jobs'][0]['promotion'] == 'failed'
    assert report['jobs'][0]['result'] == str(output / 'result.json')
    (run / 'manifest.json').write_text('{broken')
    assert status(project, local=True)['errors']


def test_status_reports_a_shared_legacy_store_only_once(project, tmp_path, monkeypatch):
    legacy = tmp_path / 'legacy'
    legacy.mkdir()
    (legacy / 'build').symlink_to(project / 'build', target_is_directory=True)
    atomic_json(project / 'build/lab/example/hash/manifest.json',
                {'experiment': {'name': 'example'}, 'source': {'git_commit': 'abc'}})
    monkeypatch.setattr('labtools.control.worktrees', lambda root: [project, legacy])
    assert len(status(project)['jobs']) == 1


def test_status_skips_scientific_bundles_but_keeps_malformed_job_errors(project):
    store = project / 'build/lab'
    artifact = store / 'panels/frozen'
    atomic_json(artifact / 'manifest.json', {'contract': 'competition-panel/v1', 'identity': 'fixture'})
    # Artifact-owned files are not legacy run state and must not be inspected.
    (artifact / 'run.json').write_text('{not a job record')
    atomic_json(store / 'trial/valid/manifest.json',
                {'experiment': {'name': 'trial'}, 'source': {'git_commit': 'abc'}})
    bad = store / 'trial/broken/manifest.json'
    atomic_json(bad, {'experiment': {}, 'contract': 'malformed-job'})
    array = store / 'trial/array/manifest.json'
    atomic_json(array, [])
    report = status(project, local=True)
    assert [entry['name'] for entry in report['jobs']] == ['trial']
    assert {entry['path'] for entry in report['errors']} == {str(bad), str(array)}


def test_doctor_checks_evaluation_engine_version(project):
    c = json.loads((project / 'champion.json').read_text())
    engine = project / 'engine.py'
    engine.write_text('version = 1\n')
    c['evaluation']['engine'] = {'engine.py': {'sha256': file_hash(engine)}}
    atomic_json(project / 'champion.json', c)
    assert doctor(project, code_only=True)['status'] == 'ready'
    engine.write_text('version = 2\n')
    assert doctor(project, code_only=True)['status'] == 'failed'


def test_raw_input_parity_preserves_once_cleaned_nonidempotent_peaks(tmp_path):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from clean.peaks import clean_peaks
    from predict.run import scorer_rows, load_views
    raw = pa.table({'molecule_id': ['m'], 'spectrum_id': ['s'], 'adduct': ['M+H'], 'precursor_mz': [200.],
                    'ms2_mzs': [[100., 100.001, 100.002, 140.]], 'ms2_normalized_intensities': [[1., .1, 1., .5]],
                    'ionization_mode': ['positive'], 'instrument_type': ['timsTOF'], 'collision_energy_ev': [[20.]]})
    path = tmp_path / 'raw.parquet'
    pq.write_table(raw, path)
    once = scorer_rows(path, cleaned=False)['m']
    _, _, views, _ = load_views(path, cleaned=False)
    row = once.iloc[0]
    np.testing.assert_array_equal(row.ms2_mzs, views['m'][0]['mz'])
    np.testing.assert_array_equal(row.ms2_normalized_intensities, views['m'][0]['it'])
    twice = clean_peaks(row.ms2_mzs, row.ms2_normalized_intensities, 200.)
    assert len(twice[0]) != len(row.ms2_mzs), 'fixture must detect accidentally cleaning a second time'
    once.to_parquet(tmp_path / 'cleaned.parquet')
    benchmark = scorer_rows(tmp_path / 'cleaned.parquet', cleaned=True)['m'].iloc[0]
    np.testing.assert_array_equal(benchmark.ms2_mzs, row.ms2_mzs)
    np.testing.assert_array_equal(benchmark.ms2_normalized_intensities, row.ms2_normalized_intensities)
