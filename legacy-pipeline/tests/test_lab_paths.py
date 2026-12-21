"""Experiment ownership and publication invariants, using only temporary fixtures."""
import json
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytest

from labtools.artifacts import prepare, run_environment, publish, identity, tree_hashes, producer_outputs
from labtools.paths import ROOT, cache_path


def test_cache_content_invalidation(tmp_path, monkeypatch):
    dependency = tmp_path / 'input'
    dependency.write_text('one')
    monkeypatch.setenv('MASS_SPEC_RUN', str(tmp_path / 'experiment'))
    monkeypatch.setenv('MASS_SPEC_IDENTITY', 'code-one')
    first = cache_path('cache/foo.parquet', [dependency], 'scorer-v1')
    dependency.write_text('two')
    assert cache_path('cache/foo.parquet', [dependency], 'scorer-v1') != first
    monkeypatch.setenv('MASS_SPEC_IDENTITY', 'code-two')
    assert cache_path('cache/foo.parquet', [], 'scorer-v1') != first


def score_inputs(root):
    merge = root / 'build/merge'
    merge.mkdir(parents=True)
    table = pd.DataFrame({'condition': ['class2', 'class2'], 'molecule_id': ['m', 'm'],
                          'candidate_key': ['a', 'b'], 'position': [1, 2], 'tier_b': [0., 0.]})
    for name in ['t1', 't2', 't1_retier']:
        table.to_parquet(merge / ('rerank_' + name + '.parquet'))
    pool = root / 'build/pool'
    pool.mkdir()
    pd.DataFrame({'molecule_key': ['a', 'b'], 'smiles': ['CCO', 'CC']}).to_parquet(pool / 'pool.parquet')
    bench = root / 'build/benchmark'
    bench.mkdir()
    pd.DataFrame({'molecule_id': ['m'], 'ionization_mode': ['positive']}).to_parquet(bench / 'tier1_queries.parquet')


def test_concurrent_same_scorer_different_experiments(tmp_path):
    shared = tmp_path / 'shared'
    score_inputs(shared)
    before = tree_hashes(shared)
    def run(name):
        config = tmp_path / (name + '.json')
        config.write_text(json.dumps({'name': name, 'version': 1, 'column': 'example_heavy', 'training_exclusions': []}))
        p = subprocess.run([sys.executable, str(ROOT / 'lab'), 'run', '--experiment', str(config), '--input-root', str(shared),
                            '--runs-root', str(tmp_path / 'runs'), '--producer', 'score', '--', '--scorer', 'example',
                            '--tier', '1', '--conditions', 'class2'], capture_output=True, text=True)
        assert p.returncode == 0, p.stdout + p.stderr + '\n' + '\n'.join(x.read_text() for x in (tmp_path / 'runs' / name).rglob('producer.log'))
        scores = list((tmp_path / 'runs' / name).rglob('scores_t1.parquet'))
        assert len(scores) == 1
        return scores[0]
    with ThreadPoolExecutor(2) as pool:
        a, b = list(pool.map(run, ['first', 'second']))
    assert a != b
    pd.testing.assert_frame_equal(pd.read_parquet(a), pd.read_parquet(b))
    assert tree_hashes(shared) == before
    # Changing pool content gets a fresh namespace, even with the same experiment/scorer name.
    pd.DataFrame({'molecule_key': ['a', 'b'], 'smiles': ['CCCC', 'CC']}).to_parquet(shared / 'build/pool/pool.parquet')
    config = tmp_path / 'first.json'
    p = subprocess.run([sys.executable, str(ROOT / 'lab'), 'run', '--experiment', str(config), '--input-root', str(shared),
                        '--runs-root', str(tmp_path / 'runs'), '--producer', 'score', '--', '--scorer', 'example',
                        '--tier', '1', '--conditions', 'class2'], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert len(list((tmp_path / 'runs/first').rglob('scores_t1.parquet'))) == 2


def test_atomic_publication_and_tampering(tmp_path):
    source = tmp_path / 'evaluation'
    source.mkdir()
    (source / 'result.json').write_text(json.dumps({'evaluation_status': 'completed', 'promotion': {'status': 'failed'}, 'manifest_sha256': identity({})}))
    (source / 'manifest.json').write_text('{}')
    store = tmp_path / 'artifacts'
    with ThreadPoolExecutor(2) as pool:
        a, b = list(pool.map(lambda _: publish(source, store), range(2)))
    assert a == b
    assert a.name == identity(tree_hashes(source))
    assert not (a / 'result.json').stat().st_mode & 0o222
    (a / 'result.json').chmod(0o644)
    (a / 'result.json').write_text('{}')
    with pytest.raises(ValueError, match='modified'):
        publish(source, store)


def test_input_mutation_and_symlink_escape(tmp_path, monkeypatch):
    from labtools.artifacts import file_identities, verify_files
    from labtools.paths import output_path
    p = tmp_path / 'in'
    p.write_text('old')
    records = file_identities([p])
    p.write_text('new')
    with pytest.raises(ValueError, match='changed'):
        verify_files(records)
    root = tmp_path / 'run'
    root.mkdir()
    (root / 'escape').symlink_to(tmp_path)
    monkeypatch.setenv('MASS_SPEC_RUN', str(root))
    with pytest.raises(ValueError, match='escapes'):
        output_path('escape/output')


def test_metric_key_cache_concurrent_writers(tmp_path):
    root = tmp_path / 'run'
    env = run_environment(root, 'test-code', tmp_path)
    script = "from benchmark.scorer import keys_and_compositions; import sys; keys_and_compositions([sys.argv[1]], processes=1)"
    def compute(smiles):
        return subprocess.run([sys.executable, '-c', script, smiles], cwd=ROOT, env=env, capture_output=True, text=True)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(compute, ['CCO', 'CCN']))
    assert all(p.returncode == 0 for p in results), [p.stderr for p in results]
    files = list(root.rglob('key_cache.parquet'))
    assert len(files) == 1
    assert set(pd.read_parquet(files[0]).smiles) == {'CCO', 'CCN'}


def test_snapshot_read_never_becomes_write_target(tmp_path, monkeypatch):
    import rankers.common as common
    private = tmp_path / 'run/build/rankers'
    snapshot = tmp_path / 'snapshot'
    published = snapshot / 'build/rankers/example/scores_t1.parquet'
    published.parent.mkdir(parents=True)
    published.write_bytes(b'snapshot')
    monkeypatch.setattr(common, 'BUILD', private)
    monkeypatch.setenv('MASS_SPEC_SNAPSHOT', str(snapshot))
    assert common.score_input_path('example', 1) == published
    assert common.score_path('example', 1) == private / 'example/scores_t1.parquet'


def test_bootstrap_reuses_only_matching_lock(tmp_path, monkeypatch):
    import labtools.artifacts as artifacts
    project = tmp_path / 'project'
    shared = tmp_path / 'other'
    for root in [project, shared]:
        root.mkdir()
        (root / 'uv.lock').write_text('lock-one')
        (root / 'pyproject.toml').write_text('project-one')
    env = shared / '.venv'
    (env / 'bin').mkdir(parents=True)
    (env / 'bin/python').touch()
    monkeypatch.setattr(artifacts, 'ROOT', project)
    called = []
    monkeypatch.setattr(artifacts.subprocess, 'run', lambda args, **kwargs: called.append(args))
    assert artifacts.bootstrap(env) == env / 'bin/python'
    assert not called
    (project / 'uv.lock').write_text('lock-two')
    assert artifacts.bootstrap(env) == project / '.venv/bin/python'
    assert called == [['uv', 'sync', '--locked', '--project', str(project)]]


def test_three_published_score_snapshots_feed_evaluation(tmp_path):
    from test_lab import fixture
    from labtools.evaluate import evaluate
    suite, candidate, baseline = fixture(tmp_path)
    candidate['column'] = 'new_score'
    candidate['scores'] = {}
    snapshots = []
    for variant, filename in suite['tables'].items():
        frame = pd.read_parquet(tmp_path / filename)
        source = tmp_path / ('producer-' + variant)
        path = source / f'build/rankers/example/scores_{variant}.parquet'
        path.parent.mkdir(parents=True)
        scores = frame[['condition', 'molecule_id', 'candidate_key', 'candidate']].rename(columns={'candidate': 'new_score'})
        scores.to_parquet(path)
        (source / 'manifest.json').write_text('{}')
        (source / 'run.json').write_text(json.dumps({'status': 'completed', 'exit_code': 0, 'outputs': producer_outputs(source)}))
        snapshots.append(publish(source, tmp_path / 'store'))
        candidate['scores'][variant] = str(path.relative_to(source))
    import unittest.mock
    with unittest.mock.patch.dict(os.environ, {'MASS_SPEC_SNAPSHOTS': json.dumps(list(map(str, snapshots)))}):
        result = evaluate(candidate, baseline, suite, tmp_path / 'result', tmp_path)
        assert result['evaluation_status'] == 'completed'
        assert result['readings']['class2_A']['candidate_mrr'] == 1.
        output = publish(tmp_path / 'result', tmp_path / 'reports')
        assert (output / 'manifest.json').exists()
        with unittest.mock.patch.dict(os.environ, {'MASS_SPEC_SNAPSHOTS': json.dumps([str(snapshots[0])])}):
            with pytest.raises(ValueError, match='missing from explicit snapshots'):
                evaluate(candidate, baseline, suite, tmp_path / 'missing', tmp_path)


def test_bootstrap_detaches_shared_symlink(tmp_path, monkeypatch):
    import labtools.artifacts as artifacts
    project = tmp_path / 'project'
    project.mkdir()
    target = tmp_path / 'shared-env'
    target.mkdir()
    marker = target / 'unchanged'
    marker.write_text('unchanged')
    (project / '.venv').symlink_to(target)
    monkeypatch.setattr(artifacts, 'ROOT', project)
    called = []
    monkeypatch.setattr(artifacts.subprocess, 'run', lambda args, **kwargs: called.append(args))
    artifacts.bootstrap()
    assert not (project / '.venv').exists()
    assert marker.read_text() == 'unchanged'
    assert called


def test_prepare_is_reusable_and_thread_environment_changes_identity(tmp_path, monkeypatch):
    from labtools.artifacts import prepare
    # The launcher may already set the value used below; establish a distinct
    # initial environment for this identity-only fixture.
    monkeypatch.delenv('OMP_NUM_THREADS', raising=False)
    first, _, _ = prepare({'name': 'same'}, tmp_path, runs_root=tmp_path / 'runs')
    second, _, _ = prepare({'name': 'same'}, tmp_path, runs_root=tmp_path / 'runs')
    assert first == second
    monkeypatch.setenv('OMP_NUM_THREADS', '3')
    third, _, _ = prepare({'name': 'same'}, tmp_path, runs_root=tmp_path / 'runs')
    assert third != first


def test_identical_rerun_reuses_success_and_failed_rerun_is_marked(tmp_path, monkeypatch):
    import labtools.cli as cli
    from labtools.artifacts import atomic_json
    (tmp_path / 'manifest.json').write_text('{}')
    (tmp_path / 'scores.parquet').write_bytes(b'scores')
    completed = {'status': 'completed', 'exit_code': 0, 'outputs': producer_outputs(tmp_path)}
    atomic_json(tmp_path / 'run.json', completed)
    def never(*args, **kwargs):
        raise AssertionError('an identical completed run must not rerun its producer')
    monkeypatch.setattr(cli.subprocess, 'run', never)
    # The workspace is content-addressed, so a completed run with intact outputs is this run's result
    # (score.py would refuse to overwrite its table and turn the success into a failure).
    assert cli.run_producer(tmp_path, {}, 'score', [], {}, []) == 0
    assert json.loads((tmp_path / 'run.json').read_text()) == completed
    assert publish(tmp_path, tmp_path.parent / 'published').is_dir()
    (tmp_path / 'scores.parquet').write_bytes(b'tampered')
    with pytest.raises(ValueError, match='outputs changed'):
        cli.run_producer(tmp_path, {}, 'score', [], {}, [])
    # An earlier failure is rerun; a verification error after the producer leaves a failed marker.
    atomic_json(tmp_path / 'run.json', {'status': 'failed', 'exit_code': 1})
    def producer(*args, **kwargs):
        assert json.loads((tmp_path / 'run.json').read_text())['status'] == 'running'
        return subprocess.CompletedProcess(args, 0)
    monkeypatch.setattr(cli.subprocess, 'run', producer)
    def fail(_):
        raise ValueError('input changed')
    monkeypatch.setattr(cli, 'verify_prepared', fail)
    with pytest.raises(ValueError, match='input changed'):
        cli.run_producer(tmp_path, {}, 'score', [], {}, [])
    assert json.loads((tmp_path / 'run.json').read_text())['status'] == 'failed'
    with pytest.raises(ValueError, match='only completed'):
        publish(tmp_path, tmp_path.parent / 'published-failed')


def test_publish_waits_for_producer_and_validates_outputs(tmp_path):
    import threading
    from labtools.artifacts import atomic_json, locked
    source = tmp_path / 'producer'
    source.mkdir()
    (source / 'manifest.json').write_text('{}')
    product = source / 'scores.parquet'
    product.write_bytes(b'good')
    atomic_json(source / 'run.json', {'status': 'completed', 'exit_code': 0, 'outputs': producer_outputs(source)})
    entered = threading.Event()
    with ThreadPoolExecutor(1) as pool:
        with locked(source / '.run.lock'):
            def publication():
                entered.set()
                return publish(source, tmp_path / 'store')
            future = pool.submit(publication)
            assert entered.wait(2)
            assert not future.done()
            # A rerun invalidates status before the publisher can obtain its stable view.
            atomic_json(source / 'run.json', {'status': 'failed', 'exit_code': 1})
        with pytest.raises(ValueError, match='only completed'):
            future.result()
    atomic_json(source / 'run.json', {'status': 'completed', 'exit_code': 0, 'outputs': producer_outputs(source)})
    product.write_bytes(b'changed')
    with pytest.raises(ValueError, match='outputs changed'):
        publish(source, tmp_path / 'store')


def test_publication_checks_manifest_binding(tmp_path):
    (tmp_path / 'manifest.json').write_text('{"changed": true}')
    (tmp_path / 'result.json').write_text(json.dumps({'evaluation_status': 'completed', 'manifest_sha256': identity({})}))
    with pytest.raises(ValueError, match='manifest binding'):
        publish(tmp_path, tmp_path.parent / 'manifest-store')


def test_isolated_child_has_private_pycache_prefix(tmp_path):
    from labtools.cli import child_command
    script = tmp_path / 'child.py'
    script.write_text('import sys; print(sys.pycache_prefix)')
    p = subprocess.run(child_command(tmp_path, script), capture_output=True, text=True, check=True)
    assert Path(p.stdout.strip()) == tmp_path / 'cache/pycache'


def test_prepared_dependencies_rechecked_before_evaluation(tmp_path):
    from test_lab import fixture
    from labtools.evaluate import evaluate
    from labtools.artifacts import prepare
    suite, candidate, baseline = fixture(tmp_path)
    extra = tmp_path / 'extra'
    extra.write_text('before')
    _, _, manifest = prepare({'name': 'prepared'}, tmp_path, [extra], runs_root=tmp_path / 'runs')
    extra.write_text('after')
    with pytest.raises(ValueError, match='input changed'):
        evaluate(candidate, baseline, suite, tmp_path / 'out', tmp_path, expected_manifest=manifest)
    assert not (tmp_path / 'out').exists()
    extra.write_text('before')
    manifest['source']['sha256'] = 'stale'
    with pytest.raises(ValueError, match='source differs'):
        evaluate(candidate, baseline, suite, tmp_path / 'out', tmp_path, expected_manifest=manifest)


def test_explicit_dependency_rechecked_before_publication(tmp_path, monkeypatch):
    from test_lab import fixture
    import labtools.evaluate as evaluator
    suite, candidate, baseline = fixture(tmp_path)
    extra = tmp_path / 'extra'
    extra.write_text('before')
    _, _, manifest = prepare({'name': 'prepared'}, tmp_path, [extra], runs_root=tmp_path / 'runs')
    original = evaluator.render
    def mutate(result):
        extra.write_text('changed during rendering')
        return original(result)
    monkeypatch.setattr(evaluator, 'render', mutate)
    with pytest.raises(ValueError, match='input changed'):
        evaluator.evaluate(candidate, baseline, suite, tmp_path / 'out', tmp_path, expected_manifest=manifest)
    assert not (tmp_path / 'out').exists()


def test_active_lab_refuses_unmanifested_asset_fallback(tmp_path, monkeypatch):
    from predict.scorers import find_input
    kaggle = tmp_path / 'kaggle/input/dataset'
    kaggle.mkdir(parents=True)
    (kaggle / 'weights.ckpt').touch()
    monkeypatch.setenv('KAGGLE_ROOT', str(tmp_path / 'kaggle'))
    monkeypatch.setenv('MASS_SPEC_RUN', str(tmp_path / 'run'))
    with pytest.raises(FileNotFoundError, match='Kaggle fallback is disabled'):
        find_input('weights.ckpt', tmp_path / 'missing.ckpt')
    monkeypatch.delenv('MASS_SPEC_RUN')
    assert find_input('weights.ckpt', tmp_path / 'missing.ckpt') == kaggle / 'weights.ckpt'


def test_iceberg_can_fill_only_private_glacier_cache(tmp_path, monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from predict.scorers.iceberg import _scorer as iceberg
    from predict.scorers.glacier import SCORER as glacier
    from predict.scorers.glacier import _scorer as gs
    monkeypatch.setattr(glacier, 'prepare', lambda ctx: None)
    monkeypatch.setattr(glacier, 'chosen', lambda m, g: [0])
    monkeypatch.setattr(glacier, 'sims', {})
    monkeypatch.setattr(gs, 'measured_spectra', lambda rows: [SimpleNamespace(adduct='[M+H]+', energy=20)])
    calls = []
    monkeypatch.setattr(glacier, 'score', lambda molecules, ctx: calls.append(True) or {'m': np.zeros((1, len(gs.COLUMNS)))})
    scorer = iceberg.SCORER
    molecule = SimpleNamespace(molecule_id='m', smiles=['CCO'], rows=None)
    ctx = SimpleNamespace(mode='benchmark', extra={})
    monkeypatch.delenv('MASS_SPEC_RUN', raising=False)
    with pytest.raises(RuntimeError, match='GLACIER lacks'):
        scorer.glacier_cos([molecule], ctx)
    assert not calls
    monkeypatch.setenv('MASS_SPEC_RUN', str(tmp_path / 'private'))
    scorer.glacier_cos([molecule], ctx)
    assert calls == [True]


def test_iceberg_dependencies_include_glacier_weights(tmp_path):
    from labtools.cli import producer_inputs
    score_inputs(tmp_path)
    weights = tmp_path / 'build/rankers/glacier/kaggle_dataset/glacier_msg.ckpt'
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b'fixture weights, never loaded')
    paths = producer_inputs(['--scorer', 'iceberg', '--tier', '1'], tmp_path)
    assert weights in paths


def test_molecules_path_is_made_absolute_for_the_producer(tmp_path, monkeypatch):
    from labtools.cli import absolute_option
    monkeypatch.chdir(tmp_path)
    args = absolute_option(['--scorer', 'example', '--molecules', 'ids.txt', '--tier', '1'], '--molecules')
    assert args == ['--scorer', 'example', '--molecules', str(tmp_path.resolve() / 'ids.txt'), '--tier', '1']
    assert absolute_option(['--tier', '1'], '--molecules') == ['--tier', '1']


def test_hash_seed_is_rejected_not_recorded(tmp_path, monkeypatch):
    from labtools.artifacts import environment_identity
    monkeypatch.setenv('PYTHONHASHSEED', '0')
    assert 'PYTHONHASHSEED' not in environment_identity()['runtime_env']
    config = tmp_path / 'experiment.json'
    config.write_text(json.dumps({'name': 'seeded', 'version': 1, 'column': 'x', 'training_exclusions': []}))
    p = subprocess.run([sys.executable, str(ROOT / 'lab'), 'run', '--experiment', str(config), '--runs-root', str(tmp_path / 'runs'),
                        '--producer', 'score', '--', '--scorer', 'example', '--tier', '1'],
                       capture_output=True, text=True, env={**os.environ, 'PYTHONHASHSEED': '0'})
    assert p.returncode == 1 and 'PYTHONHASHSEED' in p.stderr
    assert not (tmp_path / 'runs').exists()


def test_cache_key_reuses_manifest_hash(tmp_path, monkeypatch):
    import predict.paths as paths
    dependency = tmp_path / 'pool.parquet'
    dependency.write_text('large')
    root, key, _ = prepare({'name': 'cached'}, tmp_path, [dependency], runs_root=tmp_path / 'runs')
    monkeypatch.setenv('MASS_SPEC_RUN', str(root))
    monkeypatch.setenv('MASS_SPEC_IDENTITY', key)
    (root / 'manifest.json').rename(root / 'away.json')
    expected = cache_path('cache/x.parquet', [dependency], 'v1')  # hashes the file
    (root / 'away.json').rename(root / 'manifest.json')
    def no_hash(path):
        raise AssertionError(f'{path} is in the manifest and must not be hashed again')
    monkeypatch.setattr(paths, 'file_hash', no_hash)
    assert cache_path('cache/x.parquet', [dependency], 'v1') == expected
