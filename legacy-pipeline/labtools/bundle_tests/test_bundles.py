from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from labtools.artifacts import atomic_json, file_hash, identity
from labtools.bundles import resolve, resolve_experiment, verify
from labtools.bundles.producers import verified_snapshot, visibility
from labtools.stages.common import joined
from labtools.stages.import_features import run


def pin(path):
    return {'path': str(path), 'sha256': file_hash(path), 'bytes': path.stat().st_size}


@pytest.fixture
def legacy(tmp_path):
    candidates = pd.DataFrame({'condition': ['class2'] * 4, 'molecule_id': ['m1', 'm1', 'm2', 'm2'],
                               'candidate_key': ['a', 'b', 'a', 'c'], 'position': [1, 2, 1, 2],
                               'tier_b': [0., 1., 0., 1.]})
    features = candidates[['condition', 'molecule_id', 'candidate_key']].copy()
    features['score'] = [1., np.nan, 3., 4.]
    source, target, values, sidecar, bindings, out = [tmp_path / name for name in
        ['source.parquet', 'target.parquet', 'scores.parquet', 'record.json', 'bindings.json', 'out.parquet']]
    candidates.to_parquet(source, index=False)
    candidates[candidates.molecule_id == 'm1'].to_parquet(target, index=False)
    features.to_parquet(values, index=False)
    record = {'scorer': 'test', 'version': '1', 'table': 't1_top300', 'columns': ['score'],
              'rows': 4, 'molecules': 2, 'conditions': ['class2'], 'scope': {'top': 300}, 'limit': None}
    atomic_json(sidecar, record)
    doc = {'format': 'legacy-baseline-bindings/v1', 'trust': 'reviewed-current-byte-pairing',
           'bindings': {'test': {'source_candidates': pin(source), 'legacy_features': pin(values),
                                 'legacy_record': pin(sidecar), 'top': 300, 'record': record}}}
    atomic_json(bindings, doc)
    request = {'parameters': {'binding_id': 'test'}, 'inputs': {'source_candidates': str(source),
               'candidates': str(target), 'legacy_features': str(values), 'legacy_record': str(sidecar),
               'bindings': str(bindings)}, 'outputs': {'features': str(out), 'provenance': str(tmp_path / 'audit.json')}}
    return request, doc


def test_import_whole_molecule_subset_and_nan(legacy):
    request, _ = legacy
    run(request)
    result = joined({'candidates': request['inputs']['candidates'], 'features_test': request['outputs']['features']})
    assert len(result) == 2 and np.isnan(result.score.iloc[1])
    audit = json.loads(Path(request['outputs']['provenance']).read_text())
    assert audit['historical_execution_reproduced'] is False
    assert audit['features_sha256'] == file_hash(request['outputs']['features'])


@pytest.mark.parametrize('change', ['score_bytes', 'source_bytes', 'target_tier', 'target_tiny_delta', 'target_order', 'missing_candidate', 'missing_feature', 'duplicate_feature', 'infinite_feature'])
def test_refuse_stale_relabel_missing_and_duplicate(legacy, change):
    request, pins = legacy
    inputs = request['inputs']
    if change in ('score_bytes', 'missing_feature', 'duplicate_feature', 'infinite_feature'):
        path = Path(inputs['legacy_features'])
        frame = pd.read_parquet(path)
        if change == 'score_bytes': frame.loc[0, 'score'] = 99.
        elif change == 'missing_feature': frame = frame.iloc[:-1]
        elif change == 'duplicate_feature': frame = pd.concat([frame, frame.iloc[:1]])
        else: frame.loc[0, 'score'] = np.inf
        frame.to_parquet(path, index=False)
        if change != 'score_bytes':
            pins['bindings']['test']['legacy_features'] = pin(path)
            atomic_json(inputs['bindings'], pins)
    else:
        alias = 'source_candidates' if change == 'source_bytes' else 'candidates'
        path = Path(inputs[alias])
        frame = pd.read_parquet(path)
        if change in ('target_tier', 'source_bytes'): frame.loc[0, 'tier_b'] = .5
        elif change == 'target_tiny_delta': frame.loc[1, 'tier_b'] += 1e-8
        elif change == 'target_order': frame = frame.iloc[::-1]
        else: frame = frame.iloc[:1]
        frame.to_parquet(path, index=False)
    with pytest.raises(ValueError):
        run(request)


def test_import_candidate_binding_is_checked_by_consumers(legacy):
    request, _ = legacy
    run(request)
    target = Path(request['inputs']['candidates'])
    frame = pd.read_parquet(target)
    frame.loc[0, 'tier_b'] = .5
    frame.to_parquet(target, index=False)
    with pytest.raises(ValueError, match='different candidates'):
        joined({'candidates': str(target), 'features_test': request['outputs']['features']})


def bundle_fixture(tmp_path):
    model = tmp_path / 'model.json'
    atomic_json(model, {'test': 1})
    manifest = tmp_path / 'bundle.json'
    doc = {'format': 'baseline-bundle/v1', 'target': 'model', 'assets': {'model': {'model': {
        'path': 'model.json', 'sha256': file_hash(model), 'bytes': model.stat().st_size, 'contract': 'tree-model/v1'}}}}
    doc['id'] = identity(doc)
    atomic_json(manifest, doc)
    return manifest


def test_resolver_verifies_and_only_changes_requested_stage(tmp_path):
    manifest = bundle_fixture(tmp_path)
    downstream = {'fit': {'producer': 'fit', 'inputs': {}, 'outputs': {'model': {'path': 'model.json', 'contract': 'tree-model/v1'}}, 'parameters': {'rounds': 4}}}
    graph = resolve(manifest, stages=downstream, target='fit')
    changed = resolve(manifest, stages=downstream, target='fit', overrides={'fit': {'parameters': {'rounds': 5}}})
    assert graph['stages']['model'] == changed['stages']['model']
    assert changed['stages']['fit']['parameters'] == {'rounds': 5}
    with pytest.raises(ValueError, match='collides'):
        resolve(manifest, stages={'model': downstream['fit']})
    with pytest.raises(ValueError, match='output contracts'):
        resolve(manifest, overrides={'model': {'replace': {'outputs': {}}}})
    with pytest.raises(ValueError, match='unknown stage'):
        resolve(manifest, overrides={'unknown': {'parameters': {}}})
    (tmp_path / 'model.json').write_text('{}')
    with pytest.raises(ValueError, match='stale or missing'):
        resolve(manifest)


def test_wrapper_fields_and_missing_assets(tmp_path):
    manifest = bundle_fixture(tmp_path)
    wrapper = {'version': 1, 'name': 'x', 'bundle': 'bundle.json'}
    assert resolve_experiment(tmp_path / 'experiment.json', wrapper)['name'] == 'x'
    with pytest.raises(ValueError, match='fields'):
        resolve_experiment(tmp_path / 'experiment.json', {**wrapper, 'unexpected': True})
    (tmp_path / 'model.json').unlink()
    with pytest.raises(ValueError, match='stale or missing'):
        verify(manifest)


def test_visibility_applies_condition_and_twin_mask(tmp_path):
    frozen = {'molecules': {'m1': {'molecule_key': 'a', 'query_observation_keys': ['q'], 'references_kept': {'1': ['twin'], '3': ['twin', 'ref'], '10': ['ref']}}}}
    atomic_json(tmp_path / 'frozen.json', frozen)
    pd.DataFrame({'tier': [1], 'twin_observation_key': ['twin']}).to_parquet(tmp_path / 'twins.parquet')
    pd.DataFrame({'molecule_key': ['a', 'a', 'a', 'b'], 'observation_key': ['q', 'twin', 'ref', 'other']}).to_parquet(tmp_path / 'library.parquet')
    request = {'parameters': {'tier': 1}, 'inputs': {name: str(tmp_path / file) for name, file in
               [('frozen', 'frozen.json'), ('twins', 'twins.parquet'), ('library', 'library.parquet')]},
               'outputs': {'visibility': str(tmp_path / 'visible.parquet')}}
    visibility(request)
    frame = pd.read_parquet(request['outputs']['visibility'])
    assert set(frame[frame.condition == 'class1'].observation_key) == {'ref', 'other'}
    assert set(frame[frame.condition == 'class1_k1'].observation_key) == {'other'}
    assert set(frame[frame.condition == 'class2'].observation_key) == {'other'}
    assert not {'q', 'twin'} & set(frame.observation_key)
    metadata = pq.read_metadata(request['outputs']['visibility']).metadata
    assert metadata[b'lab.library_sha256'] == file_hash(request['inputs']['library']).encode()


def test_verified_snapshot_catches_mutation_after_resolution(tmp_path):
    manifest = bundle_fixture(tmp_path)
    graph = resolve(manifest)
    spec = graph['stages']['model']
    request = {'parameters': spec['parameters'], 'inputs': {'model': str(tmp_path / 'model.json')},
               'outputs': {'model': str(tmp_path / 'copy.json')}}
    (tmp_path / 'model.json').write_text('{}')
    with pytest.raises(ValueError, match='stale bundle input'):
        verified_snapshot(request)


def test_projection_import_requires_historical_md5_and_exact_values(legacy):
    import hashlib
    request, pins = legacy
    inp = request['inputs']
    features = pd.read_parquet(inp['legacy_features']).rename(columns={'score': 'poolstruct_np'})
    features.to_parquet(inp['legacy_features'], index=False)
    parent = Path(inp['legacy_features']).with_name('poolprior.parquet')
    features.rename(columns={'poolstruct_np': 'poolprior_np'}).to_parquet(parent, index=False)
    inp['derivation_source'] = str(parent)
    record = json.loads(Path(inp['legacy_record']).read_text())
    record.update(scorer='poolstruct', columns=['poolstruct_np'], derived_from={
        'scorer': 'poolprior', 'md5': hashlib.md5(parent.read_bytes()).hexdigest()})
    del record['scope'], record['conditions']
    atomic_json(inp['legacy_record'], record)
    binding = pins['bindings']['test']
    binding.update(record=record, legacy_features=pin(Path(inp['legacy_features'])),
                   legacy_record=pin(Path(inp['legacy_record'])), derivation_source=pin(parent))
    atomic_json(inp['bindings'], pins)
    run(request)
    audit = json.loads(Path(request['outputs']['provenance']).read_text())
    assert 'exact derived column projection' in audit['checks']
    features.loc[0, 'poolstruct_np'] += 1e-8
    features.to_parquet(inp['legacy_features'], index=False)
    binding['legacy_features'] = pin(Path(inp['legacy_features']))
    atomic_json(inp['bindings'], pins)
    with pytest.raises(ValueError, match='column projection'):
        run(request)


def test_explicit_historical_cohort_restriction(legacy):
    request, pins = legacy
    inp = request['inputs']
    population = Path(inp['candidates']).with_name('population.txt')
    population.write_text('m1\n')
    features = pd.read_parquet(inp['legacy_features'])
    features = features[features.molecule_id == 'm1']
    features.to_parquet(inp['legacy_features'], index=False)
    record = json.loads(Path(inp['legacy_record']).read_text())
    record.update(rows=2, molecules=1)
    record['scope']['molecules_file'] = str(population)
    atomic_json(inp['legacy_record'], record)
    pins['bindings']['test'].update(record=record, population_ids=pin(population),
        legacy_features=pin(Path(inp['legacy_features'])), legacy_record=pin(Path(inp['legacy_record'])))
    inp['population_ids'] = str(population)
    atomic_json(inp['bindings'], pins)
    run(request)
    population.write_text('m2\n')
    with pytest.raises(ValueError, match='stale'):
        run(request)


def test_fold_records_reject_overlap_and_incomplete_complements(tmp_path):
    import hashlib
    from labtools.bundles.producers import check_folds
    root = tmp_path
    merge = root / 'build/merge'
    hygiene = root / 'build/rankers/hygiene'
    merge.mkdir(parents=True)
    hygiene.mkdir(parents=True)
    candidates = merge / 'rerank_t2_top300.parquet'
    pd.DataFrame({'molecule_id': ['a', 'b', 'c']}).to_parquet(candidates)
    (merge / 'rerank_t2.parquet').write_bytes(b'original historical table identity')
    folds = hygiene / 'folds_t2.json'
    atomic_json(folds, {'table_md5': hashlib.md5((merge / 'rerank_t2.parquet').read_bytes()).hexdigest(),
                       'folds': {'0': ['a'], '1': ['b', 'c']}})
    for k, train, test in [(0, 'b\nc\n', 'a\n'), (1, 'a\n', 'b\nc\n')]:
        (hygiene / f'train_fold{k}.txt').write_text(train)
        (hygiene / f'test_fold{k}.txt').write_text(test)
        atomic_json(hygiene / f'frag2_losses_fold{k}.json', {'fitted_on': f'train_fold{k}.txt'})
    atomic_json(root / 't1.json', {'molecules': {'dev': {}}})
    atomic_json(root / 't2.json', {'molecules': {m: {} for m in ['a', 'b', 'c']}})
    (root / 'final.txt').write_text('final\n')
    args = folds, root, candidates, root / 't1.json', root / 't2.json', root / 'final.txt'
    assert len(check_folds(*args)) == 2
    (hygiene / 'train_fold0.txt').write_text('a\nb\nc\n')
    with pytest.raises(ValueError, match='train/test'):
        check_folds(*args)
    (hygiene / 'train_fold0.txt').write_text('b\nc\n')
    atomic_json(root / 't1.json', {'molecules': {'a': {}}})
    with pytest.raises(ValueError, match='permitted tier2'):
        check_folds(*args)


def test_publication_identity_frozen_before_execution(tmp_path, monkeypatch):
    import labtools.bundles.publish as publisher
    monkeypatch.setattr(publisher, 'ROOT', tmp_path)
    monkeypatch.setattr(publisher, 'environment_identity', lambda: {'python': 'fixture'})
    for relative in ('labtools/bundles/publish.py', 'labtools/stages/import_features.py',
                     'labtools/stages/common.py', 'labtools/artifacts.py', 'labtools/paths.py',
                     'benchmark/__init__.py', 'benchmark/conditions.py'):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('# original source\n')
    binding = tmp_path / 'bindings.json'
    binding.write_text('{}')
    frozen = publisher.freeze_publication(binding)
    publisher.verify_publication(frozen, binding)
    (tmp_path / 'labtools/stages/import_features.py').write_text('# changed source\n')
    with pytest.raises(ValueError, match='changed during'):
        publisher.verify_publication(frozen, binding)
    (tmp_path / 'labtools/stages/import_features.py').write_text('# original source\n')
    binding.write_text('{"changed":true}')
    with pytest.raises(ValueError, match='changed during'):
        publisher.verify_publication(frozen, binding)


def test_external_sources_resolve_against_the_input_root(tmp_path):
    """A bundle published on one machine verifies on another: external sources are relative to the input root."""
    bundle_dir, root_a, root_b = tmp_path / 'bundle', tmp_path / 'a', tmp_path / 'b'
    for d in (bundle_dir, root_a / 'build/pool', root_b / 'build/pool'):
        d.mkdir(parents=True)
    (bundle_dir / 'ids.txt').write_text('m1\n')
    for root in (root_a, root_b):
        (root / 'build/pool/pool.parquet').write_bytes(b'same bytes')
    external = root_a / 'build/pool/pool.parquet'
    doc = {'format': 'baseline-bundle/v1', 'target': 'model', 'assets': {
        'policy': {'ids': {'path': 'ids.txt', 'sha256': file_hash(bundle_dir / 'ids.txt'), 'bytes': 3,
                           'contract': 'molecule-ids/v1', 'storage': 'bundled'}},
        'structures': {'structures': {'path': 'build/pool/pool.parquet', 'sha256': file_hash(external),
                                      'bytes': external.stat().st_size, 'contract': 'structures/v1',
                                      'storage': 'external-read-only'}}}}
    doc['id'] = identity(doc)
    manifest = bundle_dir / 'bundle.json'
    atomic_json(manifest, doc)
    for root in (root_a, root_b):
        verify(manifest, input_root=root)
        graph = resolve(manifest, input_root=root)
        assert graph['stages']['structures']['inputs']['structures']['file'] == str((root / 'build/pool/pool.parquet').resolve())
    (root_b / 'build/pool/pool.parquet').write_bytes(b'other bytes')
    with pytest.raises(ValueError, match='stale or missing bundle asset'):
        verify(manifest, input_root=root_b)
    with pytest.raises(ValueError, match='escapes'):
        bad = deepcopy(doc)
        bad['assets']['structures']['structures']['path'] = '../outside.parquet'
        bad['id'] = identity({k: v for k, v in bad.items() if k != 'id'})
        atomic_json(manifest, bad)
        verify(manifest, input_root=root_a)


def test_published_pointer_may_be_relative_to_the_checkout(tmp_path, monkeypatch):
    import labtools.bundles as bundles
    (tmp_path / 'results/stages/bundles').mkdir(parents=True)
    manifest = tmp_path / 'build/lab/bundles/x/bundle.json'
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{}')
    atomic_json(tmp_path / 'results/stages/bundles/published.json',
                {'manifest': 'build/lab/bundles/x/bundle.json', 'manifest_sha256': file_hash(manifest)})
    monkeypatch.setattr(bundles, 'ROOT', tmp_path)
    assert bundles.locate('champion-baseline') == manifest.resolve()
