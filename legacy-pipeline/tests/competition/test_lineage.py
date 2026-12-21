import json
from pathlib import Path

import pandas as pd
import pytest

from benchmark.competition.splits import freeze, load_split, SplitGuard
from benchmark.competition.lineage import verify_model, load_receipt
from labtools.stages import fit, stack_fit


def split_file(tmp, rows, **kwargs):
    path = tmp / 'members.json'
    path.write_text(json.dumps(rows))
    output = tmp / 'split.json'
    return freeze(path, output, **kwargs), output


def test_split_aliases_sources_families_and_history(tmp_path):
    rows = [{'molecule_id': 'a', 'smiles': 'CCO', 'source': 'one'},
            {'molecule_id': 'alias', 'smiles': 'OCC', 'source': 'two'},
            {'molecule_id': 'b', 'smiles': 'CCC', 'source': 'three'},
            {'molecule_id': 'c', 'smiles': 'c1ccccc1', 'source': 'four'}]
    doc, path = split_file(tmp_path, rows, mode='joint')
    a, alias, b, c = doc['molecules']
    assert a['population_unit'] == alias['population_unit']
    assert a['split_group'] == alias['split_group'] == b['split_group']  # conservative acyclic family
    assert a['split_group'] != c['split_group']
    assert doc['disjoint_checks'] == dict(identity=True, family=True, source=True)
    assert load_split(path) == doc
    doc['molecules'][0]['partition'] = 'confirmation'
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='identity mismatch'):
        load_split(path)


@pytest.mark.parametrize('field,value', [('fractions', [float('nan'), .2, .8]), ('fractions', [1., float('inf'), 0.]), ('seed', float('nan'))])
def test_invalid_split_numeric_configuration(tmp_path, field, value):
    with pytest.raises(ValueError, match='invalid split'):
        split_file(tmp_path, [{'molecule_id': 'a', 'smiles': 'CCO', 'source': 'one'}], **{field: value})


def test_alias_partition_conflict_and_explored_confirmation_rejected(tmp_path):
    rows = [{'molecule_id': 'a', 'smiles': 'CCO', 'source': 'one', 'partition': 'train'},
            {'molecule_id': 'b', 'smiles': 'OCC', 'source': 'two', 'partition': 'confirmation'}]
    with pytest.raises(ValueError, match='crosses'):
        split_file(tmp_path, rows, mode='source')
    rows = rows[:1]; rows[0]['partition'] = 'confirmation'
    history = tmp_path / 'history.json'; history.write_text(json.dumps({'one': {'status': 'explored'}}))
    with pytest.raises(ValueError, match='explored/trained'):
        split_file(tmp_path, rows, source_history=history)
    doc, _ = split_file(tmp_path, rows)
    assert doc['molecules'][0]['confirmation_eligibility'] == 'unverified-source-history'


def training_request(tmp):
    rows = []
    for m in ('a', 'b', 'c', 'd'):
        rows += [dict(condition='class2', molecule_id=m, candidate_key=m, is_answer=True, position=1, x=1.),
                 dict(condition='class2', molecule_id=m, candidate_key='neg', is_answer=False, position=2, x=0.)]
    pd.DataFrame(rows).to_parquet(tmp / 'candidates.parquet', index=False)
    (tmp / 'train.txt').write_text('a\nb\nc\nd\nallowed-but-absent\n')
    (tmp / 'exclude.txt').write_text('final\n')
    return {'parameters': {'features': ['x'], 'rounds': 2, 'top': 2, 'folds': 2, 'threads': 1,
                           'setting': {'max_depth': 1, 'min_child_weight': 0}},
            'inputs': {'candidates': str(tmp / 'candidates.parquet'), 'train_ids': str(tmp / 'train.txt'), 'exclude_ids': str(tmp / 'exclude.txt')},
            'outputs': {'model': str(tmp / 'model.json'), 'oof': str(tmp / 'oof.parquet'), 'lineage': str(tmp / 'lineage.json')}}


def test_real_fit_actual_population_and_model_byte_binding(tmp_path):
    request = training_request(tmp_path)
    fit.run(request)
    receipt = verify_model(request['outputs']['model'])
    assert receipt['components']['reranker_supervision']['values'] == ['a', 'b', 'c', 'd']
    assert receipt['components']['sampled_negatives']['values'] == ['neg']
    assert receipt['components']['pretrained_models']['status'] == 'unknown'
    model = json.loads((tmp_path / 'model.json').read_text())
    assert model['meta']['stage_training']['molecule_ids'] == ['a', 'b', 'c', 'd']
    assert load_receipt(tmp_path / 'lineage.json', tmp_path / 'model.json')['model']['sha256']
    model['trees'][0]['value'][0] += .5
    (tmp_path / 'model.json').write_text(json.dumps(model))
    with pytest.raises(ValueError, match='mismatch'):
        verify_model(tmp_path / 'model.json')
    with pytest.raises(ValueError, match='different model'):
        load_receipt(tmp_path / 'lineage.json', tmp_path / 'model.json')


def test_clean_fit_filters_and_rejects_candidate_overlap_before_training(tmp_path, monkeypatch):
    request = training_request(tmp_path)
    structures = ['CCO', 'c1ccccc1', 'C1CCCCC1', 'c1ccncc1', 'c1ccoc1']
    rows = [dict(molecule_id=k, smiles=s, source=k, partition='development' if k == 'd' else 'train')
            for k, s in zip(('a', 'b', 'c', 'd', 'neg'), structures)]
    _, split = split_file(tmp_path, rows, mode='source')
    request['inputs']['split'] = str(split)
    import xgboost
    original = xgboost.train
    monkeypatch.setattr(xgboost, 'train', lambda *a, **k: pytest.fail('fit was called before exclusion rejection'))
    with pytest.raises(ValueError, match='heldout split supervision'):
        fit.run(request)
    request['parameters']['split_policy'] = 'filter'
    frame = pd.read_parquet(request['inputs']['candidates'])
    frame.loc[(frame.candidate_key == 'neg') & (frame.molecule_id != 'd'), 'candidate_key'] = 'd'
    frame.to_parquet(request['inputs']['candidates'], index=False)
    with pytest.raises(ValueError, match='heldout split candidate'):
        fit.run(request)
    frame.loc[(frame.candidate_key == 'd') & (frame.molecule_id != 'd'), 'candidate_key'] = 'neg'
    frame.to_parquet(request['inputs']['candidates'], index=False)
    monkeypatch.setattr(xgboost, 'train', original)
    fit.run(request)
    assert verify_model(request['outputs']['model'])['components']['reranker_supervision']['values'] == ['a', 'b', 'c']


def test_stack_actual_frame_population_excludes_absent_allowed_ids(tmp_path):
    request = training_request(tmp_path)
    request['parameters'].pop('rounds'); request['parameters']['max_rounds'] = 2
    stack_fit.run(request)
    model = json.loads((tmp_path / 'model.json').read_text())
    assert model['meta']['stage_training']['training_molecule_ids'] == ['a', 'b', 'c', 'd']
    assert verify_model(tmp_path / 'model.json')['components']['model_selection']['values'] == ['a', 'b', 'c', 'd']


def test_family_clusters_join_overlapping_accepted_family_lists(tmp_path):
    rows = [dict(molecule_id='a', smiles='c1ccccc1;C1CCCCC1', source='one'),
            dict(molecule_id='b', smiles='C1CCCCC1;CCO', source='two'),
            dict(molecule_id='c', smiles='c1ccncc1', source='three')]
    doc, _ = split_file(tmp_path, rows, mode='source')
    a, b, c = doc['molecules']
    assert a['family_cluster'] == b['family_cluster'] != c['family_cluster']
    assert len(a['family_ids']) == len(b['family_ids']) == 2


def test_builtin_fit_allows_only_correct_optional_lineage_contract(tmp_path):
    from labtools.stages.engine import load_pipeline
    request = training_request(tmp_path)
    stage = {'producer': 'fit', 'parameters': request['parameters'],
             'inputs': {k: {'file': v, 'contract': 'candidates/v1' if k == 'candidates' else 'fixture/v1'} for k, v in request['inputs'].items()},
             'outputs': {k: {'path': Path(v).name, 'contract': c} for (k, v), c in zip(request['outputs'].items(), ['tree-model/v1', 'oof/v1', 'competition-training/v1'])}}
    path = tmp_path / 'pipeline.json'
    doc = {'version': 1, 'name': 'test-fit', 'target': 'fit', 'stages': {'fit': stage}}
    path.write_text(json.dumps(doc))
    assert load_pipeline(path)[1] == ['fit']
    stage['outputs']['lineage']['contract'] = 'unchecked/v1'
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='unsupported'):
        load_pipeline(path)


def test_legacy_unknown_and_model_free_not_used_audits(tmp_path):
    from benchmark.competition.lineage import audit_prediction
    from labtools.artifacts import identity
    lineage = {'legacy-model': {'status': 'unknown', 'domain': 'upstream corpus'},
               'unused-generator': {'status': 'not-used', 'domain': 'generator corpus'},
               'keys-only': {'components': {'sampled_negatives': {'status': 'recorded', 'values': ['other'], 'count': 1, 'domain': 'candidate-key'}}}}
    (tmp_path / 'lineage.json').write_text(json.dumps(lineage))
    audit = audit_prediction(tmp_path, {'lineage_identity': identity(lineage)}, pd.DataFrame({'molecule_id': ['a'], 'smiles': ['CCO']}))
    assert audit['models']['legacy-model']['components']['asset']['assessment'] == 'unknown'
    assert audit['models']['unused-generator']['components']['asset']['assessment'] == 'not-used'
    assert audit['models']['keys-only']['components']['sampled_negatives']['assessment'] == 'unknown'
