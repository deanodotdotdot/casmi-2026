import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from benchmark.competition import decisions as d
from benchmark.competition.contracts import JUDGE, SERVING, load, metric_identity, seal
from benchmark.competition.judge import enroll_submission, evaluate
from benchmark.competition.mixtures import weights, project, break_even, public_change
from labtools.artifacts import identity


@pytest.fixture(autouse=True)
def private_ledger(tmp_path, monkeypatch):
    from benchmark.competition import confirmation
    monkeypatch.setattr(confirmation, 'ledger_path', lambda: tmp_path / 'ledger.jsonl')


def spec():
    s = json.loads((d.Path(__file__).resolve().parents[2] / 'suites/competition-decision-v1.json').read_text())
    s['groups'] = {k: s['groups'][k] for k in ('class3_np', 'class3_independent', 'class1', 'class2')}
    s['inference'].update(samples=500, minimum_clusters=2)
    s['planned_comparisons'] = ['test']
    return s


def observations(gain=.2, harm=0, sources=4):
    rows = []
    for i in range(8):
        for condition in ('class1', 'class2', 'class3'):
            rows.append({'molecule_id': f'm{i}', 'population_unit': f'u{i}', 'source': f's{i % sources}',
                         'family_ids': [f'f{i}'], 'condition': condition, 'panel_kind': 'natural-product-withheld',
                         'delta_rr': gain if condition == 'class3' else harm})
    return pd.DataFrame(rows)


def stats(frame, s=None):
    return d.cluster_statistics(frame, {'spec': s or spec()})


def test_promote_with_unchanged_guardrails_reject_harm_inconclusive_missing():
    s = spec()
    assert d.numerical_decision(stats(observations()), s)[0] == 'promote'
    assert d.numerical_decision(stats(observations(harm=-.1)), s)[0] == 'reject'
    assert d.numerical_decision(stats(observations(gain=0)), s)[0] == 'reject'
    assert d.numerical_decision(stats(observations(sources=1)), s)[0] == 'inconclusive'
    frame = observations().query("condition != 'class2'")
    assert d.numerical_decision(stats(frame), s)[0] == 'inconclusive'


def test_required_independent_improvement_cannot_be_unused_or_drowned():
    s = spec()
    frame = observations()
    independent = frame[frame.condition == 'class3'].copy()
    independent['panel_kind'] = 'naturally-absent-independent'
    independent['delta_rr'] = 0
    readings = stats(pd.concat([frame, independent]))
    assert d.numerical_decision(readings, s)[0] == 'promote'
    assert d.numerical_decision(readings, {**s, 'objective': s['transfer_objective']})[0] == 'reject'
    s['groups']['class3_independent']['selector'] = {'condition': 'class3'}
    with pytest.raises(ValueError, match='independent-class3'):
        d.validate_spec(s)


def test_transitive_dependence_reunites_chemistry_family_and_sources():
    frame = pd.DataFrame([
        {'molecule_id': 'a', 'population_unit': 'u1', 'source': 's1', 'family_ids': ['f1']},
        {'molecule_id': 'b', 'population_unit': 'u2', 'source': 's2', 'family_ids': ['f1', 'f2']},
        {'molecule_id': 'c', 'population_unit': 'u3', 'source': 's3', 'family_ids': ['f2']},
        {'molecule_id': 'again', 'population_unit': 'u1', 'source': 's4', 'family_ids': ['f4']},
    ])
    assert len(set(d.dependent_components(frame, 'family'))) == 1
    assert len(set(d.dependent_components(frame, 'source'))) == 3
    frame.loc[0, 'source'] = 'unknown'
    assert d.dependent_components(frame, 'source') is None


def test_repeated_observations_do_not_change_molecule_weight_or_effect():
    frame = observations()
    repeated = pd.concat([frame, *[frame[frame.molecule_id == 'm0']] * 20], ignore_index=True)
    assert stats(repeated)['class3_np']['difference'] == stats(frame)['class3_np']['difference']
    assert stats(repeated)['class3_np']['axes'] == stats(frame)['class3_np']['axes']
    # Two sources: 1 molecule with +1, 9 with 0. Point is .1, never equal-source .5.
    frame = pd.DataFrame([{'molecule_id': str(i), 'population_unit': str(i), 'source': 'a' if i == 0 else 'b',
                           'family_ids': ['f'+str(i)], 'condition': 'class3', 'panel_kind': 'natural-product-withheld',
                           'delta_rr': float(i == 0)} for i in range(10)])
    assert stats(frame)['class3_np']['difference'] == .1


@pytest.mark.parametrize('w', [{'a': -.1, 'b': 1.1}, {'a': float('nan')}, {'a': float('inf')}, {'a': .7, 'b': .44}, {}, {'a': 0}])
def test_invalid_grids_rejected(w):
    with pytest.raises(ValueError):
        weights(w)


def test_normalize_and_mixture_break_even_board_resolution():
    w = weights({'a': .7, 'b': .44}, normalize=True)
    assert sum(w.values()) == pytest.approx(1)
    with pytest.raises(ValueError):
        weights({'a': 1e308, 'b': 1e308}, normalize=True)
    assert project({'a': .2, 'b': -.1}, {'assumed': {'a': .5, 'b': .5}})['assumed']['projected_delta'] == pytest.approx(.05)
    assert break_even(.2, -.1)['minimum_class3_share'] == pytest.approx(1/3)
    assert public_change(.404, .401)['direction'] == 'unresolved-below-resolution'


def bundle(tmp_path, *, mode='retrospective-calibration', no_change=False):
    serving, judge = tmp_path / 'serving', tmp_path / 'judge'
    serving.mkdir(); judge.mkdir()
    ids = [f'm{i}' for i in range(4)]
    view = seal(serving, {'contract': SERVING, 'population_identity': identity(ids), 'metric': metric_identity(), 'split_identity': None})
    pd.DataFrame({'molecule_id': ids, 'smiles': ['CCO', 'CCC', 'CCN', 'CCCl'], 'population_unit': ids,
                  'condition': ['class3']*4, 'panel_kind': ['natural-product-withheld']*4,
                  'source': [f's{i}' for i in range(4)], 'family_ids': [[f'f{i}'] for i in range(4)]}).to_parquet(judge / 'answers.parquet')
    seal(judge, {'contract': JUDGE, 'case_id': 'case3', 'population_identity': identity(ids), 'metric': metric_identity(),
                 'view_identity': view['identity'], 'evidence': {}, 'split_identity': None})
    methods = {'candidate': 'same' if no_change else 'candidate', 'baseline': 'same' if no_change else 'baseline'}
    s = spec(); (tmp_path / 'spec.json').write_text(json.dumps(s))
    policy = d.freeze_policy(tmp_path / 'spec.json', [judge], methods, tmp_path / 'policy.json', comparison='test', base_revision='abc', evidence_mode=mode)
    for role in methods:
        csv = tmp_path / (role + '.csv')
        pd.DataFrame({'molecule_id': ids, 'smiles': ['C']*4}).to_csv(csv, index=False)
        enroll_submission(serving, csv, tmp_path / role, methods[role])
    record = {k: str(tmp_path / k) for k in ('judge', 'candidate', 'baseline', 'evaluation')}
    if mode == 'retrospective-calibration':
        evaluate(judge, tmp_path / 'candidate', tmp_path / 'baseline', tmp_path / 'evaluation', bootstrap=20, policy=tmp_path / 'policy.json')
    return policy, record


def reseal(directory, transform):
    directory = Path(directory)
    manifest = load(directory)
    (directory / 'manifest.json').unlink()
    transform(directory, manifest)
    return seal(directory, {k: v for k, v in manifest.items() if k not in ('identity', 'files')})


def test_end_to_end_null_rejected_and_both_lineages_audited(tmp_path):
    policy, record = bundle(tmp_path, no_change=True)
    result = d.decide(tmp_path / 'policy.json', [record], tmp_path / 'decision')
    assert result['decision'] == 'reject'
    assert set(result['audits'][0]['audits']) == {'candidate', 'baseline'}
    assert any('baseline: incomplete' in r for r in result['transfer_blockers'])
    assert any('independent naturally absent' in r for r in result['transfer_blockers'])
    with pytest.raises(ValueError, match='duplicate'):
        d.decide(tmp_path / 'policy.json', [record, record], tmp_path / 'duplicate')
    with pytest.raises(ValueError, match='incomplete'):
        d.decide(tmp_path / 'policy.json', [], tmp_path / 'missing')


@pytest.mark.parametrize('tamper', ['ranks', 'case_id', 'baseline_identity', 'policy_identity', 'extra_file'])
def test_forged_or_contradictory_evidence_rejected(tmp_path, tamper):
    _, record = bundle(tmp_path)
    def edit(path, manifest):
        if tamper in ('ranks', 'case_id'):
            frame = pd.read_parquet(path / 'per_molecule.parquet')
            if tamper == 'ranks':
                frame['rr_candidate'] = 1
            else:
                frame['case_id'] = 'forged-case'
            frame.to_parquet(path / 'per_molecule.parquet')
        else:
            manifest[tamper] = 'forged'
    if tamper == 'extra_file':
        (Path(record['evaluation']) / 'extra.txt').write_text('extra')
    else:
        reseal(record['evaluation'], edit)
    with pytest.raises(ValueError):
        d.decide(tmp_path / 'policy.json', [record], tmp_path / 'decision')


def test_policy_pre_run_binding_and_immutability(tmp_path):
    policy, record = bundle(tmp_path, mode='prospective-development')
    # Imported predictions cannot be made prospective merely by passing policy at judge time.
    with pytest.raises(ValueError, match='before running'):
        evaluate(record['judge'], record['candidate'], record['baseline'], record['evaluation'], policy=tmp_path / 'policy.json')
    policy['spec']['objective']['minimum_gain'] = .0001
    (tmp_path / 'policy.json').write_text(json.dumps(policy))
    with pytest.raises(ValueError, match='identity mismatch'):
        d.load_policy(tmp_path / 'policy.json')


def test_lineage_complete_valid_selection_meaning():
    clean = {'status': 'component-audit', 'models': {'model': {'components': {'selection': {'assessment': 'no-overlap-in-bound-population', 'meaning': 'consumed-for-model-selection'}}}}}
    assert d.lineage_clean(clean)
    clean['models']['model']['components']['missing'] = {'assessment': 'unknown'}
    assert not d.lineage_clean(clean)


def test_judge_records_development_exposure_even_when_scoring_fails(tmp_path, monkeypatch):
    from benchmark.competition import confirmation, metric
    policy, record = bundle(tmp_path)
    # Clear fixture's prior read to observe the failing downstream invocation.
    confirmation.ledger_path().unlink()
    def fail(*args, **kwargs):
        raise RuntimeError('synthetic scorer failure after labels')
    monkeypatch.setattr(metric, 'rank_submission', fail)
    with pytest.raises(RuntimeError, match='scorer failure'):
        evaluate(record['judge'], record['candidate'], record['baseline'], tmp_path / 'failed', policy=tmp_path / 'policy.json')
    events = confirmation.read_ledger(confirmation.ledger_path())
    assert len(events) == 1 and events[0]['event'] == 'development-explored'
    assert 'sources:s0' in events[0]['membership_tokens']
