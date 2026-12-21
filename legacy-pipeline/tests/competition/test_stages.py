import json
import pytest
from pathlib import Path

from benchmark.competition.contracts import load, EVALUATION
from labtools.stages.engine import ROOT, execute, plan
from test_panels import fixtures


@pytest.mark.parametrize("with_policy", [False, True])
def test_panel_raw_prediction_judge_publication_and_reuse(tmp_path, with_policy):
    fixtures(tmp_path, 'class1')
    def file(name, contract):
        return {'file': str(tmp_path / name), 'contract': contract}
    def edge(stage, name, contract):
        return {'stage': stage, 'output': name, 'contract': contract}
    def output(name, contract):
        return {'path': name, 'contract': contract}
    stages = {'panel': {'producer': 'labtools.stages.competition:panel', 'inputs': {
        name: file(filename, contract) for name, filename, contract in [
            ('enrollment', 'enrollment.json', 'competition-enrollment/v1'),
            ('raw_source', 'raw.parquet', 'raw-spectra-source/v1'),
            ('library', 'library.parquet', 'spectral-library/v1'),
            ('pool', 'pool.parquet', 'structure-pool/v1'),
            ('alias_map', 'aliases.json', 'identity-aliases/v1'),
            ('exclude_ids', 'excluded.txt', 'molecule-ids/v1')]},
        'outputs': {'serving': output('serving', 'competition-serving/v1'),
                    'judge': output('judge', 'competition-judge/v1')}}}
    for name, method in [('candidate', 'cosine_padded'), ('baseline', 'precursor_count')]:
        stages[name] = {'producer': 'labtools.stages.competition:predict',
                        'parameters': {'method': method, 'processes': 1},
                        'inputs': {'serving': edge('panel', 'serving', 'competition-serving/v1'),
                                   'merge_params': {'file': str(ROOT / 'predict/merge_params.json'), 'contract': 'merge-parameters/v1'}},
                        'outputs': {'prediction': output('prediction', 'competition-prediction/v1')}}
    stages['judge'] = {'producer': 'labtools.stages.competition:judge', 'parameters': {'bootstrap': 20},
                       'inputs': {'judge': edge('panel', 'judge', 'competition-judge/v1'),
                                  **{k: edge(k, 'prediction', 'competition-prediction/v1') for k in ('candidate', 'baseline')}},
                       'outputs': {'evaluation': output('evaluation', EVALUATION)}}
    target = 'judge'
    if with_policy:
        from test_decisions import spec
        from benchmark.competition.decisions import POLICY, DECISION
        (tmp_path / 'spec.json').write_text(json.dumps(spec()))
        stages['policy'] = {'producer': 'labtools.stages.competition:policy',
            'parameters': {'candidate': 'cosine_padded', 'baseline': 'precursor_count', 'comparison': 'test', 'processes': 1},
            'inputs': {'spec': file('spec.json', 'competition-decision-spec/v1'), 'judge': edge('panel', 'judge', 'competition-judge/v1'),
                       'merge_params': {'file': str(ROOT / 'predict/merge_params.json'), 'contract': 'merge-parameters/v1'}},
            'outputs': {'policy': output('policy.json', POLICY)}}
        for role in ('candidate', 'baseline'):
            stages[role]['inputs']['policy'] = edge('policy', 'policy', POLICY)
            stages[role]['parameters']['policy_role'] = role
        stages['judge']['inputs']['policy'] = edge('policy', 'policy', POLICY)
        stages['decision'] = {'producer': 'labtools.stages.competition:decision',
            'inputs': {**stages['judge']['inputs'], 'evaluation': edge('judge', 'evaluation', EVALUATION)},
            'outputs': {'decision': output('decision', DECISION)}}
        target = 'decision'
    for stage in stages.values():
        stage['code'] = ['benchmark/competition', 'predict', 'clean', 'ranker', 'pool']
    path = tmp_path / 'pipeline.json'
    path.write_text(json.dumps({'version': 1, 'name': 'competition-test', 'target': target, 'stages': stages}))
    kwargs = {'input_root': tmp_path, 'store': tmp_path / 'store'}
    assert all(s['status'] == 'run' for s in plan(path, **kwargs)['stages'])
    _, run = execute(path, runs_root=tmp_path / 'runs', **kwargs)
    assert run['status'] == 'completed'
    judge_stage = next(s for s in run['stages'] if s['name'] == 'judge')
    result = load(Path(judge_stage['artifact']) / 'outputs/evaluation', EVALUATION)
    if with_policy:
        decision = load(Path(run['stages'][-1]['artifact']) / 'outputs/decision', DECISION)
        assert decision['transfer_decision'] == 'inconclusive'
        assert decision['policy_identity'] == result['policy_identity']
    assert result['paired']['n'] == 1 and result['raw_serving_verified']
    assert all(s['status'] == 'reuse' for s in plan(path, **kwargs)['stages'])
    _, reused = execute(path, runs_root=tmp_path / 'runs', **kwargs)
    assert all(s['action'] == 'reused' for s in reused['stages'])
    for stage in run['stages']:
        assert not list((Path(stage['artifact']) / 'outputs').glob('*.work'))


def test_policy_adapter_binds_role_specific_assets_and_consumed_receipts(tmp_path, monkeypatch):
    from labtools.stages import competition
    from benchmark.competition import serving, decisions
    calls, frozen = [], {}
    def planned(method, **kwargs):
        calls.append((method, kwargs))
        return {'name': method, **kwargs}
    def freeze(*args, **kwargs):
        frozen['methods'] = args[2]
    monkeypatch.setattr(serving, 'planned_method', planned)
    monkeypatch.setattr(decisions, 'freeze_policy', freeze)
    competition.policy({'parameters': {'candidate': 'candidate', 'baseline': 'baseline', 'comparison': 'test'},
        'inputs': {'spec': 'spec', 'judge': 'judge', 'merge_params': 'common-params', 'glacier': 'common-glacier',
                   'candidate_checkpoint': 'candidate.pt', 'baseline_checkpoint': 'baseline.pt',
                   'candidate_ranker_lineage': 'candidate-receipt.json', 'baseline_ranker_lineage': 'baseline-receipt.json',
                   'candidate_merge_params': 'candidate-params', 'glacier_lineage': 'common-glacier-receipt.json'},
        'outputs': {'policy': str(tmp_path / 'policy.json')}, 'contracts': {'policy': decisions.POLICY}})
    assert len(calls) == 2
    a, b = frozen['methods']['candidate'], frozen['methods']['baseline']
    assert a['checkpoint'] == 'candidate.pt' and b['checkpoint'] == 'baseline.pt'
    assert a['merge_params'] == 'candidate-params' and b['merge_params'] == 'common-params'
    assert a['training_receipts'] == ['candidate-receipt.json', 'common-glacier-receipt.json']
    assert b['training_receipts'] == ['baseline-receipt.json', 'common-glacier-receipt.json']


def test_decision_adapter_forwards_cohort_and_confirmation(tmp_path, monkeypatch):
    from labtools.stages import competition
    from benchmark.competition import decisions
    captured = {}
    def decide(policy, records, output, **kwargs):
        captured.update(policy=policy, records=records, **kwargs)
    monkeypatch.setattr(decisions, 'decide', decide)
    competition.decision({'parameters': {}, 'inputs': {k: k for k in ('policy', 'evaluation', 'judge', 'candidate', 'baseline', 'cohort', 'confirmation')},
        'outputs': {'decision': str(tmp_path / 'decision')}, 'contracts': {'decision': decisions.DECISION}})
    assert captured['records'][0]['cohort'] == 'cohort'
    assert captured['confirmation'] == 'confirmation'
