import json
from pathlib import Path

import pandas as pd
import pytest

from benchmark.competition import confirmation as c, decisions as d
from benchmark.competition.contracts import JUDGE, SERVING, load, metric_identity, seal, file_record
from benchmark.competition.judge import evaluate, enroll_submission
from benchmark.competition.splits import metric_keys, family_of
from labtools.artifacts import identity
from test_decisions import spec, reseal


def fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(c, 'ledger_path', lambda: tmp_path / 'shared-ledger/ledger.jsonl')
    monkeypatch.setattr(c, 'ROOT', tmp_path)
    (tmp_path / 'suites').mkdir()
    (tmp_path / 'suites/competition-exposure-v1.json').write_text('{}')
    serving, judge, inventory = [tmp_path / k for k in ('serving', 'judge', 'inventory')]
    for p in (serving, judge, inventory):
        p.mkdir()
    ids, smiles = ['new1', 'new2'], ['C1CCCCC1', 'c1ccccc1']
    view = seal(serving, {'contract': SERVING, 'metric': metric_identity(), 'population_identity': identity(ids), 'split_identity': 'synthetic-split'})
    frame = pd.DataFrame({'molecule_id': ids, 'smiles': smiles, 'source': ['new-source']*2, 'population_unit': ids,
                          'family_ids': [family_of(s) for s in smiles], 'condition': ['class3']*2,
                          'panel_kind': ['naturally-absent-independent']*2, 'source_exposure': ['unseen-declared']*2,
                          'split_partition': ['confirmation']*2})
    frame.to_parquet(judge / 'answers.parquet', index=False)
    seal(judge, {'contract': JUDGE, 'case_id': 'fresh-case', 'metric': metric_identity(), 'population_identity': identity(ids),
                 'view_identity': view['identity'], 'split_identity': 'synthetic-split', 'partitions': ['confirmation'],
                 'evidence': {}, 'panel_kind': 'naturally-absent-independent'})
    (tmp_path / 'spec.json').write_text(json.dumps(spec()))
    policy = d.freeze_policy(tmp_path / 'spec.json', [judge], {'candidate': 'candidate', 'baseline': 'baseline'}, tmp_path / 'policy.json', comparison='test', base_revision='fixture', evidence_mode='prospective-confirmation')
    for role in ('candidate', 'baseline'):
        csv = tmp_path / (role + '.csv')
        pd.DataFrame({'molecule_id': ids, 'smiles': smiles if role == 'candidate' else ['C']*2}).to_csv(csv, index=False)
        enroll_submission(serving, csv, tmp_path / role, role)
        reseal(tmp_path / role, lambda p, doc: doc.update(policy_identity=policy['identity']))
    (inventory / 'source_history.json').write_text(json.dumps({'new-source': {'status': 'unseen-declared', 'evidence_file': 'review.txt'}}))
    (inventory / 'review.txt').write_text('Synthetic protocol fixture only, not independent scientific evidence.')
    seal(inventory, {'contract': c.INVENTORY, 'cohort_id': 'cohort-new', 'sources': ['new-source'],
                     'families': sorted({f for s in smiles for f in family_of(s)}), 'population_units': ids,
                     'metric_keys': sorted({k for s in smiles for k in metric_keys(s)}),
                     'label_files': {'fresh-case': file_record(judge / 'answers.parquet')}})
    record = {k: str(tmp_path / k) for k in ('judge', 'candidate', 'baseline')}
    return policy, record


def test_freeze_reserve_read_once_and_receipt_validation(tmp_path, monkeypatch):
    policy, record = fixture(tmp_path, monkeypatch)
    design = c.freeze_design(tmp_path / 'policy.json', tmp_path / 'inventory', tmp_path / 'design.json')
    assert c.read_ledger(c.ledger_path())[0]['event'] == 'reserved'
    result = c.read_once(tmp_path / 'design.json', [record], tmp_path / 'read')
    assert [e['event'] for e in c.read_ledger(c.ledger_path())] == ['reserved', 'read-started', 'case-opened', 'read-completed']
    c.verify_completed_read(tmp_path / 'read/receipt.json', policy, result['evaluations'])
    with pytest.raises(ValueError, match='already consumed'):
        c.read_once(tmp_path / 'design.json', [record], tmp_path / 'another-read')
    with pytest.raises(ValueError, match='already reserved'):
        c.freeze_design(tmp_path / 'policy.json', tmp_path / 'inventory', tmp_path / 'another-design.json')
    wrong = dict(policy, identity='wrong')
    with pytest.raises(ValueError, match='another policy'):
        c.verify_completed_read(tmp_path / 'read/receipt.json', wrong, result['evaluations'])
    # Same completed candidate can be verified; cannot turn fixture lineage into clean transfer.
    decision = d.decide(tmp_path / 'policy.json', result['evaluations'], tmp_path / 'decision', confirmation=tmp_path / 'read/receipt.json')
    assert decision['transfer_decision'] == 'inconclusive'


@pytest.mark.parametrize('with_policy', [False, True])
def test_direct_judge_and_decision_reject_before_label_parse(tmp_path, monkeypatch, with_policy):
    _, record = fixture(tmp_path, monkeypatch)
    original = pd.read_parquet
    opened = []
    def guarded(path, *a, **kw):
        if str(path).endswith('answers.parquet'):
            opened.append(str(path))
            raise AssertionError('labels were opened without reserved read')
        return original(path, *a, **kw)
    monkeypatch.setattr(pd, 'read_parquet', guarded)
    kwargs = {'policy': tmp_path / 'policy.json'} if with_policy else {}
    with pytest.raises(ValueError):
        evaluate(record['judge'], record['candidate'], record['baseline'], tmp_path / 'forbidden', **kwargs)
    with pytest.raises(ValueError, match='completed read receipt'):
        d.decide(tmp_path / 'policy.json', [{**record, 'evaluation': 'missing'}], tmp_path / 'decision')
    assert not opened


def test_failure_consumes_read_and_renaming_cohort_cannot_reset(tmp_path, monkeypatch):
    _, record = fixture(tmp_path, monkeypatch)
    # The labels are bound but the claimed public chemistry inventory lies.
    reseal(tmp_path / 'inventory', lambda p, doc: doc.update(metric_keys=['wrong-key']))
    c.freeze_design(tmp_path / 'policy.json', tmp_path / 'inventory', tmp_path / 'design.json')
    with pytest.raises(ValueError, match='opened chemistry differs'):
        c.read_once(tmp_path / 'design.json', [record], tmp_path / 'failed')
    with pytest.raises(ValueError, match='already consumed'):
        c.read_once(tmp_path / 'design.json', [record], tmp_path / 'retry')
    reseal(tmp_path / 'inventory', lambda p, doc: doc.update(cohort_id='new-name'))
    with pytest.raises(ValueError, match='already reserved'):
        c.freeze_design(tmp_path / 'policy.json', tmp_path / 'inventory', tmp_path / 'renamed.json')


def test_known_explored_source_and_missing_history_refused(tmp_path, monkeypatch):
    _, record = fixture(tmp_path, monkeypatch)
    (tmp_path / 'suites/competition-exposure-v1.json').write_text(json.dumps({'sources': ['new-source']}))
    with pytest.raises(ValueError, match='previously explored'):
        c.freeze_design(tmp_path / 'policy.json', tmp_path / 'inventory', tmp_path / 'design.json')
    (tmp_path / 'suites/competition-exposure-v1.json').write_text('{}')
    def unknown_history(path, doc):
        (path / 'source_history.json').write_text(json.dumps({'new-source': {'status': 'unknown'}}))
    reseal(tmp_path / 'inventory', unknown_history)
    with pytest.raises(ValueError, match='freshness'):
        c.freeze_design(tmp_path / 'policy.json', tmp_path / 'inventory', tmp_path / 'design.json')


def test_ledger_corruption_detected(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    c.freeze_design(tmp_path / 'policy.json', tmp_path / 'inventory', tmp_path / 'design.json')
    path = c.ledger_path()
    events = c.read_ledger(path)
    events[0]['cohort_id'] = 'forged'
    path.write_text(json.dumps(events[0])+'\n')
    with pytest.raises(ValueError, match='chain corrupted'):
        c.read_ledger(path)


def test_complete_synthetic_confirmation_can_promote_transfer(tmp_path, monkeypatch):
    """All-valid contract fixture only; no claim of actual scientific evidence."""
    from benchmark.competition.splits import freeze
    from predict.trace import TRACE
    monkeypatch.setattr(c, 'ledger_path', lambda: tmp_path / 'ledger.jsonl')
    monkeypatch.setattr(c, 'ROOT', tmp_path)
    (tmp_path / 'suites').mkdir()
    (tmp_path / 'suites/competition-exposure-v1.json').write_text('{}')
    molecules = [
        {'molecule_id': 'np-a', 'smiles': 'C1CC1', 'source': 'np-source-a', 'partition': 'confirmation'},
        {'molecule_id': 'np-b', 'smiles': 'C1CCC1', 'source': 'np-source-b', 'partition': 'confirmation'},
        {'molecule_id': 'abs-a', 'smiles': 'c1ccccc1', 'source': 'abs-source-a', 'partition': 'confirmation'},
        {'molecule_id': 'abs-b', 'smiles': 'c1ccncc1', 'source': 'abs-source-b', 'partition': 'confirmation'},
    ]
    (tmp_path / 'members.json').write_text(json.dumps(molecules))
    history = {r['source']: {'status': 'unseen-declared'} for r in molecules}
    (tmp_path / 'history.json').write_text(json.dumps(history))
    split = freeze(tmp_path / 'members.json', tmp_path / 'split.json', source_history=tmp_path / 'history.json')
    members = {r['molecule_id']: r for r in split['molecules']}
    cohort = tmp_path / 'cohort'; cohort.mkdir()
    raw_record = {'sha256': '0'*64, 'bytes': 0}
    measurements = [{'molecule_id': r['molecule_id'], 'metric_keys': metric_keys(r['smiles']), 'raw_rows': [i]} for i, r in enumerate(molecules[2:])]
    cohort_files = {
        'measurements.json': measurements,
        'source_history.json': {r['source']: {'status': 'unseen-declared', 'evidence_file': 'review.txt'} for r in molecules[2:]},
        'reference_universes.json': [{'metric_keys_file': 'universe.json', 'scope': 'complete-declared-reference', 'source_artifact_sha256': 'f'*64}],
        'universe.json': [], 'structural_authentication.json': {'evidence_files': ['review.txt']},
    }
    for name, value in cohort_files.items():
        (cohort / name).write_text(json.dumps(value))
    (cohort / 'review.txt').write_text('Synthetic-only authentication fixture.')
    cohort_doc = seal(cohort, {'contract': 'competition-cohort/v1', 'raw_source': raw_record})
    records, judge_dirs = [], []
    for index, (condition, kind, rows) in enumerate([
        ('class1', 'natural-product-withheld', molecules[:2]),
        ('class2', 'natural-product-withheld', molecules[:2]),
        ('class3', 'natural-product-withheld', molecules[:2]),
        ('class3', 'naturally-absent-independent', molecules[2:]),
    ]):
        directory = tmp_path / f'case-{index}'; directory.mkdir()
        serving, judge = directory / 'serving', directory / 'judge'
        serving.mkdir(); judge.mkdir()
        ids = [r['molecule_id'] for r in rows]
        view = seal(serving, {'contract': SERVING, 'metric': metric_identity(), 'population_identity': identity(ids), 'split_identity': split['identity'], 'case_marker': index})
        data = [{**r, 'population_unit': members[r['molecule_id']]['population_unit'], 'family_ids': members[r['molecule_id']]['family_ids'],
                 'family_id': members[r['molecule_id']]['family_cluster'], 'condition': condition, 'panel_kind': kind,
                 'split_partition': 'confirmation', 'source_exposure': 'unseen-declared'} for r in rows]
        pd.DataFrame(data).to_parquet(judge / 'answers.parquet', index=False)
        (judge / 'split.json').write_text(json.dumps(split))
        if kind == 'naturally-absent-independent':
            enrollment = {'raw_source': raw_record, 'molecules': [{**r, 'raw_rows': [i]} for i, r in enumerate(rows)]}
            (judge / 'enrollment.json').write_text(json.dumps(enrollment))
        seal(judge, {'contract': JUDGE, 'case_id': f'case-{index}', 'metric': metric_identity(), 'population_identity': identity(ids),
                     'view_identity': view['identity'], 'split_identity': split['identity'], 'partitions': ['confirmation'], 'evidence': {},
                     'panel_kind': kind, 'cohort_identity': cohort_doc['identity'] if kind == 'naturally-absent-independent' else None})
        judge_dirs.append(judge)
        records.append({k: str(directory / k) for k in ('judge', 'candidate', 'baseline')} | {'cohort': str(cohort)})
    specification = spec()
    (tmp_path / 'spec.json').write_text(json.dumps(specification))
    policy = d.freeze_policy(tmp_path / 'spec.json', judge_dirs, {'candidate': 'synthetic-candidate', 'baseline': 'synthetic-baseline'},
                             tmp_path / 'policy.json', comparison='test', base_revision='synthetic-fixture', evidence_mode='prospective-confirmation')
    inventory = tmp_path / 'inventory'; inventory.mkdir()
    (inventory / 'source_history.json').write_text(json.dumps({s: {**h, 'evidence_file': 'review.txt'} for s, h in history.items()}))
    (inventory / 'review.txt').write_text('Synthetic fixture; does not certify any real cohort.')
    seal(inventory, {'contract': c.INVENTORY, 'cohort_id': 'synthetic-full', 'sources': sorted(history),
                     'families': sorted({f for r in members.values() for f in r['family_ids']}),
                     'population_units': sorted({r['population_unit'] for r in members.values()}),
                     'metric_keys': sorted({k for r in members.values() for k in r['metric_keys']}),
                     'label_files': {f'case-{i}': file_record(path / 'answers.parquet') for i, path in enumerate(judge_dirs)}})
    c.freeze_design(tmp_path / 'policy.json', inventory, tmp_path / 'design.json')
    for record in records:
        directory = Path(record['judge']).parent
        answers = pd.read_parquet(directory / 'judge/answers.parquet')  # fixture custodian materializes synthetic predictions
        for role in ('candidate', 'baseline'):
            strings = answers.smiles.tolist() if role == 'candidate' or answers.condition.iloc[0] != 'class3' else ['C']*len(answers)
            csv = directory / (role + '.csv')
            pd.DataFrame({'molecule_id': answers.molecule_id, 'smiles': strings}).to_csv(csv, index=False)
            enroll_submission(directory / 'serving', csv, directory / role, 'synthetic-' + role)
            def complete(path, doc):
                lineage = {'stateless-fixture': {'status': 'not-used', 'domain': 'training'}}
                (path / 'lineage.json').write_text(json.dumps(lineage))
                events = [{'contract': TRACE, 'molecule_id': m, 'stage': 'final25', 'status': 'available', 'smiles': [s], 'count': 1} for m, s in zip(answers.molecule_id, strings)]
                (path / 'trace.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
                doc.update(policy_identity=policy['identity'], raw_serving_verified=True, lineage_identity=identity(lineage), trace_identity=identity(file_record(path / 'trace.jsonl')))
            reseal(directory / role, complete)
    receipt = c.read_once(tmp_path / 'design.json', records, tmp_path / 'read')
    decision = d.decide(tmp_path / 'policy.json', receipt['evaluations'], tmp_path / 'decision', confirmation=tmp_path / 'read/receipt.json')
    assert decision['development_selection'] == decision['transfer_decision'] == 'promote'
    assert decision['transfer_blockers'] == []
