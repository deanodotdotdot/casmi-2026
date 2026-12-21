import json

import pandas as pd
import pytest

from benchmark.competition.contracts import file_record
from benchmark.competition.diagnostics import diagnose
from benchmark.competition.metric import rank_submission
from labtools.artifacts import identity
from predict.trace import Trace


def test_coverage_limits_ranking_unknowns_and_insertion_harm(tmp_path):
    answers = pd.DataFrame({'molecule_id': ['limit', 'rank', 'harm', 'unknown'], 'smiles': ['CCO'] * 4,
                            'condition': ['class3', 'class3', 'class1', 'class2'],
                            'population_unit': ['same-molecule', 'other', 'same-molecule', 'last'], 'family_id': ['f'] * 4})
    submission = pd.DataFrame({'molecule_id': answers.molecule_id, 'smiles': ['C', 'C', 'C;CCO', 'C']})
    baseline = pd.DataFrame({'molecule_id': answers.molecule_id, 'smiles': ['C', 'C', 'CCO', 'C']})
    submission.to_csv(tmp_path / 'submission.csv', index=False)
    trace = Trace(tmp_path / 'trace.jsonl')
    for mid in ('limit', 'rank', 'harm'):
        trace.emit(mid, 'retrieval_before_limit', ['CCO', 'C'])
        trace.emit(mid, 'retrieval_after_limit', ['C'] if mid == 'limit' else ['CCO', 'C'])
        trace.emit(mid, 'ranking_candidates', ['C'] if mid == 'limit' else ['CCO', 'C'])
        trace.emit(mid, 'generated_before_limit', status='not-run', reason='no generator')
        trace.emit(mid, 'generated_after_limit', status='not-run', reason='no generator')
        trace.emit(mid, 'library_retrieval', [])
        trace.emit(mid, 'final25', ['C', 'CCO'] if mid == 'harm' else ['C'])
    trace.emit('harm', 'pre_insertion', ['CCO'])
    doc = {'trace_identity': identity(file_record(tmp_path / 'trace.jsonl'))}
    rows, summary = diagnose(tmp_path, doc, answers, rank_submission(submission, answers), rank_submission(baseline, answers))
    assert rows.failure_stage.tolist() == ['candidate-limit-loss', 'ranking-or-selection-loss', 'success', 'unknown-upstream-coverage']
    assert rows.set_index('molecule_id').loc['harm', 'insertion_harm']
    assert summary['population_n'] == 4 and summary['unconditional_mrr'] == .125
    assert summary['coverage']['coverage_before_limits']['unknown_n'] == 1
    assert summary['coverage']['coverage_after_limits']['conditional_mrr_if_covered'] == .25
    assert summary['class12_harm']['baseline_relative_n'] == 1
    assert rows.population_unit.tolist().count('same-molecule') == 2
    trace.emit('rank', 'final25', ['CCO'])
    doc['trace_identity'] = identity(file_record(tmp_path / 'trace.jsonl'))
    with pytest.raises(ValueError, match='final25 differs'):
        diagnose(tmp_path, doc, answers, rank_submission(submission, answers), rank_submission(baseline, answers))


def test_raw_simple_prediction_trace_does_not_change_outputs(tmp_path):
    from test_panels import build
    from predict.run import predict
    panel = build(tmp_path, 'class1') / 'serving'
    args = [panel / f for f in ('queries.parquet', 'library.parquet', 'pool.parquet')]
    predict(*args, 'cosine_padded', tmp_path / 'plain.csv', log=lambda _: None)
    predict(*args, 'cosine_padded', tmp_path / 'traced.csv', log=lambda _: None, trace_path=tmp_path / 'trace.jsonl')
    assert (tmp_path / 'plain.csv').read_bytes() == (tmp_path / 'traced.csv').read_bytes()
    events = [json.loads(line) for line in (tmp_path / 'trace.jsonl').read_text().splitlines()]
    assert events[-1]['stage'] == 'final25'
    assert not any('answer' in e or 'condition' in e for e in events)


def test_same_rank_trace_tail_mismatch_is_rejected(tmp_path):
    answers = pd.DataFrame({'molecule_id': ['a'], 'smiles': ['CCO']})
    submission = pd.DataFrame({'molecule_id': ['a'], 'smiles': ['CCO;C']})
    submission.to_csv(tmp_path / 'submission.csv', index=False)
    trace = Trace(tmp_path / 'trace.jsonl')
    trace.emit('a', 'final25', ['CCO', 'CC'])  # same rank and MRR, different tail
    doc = {'trace_identity': identity(file_record(tmp_path / 'trace.jsonl'))}
    scored = rank_submission(submission, answers)
    with pytest.raises(ValueError, match='final25 differs'):
        diagnose(tmp_path, doc, answers, scored, scored)
