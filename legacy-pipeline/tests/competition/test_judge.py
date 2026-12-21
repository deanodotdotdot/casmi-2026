import json
from pathlib import Path

import pandas as pd
import pytest

from benchmark.competition.contracts import JUDGE, SERVING, load, metric_identity, seal
from benchmark.competition.judge import enroll_submission, evaluate
from labtools.artifacts import identity
from predict.submission import SubmissionError


def case(tmp_path):
    serving, judge = tmp_path / 'serving', tmp_path / 'judge'
    serving.mkdir(); judge.mkdir()
    pop = ['one', 'two', 'missing']
    view = seal(serving, {'contract': SERVING, 'metric': metric_identity(), 'population_identity': identity(pop)})
    pd.DataFrame({'molecule_id': pop, 'smiles': ['CCO', 'CC(=O)C;CC(O)=C', 'CCCC']}).to_parquet(judge / 'answers.parquet')
    seal(judge, {'contract': JUDGE, 'metric': metric_identity(), 'population_identity': identity(pop),
                 'view_identity': view['identity'], 'case_id': 'case:class3', 'evidence': {'generalization_ready': False}})
    return serving, judge


def prediction(tmp_path, serving, name, rows):
    csv = tmp_path / (name + '.csv')
    pd.DataFrame(rows, columns=['molecule_id', 'smiles']).to_csv(csv, index=False)
    return enroll_submission(serving, csv, tmp_path / name, name)


def test_full_denominator_ranks_and_independent_lists(tmp_path):
    serving, judge = case(tmp_path)
    prediction(tmp_path, serving, 'candidate', [('one', 'invalid-smiles;CCO'), ('two', 'C;CC;CC(O)=C')])
    prediction(tmp_path, serving, 'baseline', [('one', 'CCO'), ('unknown', 'CCCC')])
    result = evaluate(judge, tmp_path / 'candidate', tmp_path / 'baseline', tmp_path / 'evaluation', bootstrap=50)
    assert result['candidate']['n'] == result['baseline']['n'] == result['paired']['n'] == 3
    per = pd.read_parquet(tmp_path / 'evaluation/per_molecule.parquet').set_index('molecule_id')
    assert per.rank_candidate.tolist() == [2, 3, 0]
    assert per.rank_baseline.tolist() == [1, 0, 0]
    assert result['paired']['difference'] == pytest.approx((-0.5 + 1/3) / 3)
    assert not result['raw_serving_verified']
    assert not result['full_list_equality']
    assert not (tmp_path / 'evaluation/metric_key_cache.parquet').exists()  # only process-local metric memo


def test_full_lists_differ_even_when_mrr_is_one(tmp_path):
    serving, judge = case(tmp_path)
    rows = [('one', 'CCO'), ('two', 'CC(=O)C'), ('missing', 'CCCC')]
    prediction(tmp_path, serving, 'a', rows)
    prediction(tmp_path, serving, 'b', [(m, s + ';C') for m, s in rows])
    r = evaluate(judge, tmp_path / 'a', tmp_path / 'b', tmp_path / 'e', bootstrap=10)
    assert r['candidate']['mrr'] == 1
    assert r['rank_equality'] and not r['full_list_equality']


@pytest.mark.parametrize('field', ['', 'NaN', 'C;' * 26])
def test_invalid_submission_rejected(tmp_path, field):
    serving, _ = case(tmp_path)
    with pytest.raises(SubmissionError):
        prediction(tmp_path, serving, 'bad', [('one', field)])


def test_manifest_and_view_changes_rejected(tmp_path):
    serving, judge = case(tmp_path)
    prediction(tmp_path, serving, 'a', [('one', 'CCO')])
    prediction(tmp_path, serving, 'b', [('one', 'CCO')])
    path = tmp_path / 'a/submission.csv'
    path.write_text('molecule_id,smiles\none,C\n')
    with pytest.raises(ValueError, match='payload identity'):
        evaluate(judge, tmp_path / 'a', tmp_path / 'b', tmp_path / 'e')
    other = tmp_path / 'other'; other.mkdir()
    v = load(serving)
    seal(other, {k: v[k] for k in ('contract', 'metric', 'population_identity')} | {'different_view': True})
    prediction(tmp_path, other, 'c', [('one', 'CCO')])
    with pytest.raises(ValueError, match='view_identity'):
        evaluate(judge, tmp_path / 'c', tmp_path / 'b', tmp_path / 'e2')


def test_rank25_invalid_and_duplicate_guesses_retain_positions(tmp_path):
    serving, judge = case(tmp_path)
    prediction(tmp_path, serving, 'a', [('one', ';'.join(['C'] * 24 + ['CCO']))])
    prediction(tmp_path, serving, 'b', [('one', 'C;C;CCO')])
    r = evaluate(judge, tmp_path / 'a', tmp_path / 'b', tmp_path / 'e', bootstrap=10)
    assert r['candidate']['mrr'] == pytest.approx(1/75)
    assert r['baseline']['mrr'] == pytest.approx(1/9)
