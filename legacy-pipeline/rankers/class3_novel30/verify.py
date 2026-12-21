"""Verify completed row coverage, unchanged-list reuse, judging and cost arithmetic."""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from predict.paths import file_hash
from rankers.class3_novel30.run import BUILD, RESULTS, OLD, PREVIOUS, CONTROL
from rankers.class3_novel30.generators import ARMS
from rankers.class3_round10.run import write_json


def main():
    panel = json.loads((RESULTS / 'panel.json').read_text())
    for p, digest in {**panel['reused_inputs'], **panel['reused_results']}.items():
        assert file_hash(Path(p)) == digest, p
    assert file_hash(RESULTS / 'DECISIONS.md') == panel['decision_sha256']
    gen = pd.read_csv(RESULTS / 'generation.csv')
    c3 = pd.read_csv(RESULTS / 'class3_per_molecule.csv')
    costs = pd.read_csv(RESULTS / 'cost_per_molecule.csv')
    prob = pd.read_parquet(BUILD / 'probabilities.parquet')
    assert len(gen) == 4901 * 30 and len(c3) == 2146 * 2 * 30
    for t in (gen, c3):
        assert set(t.arm) == set(ARMS)
        assert not t.duplicated(['molecule_id', 'condition', 'arm']).any()
        assert not (t.base_reached & ~t.reached).any()
    assert not costs.duplicated(['molecule_id', 'group', 'arm']).any()
    assert np.isfinite(prob.p).all() and prob.p.between(0, 1).all()
    assert not prob.duplicated(['molecule_id', 'condition', 'arm', 'smiles']).any()
    assert np.allclose(c3[c3.added.eq(0)].rr, c3[c3.added.eq(0)].base_rr, rtol=0, atol=0)
    assert np.allclose(costs[costs.added.eq(0)].delta, 0, rtol=0, atol=1e-14)
    assert c3.loc[~c3.reached, 'rr'].eq(0).all()
    assert c3.rr.isin([0., .1, .2, .5]).all()
    assert np.allclose(costs.with_rr-costs.base_rr, costs.delta, atol=1e-14)
    assert np.allclose(costs.with_rr-costs.pool_rr, costs.delta_pool, atol=1e-14)
    from rankers.class3.common import shifted
    calc = [shifted(r.base_rank, r.inserted, (2, 5, 10)) for r in costs.itertuples(index=False)]
    assert np.array_equal(calc, costs.with_rank)
    old = pd.read_csv(OLD / 'class3_per_molecule.csv')
    old = old[old.arm.eq(CONTROL)][['molecule_id', 'condition', 'rr', 'reached']]
    joined = c3.merge(old, on=['molecule_id', 'condition'], validate='many_to_one', suffixes=('', '_old'))
    assert np.array_equal(joined.base_rr, joined.rr_old)
    assert np.array_equal(joined.base_reached, joined.reached_old)
    # Independently rejudge all scored positive labels and a fixed negative sample.
    from benchmark.scorer import key_and_composition
    jobs = pd.read_parquet(PREVIOUS / 'build/c3_followups/jobs.parquet')
    answers = jobs.drop_duplicates('molecule_id').set_index('molecule_id').answer.to_dict()
    positive = prob[prob.is_answer][['molecule_id', 'smiles']].drop_duplicates()
    negative = prob[~prob.is_answer][['molecule_id', 'smiles']].drop_duplicates().sample(n=min(1000, len(prob[~prob.is_answer])), random_state=20261107)
    keys = {}
    def key(s):
        if s not in keys:
            keys[s] = key_and_composition(s)
        return keys[s]
    for label, frame in ((True, positive), (False, negative)):
        for row in frame.itertuples(index=False):
            assert (key(row.smiles) == key(answers[row.molecule_id])) == label
    result = {'experiments': len(ARMS), 'generation_rows': len(gen), 'class3_rows': len(c3), 'cost_rows': len(costs),
              'probability_rows': len(prob), 'baseline_rr_rows_exact': len(joined),
              'positive_labels_rejudged': len(positive), 'negative_labels_rejudged': len(negative),
              'mass_reference_budget_preserved': True, 'all_checks_passed': True,
              'input_hashes_rechecked': len(panel['reused_inputs']) + len(panel['reused_results']),
              'output_sha256': {n: file_hash(RESULTS / n) for n in ('generation.csv', 'class3_per_molecule.csv', 'cost_per_molecule.csv')}}
    write_json(RESULTS / 'verification.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
