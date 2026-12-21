"""Reproduce historical control selection after exact frozen probability parity."""
from __future__ import annotations
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from rankers.dn15_assembly.run import PREVIOUS, OLD, RESULTS, write_json


def main():
    from benchmark.class3_radius.core import BY_NAME, fp64, fingerprint, generic_scaffold, select_radius
    from benchmark.class3_radius.read1 import pool_window, RowStructures, row_hidden_fn
    from benchmark.conditions import hidden_candidate_keys
    from predict.class3.channel import select
    from predict.class3.generate import Candidate, inchikey14
    from predict.merge import metric_key
    from rankers.class3.common import shifted
    parity = json.loads((RESULTS / 'control_probability_parity.json').read_text())
    assert parity['max_abs_difference'] == 0.
    old = pd.read_parquet(PREVIOUS / 'build/c3_followups/probabilities.parquet')
    high = old[old.arm.eq('mass_feasible') & old.p.ge(.02)].sort_values(['molecule_id', 'condition', 'p', 'smiles'], ascending=[True, True, False, True])
    identities = {s: (metric_key(s), inchikey14(s)) for s in sorted(set(high.smiles))}
    win, pool_rows = pool_window(np.round(high.mass.to_numpy(), 6))
    structures = RowStructures(win.smiles)
    pool = {k: [m for m, _ in values] for k, values in pool_rows.items()}
    forbidden = frozenset(hidden_candidate_keys(1, 'class3'))
    lists, labels = {}, {}
    for key, frame in high.groupby(['molecule_id', 'condition'], sort=False):
        lists[key] = [(Candidate(r.smiles, r.mass, key=identities[r.smiles][0], inchikey14=identities[r.smiles][1]), r.p)
                      for r in frame.itertuples(index=False)]
        labels.update({(key[0], r.smiles): r.is_answer for r in frame.itertuples(index=False)})
    jobs = pd.read_parquet(PREVIOUS / 'build/c3_followups/jobs.parquet', columns=['molecule_id', 'answer'])
    answers = dict(zip(jobs.molecule_id, jobs.answer))
    c3 = pd.read_csv(OLD / 'class3_per_molecule.csv')
    c3 = c3[c3.arm.eq('mass_feasible')]
    rows = []
    fp = {m: fp64(fingerprint(s)[None, :])[0] for m, s in answers.items()}
    sc = {m: generic_scaffold(s) for m, s in answers.items()}
    for r in c3.itertuples(index=False):
        key = r.molecule_id, r.condition
        hidden = row_hidden_fn(BY_NAME[r.condition], fp[r.molecule_id], sc[r.molecule_id], structures)
        chosen = select_radius(lists.get(key, []), .02, 3, pool_rows, forbidden, hidden)
        slot = next((s for s, c in zip((2, 5, 10), chosen) if labels[(r.molecule_id, c.smiles)]), 0)
        rr = 1/slot if slot else 0.
        assert rr == r.rr and slot == r.slot, (key, rr, r.rr)
        rows.append((r.condition, rr))
    costs = pd.read_csv(OLD / 'cost_per_molecule.csv')
    costs = costs[costs.arm.eq('mass_feasible')]
    for r in costs.itertuples(index=False):
        condition = 'class1' if r.group == 'class1_refs' else 'exact'
        inserted = len(select(lists.get((r.molecule_id, condition), []), .02, 3, pool))
        assert inserted == r.inserted
        rank = shifted(r.base_rank, inserted, (2, 5, 10))
        rr = 1/rank if rank else 0.
        assert rank == r.with_rank and abs(rr-r.with_rr) < 1e-14
    results = pd.DataFrame(rows, columns=['condition', 'rr'])
    write_json(RESULTS / 'control_selection_parity.json', {'all_checks_passed': True, 'class3_rows': len(c3),
        'cost_rows': len(costs), 'probability_rows': parity['rows'], 'slot_or_rr_disagreements': 0,
        'insertion_disagreements': 0, 'mrr': results.groupby('condition').rr.mean().to_dict(),
        'selection': 'shared select/select_radius, threshold .02, slots2/5/10, evaluator-owned masks'})
    print(json.dumps(json.loads((RESULTS / 'control_selection_parity.json').read_text()), indent=2))


if __name__ == '__main__':
    main()
