"""Independently compare saved search control rows with original round10 evidence."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
WORKER = ROOT.with_name('mass-spec-dn15-search')/'results/dn15/search'
OLD = ROOT/'results/c3_followups'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path, index, old=False):
    frame = pd.read_csv(path)
    if old:
        frame = frame[frame.arm.eq('mass_feasible')]
    assert not frame.duplicated(index).any()
    return frame.set_index(index).sort_index()


files = [WORKER/'mass_feasible_paired.csv', OLD/'generation.csv',
         WORKER/'mass_feasible_scored.csv', OLD/'class3_per_molecule.csv',
         WORKER/'mass_feasible_cost.csv', OLD/'cost_per_molecule.csv']
g, og = [load(p, ['molecule_id', 'condition'], old=i == 1) for i, p in enumerate(files[:2])]
assert len(g) == len(og) == 4901 and g.index.equals(og.index)
for field in ('group', 'original_panel', 'n_candidates', 'reached'):
    assert g[field].equals(og[field]), field
s, os = [load(p, ['molecule_id', 'condition'], old=i == 1) for i, p in enumerate(files[2:4])]
assert len(s) == len(os) == 4292 and s.index.equals(os.index)
for field in ('group', 'original_panel', 'reached', 'n_candidates', 'slot', 'rr'):
    assert s[field].equals(os[field]), field
c, oc = [load(p, ['molecule_id', 'group'], old=i == 1) for i, p in enumerate(files[4:])]
assert len(c) == len(oc) == 1549 and c.index.equals(oc.index)
for field in ('fold', 'inserted', 'base_rank', 'with_rank'):
    assert c[field].equals(oc[field]), field
for field, original in (('pool_rr', 'base_rr'), ('base_rr', 'with_rr'), ('with_rr', 'with_rr'), ('delta_pool', 'delta')):
    assert np.allclose(c[field], oc[original], rtol=0, atol=1e-14), field
assert np.allclose(c.delta, 0, rtol=0, atol=1e-14)
probability = ROOT/'build/dn15_recovery/round10/build/c3_followups/probabilities.parquet'
assert sha(probability) == '8986b52dad859a8b57b98a2f258113b0606b53a47819e35f7b692a7358477eaa'
out = {'utc': datetime.now(timezone.utc).isoformat(), 'all_checks_passed': True,
       'generation_rows': len(g), 'class3_score_rows': len(s), 'cost_rows': len(c),
       'held_out_cost_ids': len(c.index.get_level_values('molecule_id').unique()),
       'overlapping_cost_groups': len(c.index.get_level_values('group').unique()),
       'exact_score_slot_count_fold_and_rank_parity': True, 'cost_float_absolute_tolerance': 1e-14,
       'probabilities': 'Search reuses the original probabilities; no recomputation or new encoder call.',
       'probability_archive_sha256': sha(probability), 'auditor_sha256': sha(Path(__file__)),
       'sha256': {str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p): sha(p) for p in files}}
assert out['held_out_cost_ids'] == 609 and out['overlapping_cost_groups'] == 5
with (ROOT/'results/dn15/manager/search_control_review.json').open('x') as f:
    json.dump(out, f, indent=2)
    f.write('\n')
print(json.dumps({k: v for k, v in out.items() if k != 'sha256'}))
