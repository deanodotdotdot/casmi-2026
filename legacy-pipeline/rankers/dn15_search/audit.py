"""Evaluator-only check of inherited radius visibility; no generation decisions."""
from __future__ import annotations
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from predict.paths import file_hash
from predict.scorers.analogue import fingerprint
from rankers.dn15_search.run import PREVIOUS, RESULTS, write_json


def main():
    table = PREVIOUS / 'build/radius/library.parquet'
    array = PREVIOUS / 'build/radius/library_fp.npy'
    lib = pd.read_parquet(table, columns=['molecule_key'])
    rows = {k: i for i, k in enumerate(lib.molecule_key)}
    fp = np.load(array, mmap_mode='r')
    assert fp.dtype == np.uint8 and fp.shape[1] == 256
    pop = np.array([i.bit_count() for i in range(256)], np.uint8)
    count = pop[fp].sum(axis=1)
    jobs = pd.read_parquet(PREVIOUS / 'build/c3_followups/jobs.parquet')
    checks, references, maximum = 0, 0, 0.
    for j in jobs[jobs.condition.eq('r0.7')].itertuples(index=False):
        idx = np.array([rows[k] for k in j.keys], dtype=int)
        if len(idx):
            q = fingerprint(j.answer)
            overlap = pop[np.bitwise_and(fp[idx], q)].sum(axis=1)
            sim = overlap / np.maximum(1, count[idx] + pop[q].sum() - overlap)
            assert (sim < .7).all(), j.molecule_id
            maximum = max(maximum, float(sim.max()))
        checks += 1
        references += len(idx)
    write_json(RESULTS / 'radius_visibility_audit.json', {'jobs': checks, 'reference_occurrences': references,
        'all_references_strictly_below_t': True, 't': .7, 'maximum_retained_similarity': maximum,
        'generator_consults_answer': False, 'scope': 'evaluator checks original pinned masks, never selects new references',
        'inputs': {str(p): file_hash(p) for p in (table, array)}})
    print(f'Radius visibility verified on {checks} jobs and {references} reference occurrences')


if __name__ == '__main__':
    main()
