"""Replay three actual generation jobs without reading evaluation labels."""
from __future__ import annotations
from pathlib import Path
import sys
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rankers.dn15_search.run import BUILD, RESULTS, CONTROL, read_gz, write_json, choose_seeds, worker_init
from rankers.dn15_search.search import run_search, Reference, EXTRA_CAP


def replay(job):
    from benchmark.scorer import key_and_composition
    arm = 'posterior_annealing'
    name = f"{job['molecule_id']}_{job['condition']}.json.gz"
    base = read_gz(BUILD / CONTROL / name)['base']
    refs = [Reference(**{k: r[k] for k in ('key', 'smiles', 'rank', 'sim', 'cos')}) for r in job['refs']]
    start = time.monotonic()
    raw, stats = run_search(arm, job['molecule_id'], job['mass'], refs, choose_seeds(job, base))
    graph_seconds = time.monotonic() - start
    seen = {key_and_composition(c['smiles']) for c in base}
    valid = []
    for row in raw:
        key, composition = key_and_composition(row['smiles'])
        if key is None:
            continue
        row.update(key=key, composition=composition)
        if (key, composition) not in seen:
            seen.add((key, composition))
            valid.append(row)
    saved = read_gz(BUILD / arm / name)
    assert raw == saved['raw'] and valid[:EXTRA_CAP] == saved['extra'] and stats == saved['stats']
    return {'molecule_id': job['molecule_id'], 'condition': job['condition'],
            'raw_candidates': len(raw), 'extra_candidates': len(valid[:EXTRA_CAP]),
            'graph_seconds': graph_seconds, 'identity_seconds': time.monotonic()-start-graph_seconds,
            'ordered_candidates_and_stats_identical': True}


def main():
    jobs = read_gz(BUILD / 'generation_inputs.json.gz')
    chosen = []
    for job in jobs:
        name = f"{job['molecule_id']}_{job['condition']}.json.gz"
        path = BUILD / 'posterior_annealing' / name
        if path.exists() and read_gz(path)['extra']:
            chosen.append(job)
        if len(chosen) == 3:
            break
    assert len(chosen) == 3
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)), mp_context=get_context('spawn'), initializer=worker_init) as pool:
        results = list(pool.map(replay, chosen))
    write_json(RESULTS / 'real_job_determinism.json', {'selection': 'first three completed jobs with a nonempty extension, generator order; no labels',
        'answer_file_opened': False, 'processes': len(os.sched_getaffinity(0)), 'jobs': results})
    print(results, flush=True)


if __name__ == '__main__':
    main()
