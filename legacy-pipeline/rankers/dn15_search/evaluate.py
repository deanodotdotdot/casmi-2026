"""Judge saved official identities against the once-reproduced control."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import pandas as pd
from predict.paths import file_hash
from rankers.dn15_search.run import BUILD, RESULTS, CONTROL, read_gz, write_json, worker_init
from rankers.dn15_search.search import ARMS, EXTRA_CAP


def saved_reach(rows, accepted):
    return any(r.get('key') is not None and (r['key'], r['composition']) in accepted for r in rows)


def one(task):
    from benchmark.scorer import key_and_composition
    arm, j, b = task
    out = read_gz(BUILD / arm / f"{j['molecule_id']}_{j['condition']}.json.gz")
    accepted = {key_and_composition(s) for s in j['answer'].split(';')}
    assert all(k is not None for k, _ in accepted)
    base_reached = bool(b['base_reached'])
    raw = base_reached or saved_reach(out['raw'], accepted)
    capped = base_reached or saved_reach(out['extra'], accepted)
    return {**{k: b[k] for k in ('molecule_id', 'condition', 'group', 'original_panel', 'cost_id',
                                  'base_count', 'base_valid_count', 'base_reached', 'base_rr')},
            'arm': arm, 'raw_reached': raw, 'reached': capped,
            'raw_new_reach': raw and not base_reached, 'new_reach': capped and not base_reached,
            'baseline_answer_retained': base_reached, 'n_candidates': b['base_count']+len(out['extra']),
            'added': len(out['extra']), 'n_valid_candidates': b['base_valid_count']+len(out['extra']),
            'raw_valid_candidates': b['base_valid_count']+len(out['raw'])-out['invalid_key'],
            'raw_count': len(out['raw']), 'raw_unique_metric_new': out['raw_unique_metric_new'],
            'cap_saturated': len(out['extra']) >= EXTRA_CAP, 'invalid_key': out['invalid_key'],
            'seconds': out['seconds'], 'identical_input_reused': 'identical_input_reuse_from' in out,
            **out['stats']}


def main(arm):
    output = RESULTS / f'{arm}_paired.csv'
    if output.exists():
        raise FileExistsError(output)
    parity = json.loads((RESULTS / f'{CONTROL}_selection.json').read_text())
    assert parity['control_scores_reproduced'] and parity['class3_rows'] == 4292
    basepath = RESULTS / f'{CONTROL}_paired.csv'
    control = pd.read_csv(basepath).set_index(['molecule_id', 'condition'], drop=False)
    jobs = pd.read_parquet(BUILD / 'evaluation_only.parquet')
    tasks = [(arm, j, control.loc[(j['molecule_id'], j['condition'])].to_dict()) for j in jobs.to_dict('records')]
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)), mp_context=get_context('spawn'), initializer=worker_init) as pool:
        rows = list(pool.map(one, tasks, chunksize=1))
    pd.DataFrame(rows).to_csv(output, index=False)
    write_json(RESULTS / f'{arm}_coverage_read.json', {'jobs': len(rows), 'seconds': time.monotonic()-started,
        'control_sha256': file_hash(basepath), 'generator_source': json.loads((BUILD / arm / 'source.json').read_text()),
        'evaluation_source_sha256': file_hash(Path(__file__)), 'paired_sha256': file_hash(output),
        'judging': 'stored shared competition metric key AND composition; baseline labels/validity from complete reproduced control'})
    print(f'Full coverage reading complete: {arm}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arm', choices=ARMS, required=True)
    main(ap.parse_args().arm)
