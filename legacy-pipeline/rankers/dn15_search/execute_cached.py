"""Reuse exactly identical condition inputs; no search or cap setting changes.

Q1 used the original executor. Q2/Q3 may avoid replaying a pure function when the
entire ordered generator input and baseline candidates are identical. Logical
budgets remain unchanged; physical work and reuse counts are reported separately.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rankers.dn15_search.run import (BUILD, RESULTS, CONTROL, read_gz, save_gz, write_json,
                                     assert_safe, search_one, worker_init)
from rankers.dn15_search.search import ARMS
from predict.paths import file_hash


def equivalent(a, b, base_a, base_b):
    assert_safe(a)
    assert_safe(b)
    def payload(j, base):
        return json.dumps([j['molecule_id'], j['mass'], j['refs'], base],
                          ensure_ascii=True, allow_nan=False, separators=(',', ':')).encode('ascii')
    # Equality of Python floats would conflate -0.0 and +0.0. Require identical
    # serialized inputs; ordered reference/candidate arrays are never sorted.
    return payload(a, base_a) == payload(b, base_b)


def main(arm):
    if (RESULTS / f'{arm}_execution.json').exists():
        raise FileExistsError('completed execution')
    pins = {name: file_hash(Path(__file__).parent / name) for name in ('run.py', 'search.py', 'execute_cached.py')}
    pinpath = BUILD / arm / 'source.json'
    if pinpath.exists():
        assert json.loads(pinpath.read_text()) == pins
    else:
        write_json(pinpath, pins)
    jobs = read_gz(BUILD / 'generation_inputs.json.gz')
    primary, groups, unique = {}, {}, []
    for j in jobs:
        name = f"{j['molecule_id']}_{j['condition']}.json.gz"
        base = read_gz(BUILD / CONTROL / name)['base']
        previous = primary.get(j['molecule_id'])
        if previous is not None and equivalent(previous[0], j, previous[1], base):
            primary_name = f"{previous[0]['molecule_id']}_{previous[0]['condition']}.json.gz"
            groups[primary_name].append(name)
        else:
            unique.append(j)
            primary[j['molecule_id']] = (j, base)
            groups[name] = []
    start = time.monotonic()
    total, copied = 0, 0
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)), mp_context=get_context('spawn'), initializer=worker_init) as pool:
        for mid, condition in pool.map(search_one, [(arm, j) for j in unique], chunksize=1):
            name = f'{mid}_{condition}.json.gz'
            total += 1
            if groups[name]:
                doc = read_gz(BUILD / arm / name)
                # No completed evidence is modified. Only omitted duplicate jobs
                # get a fresh checkpoint with zero additional compute time.
                reused = {**doc, 'seconds': 0., 'identical_input_reuse_from': name}
                for dest in groups[name]:
                    path = BUILD / arm / dest
                    if path.exists():
                        assert read_gz(path) == reused
                    else:
                        save_gz(path, reused)
                    copied += 1
                    total += 1
            if total // 100 != (total - 1 - len(groups[name])) // 100:
                print(f'{arm}: {total}/{len(jobs)} logical jobs, {copied} identical reuses; {time.monotonic()-start:.1f}s', flush=True)
    assert total == len(jobs)
    write_json(RESULTS / f'{arm}_execution.json', {'arm': arm, 'jobs': len(jobs), 'physical_jobs': len(unique),
        'identical_input_reuse_jobs': copied, 'seconds': time.monotonic()-start,
        'processes': len(os.sched_getaffinity(0)), 'source': pins,
        'reuse_rule': 'same opaque ID, mass, full ordered references and baseline candidate records; condition is not an algorithm input',
        'identity_comparison': 'byte-identical serialization, including signed zero; one fixed arm/RNG/settings/source per execution',
        'search_settings_changed': False})


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arm', choices=ARMS[1:], required=True)
    main(ap.parse_args().arm)
