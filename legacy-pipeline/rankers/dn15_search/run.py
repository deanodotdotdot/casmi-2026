"""Private runner. Preparation/evaluation owns labels; generation workers do not.

MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec /home/dean/mass-spec/.venv/bin/python -I rankers/dn15_search/run.py STAGE [--arm ARM]
"""
from __future__ import annotations
import argparse
import gzip
import json
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from dataclasses import asdict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from predict.paths import file_hash, input_path
from rankers.dn15_search.search import ARMS, Reference, run_search, EXTRA_CAP, SEED_LIMIT

PREVIOUS = Path('/home/dean/mass-spec-c3-round10')
OLD = PREVIOUS / 'results/c3_followups'
BUILD = ROOT / 'build/dn15_search'
RESULTS = ROOT / 'results/dn15/search'
CONTROL = 'mass_feasible'
CFG = {'model': str(ROOT / 'predict/class3/channel_c3.json'), 'slots': [2, 5, 10], 'threshold': .02,
       'gate_library': False, 'relatives': 20, 'max_candidates': 300, 'pairs': True,
       'relative_selection': 'mass_feasible', 'analogue_depth': 1000}


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n')


def save_gz(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    temp = path.with_suffix('.tmp')
    with gzip.open(temp, 'wt') as f:
        json.dump(obj, f, allow_nan=False)
    temp.replace(path)


def read_gz(path):
    with gzip.open(path, 'rt') as f:
        return json.load(f)


def prepare():
    """Evaluator-owned visibility. Persist separate label-free worker input."""
    from benchmark.class3_radius.dump import deep_lists
    from benchmark.conditions import hidden_candidate_keys, twin_observation_keys
    from rdkit import __version__ as rdkit_version
    panel = json.loads((OLD / 'panel.json').read_text())
    pins = {PREVIOUS / 'build/c3_followups/jobs.parquet': panel['jobs_sha256'],
            PREVIOUS / 'build/c3_followups/analogues_class1.parquet': panel['class1_deep_sha256'],
            PREVIOUS / 'build/radius/analogues_deep.parquet': panel['class3_deep_sha256']}
    pins.update({Path(k): v for k, v in panel['cost_sources'].items()})
    pins[PREVIOUS / 'build/c3_followups/probabilities.parquet'] = json.loads((OLD / 'ranking_run.json').read_text())['probabilities_sha256']
    for path, digest in pins.items():
        assert file_hash(path) == digest, path
    assert file_hash(Path(CFG['model'])) == json.loads((OLD / 'ranking_run.json').read_text())['model_sha256']
    if (RESULTS / 'panel.json').exists():
        raise FileExistsError('prepared panel already exists')
    BUILD.mkdir(parents=True, exist_ok=True)
    jobs = pd.read_parquet(PREVIOUS / 'build/c3_followups/jobs.parquet')
    final = set((ROOT / 'benchmark/frozen/final_slice_t1.txt').read_text().split())
    assert not set(jobs.molecule_id) & final
    assert jobs.molecule_id.nunique() == 2146
    hidden = hidden_candidate_keys(1, 'class3')
    for j in jobs[jobs.condition.ne('class1')].itertuples(index=False):
        assert not set(j.keys) & hidden
    deep = {'class1': deep_lists(PREVIOUS / 'build/c3_followups/analogues_class1.parquet'),
            'class3': deep_lists(PREVIOUS / 'build/radius/analogues_deep.parquet')}
    sm = pd.read_parquet(input_path('build/ranker/pool_A.parquet'), columns=['molecule_key', 'smiles'])
    smiles = dict(zip(sm.molecule_key, sm.smiles))
    missing_smiles = sum(not smiles.get(k) for ks in jobs['keys'] for k in ks)
    # No formula, fingerprint, group, answer or eligibility metric crosses here.
    safe = []
    for j in jobs.itertuples(index=False):
        an = deep['class1' if j.condition == 'class1' else 'class3'].get(j.molecule_id, {})
        refs = []
        for rank, key in enumerate(j.keys, 1):
            assert key in an
            refs.append({'key': key, 'smiles': smiles.get(key), 'rank': rank,
                         'sim': float(an[key][0]), 'cos': float(an[key][1]),
                         'values': [float(v) for v in an[key]]})
        safe.append({'molecule_id': j.molecule_id, 'condition': j.condition,
                     'mass': float(j.mass), 'refs': refs})
    save_gz(BUILD / 'generation_inputs.json.gz', safe)
    jobs.drop(columns=['keys']).to_parquet(BUILD / 'evaluation_only.parquet', index=False)
    for name in ('novelty.csv', 'cost_base.csv'):
        target = RESULTS / name
        if target.exists():
            raise FileExistsError(target)
        target.write_bytes((OLD / name).read_bytes())
    clean_ids = Path('/home/dean/mass-spec-dn15-manager/results/dn15/manager/encoder_alias_clean_dev_ids.txt')
    (RESULTS / 'encoder_alias_clean_dev_ids.txt').write_bytes(clean_ids.read_bytes())
    exclusion_paths = [ROOT / 'benchmark/frozen' / name for name in
                       ('exclude_keys.txt', 'exclude_alias_keys.txt', 'alias_keys_t1.json', 'final_slice_t1.txt')]
    record = {**panel, 'inputs': {str(k): v for k, v in pins.items()},
              'baseline_files': {str(OLD / n): file_hash(OLD / n) for n in
                                 ('panel.json', 'generation.csv', 'class3_per_molecule.csv', 'cost_per_molecule.csv', 'ranking_run.json')},
              'decision_sha256': file_hash(RESULTS / 'DECISIONS.md'),
              'safe_input_sha256': file_hash(BUILD / 'generation_inputs.json.gz'),
              'label_file_sha256': file_hash(BUILD / 'evaluation_only.parquet'),
              'exclusion_sha256': {str(p): file_hash(p) for p in exclusion_paths},
              'tier1_query_twins': len(twin_observation_keys(1)),
              'alias_hidden_keys': len(hidden), 'reference_hidden_key_intersections': 0,
              'missing_reference_smiles_occurrences': missing_smiles,
              'training': 'none; no representation training or negative pools',
              'source_weights_for_generation': 'none; on-demand RDKit fingerprints of supplied visible references',
              'source_provenance': 'pinned round10 spectral retrieval under library_mask; per-query radius keys evaluator owned',
              'workers': len(os.sched_getaffinity(0)), 'affinity': sorted(os.sched_getaffinity(0)),
              'rdkit': rdkit_version, 'generator_schema': ['molecule_id', 'condition', 'mass', 'refs'],
              'final_slice_metric_read': False, 'casmi_read': False}
    record['historical_encoder_clean_subset'] = {'path': str(clean_ids), 'sha256': file_hash(clean_ids),
        'reason': 'Historical final30 possible benchmark-alias negatives; inherited baseline exposure remains. No new encoder calls.'}
    write_json(RESULTS / 'panel.json', record)
    print(f'Prepared {len(safe)} jobs, answers in separate evaluator-only file', flush=True)


def worker_init():
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')


def assert_safe(job):
    assert set(job) == {'molecule_id', 'condition', 'mass', 'refs'}
    for ref in job['refs']:
        assert set(ref) == {'key', 'smiles', 'rank', 'sim', 'cos', 'values'}


def control_one(job):
    from predict.class3.channel import Channel
    assert_safe(job)
    mid, cond = job['molecule_id'], job['condition']
    path = BUILD / CONTROL / f'{mid}_{cond}.json.gz'
    if path.exists():
        return mid, cond
    channel = Channel(CFG)
    an = {r['key']: r['values'] for r in job['refs']}
    sm = {r['key']: r['smiles'] for r in job['refs']}
    start = time.monotonic()
    base = channel.candidates(an, sm.get, job['mass'])
    save_gz(path, {'base': [asdict(c) for c in base], 'seconds': time.monotonic() - start})
    return mid, cond


def choose_seeds(job, base):
    """Round-robin donors, then query-mass visible isomers; no oracle formula."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    buckets = {}
    for c in base:
        p = min(c['provenance'], key=lambda p: (p[0], len(p[2]), p[3]))
        buckets.setdefault((p[0], p[1]), []).append(c['smiles'])
    for b in buckets.values():
        b.sort()
    ordered = []
    for i in range(max([len(v) for v in buckets.values()], default=0)):
        for key in sorted(buckets):
            if i < len(buckets[key]):
                ordered.append(buckets[key][i])
    isomers = []
    for r in job['refs']:
        if not r['smiles']:
            continue
        m = Chem.MolFromSmiles(r['smiles'])
        if m is not None and abs(Descriptors.ExactMolWt(m) - job['mass']) <= job['mass'] * 5e-6:
            isomers.append(r['smiles'])
            if len(isomers) == 16:
                break
    # Up to sixteen visible same-mass seeds add isomer search where the edit
    # baseline skips near-zero mass offsets. Their existence is query-visible.
    return list(dict.fromkeys([*isomers, *ordered]))[:SEED_LIMIT]


def search_one(task):
    from benchmark.scorer import key_and_composition
    arm, job = task
    assert_safe(job)
    mid, cond = job['molecule_id'], job['condition']
    path = BUILD / arm / f'{mid}_{cond}.json.gz'
    if path.exists():
        return mid, cond
    start = time.monotonic()
    base = read_gz(BUILD / CONTROL / path.name)['base']
    seeds = choose_seeds(job, base)
    refs = [Reference(**{k: r[k] for k in ('key', 'smiles', 'rank', 'sim', 'cos')}) for r in job['refs']]
    raw, stats = run_search(arm, mid, job['mass'], refs, seeds)
    # The official metric key AND composition govern retained novelty. Preserve
    # the original baseline list/provenance, even where it contains key duplicates.
    base_keys = {key_and_composition(c['smiles']) for c in base}
    seen, valid = set(base_keys), []
    invalid_key = 0
    for row in raw:
        k, composition = key_and_composition(row['smiles'])
        if k is None:
            invalid_key += 1
            continue
        row.update(key=k, composition=composition)
        if (k, composition) not in seen:
            seen.add((k, composition))
            valid.append(row)
    save_gz(path, {'raw': raw, 'extra': valid[:EXTRA_CAP], 'stats': stats,
                   'raw_unique_metric_new': len(valid), 'invalid_key': invalid_key,
                   'seconds': time.monotonic() - start})
    return mid, cond


def execute(arm):
    path = RESULTS / f'{arm}_execution.json'
    if path.exists():
        raise FileExistsError(path)
    pins = {n: file_hash(Path(__file__).parent / n) for n in ('run.py', 'search.py')}
    pinpath = BUILD / arm / 'source.json'
    if pinpath.exists():
        assert json.loads(pinpath.read_text()) == pins
    else:
        write_json(pinpath, pins)
    jobs = read_gz(BUILD / 'generation_inputs.json.gz')
    start = time.monotonic()
    worker = control_one if arm == CONTROL else search_one
    tasks = jobs if arm == CONTROL else [(arm, j) for j in jobs]
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)),
                             mp_context=get_context('spawn'), initializer=worker_init) as pool:
        for i, _ in enumerate(pool.map(worker, tasks, chunksize=1), 1):
            if i % 100 == 0:
                print(f'{arm}: {i}/{len(jobs)}; {time.monotonic()-start:.1f}s', flush=True)
    write_json(path, {'arm': arm, 'jobs': len(jobs), 'seconds': time.monotonic()-start,
                      'processes': len(os.sched_getaffinity(0)), 'source': pins})


def evaluate(arm):
    """First comparative read happens here, after all generation for one arm."""
    from benchmark.scorer import key_and_composition
    from rankers.class3_round10.run import heavy_graph
    path = RESULTS / f'{arm}_paired.csv'
    if path.exists():
        raise FileExistsError(path)
    evals = pd.read_parquet(BUILD / 'evaluation_only.parquet')
    old = pd.read_csv(OLD / 'generation.csv')
    basegen = old[old.arm.eq(CONTROL)].set_index(['molecule_id', 'condition'])
    oldrank = pd.read_csv(OLD / 'class3_per_molecule.csv')
    oldrank = oldrank[oldrank.arm.eq(CONTROL)].set_index(['molecule_id', 'condition'])
    records = []
    for i, j in enumerate(evals.itertuples(index=False)):
        name = f'{j.molecule_id}_{j.condition}.json.gz'
        bc = read_gz(BUILD / CONTROL / name)
        base = bc['base']
        accepted = [key_and_composition(s) for s in j.answer.split(';')]
        ag = {heavy_graph(s) for s in j.answer.split(';')}
        def hit(s):
            return heavy_graph(s) in ag and key_and_composition(s) in accepted
        base_reached = any(hit(c['smiles']) for c in base)
        base_valid = sum(key_and_composition(c['smiles'])[0] is not None for c in base)
        b = basegen.loc[(j.molecule_id, j.condition)]
        assert len(base) == b.n_candidates and base_reached == b.reached, (j.molecule_id, j.condition)
        base_rr = float(oldrank.loc[(j.molecule_id, j.condition)].rr) if j.condition != 'class1' else None
        common = {'molecule_id': j.molecule_id, 'condition': j.condition, 'group': j.group,
                  'original_panel': j.original_panel, 'cost_id': j.cost_id, 'arm': arm,
                  'base_count': len(base), 'base_reached': base_reached, 'base_rr': base_rr}
        common['base_valid_count'] = base_valid
        if arm == CONTROL:
            row = {**common, 'raw_reached': base_reached, 'reached': base_reached,
                   'n_candidates': len(base), 'added': 0, 'seconds': bc['seconds']}
        else:
            out = read_gz(BUILD / arm / name)
            raw_reached = base_reached or any(hit(c['smiles']) for c in out['raw'])
            reached = base_reached or any(hit(c['smiles']) for c in out['extra'])
            row = {**common, 'raw_reached': raw_reached, 'reached': reached,
                   'raw_new_reach': raw_reached and not base_reached,
                   'new_reach': reached and not base_reached, 'baseline_answer_retained': base_reached,
                   'n_candidates': len(base) + len(out['extra']), 'added': len(out['extra']),
                   'n_valid_candidates': base_valid + len(out['extra']),
                   'raw_valid_candidates': base_valid + len(out['raw']) - out['invalid_key'],
                   'raw_count': len(out['raw']), 'raw_unique_metric_new': out['raw_unique_metric_new'],
                   'cap_saturated': len(out['extra']) >= EXTRA_CAP, 'invalid_key': out['invalid_key'],
                   'seconds': out['seconds'], **out['stats']}
        records.append(row)
        heavy_graph.cache_clear()
    pd.DataFrame(records).to_csv(path, index=False)
    print(f'{arm}: control parity verified on {len(records)} jobs; wrote {path}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=('prepare', 'generate', 'evaluate'))
    ap.add_argument('--arm', choices=(CONTROL, *ARMS))
    args = ap.parse_args()
    if args.stage == 'prepare':
        prepare()
    else:
        if args.arm is None:
            ap.error('--arm required')
        (execute if args.stage == 'generate' else evaluate)(args.arm)
