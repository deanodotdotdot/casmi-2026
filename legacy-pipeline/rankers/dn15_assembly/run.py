"""Private DN15 assembly generation and evaluator separation. Run with python -I."""
from __future__ import annotations
import argparse
import gzip
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from predict.paths import input_path, file_hash
from predict.class3.generate import Relative
from rankers.dn15_assembly.chemistry import ARMS, SETTINGS, MAX_ATTEMPTS, MAX_RAW, MAX_NEW, assembly, priority

PREVIOUS = Path('/home/dean/mass-spec-c3-round10')
OLD = PREVIOUS / 'results/c3_followups'
BUILD = ROOT / 'build/dn15_assembly'
RESULTS = ROOT / 'results/dn15/assembly'
CFG = {'model': str(PREVIOUS / 'predict/class3/channel_c3.json'), 'slots': [2, 5, 10], 'threshold': .02,
       'gate_library': False, 'relatives': 20, 'max_candidates': 300, 'pairs': True, 'relative_selection': 'mass_feasible'}
W = {}
ALIAS_CLEAN = Path('/home/dean/mass-spec-dn15-manager/results/dn15/manager/encoder_alias_clean_dev_ids.txt')


def write_json(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(document, f, indent=2, default=lambda x: x.item() if hasattr(x, 'item') else str(x), allow_nan=False)
        f.write('\n')


def source_hashes():
    return {p.name: file_hash(p) for p in Path(__file__).parent.glob('*.py')}


def jobs_and_references():
    from benchmark.class3_radius.dump import deep_lists
    jobs = pd.read_parquet(PREVIOUS / 'build/c3_followups/jobs.parquet')
    deep = {'class1': deep_lists(PREVIOUS / 'build/c3_followups/analogues_class1.parquet'),
            'class3': deep_lists(PREVIOUS / 'build/radius/analogues_deep.parquet')}
    return jobs, deep


def prepare():
    from benchmark.conditions import hidden_candidate_keys, library_mask, twin_observation_keys
    if (RESULTS / 'inputs.json').exists():
        raise FileExistsError('input manifest already complete')
    panel = json.loads((OLD / 'panel.json').read_text())
    pins = {PREVIOUS / 'build/c3_followups/jobs.parquet': panel['jobs_sha256'],
            PREVIOUS / 'build/c3_followups/analogues_class1.parquet': panel['class1_deep_sha256'],
            PREVIOUS / 'build/radius/analogues_deep.parquet': panel['class3_deep_sha256'],
            Path(CFG['model']): json.loads((OLD / 'ranking_run.json').read_text())['model_sha256'],
            PREVIOUS / 'build/c3_followups/probabilities.parquet': json.loads((OLD / 'ranking_run.json').read_text())['probabilities_sha256']}
    for path, digest in pins.items():
        assert file_hash(path) == digest, str(path)
    for path, digest in panel['cost_sources'].items():
        assert file_hash(Path(path)) == digest, path
        pins[Path(path)] = digest
    for name in ('panel.json', 'generation.csv', 'class3_per_molecule.csv', 'cost_per_molecule.csv', 'novelty.csv', 'cost_base.csv'):
        path = OLD / name
        pins[path] = file_hash(path)
    for path in (ALIAS_CLEAN, ALIAS_CLEAN.with_name('encoder_alias_audit.json'), PREVIOUS / 'predict/merge_params.json', input_path('build/ranker/checkpoints/final/best.pt'),
                 input_path('build/merge/query_embeddings_t1.npy'), input_path('build/ranker/pool_A.parquet')):
        pins[path] = file_hash(path)
    exclusion_pins = {str(ROOT / 'benchmark/frozen' / n): file_hash(ROOT / 'benchmark/frozen' / n)
                      for n in ('exclude_keys.txt', 'exclude_alias_keys.txt', 'alias_keys_t1.json', 'final_slice_t1.txt')}
    jobs, deep = jobs_and_references()
    final_ids = set((ROOT / 'benchmark/frozen/final_slice_t1.txt').read_text().split())
    assert not set(jobs.molecule_id) & final_ids
    hidden = hidden_candidate_keys(1, 'class3')
    allkeys = set()
    for j in jobs.itertuples(index=False):
        source = deep['class1' if j.condition == 'class1' else 'class3'].get(j.molecule_id, {})
        assert set(j.keys) <= source.keys()
        if j.condition != 'class1':
            assert not set(j.keys) & hidden
        allkeys.update(j.keys)
    # Observation-level mask audit: pinned retrieval was computed through this same mask,
    # which removes query observations AND twins, not just the nominal query ID.
    lib = pd.read_parquet(input_path('build/clean/combined.parquet'), columns=['molecule_key', 'observation_key'])
    masks = {}
    for condition, source in [('class1', deep['class1']), ('class3', deep['class3'])]:
        visible = library_mask(lib.molecule_key, lib.observation_key, 1, condition)
        visible_keys = set(lib.loc[visible, 'molecule_key'])
        requested = {k for an in source.values() for k in an}
        assert requested <= visible_keys
        twins = twin_observation_keys(1)
        assert not set(lib.loc[visible, 'observation_key']) & twins
        masks[condition] = {'visible_rows': int(visible.sum()), 'retrieved_keys': len(requested), 'twins_hidden': len(twins)}
    smiles = pd.read_parquet(input_path('build/ranker/pool_A.parquet'), columns=['molecule_key', 'smiles'])
    smiles = smiles[smiles.molecule_key.isin(allkeys)]
    BUILD.mkdir(parents=True, exist_ok=True)
    smiles.to_parquet(BUILD / 'visible_smiles.parquet', index=False)
    write_json(RESULTS / 'inputs.json', {'created_utc': pd.Timestamp.now(tz='UTC').isoformat(), 'base': '1898952418274ae2645b4098279dc83132a6f771',
        'pins': {str(k): v for k, v in pins.items()}, 'exclusion_pins': exclusion_pins,
        'visible_smiles_sha256': file_hash(BUILD / 'visible_smiles.parquet'), 'jobs': len(jobs),
        'dev_molecules': jobs.molecule_id.nunique(), 'affinity': sorted(os.sched_getaffinity(0)),
        'masks': masks, 'decision_sha256': file_hash(RESULTS / 'DECISIONS.md'),
        'no_training_or_negative_pool': True, 'no_global_fragment_vocabulary': True,
        'radius': 'reused evaluator-owned depth1000 post-filter mask; not a full radius-aware search',
        'doctor': '36 passed; pre-existing champion parameter hash mismatch plus serving revision warning; hashes unchanged'})


def init_generate():
    from rdkit import RDLogger
    from predict.class3.channel import Channel
    RDLogger.DisableLog('rdApp.*')
    W['channel'] = Channel(CFG)


def serialize_candidate(c):
    from benchmark.scorer import key_and_composition
    key, composition = key_and_composition(c.smiles)
    return {'smiles': c.smiles, 'mass': c.mass, 'provenance': c.provenance, 'key': key, 'composition': composition}


def generate_one(task):
    """Worker receives only arm, query mass and visible Relative records, no labels/IDs."""
    arm, mass, rels = task
    from benchmark.scorer import key_and_composition
    channel = W['channel']
    from predict.class3.channel import preorder
    start = time.monotonic()
    eligible = channel.generator.compatible_relatives(mass, rels, 20, True)
    base = preorder(channel.generator.candidates(mass, eligible, True), 300)
    baseline = [serialize_candidate(c) for c in base]
    baseline_seconds = time.monotonic() - start
    raw, stats = assembly(mass, rels, arm)
    # Metric-key deduplication happens before the additional candidate cap.
    seen = {r['key'] for r in baseline if r['key']}
    valid = []
    invalid_key = 0
    for record in sorted(raw, key=priority):
        key, composition = key_and_composition(record['smiles'])
        if not key:
            invalid_key += 1
        elif key not in seen:
            record.update(key=key, composition=composition)
            seen.add(key)
            valid.append(record)
    stats.update(invalid_metric_keys=invalid_key, raw_new=len(valid), added=min(len(valid), MAX_NEW),
                 candidate_budget_saturated=len(valid) > MAX_NEW, baseline_seconds=baseline_seconds)
    channel.generator._parsed.clear()
    channel.generator._products.clear()
    return {'baseline': baseline, 'raw_extra': valid, 'statistics': stats}


def reference_tasks(jobs, deep, smiles, arm):
    """Explicit whitelist; job truth/strata never pass through to the generator."""
    from predict.class3.channel import relatives_of
    for j in jobs.itertuples(index=False):
        source = deep['class1' if j.condition == 'class1' else 'class3'].get(j.molecule_id, {})
        visible = {k: source[k] for k in j.keys}
        yield arm, float(j.mass), relatives_of(visible, smiles.get, len(visible))


def generate(arm):
    dest = RESULTS / arm
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / 'generation_run.json').exists():
        raise FileExistsError('completed generation exists')
    update = Path('/home/dean/mass-spec-dn15-manager/results/dn15/manager/updates/assembly.md')
    update_text = update.read_text()
    print(update_text, flush=True)
    pin = BUILD / arm / 'source.json'
    current = source_hashes()
    if pin.exists():
        assert json.loads(pin.read_text()) == current, 'source changed since checkpoint; preserve run separately'
    else:
        write_json(pin, current)
        write_json(dest / 'launch.json', {'created_utc': pd.Timestamp.now(tz='UTC').isoformat(), 'manager_update': update_text,
                                        'source': current, 'settings': SETTINGS[arm], 'max_attempts': MAX_ATTEMPTS,
                                        'max_raw': MAX_RAW, 'max_new': MAX_NEW})
    jobs, deep = jobs_and_references()
    t = pd.read_parquet(BUILD / 'visible_smiles.parquet')
    smiles = dict(zip(t.molecule_key, t.smiles))
    cache = BUILD / arm / 'jobs'
    cache.mkdir(parents=True, exist_ok=True)
    paths = [cache / f'{j.molecule_id}_{j.condition}.json.gz' for j in jobs.itertuples(index=False)]
    pending = [i for i, path in enumerate(paths) if not path.exists()]
    todo = jobs.iloc[pending]
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)), mp_context=get_context('spawn'), initializer=init_generate) as pool:
        for number, (index, result) in enumerate(zip(pending, pool.map(generate_one, reference_tasks(todo, deep, smiles, arm), chunksize=1)), 1):
            path = paths[index]
            with gzip.open(path.with_suffix('.tmp'), 'wt') as f:
                json.dump(result, f)
            path.with_suffix('.tmp').replace(path)
            if number % 100 == 0:
                print(f'{arm}: {number}/{len(todo)} (+{len(jobs)-len(todo)} cached), {time.monotonic()-start:.1f}s', flush=True)
    write_json(dest / 'generation_run.json', {'jobs': len(jobs), 'new_jobs': len(todo), 'seconds_this_launch': time.monotonic()-start,
                                            'affinity': sorted(os.sched_getaffinity(0)), 'source': current,
                                            'answer_blind_worker_fields': ['arm', 'mass', 'visible_relatives']})


def coverage(arm):
    from benchmark.scorer import key_and_composition
    from benchmark.class3_radius.novelty import distribution
    from rankers.class3_novel30.report import paired
    dest = RESULTS / arm
    if (dest / 'coverage.json').exists():
        raise FileExistsError('completed coverage reading exists')
    jobs = pd.read_parquet(PREVIOUS / 'build/c3_followups/jobs.parquet')
    old = pd.read_csv(OLD / 'generation.csv')
    old = old[old.arm.eq('mass_feasible')].set_index(['molecule_id', 'condition'])
    rows = []
    for j in jobs.itertuples(index=False):
        with gzip.open(BUILD / arm / 'jobs' / f'{j.molecule_id}_{j.condition}.json.gz', 'rt') as f:
            result = json.load(f)
        answer = key_and_composition(j.answer)
        assert answer[0]
        def reached(candidates):
            return any((c['key'], c['composition']) == answer for c in candidates)
        base = result['baseline']
        raw = result['raw_extra']
        capped = raw[:MAX_NEW]
        base_reached = reached(base)
        b = old.loc[(j.molecule_id, j.condition)]
        assert len(base) == b.n_candidates and base_reached == b.reached, (j.molecule_id, j.condition, 'control parity')
        rows.append({'molecule_id': j.molecule_id, 'condition': j.condition, 'group': j.group, 'arm': arm,
                     'original_panel': j.original_panel, 'base_count': len(base), 'base_reached': base_reached,
                     'raw_reached': base_reached or reached(raw), 'reached': base_reached or reached(capped),
                     'raw_extra_reached': reached(raw), 'capped_extra_reached': reached(capped),
                     'n_candidates': len(base) + len(capped), 'raw_candidates': len(base) + len(raw),
                     **result['statistics']})
    d = pd.DataFrame(rows)
    d['raw_reach_delta'] = d.raw_reached.astype(int) - d.base_reached.astype(int)
    d['capped_reach_delta'] = d.reached.astype(int) - d.base_reached.astype(int)
    d.to_csv(dest / 'paired_coverage.csv', index=False)
    novelty = pd.read_csv(OLD / 'novelty.csv')
    report = {'arm': arm, 'control_parity_jobs': len(d), 'conditions': {}, 'ranking_required': bool(d.loc[d.condition.ne('class1'), 'raw_reach_delta'].sum()),
              'adaptive_dev': True, 'radius': 'depth1000 post-filter approximation',
              'bootstrap': {'seed': 20261107, 'replicates': 4000, 'adjustment': 'none; descriptive across 15-arm round'}}
    for cond in ('exact', 'r0.7'):
        report['conditions'][cond] = {}
        for group in ('all', 'would-be A', 'would-be B', 'would-be 3'):
            t = d[d.condition.eq(cond)]
            n = novelty[novelty.condition.eq(cond)]
            if group != 'all':
                t, n = t[t.group.eq(group)], n[n.group.eq(group)]
            report['conditions'][cond][group] = {'n': len(t), 'nn_lib': distribution(n.nn_lib),
                'baseline_reach': int(t.base_reached.sum()), 'raw_reach': int(t.raw_reached.sum()), 'capped_reach': int(t.reached.sum()),
                'raw_paired': paired(t.raw_reach_delta), 'capped_paired': paired(t.capped_reach_delta),
                'retained_baseline_answers': int((t.base_reached & t.reached).sum()),
                'query_coverage': int(t.added.gt(0).sum()), 'query_coverage_share': float(t.added.gt(0).mean()),
                'mean_new': float(t.added.mean()), 'max_new': int(t.added.max()),
                'total_raw_new': int(t.raw_new.sum()), 'total_valid_products': int(t.valid_products.sum()),
                'invalid_products': int(t.invalid_products.sum()), 'invalid_metric_keys': int(t.invalid_metric_keys.sum()),
                'mean_total_candidates': float(t.n_candidates.mean()), 'max_total_candidates': int(t.n_candidates.max()),
                'candidate_saturated_queries': int(t.candidate_budget_saturated.sum()),
                'attempt_saturated_queries': int(t.attempt_budget_saturated.sum()), 'raw_saturated_queries': int(t.raw_budget_saturated.sum()),
                'fragment_saturated_queries': int(t.fragment_budget_saturated.gt(0).sum()),
                'assembly_cpu_seconds': float(t.seconds.sum())}
    write_json(dest / 'coverage.json', report)
    print(json.dumps({c: report['conditions'][c]['all'] for c in report['conditions']}, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'generate', 'coverage'])
    parser.add_argument('--arm', choices=ARMS)
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare()
    else:
        assert args.arm
        globals()[args.stage](args.arm)
