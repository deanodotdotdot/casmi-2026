"""One immutable descriptive report per preregistered arm."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from benchmark.class3_radius.novelty import distribution
from rankers.dn15_search.run import RESULTS, BUILD, OLD, CONTROL, write_json, read_gz
from rankers.dn15_search.search import ARMS, EXTRA_CAP, PROPOSALS
from predict.paths import file_hash


def paired(values):
    v = np.asarray(values, float)
    support, count = np.unique(v, return_counts=True)
    rng = np.random.default_rng(20261107)
    means = rng.multinomial(len(v), count / len(v), 4000) @ support / len(v)
    return {'delta': float(v.mean()), 'ci95': np.quantile(means, [.025, .975]).tolist(),
            'gained': int((v > 1e-12).sum()), 'lost': int((v < -1e-12).sum())}


def numeric(values):
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    return {'n': len(x), 'mean': float(x.mean()), 'sum': float(x.sum()),
            'min': float(x.min()), 'q25': float(np.quantile(x, .25)),
            'median': float(np.median(x)), 'q75': float(np.quantile(x, .75)),
            'q95': float(np.quantile(x, .95)), 'max': float(x.max())} if len(x) else {'n': 0}


def count_fields(frame):
    """Clarify historical row counts without changing the committed paired table."""
    out = frame.copy()
    out['raw_valid_proposal_rows'] = out.raw_count - out.invalid_key
    out['raw_valid_rows_with_baseline_before_dedup'] = out.raw_valid_candidates
    out['raw_retained_union_rows'] = out.base_valid_count + out.raw_unique_metric_new
    assert (out.raw_valid_rows_with_baseline_before_dedup ==
            out.base_valid_count + out.raw_valid_proposal_rows).all()
    assert (out.raw_retained_union_rows >= out.n_valid_candidates).all()
    return out


def report(arm):
    out = RESULTS / f'{arm}_report.json'
    if out.exists():
        raise FileExistsError(out)
    g = count_fields(pd.read_csv(RESULTS / f'{arm}_paired.csv'))
    scores = pd.read_csv(RESULTS / f'{arm}_scored.csv')
    costs = pd.read_csv(RESULTS / f'{arm}_cost.csv')
    nv = pd.read_csv(RESULTS / 'novelty.csv')
    clean = set((RESULTS / 'encoder_alias_clean_dev_ids.txt').read_text().split())
    observed_budgets = sorted(set(g.loc[g.seeds.gt(0), 'attempts'].astype(int)))
    record = {'arm': arm, 'baseline': CONTROL, 'adaptive_dev': True, 'final_slice_metric_read': False,
              'report_source_sha256': file_hash(Path(__file__)),
              'casmi_read': False, 'observed_proposals_per_seeded_job': observed_budgets, 'separate_extra_cap': EXTRA_CAP,
              'bootstrap': {'replicates': 4000, 'seed': 20261107, 'adjustment_for_15_arm_selection': False},
              'radius_limitation': 'depth1000 spectral retrieval post-filter, not exhaustive radius search',
              'ranking': json.loads((RESULTS / f'{arm}_ranking.json').read_text()),
              'generation': json.loads((RESULTS / f'{arm}_execution.json').read_text()),
              'count_definitions': {
                  'raw_count': 'Generated canonical-SMILES archive rows, before metric-key deduplication.',
                  'raw_valid_proposal_rows': 'raw_count minus invalid_key; may overlap baseline or duplicate another metric identity.',
                  'raw_valid_candidates': 'Historical field: baseline valid rows plus valid proposal rows BEFORE overlap/key deduplication.',
                  'raw_valid_rows_with_baseline_before_dedup': 'Explicit alias for historical raw_valid_candidates.',
                  'raw_retained_union_rows': 'base_valid_count plus raw_unique_metric_new; uncapped new metric identities with the original baseline rows retained.',
                  'n_valid_candidates': 'Capped retained baseline-plus-extension rows; legacy baseline duplicates remain as originally supplied.'},
              'provenance_scope': 'Pinned inputs/source/RNG and separate deterministic replay; full parent-by-parent mutation traces were not archived.',
              'class3': {}, 'costs': {}}
    for scope in ('all_dev', 'historical_encoder_alias_clean'):
        record['class3'][scope] = {}
        for cond in ('exact', 'r0.7'):
            record['class3'][scope][cond] = {}
            for group in ('all', 'would-be A', 'would-be B', 'would-be 3'):
                def subset(frame):
                    keep = frame.condition.eq(cond)
                    if group != 'all':
                        keep &= frame.group.eq(group)
                    if scope != 'all_dev':
                        keep &= frame.molecule_id.isin(clean)
                    return frame[keep].sort_values('molecule_id')
                t, s, n = subset(g), subset(scores), subset(nv)
                assert list(t.molecule_id) == list(s.molecule_id) == list(n.molecule_id)
                r = {'n': len(t), 'base_reach': int(t.base_reached.sum()),
                     'raw_reach': int(t.raw_reached.sum()), 'capped_reach': int(t.reached.sum()),
                     'new_raw_reach': int(t.raw_new_reach.sum()), 'new_capped_reach': int(t.new_reach.sum()),
                     'retained_baseline_answers': int((t.base_reached & t.reached).sum()),
                     'raw_reach_delta': paired(t.raw_reached.astype(int)-t.base_reached.astype(int)),
                     'capped_reach_delta': paired(t.reached.astype(int)-t.base_reached.astype(int)),
                     'baseline_mrr': float(s.base_rr.mean()), 'mrr': float(s.rr.mean()),
                     'mrr_delta': paired(s.rr-s.base_rr), 'query_coverage': int(t.n_candidates.gt(0).sum()),
                     'queries_with_new_candidates': int(t.added.gt(0).sum()),
                     'seeded_queries': int(t.seeds.gt(0).sum()), 'cap_saturated_queries': int(t.cap_saturated.sum()),
                     'nn_lib': {'standard_bins': distribution(n.nn_lib), 'distribution': numeric(n.nn_lib)},
                     'depth1000_truncated_below20': int(n.truncated_20.sum()),
                     'metrics': {c: numeric(t[c]) for c in
                                 ('base_count', 'n_candidates', 'n_valid_candidates', 'raw_count', 'raw_valid_candidates',
                                  'raw_valid_proposal_rows', 'raw_valid_rows_with_baseline_before_dedup', 'raw_retained_union_rows',
                                  'raw_unique_metric_new', 'added', 'invalid_key', 'seconds', 'seeds', 'attempts',
                                  'valid_moves', 'accepted_moves', 'max_depth', 'crossover_valid', 'resamples', 'restarts')}}
                record['class3'][scope][cond][group] = r
        record['costs'][scope] = {}
        for group, t in costs.groupby('group'):
            if scope != 'all_dev':
                t = t[t.molecule_id.isin(clean)]
            record['costs'][scope][group] = {'n': len(t), 'baseline_mrr': float(t.base_rr.mean()),
                                           'mrr': float(t.with_rr.mean()), 'delta': paired(t.delta),
                                           'delta_pool': paired(t.delta_pool),
                                           'insertion_share': float(t.inserted.gt(0).mean())}
    supplement = RESULTS / f'{arm}_count_definitions.csv'
    data = g[['molecule_id', 'condition', 'group', 'base_valid_count', 'raw_count', 'invalid_key',
              'raw_valid_candidates', 'raw_valid_proposal_rows', 'raw_valid_rows_with_baseline_before_dedup',
              'raw_unique_metric_new', 'raw_retained_union_rows', 'n_valid_candidates', 'added']].to_csv(index=False)
    if supplement.exists():
        assert supplement.read_text() == data  # Resume without replacing completed evidence.
    else:
        with supplement.open('x') as f:
            f.write(data)
    record['evidence_sha256'] = {n: file_hash(RESULTS / n) for n in
                               (f'{arm}_paired.csv', f'{arm}_scored.csv', f'{arm}_cost.csv', supplement.name,
                                'novelty.csv', 'DECISIONS.md')}
    write_json(out, record)
    lines = [f'# {arm}', '', 'Adaptive DEV evidence. Frozen mass-feasible baseline retained; '
             'missing-feature frozen-tree scoring, with unvalidated calibration on evolutionary structures. '
             'Historical predictions inherit possible alias-negative exposure. No new encoder calls.', '',
             f'Sources: [{arm}_report.json]({arm}_report.json), [{arm}_paired.csv]({arm}_paired.csv), '
             f'[{arm}_scored.csv]({arm}_scored.csv), [{arm}_cost.csv]({arm}_cost.csv), '
             f'[{supplement.name}]({supplement.name}).', '',
             '| Condition | Group | n | New raw / capped reach | Δ MRR [95% interval] | New-candidate queries |',
             '|---|---|---:|---:|---|---:|']
    for cond, groups in record['class3']['all_dev'].items():
        for group, r in groups.items():
            d = r['mrr_delta']
            lines.append(f"| {cond} | {group} | {r['n']} | {r['new_raw_reach']} / {r['new_capped_reach']} | "
                         f"{d['delta']:+.6f} [{d['ci95'][0]:+.6f}, {d['ci95'][1]:+.6f}] | {r['queries_with_new_candidates']} |")
    lines += ['', 'Intervals are descriptive, unadjusted for the 15-arm selection. '
              'The JSON includes the conservative alias-clean subset, full nn_lib distributions, '
              'candidate counts/validity/budget saturation, runtimes, and all cost groups. '
              'Historical raw_valid_candidates counts valid rows before overlap/key deduplication; '
              'raw_retained_union_rows counts original baseline rows plus uncapped unique new metric identities. '
              'The additive count table preserves this distinction without rewriting the paired evidence. '
              'Row-level novelty is in [novelty.csv](novelty.csv). Radius uses the depth1000 '
              'post-filter approximation. No final-slice, CASMI or confirmation metrics. '
              'Full mutation traces were not archived; provenance rests on source/input/RNG pins and separate replay audits. '
              'A public-board difference below .03 does not establish superiority.']
    with (RESULTS / f'{arm}.md').open('x') as f:
        f.write('\n'.join(lines) + '\n')
    print(json.dumps({cond: record['class3']['all_dev'][cond]['all']['mrr_delta'] for cond in ('exact', 'r0.7')}, indent=2))


def identity_job(path):
    """Check key-only equivalence from saved candidates, never answer identities."""
    from benchmark.scorer import key_and_composition
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    base = read_gz(path)['base']
    baseline_keys = {key_and_composition(c['smiles'])[0] for c in base}
    checked = {}
    for arm in ARMS:
        extras = read_gz(BUILD / arm / path.name)['extra']
        keys = [r['key'] for r in extras]
        assert None not in keys
        assert len(keys) == len(set(keys)), (arm, path.name, 'key-only duplicates')
        assert not set(keys) & baseline_keys, (arm, path.name, 'baseline overlap')
        checked[arm] = len(keys)
    return checked


def verify():
    from rankers.dn15_search.provenance import source_lineage
    panel = json.loads((RESULTS / 'panel.json').read_text())
    for path, expected in {**panel['inputs'], **panel['baseline_files'], **panel['exclusion_sha256']}.items():
        assert file_hash(Path(path)) == expected, path
    assert file_hash(RESULTS / 'DECISIONS.md') == panel['decision_sha256']
    assert file_hash(BUILD / 'generation_inputs.json.gz') == panel['safe_input_sha256']
    assert file_hash(BUILD / 'evaluation_only.parquet') == panel['label_file_sha256']
    assert file_hash(RESULTS / 'encoder_alias_clean_dev_ids.txt') == panel['historical_encoder_clean_subset']['sha256']
    records = {}
    for arm in ARMS:
        pins = json.loads((BUILD / arm / 'source.json').read_text())
        assert pins == {n: file_hash(Path(__file__).parent / n) for n in pins}, arm
        g = pd.read_csv(RESULTS / f'{arm}_paired.csv')
        s = pd.read_csv(RESULTS / f'{arm}_scored.csv')
        c = pd.read_csv(RESULTS / f'{arm}_cost.csv')
        result = json.loads((RESULTS / f'{arm}_report.json').read_text())
        for name, expected in result['evidence_sha256'].items():
            assert file_hash(RESULTS / name) == expected, (arm, name)
        supplemental = pd.read_csv(RESULTS / f'{arm}_count_definitions.csv')
        expected_counts = count_fields(g)
        for col in supplemental.columns:
            pd.testing.assert_series_equal(supplemental[col], expected_counts[col], check_names=False)
        assert len(g) == 4901 and len(s) == 4292
        assert not g.duplicated(['molecule_id', 'condition']).any()
        assert (g.loc[g.seeds.gt(0), 'attempts'] == PROPOSALS).all()
        assert (g.loc[g.seeds.eq(0), 'attempts'] == 0).all()
        assert (g.n_candidates == g.base_count + g.added).all()
        assert (g.n_candidates <= 900).all() and (g.added <= 600).all()
        assert not (g.base_reached & ~g.reached).any()
        assert not (g.reached & ~g.raw_reached).any()
        assert g.n_valid_candidates.eq(g.n_candidates).all()
        assert s.loc[~s.reached, 'rr'].eq(0).all()
        assert s.rr.isin((0., .1, .2, .5)).all()
        assert np.allclose(s.loc[s.added.eq(0), 'rr'], s.loc[s.added.eq(0), 'base_rr'])
        assert np.allclose(c.delta, c.with_rr-c.base_rr)
        assert g.max_depth.max() > 1, (arm, 'multi-step mechanism did not activate')
        if arm == 'population_crossover':
            assert g.crossover_valid.sum() > 0
        if arm == 'disagreement_particles':
            assert g.resamples.sum() > 0 and g.restarts.sum() > 0
        records[arm] = {'generation_jobs': len(g), 'class3_rows': len(s), 'cost_rows': len(c),
                        'max_observed_depth': int(g.max_depth.max()),
                        'crossover_valid': int(g.crossover_valid.sum()), 'resamples': int(g.resamples.sum())}
    identity_counts = dict.fromkeys(ARMS, 0)
    lineage = source_lineage(ARMS)
    paths = sorted((BUILD / CONTROL).glob('*.json.gz'))
    assert len(paths) == 4901
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)), mp_context=get_context('spawn')) as pool:
        for i, checked in enumerate(pool.map(identity_job, paths, chunksize=1), 1):
            for arm, n in checked.items():
                identity_counts[arm] += n
            if i % 500 == 0:
                print(f'Key-only equivalence: {i}/{len(paths)}', flush=True)
    write_json(RESULTS / 'source_lineage.json', lineage)
    write_json(RESULTS / 'verification.json', {'passed': True, 'arms': records,
        'control_selection': json.loads((RESULTS / f'{CONTROL}_selection.json').read_text()),
        'immutable_input_hashes_rechecked': True, 'current_generator_matches_every_source_pin': True,
        'evaluator_label_and_alias_screen_hashes_rechecked': True,
        'all_report_evidence_hashes_rechecked': True, 'additive_count_tables_rechecked': True,
        'all_three_mechanisms_activated_on_real_jobs': True,
        'current_scorer_matches_all_ranking_pins_and_immutable_git': True,
        'source_lineage_sha256': file_hash(RESULTS / 'source_lineage.json'),
        'key_only_equivalence_retained_new_counts': identity_counts,
        'key_only_duplicate_new_candidates': 0, 'key_only_overlaps_with_baseline': 0,
        'no_unexecuted_arms': True})
    print(json.dumps(records, indent=2))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=('report', 'verify'))
    ap.add_argument('--arm', choices=ARMS)
    args = ap.parse_args()
    verify() if args.stage == 'verify' else report(args.arm)
