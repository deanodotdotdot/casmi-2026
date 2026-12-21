"""Judge-only answer join for truth-free inference traces. All queries stay in denominators."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .metric import key_and_composition
from predict.trace import TRACE

STAGES = ('library_retrieval', 'retrieval_before_limit', 'retrieval_after_limit', 'ranking_candidates',
          'generation_search', 'generated_before_limit', 'generated_after_limit', 'selected', 'inserted', 'pre_insertion', 'final25')


def match_rank(smiles, accepted):
    pairs = [key_and_composition(s) for s in accepted.split(';')]
    keys, comps = {k for k, _ in pairs if k}, {c for _, c in pairs if c}
    for rank, value in enumerate(smiles, 1):
        k, c = key_and_composition(value) if isinstance(value, str) else (None, None)
        if k in keys and c in comps:
            return rank
    return 0


def read_trace(directory, document, population):
    if not document.get('trace_identity'):
        return {}
    from labtools.artifacts import identity
    from .contracts import file_record
    path = Path(directory) / 'trace.jsonl'
    if identity(file_record(path)) != document['trace_identity']:
        raise ValueError('trace content identity differs from prediction')
    by = {}
    for line in path.read_text().splitlines():
        event = json.loads(line)
        if event.get('contract') != TRACE or event['molecule_id'] not in population or event['stage'] not in STAGES:
            raise ValueError('trace contract, stage or population mismatch')
        if event['status'] not in ('available', 'unknown', 'not-run'):
            raise ValueError('invalid trace availability')
        if event['status'] == 'available' and (not isinstance(event['smiles'], list) or event['count'] != len(event['smiles'])):
            raise ValueError('trace count differs from materialized candidates')
        by.setdefault((event['molecule_id'], event['stage']), []).append(event)
    return by


def diagnose(directory, document, answers, scored, baseline_scored):
    population = answers.molecule_id.astype(str).tolist()
    trace = read_trace(directory, document, set(population))
    submissions = {}
    if trace:
        from predict.submission import read_submission, validate_submission
        submissions = validate_submission(read_submission(Path(directory) / 'submission.csv'))
    scores, baselines = scored.set_index('molecule_id'), baseline_scored.set_index('molecule_id')
    rows = []
    for answer in answers.itertuples():
        mid = answer.molecule_id
        row = {'molecule_id': mid, 'population_unit': getattr(answer, 'population_unit', mid),
               'family_id': getattr(answer, 'family_id', 'unknown'), 'condition': getattr(answer, 'condition', 'unknown'),
               'rr': float(scores.loc[mid, 'rr'])}
        for stage in STAGES:
            events = trace.get((mid, stage), [])
            known = events and all(e['status'] == 'available' for e in events)
            status = 'available' if known else 'not-run' if events and all(e['status'] == 'not-run' for e in events) else 'unknown'
            strings = [s for e in events for s in (e.get('smiles') or [])]
            rank = match_rank(strings, answer.smiles) if known else None
            row.update({stage + '_status': status, stage + '_count': len(strings) if known else None,
                        stage + '_covered': bool(rank) if known else False if status == 'not-run' else None})
            if stage == 'final25' and known:
                if len(events) != 1 or strings != submissions.get(str(mid), []) or rank != int(scores.loc[mid, 'rank']):
                    raise ValueError('trace final25 differs from submitted ranking')
            if stage == 'pre_insertion':
                row['pre_insertion_rr'] = 1 / rank if rank else 0.0 if known else None
        pre = [row[s + '_covered'] for s in ('library_retrieval', 'retrieval_before_limit', 'generated_before_limit')]
        post = [row[s + '_covered'] for s in ('ranking_candidates', 'generated_after_limit')]
        # A missing instrumented channel is unknown, never a zero-coverage claim.
        row['coverage_before_limits'] = True if any(v is True for v in pre) else False if all(v is False for v in pre) else None
        row['coverage_after_limits'] = True if any(v is True for v in post) else False if all(v is False for v in post) else None
        if row['rr'] > 0:
            failure = 'success'
        elif any(row[s + '_covered'] is True for s in ('pre_insertion', 'selected', 'inserted')):
            failure = 'insertion-or-final25-loss'
        elif row['coverage_after_limits'] is True:
            failure = 'ranking-or-selection-loss'
        elif row['coverage_before_limits'] is True:
            failure = 'candidate-limit-loss'
        elif row['coverage_before_limits'] is False:
            failure = 'retrieval-generation-miss-at-observed-boundaries'
        else:
            failure = 'unknown-upstream-coverage'
        row['failure_stage'] = failure
        row['baseline_rr'] = float(baselines.loc[mid, 'rr'])
        row['baseline_delta_rr'] = row['rr'] - row['baseline_rr']
        controlled = row['condition'] in ('class1', 'class2')
        row['baseline_relative_harm'] = row['baseline_delta_rr'] < 0 if controlled else None
        row['insertion_delta_rr'] = row['rr'] - row['pre_insertion_rr'] if controlled and row['pre_insertion_rr'] is not None else None
        row['insertion_harm'] = row['insertion_delta_rr'] < 0 if row['insertion_delta_rr'] is not None else None
        rows.append(row)
    frame = pd.DataFrame(rows)
    coverage = {}
    for name in ('coverage_before_limits', 'coverage_after_limits'):
        available = [r for r in rows if r[name] is not None]
        covered = [r for r in available if r[name]]
        coverage[name] = {'available_n': len(available), 'unknown_n': len(rows) - len(available), 'covered_n': len(covered),
                          'coverage_on_available': len(covered) / len(available) if available else None,
                          'conditional_mrr_if_covered': sum(r['rr'] for r in covered) / len(covered) if covered else None}
    timing = json.loads((Path(directory) / 'timing.json').read_text()) if (Path(directory) / 'timing.json').exists() else None
    summary = {'population_n': len(rows), 'unconditional_mrr': sum(r['rr'] for r in rows) / len(rows), 'coverage': coverage,
               'failure_counts': frame.failure_stage.value_counts().to_dict(),
               'stages': {s: {'available_n': sum(r[s + '_status'] == 'available' for r in rows),
                              'unknown_n': sum(r[s + '_status'] == 'unknown' for r in rows),
                              'not_run_n': sum(r[s + '_status'] == 'not-run' for r in rows),
                              'candidates': sum(r[s + '_count'] or 0 for r in rows)} for s in STAGES},
               'class12_harm': {'baseline_relative_n': sum(r['baseline_relative_harm'] is True for r in rows),
                                'insertion_harm_n': sum(r['insertion_harm'] is True for r in rows),
                                'insertion_available_n': sum(r['insertion_harm'] is not None for r in rows)},
               'cost': {'status': 'available' if timing else 'unknown', 'timing': timing},
               'oracle': {'status': 'not-run', 'included_in_predictions': False},
               'interpretation': 'coverage is at observed boundaries; unknown upstream caps do not establish exhaustive generation'}
    return frame, summary


def clustered_difference(paired, samples, seed, unit='population_unit'):
    """Resample dependent observations together, retaining the full row denominator."""
    import numpy as np
    groups = [g.delta_rr.to_numpy(float) for _, g in paired.groupby(unit, sort=True)]
    sums, sizes = np.array([g.sum() for g in groups]), np.array([len(g) for g in groups])
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(samples):
        selected = rng.integers(0, len(groups), len(groups))
        boots.append(sums[selected].sum() / sizes[selected].sum())
    return {'n': len(paired), 'clusters': len(groups), 'cluster_unit': unit, 'difference': float(paired.delta_rr.mean()),
            'ci95': np.percentile(boots, [2.5, 97.5]).tolist(), 'share_positive': float(np.mean(np.array(boots) > 0))}
