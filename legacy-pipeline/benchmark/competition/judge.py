"""Judge final ranked SMILES on the complete frozen population, never candidate tables."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from labtools.artifacts import atomic_json, identity
from .contracts import EVALUATION, JUDGE, PREDICTION, load, metric_identity, seal


def read_prediction(directory, case):
    doc = load(directory, PREDICTION)
    for field in ('view_identity', 'population_identity', 'metric'):
        if doc[field] != case[field]:
            raise ValueError(f'prediction {field} differs from frozen judge case')
    if doc.get('split_identity') != case.get('split_identity'):
        raise ValueError('prediction split differs from frozen judge')
    from predict.submission import read_submission
    frame = read_submission(Path(directory) / 'submission.csv')
    # A structurally invalid submission remains an error, as in the competition.
    # Missing rows in a nonempty valid submission are scored as zero by the scorer.
    from predict.submission import validate_submission
    validate_submission(frame)
    return doc, frame


def evaluate(judge_dir, candidate_dir, baseline_dir, output, processes=1, bootstrap=2000, seed=0, policy=None, confirmation_context=None):
    from benchmark.scorer import summary
    from .metric import rank_submission
    output = Path(output)
    if output.exists():
        raise ValueError(f'choose a new evaluation output: {output}')
    case = load(judge_dir, JUDGE)
    if case['metric'] != metric_identity():
        raise ValueError('judge metric runtime/source differs from frozen metric')
    cd, candidate = read_prediction(candidate_dir, case)
    bd, baseline = read_prediction(baseline_dir, case)
    policy_doc = None
    if policy:
        from .decisions import load_policy, bind_case
        policy_doc = load_policy(policy)
        bind_case(policy_doc, case, cd, bd)
    elif cd.get('policy_identity') or bd.get('policy_identity'):
        raise ValueError('policy-bound predictions require their frozen policy')
    from .confirmation import authorize_label_read, is_confirmation
    if is_confirmation(judge_dir, case) or (policy_doc and policy_doc['evidence_mode'] == 'prospective-confirmation'):
        authorize_label_read(case, policy_doc, confirmation_context)
    answers = pd.read_parquet(Path(judge_dir) / 'answers.parquet')
    if not is_confirmation(judge_dir, case):
        from .confirmation import record_exploration
        record_exploration(answers)
    population = answers.molecule_id.astype(str).tolist()
    if not population or len(set(population)) != len(population):
        raise ValueError('judge population must be nonempty and unique')
    if identity(population) != case['population_identity']:
        raise ValueError('judge population identity mismatch')
    if bootstrap < 1:
        raise ValueError('positive bootstrap count required')
    output.mkdir(parents=True)
    cp = rank_submission(candidate, answers, processes)
    bp = rank_submission(baseline, answers, processes)
    if cp.molecule_id.tolist() != population or bp.molecule_id.tolist() != population:
        raise ValueError('scorer changed the fixed population')
    paired = cp.merge(bp, on='molecule_id', suffixes=('_candidate', '_baseline'), validate='one_to_one')
    paired['case_id'] = case['case_id']
    if 'population_unit' not in answers:
        paired['population_unit'] = paired.molecule_id
    paired['delta_rr'] = paired.rr_candidate - paired.rr_baseline
    metadata = [c for c in answers if c not in ('smiles', 'molecule_id')]
    paired = paired.merge(answers[['molecule_id', *metadata]], on='molecule_id', validate='one_to_one')
    from .diagnostics import diagnose, clustered_difference
    diagnostic_rows, diagnostics = diagnose(candidate_dir, cd, answers, cp, bp)
    from .lineage import audit_prediction
    lineage_audit = audit_prediction(candidate_dir, cd, answers, Path(judge_dir) / 'split.json')
    baseline_lineage_audit = audit_prediction(baseline_dir, bd, answers, Path(judge_dir) / 'split.json')
    diagnostic_rows.to_parquet(output / 'diagnostics.parquet', index=False)
    result = {'contract': EVALUATION, 'case_id': case['case_id'], 'view_identity': case['view_identity'],
              'population_identity': case['population_identity'], 'metric': case['metric'],
              'policy_identity': policy_doc['identity'] if policy_doc else None,
              'candidate_identity': cd['identity'], 'baseline_identity': bd['identity'],
              'judge_identity': case['identity'], 'split_identity': case.get('split_identity'),
              'lineage_identity': cd.get('lineage_identity'), 'trace_identity': cd.get('trace_identity'), 'diagnostics': diagnostics, 'lineage_audit': lineage_audit, 'baseline_lineage_audit': baseline_lineage_audit,
              'candidate': summary(cp), 'baseline': summary(bp),
              'paired': clustered_difference(paired, bootstrap, seed),
              'family_clustered': clustered_difference(paired, bootstrap, seed, 'family_id') if 'family_id' in paired else {'status': 'unknown'},
              'bootstrap': {'unit': 'population_unit; family sensitivity when defined', 'samples': bootstrap, 'seed': seed},
              'evidence': case['evidence'], 'promotion': 'not-assessed',
              'raw_serving_verified': bool(cd.get('raw_serving_verified') and bd.get('raw_serving_verified')),
              'prediction_provenance': {label: {'status': d.get('provenance_status', 'unknown'),
                                                'method': d.get('method'), 'training_exposure': d.get('training_exposure', 'unknown')}
                                        for label, d in (('candidate', cd), ('baseline', bd))},
              'scope': 'single frozen case; repeated cases must be clustered by population_unit',
              'submitted': {'candidate': int(cp.submitted.sum()), 'baseline': int(bp.submitted.sum())},
              'full_list_equality': bool(candidate.set_index('molecule_id').sort_index().equals(
                  baseline.set_index('molecule_id').sort_index())),
              'rank_equality': bool(cp[['rank', 'rr']].equals(bp[['rank', 'rr']]))}
    paired.to_parquet(output / 'per_molecule.parquet', index=False)
    # Preserve exact lists, including invalid guesses and duplicates, for rank review.
    candidate.to_csv(output / 'candidate.csv', index=False)
    baseline.to_csv(output / 'baseline.csv', index=False)
    atomic_json(output / 'result.json', result)
    seal(output, result)
    return result


def enroll_submission(serving_dir, submission, output, method):
    """Explicit import adapter for other architectures. It does not certify raw-serving provenance."""
    from .contracts import SERVING
    from predict.submission import read_submission, validate_submission
    case = load(serving_dir, SERVING)
    frame = read_submission(submission)
    validate_submission(frame)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    frame.to_csv(output / 'submission.csv', index=False)
    return seal(output, {'contract': PREDICTION, 'view_identity': case['identity'],
                         'population_identity': case['population_identity'], 'metric': case['metric'],
                         'method': method, 'provenance_status': 'external-submission-unverified',
                         'raw_serving_verified': False, 'split_identity': case.get('split_identity'),
                         'trace_identity': None, 'lineage_identity': None})
