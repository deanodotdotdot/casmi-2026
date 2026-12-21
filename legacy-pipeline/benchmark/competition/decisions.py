"""Predeclared paired decisions. Content binding is not an authenticity signature."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from labtools.artifacts import atomic_json, identity
from .contracts import EVALUATION, JUDGE, PREDICTION, file_record, load, metric_identity, seal
from .mixtures import break_even, project, weights

POLICY = 'competition-decision-policy/v1'
DECISION = 'competition-decision/v1'


def write_document(path, document):
    path = Path(path)
    if path.exists():
        raise ValueError('frozen document already exists')
    doc = dict(document)
    doc['identity'] = identity(doc)
    atomic_json(path, doc)
    return doc


def load_document(path, contract):
    doc = json.loads(Path(path).read_text())
    if doc.get('contract') != contract or identity({k: v for k, v in doc.items() if k != 'identity'}) != doc.get('identity'):
        raise ValueError(f'{contract} content identity mismatch')
    return doc


def validate_spec(spec):
    required = {'version', 'name', 'scope', 'objective', 'transfer_objective', 'groups', 'inference', 'planned_comparisons', 'mixtures', 'transfer_requirements'}
    if set(spec) != required or spec['version'] != 1 or spec['scope'] not in ('development', 'transfer'):
        raise ValueError('invalid versioned decision specification')
    groups = spec['groups']
    if not groups or spec['objective']['group'] not in groups:
        raise ValueError('objective must name a declared group')
    transfer = spec['transfer_objective']
    if transfer.get('group') not in groups or groups[transfer['group']]['selector'] != {'condition': 'class3', 'panel_kind': 'naturally-absent-independent'} or not math.isfinite(transfer.get('minimum_gain', float('nan'))) or transfer['minimum_gain'] <= 0:
        raise ValueError('transfer needs a worthwhile independent-class3 objective')
    gain = spec['objective']['minimum_gain']
    if not isinstance(gain, (int, float)) or not math.isfinite(gain) or gain <= 0:
        raise ValueError('minimum worthwhile gain must be finite and positive')
    for name, group in groups.items():
        if set(group) != {'selector', 'noninferiority_margin', 'required'} or type(group['required']) is not bool:
            raise ValueError('group requires selector, required flag and noninferiority margin')
        if not group['selector'] or set(group['selector']) - {'condition', 'panel_kind', 'regrouping', 'would_be', 'refs'}:
            raise ValueError('unknown or empty group selector')
        if not math.isfinite(group['noninferiority_margin']) or group['noninferiority_margin'] < 0:
            raise ValueError('noninferiority margins must be finite and nonnegative')
    inf = spec['inference']
    if set(inf) != {'samples', 'seed', 'alpha', 'minimum_clusters', 'axes', 'weighting', 'multiplicity'}:
        raise ValueError('incomplete inference declaration')
    if type(inf['samples']) is not int or inf['samples'] < 100 or type(inf['seed']) is not int:
        raise ValueError('invalid bootstrap count or seed')
    if not 0 < inf['alpha'] < 1 or type(inf['minimum_clusters']) is not int or inf['minimum_clusters'] < 2:
        raise ValueError('invalid inference limits')
    if inf['axes'] != ['source', 'family'] or inf['weighting'] != 'equal-molecule-within-group' or inf['multiplicity'] != 'bonferroni-planned-comparisons-groups-axes':
        raise ValueError('unsupported inference protocol')
    plans = spec['planned_comparisons']
    if not plans or len(plans) != len(set(plans)) or not all(isinstance(p, str) and p for p in plans):
        raise ValueError('planned comparisons must be unique and nonempty')
    for w in spec['mixtures'].values():
        if set(weights(w)) - set(groups):
            raise ValueError('mixture names unknown group')
    if spec['transfer_requirements'] != ['paired-clean-lineage', 'raw-serving', 'traces', 'independent-class3', 'confirmation-receipt']:
        raise ValueError('transfer requirements cannot be silently relaxed')


def freeze_policy(spec_path, cases, methods, output, *, comparison, base_revision, evidence_mode='prospective-development'):
    """Freeze after panel construction, before any candidate prediction/score.

    methods maps candidate/baseline to the exact planned serving method records.
    Retained-output imports must declare retrospective-calibration explicitly.
    """
    spec = json.loads(Path(spec_path).read_text())
    validate_spec(spec)
    if comparison not in spec['planned_comparisons'] or not base_revision:
        raise ValueError('unplanned comparison or missing base revision')
    if evidence_mode not in ('prospective-development', 'retrospective-calibration', 'prospective-confirmation'):
        raise ValueError('unknown evidence mode')
    if set(methods) != {'candidate', 'baseline'} or any(not v for v in methods.values()):
        raise ValueError('freeze both method identities')
    bindings = []
    for path in cases:
        case = load(path, JUDGE)
        bindings.append({k: case.get(k) for k in ('case_id', 'identity', 'view_identity', 'population_identity', 'split_identity', 'cohort_identity')})
    if not bindings or len({b['case_id'] for b in bindings}) != len(bindings):
        raise ValueError('unique frozen cases required')
    if len({b['split_identity'] for b in bindings}) != 1:
        raise ValueError('cases must share one frozen split registry')
    return write_document(output, {'contract': POLICY, 'spec': spec, 'spec_file': file_record(spec_path),
                                  'base_revision': base_revision, 'comparison': comparison, 'evidence_mode': evidence_mode,
                                  'metric': metric_identity(), 'cases': bindings, 'methods': methods})


def load_policy(path):
    doc = load_document(path, POLICY)
    validate_spec(doc['spec'])
    if doc['metric'] != metric_identity() or doc['comparison'] not in doc['spec']['planned_comparisons']:
        raise ValueError('policy metric or planned comparison changed')
    return doc


def bind_prediction(policy, case, method, role):
    if role not in ('candidate', 'baseline') or method != policy['methods'][role]:
        raise ValueError('prediction method differs from frozen policy')
    if not any(b['view_identity'] == case['identity'] and b['population_identity'] == case['population_identity'] and b['split_identity'] == case.get('split_identity') for b in policy['cases']):
        raise ValueError('prediction view differs from frozen policy')


def bind_case(policy, case, candidate, baseline):
    expected = next((b for b in policy['cases'] if b['case_id'] == case['case_id']), None)
    if expected != {k: case.get(k) for k in ('case_id', 'identity', 'view_identity', 'population_identity', 'split_identity', 'cohort_identity')}:
        raise ValueError('judge case differs from frozen policy')
    for role, pred in [('candidate', candidate), ('baseline', baseline)]:
        if pred['method'] != policy['methods'][role]:
            raise ValueError('evaluated method differs from frozen policy')
        if policy['evidence_mode'] != 'retrospective-calibration' and pred.get('policy_identity') != policy['identity']:
            raise ValueError('prediction did not bind policy before running')


def dependent_components(frame, axis):
    """Unite shared chemistry first; source/family tokens may span cases."""
    parent = list(range(len(frame)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i, row in enumerate(frame.to_dict('records')):
        tokens = ['molecule:' + str(row['population_unit']), 'id:' + str(row['molecule_id'])]
        values = [row.get('source')] if axis == 'source' else row.get('family_ids')
        if values is None or isinstance(values, str) or not len(values) or any(not isinstance(v, str) or v in ('', 'unknown', 'unverified') for v in values):
            return None
        tokens += [axis + ':' + v for v in values]
        for token in tokens:
            if token in seen:
                parent[root(i)] = root(seen[token])
            else:
                seen[token] = i
    return np.array([root(i) for i in range(len(frame))])


def group_rows(frame, selector):
    keep = np.ones(len(frame), dtype=bool)
    for key, value in selector.items():
        if key not in frame:
            return frame.iloc[0:0]
        keep &= frame[key].eq(value).to_numpy()
    return frame.loc[keep]


def cluster_statistics(frame, policy):
    spec, inf = policy['spec'], policy['spec']['inference']
    # One mean per underlying molecule within each declared estimand. Repeated
    # acquisitions/cases cannot increase that molecule's weight.
    families = dependent_components(frame, 'family')
    sources = dependent_components(frame, 'source')
    work = frame.copy()
    for axis, labels in [('family', families), ('source', sources)]:
        if labels is not None:
            work['_cluster_' + axis] = labels
    comparisons = len(spec['planned_comparisons']) * len(spec['groups']) * len(inf['axes'])
    alpha = inf['alpha'] / comparisons
    rng = np.random.default_rng(inf['seed'])
    out = {}
    for name, definition in spec['groups'].items():
        selected = group_rows(work, definition['selector'])
        if selected.empty:
            out[name] = {'status': 'missing-group', 'n_molecules': 0}
            continue
        molecules = selected.groupby('population_unit', sort=True).delta_rr.mean()
        point = float(molecules.mean())
        result = {'status': 'assessed', 'n_molecules': len(molecules), 'n_observations': len(selected),
                  'difference': point, 'axes': {}, 'weighting': inf['weighting']}
        for axis in inf['axes']:
            col = '_cluster_' + axis
            if col not in selected:
                result['axes'][axis] = {'status': 'unknown-membership'}
                continue
            per = selected.groupby('population_unit', sort=True).agg(delta_rr=('delta_rr', 'mean'), cluster=(col, 'first'))
            aggregate = per.groupby('cluster').delta_rr.agg(['sum', 'count'])
            n = len(aggregate)
            if n < inf['minimum_clusters']:
                result['axes'][axis] = {'status': 'insufficient-clusters', 'clusters': n}
                continue
            # Cluster-size weighting keeps the full-molecule objective. Resample
            # entire clusters, ratio of their summed effects to molecule counts.
            draws = rng.integers(0, n, (inf['samples'], n))
            values = aggregate['sum'].to_numpy()[draws].sum(1) / aggregate['count'].to_numpy()[draws].sum(1)
            ci = [float(x) for x in np.quantile(values, [alpha / 2, 1 - alpha / 2])]
            result['axes'][axis] = {'status': 'assessed', 'clusters': n, 'interval': ci,
                                    'simultaneous_alpha': alpha, 'unit': axis + '-identity-connected-component'}
        out[name] = result
    return out


def numerical_decision(groups, spec):
    reasons, uncertain, rejected = [], False, False
    objective = spec['objective']['group']
    for name, definition in spec['groups'].items():
        if not definition['required'] and name != objective:
            continue
        result = groups[name]
        if result['status'] != 'assessed' or any(a['status'] != 'assessed' for a in result.get('axes', {}).values()):
            uncertain = True
            reasons.append(name + ': missing group or unsupported source/family replication')
            continue
        lower = min(a['interval'][0] for a in result['axes'].values())
        upper = max(a['interval'][1] for a in result['axes'].values())
        threshold = spec['objective']['minimum_gain'] if name == objective else -definition['noninferiority_margin']
        # Equality is allowed for noninferiority; positive worthwhile objective is
        # predeclared separately. Exact no-change fails a positive gain objective.
        if upper < threshold:
            rejected = True
            reasons.append(f'{name}: upper bound below {threshold:g}')
        elif lower < threshold:
            uncertain = True
            reasons.append(f'{name}: interval crosses {threshold:g}')
    return ('reject' if rejected else 'inconclusive' if uncertain else 'promote'), reasons


def lineage_clean(audit):
    return (audit.get('status') == 'component-audit' and bool(audit.get('models')) and
            all(model.get('components') and all(c.get('assessment') in ('not-used', 'no-overlap-in-bound-population')
                and (c.get('assessment') == 'not-used' or c.get('meaning') in ('consumed', 'consumed-for-model-selection'))
                for c in model['components'].values()) for model in audit['models'].values()))


def verify_evaluation(record, policy):
    """Cross-bind originals and recompute ranks; never trust a re-sealed summary."""
    from .judge import read_prediction
    from .metric import rank_submission
    from .lineage import audit_prediction
    ed, jd = Path(record['evaluation']), Path(record['judge'])
    evaluation, judge = load(ed, EVALUATION), load(jd, JUDGE)
    cd, candidate = read_prediction(record['candidate'], judge)
    bd, baseline = read_prediction(record['baseline'], judge)
    bind_case(policy, judge, cd, bd)
    expected = {'judge_identity': judge['identity'], 'candidate_identity': cd['identity'], 'baseline_identity': bd['identity'],
                'policy_identity': policy['identity'], 'case_id': judge['case_id'], 'view_identity': judge['view_identity'],
                'population_identity': judge['population_identity'], 'split_identity': judge.get('split_identity'), 'metric': judge['metric']}
    if any(evaluation.get(k) != v for k, v in expected.items()):
        raise ValueError('evaluation does not bind exact policy/judge/predictions')
    for name, pred in [('candidate', candidate), ('baseline', baseline)]:
        from predict.submission import read_submission
        if not pred.equals(read_submission(ed / (name + '.csv'))):
            raise ValueError('evaluation ranked lists differ from predictions')
    from .confirmation import is_confirmation
    if is_confirmation(jd, judge) and policy['evidence_mode'] != 'prospective-confirmation':
        raise ValueError('confirmation decision cannot use a development policy')
    answers = pd.read_parquet(jd / 'answers.parquet')
    if identity(answers.molecule_id.tolist()) != judge['population_identity']:
        raise ValueError('judge population identity mismatch')
    paired = pd.read_parquet(ed / 'per_molecule.parquet')
    if not paired.case_id.eq(judge['case_id']).all():
        raise ValueError('paired case IDs differ from the bound judge')
    if paired.molecule_id.tolist() != answers.molecule_id.tolist():
        raise ValueError('paired denominator differs from frozen population')
    scored = {}
    for name, pred in [('candidate', candidate), ('baseline', baseline)]:
        ranks = rank_submission(pred, answers, processes=1)
        scored[name] = ranks
        if any(not np.array_equal(paired[f'{c}_{name}'].to_numpy(), ranks[c].to_numpy()) for c in ('rr', 'rank')):
            raise ValueError('forged or contradictory paired ranks')
    if not np.array_equal(paired.delta_rr.to_numpy(), (paired.rr_candidate - paired.rr_baseline).to_numpy()):
        raise ValueError('paired deltas disagree')
    # Source/family metadata is taken from the judge, not the evaluation copy.
    metadata = [c for c in answers if c not in ('molecule_id', 'smiles')]
    paired = paired.drop(columns=[c for c in metadata if c in paired]).merge(answers[['molecule_id', *metadata]], on='molecule_id', validate='one_to_one')
    audits = {name: audit_prediction(record[name], doc, answers, jd / 'split.json') for name, doc in [('candidate', cd), ('baseline', bd)]}
    blockers = []
    for name, doc in [('candidate', cd), ('baseline', bd)]:
        if not lineage_clean(audits[name]):
            blockers.append(name + ': incomplete/unknown/overlapping training lineage')
        if not doc.get('raw_serving_verified'):
            blockers.append(name + ': raw serving unverified')
        from .diagnostics import diagnose
        trace_rows, trace_summary = diagnose(record[name], doc, answers, scored[name], scored['baseline'])
        if not doc.get('trace_identity') or trace_summary['stages']['final25']['available_n'] != len(answers):
            blockers.append(name + ': complete final trace unavailable')
    if not judge.get('split_identity'):
        blockers.append('frozen source/family split unavailable')
    independent = bool(judge.get('cohort_identity') and judge.get('panel_kind') == 'naturally-absent-independent' and 'condition' in answers and answers.condition.eq('class3').all())
    if independent and not record.get('cohort'):
        blockers.append('independent cohort evidence bundle unavailable for audit')
        independent = False
    elif independent:
        from .cohorts import verify_cohort
        cohort = load(record['cohort'], 'competition-cohort/v1')
        enrollment = json.loads((jd / 'enrollment.json').read_text())
        if cohort['identity'] != judge['cohort_identity']:
            raise ValueError('independent cohort differs from judge binding')
        verify_cohort(record['cohort'], enrollment, expected_raw=enrollment['raw_source'])
    if independent and not answers.source_exposure.eq('unseen-declared').all():
        blockers.append('independent source has explored/unknown history')
        independent = False
    return paired, {'evaluation_identity': evaluation['identity'], 'judge_identity': judge['identity'], 'audits': audits,
                    'blockers': blockers, 'independent_class3': independent}


def decide(policy_path, records, output, *, confirmation=None):
    policy = load_policy(policy_path)
    if policy['evidence_mode'] == 'prospective-confirmation':
        if confirmation is None:
            raise ValueError('confirmation decision needs completed read receipt before label access')
        from .confirmation import verify_completed_read
        verify_completed_read(confirmation, policy, records)
    seen, frames, audits = set(), [], []
    for record in records:
        frame, audit = verify_evaluation(record, policy)
        case = frame.case_id.iloc[0]
        if case in seen:
            raise ValueError('duplicate evaluated case')
        seen.add(case); frames.append(frame); audits.append(audit)
    if not frames or seen != {b['case_id'] for b in policy['cases']}:
        raise ValueError('incomplete or unexpected frozen evaluation cases')
    frame = pd.concat(frames, ignore_index=True)
    if not {'population_unit', 'source', 'family_ids'} <= set(frame):
        raise ValueError('paired observations lack frozen dependence metadata')
    if policy['evidence_mode'] != 'prospective-confirmation':
        from .confirmation import record_exploration
        record_exploration(frame)
    groups = cluster_statistics(frame, policy)
    dev, reasons = numerical_decision(groups, policy['spec'])
    blockers = sorted({b for a in audits for b in a['blockers']})
    if not any(a['independent_class3'] for a in audits):
        blockers.append('independent naturally absent class3 cohort unavailable')
    if policy['evidence_mode'] != 'prospective-confirmation':
        blockers.append('development/calibration evidence cannot prove prospective transfer')
    if confirmation is None:
        blockers.append('no bound prospective confirmation read receipt')
    else:
        from .confirmation import verify_completed_read
        verify_completed_read(confirmation, policy, records)
    transfer_numeric, transfer_reasons = numerical_decision(groups, {**policy['spec'], 'objective': policy['spec']['transfer_objective']})
    no_change = policy['methods']['candidate'] == policy['methods']['baseline'] and frame.delta_rr.eq(0).all()
    if no_change:
        dev, transfer_numeric = 'reject', 'reject'
        reasons.append('identical frozen method and zero paired gain; positive worthwhile objective unmet')
    transfer = 'reject' if dev == 'reject' or transfer_numeric == 'reject' else 'inconclusive' if blockers else transfer_numeric
    deltas = {k: v['difference'] for k, v in groups.items() if v['status'] == 'assessed'}
    available = {k: w for k, w in policy['spec']['mixtures'].items() if set(w) <= set(deltas)}
    projections = project(deltas, available)
    result = {'contract': DECISION, 'policy_identity': policy['identity'], 'comparison': policy['comparison'],
              'evidence_mode': policy['evidence_mode'], 'development_selection': dev, 'transfer_decision': transfer,
              'decision': transfer if policy['spec']['scope'] == 'transfer' else dev, 'decision_scope': policy['spec']['scope'],
              'development_reasons': reasons, 'transfer_statistical_reasons': transfer_reasons, 'transfer_blockers': blockers, 'groups': groups, 'audits': audits,
              'assumed_mixture_projections': projections,
              'unavailable_mixtures': sorted(set(policy['spec']['mixtures']) - set(available)),
              'scope': 'paired observed panels; source/family sensitivity does not identify unseen competition mixture',
              'next_requirements': ['enroll authenticated new measured independent chemistry with complete reference-universe absence evidence',
                                    'materialize consumed training and model-selection corpora for both methods',
                                    'freeze one candidate/design before a bound new-cohort label read; retain append-only ledger',
                                    'obtain required guardrails and sufficient independent source/family replication']}
    obj = policy['spec']['objective']['group']
    harm = [deltas[k] for k in deltas if k != obj and policy['spec']['groups'][k]['required']]
    if obj in deltas and harm:
        result['break_even'] = break_even(deltas[obj], min(harm))
        result['break_even']['class12_assumption'] = 'worst observed required guardrail delta'
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / 'result.json', result)
    return seal(output, result)
