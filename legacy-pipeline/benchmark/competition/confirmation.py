"""Cooperative pre-label freeze/read protocol; no authorization for existing heldouts.

The canonical Git-common-dir ledger is shared across worktrees. Reservations and
failed reads consume membership, including aliases/families/sources. Hash chains
and locked append/fsync prevent ordinary overwrite/retry path resets; a repository
administrator can still tamper with files. This is not a security sandbox.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from datetime import datetime, timezone

from labtools.artifacts import identity, locked
from .contracts import ROOT, JUDGE, PREDICTION, EVALUATION, file_record, load
from .decisions import load_policy, load_document, write_document, bind_case

DESIGN = 'competition-confirmation-design/v1'
RECEIPT = 'competition-confirmation-read/v1'
INVENTORY = 'competition-confirmation-inventory/v1'


def ledger_path():
    from labtools.startup import common_dir
    return common_dir(ROOT) / 'lab/competition-confirmation/ledger.jsonl'


def read_ledger(path):
    if not path.exists():
        return []
    events = [json.loads(line) for line in path.read_text().splitlines()]
    prior = None
    for i, event in enumerate(events):
        if event.get('sequence') != i or event.get('previous') != prior or event.get('identity') != identity({k: v for k, v in event.items() if k != 'identity'}):
            raise ValueError('confirmation ledger chain corrupted')
        prior = event['identity']
    return events


def append(path, events, event):
    row = {**event, 'sequence': len(events), 'previous': events[-1]['identity'] if events else None,
           'time_utc': datetime.now(timezone.utc).isoformat()}
    row['identity'] = identity(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        f.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
        f.flush(); os.fsync(f.fileno())
    return row


def membership_tokens(inventory):
    required = ('sources', 'families', 'population_units', 'metric_keys')
    tokens = set()
    for field in required:
        values = inventory.get(field)
        if not isinstance(values, list) or not values or len(values) != len(set(values)) or not all(isinstance(v, str) and v and v not in ('unknown', 'unverified') for v in values):
            raise ValueError('confirmation needs complete public membership inventory')
        tokens.update(field + ':' + v for v in values)
    return sorted(tokens)


def freeze_design(policy_path, inventory_dir, output):
    policy = load_policy(policy_path)
    if policy['evidence_mode'] != 'prospective-confirmation':
        raise ValueError('confirmation requires a prospectively frozen policy')
    inventory = load(inventory_dir, INVENTORY)
    root = Path(inventory_dir)
    tokens = membership_tokens(inventory)
    if not inventory.get('cohort_id') or not inventory.get('label_files'):
        raise ValueError('confirmation inventory must bind unopened labels')
    history = json.loads((root / 'source_history.json').read_text())
    for source in inventory['sources']:
        entry = history.get(source, {})
        if entry.get('status') != 'unseen-declared' or entry.get('evidence_file') not in inventory['files']:
            raise ValueError('source freshness needs materialized evidence; unknown/explored is ineligible')
    # Maintained repository exposure catalog plus all previous reservations. A
    # new output directory or renamed cohort cannot reset an explored source.
    exposure_path = ROOT / 'suites/competition-exposure-v1.json'
    exposure = json.loads(exposure_path.read_text())
    known = {field + ':' + value for field in ('sources', 'families', 'population_units', 'metric_keys') for value in exposure.get(field, ())}
    if known & set(tokens):
        raise ValueError('previously explored source/family/chemistry cannot become fresh confirmation')
    if set(inventory['label_files']) != {b['case_id'] for b in policy['cases']}:
        raise ValueError('inventory labels must cover the exact planned cases')
    path = ledger_path()
    frozen = {'contract': DESIGN, 'policy_identity': policy['identity'], 'policy': policy,
              'inventory_identity': inventory['identity'], 'inventory': inventory,
              'exposure_catalog': file_record(exposure_path), 'ledger': str(path.resolve()),
              'membership_tokens': tokens, 'candidate_method_identity': identity(policy['methods']['candidate']),
              'scope': 'one candidate; new custodian-provided cohort; labels unopened by evaluating agent'}
    # Reserve at design freeze, before any prediction/read. A failed attempt is
    # retained; explicit later administrative changes are auditable, not silent.
    with locked(path.with_suffix('.lock')):
        events = read_ledger(path)
        reserved = {t for e in events for t in e.get('membership_tokens', ())}
        label_hashes = {v['sha256'] for v in inventory['label_files'].values()}
        used_hashes = {v for e in events for v in e.get('label_hashes', ())}
        if reserved & set(tokens) or label_hashes & used_hashes or any(e.get('cohort_id') == inventory['cohort_id'] for e in events):
            raise ValueError('cohort/source/family/chemistry already reserved or explored')
        doc = write_document(output, frozen)
        append(path, events, {'event': 'reserved', 'design_identity': doc['identity'], 'cohort_id': inventory['cohort_id'],
                              'membership_tokens': tokens, 'label_hashes': sorted(label_hashes)})
    return doc


def read_once(design_path, records, output):
    """Validate pre-label identities, consume read, then invoke ordinary judge."""
    design = load_document(design_path, DESIGN)
    policy = design['policy']
    if identity({k: v for k, v in policy.items() if k != 'identity'}) != design['policy_identity']:
        raise ValueError('confirmation design policy binding changed')
    path = ledger_path()
    if design['ledger'] != str(path.resolve()):
        raise ValueError('confirmation ledger differs from frozen canonical ledger')
    output = Path(output)
    if output.exists():
        raise ValueError('choose a fresh confirmation output')
    cases = []
    for record in records:
        judge = load(record['judge'], JUDGE)
        cd, bd = load(record['candidate'], PREDICTION), load(record['baseline'], PREDICTION)
        bind_case(policy, judge, cd, bd)
        if file_record(Path(record['judge']) / 'answers.parquet') != design['inventory']['label_files'].get(judge['case_id']):
            raise ValueError('labels differ from the unopened design inventory')
        cases.append(judge['case_id'])
    if len(cases) != len(set(cases)) or set(cases) != {b['case_id'] for b in policy['cases']}:
        raise ValueError('confirmation exact case set differs')
    with locked(path.with_suffix('.lock')):
        events = read_ledger(path)
        mine = [e for e in events if e.get('design_identity') == design['identity']]
        if len(mine) != 1 or mine[0]['event'] != 'reserved':
            raise ValueError('sealed read already consumed or reservation absent')
        started = append(path, events, {'event': 'read-started', 'design_identity': design['identity'],
                                       'candidate_method_identity': design['candidate_method_identity'], 'policy_identity': policy['identity']})
    # From here, every failure spends the read. No second output path can retry.
    output.mkdir(parents=True)
    from .judge import evaluate
    from labtools.artifacts import atomic_json
    policy_path = output / 'policy.json'
    atomic_json(policy_path, policy)
    completed = []
    for i, record in enumerate(records):
        target = output / f'evaluation-{i}'
        evaluate(record['judge'], record['candidate'], record['baseline'], target, policy=policy_path,
                 confirmation_context={'design_identity': design['identity'], 'read_started_identity': started['identity']})
        completed.append({**record, 'evaluation': str(target.resolve()), 'evaluation_identity': load(target, EVALUATION)['identity']})
    import pandas as pd
    from .splits import metric_keys, family_of
    observed = {k: set() for k in ('sources', 'families', 'population_units', 'metric_keys')}
    for record in records:
        answers = pd.read_parquet(Path(record['judge']) / 'answers.parquet')
        if not answers.split_partition.eq('confirmation').all() or not answers.source_exposure.eq('unseen-declared').all():
            raise ValueError('opened labels reveal nonconfirmation or previously explored membership')
        observed['sources'].update(answers.source)
        observed['population_units'].update(answers.population_unit)
        for smiles in answers.smiles:
            observed['metric_keys'].update(metric_keys(smiles)); observed['families'].update(family_of(smiles))
    if any(observed[k] != set(design['inventory'][k]) for k in observed):
        raise ValueError('opened chemistry differs from frozen public membership')
    result = {'contract': RECEIPT, 'design_identity': design['identity'], 'policy_identity': policy['identity'],
              'ledger': str(path.resolve()), 'read_started_identity': started['identity'], 'evaluations': completed}
    with locked(path.with_suffix('.lock')):
        event = append(path, read_ledger(path), {'event': 'read-completed', 'design_identity': design['identity'],
                                               'policy_identity': policy['identity'], 'evaluations': [r['evaluation_identity'] for r in completed]})
        result['completion_event_identity'] = event['identity']
        return write_document(output / 'receipt.json', result)


def verify_completed_read(path, policy, records):
    receipt = load_document(path, RECEIPT)
    canonical = ledger_path()
    if receipt['policy_identity'] != policy['identity'] or receipt['ledger'] != str(canonical.resolve()):
        raise ValueError('confirmation receipt belongs to another policy/ledger')
    events = read_ledger(canonical)
    event = next((e for e in events if e['identity'] == receipt['completion_event_identity']), None)
    identities = [load(r['evaluation'], EVALUATION)['identity'] for r in records]
    if not event or event['event'] != 'read-completed' or event['policy_identity'] != policy['identity'] or sorted(event['evaluations']) != sorted(identities):
        raise ValueError('confirmation receipt lacks matching completed ledger read')
    return receipt


def is_confirmation(directory, case):
    if 'partitions' in case:
        return 'confirmation' in case['partitions']
    path = Path(directory) / 'split.json'
    if path.exists():
        from .splits import load_split
        return any(r['partition'] == 'confirmation' for r in load_split(path)['molecules'])
    return False


def authorize_label_read(case, policy, context):
    if not policy or policy['evidence_mode'] != 'prospective-confirmation' or not context:
        raise ValueError('confirmation labels require the reserved read-once protocol')
    path = ledger_path()
    with locked(path.with_suffix('.lock')):
        events = read_ledger(path)
        started = next((e for e in events if e['identity'] == context.get('read_started_identity')), None)
        design = context.get('design_identity')
        if not started or started['event'] != 'read-started' or started.get('design_identity') != design or started.get('policy_identity') != policy['identity']:
            raise ValueError('confirmation read context is not active for this policy')
        if any(e.get('design_identity') == design and (e['event'] == 'read-completed' or e.get('case_id') == case['case_id']) for e in events):
            raise ValueError('confirmation case read already consumed')
        append(path, events, {'event': 'case-opened', 'design_identity': design, 'case_id': case['case_id'],
                              'judge_identity': case['identity'], 'policy_identity': policy['identity']})


def record_exploration(frame):
    """Monotone registry of development reads; future names cannot reset exposure."""
    tokens = set()
    for row in frame.to_dict('records'):
        if row.get('source') in (None, '', 'unknown', 'unverified'):
            continue
        tokens.update(('sources:' + row['source'], 'population_units:' + row['population_unit']))
        tokens.update('families:' + f for f in row['family_ids'])
        if row.get('molecule_key'):
            tokens.add('metric_keys:' + row['molecule_key'])
    if not tokens:
        return
    key = identity(sorted(tokens))
    path = ledger_path()
    with locked(path.with_suffix('.lock')):
        events = read_ledger(path)
        if not any(e.get('exploration_identity') == key for e in events):
            append(path, events, {'event': 'development-explored', 'exploration_identity': key, 'membership_tokens': sorted(tokens)})
