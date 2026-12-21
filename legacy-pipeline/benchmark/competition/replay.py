"""Historical summary import and retained-list DEV rescoring; never raw replay."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from labtools.artifacts import atomic_json, identity
from .contracts import ROOT, SERVING, JUDGE, file_record, metric_identity, seal
from .decisions import freeze_policy, decide
from .judge import enroll_submission, evaluate
from .mixtures import public_change
from .splits import freeze, family_clusters

REGISTRY = 'competition-replay-registry/v1'
REPLAY = 'competition-replay/v1'


def development_ids():
    frozen = ROOT / 'benchmark/frozen/tier1.json'
    final = ROOT / 'benchmark/frozen/final_slice_t1.txt'
    ids = sorted(set(json.loads(frozen.read_text())['molecules']) - set(final.read_text().split()))
    return ids, {'frozen': file_record(frozen), 'final_exclusions': file_record(final), 'population_identity': identity(ids)}


def filtered_submission(path, ids):
    """Filter before validation, canonicalization or scoring. No heldout ranks."""
    from predict.submission import read_submission
    frame = read_submission(path)
    return frame[frame.molecule_id.isin(set(ids))].reset_index(drop=True)


def import_registry(registry, root):
    if registry.get('contract') != REGISTRY or len({e['id'] for e in registry['entries']}) != len(registry['entries']):
        raise ValueError('invalid replay registry')
    imports = []
    for entry in registry['entries']:
        sources = []
        for rel in entry['evidence']:
            path = root / rel
            sources.append({'path': rel, 'status': 'available' if path.is_file() else 'missing',
                            'file': file_record(path) if path.is_file() else None})
        predictions = []
        for role, files in entry.get('ranked_lists', {}).items():
            for condition, rel in files.items():
                path = root / rel
                predictions.append({'role': role, 'condition': condition, 'path': rel, 'status': 'available' if path.is_file() else 'missing',
                                    'file': file_record(path) if path.is_file() else None})
        imports.append({'id': entry['id'], 'selection_reason': entry['selection_reason'], 'evidence': sources,
                        'retained_ranked_lists': predictions, 'executed': 'summary-import-only',
                        'historical_summary_values': {r['path']: json.loads((root / r['path']).read_text()) for r in sources if r['status'] == 'available' and r['path'].endswith('.json')},
                        'comparability': entry['comparability'], 'eligible_for_transfer': False,
                        'limitations': ['seen retrospective design/calibration evidence', 'old metric/masks/populations may differ',
                                        'summary import does not recreate paired raw predictions', 'unknown training lineage and source-shift eligibility']})
    return imports


def run(registry_path, input_root, output, *, intervention=None):
    root, output = Path(input_root), Path(output)
    if output.exists():
        raise ValueError('completed replay evidence cannot be overwritten')
    registry = json.loads(Path(registry_path).read_text())
    imports = import_registry(registry, root)
    output.mkdir(parents=True)
    atomic_json(output / 'imports.json', imports)
    base = {'contract': REPLAY, 'registry': file_record(registry_path), 'imports': imports,
            'status': 'retrospective-calibration; summary imports only',
            'public_tierc': {**public_change(.404, .401), 'source': {'path': 'results/kaggle/README.md', 'file': file_record(root / 'results/kaggle/README.md')},
                             'interpretation': 'strong local projected transfer gain unsupported; -0.003 below 0.03 resolution is not proven harm'}}
    if intervention is None:
        atomic_json(output / 'result.json', base)
        return seal(output, base)
    entries = {e['id']: e for e in registry['entries']}
    if intervention not in entries or not entries[intervention].get('ranked_lists'):
        raise ValueError('intervention has no matched retained ranked-list recipe')
    entry = entries[intervention]
    files = entry['ranked_lists']
    if set(files) != {'candidate', 'baseline'} or set(files['candidate']) != set(files['baseline']):
        raise ValueError('matched condition files required')
    ids, dev_binding = development_ids()
    # Arrow filtering prevents even materializing final answer rows here.
    answer_path = root / 'build/benchmark/tier1_answers.parquet'
    answers = pd.read_parquet(answer_path, filters=[('molecule_id', 'in', ids)])
    if set(answers.molecule_id) != set(ids):
        raise ValueError('answers do not cover the complete frozen development population')
    answers = answers.set_index('molecule_id').loc[ids].reset_index()
    records_path = output / 'development-membership.json'
    records = [{'molecule_id': r.molecule_id, 'smiles': r.smiles, 'molecule_key': r.molecule_key, 'source': r.query_lib, 'partition': 'development'} for r in answers.itertuples()]
    atomic_json(records_path, records)
    atomic_json(output / 'source-history.json', {r['source']: {'status': 'explored'} for r in records})
    split = freeze(records_path, output / 'split.json', source_history=output / 'source-history.json')
    members = {m['molecule_id']: m for m in split['molecules']}
    np_ids = set(json.loads((ROOT / 'suites/competition-natural-products-v1.json').read_text())['molecule_ids'])
    mx_ids = set(json.loads((ROOT / 'suites/competition-multiplex-v1.json').read_text())['molecule_ids'])
    method_records = {role: {'name': entry.get(role, role), 'retained_files': {cond: file_record(root / rel) for cond, rel in role_files.items()},
                             'provenance': 'retained historical ranked lists; raw pipeline not replayed'} for role, role_files in files.items()}
    if intervention == 'no-change':
        method_records['candidate'] = method_records['baseline']
    cases, bindings = [], []
    for condition in sorted(files['candidate']):
        directory = output / condition
        serving, judge = directory / 'serving', directory / 'judge'
        serving.mkdir(parents=True); judge.mkdir()
        view = seal(serving, {'contract': SERVING, 'metric': metric_identity(), 'population_identity': identity(ids), 'split_identity': split['identity'],
                              'provenance': 'retrospective-view-identity-only; no physical serving view', 'condition': condition})
        case_id = f'retrospective:{intervention}:{condition}'
        panel = answers[['molecule_id', 'smiles', 'molecule_key', 'refs']].copy()
        panel['condition'] = condition
        panel['source'] = answers.query_lib
        panel['panel_kind'] = ['natural-product-withheld' if m in np_ids else 'multiplex-diagnostic' if m in mx_ids else 'historical-development' for m in ids]
        for field, source_field in [('population_unit', 'population_unit'), ('family_ids', 'family_ids'), ('family_id', 'family_cluster'), ('source_exposure', 'source_exposure'), ('split_partition', 'partition')]:
            panel[field] = [members[m][source_field] for m in ids]
        panel.to_parquet(judge / 'answers.parquet', index=False)
        atomic_json(judge / 'split.json', split)
        seal(judge, {'contract': JUDGE, 'case_id': case_id, 'metric': metric_identity(), 'population_identity': identity(ids),
                     'view_identity': view['identity'], 'split_identity': split['identity'], 'partitions': ['development'],
                     'panel_kind': 'mixed-historical-development', 'evidence': {'generalization_ready': False,
                     'raw_masks': 'historical; cannot establish equivalence to modern physical lookup removal', 'bounded_scope': False}})
        for role in ('candidate', 'baseline'):
            filtered = filtered_submission(root / files[role][condition], ids)
            csv = directory / (role + '.csv')
            filtered.to_csv(csv, index=False)
            enroll_submission(serving, csv, directory / role, method_records[role])
        cases.append(judge)
        bindings.append({'judge': str(judge.resolve()), 'candidate': str((directory / 'candidate').resolve()), 'baseline': str((directory / 'baseline').resolve()),
                         'evaluation': str((directory / 'evaluation').resolve())})
    spec = json.loads((ROOT / 'suites/competition-decision-v1.json').read_text())
    spec['name'] = 'retrospective-transfer-calibration-v1'
    spec['planned_comparisons'] = list(entries)
    atomic_json(output / 'spec.json', spec)
    policy = freeze_policy(output / 'spec.json', cases, method_records, output / 'policy.json', comparison=intervention,
                           base_revision='historical-revisions-in-registry; current-rescoring-metric-bound', evidence_mode='retrospective-calibration')
    for record in bindings:
        evaluate(record['judge'], record['candidate'], record['baseline'], record['evaluation'], policy=output / 'policy.json')
    atomic_json(output / 'records.json', bindings)
    decision = decide(output / 'policy.json', bindings, output / 'decision')
    base.update(status='retrospective DEV retained-list rescoring completed; not fresh raw replay', intervention=intervention,
                development_membership=dev_binding, development_n=len(ids), answer_source=file_record(answer_path),
                policy_identity=policy['identity'], decision_identity=decision['identity'],
                decision=decision['decision'], development_selection=decision['development_selection'], transfer_decision=decision['transfer_decision'],
                completeness={'matched_ranked_lists': True, 'full_frozen_development_denominator': True,
                              'fresh_raw_pipeline_replay': False, 'modern_physical_masks_verified': False,
                              'training_lineage_complete': False, 'independent_confirmation': False},
                source_counts=answers.query_lib.value_counts().to_dict())
    atomic_json(output / 'result.json', base)
    return seal(output, base)
