"""Actual-population lineage; declarations and eligible universes are not consumed data."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from labtools.artifacts import atomic_json, identity, environment_identity
from .contracts import file_record, source_identity
from .splits import SplitGuard

TRAINING = 'competition-training/v1'
EXPOSURE_KINDS = {'representation_positives': 'paired-spectrum-structure-supervision',
                  'sampled_negatives': 'structure-only-negative', 'reranker_supervision': 'candidate-ranking-labels',
                  'fitted_features': 'label-fitted-feature-supervision', 'pretrained_models': 'upstream-pretraining-corpus',
                  'generator_corpus': 'generator-edit-derivation-or-selection', 'model_selection': 'validation-labels'}


def annotate(receipt):
    for name, component in receipt['components'].items():
        component['exposure_kind'] = EXPOSURE_KINDS.get(name, 'unknown')
    return receipt


COMPONENTS = ('representation_positives', 'sampled_negatives', 'reranker_supervision',
              'fitted_features', 'pretrained_models', 'generator_corpus', 'model_selection')


def population(values, *, meaning='consumed', domain='molecule-key'):
    values = sorted(set(str(v) for v in values))
    return {'status': 'recorded', 'meaning': meaning, 'domain': domain, 'count': len(values),
            'identity': identity(values), 'values': values}


def unknown(reason, domain='unknown'):
    return {'status': 'unknown', 'reason': reason, 'domain': domain}


def base_receipt(inputs, split=None, protocol='legacy'):
    files = {str(Path(p).resolve()): file_record(p) for p in inputs.values() if Path(p).is_file()}
    from .contracts import ROOT
    trainer_files = {str(ROOT / name): file_record(ROOT / name) for name in
                     ('labtools/stages/fit.py', 'labtools/stages/stack_fit.py', 'labtools/stages/common.py',
                      'benchmark/merge_rerank.py', 'rankers/regroup.py', 'ranker/train.py', 'ranker/provenance.py')}
    return {'contract': TRAINING, 'protocol': protocol, 'inputs': files, 'trainer_source': trainer_files,
            'split_identity': split.doc['identity'] if split else None,
            'source': source_identity(), 'runtime': environment_identity(),
            'components': {k: unknown('no actual-population receipt for this component') for k in COMPONENTS},
            'eligibility': {'clean_transfer': 'unknown', 'reason': 'component coverage must be assessed separately'},
            'supported_domain': 'recorded keys only; unregistered metric aliases and upstream corpora remain unknown'}


def stage_guard(inputs, frame, mode='reject'):
    """Optional new clean split. Never silently filter an existing recipe."""
    guard = SplitGuard(inputs['split']) if 'split' in inputs else None
    if mode not in ('reject', 'filter'):
        raise ValueError('split_policy must be reject or filter')
    if guard:
        keep = frame.molecule_id.map(lambda k: guard.partition(k) == 'train')
        if mode == 'reject' and not keep.all():
            raise ValueError('heldout split supervision before fitting')
        frame = frame[keep].reset_index(drop=True)
        if frame.empty:
            raise ValueError('no training rows after split filtering')
        guard.require(frame.molecule_id)
        # Candidate negatives are exposed too. With a clean protocol, unknown
        # candidate identity cannot be assumed absent from heldout chemistry.
        for row in frame.itertuples():
            smiles = getattr(row, 'candidate_smiles', None)
            if guard.partition(row.candidate_key, smiles) != 'train':
                raise ValueError('heldout split candidate exposure before fitting')
    return frame, guard


def stage_receipt(inputs, frame, guard, *, protocol, fitted=(), selection=(), extra_frame=None):
    import pandas as pd
    receipt = base_receipt(inputs, guard, protocol)
    all_rows = pd.concat([frame, extra_frame], ignore_index=True) if extra_frame is not None else frame
    receipt['actual_rows'] = {'count': len(all_rows), 'identity': identity(all_rows[['condition', 'molecule_id', 'candidate_key', 'is_answer']].to_dict('records'))}
    receipt['components']['reranker_supervision'] = population(all_rows.molecule_id, domain='molecule-id')
    receipt['positive_candidate_corpus'] = population(all_rows.loc[all_rows.is_answer, 'candidate_key'], domain='candidate-key')
    receipt['components']['sampled_negatives'] = population(all_rows.loc[~all_rows.is_answer, 'candidate_key'], domain='candidate-key')
    receipt['components']['model_selection'] = population(selection, domain='molecule-id')
    receipt['components']['fitted_features'] = unknown('legacy fitted-feature declarations do not prove actual fitting exposure') if fitted else {'status': 'not-used', 'domain': 'selected feature columns'}
    receipt['components']['representation_positives'] = unknown('upstream representation model requires its own receipt')
    receipt['fold_population_definition'] = 'actual post-filter frame IDs; repeated conditions share a molecule group'
    return receipt


def attach_model(model, receipt):
    """Self-bound JSON model receipt without a circular full-file hash."""
    receipt = annotate(copy.deepcopy(receipt))
    receipt['model_content_identity'] = identity(model)
    receipt['identity'] = identity(receipt)
    model.setdefault('meta', {})['training_lineage'] = receipt
    return model


def verify_model(path):
    model = json.loads(Path(path).read_text())
    receipt = model.get('meta', {}).pop('training_lineage', None)
    if receipt is None:
        return unknown('legacy model has no materialized training receipt')
    payload = {k: v for k, v in receipt.items() if k != 'identity'}
    if receipt.get('contract') != TRAINING or identity(payload) != receipt.get('identity') or identity(model) != receipt['model_content_identity']:
        raise ValueError('model-bound training receipt mismatch')
    return receipt


def write_receipt(path, model_path, receipt):
    record = annotate(copy.deepcopy(receipt))
    record.pop('identity', None)
    record['model'] = file_record(model_path)
    record['identity'] = identity(record)
    atomic_json(path, record)
    return record


def load_receipt(path, model_path=None):
    doc = json.loads(Path(path).read_text())
    if doc.get('contract') != TRAINING or identity({k: v for k, v in doc.items() if k != 'identity'}) != doc.get('identity'):
        raise ValueError('training receipt identity mismatch')
    if model_path is not None and doc.get('model') != file_record(model_path):
        raise ValueError('training receipt belongs to different model bytes')
    for component in doc['components'].values():
        if component.get('status') == 'recorded' and 'values' in component:
            if component.get('identity') != identity(component['values']) or component.get('count') != len(component['values']):
                raise ValueError('training population identity mismatch')
    return doc


def validate_fitted_receipt(path, feature_path, guard, expected_ids=None):
    """Clean fitted-feature inputs bind actual consumed features to a model receipt."""
    doc = load_receipt(path)
    if doc.get('scored_features') != file_record(feature_path):
        raise ValueError('fitted-feature receipt does not bind the consumed feature table')
    component = doc['components']['fitted_features']
    if component.get('status') != 'recorded' or component.get('meaning') != 'consumed':
        raise ValueError('actual fitted-feature supervision is unknown')
    guard.require(component['values'])
    if expected_ids is not None and set(component['values']) != set(expected_ids):
        raise ValueError('actual fitted-feature fold population mismatch')
    if not doc.get('model'):
        raise ValueError('fitted-feature receipt lacks a bound model artifact')
    return doc


def audit_prediction(directory, document, answers, split_path=None):
    """Judge-only component audit; no absence certificate from unresolved key lists."""
    path = Path(directory) / 'lineage.json'
    if not document.get('lineage_identity'):
        return {'status': 'unknown', 'reason': 'no bound prediction lineage'}
    lineage = json.loads(path.read_text())
    if identity(lineage) != document['lineage_identity']:
        raise ValueError('prediction lineage identity mismatch')
    guard = SplitGuard(split_path) if split_path and Path(split_path).exists() else None
    from .splits import metric_keys
    target_keys = {str(r.molecule_id) for r in answers.itertuples()}
    for row in answers.itertuples():
        target_keys.update(metric_keys(row.smiles))
        if getattr(row, 'molecule_key', None):
            target_keys.add(row.molecule_key)
    target_units = {r['population_unit'] for r in guard.rows if r['molecule_id'] in set(answers.molecule_id)} if guard else set()
    results = {}
    for model, receipt in lineage.items():
        if receipt.get('contract') == TRAINING:
            if identity({k: v for k, v in receipt.items() if k != 'identity'}) != receipt.get('identity'):
                raise ValueError('lineage training receipt content identity mismatch')
            for component in receipt.get('components', {}).values():
                if component.get('status') == 'recorded' and 'values' in component and (component.get('identity') != identity(component['values']) or component.get('count') != len(component['values'])):
                    raise ValueError('lineage consumed population identity mismatch')
        components = dict(receipt.get('components', {'asset': receipt}))
        for field in ('positive_candidate_corpus', 'model_selection_candidates'):
            if field in receipt:
                components[field] = receipt[field]
        inspected = {}
        if ('components' in receipt and receipt.get('contract') != TRAINING) or (receipt.get('contract') == TRAINING and set(COMPONENTS) - set(components)):
            inspected['missing_required_components'] = {'assessment': 'unknown', 'status': 'unknown'}
        for name, population_record in components.items():
            state = population_record.get('status', 'unknown')
            entry = {k: population_record[k] for k in ('status', 'domain', 'exposure_kind', 'meaning', 'count', 'reason') if k in population_record}
            if state == 'recorded' and 'values' in population_record:
                values = set(population_record['values'])
                overlap = values & target_keys
                resolved = False
                if guard and receipt.get('split_identity') == guard.doc['identity']:
                    resolved = all(v in guard.lookup for v in values)
                    overlap |= {v for v in values if any(r['population_unit'] in target_units for r in guard.lookup.get(v, ()))}
                entry.update(overlap_keys=sorted(overlap), overlap_n=len(overlap),
                             identity_resolution='bound-split-registry' if resolved else 'unknown-beyond-literal-key-matches',
                             assessment='observed-overlap' if overlap else 'no-overlap-in-bound-population' if resolved else 'unknown')
            elif state == 'not-used':
                entry['assessment'] = 'not-used'
            else:
                entry['assessment'] = 'unknown'
            inspected[name] = entry
        results[model] = {'receipt_identity': receipt.get('identity'), 'split_identity': receipt.get('split_identity'), 'components': inspected}
    return {'status': 'component-audit', 'models': results,
            'scope': 'recorded consumption only; eligible universes and unknown upstream corpora cannot establish training absence'}
