"""Explicit legacy rankers.stack recipe: inner round selection and regrouped queries.

This intentionally preserves the legacy fitted-feature protocol: full-table values in
training/refit, source-fold values on outer test rows. It is separate from ``fit``'s
fixed-round, fold-specific training protocol; it must never be silently substituted.
"""
from contextlib import contextmanager
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from .common import KEY, ids, joined, params, table


class FrameTier:
    """The numerical StackTier interface, with no implicit files or output paths."""

    def __init__(self, frame, population, features, oof=None):
        from benchmark.merge_rerank import CONDITIONS
        self.frame = frame
        self.ids = np.array(sorted(population))
        code = {m: i for i, m in enumerate(self.ids)}
        self.mol = np.array([code[m] for m in frame.molecule_id], dtype=np.int64)
        self.cond = frame.condition.to_numpy()
        self.cond_code = np.array([CONDITIONS.index(c) for c in self.cond], dtype=np.int64)
        self.group = self.cond_code * len(self.ids) + self.mol
        self.y = frame.is_answer.to_numpy(bool)
        self.n = len(frame)
        self._features = list(features)
        self._matrix = frame[features].to_numpy(np.float64)
        self._oof = self._matrix if oof is None else oof

    def matrix(self, features):
        return self._matrix[:, [self._features.index(c) for c in features]]

    def matrix_oof(self, features):
        return self._oof[:, [self._features.index(c) for c in features]]

    def weights(self, class2):
        return np.where(self.cond == 'class2', class2, .25)


@contextmanager
def legacy_settings(max_rounds, threads, folds=5):
    """The legacy functions read globals; restore them even on a failed fit."""
    import benchmark.merge_rerank as mr
    old = mr.MAX_ITER, mr.FOLDS, dict(mr.XGB_FIXED)
    try:
        mr.MAX_ITER, mr.FOLDS = max_rounds, folds
        mr.XGB_FIXED = {**mr.XGB_FIXED, 'nthread': threads}
        yield
    finally:
        mr.MAX_ITER, mr.FOLDS, mr.XGB_FIXED = old


def _training_frame(inputs, allowed, forbidden, top, retier=False):
    prefix = 'retier_features_' if retier else 'features_'
    name = 'retier_candidates' if retier else 'candidates'
    frame = joined(inputs, name=name, prefix=prefix)
    # A full tier-2 snapshot can contain molecules outside the leakage-clean subset.
    # Explicit train_ids selects that subset before any arrays or splits are built.
    frame = frame[frame.molecule_id.isin(allowed)].reset_index(drop=True)
    if not len(frame) or set(frame.molecule_id) & forbidden:
        raise ValueError('empty or forbidden training population')
    if not pd.api.types.is_bool_dtype(frame.is_answer) or frame.is_answer.isna().any():
        raise ValueError('training labels must be non-null booleans')
    if (frame.position > top).any():
        raise ValueError('training candidate positions exceed the declared model scope')
    return frame


def _oof_matrix(inputs, frame, features, fitted, retier=False):
    """Verify historical source folds, which need not equal restricted outer folds."""
    from labtools.artifacts import file_hash
    import pyarrow.parquet as pq
    prefix = 'retier_' if retier else ''
    if not fitted:
        return frame[features].to_numpy(np.float64)
    path, provenance_path = inputs[prefix + 'oof_features'], inputs[prefix + 'oof_provenance']
    candidate_path = inputs[prefix + 'candidates']
    digest = file_hash(candidate_path)
    metadata = pq.read_metadata(path).metadata or {}
    if metadata.get(b'lab.candidates_sha256') != digest.encode():
        raise ValueError('OOF features belong to different candidates')
    provenance = json.load(open(provenance_path))
    if (provenance.get('version') != 1 or provenance.get('features_sha256') != file_hash(path)
            or provenance.get('candidates_sha256') != digest):
        raise ValueError('OOF provenance does not bind these artifacts')
    assigned = set()
    forbidden = ids(inputs['exclude_ids'])
    universe = set(json.load(open(inputs['training_universe']))['molecules']) if 'training_universe' in inputs else None
    for fold in provenance['folds']:
        train, score = set(fold['training_molecule_ids']), set(fold['scoring_molecule_ids'])
        if not train or train & score or assigned & score:
            raise ValueError('OOF source folds overlap or train on scored molecules')
        if train & forbidden or score & forbidden or (universe is not None and not (train | score) <= universe):
            raise ValueError('OOF source fold includes forbidden or undeclared training molecules')
        assigned |= score
    if not set(frame.molecule_id) <= assigned:
        raise ValueError('OOF provenance misses scored molecules')
    block = table(path).set_index(KEY)
    index = pd.MultiIndex.from_frame(frame[KEY])
    if not index.isin(block.index).all():
        raise ValueError('OOF features miss training candidate rows')
    matrix = frame[features].to_numpy(np.float64, copy=True)
    for column in fitted:
        matrix[:, features.index(column)] = block[column].reindex(index).to_numpy(float)
    if np.isinf(matrix).any():
        raise ValueError('infinite OOF feature values')
    return matrix


def train(plain, retier, p):
    """Reuse the actual legacy fit/CV functions, preserving row and query ordering."""
    import benchmark.merge_rerank as mr
    from rankers import regroup
    features = p['features']
    setting = p.get('setting', {'max_depth': 4, 'min_child_weight': 10})
    train_tier = regroup.Augmented(plain, retier, p.get('retier_weight_share', .2)) if retier is not None else plain
    plain_validation = p.get('plain_validation', False)
    with legacy_settings(p['max_rounds'], p.get('threads', 4), p.get('folds', 5)):
        if retier is None:
            margins, rounds = mr.cross_validate(plain, features, setting, 2., 'rank:ndcg', test_matrix=plain.matrix_oof(features))
            model, n_best, metric = mr.fit(plain.matrix(features), plain.y.astype(int), plain.weights(2.),
                                           plain.mol, plain.group, setting, 'rank:ndcg', features)
            split_rows = list(GroupKFold(n_splits=mr.FOLDS).split(plain.matrix(features), plain.y, plain.mol))
        else:
            margins, rounds = regroup.cross_validate(train_tier, features, setting, 2., 'rank:ndcg',
                                                     train_tier.matrix_oof(features), plain_validation=plain_validation)
            model, n_best, metric = regroup.fit_rows(train_tier, features, setting, 2., 'rank:ndcg', plain_validation=plain_validation)
            split_rows = regroup.folds(train_tier)
    folds = []
    fold_column = np.full(train_tier.n, -1)
    for k, (tr, te) in enumerate(split_rows):
        fold_column[te] = k
        folds.append({'fold': k, 'rounds': rounds[k],
                      'train_ids': sorted(plain.ids[np.unique(train_tier.mol[tr])].tolist()),
                      'test_ids': sorted(plain.ids[np.unique(train_tier.mol[te])].tolist())})
    inner_tr, inner_va = next(GroupShuffleSplit(n_splits=1, test_size=mr.INNER_VALIDATION, random_state=0).split(
        np.zeros(train_tier.n), train_tier.y, train_tier.mol))
    record = {'protocol': 'rankers.stack legacy grouped round selection', 'parameters': p,
              'rounds': n_best, 'inner_metric': metric, 'folds': folds,
              'training_molecule_ids': plain.ids.tolist(),
              'inner_train_ids': sorted(plain.ids[np.unique(train_tier.mol[inner_tr])].tolist()),
              'inner_validation_ids': sorted(plain.ids[np.unique(train_tier.mol[inner_va])].tolist()),
              'fitted_feature_protocol': 'full training/refit values; source-fold replacements on outer test rows only'}
    return model, margins, fold_column, record, train_tier


def run(request):
    p = params(request, ('features', 'max_rounds', 'top'),
               ('setting', 'threads', 'folds', 'table_tag', 'fitted_features', 'retier_train',
                'retier_weight_share', 'plain_validation', 'scorers', 'split_policy'))
    if type(p['max_rounds']) is not int or p['max_rounds'] < 1 or type(p['top']) is not int or p['top'] < 1:
        raise ValueError('max_rounds and top must be positive integers')
    features = p['features']
    if not features or len(set(features)) != len(features) or set(features) & set(KEY + ['is_answer']):
        raise ValueError('invalid training features')
    fitted = p.get('fitted_features', [])
    if not set(fitted) <= set(features):
        raise ValueError('fitted_features must be selected feature columns')
    if set(p.get('setting', {})) - {'max_depth', 'min_child_weight'}:
        raise ValueError('legacy setting supports max_depth/min_child_weight only')
    retier_variant = p.get('retier_train')
    if retier_variant not in (None, 'keep', 'resample'):
        raise ValueError('retier_train must be keep, resample or null')
    inputs = request['inputs']
    allowed, forbidden = ids(inputs['train_ids']), ids(inputs['exclude_ids'])
    if allowed & forbidden:
        raise ValueError('training selection overlaps excluded molecules')
    frame = _training_frame(inputs, allowed, forbidden, p['top'])
    if np.isinf(frame[features].to_numpy(float)).any():
        raise ValueError('infinite training feature values')
    from benchmark.competition.lineage import stage_guard, stage_receipt, attach_model, write_receipt
    frame, split_guard = stage_guard(inputs, frame, p.get('split_policy', 'reject'))
    if split_guard:
        actual_ids = set(frame.molecule_id)
        units = [r['population_unit'] for r in split_guard.rows if r['molecule_id'] in actual_ids]
        if len(units) != len(set(units)):
            raise ValueError('legacy stack folds cannot split multiple aliases; use grouped fixed-round fit')
    if split_guard and fitted:
        raise ValueError('clean split does not support legacy stack fitted-feature protocol; use fixed-round fit with fold receipts')
    plain = FrameTier(frame, set(frame.molecule_id), features, _oof_matrix(inputs, frame, features, fitted))
    retier = None
    if retier_variant:
        rframe = _training_frame(inputs, allowed, forbidden, p['top'], True)
        if np.isinf(rframe[features].to_numpy(float)).any():
            raise ValueError('infinite regrouped feature values')
        rframe, _ = stage_guard(inputs, rframe, p.get('split_policy', 'reject'))
        if set(rframe.molecule_id) != set(frame.molecule_id):
            raise ValueError('ordinary and regrouped actual populations differ')
        retier = FrameTier(rframe, set(rframe.molecule_id), features, _oof_matrix(inputs, rframe, features, fitted, True))
    fitted_model, margins, fold_column, record, train_tier = train(plain, retier, p)
    from predict.rerank import export_xgb, TreeModel
    meta = {'top': p['top'], 'table_tag': p.get('table_tag'), 'rounds': record['rounds'],
            'setting': p.get('setting', {'max_depth': 4, 'min_child_weight': 10}),
            'objective': 'rank:ndcg', 'weighting': '2:1', 'variant': 'A',
            'trained_on': 'tier 2 (explicit rankers.stack legacy adapter)',
            'retier_train': retier_variant, 'retier_weight_share': p.get('retier_weight_share', .2) if retier else None,
            'max_rounds': p['max_rounds'], 'plain_validation': p.get('plain_validation', False),
            'scorers': p.get('scorers', []), 'stage_training': record}
    model = export_xgb(fitted_model.model, features, meta)
    matrix = train_tier.matrix(features)
    if not np.allclose(TreeModel(model).raw(matrix), fitted_model.raw(matrix), atol=1e-5, rtol=0):
        raise ValueError('exported model differs from fitted booster')
    from labtools.artifacts import atomic_json
    receipt = stage_receipt(inputs, frame, split_guard, protocol=record['protocol'], fitted=fitted,
                            selection=record['training_molecule_ids'], extra_frame=retier.frame if retier else None)
    receipt['model_selection_detail'] = {'inner_train_ids': record['inner_train_ids'], 'inner_validation_ids': record['inner_validation_ids'],
                                         'outer_folds': record['folds'], 'selected_rounds': record['rounds']}
    attach_model(model, receipt)
    atomic_json(request['outputs']['model'], model)
    if 'lineage' in request['outputs']:
        write_receipt(request['outputs']['lineage'], request['outputs']['model'], receipt)
    record['training_lineage_identity'] = model['meta']['training_lineage']['identity']
    out = frame[KEY].assign(table='ordinary')
    if retier is not None:
        out = pd.concat([out, retier.frame[KEY].assign(table=retier_variant)], ignore_index=True)
    out['fold'], out['margin'] = fold_column, margins
    if not np.isfinite(margins).all() or (fold_column < 0).any():
        raise ValueError('incomplete OOF predictions')
    out.to_parquet(request['outputs']['oof'], index=False)
    if 'training' in request['outputs']:
        atomic_json(request['outputs']['training'], record)
