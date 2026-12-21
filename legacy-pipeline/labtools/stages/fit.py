"""Explicit fixed-recipe grouped training, without development or final-slice reads.

Round count is an experiment parameter, not chosen on dev. Fold-specific features for any
label-fitted columns must cover both training and test rows and name their fitting population.
"""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .common import KEY, ids, joined, params, table


def run(request):
    p = params(request, ('features', 'rounds', 'top'),
               ('setting', 'threads', 'folds', 'class2_weight', 'table_tag', 'fitted_features', 'split_policy'))
    from benchmark.merge_rerank import dmatrix, XGB_FIXED
    from predict.rerank import export_xgb, TreeModel
    import xgboost as xgb
    inputs = request['inputs']
    frame = joined(inputs)
    allowed, forbidden = ids(inputs['train_ids']), ids(inputs['exclude_ids'])
    if allowed & forbidden or not set(frame.molecule_id) <= allowed:
        raise ValueError('training population includes forbidden or undeclared molecules')
    if not pd.api.types.is_bool_dtype(frame.is_answer) or frame.is_answer.isna().any():
        raise ValueError('training labels must be non-null booleans')
    from benchmark.competition.lineage import stage_guard, stage_receipt, attach_model, write_receipt, validate_fitted_receipt
    frame, split_guard = stage_guard(inputs, frame, p.get('split_policy', 'reject'))
    features = p['features']
    if not features or len(set(features)) != len(features) or any(f in KEY + ['is_answer'] for f in features):
        raise ValueError('invalid training feature names')
    if type(p['rounds']) is not int or p['rounds'] < 1:
        raise ValueError('rounds must be a positive integer')
    if type(p['top']) is not int or p['top'] < 1 or (frame.position > p['top']).any():
        raise ValueError('training candidate positions exceed the declared model scope')
    X = frame[features].to_numpy(float)
    if np.isinf(X).any():
        raise ValueError('infinite training features')
    y = frame.is_answer.to_numpy(int)
    qid = pd.factorize(pd.MultiIndex.from_frame(frame[['condition', 'molecule_id']]), sort=True)[0]
    weights = np.where(frame.condition == 'class2', p.get('class2_weight', 2.), .25)
    setting = p.get('setting', {'max_depth': 4, 'min_child_weight': 10})
    if set(setting) - {'max_depth', 'min_child_weight', 'eta', 'subsample', 'colsample_bytree', 'seed'}:
        raise ValueError('unsupported training setting')
    xp = {**XGB_FIXED, **setting, 'nthread': p.get('threads', 4), 'objective': 'rank:ndcg'}
    fitted = set(p.get('fitted_features', []))
    if not fitted <= set(features):
        raise ValueError('fitted_features must be selected feature columns')
    nfolds = p.get('folds', 5)
    if split_guard and fitted:
        validate_fitted_receipt(inputs['refit_lineage'], inputs['refit_features'], split_guard, set(frame.molecule_id))
        # Verify the actual refit feature input, not an arbitrary unattached table.
        if inputs['refit_features'] not in [v for k, v in inputs.items() if k.startswith('features_')]:
            raise ValueError('refit receipt must bind a consumed feature block')
    margins = np.full(len(frame), np.nan)
    fold_column = np.full(len(frame), -1)
    fold_records = []
    groups = frame.molecule_id
    if split_guard:
        group_of = {r['molecule_id']: r['split_group'] for r in split_guard.rows}
        groups = frame.molecule_id.map(group_of)
    splits = list(GroupKFold(n_splits=nfolds).split(X, y, groups))
    # Audit every fitted-feature fold before the first optimizer call.
    if split_guard and fitted:
        for k, (tr, te) in enumerate(splits):
            validate_fitted_receipt(inputs[f'fold_lineage_{k}'], inputs[f'fold_features_{k}'], split_guard, set(frame.iloc[tr].molecule_id))
    for k, (tr, te) in enumerate(splits):
        fold_x = X
        train_ids, test_ids = set(frame.iloc[tr].molecule_id), set(frame.iloc[te].molecule_id)
        if fitted:
            provenance = json.load(open(inputs[f'fold_provenance_{k}']))
            if set(provenance['training_molecule_ids']) != train_ids:
                raise ValueError(f'fold {k} feature fitting population differs from its training molecules')
            if split_guard:
                validate_fitted_receipt(inputs[f'fold_lineage_{k}'], inputs[f'fold_features_{k}'], split_guard, train_ids)
            view = table(inputs[f'fold_features_{k}']).set_index(KEY)
            index = pd.MultiIndex.from_frame(frame[KEY])
            if not index.isin(view.index).all():
                raise ValueError('fold feature table is missing rows')
            fold_x = X.copy()
            for column in fitted:
                fold_x[:, features.index(column)] = view[column].reindex(index).to_numpy(float)
            if np.isinf(fold_x).any():
                raise ValueError('infinite fold features')
        dtrain, _ = dmatrix(fold_x[tr], y[tr], weights[tr], qid[tr], 'rank:ndcg', features)
        booster = xgb.train(xp, dtrain, p['rounds'])
        margins[te] = booster.predict(xgb.DMatrix(fold_x[te], feature_names=features), output_margin=True)
        fold_column[te] = k
        fold_records.append({'fold': k, 'train_ids': sorted(train_ids), 'test_ids': sorted(test_ids)})
    data, _ = dmatrix(X, y, weights, qid, 'rank:ndcg', features)
    booster = xgb.train(xp, data, p['rounds'])
    model = export_xgb(booster, features, {'top': p['top'], 'table_tag': p.get('table_tag'),
                                         'stage_training': {'parameters': p, 'molecule_ids': sorted(set(frame.molecule_id)), 'declared_allowed_ids': sorted(allowed), 'folds': fold_records}})
    original = booster.predict(xgb.DMatrix(X, feature_names=features), output_margin=True)
    if not np.allclose(TreeModel(model).raw(X), original, atol=1e-5, rtol=0):
        raise ValueError('exported model differs from fitted booster')
    from labtools.artifacts import atomic_json
    receipt = stage_receipt(inputs, frame, split_guard, protocol='fixed-round grouped folds', fitted=fitted)
    if split_guard and fitted:
        receipt['components']['fitted_features'] = {'status': 'recorded', 'domain': 'fold/refit model-bound receipts',
            'receipts': [validate_fitted_receipt(inputs[n], inputs['refit_features'] if n == 'refit_lineage' else inputs[n.replace('lineage', 'features')], split_guard)['identity']
                         for n in inputs if n == 'refit_lineage' or n.startswith('fold_lineage_')]}
    attach_model(model, receipt)
    atomic_json(request['outputs']['model'], model)
    if 'lineage' in request['outputs']:
        write_receipt(request['outputs']['lineage'], request['outputs']['model'], receipt)
    out = frame[KEY].copy()
    out['fold'], out['margin'] = fold_column, margins
    out.to_parquet(request['outputs']['oof'], index=False)
