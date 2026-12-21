import json

import numpy as np
import pandas as pd
import pytest

from labtools.evaluate import Inputs, score_frame
from labtools.stages.predict import run
from predict.rerank import FEATURES, TreeModel, export_xgb


def test_registered_serving_configuration_preserves_leader_and_dedup(tmp_path):
    import xgboost as xgb
    frame = pd.DataFrame(np.zeros((3, len(FEATURES))), columns=FEATURES)
    frame['ranker_score'] = [0., 1., .5]
    frame['lib_rank'] = [1., 2., 3.]
    frame['lib_mean_cosine'] = [.9, .2, .2]
    frame['position'] = [1, 2, 3]
    frame['molecule_id'] = 'dev'
    frame['condition'] = 'class1'
    frame['candidate_key'] = ['leader', 'second', 'alias']
    frame.to_parquet(tmp_path / 'candidates.parquet', index=False)
    features = list(FEATURES)
    matrix = frame[features].to_numpy()
    booster = xgb.train({'objective': 'binary:logistic', 'max_depth': 1, 'min_child_weight': 0, 'nthread': 1},
                        xgb.DMatrix(matrix, label=[0, 1, 1], feature_names=features), 3)
    model = export_xgb(booster, features, {'top': 100})
    (tmp_path / 'predict').mkdir()
    (tmp_path / 'predict/model.json').write_text(json.dumps(model))
    parameters = {'cutoff': .7, 'variants': {'registered': {'rerank': {'model': 'model.json', 'variant': 'B', 'top': 100}}}}
    (tmp_path / 'predict/merge_params.json').write_text(json.dumps(parameters))
    pd.DataFrame({'candidate_key': frame.candidate_key, 'metric_key': ['same', 'second', 'same']}).to_parquet(tmp_path / 'keys.parquet')
    (tmp_path / 'dev.txt').write_text('dev\nmissing\n')
    (tmp_path / 'exclude.txt').write_text('held\n')
    inputs = {k: str(tmp_path / f) for k, f in {'candidates': 'candidates.parquet', 'model': 'predict/model.json',
              'merge_parameters': 'predict/merge_params.json', 'metric_keys': 'keys.parquet', 'dev_ids': 'dev.txt', 'exclude_ids': 'exclude.txt'}.items()}
    request = dict(inputs=inputs, parameters={'method': 'registered', 'top': 100}, workspace=str(tmp_path),
                   outputs={'predictions': str(tmp_path / 'predictions.parquet')})
    run(request)
    actual = pd.read_parquet(request['outputs']['predictions'])
    frame['_metric_key'] = ['same', 'second', 'same']
    expected = score_frame(frame, {'method': 'registered'}, 'ordinary', Inputs(tmp_path), {'top': 100, 'tag': None},
                           ({'variant': 'B', 'top': 100, 'leader_threshold': .7, '_tag': None}, TreeModel(model)))
    np.testing.assert_array_equal(actual.stage_order, -expected.astype(float))
    assert actual.iloc[0].stage_order == -1  # leader protected despite a lower tree score
    assert actual.iloc[2].stage_order == -np.iinfo(np.int32).max
    request['parameters']['scorer_extra'] = {'unexpected_scope': 1}
    with pytest.raises(ValueError, match='scorer configuration'):
        run(request)
