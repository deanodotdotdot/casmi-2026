"""The stage must preserve condition-specific library visibility and row alignment."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from labtools.stages.score import run
from .test_adapters import fixture


def test_library_visibility_uses_explicit_condition_keys(tmp_path, monkeypatch):
    fixture(tmp_path)
    observations = np.array(['hidden', 'visible', 'other'], dtype=object)
    expected = {'class1': [False, True, True], 'class2': [False, True, False]}
    masks = pd.DataFrame({'condition': ['class1', 'class1', 'class2'],
                          'observation_key': ['other', 'visible', 'visible']})
    masks.to_parquet(tmp_path / 'visibility.parquet', index=False)

    def prepare(ctx):
        np.testing.assert_array_equal(ctx.visible, expected[ctx.key])
        np.testing.assert_array_equal(ctx.index, np.flatnonzero(ctx.visible))

    scorer = SimpleNamespace(name='visibility-test', uses_library=True, matrix_inputs=(),
                             columns=('visible_count',), prepare=prepare,
                             score=lambda batch, ctx: {m.molecule_id: np.full((len(m.keys), 1), ctx.visible.sum())
                                                       for m in batch})
    monkeypatch.setattr('predict.scorers.load', lambda name: scorer)
    monkeypatch.setattr('predict.search.Library', lambda path: SimpleNamespace(
        observation_key=observations, index=lambda visible: np.flatnonzero(visible)))
    monkeypatch.setenv('MASS_SPEC_INPUT_ROOT', str(tmp_path))
    work = tmp_path / 'work'; work.mkdir()
    run({'workspace': str(work), 'parameters': {'scorer': 'visibility-test'},
         'inputs': {key: str(tmp_path / name) for key, name in {
             'candidates': 'dev.parquet', 'queries': 'queries.parquet', 'structures': 'structures.parquet',
             'library': 'unused-library.parquet', 'visibility': 'visibility.parquet'}.items()},
         'outputs': {'features': str(work / 'scores.parquet')}})
    scores = pd.read_parquet(work / 'scores.parquet')
    assert scores.loc[scores.condition == 'class1', 'visible_count'].eq(2).all()
    assert scores.loc[scores.condition == 'class2', 'visible_count'].eq(1).all()
