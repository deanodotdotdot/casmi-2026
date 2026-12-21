import json
from pathlib import Path

import pandas as pd
import pytest

from benchmark.competition.contracts import load
from benchmark.competition.serving import predict, validate_method
from test_panels import build


def test_real_raw_adapter_and_full_lists(tmp_path):
    panel = build(tmp_path, 'class1')
    output = tmp_path / 'prediction'
    result = predict(panel / 'serving', output, 'cosine_padded', processes=1)
    assert result['raw_serving_verified']
    assert result['view_identity'] == load(panel / 'serving')['identity']
    frame = pd.read_csv(output / 'submission.csv')
    assert frame.molecule_id.tolist() == ['dev']
    assert frame.smiles.iloc[0]
    timing = json.loads((output / 'timing.json').read_text())
    assert timing['n_spectra'] == 1
    assert (tmp_path / 'prediction.work/producer.log').exists()


def test_unmasked_extra_scorers_refused():
    from predict.methods import MERGE_METHODS
    method = next(iter(MERGE_METHODS))
    with pytest.raises(ValueError, match='not been audited'):
        validate_method(method, {'variants': {method: {'rerank': {'extra': ['unreviewed_lookup']}}}})


def test_ineffective_merge_scope_rejected(tmp_path):
    panel = build(tmp_path)
    with pytest.raises(ValueError, match='requested scope differs'):
        predict(panel / 'serving', tmp_path / 'p', 'merge_tierA', candidate_tiers='AB')


def test_unused_model_rejected_and_model_free_lineage_not_used(tmp_path):
    panel = build(tmp_path, 'class1')
    with pytest.raises(ValueError, match='does not consume'):
        predict(panel / 'serving', tmp_path / 'unused', 'cosine_padded', checkpoint='unneeded.pt')
    predict(panel / 'serving', tmp_path / 'plain', 'cosine_padded', processes=1)
    lineage = json.loads((tmp_path / 'plain/lineage.json').read_text())
    assert all(value['status'] == 'not-used' for value in lineage.values())
