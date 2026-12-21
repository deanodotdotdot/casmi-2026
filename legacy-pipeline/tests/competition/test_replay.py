import json
from pathlib import Path

import pandas as pd
import pytest

from benchmark.competition.replay import development_ids, filtered_submission, import_registry
from benchmark.competition.splits import freeze, metric_keys
from labtools.artifacts import identity


def test_retained_lists_filtered_before_metric_or_format_validation(tmp_path):
    path = tmp_path / 'retained.csv'
    # Heldout malformed list is discarded, never validated/canonicalized/scored.
    path.write_text('molecule_id,smiles\ndev,CCO\nheldout,\n')
    result = filtered_submission(path, ['dev', 'missing'])
    assert result.to_dict('records') == [{'molecule_id': 'dev', 'smiles': 'CCO'}]
    ids, provenance = development_ids()
    final = set((Path(__file__).resolve().parents[2] / 'benchmark/frozen/final_slice_t1.txt').read_text().split())
    assert not final & set(ids)
    assert provenance['population_identity'] == identity(ids)


def test_registry_summary_import_never_claims_full_replay(tmp_path):
    (tmp_path / 'evidence.json').write_text('{"historical_delta":0.2}')
    registry = {'contract': 'competition-replay-registry/v1', 'entries': [{'id': 'library', 'evidence': ['evidence.json', 'missing.json'],
        'selection_reason': 'representative', 'comparability': 'summary only'}]}
    result = import_registry(registry, tmp_path)[0]
    assert result['executed'] == 'summary-import-only'
    assert not result['eligible_for_transfer']
    assert result['evidence'][1]['status'] == 'missing'


def test_linear_population_units_preserve_previous_identity_formula(tmp_path):
    rows = [
        {'molecule_id': 'a', 'smiles': 'CCO', 'source': 's', 'partition': 'development'},
        {'molecule_id': 'alias', 'smiles': 'OCC', 'source': 's', 'partition': 'development'},
        {'molecule_id': 'b', 'smiles': 'c1ccccc1', 'source': 's', 'partition': 'development'},
    ]
    path = tmp_path / 'rows.json'; path.write_text(json.dumps(rows))
    result = freeze(path, tmp_path / 'split.json')
    expected = {'a': 'molecule:' + identity(metric_keys('CCO'))[:24],
                'alias': 'molecule:' + identity(metric_keys('CCO'))[:24],
                'b': 'molecule:' + identity(metric_keys('c1ccccc1'))[:24]}
    assert {r['molecule_id']: r['population_unit'] for r in result['molecules']} == expected
