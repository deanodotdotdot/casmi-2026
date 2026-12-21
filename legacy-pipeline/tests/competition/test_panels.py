import json

import numpy as np
import pandas as pd
import pytest

from benchmark.competition.contracts import load, file_record
from benchmark.competition.panels import build_panel, metric, permitted_pool


def fixtures(tmp_path, condition='class3'):
    raw = pd.DataFrame({'normalized_smiles': ['CCO'], 'adduct': ['[M+H]+'], 'precursor_mz': [47.0491],
                        'ms2_mzs': [[15.0, 25.0, 31.0]], 'ms2_normalized_intensities': [[1.0, 0.5, 0.3]],
                        'ionization_mode': ['positive'], 'instrument_type': ['QTOF'], 'collision_energy_ev': [20.0]})
    raw.to_parquet(tmp_path / 'raw.parquet')
    from clean.peaks import clean_peaks
    clean = clean_peaks(raw.ms2_mzs[0], raw.ms2_normalized_intensities[0], raw.precursor_mz[0])
    lib = pd.concat([raw] * 3, ignore_index=True)
    lib['normalized_smiles'] = ['CCO', 'OCC', 'CCCO']
    lib['molecule_key'] = ['target', 'alias', 'relative']
    lib['observation_key'] = ['original', 'copy', 'analogue']
    lib['ingest_lib'] = 'public'
    lib['ms2_mzs'] = [clean[0], clean[0] + 0.00001, np.array([16., 26., 32.])]
    lib['ms2_normalized_intensities'] = [clean[1], clean[1], clean[1]]
    lib.to_parquet(tmp_path / 'library.parquet')
    pool = pd.DataFrame({'molecule_key': ['target', 'alias', 'relative', 'side_alias'],
                         'smiles': ['CCO', 'OCC', 'CCCO', 'C(C)O'], 'tier': ['A', 'A', 'A', 'C'],
                         'exact_mass': [46.04186, 46.04186, 60.05751, 46.04186],
                         'cid': [1, 2, 3, -1], 'in_library': [True] * 4, 'in_coconut': [False] * 4,
                         'pmid_count': [0] * 4, 'patent_count': [0] * 4, 'n_taxa': [0] * 4})
    pool.iloc[:3].to_parquet(tmp_path / 'pool.parquet')
    pool.iloc[3:].to_parquet(tmp_path / 'side.parquet')
    (tmp_path / 'aliases.json').write_text(json.dumps({'dev': ['alias', 'recorded-unloaded-alias'], 'target': ['key-map-alias']}))
    (tmp_path / 'excluded.txt').write_text('forbidden\n')
    enrollment = {'format': 1, 'panel_id': 'fixture-v1', 'panel_kind': 'natural-product-withheld', 'condition': condition,
                  'raw_source': file_record(tmp_path / 'raw.parquet'), 'evidence': {'pretrained_exposure': 'unknown'},
                  'molecules': [{'molecule_id': 'dev', 'smiles': 'CCO', 'molecule_key': 'target', 'raw_rows': [0],
                                 'observation_keys': ['original'], 'split': 'development'}]}
    (tmp_path / 'enrollment.json').write_text(json.dumps(enrollment))
    return enrollment


def build(tmp_path, condition='class3'):
    fixtures(tmp_path, condition)
    build_panel(*(tmp_path / n for n in ('enrollment.json', 'raw.parquet', 'library.parquet', 'pool.parquet',
                                        'aliases.json', 'excluded.txt', 'panel')), side_pools=[tmp_path / 'side.parquet'])
    return tmp_path / 'panel'


def test_exact_alias_and_side_lookup_hiding_preserves_analogue(tmp_path):
    panel = build(tmp_path)
    pool = pd.read_parquet(panel / 'serving/pool.parquet')
    assert pool.molecule_key.tolist() == ['relative']
    lib = pd.read_parquet(panel / 'serving/library.parquet')
    assert lib.molecule_key.tolist() == ['relative']
    from predict.scorers.analogue import Structures
    assert set(Structures(panel / 'serving/analogue_structures.parquet').row) == {'relative'}
    public = load(panel / 'serving')
    assert public['generated_answers_allowed']
    assert not {'condition', 'smiles', 'aliases', 'labels', 'evidence'} & public.keys()
    assert not {'normalized_smiles', 'molecule_key', 'source_id'} & set(pd.read_parquet(panel / 'serving/queries.parquet'))
    assert load(panel / 'judge')['evidence']['pretrained_exposure'] == 'unknown'
    mask = json.loads((panel / 'judge/lookup_mask.json').read_text())
    assert {'alias', 'recorded-unloaded-alias', 'key-map-alias'} <= set(mask['alias_keys'])
    # Correct products are allowed even though exact structures cannot be looked up.
    from benchmark.competition.judge import enroll_submission, evaluate
    pd.DataFrame({'molecule_id': ['dev'], 'smiles': ['CCO']}).to_csv(tmp_path / 'generated.csv', index=False)
    enroll_submission(panel / 'serving', tmp_path / 'generated.csv', tmp_path / 'generated', 'independent-generator')
    r = evaluate(panel / 'judge', tmp_path / 'generated', tmp_path / 'generated', tmp_path / 'e', bootstrap=10)
    assert r['candidate']['mrr'] == 1


def test_class1_query_twins_removed(tmp_path):
    panel = build(tmp_path, 'class1')
    assert pd.read_parquet(panel / 'serving/library.parquet').molecule_key.tolist() == ['relative']
    assert 'target' in set(pd.read_parquet(panel / 'serving/pool.parquet').molecule_key)


def test_class2_library_only_membership_removed_or_retiered(tmp_path):
    panel = build(tmp_path, 'class2')
    pool = pd.read_parquet(panel / 'serving/pool.parquet').set_index('molecule_key')
    assert pool.loc['target', 'tier'] == pool.loc['alias', 'tier'] == 'B'
    assert not pool.loc['target', 'in_library']
    assert pool.loc['relative', 'tier'] == 'A'
    assert 'side_alias' not in pool.index


def test_final_ids_rejected_before_raw_read(tmp_path):
    e = fixtures(tmp_path)
    e['molecules'][0]['molecule_id'] = 'forbidden'
    (tmp_path / 'enrollment.json').write_text(json.dumps(e))
    (tmp_path / 'raw.parquet').unlink()
    with pytest.raises(ValueError, match='excluded'):
        build_panel(*(tmp_path / n for n in ('enrollment.json', 'raw.parquet', 'library.parquet', 'pool.parquet',
                                            'aliases.json', 'excluded.txt', 'panel')))


def test_raw_source_change_and_unverified_absence_rejected(tmp_path):
    e = fixtures(tmp_path)
    e['panel_kind'] = 'naturally-absent-independent'
    (tmp_path / 'enrollment.json').write_text(json.dumps(e))
    with pytest.raises(ValueError, match='unavailable'):
        build_panel(*(tmp_path / n for n in ('enrollment.json', 'raw.parquet', 'library.parquet', 'pool.parquet',
                                            'aliases.json', 'excluded.txt', 'panel')))
    e['panel_kind'] = 'natural-product-withheld'
    e['raw_source']['sha256'] = '0' * 64
    (tmp_path / 'enrollment.json').write_text(json.dumps(e))
    with pytest.raises(ValueError, match='raw source differs'):
        build_panel(*(tmp_path / n for n in ('enrollment.json', 'raw.parquet', 'library.parquet', 'pool.parquet',
                                            'aliases.json', 'excluded.txt', 'panel')))
