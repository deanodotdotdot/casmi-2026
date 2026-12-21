"""Verify immutable outputs, provenance, control retention and actual competition labels."""
from __future__ import annotations
import argparse
import gzip
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from predict.paths import file_hash
from rankers.dn15_assembly.run import RESULTS, BUILD, PREVIOUS, MAX_NEW, write_json


def allowed_donors(keys, supplied, count):
    """First N references with supplied SMILES, preserving original ranks."""
    return dict([(key, i + 1) for i, key in enumerate(keys) if key in supplied][:count])


def main(arm):
    from benchmark.scorer import key_and_composition
    from rankers.dn15_assembly.chemistry import SETTINGS
    from rankers.class3.common import shifted
    dest = RESULTS / arm
    if (dest / 'verification.json').exists():
        raise FileExistsError('verification already complete')
    manifest = json.loads((RESULTS / 'inputs.json').read_text())
    for path, digest in {**manifest['pins'], **manifest['exclusion_pins']}.items():
        assert file_hash(Path(path)) == digest, path
    assert file_hash(RESULTS / 'DECISIONS.md') == manifest['decision_sha256']
    assert file_hash(BUILD / 'visible_smiles.parquet') == manifest['visible_smiles_sha256']
    supplied = set(pd.read_parquet(BUILD / 'visible_smiles.parquet', columns=['molecule_key']).molecule_key)
    jobs = pd.read_parquet(PREVIOUS / 'build/c3_followups/jobs.parquet')
    d = pd.read_csv(dest / 'paired_coverage.csv').set_index(['molecule_id', 'condition'])
    assert len(d) == len(jobs) == 4901 and not d.index.duplicated().any()
    assert not (d.base_reached & ~d.reached).any()
    assert d.added.le(MAX_NEW).all() and d.n_candidates.le(1300).all()
    checked, positive, negative, donor_records = 0, 0, 0, 0
    for ix, j in enumerate(jobs.itertuples(index=False)):
        with gzip.open(BUILD / arm / 'jobs' / f'{j.molecule_id}_{j.condition}.json.gz', 'rt') as f:
            content = json.load(f)
        visible = set(j.keys)
        selected = allowed_donors(j.keys, supplied, SETTINGS[arm]['parents'])
        for r in content['raw_extra']:
            for source in r['sources']:
                assert source['recipient'] in visible and source['donor'] in visible
                assert source['recipient'] != source['donor']
                assert selected[source['recipient']] == source['recipient_rank']
                assert selected[source['donor']] == source['donor_rank']
                donor_records += 1
        b = content['baseline']
        extra = content['raw_extra'][:MAX_NEW]
        assert len({r['key'] for r in extra}) == len(extra)
        assert not {r['key'] for r in b} & {r['key'] for r in extra}
        target = key_and_composition(j.answer)
        records = b + content['raw_extra']
        # Independently recompute every positive and deterministic every-50th
        # job's negatives using the exact metric+composition pair.
        for r in records:
            label = (r['key'], r['composition']) == target
            if label or ix % 50 == 0:
                actual = key_and_composition(r['smiles'])
                assert actual == (r['key'], r['composition'])
                positive += int(label)
                negative += int(not label)
        checked += 1
    scoring = (dest / 'scores.json').exists()
    if scoring:
        scores = pd.read_csv(dest / 'paired_scores.csv')
        costs = pd.read_csv(dest / 'paired_costs.csv')
        assert len(scores) == 4292 and scores.rr.isin([0., .1, .2, .5]).all()
        assert scores.loc[~scores.reached, 'rr'].eq(0.).all()
        assert np.allclose(scores.rr - scores.base_rr, scores.delta, atol=1e-14)
        assert len(costs.molecule_id.unique()) == 609
        assert np.array_equal([shifted(r.base_rank, r.inserted, (2, 5, 10)) for r in costs.itertuples(index=False)], costs.with_rank)
        assert np.allclose(costs.with_rr-costs.base_rr, costs.delta, atol=1e-14)
        p = pd.read_parquet(BUILD / arm / 'probabilities.parquet')
        assert np.isfinite(p.p).all() and p.p.between(0, 1).all()
        assert not p.duplicated(['molecule_id', 'condition', 'smiles']).any()
    else:
        assert not json.loads((dest / 'coverage.json').read_text())['ranking_required']
    write_json(dest / 'verification.json', {'all_checks_passed': True, 'jobs': checked, 'donor_records': donor_records,
        'positive_candidates_rejudged': positive, 'negative_candidates_rejudged': negative, 'scoring_measured': scoring,
        'final_or_casmi_metric_read': False, 'hashes': {str(p.relative_to(RESULTS)): file_hash(p) for p in dest.glob('*.csv')}})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', required=True, choices=('single_cut', 'brics_linker', 'scaffold_graft'))
    main(parser.parse_args().arm)
