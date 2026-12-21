"""Independently rejudge all newly reachable raw/capped search-arm answers."""
import argparse
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from benchmark.scorer import key_and_composition


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('arm', choices=('posterior_annealing', 'population_crossover', 'disagreement_particles'))
    arm = ap.parse_args().arm
    worker = ROOT.with_name('mass-spec-dn15-search')
    folder = worker/'results/dn15/search'
    table = folder/f'{arm}_paired.csv'
    read = json.loads((folder/f'{arm}_coverage_read.json').read_text())
    assert read['jobs'] == 4901 and read['paired_sha256'] == digest(table)
    with table.open() as f:
        rows = list(csv.DictReader(f))
    jobs_path = ROOT/'build/dn15_recovery/round10/build/c3_followups/jobs.parquet'
    assert digest(jobs_path) == '1a106cb4006c6746203fc698b8a456a105162a5fcfe3a085d2acfc17cd290fc0'
    jobs = {(r.molecule_id, r.condition): r for r in pd.read_parquet(jobs_path).itertuples(index=False)}
    evidence = []
    for row in rows:
        if row['condition'] == 'class1' or row['base_reached'] == 'True' or row['raw_reached'] != 'True':
            continue
        job = jobs[row['molecule_id'], row['condition']]
        accepted = {key_and_composition(s) for s in job.answer.split(';')}
        assert all(k is not None for k, _ in accepted)
        path = worker/'build/dn15_search'/arm/f"{row['molecule_id']}_{row['condition']}.json.gz"
        with gzip.open(path, 'rt') as f:
            data = json.load(f)
        matched = {}
        for stage in ('raw', 'extra'):
            hits = [r for r in data[stage] if (r.get('key'), r.get('composition')) in accepted]
            matched[stage] = bool(hits)
            for hit in hits:
                assert key_and_composition(hit['smiles']) == (hit['key'], hit['composition'])
                molecule = Chem.MolFromSmiles(hit['smiles'])
                assert molecule is not None and len(Chem.GetMolFrags(molecule)) == 1
                assert abs(Descriptors.ExactMolWt(molecule)-hit['mass']) <= 1e-8
                assert abs(hit['mass']-job.mass) <= job.mass*5e-6 + 1e-8
        assert matched['raw'] and matched['extra'] == (row['reached'] == 'True')
        assert len(data['extra']) == int(row['added']) <= 600
        evidence.append({'molecule_id': row['molecule_id'], 'condition': row['condition'], 'group': row['group'],
                         'raw_positive': True, 'capped_positive': matched['extra'],
                         'official_key_composition_and_mass_checked': True,
                         'saved_mass_recomputed_from_smiles': True, 'payload_sha256': digest(path)})
    out = {'utc': datetime.now(timezone.utc).isoformat(), 'arm': arm, 'all_checks_passed': True,
           'raw_positive_jobs_rejudged': len(evidence),
           'capped_positive_jobs_rejudged': sum(r['capped_positive'] for r in evidence),
           'hard_raw_positive_jobs': sum(r['group'] == 'would-be 3' for r in evidence),
           'hard_capped_positive_jobs': sum(r['group'] == 'would-be 3' and r['capped_positive'] for r in evidence),
           'paired_sha256': digest(table), 'coverage_read_sha256': digest(folder/f'{arm}_coverage_read.json'),
           'scope': 'Official identities, composition, mass and cap status of all new positive rows. Search archives store depth/objective but no complete mutation trajectory; input provenance is covered by the separate visibility and source audits.',
           'auditor_sha256': digest(Path(__file__)), 'rows': evidence}
    with (ROOT/f'results/dn15/manager/search_{arm}_coverage_review.json').open('x') as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({k: v for k, v in out.items() if k != 'rows'}))


if __name__ == '__main__':
    main()
