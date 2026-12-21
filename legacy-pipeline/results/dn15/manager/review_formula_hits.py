"""Rejudge every new raw formula-arm positive, including candidate-cap losses."""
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
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from benchmark.scorer import key_and_composition


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('arm', choices=('edge_swap', 'atom_bond_reconstruction', 'formula_beam'))
    arm = ap.parse_args().arm
    worker = ROOT.with_name('mass-spec-dn15-formula')
    folder = worker/'results/dn15/formula'/arm
    table = folder/'paired.csv'
    coverage = json.loads((folder/'coverage.json').read_text())
    assert coverage['jobs'] == 4901 and coverage['paired_sha256'] == sha(table)
    with table.open() as f:
        rows = list(csv.DictReader(f))
    positive = [r for r in rows if r['condition'] != 'class1' and r['base_reached'] == 'False' and r['raw_reached'] == 'True']
    jobs_path = ROOT/'build/dn15_recovery/round10/build/c3_followups/jobs.parquet'
    assert sha(jobs_path) == '1a106cb4006c6746203fc698b8a456a105162a5fcfe3a085d2acfc17cd290fc0'
    jobs = {(r.molecule_id, r.condition): r for r in pd.read_parquet(jobs_path).itertuples(index=False)}
    safe_path = worker/'build/dn15_formula/generation_inputs.json.gz'
    safe = {}
    if positive:
        with gzip.open(safe_path, 'rt') as f:
            safe = {(r['molecule_id'], r['condition']): r for r in json.load(f)}
    RDLogger.DisableLog('rdApp.*')
    evidence = []
    for row in positive:
        index = row['molecule_id'], row['condition']
        job, query = jobs[index], safe[index]
        accepted = {key_and_composition(s) for s in job.answer.split(';')}
        ranks = {key: i+1 for i, key in enumerate(job.keys)}
        eligible = {}
        if arm != 'formula_beam':
            for key, smiles, rank, *_ in query['references']:
                mol = Chem.MolFromSmiles(smiles) if smiles else None
                if mol is None or len(Chem.GetMolFrags(mol)) != 1:
                    continue
                try:
                    Chem.RemoveStereochemistry(mol)
                    Chem.Kekulize(mol, clearAromaticFlags=True)
                except (ValueError, RuntimeError):
                    continue
                if mol.GetNumHeavyAtoms() <= 64 and abs(Descriptors.ExactMolWt(mol)-job.mass) <= job.mass*5e-6:
                    assert rank == ranks[key]
                    eligible[key] = (rank, mol)
                    if len(eligible) == 12:
                        break
        path = worker/'build/dn15_formula'/arm/'candidates'/f'{index[0]}_{index[1]}.json.gz'
        with gzip.open(path, 'rt') as f:
            payload = json.load(f)
        hits = [(i, c) for i, c in enumerate(payload['raw_extra']) if any(c['key'] == k for k, _ in accepted)
                and key_and_composition(c['smiles']) in accepted]
        assert hits
        capped = any(i < 768 for i, _ in hits)
        assert capped == (row['reached'] == 'True')
        for _, candidate in hits:
            mol = Chem.MolFromSmiles(candidate['smiles'])
            assert mol is not None and len(Chem.GetMolFrags(mol)) == 1
            assert abs(Descriptors.ExactMolWt(mol)-candidate['mass']) < 1e-8
            assert abs(candidate['mass']-job.mass) <= job.mass*5e-6 + 1e-8
            if arm == 'formula_beam':
                assert not candidate['provenance']
            else:
                assert candidate['provenance']
                for rank, key, operations, count in candidate['provenance']:
                    expected_rank, parent = eligible[key]
                    assert rank == expected_rank and count > 0 and set(operations) == {arm}
                    assert 1 <= len(operations) <= (2 if arm == 'edge_swap' else 1)
                    assert rdMolDescriptors.CalcMolFormula(mol) == rdMolDescriptors.CalcMolFormula(parent)
                    assert Chem.GetFormalCharge(mol) == Chem.GetFormalCharge(parent)
        evidence.append({'molecule_id': index[0], 'condition': index[1], 'group': row['group'],
                         'raw_positive': True, 'capped_positive': capped, 'official_key_composition_mass_checked': True,
                         'visible_same_formula_parent_checked': arm != 'formula_beam', 'payload_sha256': sha(path)})
    out = {'utc': datetime.now(timezone.utc).isoformat(), 'arm': arm, 'all_checks_passed': True,
           'raw_positive_jobs_rejudged': len(evidence), 'capped_positive_jobs_rejudged': sum(r['capped_positive'] for r in evidence),
           'hard_raw_positive_jobs': sum(r['group'] == 'would-be 3' for r in evidence),
           'hard_capped_positive_jobs': sum(r['group'] == 'would-be 3' and r['capped_positive'] for r in evidence),
           'paired_sha256': sha(table), 'generator_input_sha256': sha(safe_path),
           'auditor_sha256': sha(Path(__file__)), 'rows': evidence}
    with (ROOT/f'results/dn15/manager/formula_{arm}_coverage_review.json').open('x') as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({k: v for k, v in out.items() if k != 'rows'}))


if __name__ == '__main__':
    main()
