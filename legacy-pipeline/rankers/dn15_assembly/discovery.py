"""Bounded input-only fragment feasibility; no query mass, truth or reach reading."""
from __future__ import annotations
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import pandas as pd
from predict.paths import input_path, file_hash
from predict.class3.generate import Relative
from rankers.dn15_assembly.chemistry import ARMS, plans_for, join
from rankers.dn15_assembly.run import RESULTS, PREVIOUS, write_json


def inspect_one(item):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    key, smiles = item
    expected_mol = Chem.MolFromSmiles(smiles)
    Chem.RemoveStereochemistry(expected_mol)
    expected = Chem.MolToSmiles(expected_mol)
    result = {'key': key}
    for arm in ARMS:
        start = time.monotonic()
        plans, stats = plans_for(Relative(key, smiles, 1), arm)
        for p in plans:
            resultmol = join(p.core, p.sides, tuple(range(len(p.sides))))
            assert resultmol is not None and Chem.MolToSmiles(resultmol) == expected, (arm, key, smiles)
        result[arm] = {'plans': len(plans), 'seconds': time.monotonic()-start, **stats}
    return result


def main():
    jobs = pd.read_parquet(PREVIOUS / 'build/c3_followups/jobs.parquet', columns=['condition', 'keys'])
    allowed = sorted({k for keys in jobs.loc[jobs.condition.eq('exact'), 'keys'] for k in keys})
    sample = allowed[:512]
    t = pd.read_parquet(input_path('build/ranker/pool_A.parquet'), columns=['molecule_key', 'smiles'])
    t = t[t.molecule_key.isin(sample)].sort_values('molecule_key')
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)), mp_context=get_context('spawn')) as pool:
        result = list(pool.map(inspect_one, zip(t.molecule_key, t.smiles), chunksize=4))
    summary = {arm: {'donors_with_plans': sum(r[arm]['plans'] > 0 for r in result),
                     'total_plans': sum(r[arm]['plans'] for r in result),
                     'cpu_seconds': sum(r[arm]['seconds'] for r in result)} for arm in ARMS}
    write_json(RESULTS / 'discovery_feasibility.json', {'utc': pd.Timestamp.now(tz='UTC').isoformat(), 'donors': len(result),
                'sample': 'first512 sorted exact-visible donor keys; no query mass or truth', 'keys': sample,
                'summary': summary, 'roundtrip_all_passed': True, 'wall_seconds': time.monotonic()-start,
                'source_sha256': file_hash(Path(__file__).parent / 'chemistry.py')})
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
