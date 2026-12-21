"""Evaluator-only rejudging of every new-positive saved candidate identity."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from multiprocessing import get_context
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd
from rankers.dn15_search.run import BUILD, RESULTS, read_gz, write_json, worker_init
from rankers.dn15_search.search import ARMS
from predict.paths import file_hash


def rejudge(candidate, accepted, mass):
    from benchmark.scorer import key_and_composition
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    actual = key_and_composition(candidate['smiles'])
    assert actual == (candidate['key'], candidate['composition']), 'saved identity differs from SMILES'
    assert actual in accepted and actual[0] is not None, 'not an official-metric answer'
    mol = Chem.MolFromSmiles(candidate['smiles'])
    assert mol is not None and len(Chem.GetMolFrags(mol)) == 1
    error = abs(Descriptors.ExactMolWt(mol) - mass) / mass * 1e6
    assert error <= 5, ('mass error', error)
    return {'key': actual[0], 'composition': actual[1], 'mass_error_ppm': error}


def one(task):
    from benchmark.scorer import key_and_composition, clear_key_cache
    arm, row = task
    accepted = {key_and_composition(s) for s in row['answer'].split(';')}
    doc = read_gz(BUILD / arm / f"{row['molecule_id']}_{row['condition']}.json.gz")
    result = {k: row[k] for k in ('molecule_id', 'condition', 'group')}
    for field, expected in (('raw', row['raw_new_reach']), ('extra', row['new_reach'])):
        matches = [c for c in doc[field] if (c.get('key'), c.get('composition')) in accepted]
        assert bool(matches) == bool(expected), (field, result)
        result[field] = [rejudge(c, accepted, row['mass']) for c in matches]
    clear_key_cache()
    return result


def main(arm):
    output = RESULTS / f'{arm}_positive_rejudging.json'
    if output.exists():
        raise FileExistsError(output)
    paired_path = RESULTS / f'{arm}_paired.csv'
    label_path = BUILD / 'evaluation_only.parquet'
    paired = pd.read_csv(paired_path)
    positives = paired[paired.raw_new_reach].copy()
    labels = pd.read_parquet(label_path, columns=['molecule_id', 'condition', 'answer', 'mass'])
    positives = positives.merge(labels, on=['molecule_id', 'condition'], validate='one_to_one')
    tasks = [(arm, row) for row in positives.to_dict('records')]
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)), mp_context=get_context('spawn'),
                             initializer=worker_init) as pool:
        rows = list(pool.map(one, tasks, chunksize=1))
    write_json(output, {'utc': datetime.now(timezone.utc).isoformat(), 'arm': arm, 'passed': True,
                       'scope': 'All newly raw-reached rows, including cost rows; recomputed official key/composition and mass from each matching saved SMILES. Baseline absence relies on the complete reproduced control.',
                       'source_sha256': file_hash(Path(__file__)), 'paired_sha256': file_hash(paired_path),
                       'evaluation_labels_sha256': file_hash(label_path), 'rows': rows})
    print(f'{arm}: rejudged all {len(rows)} newly reached rows', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=ARMS, required=True)
    main(parser.parse_args().arm)
