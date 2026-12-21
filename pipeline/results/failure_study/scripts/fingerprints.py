"""The failure study, part `models`: Morgan fingerprints (radius 2, 2,048 bits, packed) of the two training lists of the
ranker, for the nearest-neighbour Tanimoto similarity of the answers and the winners (novelty.py reads them).

- measured: the molecules of the cleaned table (build/clean/combined.parquet, one SMILES per molecule_key) without the
  5,806 keys of the legacy tiers (build/benchmark/tier{1,2}_answers.parquet): the rankers' training set of measured
  spectra (pipeline_summary.py, `trained_on`). The 3,000 validation molecules cannot be told apart and count as trained.
- simulated: GLACIER's list of 831,511 annotated structures without a library spectrum (build/glacier/structures.parquet),
  without the structures with a net charge (the training table left them out: 15,855): the simulated positives of
  sim50 and sim67 (final30 saw none). The training table's own molecule list (simulated_v1_molecules.parquet) is not on
  this box; this list differs from it by the 257 structures the trainer left out as library keys or aliases.

  .venv/bin/python -I pipeline/results/failure_study/scripts/fingerprints.py [PROCESSES]

Writes build/failure_study/models/fp/{measured,simulated}.npy (uint64, 32 words per structure) and *_keys.parquet.
"""
from __future__ import annotations

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[4]
MAIN = Path("/home/dean/mass-spec")
OUT = ROOT / "build" / "failure_study" / "models" / "fp"
NBITS = 2048


def fp_chunk(smiles: list) -> tuple[np.ndarray, np.ndarray]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator as G
    RDLogger.DisableLog("rdApp.*")
    gen = G.GetMorganGenerator(radius=2, fpSize=NBITS)
    out = np.zeros((len(smiles), NBITS // 64), np.uint64)
    charge = np.zeros(len(smiles), np.int16)
    ok = np.zeros(len(smiles), bool)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            continue
        a = gen.GetFingerprintAsNumPy(m).astype(np.uint8)
        out[i] = np.packbits(a, bitorder="little").view(np.uint64)
        charge[i] = Chem.GetFormalCharge(m)
        ok[i] = True
    return out, charge, ok


def fingerprints(smiles: list, procs: int):
    chunks = [smiles[a:a + 5000] for a in range(0, len(smiles), 5000)]
    with Pool(procs) as p:
        res = p.map(fp_chunk, chunks)
    return np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res]), np.concatenate([r[2] for r in res])


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tiers = set()
    for f in ("tier1_answers", "tier2_answers"):
        tiers |= set(pq.read_table(MAIN / "build/benchmark" / f"{f}.parquet", columns=["molecule_key"]).column("molecule_key").to_pylist())
    c = pq.read_table(MAIN / "build/clean/combined.parquet", columns=["molecule_key", "normalized_smiles"]).to_pandas()
    c = c.drop_duplicates("molecule_key")
    print(f"cleaned table: {len(c):,} keys; legacy tiers {len(tiers):,} keys; {time.time() - t0:.0f} s", flush=True)
    m = c[~c.molecule_key.isin(tiers)].reset_index(drop=True)
    fp, ch, ok = fingerprints(m.normalized_smiles.tolist(), procs)
    m = m.assign(ok=ok)
    np.save(OUT / "measured.npy", fp[ok])
    m[ok].rename(columns={"normalized_smiles": "smiles"})[["molecule_key", "smiles"]].to_parquet(OUT / "measured_keys.parquet", index=False)
    print(f"measured: {int(ok.sum()):,} of {len(m):,} fingerprinted; {time.time() - t0:.0f} s", flush=True)
    s = pq.read_table(MAIN / "build/glacier/structures.parquet", columns=["molecule_key", "smiles"]).to_pandas()
    fp, ch, ok = fingerprints(s.smiles.tolist(), procs)
    keep = ok & (ch == 0)
    np.save(OUT / "simulated.npy", fp[keep])
    s[keep][["molecule_key", "smiles"]].to_parquet(OUT / "simulated_keys.parquet", index=False)
    print(f"simulated: {int(keep.sum()):,} of {len(s):,} kept (unparsable {int((~ok).sum())}, net charge {int((ok & (ch != 0)).sum())}); "
          f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
