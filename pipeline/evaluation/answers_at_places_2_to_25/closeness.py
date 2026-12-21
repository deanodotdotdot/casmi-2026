"""How close a structure is to the molecules the ranker was trained on: the Tanimoto similarity (Morgan fingerprint,
radius 2, 2,048 bits) to the nearest molecule of each of the ranker's two training lists, and whether the structure is
in the list itself.

  .venv/bin/python -I pipeline/evaluation/answers_at_places_2_to_25/closeness.py [--processes N] [--out DIR]

builds the two lists' fingerprints (about two minutes), once:

- measured: the molecules of the cleaned table (build/clean/combined.parquet, one SMILES per molecule key) without the
  keys of the legacy dev tiers (build/benchmark/tier{1,2}_answers.parquet). These are the molecules whose measured
  spectra the three checkpoints were trained on, the same rule as the readings' `trained_on` (pipeline_summary.py). The
  training run's validation molecules cannot be told apart from the rest and count as trained.
- simulated: GLACIER's list of annotated structures without a library spectrum (build/glacier/structures.parquet),
  without the structures that carry a net charge, which the training table left out. `sim50` and `sim67` saw these as
  simulated spectra; `final30` saw none. The training table's own list is not on this box, and this one differs from it
  by a few hundred structures.

Writes build/answers_at_places_2_to_25/training_molecules/{measured,simulated}.npy (uint64, 32 words per structure) and
{measured,simulated}_keys.parquet (molecule_key, smiles, in the same order). `nearest` and `tanimoto` read packed
fingerprints of this form. The method is the failure study's (the branch study-models, novelty.py), kept the same so
that the two give the same values.
"""
from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation.answers_at_places_2_to_25 import TRAINING  # noqa: E402
from pipeline.paths import INPUTS, lock  # noqa: E402

BITS = 2048
LISTS = ("measured", "simulated")


def fingerprint_chunk(smiles: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per SMILES: the packed Morgan fingerprint (32 uint64 words), the net charge, and whether RDKit read it."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator as G
    RDLogger.DisableLog("rdApp.*")
    gen = G.GetMorganGenerator(radius=2, fpSize=BITS)
    out = np.zeros((len(smiles), BITS // 64), np.uint64)
    charge = np.zeros(len(smiles), np.int16)
    ok = np.zeros(len(smiles), bool)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) and s else None
        if m is None:
            continue
        out[i] = np.packbits(gen.GetFingerprintAsNumPy(m).astype(np.uint8), bitorder="little").view(np.uint64)
        charge[i] = Chem.GetFormalCharge(m)
        ok[i] = True
    return out, charge, ok


def fingerprints(smiles: list, processes: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    chunks = [smiles[a:a + 5000] for a in range(0, len(smiles), 5000)]
    if processes > 1 and len(chunks) > 1:
        with Pool(processes) as p:
            res = p.map(fingerprint_chunk, chunks)
    else:
        res = [fingerprint_chunk(c) for c in chunks]
    if not res:
        return np.zeros((0, BITS // 64), np.uint64), np.zeros(0, np.int16), np.zeros(0, bool)
    return tuple(np.concatenate([r[i] for r in res]) for i in range(3))


def tanimoto(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row by row: the Tanimoto similarity of two arrays of packed fingerprints of the same shape (0 when both are empty)."""
    inter = np.bitwise_count(a & b).sum(axis=1, dtype=np.int64)
    union = np.bitwise_count(a | b).sum(axis=1, dtype=np.int64)
    return np.divide(inter, union, out=np.zeros(len(a)), where=union > 0)


_LIB: dict = {}


def _load(directory: str, name: str) -> None:
    fp = np.load(Path(directory) / f"{name}.npy")
    _LIB.update(fp=fp, pop=np.bitwise_count(fp).sum(axis=1, dtype=np.int32))


def _nearest(job) -> tuple[np.ndarray, np.ndarray]:
    q, masked = job
    fp, pop = _LIB["fp"], _LIB["pop"]
    best, arg = np.full(len(q), np.nan), np.full(len(q), -1, np.int64)
    qp = np.bitwise_count(q).sum(axis=1, dtype=np.int32)
    for k in range(len(q)):
        if qp[k] == 0:
            continue
        inter = np.bitwise_count(fp & q[k]).sum(axis=1, dtype=np.int32)
        t = inter / (pop + qp[k] - inter)
        if masked is not None and len(masked[k]):
            t[masked[k]] = -1.0
        j = int(np.argmax(t))
        if t[j] >= 0:
            best[k], arg[k] = float(t[j]), j
    return best, arg


def nearest(q: np.ndarray, name: str, masked: list | None = None, processes: int = 1, directory=TRAINING) -> tuple[np.ndarray, np.ndarray]:
    """Per row of `q` (packed fingerprints): the highest Tanimoto similarity to a molecule of the list `name` and that
    molecule's row in the list (nan and -1 for an empty fingerprint). `masked`: per row, the rows of the list to leave
    out (the query's own molecule, to find the nearest other one)."""
    jobs = [(q[a:a + 64], None if masked is None else masked[a:a + 64]) for a in range(0, len(q), 64)]
    if processes > 1 and len(jobs) > 1:
        with Pool(processes, initializer=_load, initargs=(str(directory), name)) as p:
            res = p.map(_nearest, jobs)
    else:
        _load(str(directory), name)
        res = [_nearest(j) for j in jobs]
    if not res:
        return np.zeros(0), np.zeros(0, np.int64)
    return np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res])


def keys(name: str, directory=TRAINING) -> pd.DataFrame:
    """The list's molecules, in the order of its fingerprints: molecule_key, smiles."""
    f = Path(directory) / f"{name}_keys.parquet"
    if not f.exists():
        raise FileNotFoundError(f"{f} is not here: run pipeline/evaluation/answers_at_places_2_to_25/closeness.py")
    return pd.read_parquet(f)


def build(out: Path, processes: int, log=print) -> dict:
    t0 = time.time()
    tiers: set = set()
    for f in ("tier1_answers", "tier2_answers"):
        tiers |= set(pq.read_table(INPUTS / "benchmark" / f"{f}.parquet", columns=["molecule_key"]).column("molecule_key").to_pylist())
    c = pq.read_table(INPUTS / "clean" / "combined.parquet", columns=["molecule_key", "normalized_smiles"]).to_pandas().drop_duplicates("molecule_key")
    m = c[~c.molecule_key.isin(tiers)].rename(columns={"normalized_smiles": "smiles"}).reset_index(drop=True)
    fp, _, ok = fingerprints(m.smiles.tolist(), processes)
    np.save(out / "measured.npy", fp[ok])
    m[ok][["molecule_key", "smiles"]].to_parquet(out / "measured_keys.parquet", index=False)
    counts = {"measured": {"cleaned_table_keys": int(len(c)), "legacy_tier_keys": int(len(tiers)), "kept": int(ok.sum()), "unreadable": int((~ok).sum())}}
    log(f"measured: {counts['measured']} ({time.time() - t0:.0f} s)")
    s = pq.read_table(INPUTS / "glacier" / "structures.parquet", columns=["molecule_key", "smiles"]).to_pandas()
    fp, charge, ok = fingerprints(s.smiles.tolist(), processes)
    keep = ok & (charge == 0)
    np.save(out / "simulated.npy", fp[keep])
    s[keep][["molecule_key", "smiles"]].to_parquet(out / "simulated_keys.parquet", index=False)
    counts["simulated"] = {"structures": int(len(s)), "kept": int(keep.sum()), "unreadable": int((~ok).sum()), "net_charge": int((ok & (charge != 0)).sum())}
    log(f"simulated: {counts['simulated']} ({time.time() - t0:.0f} s)")
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--processes", type=int, default=6)
    ap.add_argument("--out", default=str(TRAINING))
    a = ap.parse_args()
    out = Path(a.out)
    with lock(out):
        out.mkdir(parents=True, exist_ok=True)
        build(out, a.processes, log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
