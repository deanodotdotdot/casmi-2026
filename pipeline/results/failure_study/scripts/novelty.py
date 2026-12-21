"""The failure study, part `models`: novelty and training exposure of the answers and the winners.

For each molecule's answer and winner (molecules.py): the Tanimoto similarity (Morgan radius 2, 2,048 bits) to the
nearest molecule of each training list of fingerprints.py (measured: the rankers' measured training molecules;
simulated: GLACIER's annotated structures that sim50 and sim67 saw as simulated positives), the nearest one's key, and
whether the structure is itself a training positive (its key in the list). For every candidate of the isomer sets
(isomers.parquet), whether it is a training positive of each kind (by key).

  .venv/bin/python -I pipeline/results/failure_study/scripts/novelty.py

Writes build/failure_study/models/novelty.parquet (one row per molecule) and isomers_exposure.parquet.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fingerprints import fp_chunk, OUT as FP  # noqa: E402

OUT = FP.parent


def nearest(q: np.ndarray, lib: np.ndarray, lib_pop: np.ndarray, block: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Per query row: the best Tanimoto over `lib` and its row (q, lib: uint64 packed fingerprints)."""
    best, arg = np.full(len(q), np.nan), np.full(len(q), -1)
    qp = np.bitwise_count(q).sum(axis=1)
    for a in range(0, len(q), block):
        qq = q[a:a + block]
        for k in range(len(qq)):
            if qp[a + k] == 0:
                continue
            inter = np.bitwise_count(lib & qq[k]).sum(axis=1, dtype=np.int32)
            t = inter / (lib_pop + qp[a + k] - inter)
            j = int(np.argmax(t))
            best[a + k], arg[a + k] = float(t[j]), j
    return best, arg


def main():
    t0 = time.time()
    d = pd.read_parquet(OUT / "molecules.parquet")
    iso = pd.read_parquet(OUT / "isomers.parquet")
    lists = {}
    for name in ("measured", "simulated"):
        fp = np.load(FP / f"{name}.npy")
        keys = pd.read_parquet(FP / f"{name}_keys.parquet")
        lists[name] = (fp, np.bitwise_count(fp).sum(axis=1, dtype=np.int32), keys)
        print(f"{name}: {len(fp):,} structures ({time.time() - t0:.0f} s)", flush=True)
    out = d[["dataset", "molecule_id", "answer_key", "answer_smiles", "winner_key", "winner_smiles", "winner_is_answer"]].copy()
    for who in ("answer", "winner"):
        sm = out[f"{who}_smiles"].fillna("").tolist()
        q, _, ok = fp_chunk(sm)
        for name, (fp, pop, keys) in lists.items():
            kset = set(keys.molecule_key)
            out[f"{who}_in_{name}"] = out[f"{who}_key"].isin(kset) & out[f"{who}_key"].notna()
            best, arg = nearest(q, fp, pop)
            best[~ok] = np.nan
            out[f"{who}_nearest_{name}"] = best
            out[f"{who}_nearest_{name}_key"] = np.where(arg >= 0, keys.molecule_key.to_numpy()[np.maximum(arg, 0)], None)
            print(f"{who} x {name}: done ({time.time() - t0:.0f} s)", flush=True)
        out[f"{who}_nearest_any"] = out[[f"{who}_nearest_measured", f"{who}_nearest_simulated"]].max(axis=1)
    out.to_parquet(OUT / "novelty.parquet", index=False)
    for name, (fp, pop, keys) in lists.items():
        iso[f"in_{name}"] = iso.key.isin(set(keys.molecule_key))
    iso.to_parquet(OUT / "isomers_exposure.parquet", index=False)
    print(f"wrote novelty.parquet and isomers_exposure.parquet ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
