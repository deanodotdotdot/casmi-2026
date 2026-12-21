"""The structure tables of the radius condition and of the shared novelty diagnostics, written once to build/radius/:

  library.parquet      one row per library molecule (a metric key of build/clean/combined.parquet): molecule_key,
                       smiles (its tier-A pool row's: the served path's source, build/ranker/pool_A.parquet), scaffold
                       (generic Murcko; "" acyclic), and library_fp.npy (n, 256) uint8: the analogue scorer's shipped
                       fingerprint (analogue_structures.parquet) where it has the key, else computed from the SMILES
  poolA.parquet        the tier-A pool rows (pool_A.parquet: molecule_key, smiles, exact_mass) with scaffold, cid and
                       in_coconut (pool.parquet's tier-A rows), and poolA_fp.npy (n, 256) uint8
  answers_t1.parquet   tier 1's dev molecules: molecule_id, molecule_key, smiles, exact_mass, scaffold, and answers_t1_fp.npy

Fingerprints: Morgan radius 2, 2,048 bits (predict.scorers.analogue.fingerprint; RDKit's default ignores
stereochemistry, so the stereo-stripped representative SMILES give the same bits).

  .venv/bin/python -I -m benchmark.class3_radius.structures
"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmark.class3_radius import BUILD, inp  # noqa: E402


def _fp_and_scaffold(smiles: list[str]) -> tuple[np.ndarray, list]:
    from benchmark.class3_radius.core import fingerprint, generic_scaffold
    fps = np.zeros((len(smiles), 256), np.uint8)
    sc = []
    for i, s in enumerate(smiles):
        f = fingerprint(s)
        if f is not None:
            fps[i] = f
        sc.append(generic_scaffold(s))
    return fps, sc


def _scaffolds(smiles: list[str]) -> list:
    from benchmark.class3_radius.core import generic_scaffold
    return [generic_scaffold(s) for s in smiles]


def _chunks(x: list, n: int) -> list:
    return [x[i:i + n] for i in range(0, len(x), n)]


def parallel(fn, items: list, processes: int, chunk: int = 2000) -> list:
    with get_context("spawn").Pool(processes) as pool:
        return pool.map(fn, _chunks(items, chunk))


def build(processes: int) -> dict:
    import pyarrow.parquet as pq
    from benchmark.class3_radius.core import fingerprint
    BUILD.mkdir(parents=True, exist_ok=True)
    rec = {}
    t0 = time.time()
    # the library
    if not (BUILD / "library.parquet").exists():
        keys = pq.read_table(inp("build/clean/combined.parquet"), columns=["molecule_key", "normalized_smiles"]).to_pandas().drop_duplicates("molecule_key")
        pa_ = pd.read_parquet(inp("build/ranker/pool_A.parquet"), columns=["molecule_key", "smiles"])
        smi = dict(zip(pa_["molecule_key"], pa_["smiles"]))
        keys["smiles"] = [smi.get(k) or s for k, s in zip(keys["molecule_key"], keys["normalized_smiles"])]
        keys = keys.sort_values("molecule_key").reset_index(drop=True)
        st = pq.read_table(inp("build/rankers/analogue/kaggle_dataset/analogue_structures.parquet"))
        row = {k: i for i, k in enumerate(st.column("molecule_key").to_pylist())}
        fpc = st.column("fp").combine_chunks()
        sfp = np.frombuffer(fpc.buffers()[1], np.uint8, len(fpc) * 256, fpc.offset * 256).reshape(len(fpc), 256)
        fps = np.zeros((len(keys), 256), np.uint8)
        computed = 0
        for i, (k, s) in enumerate(zip(keys["molecule_key"], keys["smiles"])):
            if k in row:
                fps[i] = sfp[row[k]]
            else:
                f = fingerprint(s)
                computed += 1
                if f is not None:
                    fps[i] = f
        sc = [x for part in parallel(_scaffolds, list(keys["smiles"]), processes) for x in part]
        keys["scaffold"] = sc
        keys[["molecule_key", "smiles", "scaffold"]].to_parquet(BUILD / "library.parquet", index=False)
        np.save(BUILD / "library_fp.npy", fps)
        rec["library"] = {"molecules": len(keys), "fp_from_analogue_structures": len(keys) - computed, "fp_computed": computed,
                          "acyclic": int(sum(s == "" for s in sc)), "unreadable": int(sum(s is None for s in sc)), "seconds": round(time.time() - t0, 1)}
    # the tier-A pool
    t1 = time.time()
    if not (BUILD / "poolA.parquet").exists():
        a = pd.read_parquet(inp("build/ranker/pool_A.parquet"), columns=["molecule_key", "smiles", "exact_mass"])
        p = pq.read_table(inp("build/pool/pool.parquet"), columns=["molecule_key", "cid", "in_coconut", "in_library"], filters=[("tier", "==", "A")]).to_pandas()
        p = p.groupby("molecule_key").agg(cid=("cid", "max"), in_coconut=("in_coconut", "any"), in_library=("in_library", "any"))
        a = a.join(p, on="molecule_key")
        res = parallel(_fp_and_scaffold, list(a["smiles"]), processes)
        fps = np.concatenate([r[0] for r in res])
        a["scaffold"] = [x for r in res for x in r[1]]
        a.to_parquet(BUILD / "poolA.parquet", index=False)
        np.save(BUILD / "poolA_fp.npy", fps)
        rec["poolA"] = {"rows": len(a), "without_pool_row_info": int(a["cid"].isna().sum()), "empty_fp": int((fps.sum(axis=1) == 0).sum()),
                        "seconds": round(time.time() - t1, 1)}
    if rec:
        (BUILD / "structures.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


class Library:
    """library.parquet with its fingerprints (uint64 view), popcounts, row of each key and scaffolds."""

    def __init__(self):
        from benchmark.class3_radius.core import fp64, popcount64
        t = pd.read_parquet(BUILD / "library.parquet")
        self.keys = t["molecule_key"].to_numpy(object)
        self.smiles = t["smiles"].to_numpy(object)
        self.scaffold = t["scaffold"].to_numpy(object)
        self.row = {k: i for i, k in enumerate(self.keys)}
        self.fp = fp64(np.load(BUILD / "library_fp.npy"))
        self.pop = popcount64(self.fp)


class PoolA:
    """poolA.parquet with its fingerprints."""

    def __init__(self):
        from benchmark.class3_radius.core import fp64, popcount64
        t = pd.read_parquet(BUILD / "poolA.parquet")
        self.table = t
        self.keys = t["molecule_key"].to_numpy(object)
        self.scaffold = t["scaffold"].to_numpy(object)
        self.fp = fp64(np.load(BUILD / "poolA_fp.npy"))
        self.pop = popcount64(self.fp)


def answers_t1(dev_only: bool = True) -> pd.DataFrame:
    """Tier 1's answers (molecule_id, molecule_key, smiles, exact_mass) with fp (uint8 256) and scaffold; the dev set
    only (rankers.realistic.dev_mask) unless told otherwise."""
    from benchmark.class3_radius.core import fingerprint, generic_scaffold
    a = pd.read_parquet(inp("build/benchmark/tier1_answers.parquet"), columns=["molecule_id", "molecule_key", "smiles", "exact_mass"])
    a["molecule_id"] = a["molecule_id"].astype(str)
    if dev_only:
        from rankers.realistic import dev_mask
        a = a[dev_mask(a["molecule_id"].to_numpy())]
    a = a.sort_values("molecule_id").reset_index(drop=True)
    a["fp"] = [fingerprint(s) for s in a["smiles"]]
    a["scaffold"] = [generic_scaffold(s) for s in a["smiles"]]
    return a


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    print(json.dumps(build(ap.parse_args().processes), indent=1))
