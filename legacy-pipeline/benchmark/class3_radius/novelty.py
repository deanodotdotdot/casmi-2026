"""The shared novelty diagnostics (the common brief's definitions, so that the three class-3 tracks compare):

  nn_lib         the largest Tanimoto to a library structure (a metric key of combined.parquet) the view leaves visible,
                 the molecule itself and its aliases excluded
  nn_poolA       the largest Tanimoto to a visible tier-A pool row (build/ranker/pool_A.parquet, 1.14 M rows), any mass
  scaffold_seen  whether the generic Murcko scaffold is among the visible library structures' ("acyclic" for a
                 structure without a ring, "unreadable" when RDKit cannot read it)

Fingerprints are the structures module's (Morgan radius 2, 2,048 bits). A view is a base visibility (`spec`) and a
condition of core.CONDITIONS on top of it:
  t1class3   tier 1 under the standard class-3 condition: the library without tier 1's molecules, the tier-A pool without
             benchmark.conditions.hidden_candidate_keys(1, "class3") (the molecules and their aliases)
  self       everything but the query's own key (a library molecule's novelty against the rest: R1)
  r2:<cid>   only structures dated at or before PubChem CID <cid>: a tier-A row (a library molecule through its tier-A
             row) with 0 < cid <= <cid>, or without a cid (-1) but in COCONUT; the query's own key excluded (R2)

  BINS = [0, 0.3), [0.3, 0.5), [0.5, 0.7), [0.7, 0.85), [0.85, 1.0]

  .venv/bin/python -I benchmark/class3_radius/novelty.py      # tier 1's dev molecules under t1class3 and every condition
"""
from __future__ import annotations

import sys
import time
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmark.class3_radius import BUILD  # noqa: E402

BINS = (0.0, 0.3, 0.5, 0.7, 0.85)
BIN_NAMES = ("[0, 0.3)", "[0.3, 0.5)", "[0.5, 0.7)", "[0.7, 0.85)", "[0.85, 1.0]")


def bin_of(x) -> np.ndarray:
    """The bin index (0..4) of each similarity; -1 for NaN."""
    x = np.asarray(x, np.float64)
    out = np.searchsorted(np.asarray(BINS[1:]), x, side="right")
    return np.where(np.isnan(x), -1, out)


def distribution(x) -> dict:
    """{bin name: share} and the median of the finite values."""
    x = np.asarray(x, np.float64)
    b = bin_of(x)
    n = int((b >= 0).sum())
    out = {BIN_NAMES[i]: round(float((b == i).sum() / n), 4) if n else None for i in range(len(BIN_NAMES))}
    out["n"] = n
    out["median"] = round(float(np.nanmedian(x)), 4) if n else None
    return out


_G: dict = {}


def _base_masks(spec: str):
    """(library visible, pool visible) of a spec's base view (boolean arrays over library.parquet and poolA.parquet)."""
    lib = pd.read_parquet(BUILD / "library.parquet", columns=["molecule_key"])["molecule_key"].to_numpy(object)
    pool = pd.read_parquet(BUILD / "poolA.parquet", columns=["molecule_key", "cid", "in_coconut"])
    pk = pool["molecule_key"].to_numpy(object)
    if spec == "t1class3":
        from benchmark.conditions import hidden_candidate_keys
        h = hidden_candidate_keys(1, "class3")
        return ~np.isin(lib, list(h)), ~np.isin(pk, list(h))
    if spec == "self":
        return np.ones(len(lib), bool), np.ones(len(pk), bool)
    if spec.startswith("r2:"):
        cut = int(spec[3:])
        cid = pool["cid"].to_numpy(np.int64)
        dated = ((cid > 0) & (cid <= cut)) | ((cid <= 0) & pool["in_coconut"].to_numpy(bool))
        dated_keys = set(pk[dated])
        return np.fromiter((k in dated_keys for k in lib), bool, len(lib)), dated
    raise ValueError(spec)


def _init(spec: str) -> None:
    from benchmark.class3_radius.core import fp64, popcount64
    lt = pd.read_parquet(BUILD / "library.parquet", columns=["molecule_key", "scaffold"])
    pt = pd.read_parquet(BUILD / "poolA.parquet", columns=["molecule_key", "scaffold"])
    codes, uniq = pd.factorize(pd.concat([lt["scaffold"], pt["scaffold"]]).fillna("\x00unreadable"))
    lf = fp64(np.load(BUILD / "library_fp.npy", mmap_mode="r"))
    pf = fp64(np.load(BUILD / "poolA_fp.npy", mmap_mode="r"))
    lv, pv = _base_masks(spec)
    _G.update(lib_keys=lt["molecule_key"].to_numpy(object), pool_keys=pt["molecule_key"].to_numpy(object), lib_fp=lf, pool_fp=pf,
              lib_pop=popcount64(lf), pool_pop=popcount64(pf), lib_sc=codes[: len(lt)], pool_sc=codes[len(lt):],
              sc_code={s: i for i, s in enumerate(uniq)}, lib_vis=lv, pool_vis=pv)
    _G["lib_row"] = {k: i for i, k in enumerate(_G["lib_keys"])}
    pr: dict = {}
    for i, k in enumerate(_G["pool_keys"]):
        pr.setdefault(k, []).append(i)
    _G["pool_rows"] = pr


def _one(job: tuple) -> list[tuple]:
    """One query: [(qid, condition, nn_lib, nn_lib_key, nn_poolA, nn_poolA_key, scaffold_seen)] per condition."""
    from benchmark.class3_radius.core import fp64, tanimoto_one
    qid, key, fp, scaffold, conditions = job
    G = _G
    out = []
    if fp is None:
        return [(qid, c[0], np.nan, None, np.nan, None, "unreadable") for c in conditions]
    q = fp64(np.asarray(fp, np.uint8)[None, :])[0]
    tl = tanimoto_one(q, G["lib_fp"], G["lib_pop"])
    tp = tanimoto_one(q, G["pool_fp"], G["pool_pop"])
    lv, pv = G["lib_vis"].copy(), G["pool_vis"].copy()
    if key in G["lib_row"]:
        lv[G["lib_row"][key]] = False
    for r in G["pool_rows"].get(key, []):
        pv[r] = False
    sc = G["sc_code"].get(scaffold, -2) if scaffold else -2
    for name, t, by_scaffold in conditions:
        lh, ph = np.zeros(len(tl), bool), np.zeros(len(tp), bool)
        if t is not None:
            lh |= tl >= t
            ph |= tp >= t
        if by_scaffold and scaffold:
            lh |= G["lib_sc"] == sc
            ph |= G["pool_sc"] == sc
        lvis, pvis = lv & ~lh, pv & ~ph
        il = np.flatnonzero(lvis)
        ip = np.flatnonzero(pvis)
        jl = il[np.argmax(tl[il])] if len(il) else -1
        jp = ip[np.argmax(tp[ip])] if len(ip) else -1
        if scaffold is None:
            seen = "unreadable"
        elif scaffold == "":
            seen = "acyclic"
        else:
            seen = "seen" if bool(np.any(G["lib_sc"][il] == sc)) else "unseen"
        out.append((qid, name, float(tl[jl]) if jl >= 0 else np.nan, G["lib_keys"][jl] if jl >= 0 else None,
                    float(tp[jp]) if jp >= 0 else np.nan, G["pool_keys"][jp] if jp >= 0 else None, seen))
    return out


def diagnostics(queries: pd.DataFrame, spec: str, conditions, processes: int, log=print) -> pd.DataFrame:
    """The diagnostics of `queries` (qid, key, fp (uint8 256 or None), scaffold) under `spec` and each of `conditions`
    (core.Condition): one row per (qid, condition)."""
    t0 = time.time()
    conds = [(c.name, c.t, c.scaffold) for c in conditions]
    jobs = [(q, k, f, s, conds) for q, k, f, s in zip(queries["qid"], queries["key"], queries["fp"], queries["scaffold"])]
    with get_context("spawn").Pool(processes, initializer=_init, initargs=(spec,)) as pool:
        res = [r for part in pool.imap(_one, jobs, chunksize=8) for r in part]
    log(f"novelty {spec}: {len(jobs):,} queries x {len(conds)} conditions ({time.time() - t0:.0f} s)")
    return pd.DataFrame(res, columns=["qid", "condition", "nn_lib", "nn_lib_key", "nn_poolA", "nn_poolA_key", "scaffold_seen"])


def main() -> None:
    import argparse
    import os
    from benchmark.class3_radius.core import CONDITIONS
    from benchmark.class3_radius.structures import answers_t1
    from rankers.common import log
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    args = ap.parse_args()
    a = answers_t1()
    q = pd.DataFrame({"qid": a["molecule_id"], "key": a["molecule_key"], "fp": a["fp"], "scaffold": a["scaffold"]})
    d = diagnostics(q, "t1class3", CONDITIONS, args.processes, log)
    d.to_parquet(BUILD / "novelty_t1.parquet", index=False)
    log(f"wrote {BUILD / 'novelty_t1.parquet'}: {len(d):,} rows")


if __name__ == "__main__":
    main()
