"""Experiment 1, step 6: the shared novelty diagnostics and the oracle reach (results/evaluation/class3-absent/exp1/README.md).

The shared diagnostics (the common brief of the three class-3 evaluation tracks), per panel molecule under its view:
  structure       the metric key's representative SMILES (census.library_keys: the pool row of that key, else the first
                  library row's) with stereochemistry removed; Morgan radius 2, 2,048 bits (RDKit 2026.03.3)
  nn_lib          the maximum Tanimoto to any library metric key the view leaves visible (the molecule and its aliases
                  excluded: they are hidden)
  nn_poolA        the maximum Tanimoto to any visible tier-A pool row (no mass restriction); tier A fingerprinted once
                  into build/class3_absent/poolA_fp.npy
  scaffold_seen   whether the generic Murcko scaffold is among the visible library structures' (acyclic: own category)
The views: the cohort's (every cohort molecule hidden at once, dev and confirmation, with their InChIKey blocks; only the
dev part is read) and the standard class-3 condition of tier 1 (every tier-1 molecule and its pool aliases hidden), read
on tier 1's dev groups would-be A, would-be B and would-be 3.

The oracle reach with perfect retrieval: rankers/class3/oracle.py's definition (visible library molecules within 5 ppm of
an edit or pair of the answer's mass, Morgan Tanimoto >= 0.3 to the answer from the analogue scorer's fingerprint table,
the best 30; the generator on them; reached when a candidate is the answer by rankers.class3.oracle.is_answer).

  .venv/bin/python -I benchmark/class3_absent/novelty.py --cohort results/evaluation/class3-absent/exp1/cohort.parquet
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from benchmark.class3_absent.common import (BENCH_BUILD, BUILD, POOL, ROOT, as_words, bin_counts, destereo_mol, generic_scaffold, git_commit,  # noqa: E402
                                            log, max_tanimoto_many, packed_fp)

POOLA_FP, POOLA_KEYS = BUILD / "poolA_fp.npy", BUILD / "poolA_keys.parquet"
LIB_FP, LIB_META = BUILD / "library_fp.npy", BUILD / "library_meta.parquet"


def _fp_scaffold(smiles_chunk: list[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(packed fingerprints, ok mask, generic scaffolds) of a chunk of SMILES (worker processes)."""
    out = np.zeros((len(smiles_chunk), 256), np.uint8)
    ok = np.zeros(len(smiles_chunk), bool)
    scaf = []
    for i, s in enumerate(smiles_chunk):
        m = destereo_mol(s)
        if m is not None:
            out[i] = packed_fp(m)
            ok[i] = True
        scaf.append(generic_scaffold(m) if m is not None else None)
    return out, ok, scaf


def _fp_only(smiles_chunk: list[str]) -> tuple[np.ndarray, np.ndarray]:
    out = np.zeros((len(smiles_chunk), 256), np.uint8)
    ok = np.zeros(len(smiles_chunk), bool)
    for i, s in enumerate(smiles_chunk):
        m = destereo_mol(s)
        if m is not None:
            out[i] = packed_fp(m)
            ok[i] = True
    return out, ok


def chunks(seq, n):
    return [seq[i:i + n] for i in range(0, len(seq), n)]


def build_library(processes: int) -> pd.DataFrame:
    """Every library metric key's fingerprint and generic scaffold (cached)."""
    if LIB_FP.exists() and LIB_META.exists():
        return pd.read_parquet(LIB_META)
    lk = pd.read_parquet(BUILD / "library_keys.parquet")
    t0 = time.time()
    with get_context("spawn").Pool(processes) as pool:
        parts = pool.map(_fp_scaffold, chunks(list(lk["smiles"].fillna("")), 2000))
    np.save(LIB_FP, np.concatenate([p[0] for p in parts]))
    lk["fp_ok"] = np.concatenate([p[1] for p in parts])
    lk["scaffold"] = [s for p in parts for s in p[2]]
    lk.to_parquet(LIB_META, index=False)
    log(f"library fingerprints: {len(lk):,} keys, {int(lk['fp_ok'].sum()):,} parsed ({time.time() - t0:.0f} s)")
    return lk


def build_pool_a(processes: int) -> pd.DataFrame:
    """Every tier-A pool row's fingerprint (cached)."""
    if POOLA_FP.exists() and POOLA_KEYS.exists():
        return pd.read_parquet(POOLA_KEYS)
    t0 = time.time()
    f = pq.ParquetFile(POOL)
    parts = []
    for i in range(f.num_row_groups):
        g = f.read_row_group(i, columns=["molecule_key", "smiles", "cid", "in_coconut", "in_library", "tier"])
        parts.append(g.filter(pc.equal(g.column("tier"), "A")).drop(["tier"]).to_pandas())
    pa_ = pd.concat(parts, ignore_index=True)
    log(f"tier A: {len(pa_):,} rows ({time.time() - t0:.0f} s)")
    with get_context("spawn").Pool(processes) as pool:
        res = pool.map(_fp_only, chunks(list(pa_["smiles"].fillna("")), 5000))
    np.save(POOLA_FP, np.concatenate([r[0] for r in res]))
    pa_["fp_ok"] = np.concatenate([r[1] for r in res])
    pa_ = pa_.drop(columns=["smiles"])
    pa_.to_parquet(POOLA_KEYS, index=False)
    log(f"tier A fingerprints: {int(pa_['fp_ok'].sum()):,} parsed ({time.time() - t0:.0f} s)")
    return pa_


def diagnostics(panel: pd.DataFrame, hidden: set, lib: pd.DataFrame, lib_w: np.ndarray, lib_pop: np.ndarray, pa_: pd.DataFrame, pa_w: np.ndarray,
                pa_pop: np.ndarray, threads: int) -> pd.DataFrame:
    """nn_lib, nn_poolA and scaffold_seen of `panel` (molecule_key, smiles) under the view hiding the keys `hidden`."""
    lib_hidden = lib["molecule_key"].isin(hidden).to_numpy() | ~lib["fp_ok"].to_numpy()
    pa_hidden = pa_["molecule_key"].isin(hidden).to_numpy() | ~pa_["fp_ok"].to_numpy()
    seen = set(lib.loc[~lib_hidden, "scaffold"].dropna()) - {""}
    mols = [destereo_mol(s) for s in panel["smiles"]]
    fps = [packed_fp(m) for m in mols]
    scafs = [generic_scaffold(m) if m is not None else None for m in mols]
    ok = np.array([f is not None for f in fps])
    Q = as_words(np.stack([f if f is not None else np.zeros(256, np.uint8) for f in fps])) if len(fps) else np.zeros((0, 32), np.uint64)
    import numba
    numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
    a, ja = max_tanimoto_many(Q, lib_w, lib_pop, lib_hidden)
    b, jb = max_tanimoto_many(Q, pa_w, pa_pop, pa_hidden)
    a[~ok], b[~ok], ja[~ok], jb[~ok] = np.nan, np.nan, -1, -1
    res = list(zip(a, ja, b, jb))
    out = panel[["molecule_key"]].copy()
    out["nn_lib"] = [r[0] for r in res]
    out["nn_lib_key"] = [lib["molecule_key"].iat[r[1]] if r[1] >= 0 else None for r in res]
    out["nn_poolA"] = [r[2] for r in res]
    out["nn_poolA_key"] = [pa_["molecule_key"].iat[r[3]] if r[3] >= 0 else None for r in res]
    out["scaffold"] = scafs
    out["scaffold_seen"] = ["acyclic" if s == "" else ("unparsed" if s is None else ("seen" if s in seen else "unseen")) for s in scafs]
    return out


def summary(d: pd.DataFrame) -> dict:
    return {"n": int(len(d)), "nn_lib": bin_counts(d["nn_lib"]), "nn_poolA": bin_counts(d["nn_poolA"]),
            "scaffold_seen": {k: int(v) for k, v in d["scaffold_seen"].value_counts().items()},
            "scaffold_seen_share_of_cyclic": round(float((d["scaffold_seen"] == "seen").sum() / max(int(d["scaffold_seen"].isin(["seen", "unseen"]).sum()), 1)), 4)}


# ------------------------------------------------------------------------------------------------------------- the oracle

_O: dict = {}


def _oracle_init(hidden: list[str]) -> None:
    from predict.class3.generate import Generator
    lib = pd.read_parquet(BUILD / "library_structures.parquet")
    lib = lib[~lib["molecule_key"].isin(set(hidden))]
    lib = lib[~lib["smiles"].str.contains(".", regex=False)].sort_values("exact_mass", kind="stable").reset_index(drop=True)
    from predict.scorers.analogue import LOCAL_STRUCTURES
    st = pd.read_parquet(LOCAL_STRUCTURES)
    fp_row = {k: i for i, k in enumerate(st["molecule_key"])}
    fps = np.frombuffer(b"".join(st["fp"]), np.uint8).reshape(len(st), -1)
    gen = Generator()
    _O.update(lib=lib, fps=fps, lib_fp_row=lib["molecule_key"].map(fp_row).fillna(-1).astype(int).to_numpy(), lib_mass=lib["exact_mass"].to_numpy(),
              gen=gen, dms=np.unique(np.round(gen.table.combo_mass, 6)))


def _oracle_one(item: tuple[str, str, float]) -> dict:
    """rankers/class3/oracle.py's loop body for one molecule (molecule_key, smiles, exact mass)."""
    from predict.class3.generate import TOL_PPM, Relative
    from predict.scorers.analogue import fingerprint, tanimoto
    from rankers.class3.oracle import MAX_RELATIVES, MIN_TANIMOTO, is_answer
    key, smiles, M = item
    lib, fps, lib_fp_row, lib_mass, gen = _O["lib"], _O["fps"], _O["lib_fp_row"], _O["lib_mass"], _O["gen"]
    tol = TOL_PPM * 1e-6 * M
    cand_rows = set()
    for dm in _O["dms"]:
        lo, hi = np.searchsorted(lib_mass, [M - dm - tol, M - dm + tol])
        cand_rows.update(range(lo, hi))
    cand_rows = np.array(sorted(cand_rows), np.int64)
    qfp = fingerprint(smiles)
    rels = []
    if len(cand_rows) and qfp is not None:
        fr = lib_fp_row[cand_rows]
        ok = fr >= 0
        cand_rows, fr = cand_rows[ok], fr[ok]
        if len(cand_rows):
            T = tanimoto(qfp[None, :], fps[fr])[0]
            sel = np.flatnonzero(T >= MIN_TANIMOTO)
            sel = sel[np.lexsort((cand_rows[sel], -T[sel]))][:MAX_RELATIVES]
            rels = [Relative(lib.at[int(r), "molecule_key"], lib.at[int(r), "smiles"], j + 1, float(T[s])) for j, (r, s) in enumerate(zip(cand_rows[sel], sel))]
    cands = gen.candidates(M, rels, pairs=True)
    hit = next((c for c in cands if is_answer(c.smiles, smiles)), None)
    return {"molecule_key": key, "n_relatives": len(rels), "best_tanimoto": rels[0].sim if rels else np.nan, "n_candidates": len(cands), "reached": hit is not None,
            "edits": json.dumps(sorted({" + ".join(p[2]) for p in hit.provenance})) if hit else None}


def library_structures() -> None:
    """The pool's in_library rows (molecule_key, smiles, exact_mass), as rankers.class3.oracle.library_structures writes them."""
    path = BUILD / "library_structures.parquet"
    if path.exists():
        return
    import pyarrow as pa
    f = pq.ParquetFile(POOL)
    parts = []
    for i in range(f.num_row_groups):
        g = f.read_row_group(i, columns=["molecule_key", "smiles", "exact_mass", "tier", "in_library", "in_coconut"])
        parts.append(g.filter(g.column("in_library")))
    pq.write_table(pa.concat_tables(parts).drop(["in_library"]), path)


def oracle(panel: pd.DataFrame, hidden: set, processes: int) -> pd.DataFrame:
    library_structures()
    items = list(zip(panel["molecule_key"], panel["smiles"], panel["exact_mass"].astype(float)))
    with get_context("spawn").Pool(processes, initializer=_oracle_init, initargs=(sorted(hidden),)) as pool:
        return pd.DataFrame(pool.map(_oracle_one, items, chunksize=4))


# --------------------------------------------------------------------------------------------------------- the panels

def tier1_dev_groups() -> tuple[pd.DataFrame, set]:
    """Tier 1's dev molecules (molecule_id, molecule_key, smiles, exact_mass, group) and the class-3 condition's hidden
    keys (every tier-1 molecule and alias; benchmark.conditions.hidden_candidate_keys)."""
    from benchmark.conditions import hidden_candidate_keys
    from rankers.realistic import dev_mask, group_masks
    a = pd.read_parquet(BENCH_BUILD / "tier1_answers.parquet", columns=["molecule_id", "molecule_key", "smiles", "exact_mass"])
    a["molecule_id"] = a["molecule_id"].astype(str)
    a = a[dev_mask(a["molecule_id"].to_numpy())].reset_index(drop=True)
    g = group_masks(a["molecule_id"].to_numpy())
    a["group"] = np.select([g["would-be 3"], g["would-be A"], g["would-be B"]], ["would-be 3", "would-be A", "would-be B"], "other")
    return a, set(hidden_candidate_keys(1, "class3"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cohort", required=True, help="the frozen cohort parquet")
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--out", required=True, help="the per-molecule parquet (build/)")
    ap.add_argument("--record", required=True, help="the JSON record (results/)")
    ap.add_argument("--extra", default=None, help="an extra panel parquet (molecule_key, smiles, exact_mass, panel) read under the cohort's view")
    args = ap.parse_args()
    t0 = time.time()
    lib = build_library(args.processes)
    lib_fp = np.load(LIB_FP)
    pa_ = build_pool_a(args.processes)
    pa_fp = np.load(POOLA_FP, mmap_mode="r")
    lib_w, pa_w = as_words(lib_fp), as_words(np.asarray(pa_fp))
    lib_pop = np.bitwise_count(lib_w).sum(axis=1, dtype=np.int32)
    pa_pop = np.bitwise_count(pa_w).sum(axis=1, dtype=np.int32)
    log(f"fingerprints ready ({time.time() - t0:.0f} s)")

    cohort = pd.read_parquet(args.cohort)
    hidden_c = set(cohort["molecule_key"]) | {b for bl in cohort["blocks"] for b in json.loads(bl)}
    dev = cohort[cohort["split"] == "dev"].reset_index(drop=True)
    panels = []
    d = diagnostics(dev, hidden_c, lib, lib_w, lib_pop, pa_, pa_w, pa_pop, args.processes)
    d["panel"] = "cohort dev"
    d["view"] = "cohort hidden"
    panels.append(d)
    if args.extra:
        ex = pd.read_parquet(args.extra)
        for name, g in ex.groupby("panel"):
            hid = set(g["molecule_key"]) | {b for bl in g["blocks"] for b in json.loads(bl)}
            e = diagnostics(g.reset_index(drop=True), hid, lib, lib_w, lib_pop, pa_, pa_w, pa_pop, args.processes)
            e["panel"], e["view"] = name, f"{name} hidden"
            panels.append(e)
    t1, hidden_t1 = tier1_dev_groups()
    t = diagnostics(t1, hidden_t1, lib, lib_w, lib_pop, pa_, pa_w, pa_pop, args.processes)
    t["panel"] = ["tier-1 dev, " + g for g in t1["group"]]
    t["view"] = "tier 1 class 3"
    t["molecule_id"] = t1["molecule_id"]
    panels.append(t)
    log(f"diagnostics ({time.time() - t0:.0f} s)")

    orc = oracle(dev, hidden_c, args.processes)
    log(f"oracle on the cohort's dev part: reached {int(orc['reached'].sum())} of {len(orc)} ({time.time() - t0:.0f} s)")
    allp = pd.concat(panels, ignore_index=True)
    allp = allp.merge(orc.add_prefix("oracle_").rename(columns={"oracle_molecule_key": "molecule_key"}), on="molecule_key", how="left")
    allp.loc[allp["panel"] != "cohort dev", [c for c in allp.columns if c.startswith("oracle_")]] = np.nan
    allp.to_parquet(args.out, index=False)
    rec = {"git_commit": git_commit(), "cohort": args.cohort, "views": {"cohort hidden": f"{len(hidden_c):,} keys (cohort metric keys and InChIKey blocks)",
                                                                        "tier 1 class 3": f"{len(hidden_t1):,} keys (benchmark.conditions.hidden_candidate_keys(1, 'class3'))"},
           "library_keys": int(len(lib)), "library_fp_parsed": int(lib["fp_ok"].sum()), "poolA_rows": int(len(pa_)), "poolA_fp_parsed": int(pa_["fp_ok"].sum()),
           "panels": {p: summary(g) for p, g in allp.groupby("panel", sort=False)},
           "oracle": {"definition": "rankers/class3/oracle.py: visible library relatives within 5 ppm of an edit or pair, Tanimoto >= 0.3, best 30; generator; is_answer",
                      "n": int(len(orc)), "reached": int(orc["reached"].sum()), "share": round(float(orc["reached"].mean()), 4) if len(orc) else None,
                      "with_relatives": int((orc["n_relatives"] > 0).sum()), "candidates_median": float(orc["n_candidates"].median()) if len(orc) else None,
                      "edits": orc.loc[orc["reached"], "edits"].value_counts().head(15).to_dict()},
           "seconds": round(time.time() - t0, 1)}
    from benchmark.class3_absent.common import write_json
    write_json(Path(args.record), rec)
    log(f"wrote {args.record}")


if __name__ == "__main__":
    main()
