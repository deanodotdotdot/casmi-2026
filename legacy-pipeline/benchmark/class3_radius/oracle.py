"""The generator's reach with perfect retrieval under each condition: rankers/class3/oracle.py's definition applied to the
radius-visible library. Per tier-1 dev molecule: the library molecules (the pool's in_library rows, as the oracle reads
them) visible under the standard class-3 condition whose exact mass differs from the answer's by an edit or pair of the
table and whose Tanimoto to the answer is >= MIN_TANIMOTO (0.3), the best MAX_RELATIVES (30) by Tanimoto, then the
generator; reached when a candidate is the answer (rankers.class3.oracle.is_answer). A condition drops the relatives it
hides (Tanimoto >= t, or the answer's generic Murcko scaffold) before the best 30 are taken. Identical relative lists
across conditions run once. It reads the answer's structure: a ceiling, never a reading of a method.

  build/radius/oracle.parquet   molecule_id, condition, n_relatives, best_tanimoto, n_candidates, reached, edits

  .venv/bin/python -I benchmark/class3_radius/oracle.py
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

from benchmark.class3_radius import BUILD, inp  # noqa: E402

MIN_TANIMOTO, MAX_RELATIVES = 0.3, 30  # rankers/class3/oracle.py's

_W: dict = {}


def oracle_library() -> pd.DataFrame:
    """rankers.class3.oracle.library_structures from the input root's pool (the in_library rows), cached here."""
    path = BUILD / "oracle_library.parquet"
    if not path.exists():
        import pyarrow as pa
        import pyarrow.parquet as pq
        f = pq.ParquetFile(inp("build/pool/pool.parquet"))
        parts = []
        for i in range(f.num_row_groups):
            g = f.read_row_group(i, columns=["molecule_key", "smiles", "exact_mass", "tier", "in_library", "in_coconut"])
            parts.append(g.filter(g.column("in_library")))
        pq.write_table(pa.concat_tables(parts).drop(["in_library"]), path)
    return pd.read_parquet(path)


def _init() -> None:
    from benchmark.class3_radius.structures import Library as Structs
    from benchmark.conditions import hidden_candidate_keys
    from predict.class3.generate import Generator
    lib = oracle_library()
    lib = lib[~lib["molecule_key"].isin(hidden_candidate_keys(1, "class3"))].reset_index(drop=True)
    lib = lib[~lib["smiles"].str.contains(".", regex=False)].sort_values("exact_mass", kind="stable").reset_index(drop=True)
    st = pd.read_parquet(inp("build/rankers/analogue/kaggle_dataset/analogue_structures.parquet"))
    fp_row = {k: i for i, k in enumerate(st["molecule_key"])}
    fps = np.frombuffer(b"".join(st["fp"]), np.uint8).reshape(len(st), -1)
    structs = Structs()
    gen = Generator()
    _W.update(lib=lib, lib_mass=lib["exact_mass"].to_numpy(), lib_fp_row=lib["molecule_key"].map(fp_row).fillna(-1).astype(int).to_numpy(), fps=fps,
              lib_sc=lib["molecule_key"].map(dict(zip(structs.keys, structs.scaffold))).to_numpy(object), gen=gen,
              dms=np.unique(np.round(gen.table.combo_mass, 6)))


def _work(job: tuple) -> list[dict]:
    """One molecule under every condition."""
    from benchmark.class3_radius.core import Condition, hidden, same_scaffold
    from predict.class3.generate import TOL_PPM, Relative
    from predict.scorers.analogue import fingerprint, tanimoto
    from rankers.class3.oracle import is_answer
    mid, smiles, mass, scaffold, conditions = job
    W = _W
    M = float(mass)
    tol = TOL_PPM * 1e-6 * M
    rows = set()
    for dm in W["dms"]:
        lo, hi = np.searchsorted(W["lib_mass"], [M - dm - tol, M - dm + tol])
        rows.update(range(lo, hi))
    rows = np.array(sorted(rows), np.int64)
    qfp = fingerprint(smiles)
    T = np.zeros(0)
    if len(rows) and qfp is not None:
        fr = W["lib_fp_row"][rows]
        ok = fr >= 0
        rows, fr = rows[ok], fr[ok]
        if len(rows):
            T = tanimoto(qfp[None, :], W["fps"][fr])[0]
            sel = np.flatnonzero(T >= MIN_TANIMOTO)
            sel = sel[np.lexsort((rows[sel], -T[sel]))]
            rows, T = rows[sel], T[sel]
    else:
        rows = np.zeros(0, np.int64)
    same = same_scaffold(scaffold, W["lib_sc"][rows]) if len(rows) else np.zeros(0, bool)
    out, memo = [], {}
    for name, t, by_scaffold in conditions:
        h = hidden(Condition(name, t, by_scaffold), T, same) if len(rows) else np.zeros(0, bool)
        keep = np.flatnonzero(~h)[:MAX_RELATIVES]
        sig = tuple(rows[keep])
        if sig not in memo:
            lib = W["lib"]
            rels = [Relative(lib.at[int(rows[j]), "molecule_key"], lib.at[int(rows[j]), "smiles"], i + 1, float(T[j])) for i, j in enumerate(keep)]
            cands = W["gen"].candidates(M, rels, pairs=True)
            hit = next((c for c in cands if is_answer(c.smiles, smiles)), None)
            memo[sig] = {"n_relatives": len(rels), "best_tanimoto": float(T[keep[0]]) if len(keep) else np.nan, "n_candidates": len(cands),
                         "reached": hit is not None, "edits": json.dumps(sorted({" + ".join(p[2]) for p in hit.provenance})) if hit else None}
        out.append({"molecule_id": mid, "condition": name, **memo[sig]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    from benchmark.class3_radius.core import CONDITIONS
    from benchmark.class3_radius.structures import answers_t1
    from rankers.common import git_commit, log
    t0 = time.time()
    oracle_library()
    ans = answers_t1().iloc[: args.limit or None]
    conds = [(c.name, c.t, c.scaffold) for c in CONDITIONS]
    jobs = [(m, s, x, sc, conds) for m, s, x, sc in zip(ans["molecule_id"], ans["smiles"], ans["exact_mass"], ans["scaffold"])]
    rows = []
    with get_context("spawn").Pool(args.processes, initializer=_init) as pool:
        for i, part in enumerate(pool.imap(_work, jobs, chunksize=2)):
            rows.extend(part)
            if (i + 1) % 250 == 0:
                log(f"oracle: {i + 1:,} of {len(jobs):,} molecules ({time.time() - t0:.0f} s)")
    d = pd.DataFrame(rows)
    out = BUILD / ("oracle.parquet" if not args.limit else "oracle_limit.parquet")
    d.to_parquet(out, index=False)
    rec = {"git_commit": git_commit(), "molecules": len(jobs), "seconds": round(time.time() - t0, 1), "min_tanimoto": MIN_TANIMOTO, "max_relatives": MAX_RELATIVES}
    out.with_suffix(".json").write_text(json.dumps(rec, indent=1) + "\n")
    log(f"wrote {out}: {json.dumps(rec)}")


if __name__ == "__main__":
    main()
