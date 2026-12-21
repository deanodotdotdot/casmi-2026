"""The generator's reach with perfect retrieval, ISDB structures added (information: it reads the answer's structure, a
ceiling, never a reading of a method). Per tier-1 dev molecule and condition (exact, r0.7):

  arm 0   benchmark/class3_radius/oracle.py's relatives: the visible library structures (the pool's in_library rows
          without the class-3 hidden keys) at an edit's or pair's mass difference (5 ppm) with Tanimoto >= 0.3 to the
          answer, those the condition hides dropped (Tanimoto >= 0.7 at r0.7), the best 30 by Tanimoto (ties by row)
  arm 1   those plus the best K_ISDB ISDB structures by the same test whose keys are not among them: visible under the
          condition (hiding.class3_hidden_rows; at r0.7 also Tanimoto < 0.7), exact mass from the representative
          record's SMILES (RDKit's ExactMolWt, the generator's own), ties by key; ranks 31 onwards

then the generator; reached when a candidate is the answer (rankers.class3.oracle.is_answer). Arm 0 is checked against the
radius tool's committed oracle (results/evaluation/class3-radius/exp1/oracle_per_molecule.parquet).

  python -I rankers/class3_isdbref/oracle.py     # build/isdbref/oracle_arm1.parquet, oracle_arm0.parquet, oracle.json
"""
from __future__ import annotations

import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.class3_isdbref import BUILD, K_ISDB, ROOT, cpus  # noqa: E402

RADIUS = ROOT / "results" / "evaluation" / "class3-radius" / "exp1"
CONDS = (("exact", None), ("r0.7", 0.7))
_X: dict = {}


def _mass_chunk(smiles: list) -> list:
    from predict.class3.generate import Generator
    g = Generator.__new__(Generator)
    g._parsed = {}
    out = []
    for s in smiles:
        p = Generator.parsed(g, s)
        out.append(p[1] if p is not None else np.nan)
    return out


def isdb_structures(processes: int) -> pd.DataFrame:
    """One row per ISDB metric key: key, smiles (representative record), exact mass (the generator's parse), fp row,
    hidden under tier 1's class 3."""
    path = BUILD / "isdb_structures.parquet"
    if path.exists():
        return pd.read_parquet(path)
    from rankers.class3_isdbref.hiding import class3_hidden_rows, hidden_keys
    from rankers.class3_isdbref.references import Refs
    refs = Refs()
    hid = class3_hidden_rows(refs.molecule_key, refs.ik14, hidden_keys(1))
    hidden_key = set(refs.molecule_key[hid])
    keys = sorted(refs.key_smiles)
    smiles = [refs.key_smiles[k] for k in keys]
    chunks = [smiles[i:i + 2000] for i in range(0, len(smiles), 2000)]
    with get_context("spawn").Pool(processes) as pool:
        mass = [m for part in pool.map(_mass_chunk, chunks) for m in part]
    d = pd.DataFrame({"key": keys, "smiles": smiles, "exact_mass": mass, "fp_row": [refs.key_row[k] for k in keys],
                      "hidden_t1_class3": [k in hidden_key for k in keys]})
    d.to_parquet(path, index=False)
    return d


def _init() -> None:
    import benchmark.class3_radius.oracle as RO
    from rankers.class3_isdbref.references import FPS
    RO._init()
    s = pd.read_parquet(BUILD / "isdb_structures.parquet")
    s = s[~s["hidden_t1_class3"] & s["exact_mass"].notna() & ~s["smiles"].str.contains(".", regex=False)].sort_values(["exact_mass", "key"], kind="stable")
    fp = np.load(FPS)
    _X.update(RO=RO, isdb=s.reset_index(drop=True), isdb_mass=s["exact_mass"].to_numpy(), isdb_fp=fp[s["fp_row"].to_numpy()])


def _work(job: tuple) -> list[dict]:
    from benchmark.class3_radius.core import Condition, hidden
    from predict.class3.generate import TOL_PPM, Relative
    from predict.scorers.analogue import fingerprint, tanimoto
    from rankers.class3.oracle import is_answer
    W, RO = _X["RO"]._W, _X["RO"]
    mid, smiles, mass = job
    M = float(mass)
    tol = TOL_PPM * 1e-6 * M
    qfp = fingerprint(smiles)
    # the library side: benchmark/class3_radius/oracle.py's _work
    rows = set()
    for dm in W["dms"]:
        lo, hi = np.searchsorted(W["lib_mass"], [M - dm - tol, M - dm + tol])
        rows.update(range(lo, hi))
    rows = np.array(sorted(rows), np.int64)
    T = np.zeros(0)
    if len(rows) and qfp is not None:
        fr = W["lib_fp_row"][rows]
        ok = fr >= 0
        rows, fr = rows[ok], fr[ok]
        if len(rows):
            T = tanimoto(qfp[None, :], W["fps"][fr])[0]
            sel = np.flatnonzero(T >= RO.MIN_TANIMOTO)
            sel = sel[np.lexsort((rows[sel], -T[sel]))]
            rows, T = rows[sel], T[sel]
    else:
        rows = np.zeros(0, np.int64)
    # the ISDB side
    irows = set()
    for dm in W["dms"]:
        lo, hi = np.searchsorted(_X["isdb_mass"], [M - dm - tol, M - dm + tol])
        irows.update(range(lo, hi))
    irows = np.array(sorted(irows), np.int64)
    TI = np.zeros(0)
    if len(irows) and qfp is not None:
        TI = tanimoto(qfp[None, :], _X["isdb_fp"][irows])[0]
        s = np.flatnonzero(TI >= RO.MIN_TANIMOTO)
        ikeys = _X["isdb"]["key"].to_numpy(object)[irows[s]]
        s = s[np.lexsort((ikeys, -TI[s]))]
        irows, TI = irows[s], TI[s]
    else:
        irows = np.zeros(0, np.int64)
    out = []
    lib = W["lib"]
    for name, t in CONDS:
        cond = Condition(name, t)
        h = hidden(cond, T, np.zeros(len(T), bool)) if len(rows) else np.zeros(0, bool)
        keep = np.flatnonzero(~h)[:RO.MAX_RELATIVES]
        rels = [Relative(lib.at[int(rows[j]), "molecule_key"], lib.at[int(rows[j]), "smiles"], i + 1, float(T[j])) for i, j in enumerate(keep)]
        res = {}
        for arm in (0, 1):
            rr = list(rels)
            n_isdb = 0
            if arm == 1 and len(irows):
                have = {r.key for r in rels}
                hi_ = hidden(cond, TI, np.zeros(len(TI), bool))
                for j in np.flatnonzero(~hi_):
                    if n_isdb >= K_ISDB:
                        break
                    k = _X["isdb"].at[int(irows[j]), "key"]
                    if k in have:
                        continue
                    rr.append(Relative(k, _X["isdb"].at[int(irows[j]), "smiles"], len(rels) + n_isdb + 1, float(TI[j])))
                    n_isdb += 1
            cands = W["gen"].candidates(M, rr, pairs=True)
            hit = next((c for c in cands if is_answer(c.smiles, smiles)), None)
            isdb_keys = {r.key for r in rr[len(rels):]}
            res[arm] = {"molecule_id": mid, "condition": name, "arm": arm, "n_relatives": len(rr), "n_isdb": n_isdb, "n_candidates": len(cands),
                        "reached": hit is not None,
                        "reached_isdb_only": bool(hit is not None and all(p[1] in isdb_keys for p in hit.provenance))}
        out += [res[0], res[1]]
    return out


def main() -> None:
    from benchmark.class3_radius.oracle import oracle_library
    from benchmark.class3_radius.structures import answers_t1
    from rankers.common import git_commit
    t0 = time.time()
    oracle_library()
    isdb_structures(cpus())
    ans = answers_t1()
    jobs = list(zip(ans["molecule_id"], ans["smiles"], ans["exact_mass"]))
    rows = []
    with get_context("spawn").Pool(cpus(), initializer=_init) as pool:
        for part in pool.imap(_work, jobs, chunksize=2):
            rows.extend(part)
    d = pd.DataFrame(rows)
    d[d["arm"] == 1].drop(columns=["arm"]).to_parquet(BUILD / "oracle_arm1.parquet", index=False)
    d0 = d[d["arm"] == 0].drop(columns=["arm"])
    d0.to_parquet(BUILD / "oracle_arm0.parquet", index=False)
    ref = pd.read_parquet(RADIUS / "oracle_per_molecule.parquet")
    chk = {}
    for name, _ in CONDS:
        a = d0[d0["condition"] == name].set_index("molecule_id")["reached"]
        b = ref[ref["condition"] == name].set_index("molecule_id")["reached"].reindex(a.index)
        chk[name] = {"arm0_reached": int(a.sum()), "radius_reached": int(b.sum()), "molecules_differ": int((a != b).sum())}
    rec = {"git_commit": git_commit(), "molecules": len(jobs), "k_isdb": K_ISDB, "arm0_vs_radius_oracle": chk, "seconds": round(time.time() - t0, 1)}
    (BUILD / "oracle.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
