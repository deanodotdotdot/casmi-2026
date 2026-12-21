"""The checks behind the scorer's definition (results/rankers/formula/README.md, "The scorer"), read on the pool and on
the training tier only (tier 2; nothing of tier 1 or CASMI):

  .venv/bin/python -I rankers/formula/explore.py      # -> results/rankers/formula/explore.json

- `composition`: predict.formula.composition against RDKit's (predict.adjust.composition) on 6 seeded row groups of the
  pool, 20,000 seeded rows each: the rows that differ, the rows RDKit refuses, and the microseconds per row of each.
- `tier2`: on 800 seeded molecules of tier 2's regrouped `_top300` table (build/merge/rerank_t2_retier_resample_top300.parquet,
  S1's training lists): the median share of S4's first 300 rows that hold the answer's composition; and, per variant of
  the space or the tolerance, for each score the share of molecules whose answer formula is first among the first 300's
  formulas (`first`) and the mean share of the other-formula rows S4 places above the answer whose formula scores below
  the answer's (`beats`): the definition as shipped, without the RDBE ceiling, without the ratio rule, at 3 mDa / 5 ppm.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.common import ROOT, git_commit, log  # noqa: E402

OUT = ROOT / "results" / "rankers" / "formula" / "explore.json"


def composition_check(groups: int = 6, rows: int = 20_000, seed: int = 0) -> dict:
    import pyarrow.parquet as pq
    from predict.adjust import composition as rd
    from predict.formula import composition
    f = pq.ParquetFile(ROOT / "build" / "pool" / "pool.parquet")
    rng = np.random.default_rng(seed)
    smi = []
    for g in rng.choice(f.num_row_groups, groups, replace=False):
        t = f.read_row_group(int(g), columns=["smiles"])
        smi += t.column("smiles").take(rng.choice(t.num_rows, rows, replace=False)).to_pylist()
    t0 = time.time()
    a = [composition(s) for s in smi]
    t1 = time.time()
    b = [rd(s) for s in smi]
    t2 = time.time()
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    return {"rows": len(smi), "differ": len(diff), "rdkit_none": int(sum(y is None for y in b)),
            "differ_where_rdkit_parses": int(sum(b[i] is not None for i in diff)), "string_us_per_row": round(1e6 * (t1 - t0) / len(smi), 1),
            "rdkit_us_per_row": round(1e6 * (t2 - t1) / len(smi), 1)}


def tier2(n: int = 800, seed: int = 1) -> dict:
    from predict import formula as F
    from predict.search import neutral_mass
    from ranker import BENCHMARK_BUILD
    from ranker.score import load_queries
    t = pd.read_parquet(ROOT / "build" / "merge" / "rerank_t2_retier_resample_top300.parquet", columns=["molecule_id", "composition", "is_answer", "position"])
    q = load_queries(BENCHMARK_BUILD / "tier2_queries.parquet")
    ids = set(np.random.default_rng(seed).choice(sorted(t["molecule_id"].unique()), n, replace=False))
    data, share = [], []
    for mid, g in t[t["molecule_id"].isin(ids)].groupby("molecule_id"):
        if not g["is_answer"].any():
            continue
        specs = q[mid]
        m0 = float(np.median([neutral_mass(s["precursor"], s["adduct"]) for s in specs]))
        acomp = g[g["is_answer"]]["composition"].iloc[0]
        share.append(float((g["composition"] == acomp).mean()))
        data.append((g, [(s["mz"], s["it"], s["precursor"], s["adduct"]) for s in specs], m0, acomp))

    def run() -> dict:
        res = []
        for g, specs, m0, acomp in data:
            comps = sorted(set(c for c in g["composition"] if c))
            if len(comps) < 2:
                continue
            sc = F.formula_scores([(c, F.hydrogens(c, m0)) for c in comps], F.spectra_of_specs(specs))
            ai = comps.index(acomp)
            apos = g[g["is_answer"]]["position"].min()
            above = g[(g["composition"] != acomp) & (g["position"] < apos)]
            ci = above["composition"].map(dict(zip(comps, range(len(comps))))).to_numpy()
            r = {}
            for j, nm in enumerate(F.SCORES):
                v = sc[:, j]
                r[f"{nm}_first"] = float(1 + (v > v[ai]).sum() == 1) if not np.isnan(v[ai]) else np.nan
                r[f"{nm}_beats"] = float((v[ci] < v[ai]).mean()) if len(ci) and not np.isnan(v[ai]) else np.nan
            res.append(r)
        d = pd.DataFrame(res)
        return {"molecules_with_two_formulas": int(len(d)), **{k: round(float(v), 3) for k, v in d.mean().items()}}

    saved = (dict(F.RATIO), F.OTHER, dict(F.RDBE_MAX), F.TOL_DA, F.TOL_PPM)

    def reset():
        F.RATIO, F.OTHER, F.RDBE_MAX, F.TOL_DA, F.TOL_PPM = dict(saved[0]), saved[1], dict(saved[2]), saved[3], saved[4]
        F._SPACE.clear()

    out = {"molecules": len(data), "sample": {"n": n, "seed": seed}, "answer_composition_share_of_first_300": {
        "median": round(float(np.median(share)), 3), "p25": round(float(np.percentile(share, 25)), 3), "p75": round(float(np.percentile(share, 75)), 3)}}
    variants = {"shipped": lambda: None,
                "without_the_rdbe_ceiling": lambda: F.RDBE_MAX.update({k: 1e6 for k in F.RDBE_MAX}),
                "without_the_ratio_rule": lambda: (F.RATIO.update({k: (99, 99) for k in F.RATIO}), setattr(F, "OTHER", (99, 99))),
                "tolerance_3mDa_5ppm": lambda: (setattr(F, "TOL_DA", 0.003), setattr(F, "TOL_PPM", 5.0))}
    out["variants"] = {}
    for name, apply in variants.items():
        reset()
        apply()
        F._SPACE.clear()
        t0 = time.time()
        out["variants"][name] = run()
        log(f"{name}: {out['variants'][name]} ({time.time() - t0:.0f} s)")
    reset()
    return out


def main() -> None:
    doc = {"git_commit": git_commit(), "composition": composition_check()}
    log(f"composition: {doc['composition']}")
    doc["tier2"] = tier2()
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    log(f"wrote {OUT}")


if __name__ == "__main__":
    main()
