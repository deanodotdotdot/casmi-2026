"""frag2's single-feature readings (results/rankers/frag2/README.md, "Feature choices"): every column of
predict/scorers/frag2.py computed on one condition of a candidate table under several settings of the module's
constants, each read alone as an order: MRR among the answer's same-formula rivals (ties by S4's position, as
rankers/report.py reads it), the within-group AUC (the chance the answer beats a random rival, ties half), MRR@25 over
the 100, and, in S5's near misses, the share preferring the answer and S5's first guess.

  .venv/bin/python -I rankers/frag2/explore.py --tier 2 --out results/rankers/frag2/explore_t2.json
  .venv/bin/python -I rankers/frag2/explore.py --tier 1 --would-be A B --out results/rankers/frag2/explore_t1.json

The settings are fitted on tier 2 and read on tier 1 (the project's rule): choose on the tier-2 file.
"""
from __future__ import annotations

import os
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.common import answers, candidate_table, dump, git_commit, key_smiles, log, raw_rows, s5_scores  # noqa: E402
from rankers.report import order_rank, per_molecule, r4, within_formula  # noqa: E402

R1 = {"TOL_PPM": 15.0, "TOL_DA": 0.01, "SHIFTS": np.arange(-2, 3)}  # round 1's starting point (the first draft's constants)
R2 = {"TOL_PPM": 10.0, "TOL_DA": 0.005, "SHIFTS": np.arange(-2, 3)}
SETTINGS = {  # name -> constants of predict/scorers/frag2.py; round 1 (explore_t2_v1.json), round 2 (explore_t2_v2.json), chosen
    "default": R1,
    "tol20ppm": {**R1, "TOL_PPM": 20.0},
    "tol10ppm": {**R1, "TOL_PPM": 10.0, "TOL_DA": 0.005},
    "peaks20": {**R1, "MAX_PEAKS": 20},
    "peaks80": {**R1, "MAX_PEAKS": 80, "FLOOR": 0.001},
    "kind_flat": {**R1, "KIND_WEIGHT": {1: 1.0, 2: 1.0, 3: 1.0}},
    "ring_half": {**R1, "KIND_WEIGHT": {1: 1.0, 2: 0.5, 3: 0.5}},
    "shift_strict": {**R1, "SHIFT_WEIGHT": {0: 1.0, 1: 0.5, 2: 0.25}},
    "shift_pm1": {**R1, "SHIFTS": np.arange(-1, 2)},
    # round 2: the 10 ppm / 5 mDa tolerance with the shift and kind weights around round 1's best
    "r2_base": R2,
    "r2_pm1": {**R2, "SHIFTS": np.arange(-1, 2)},
    "r2_kind3_quarter": {**R2, "KIND_WEIGHT": {1: 1.0, 2: 1.0, 3: 0.25}},
    "r2_shift2_quarter": {**R2, "SHIFT_WEIGHT": {0: 1.0, 1: 1.0, 2: 0.25}},
    # the module's constants as shipped (r2_pm1's), with the final columns
    "chosen": {},
}


def auc_within(df: pd.DataFrame, col: str) -> float:
    """Mean over molecules of P(answer > a same-formula rival) by `col` (ties and NaN against a value count half; NaN
    against NaN half)."""
    out = []
    for mid, g in df.groupby("molecule_id", sort=False):
        a = g[g["is_answer"]]
        if a.empty:
            continue
        comp = a["composition"].iloc[0]
        r = g[(g["composition"] == comp) & ~g["is_answer"]]
        if r.empty:
            continue
        va = a[col].to_numpy(np.float64).max() if a[col].notna().any() else np.nan
        vr = r[col].to_numpy(np.float64)
        if np.isnan(va):
            out.append(0.5 * 1.0 if np.isnan(vr).all() else 0.5 * np.isnan(vr).mean())
            continue
        vr = np.where(np.isnan(vr), -np.inf, vr)
        out.append(float(np.mean((va > vr) + 0.5 * (va == vr))))
    return float(np.mean(out)) if out else float("nan")


def read(df: pd.DataFrame, cols: list[str], ids: list[str], lower: set) -> dict:
    df = df.sort_values(["molecule_id", "position"], kind="stable").reset_index(drop=True)
    df["mol"] = pd.factorize(df["molecule_id"])[0]
    ranks = {"s5": order_rank(df, "s5")}
    for c in cols:
        ranks[c] = order_rank(df, c, c not in lower)
    pm = per_molecule(df, ranks, ids)
    top = df[ranks["s5"] == 1].set_index("molecule_id")
    ans = df[df["is_answer"]].drop_duplicates("molecule_id").set_index("molecule_id")
    miss = [m for m in ids if m in ans.index and pm.loc[m, "s5_rank"] != 1]
    same = np.array([top.loc[m, "composition"] == ans.loc[m, "composition"] for m in miss], bool)
    out = {"n": len(ids), "near_misses": len(miss), "near_misses_same_formula": r4(same.mean()) if miss else None}
    # the hard pairs: (answer, a same-formula rival S5 puts above it), every such pair of every molecule
    s5r = ranks["s5"]
    comp_a = df["molecule_id"].map(ans["composition"]).to_numpy()
    s5_ans = pd.Series(np.where(df["is_answer"], s5r, 10**9), index=df["molecule_id"]).groupby(level=0).min()
    above = (~df["is_answer"].to_numpy(bool)) & (df["composition"].to_numpy() == comp_a) & (s5r < df["molecule_id"].map(s5_ans).to_numpy())
    pair_rival = np.flatnonzero(above)
    ans_row = df[df["is_answer"]].drop_duplicates("molecule_id").reset_index().set_index("molecule_id")["index"]
    pair_ans = df["molecule_id"].iloc[pair_rival].map(ans_row).to_numpy()
    out["hard_pairs"] = int(len(pair_rival))
    for c in ["s5"] + cols:
        higher = c not in lower
        wf = within_formula(df, c, higher)
        d = {"mrr": r4(pm[c + "_rr"].mean()), "within_formula_mrr": r4(wf.mean()), "within_formula_top1": r4((wf == 1).mean()),
             "auc_within": r4(auc_within(df, c) if higher else 1 - auc_within(df, c))}
        if miss and c != "s5":
            va, vt = ans.loc[miss, c].to_numpy(np.float64), top.loc[miss, c].to_numpy(np.float64)
            if not higher:
                va, vt = -va, -vt
            nan = np.isnan(va) | np.isnan(vt)
            d["near_miss_prefers_answer"] = r4(np.mean(~nan & (va > vt)))
            d["near_miss_prefers_s5"] = r4(np.mean(~nan & (va < vt)))
        if len(pair_rival) and c != "s5":
            v = df[c].to_numpy(np.float64)
            va, vr = v[pair_ans], v[pair_rival]
            if not higher:
                va, vr = -va, -vr
            nan = np.isnan(va) | np.isnan(vr)
            d["hard_pairs_prefers_answer"] = r4(np.mean(~nan & (va > vr)))
            d["hard_pairs_prefers_rival"] = r4(np.mean(~nan & (va < vr)))
        out[c] = d
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tier", type=int, choices=(1, 2), required=True)
    ap.add_argument("--condition", default="class2")
    ap.add_argument("--would-be", nargs="+", default=None, help="tier 1: the would-be groups to keep (A B)")
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import predict.scorers.frag2 as F
    t0 = time.time()
    df = candidate_table(a.tier)
    df = df[df["condition"] == a.condition]
    ids = sorted(df["molecule_id"].unique())
    if a.would_be:
        wb = answers(a.tier)["would_be"]
        ids = [m for m in ids if wb.get(m) in set(a.would_be)]
    if a.limit:
        ids = ids[:a.limit]
    df = df[df["molecule_id"].isin(set(ids))].copy()
    df["s5"] = s5_scores(df)
    df = df.sort_values(["molecule_id", "position"], kind="stable").reset_index(drop=True)
    smiles = key_smiles()
    rows = raw_rows(a.tier)
    groups = [(mid, g.index.to_numpy(), [smiles[k] for k in g["candidate_key"]]) for mid, g in df.groupby("molecule_id", sort=False)]
    scorer = F.Frag2Scorer()
    scorer.ensure([s for _, _, ss in groups for s in ss], a.processes, log)
    defaults = {k: getattr(F, k) for s in SETTINGS.values() for k in s}
    doc = {"tier": a.tier, "condition": a.condition, "would_be": a.would_be, "molecules": len(ids), "git_commit": git_commit(), "settings": {}}
    for name in a.settings:
        for k, v in defaults.items():
            setattr(F, k, v)
        for k, v in SETTINGS[name].items():
            setattr(F, k, v)
        t = time.time()
        X = np.full((len(df), len(F.COLUMNS)), np.nan)
        for mid, idx, ss in groups:
            X[idx] = F.molecule_features([scorer.structs[s] for s in ss], F.spectra_of(rows.get(mid)))
        d = df.copy()
        d[list(F.COLUMNS)] = X
        cols = list(F.COLUMNS) + ["frag_explained_mean"]
        lower = {c for c in cols if c.endswith("_rank")}
        res = read(d, cols, ids, lower)
        res["seconds"] = round(time.time() - t, 1)
        doc["settings"][name] = {"constants": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in SETTINGS[name].items()}, "reading": res}
        log(f"{name}: {res['seconds']} s; " + ", ".join(f"{c} wf {res[c]['within_formula_mrr']} auc {res[c]['auc_within']}"
                                                         for c in ("s5", "frag_explained_mean", "frag2_explained", "frag2_weighted", "frag2_disc",
                                                                   "frag2_llr", "frag2_precision", "frag2_cover", "frag2_loss_nb")))
    doc["seconds"] = round(time.time() - t0, 1)
    dump(doc, Path(a.out))


if __name__ == "__main__":
    main()
