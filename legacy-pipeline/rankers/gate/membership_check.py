"""Fix 2's verification (results/rankers/gate/rules.md): without a prior column, is there any membership left to learn?
On tier 1's would-be-B dev molecules (GLACIER-clean), the answer's row in the plain class-2 table (its answer a tier-A
row through the library flag) against the same key's row in the regrouped table (counts kept: the answer moved to tier
B): the spectral export's 81 columns compared one by one, the spectral margin of both rows, and where the answer sits in
each list (in S4's first 300, in GLACIER's first 100, its rank by the spectral margin among the list's rows). If the
columns are equal, the spectral model scores the retiered answer exactly as the plain one, and what differs between the
two readings is the list around it (S4's first 300 change when the answer moves to tier B), not the answer. Light: the
class-2 rows of a few hundred molecules.

  .venv/bin/python -I rankers/gate/membership_check.py --spectral build/rankers/gate/models/rerank_model_spectral_top300.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.common import BUILD, MERGE_BUILD, RESULTS, dump, git_commit, read_ids  # noqa: E402

KEY = ["condition", "molecule_id", "candidate_key"]


def rows(table: str, ids: list[str], features: list[str], scorers: list[str]) -> pd.DataFrame:
    from predict.rerank import FEATURES
    from predict.scorers import load
    flt = [("condition", "==", "class2"), ("molecule_id", "in", ids)]
    feats = [f for f in features if f in FEATURES]
    df = pd.read_parquet(MERGE_BUILD / f"rerank_{table}.parquet", columns=KEY + ["position", "is_answer", "tier_b"] + [f for f in feats if f != "tier_b"], filters=flt)
    for s in scorers:
        cols = [c for c in load(s).columns if c in features]
        sc = pd.read_parquet(BUILD / s / f"scores_{table}.parquet", columns=KEY + cols, filters=flt)
        df = df.merge(sc, on=KEY, how="left")
    df["molecule_id"] = df["molecule_id"].astype(str)
    return df


def main() -> None:
    from predict.gate import FIRST
    from predict.rerank import TreeModel
    from rankers.realistic import dev_mask, group_masks
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--spectral", required=True)
    ap.add_argument("--keep-ids", default=str(BUILD / "regroup" / "dev_glacier_clean.txt"))
    a = ap.parse_args()
    m = TreeModel.read(a.spectral)
    feats = list(m.features)
    scorers = list(m.doc["meta"]["scorers"])
    keep = read_ids(a.keep_ids)
    from rankers.common import answers
    ans = answers(1)
    t1 = np.array([i for i in sorted(keep) if i in ans.index])  # the keep file's tier-1 molecules
    wb = group_masks(t1)["would-be B"] & dev_mask(t1)
    mols = list(t1[wb])
    plain, reg = rows("t1_top300", mols, feats, scorers), rows("t1_retier_top300", mols, feats, scorers)
    for df in (plain, reg):
        df["margin"] = m.raw(df[feats].to_numpy(np.float64)).astype(np.float64)
        df["spectral_rank"] = df.groupby("molecule_id")["margin"].rank(ascending=False, method="min")
    pa_ = plain[plain["is_answer"]].sort_values(["molecule_id", "position"]).groupby("molecule_id").head(1)
    ra_ = reg[reg["is_answer"]].sort_values(["molecule_id", "position"]).groupby("molecule_id").head(1)
    both = pa_.merge(ra_, on=["molecule_id", "candidate_key"], suffixes=("_plain", "_reg"))
    same = {}
    for f in feats:
        x, y = both[f + "_plain"].to_numpy(np.float64), both[f + "_reg"].to_numpy(np.float64)
        eq = (x == y) | (np.isnan(x) & np.isnan(y))
        same[f] = int(eq.sum())
    diffcols = {f: len(both) - v for f, v in same.items() if v < len(both)}
    maxdiff = {}
    for f in diffcols:
        x, y = both[f + "_plain"].to_numpy(np.float64), both[f + "_reg"].to_numpy(np.float64)
        d = np.abs(x - y)
        maxdiff[f] = {"to_or_from_nan": int((np.isnan(x) ^ np.isnan(y)).sum()), "max_abs_where_both_defined": float(np.nanmax(d)) if (~np.isnan(d)).any() else None}
    allsame = np.ones(len(both), bool)
    for f in feats:
        x, y = both[f + "_plain"].to_numpy(np.float64), both[f + "_reg"].to_numpy(np.float64)
        allsame &= (x == y) | (np.isnan(x) & np.isnan(y))
    dm = both["margin_reg"] - both["margin_plain"]
    doc = {"spectral": a.spectral, "git_commit": git_commit(), "molecules": len(mols),
           "answer_in_plain_first_300": int(pa_["molecule_id"].nunique()), "answer_in_regrouped_first_300": int(ra_["molecule_id"].nunique()),
           "answer_in_both": len(both), "answer_within_first_100": {"plain": int((pa_["position"] <= FIRST).sum()), "regrouped": int((ra_["position"] <= FIRST).sum())},
           "answer_tier_b": {"plain": float(pa_["tier_b"].mean()), "regrouped": float(ra_["tier_b"].mean())},
           "answer_s4_position_median": {"plain": float(pa_["position"].median()), "regrouped": float(ra_["position"].median())},
           "answers_with_all_81_columns_equal": int(allsame.sum()), "columns_differing": {f: n for f, n in sorted(diffcols.items(), key=lambda x: -x[1])}, "columns_differing_detail": maxdiff,
           "margin_difference": {"equal": int((dm.abs() == 0).sum()), "median_abs": round(float(dm.abs().median()), 6), "max_abs": round(float(dm.abs().max()), 6)},
           "answer_spectral_rank_median": {"plain": float(both["spectral_rank_plain"].median()), "regrouped": float(both["spectral_rank_reg"].median())},
           "answer_spectral_rank_1": {"plain": int((both["spectral_rank_plain"] == 1).sum()), "regrouped": int((both["spectral_rank_reg"] == 1).sum())},
           "list_rows_median": {"plain": float(plain.groupby("molecule_id").size().median()), "regrouped": float(reg.groupby("molecule_id").size().median())}}
    dump(doc, RESULTS / "gate" / "membership_check.json")
    print(doc)


if __name__ == "__main__":
    main()
