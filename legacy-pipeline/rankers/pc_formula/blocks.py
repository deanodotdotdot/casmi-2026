"""Formula-group aggregate columns for the quick screen (pc-formula, the public-comparison round, 7 November 2026).

Per list (condition, molecule_id), over the rows of the same `composition` (the group), from the candidates tables'
first-stage columns only:
  fg_n            the group's rows
  fg_share        fg_n over the list's rows
  fg_rank         1 + the list's groups whose best order_score is strictly above this group's
  fg_best_order   the group's best order_score minus the list's best (0 for the leading group)
  fg_best_ranker  the group's maximum ranker_z
  fg_best_frag    the group's maximum frag_explained_max
  fg_n_lib        the group's rows with lib_above_cutoff > 0 (over rows where it is not NaN; NaN if all are)
  fg_doc          log(1 + sum over the group of (exp(pop) - 1)), NaN where every pop of the group is NaN
NaN only where the inputs are NaN (and on rows without a composition). `is_answer` is never loaded; the values do not
depend on the row order (asserted: a shuffled copy gives the same block). In the two "resampled" tables the retiered
answers already carry a donor's counts in `pop` (the table's own donor, drawn from the whole 5 ppm window), so fg_doc
computed from `pop` as it stands inherits that substitution.

  python -I rankers/pc_formula/blocks.py --out build/pc_formula/blocks
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

INPUT = Path(os.environ.get("MASS_SPEC_INPUT_ROOT", Path(__file__).resolve().parents[2])).resolve()
BUNDLE = INPUT / "build/lab/bundles/9f91b972317fd6c8c057909cefd29318162ea3ce146cc2b46d38642dc58c23df"
TABLES = {
    "t2_ordinary": BUNDLE / "candidates_t2_ordinary/candidates.parquet",
    "t2_resampled": BUNDLE / "candidates_t2_resampled/candidates.parquet",
    "t1_ordinary": INPUT / "build/merge/rerank_t1_top300.parquet",
    "t1_kept": INPUT / "build/merge/rerank_t1_retier_top300.parquet",
    "t1_resampled": INPUT / "build/merge/rerank_t1_retier_resample_top300.parquet",
}
KEY = ["condition", "molecule_id", "candidate_key"]
READ = KEY + ["composition", "order_score", "ranker_z", "frag_explained_max", "lib_above_cutoff", "pop"]
COLUMNS = ["fg_n", "fg_share", "fg_rank", "fg_best_order", "fg_best_ranker", "fg_best_frag", "fg_n_lib", "fg_doc"]


def block(d: pd.DataFrame) -> pd.DataFrame:
    assert "is_answer" not in d.columns
    lst = ["condition", "molecule_id"]
    grp = lst + ["composition"]
    d = d.copy()
    has = d["composition"].notna() & (d["composition"].astype(str) != "")
    d["_lib"] = np.where(d["lib_above_cutoff"].isna(), np.nan, (d["lib_above_cutoff"] > 0).astype(float))
    d["_doc"] = np.expm1(d["pop"])
    list_n = d.groupby(lst, sort=False)["candidate_key"].transform("size").astype(float)
    list_best = d.groupby(lst, sort=False)["order_score"].transform("max")
    g = d[has].groupby(grp, sort=False)
    agg = g.agg(fg_n=("candidate_key", "size"), _best=("order_score", "max"), fg_best_ranker=("ranker_z", "max"),
                fg_best_frag=("frag_explained_max", "max"))
    agg["fg_n_lib"] = g["_lib"].sum(min_count=1)
    agg["_docsum"] = g["_doc"].sum(min_count=1)
    agg = agg.reset_index()
    agg["fg_rank"] = agg.groupby(lst, sort=False)["_best"].rank(method="min", ascending=False)
    agg["fg_doc"] = np.log1p(agg["_docsum"])
    out = d[KEY + grp[2:]].merge(agg, on=grp, how="left")
    assert len(out) == len(d)
    out["fg_n"] = out["fg_n"].astype(float)
    out["fg_share"] = out["fg_n"] / list_n.to_numpy()
    out["fg_best_order"] = out["_best"] - list_best.to_numpy()
    out = out[KEY + COLUMNS]
    for c in COLUMNS:
        out[c] = out[c].astype("float64")
        assert not np.isinf(out[c]).any(), c
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, path in TABLES.items():
        d = pd.read_parquet(path, columns=READ)
        assert not d.duplicated(KEY).any(), name
        b = block(d)
        # order independence: the same values from a shuffled copy
        s = block(d.sample(frac=1.0, random_state=1)).set_index(KEY).loc[b.set_index(KEY).index].reset_index()
        pd.testing.assert_frame_equal(b.reset_index(drop=True), s.reset_index(drop=True), check_exact=False, rtol=1e-12)
        b.to_parquet(out / f"{name}.parquet", index=False)
        print(name, len(b), "rows; no composition:", int(b["fg_n"].isna().sum()), "; NaN share:",
              {c: round(float(b[c].isna().mean()), 4) for c in COLUMNS}, flush=True)
        print(b[COLUMNS].describe().loc[["mean", "min", "max"]].round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
