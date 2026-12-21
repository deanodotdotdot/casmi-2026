"""pc-undocweights: the per-molecule training weights of the quick screen (public-comparison round, 7 November 2026).

Weight 3.0 for every tier-2 training molecule whose class-2 ordinary list (the bundle's candidates_t2_ordinary,
condition class2) holds, within s4_rank <= 25, a candidate of the answer's composition other than the answer with a
pop strictly greater than the answer's; 1.0 otherwise. The answer is read through is_answer on tier 2 only, for this
weighting. Writes the weights parquet and a counts JSON.

  python -I rankers/pc_undocweights/weights.py --out build/pc_undocweights
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.quickscreen import BUNDLE  # noqa: E402

UP, TOP = 3.0, 25


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    train = {l.strip() for l in (BUNDLE / "policy/train_ids.txt").read_text().splitlines() if l.strip()}
    excl = {l.strip() for l in (BUNDLE / "policy/train_exclude_ids.txt").read_text().splitlines() if l.strip()}
    d = pd.read_parquet(BUNDLE / "candidates_t2_ordinary/candidates.parquet",
                        columns=["condition", "molecule_id", "candidate_key", "s4_rank", "pop", "composition", "is_answer"])
    d = d[d.condition == "class2"]
    d = d[d.molecule_id.isin(train) & ~d.molecule_id.isin(excl)]
    ans = d[d.is_answer].drop_duplicates("molecule_id").set_index("molecule_id")
    mols = sorted(d.molecule_id.unique())
    top = d[(d.s4_rank <= TOP) & ~d.is_answer]
    top = top.join(ans[["composition", "pop", "s4_rank"]].rename(columns=lambda c: "ans_" + c), on="molecule_id", how="inner")
    rival = top[(top.composition == top.ans_composition) & (top["pop"] > top.ans_pop)]
    up = set(rival.molecule_id)
    w = pd.DataFrame({"molecule_id": mols, "weight": [UP if m in up else 1.0 for m in mols]})
    w.to_parquet(out / "weights.parquet", index=False)
    a_pop = ans["pop"]
    upm = sorted(up)

    def dist(s: pd.Series) -> dict:
        return {"n": int(len(s)), "pop0": int((s == 0).sum()), "mean": round(float(s.mean()), 4),
                "quantiles": {str(q): round(float(s.quantile(q)), 4) for q in (0.25, 0.5, 0.75, 0.9)}}

    rec = {"what": "pc-undocweights weights (rankers/pc_undocweights/weights.py)", "rule": f"{UP} if a same-composition non-answer with pop > answer's pop at s4_rank <= {TOP} in the class2 ordinary tier-2 list, else 1.0",
           "training_molecules": len(mols), "no_answer_in_list": int(len(set(mols) - set(ans.index))),
           "weighted_3": len(up), "weighted_1": len(mols) - len(up),
           "share_of_molecule_weight": round(UP * len(up) / (UP * len(up) + len(mols) - len(up)), 4),
           "answer_pop_weighted": dist(a_pop.reindex(upm)), "answer_pop_unweighted": dist(a_pop.drop(index=upm, errors="ignore")),
           "answer_s4_rank_weighted": {"rank1": int((ans.loc[upm, "s4_rank"] == 1).sum()), "le5": int((ans.loc[upm, "s4_rank"] <= 5).sum()),
                                       "le25": int((ans.loc[upm, "s4_rank"] <= 25).sum())},
           "answer_pop_hist_weighted": {k: int(v) for k, v in pd.cut(a_pop.reindex(upm), [-0.01, 0.0, 1.0, 2.0, 4.0, 8.0, np.inf],
                                                                  labels=["0", "(0,1]", "(1,2]", "(2,4]", "(4,8]", ">8"]).value_counts().sort_index().items()},
           "weights_file": str(out / "weights.parquet")}
    (out / "counts.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
