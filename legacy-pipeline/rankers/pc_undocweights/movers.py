"""pc-undocweights: how the candidate's class-2 reading moved on the public notebook's comparison sets.

The 52 molecules where the public notebook is first and P is not, and the 123 where P is first and it is not
(results/gap/public/per_molecule.csv: their_rank, our_rank; 0 = beyond 25 or absent), read from the quick screen's
per-molecule class2_A / class2_B records (candidate against the base arm). Bootstrap over molecules, 2,000, seed 0.

  python -I rankers/pc_undocweights/movers.py --eval build/quickscreen/undocweights/evaluation/result.json --out FILE
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    r = json.loads(Path(a.eval).read_text())
    pm = pd.concat([pd.DataFrame(r["per_molecule"][g]).assign(group=g) for g in ("class2_A", "class2_B")])
    pm["molecule_id"] = pm.molecule_id.astype(str)
    pub = pd.read_csv(ROOT / "results/gap/public/per_molecule.csv", dtype={"molecule_id": str, "refs": str})
    sets = {"notebook_first_P_not": pub[(pub.their_rank == 1) & (pub.our_rank != 1)],
            "P_first_notebook_not": pub[(pub.our_rank == 1) & (pub.their_rank != 1)]}
    rng = np.random.default_rng(0)
    out = {"what": "class-2 reading (class2_A / class2_B by would-be) of the candidate against the base arm on the public comparison sets",
           "source": str(a.eval)}
    for name, s in sets.items():
        j = s[["molecule_id", "would_be", "refs"]].merge(pm, on="molecule_id", how="left")
        j = j[j.group == "class2_" + j.would_be]
        d = (j.candidate_rr - j.baseline_rr).to_numpy()
        boots = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
        rec = {"n_set": int(len(s)), "n_read": int(len(j)), "base_mrr": round(float(j.baseline_rr.mean()), 4),
               "candidate_mrr": round(float(j.candidate_rr.mean()), 4), "delta": round(float(d.mean()), 4),
               "ci95": [round(float(np.quantile(boots, 0.025)), 4), round(float(np.quantile(boots, 0.975)), 4)],
               "better": int((d > 0).sum()), "worse": int((d < 0).sum()),
               "base_top1": int((j.baseline_rank == 1).sum()), "candidate_top1": int((j.candidate_rank == 1).sum())}
        r0 = j[j.refs == "0"]
        rec["refs0"] = {"n": int(len(r0)), "delta": round(float((r0.candidate_rr - r0.baseline_rr).mean()), 4) if len(r0) else None,
                        "better": int((r0.candidate_rr > r0.baseline_rr).sum()), "worse": int((r0.candidate_rr < r0.baseline_rr).sum())}
        out[name] = rec
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
