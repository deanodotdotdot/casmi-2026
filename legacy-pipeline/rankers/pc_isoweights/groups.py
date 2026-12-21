"""pc-isoweights: how the public comparison's groups moved (candidate minus the quick-screen base, class-2 ordinary).

Reads the quick-screen read's per-molecule class-2 reciprocal ranks (class2_A and class2_B of
evaluation/result.json, together the 609 GLACIER-clean dev molecules) and splits them by the group of
results/public_compare/per_molecule.csv ("theirs 1st only" = the 52 where the public notebook is first and P is not,
"ours 1st only" = the 123 where P is first and the notebook is not). Bootstrap over molecules, 2,000 resamples, seed 0.

  python -I rankers/pc_isoweights/groups.py --fit build/quickscreen/isoweights --out results/pc/isoweights/groups.json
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
    ap.add_argument("--fit", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = json.loads((Path(a.fit) / "evaluation/result.json").read_text())
    rows = [dict(r, group_eval=g) for g in ("class2_A", "class2_B") for r in res["per_molecule"][g]]
    pm = pd.DataFrame(rows)
    assert not pm.molecule_id.duplicated().any()
    cmp_ = pd.read_csv(ROOT / "results/public_compare/per_molecule.csv", usecols=["molecule_id", "group", "refs"])
    df = cmp_.merge(pm, on="molecule_id", how="inner", validate="one_to_one")
    assert len(df) == len(cmp_) == 609, (len(df), len(cmp_))
    rng = np.random.default_rng(0)
    out = {"what": "class-2 ordinary reciprocal rank, candidate (isoweights) minus quick-screen base, by public_compare group",
           "source": str(Path(a.fit) / "evaluation/result.json"), "bootstrap": {"resamples": 2000, "seed": 0}, "groups": {}}
    for name, g in list(df.groupby("group")) + [("refs 0 (all groups)", df[df.refs.astype(str) == "0"])]:
        d = (g.candidate_rr - g.baseline_rr).to_numpy()
        boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        out["groups"][name] = {
            "n": len(g), "base_mrr": round(g.baseline_rr.mean(), 4), "candidate_mrr": round(g.candidate_rr.mean(), 4),
            "delta": round(d.mean(), 4), "ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
            "better": int((d > 0).sum()), "worse": int((d < 0).sum()),
            "base_first": int((g.baseline_rank == 1).sum()), "candidate_first": int((g.candidate_rank == 1).sum())}
    Path(a.out).write_text(json.dumps(out, indent=1))
    for k, v in out["groups"].items():
        print(f"{k:22s} n {v['n']:3d}  base {v['base_mrr']:.4f}  cand {v['candidate_mrr']:.4f}  delta {v['delta']:+.4f} "
              f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]  better/worse {v['better']}/{v['worse']}  first {v['base_first']}->{v['candidate_first']}")


if __name__ == "__main__":
    main()
