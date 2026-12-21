"""Where a glacier2 variant's paired differences against S1 come from (results/rankers/glacier2/README.md; information,
no rule): the per-molecule reciprocal-rank differences of the compare's readings (rankers/scope.py model_rr: each model on
the _top300 tier-1 tables, the GLACIER-clean dev molecules) split by what glacier2 adds for the molecule: a negative
spectrum, an [M+K]+ spectrum, or neither (positive [M+H]+-family / [M+Na]+ spectra only, where glacier2's columns
duplicate glacier's or pool them).

  .venv/bin/python -I rankers/glacier2/where.py --a combined3_regroup_top300_glacier2 --out results/rankers/glacier2/where_i.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", default="combined3_regroup_top300")
    ap.add_argument("--keep-ids", default=str(ROOT / "build" / "rankers" / "regroup" / "dev_glacier_clean.txt"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import rankers.realistic as RL
    from predict.scorers.glacier2._scorer import FAMILY
    from rankers import scope as SC
    from rankers.common import git_commit, raw_rows, read_ids
    keep = read_ids(a.keep_ids)
    SC.use_metric_keys()
    ia, ra, ira, rra, _ = SC.model_rr(a.a, 300, keep)
    ib, rb, irb, rrb, _ = SC.model_rr(a.b, 300, keep)
    rows = raw_rows(1)

    def kind(m):
        fams = {FAMILY.get(x) for x in rows[m]["adduct"]} if m in rows else set()
        return "negative" if "N" in fams else "K" if "K" in fams else "positive only"

    dev = RL.dev_mask(ia)
    g = RL.group_masks(ia)
    sets = {"class1, refs >= 1": (np.asarray(g["refs >= 1"]) & dev, "class1"), "class2, would-be A": (np.asarray(g["would-be A"]) & dev, "class2"),
            "class2, would-be B": (np.asarray(g["would-be B"]) & dev, "class2")}
    doc = {"a": a.a, "b": a.b, "keep_ids": a.keep_ids, "git_commit": git_commit(), "sets": {}}
    kinds = np.array([kind(m) for m in ia])
    for name, (mask, cond) in sets.items():
        d = ra[cond] - rb[cond]
        doc["sets"][name] = {k: {"n": int((mask & (kinds == k)).sum()), "mean_difference": round(float(d[mask & (kinds == k)].mean()), 4) if (mask & (kinds == k)).any() else None,
                                 "molecules_changed": int((np.abs(d[mask & (kinds == k)]) > 1e-12).sum())} for k in ("negative", "K", "positive only")}
    devr = RL.dev_mask(ira)
    kr = np.array([kind(m) for m in ira])
    d = rra - rrb
    doc["sets"]["regrouped, kept"] = {k: {"n": int((devr & (kr == k)).sum()), "mean_difference": round(float(d[devr & (kr == k)].mean()), 4) if (devr & (kr == k)).any() else None,
                                          "molecules_changed": int((np.abs(d[devr & (kr == k)]) > 1e-12).sum())} for k in ("negative", "K", "positive only")}
    Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc["sets"], indent=1))


if __name__ == "__main__":
    main()
