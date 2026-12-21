"""Tier-2 out-of-fold readings of glacier2's stacked runs paired with S1's recipe retrained here (the control
combined3_regroup_top300_t6, whose trees equal S1's export; results/rankers/glacier2/README.md; information, no rule):
per condition, the 20/40/40 mix (0.2 class1 + 0.4 class2, class 3 at 0) and the regrouped lists (table 'retier'), the paired mean difference over the 699 (682) GLACIER-clean
tier-2 molecules with a 2,000-resample bootstrap interval (seed 0), split by whether the molecule has a negative
spectrum (glacier2's negative columns) or not. From rankers/stack.py's per-molecule out-of-fold reciprocal ranks
(build/rankers/glacier2/oof_<label>.parquet; the same GroupKFold folds for every run).

  .venv/bin/python -I rankers/glacier2/oof.py --out results/rankers/glacier2/oof_tier2.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OWN = ROOT / "build" / "rankers" / "glacier2"
CONTROL = "combined3_regroup_top300_t6"
RUNS = ("combined3_regroup_top300_glacier2", "combined3_regroup_top300_glacier2r")
MIX = {"class1": 0.2, "class2": 0.4}  # 20/40/40 of stack.py's record: 0.2 class1 + 0.4 class2 + 0.4 class 3 (0)


def ci(x, rng) -> list[float]:
    idx = rng.integers(0, len(x), (2000, len(x)))
    m = x[idx].mean(axis=1)
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from predict.scorers.glacier2._scorer import FAMILY
    from rankers.common import git_commit, raw_rows
    rows = raw_rows(2)
    neg = {m for m, r in rows.items() if any(FAMILY.get(x) == "N" for x in r["adduct"])}

    def table(label):
        d = pd.read_parquet(OWN / f"oof_{label}.parquet")
        d = d[d["model"] == "stacked"]
        d["molecule_id"] = d["molecule_id"].astype(str)
        return d.set_index(["table", "condition", "molecule_id"])["rr"]

    ctl = table(CONTROL)
    doc = {"control": CONTROL, "git_commit": git_commit(), "runs": {}}
    for run in RUNS:
        x = table(run)
        both = x.index.intersection(ctl.index)
        diff = (x[both] - ctl[both]).reset_index()
        out = {}
        for (tab, cond), g in diff.groupby(["table", "condition"]):
            rec = {}
            for name, mask in (("all", np.ones(len(g), bool)), ("with a negative spectrum", g["molecule_id"].isin(neg).to_numpy()),
                               ("without", ~g["molecule_id"].isin(neg).to_numpy())):
                v = g["rr"].to_numpy()[mask]
                rec[name] = {"n": int(mask.sum()), "difference": round(float(v.mean()), 4), "ci95": ci(v, np.random.default_rng(0))} if mask.any() else {"n": 0}
            out[f"{tab} {cond}"] = rec
        plain = diff[diff["table"] == "plain"].pivot(index="molecule_id", columns="condition", values="rr")
        mix = MIX["class1"] * plain["class1"] + MIX["class2"] * plain["class2"]
        rec = {}
        for name, mask in (("all", np.ones(len(mix), bool)), ("with a negative spectrum", mix.index.isin(neg)), ("without", ~mix.index.isin(neg))):
            v = mix.to_numpy()[mask]
            rec[name] = {"n": int(mask.sum()), "difference": round(float(v.mean()), 4), "ci95": ci(v, np.random.default_rng(0))}
        out["plain 20/40/40"] = rec
        doc["runs"][run] = out
    Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")
    for run, out in doc["runs"].items():
        for k in ("plain class1", "plain class2", "plain 20/40/40", "retier class2"):
            if k in out:
                print(run, k, {n: (v.get("n"), v.get("difference"), v.get("ci95")) for n, v in out[k].items()})


if __name__ == "__main__":
    main()
