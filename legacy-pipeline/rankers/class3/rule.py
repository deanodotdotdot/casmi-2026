"""The channel's insertion rule chosen on the training tier (results/rankers/class3/README.md, "The channel's rule"):
every rule of GRID (slots, threshold, library gate) read on tier 2 out of fold, the one with the highest extended
expected board chosen, and written to results/rankers/class3/rule_<label>.json before any tier-1 read.

The tier-2 readings of a rule (each molecule's channel candidates from its fold's model, rankers/class3/fit.py's
oof_<label>.parquet; the channel's own choice, rankers.class3.common.chosen):
  class 3      every tier-2 molecule under its class-3 condition (the class-3 mask's candidates, the tier's molecules and
               aliases forbidden from the pool, the class-3 library hits for the gate): 1 / slot of the answer when the
               channel chose it, else 0 (the pool's list holds no answer under class 3)
  class 1, class 2, regrouped   the cost: the molecules of poolstruct's tier-2 out-of-fold file (the registered recipe's
               stacked run, build/rankers/poolprior/oof_combined3_regroup_top300_poolstruct.parquet, model "stacked":
               the 699 GLACIER-clean molecules, 682 regrouped), each answer's out-of-fold position moved down by the
               channel candidates chosen under that condition (class 1: the class-1 mask's candidates and hits; class 2
               and the regrouped lists: the class-3 mask's candidates with every pool row dropped, the class-2 hits). A
               channel candidate is never the answer there: the answer is a pool row.
  board        0.19 d(class 1) + 0.28 d(class 2) + 0.2 d(regrouped) + 0.3 d(class 3), tier 2's version of the brief's
               extended expected board at p2B 0.2 and p3 0.3 (tier 2's class 2 stands in for would-be A)

  .venv/bin/python -I rankers/class3/rule.py --label c3
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.class3.common import BUILD, RESULTS, chosen, hits, pool_keys, scored_lists, shifted, table  # noqa: E402

SLOTS = ((2,), (3,), (5,), (2, 3), (2, 4), (2, 5), (3, 6), (2, 3, 4), (2, 4, 6), (2, 5, 10), (3, 6, 10))
THRESHOLDS = (0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6)
GATES = (True, False)
GRID = [{"slots": list(s), "threshold": t, "gate_library": g} for s, t, g in itertools.product(SLOTS, THRESHOLDS, GATES)]
WEIGHTS = {"class1": 0.19, "class2": 0.28, "regrouped": 0.2, "class3": 0.3}
OOF_BASE = ROOT / "build" / "rankers" / "poolprior" / "oof_combined3_regroup_top300_poolstruct.parquet"


def readings(rule: dict, sc3: dict, sc1: dict, ctx: dict) -> dict:
    """One rule's tier-2 readings (the module's doc)."""
    cutoff, pool, forb, ans = ctx["cutoff"], ctx["pool"], ctx["forbidden"], ctx["answer_key"]
    c3 = chosen(sc3, rule, pool, forb, ctx["hits"]["class3"], cutoff)
    rr3 = np.array([next((1.0 / s for s, c in zip(rule["slots"], c3.get(m, [])) if c.key == ans[m]), 0.0) for m in ctx["ids3"]])
    out = {"class3": {"n": len(rr3), "mrr": float(rr3.mean()), "inserted_share": float(np.mean([bool(c3.get(m)) for m in ctx["ids3"]]))}}
    n2 = {m: len(v) for m, v in chosen(sc3, rule, pool, frozenset(), ctx["hits"]["class2"], cutoff).items()}
    n1 = {m: len(v) for m, v in chosen(sc1, rule, pool, frozenset(), ctx["hits"]["class1"], cutoff).items()}
    for name, base, nins in (("class1", ctx["base"]["class1"], n1), ("class2", ctx["base"]["class2"], n2), ("regrouped", ctx["base"]["regrouped"], n2)):
        before = np.array([1.0 / p if p else 0.0 for p in base.values()])
        after = np.array([(1.0 / q if (q := shifted(p, nins.get(m, 0), rule["slots"])) else 0.0) for m, p in base.items()])
        out[name] = {"n": len(before), "base": float(before.mean()), "with": float(after.mean()), "d": float((after - before).mean()),
                     "inserted_share": float(np.mean([nins.get(m, 0) > 0 for m in base]))}
    out["board"] = sum(WEIGHTS[k] * (out[k]["d"] if k != "class3" else out[k]["mrr"]) for k in WEIGHTS)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--label", required=True)
    args = ap.parse_args()
    from benchmark.conditions import hidden_candidate_keys
    from predict.merge import load_params
    from rankers.common import git_commit, log
    t0 = time.time()
    oof = pd.read_parquet(BUILD / f"oof_{args.label}.parquet")
    t3, t1 = table(2, "class3"), table(2, "class1")
    p3 = oof[oof["mask"] == "class3"].set_index(["molecule_id", "smiles"])["p"].reindex(pd.MultiIndex.from_frame(t3[["molecule_id", "smiles"]])).to_numpy()
    p1 = oof[oof["mask"] == "class1"].set_index(["molecule_id", "smiles"])["p"].reindex(pd.MultiIndex.from_frame(t1[["molecule_id", "smiles"]])).to_numpy()
    sc3, sc1 = scored_lists(t3, p3), scored_lists(t1, p1)
    ans = pd.read_parquet(ROOT / "build" / "benchmark" / "tier2_answers.parquet", columns=["molecule_id", "molecule_key"])
    base = pd.read_parquet(OOF_BASE)
    base = base[base["model"] == "stacked"]
    pos = lambda d: {str(m): (int(round(1 / r)) if r > 0 else 0) for m, r in zip(d["molecule_id"], d["rr"])}  # noqa: E731
    ctx = {"cutoff": float(load_params()["cutoff"]), "pool": pool_keys(2), "forbidden": frozenset(hidden_candidate_keys(2, "class3")),
           "answer_key": dict(zip(ans["molecule_id"].astype(str), ans["molecule_key"])), "ids3": list(ans["molecule_id"].astype(str)),
           "hits": {c: hits(2, c) for c in ("class3", "class2", "class1")},
           "base": {"class1": pos(base[(base["table"] == "plain") & (base["condition"] == "class1")]),
                    "class2": pos(base[(base["table"] == "plain") & (base["condition"] == "class2")]),
                    "regrouped": pos(base[(base["table"] == "retier") & (base["condition"] == "class2")])}}
    grid = []
    for i, rule in enumerate(GRID):
        grid.append({"rule": rule, **readings(rule, sc3, sc1, ctx)})
        if (i + 1) % 40 == 0:
            log(f"{i + 1} of {len(GRID)} rules")
    best = max(grid, key=lambda g: (round(g["board"], 6), -len(g["rule"]["slots"]), g["rule"]["threshold"]))
    doc = {"label": args.label, "git_commit": git_commit(), "weights": WEIGHTS, "base_file": str(OOF_BASE.relative_to(ROOT)),
           "chosen": best, "rules": len(grid), "seconds": round(time.time() - t0, 1),
           "note": "chosen on tier 2 out of fold (the highest board; ties: fewer slots, then the higher threshold) before any tier-1 read"}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"rule_{args.label}.json").write_text(json.dumps(doc, indent=1) + "\n")
    (RESULTS / f"rule_grid_{args.label}.json").write_text(json.dumps(grid, indent=1) + "\n")
    log(f"chosen: {json.dumps(best)}")


if __name__ == "__main__":
    main()
