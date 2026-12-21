"""Does the round cap bind a stacked refit? The reviewer's check of rankers-regroup2 (results/rankers/regroup2/README.md,
"Part A: the runs").

  .venv/bin/python -I rankers/cap_check.py --label combined3_regroup_keep_800 --rounds 1600

Rebuilds the training rows of the run `label` as rankers/stack.py did (its record results/rankers/<label>/stack.json:
scorers, keep ids, the regrouped variant and weight share; rankers.regroup.Augmented), takes the inner split of the
stacked refit (benchmark.merge_rerank.fit: GroupShuffleSplit over molecules, 20 %, seed 0) and trains its validation
curve for `rounds` rounds with the run's XGBoost settings. The first rounds of a longer curve are the capped run's
curve (the boosting is sequential and seeded), so the best round within the run's cap must reproduce the record's
choice. The curve is read on every validation query (the run's metric) and on the plain queries only
(rankers.regroup.fit_plain_validation's metric). Nothing is refit and nothing is exported. Output:
results/rankers/regroup2/cap_check_<label>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402

import benchmark.merge_rerank as MR  # noqa: E402
from rankers import regroup  # noqa: E402
from rankers.common import RESULTS, dump, git_commit, log, read_ids  # noqa: E402
from rankers.stack import CLASS2, FEATURES, OBJECTIVE, StackTier, restrict  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--label", required=True, help="a rankers/stack.py run trained with --retier-train (results/rankers/<label>/stack.json)")
    ap.add_argument("--rounds", type=int, default=1600)
    a = ap.parse_args()
    import xgboost as xgb
    from sklearn.model_selection import GroupShuffleSplit
    rec = json.loads((RESULTS / a.label / "stack.json").read_text())
    proc, rt = rec["procedure"], rec.get("retier_training") or {}
    if not rt.get("trained"):
        raise SystemExit(f"{a.label} was not trained on regrouped lists")
    cap = int(proc["max_rounds"])
    if a.rounds <= cap:
        raise SystemExit(f"--rounds must exceed the run's cap ({cap})")
    MR.XGB_FIXED.update(proc["fixed"])
    setting = rec["choice"]["stacked"]["setting"]
    keep = read_ids(rec["keep_ids"])
    t2 = restrict(StackTier(2, False, rec["scorers"]), keep)
    t2r = restrict(StackTier(2, True, rec["scorers"], variant=rt["variant"]), keep)
    aug = regroup.Augmented(t2, t2r, rt["weight_share"])
    feats = tuple(FEATURES) + tuple(t2.extra_names)
    rows = aug.trained
    X, y, w = aug.matrix(feats)[rows], aug.y[rows].astype(int), aug.weights(CLASS2)[rows]
    groups, qid = aug.mol[rows], aug.group[rows]
    plain = np.flatnonzero(rows) < aug.plain.n
    tr, va = next(GroupShuffleSplit(n_splits=1, test_size=MR.INNER_VALIDATION, random_state=0).split(X, y, groups))
    if set(groups[tr]) & set(groups[va]):
        raise SystemExit("a molecule on both sides of the inner split")
    metric, _ = MR.METRIC[OBJECTIVE]
    params = {"objective": OBJECTIVE, "eval_metric": metric, **MR.XGB_FIXED, **setting}
    dtr, _ = MR.dmatrix(X[tr], y[tr], w[tr], qid[tr], OBJECTIVE, feats)
    evals = {"all": va, "plain": va[plain[va]]}  # every validation query; the plain ones only (xgboost's eval names take no spaces)
    dv = [(MR.dmatrix(X[v], y[v], w[v], qid[v], OBJECTIVE, feats)[0], k) for k, v in evals.items()]
    hist: dict = {}
    t0 = time.time()
    xgb.train(params, dtr, a.rounds, evals=dv, evals_result=hist, verbose_eval=False)
    log(f"{a.label}: {a.rounds} rounds in {time.time() - t0:.0f} s")
    doc = {"label": a.label, "record": f"results/rankers/{a.label}/stack.json", "cap": cap, "rounds": a.rounds, "setting": setting, "fixed": MR.XGB_FIXED,
           "record_choice": {"rounds": rec["choice"]["stacked"]["rounds"], "inner_metric": rec["choice"]["stacked"]["inner_metric"],
                             "inner_validation": proc.get("inner_validation")},
           "molecules": {"tier2": len(t2.ids), "regrouped": len(t2r.ids), "validation": int(len(set(groups[va])))}, "curves": {},
           "curve_names": {"all": "every validation query (the run's metric)", "plain": "the plain validation queries only"}, "git_commit": git_commit()}
    for k in evals:
        c = np.asarray(hist[k][metric])
        best_cap, best_all = int(np.argmax(c[:cap])) + 1, int(np.argmax(c)) + 1
        doc["curves"][k] = {"best_within_the_cap": {"round": best_cap, "ndcg@25": round(float(c[best_cap - 1]), 6)},
                            f"best_within_{a.rounds}": {"round": best_all, "ndcg@25": round(float(c[best_all - 1]), 6)},
                            "the_cap_binds": best_all > cap,
                            "at": {str(r): round(float(c[r - 1]), 6) for r in (200, 400, 600, 800, 1000, 1200, 1400, 1600) if r <= a.rounds}}
    own = doc["curves"]["plain" if proc.get("inner_validation") == "plain queries only" else "all"]["best_within_the_cap"]
    doc["reproduces_the_record"] = own["round"] == doc["record_choice"]["rounds"] and abs(own["ndcg@25"] - doc["record_choice"]["inner_metric"]) < 1e-6
    out = RESULTS / "regroup2" / f"cap_check_{a.label}.json"
    dump(doc, out)
    print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
