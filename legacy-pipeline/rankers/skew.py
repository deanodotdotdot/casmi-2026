"""The train/serve skew check of a re-rank variant (rankers/README.md, step 4): its end-to-end benchmark run
(benchmark/baselines.py, the prediction path) against the candidate tables read with the same exported model and the
score tables (rankers/score.py), molecule by molecule. They must agree exactly; S5's check found 0 molecules differing.

  .venv/bin/python -I rankers/skew.py --method merge_rerank_example --tier 1

Output: results/rankers/<label>/skew_t<tier>.json, where the label is the method name after merge_rerank_.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import benchmark.merge_rerank as MR  # noqa: E402
from benchmark import RESULTS as BENCH_RESULTS  # noqa: E402
from predict.rerank import TreeModel, model_path  # noqa: E402
from rankers.common import CONDITIONS, RESULTS, ROOT, dump, git_commit  # noqa: E402
from rankers.stack import StackTier  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--method", required=True)
    ap.add_argument("--tier", type=int, choices=(1, 2), default=1)
    ap.add_argument("--suffix", default="@poolAB", help="the end-to-end run's label suffix")
    a = ap.parse_args()
    params = json.loads((ROOT / "predict" / "merge_params.json").read_text())
    rcfg = params["variants"][a.method]["rerank"]
    model = TreeModel.read(model_path(rcfg))
    if not rcfg.get("adjust"):  # a feature subset and the documentation prior times rerank.prior_beta, as served (predict/prior.py)
        from predict.prior import served_model
        from predict.rerank import FEATURES
        from predict.scorers import load
        model = served_model(model, tuple(FEATURES) + tuple(c for s in rcfg.get("extra", []) for c in load(s).columns), rcfg)
    top = int(rcfg.get("top", 100))
    tag = (params["variants"][a.method].get("ranker") or {}).get("tag")  # a variant with another ranker reads its tagged tables (benchmark/rerank_features.py --tag)
    if top != 100:  # a variant of another scope reads the _top<N> tables (rankers/scope.py) and their metric keys
        from rankers import scope as SC
        SC.use_tag(tag)
        SC.use_metric_keys()
    t = StackTier(a.tier, False, list(rcfg.get("extra", [])), top=None if top == 100 else top, tag=tag)
    score = MR.adjusted_score(t, model.raw(t.matrix(model.features)).astype(np.float64), rcfg.get("adjust"))  # a two-stage variant's second stage; unchanged otherwise
    rr = MR.rr_by_condition(t, MR.order_key(t, score, rcfg.get("variant", "A"),
                                            threshold=rcfg.get("leader_threshold")))  # variant B's leader threshold (rankers-regroup2)
    doc = {"method": a.method, "tier": a.tier, "git_commit": git_commit(), "conditions": {}}
    if tag is not None:
        doc["table_tag"] = tag
    if rcfg.get("variant", "A") != "A" or "leader_threshold" in rcfg:
        doc["order"] = {"variant": rcfg.get("variant", "A"), "leader_threshold": rcfg.get("leader_threshold")}
    ok = True
    for c in CONDITIONS:
        p = BENCH_RESULTS / f"{a.method}{a.suffix}_t{a.tier}_{c}.per_molecule.csv"
        if not p.exists():
            doc["conditions"][c] = "no end-to-end run"
            ok = False
            continue
        e2e = pd.read_csv(p, dtype={"molecule_id": str}).set_index("molecule_id")["rr"].reindex(t.ids).fillna(0.0).to_numpy()
        diff = np.abs(e2e - rr[c]) > 1e-12
        doc["conditions"][c] = {"end_to_end": MR.r4(e2e.mean()), "tables": MR.r4(rr[c].mean()), "molecules_differing": int(diff.sum()),
                                "examples": list(t.ids[diff][:5])}
        ok &= not diff.any()
    doc["pass"] = bool(ok)
    label = a.method.removeprefix("merge_rerank_")
    dump(doc, RESULTS / label / f"skew_t{a.tier}.json")
    print(json.dumps(doc, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
