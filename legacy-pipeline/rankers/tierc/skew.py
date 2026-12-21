"""The skew check of P + C (results/rankers/tierc/README.md, "The checks"; rankers/README.md, step 4): its end-to-end run
over the dev set (benchmark/baselines.py --methods merge_rerank_combined3_regroup_top300_poolstruct_tierc --molecules
build/rankers/tierc/dev_ids.txt --tier-c-table build/rankers/tierc/tierc_benchmark.parquet --out-dir build/rankers/tierc/e2e
--results-dir results/rankers/tierc/e2e, classes 1, 2 and 3) against
P + C's tables read with P's export (rankers/tierc/read.py's order), molecule by molecule: the reciprocal rank, and the
list of 25 as the scorer's metric keys (the served SMILES keyed by the scorer's function, the tables' keys by the tag's
metric-key file). A molecule differing is train/serve skew. Writes results/rankers/tierc/skew.json.

  .venv/bin/python -I rankers/tierc/skew.py --suffix @poolAB_tierc
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import benchmark.merge_rerank as MR  # noqa: E402
from rankers.tierc import BASE_LABEL, BUILD, RESULTS, ROOT, TAG, VARIANT  # noqa: E402


def main() -> None:
    import rankers.realistic as RL
    from rankers import scope as SC
    from rankers.common import git_commit
    from rankers.tierc.read import ranked_lists, read_side
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--suffix", required=True, help="the end-to-end run's label suffix")
    ap.add_argument("--conditions", nargs="+", default=["class1", "class2", "class3"])
    a = ap.parse_args()
    MR.CONDITIONS = MR.CONDITIONS + ("class3",)
    SC.use_tag(TAG)
    SC.use_metric_keys()
    model, scorers = SC.model_of(BASE_LABEL)
    ans = pd.read_parquet(ROOT / "build" / "benchmark" / "tier1_answers.parquet", columns=["molecule_id"])
    all_ids = np.array(sorted(ans["molecule_id"].astype(str)))
    dev = set(all_ids[RL.dev_mask(all_ids)])
    t, key, rr = read_side(model, scorers, False, None, TAG, dev)
    lists = ranked_lists(t, key)
    mk = dict(zip(t.keys, t.metric_key))
    doc = {"method": VARIANT, "suffix": a.suffix, "git_commit": git_commit(), "molecules": len(t.ids), "conditions": {}}
    ok = True
    for c in a.conditions:
        per = RESULTS / "e2e" / f"{VARIANT}{a.suffix}_t1_{c}.per_molecule.csv"
        sub = BUILD / "e2e" / "submissions" / f"{VARIANT}{a.suffix}_t1_{c}.csv"
        if not per.exists() or not sub.exists():
            doc["conditions"][c] = "no end-to-end run"
            ok = False
            continue
        e2e = pd.read_csv(per, dtype={"molecule_id": str}).set_index("molecule_id")["rr"].reindex(t.ids).fillna(0.0).to_numpy()
        diff = np.abs(e2e - rr[c]) > 1e-12
        served = pd.read_csv(sub, dtype={"molecule_id": str}).set_index("molecule_id")["smiles"].reindex(t.ids)
        smiles = sorted({s for v in served.dropna() for s in v.split(";")})
        kc = SC.keys_and_compositions(smiles, 8)
        by_key = []
        for m in t.ids:
            s = [kc[x][0] for x in served[m].split(";")] if isinstance(served[m], str) else []
            tab = [mk[k] for k in lists.get((c, m), [])]
            if s != tab:
                by_key.append(m)
        doc["conditions"][c] = {"end_to_end": MR.r4(e2e.mean()), "tables": MR.r4(rr[c].mean()), "molecules_differing_rr": int(diff.sum()),
                                "examples_rr": list(t.ids[diff][:5]), "molecules_differing_by_metric_key": len(by_key), "examples_by_metric_key": by_key[:5]}
        ok &= not diff.any() and not by_key
    doc["pass"] = bool(ok)
    (RESULTS / "skew.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
