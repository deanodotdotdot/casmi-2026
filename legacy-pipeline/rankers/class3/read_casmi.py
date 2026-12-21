"""The class-3 channel read on the CASMI 2022 new molecules, as information (results/rankers/class3/README.md, "CASMI
2022"; results/benchmark/casmi2022/README.md): poolstruct's served lists of the CASMI query set
(build/rankers/poolprior/casmi/submissions/merge_rerank_combined3_regroup_top300_poolstruct_served.csv) with the
channel's candidates put in by predict.merge.channel_list under the rule and model of `--label` (the analogues from the
whole library, nothing forbidden, every pool row dropped: rankers/class3/dump.py --casmi, table.py --casmi), both scored
by the competition's scorer per group of benchmark/casmi2022.py and paired; the would-be-3 molecules one by one. The base's
reciprocal ranks are checked equal to poolstruct's recorded served per-molecule file. `--log` appends the read to
results/benchmark/casmi2022/reads.log (append-only).

  .venv/bin/python -I rankers/class3/read_casmi.py --label c3 [--log "what was read"]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.class3.common import BUILD, RESULTS, candidates_of, chosen, pool_keys, scored_lists  # noqa: E402
from rankers.class3.read import read_lists, rr_of, write_lists  # noqa: E402

BASE = ROOT / "build" / "rankers" / "poolprior" / "casmi" / "submissions" / "merge_rerank_combined3_regroup_top300_poolstruct_served.csv"
SERVED = ROOT / "results" / "benchmark" / "casmi2022" / "merge_rerank_combined3_regroup_top300_poolstruct_served.per_molecule.csv"
READS_LOG = ROOT / "results" / "benchmark" / "casmi2022" / "reads.log"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--label", required=True)
    ap.add_argument("--log", default=None)
    args = ap.parse_args()
    import benchmark.merge_rerank as MR
    import benchmark.scorer as BS
    from benchmark.casmi2022 import ANSWERS, groups_of
    from predict.class3.channel import FEATURES, ChannelModel
    from predict.merge import channel_list, load_params
    from rankers.common import git_commit, log
    t0 = time.time()
    BS.KEY_CACHE = BUILD / "key_cache.parquet"
    rule = json.loads((RESULTS / f"rule_{args.label}.json").read_text())["chosen"]["rule"]
    model = ChannelModel.read(BUILD / "models" / f"channel_{args.label}.json")
    t = pd.read_parquet(BUILD / "cands_casmi_served.parquet")
    p = model.proba(t[list(FEATURES)].to_numpy(np.float64), candidates_of(t))
    h = pd.read_parquet(BUILD / "hits_casmi_served.parquet")
    picked = chosen(scored_lists(t, p), rule, pool_keys("casmi"), frozenset(), dict(zip(h["molecule_id"].astype(str), h["best_mean"])),
                    float(load_params()["cutoff"]))
    a = pd.read_parquet(ANSWERS)
    a["molecule_id"] = a["molecule_id"].astype(str)
    ids = np.array(a["molecule_id"])
    base = read_lists(BASE)
    new = {m: channel_list(v, [c.smiles for c in picked.get(m, [])], rule["slots"], lambda s: s, 25) for m, v in base.items()}
    write_lists(new, BUILD / "submissions" / f"class3_{args.label}_casmi_served.csv")
    rb, rw = rr_of(base, a, ids), rr_of(new, a, ids)
    served = pd.read_csv(SERVED, dtype={"molecule_id": str}).set_index("molecule_id")["rr"].reindex(ids).fillna(0.0).to_numpy()
    groups = {g: k.to_numpy(bool) for g, k in groups_of(a).items()}
    doc = {"label": args.label, "git_commit": git_commit(), "rule": rule, "base": str(BASE.relative_to(ROOT)),
           "base_equals_served_read": int((np.abs(rb - served) > 1e-12).sum()) == 0, "readings": {}}
    for g in ("new", "new, would-be A", "new, would-be B", "new, would-be 3", "new, AnalytiCon", "new, eMolecules", "in table"):
        k = groups[g]
        doc["readings"][g] = {"n": int(k.sum()), "base": MR.r4(rb[k].mean()), "with": MR.r4(rw[k].mean()),
                              "paired": MR.paired(rw[k], rb[k], ids[k]) if k.sum() >= 2 else None,
                              "inserted": int(sum(bool(picked.get(m)) for m in ids[k]))}
    tt = t.assign(p=p).sort_values(["molecule_id", "p", "smiles"], ascending=[True, False, True], kind="stable")
    tt["r"] = tt.groupby("molecule_id").cumcount() + 1
    w3 = a[(~a["in_cleaned_table"]) & (a["would_be"] == "3")]
    doc["would_be_3"] = []
    for m, smi, f, mass, coll in zip(w3["molecule_id"], w3["smiles"], w3["formula"], w3["exact_mass"], w3["collection"]):
        g = tt[tt["molecule_id"] == m]
        first = g.loc[g["is_answer"], "r"].min() if g["is_answer"].any() else None
        doc["would_be_3"].append({"molecule_id": m, "formula": f, "exact_mass": float(mass), "collection": coll, "candidates": int(len(g)),
                                  "answer_generated": first is not None, "answer_rank_by_p": None if first is None else int(first),
                                  "inserted": len(picked.get(m, [])), "rr_base": MR.r4(rb[ids == m][0]), "rr_with": MR.r4(rw[ids == m][0])})
    doc["seconds"] = round(time.time() - t0, 1)
    out = RESULTS / f"casmi_{args.label}.json"
    out.write_text(json.dumps(doc, indent=1) + "\n")
    if args.log:
        with open(READS_LOG, "a") as fh:
            fh.write(f"{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}\t{doc['git_commit']}\t{args.log} (rankers/class3/read_casmi.py --label "
                     f"{args.label})\t{out.relative_to(ROOT)}, build/rankers/class3/submissions/class3_{args.label}_casmi_served.csv\n")
    log(f"wrote {out}: {json.dumps(doc['readings']['new'])}")


if __name__ == "__main__":
    main()
