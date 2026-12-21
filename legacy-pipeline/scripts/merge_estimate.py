"""The numbers behind docs/merges/merge_design.md that are not already in a committed record: computed from the committed
per-molecule score tables (results/benchmark/*.per_molecule.csv), the anchors' and the ranker's submissions
(build/benchmark/submissions/, build/ranker/submissions/, rebuilt by benchmark/baselines.py and ranker/score.py), the
benchmark answers and the pool. Writes results/merge/estimate.json.

  .venv/bin/python -I scripts/merge_estimate.py

Three readings:
  would_be_tier   which tier each benchmark molecule would fall in without its library flag (the hidden test's class-2
                  molecules are not library molecules): A (COCONUT or a biology link), B (PubChem only), or 3 (in nothing)
  gate_preview    the router's 0.7 gate read per condition from the committed tables: how many molecules have a library hit
                  at or above 0.7, how often it is right, and the MRR@25 of "the library's order when confident, else the
                  ranker's order" (the ranker's class-2 ranks are used under class 1 too: it never reads the library, so its
                  order for a molecule is the same under every condition), plus the ranker's rank of the library's top hit
                  split by whether that hit is right, and the same gate with an agreement condition
  mix_preview     those class scores under benchmark/run.MIXES, against the ranker alone
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from benchmark import BUILD as BENCH_BUILD, RESULTS as BENCH_RESULTS, ROOT  # noqa: E402
from benchmark.run import MIXES  # noqa: E402

POOL = ROOT / "build" / "pool" / "pool.parquet"
RANKER_SUBMISSIONS = ROOT / "build" / "ranker" / "submissions"
OUT = ROOT / "results" / "merge" / "estimate.json"
RANKER = "ranker_final30_mean@poolA"
THRESHOLD_CONDITIONS = ("class1", "class1_k1", "class1_k3", "class1_k10", "class2")
MEMBERSHIP = ("in_coconut", "in_library")


def per_molecule(label: str, tier: int, condition: str) -> pd.DataFrame:
    return pd.read_csv(BENCH_RESULTS / f"{label}_t{tier}_{condition}.per_molecule.csv", dtype={"molecule_id": str}).set_index("molecule_id")


def submission(path) -> pd.Series:
    return pd.read_csv(path, dtype=str).set_index("molecule_id")["smiles"]


def would_be_tier() -> dict:
    """Per tier, per slice and refs bucket: how many benchmark molecules would be tier A, tier B or in nothing without
    the library flag; and how many tier-A pool rows have the library flag alone."""
    f = pq.ParquetFile(POOL)
    flags = [n for n, t in zip(f.schema_arrow.names, f.schema_arrow.types) if str(t) == "bool"]
    t = pq.read_table(POOL, columns=["molecule_key", "cid"] + flags, filters=[("tier", "=", "A")]).to_pandas()
    linked = t[[c for c in flags if c not in MEMBERSHIP]].any(axis=1)
    in_pubchem = t["cid"].notna() & (t["cid"] > 0)
    library_only = t["in_library"] & ~t["in_coconut"] & ~linked
    out = {"tier_a_rows": int(len(t)), "library_only_rows": int(library_only.sum()), "library_only_in_pubchem": int((library_only & in_pubchem).sum()),
           "link_flags": [c for c in flags if c not in MEMBERSHIP]}
    keep = pd.DataFrame({"molecule_key": t["molecule_key"], "coconut": t["in_coconut"], "linked": linked, "pubchem": in_pubchem})
    for tier in (1, 2):
        a = pd.read_parquet(BENCH_BUILD / f"tier{tier}_answers.parquet", columns=["molecule_id", "molecule_key", "slice", "refs"])
        m = a.merge(keep, on="molecule_key", how="left")
        m["would_be"] = np.where(m["coconut"] | m["linked"], "A", np.where(m["pubchem"], "B", "3"))
        out[f"tier{tier}"] = {"n": int(len(m)), "without_pool_row": int(m["coconut"].isna().sum()),
                              "by_slice": {s: g["would_be"].value_counts().to_dict() for s, g in m.groupby("slice")},
                              "by_refs": {s: g["would_be"].value_counts().to_dict() for s, g in m.groupby("refs")},
                              "overall": m["would_be"].value_counts().to_dict()}
    return out


def gate_preview() -> dict:
    out = {}
    for tier in (1, 2):
        answers = pd.read_parquet(BENCH_BUILD / f"tier{tier}_answers.parquet").astype({"molecule_id": str}).set_index("molecule_id")
        ranker_rr = per_molecule(RANKER, tier, "class2")["rr"]
        ranker_list = submission(RANKER_SUBMISSIONS / f"{RANKER}_t{tier}_class2.csv").str.split(";")
        for cond in THRESHOLD_CONDITIONS:
            sub = {m: submission(BENCH_BUILD / "submissions" / f"{m}_t{tier}_{cond}.csv") for m in ("cosine_library", "cosine_padded", "router")}
            ids = sub["cosine_library"].index
            has = sub["cosine_library"] != "C"  # the fallback guess: no library candidate at all
            confident = has & (sub["cosine_padded"] == sub["router"].reindex(ids))  # the two differ exactly when the best cosine is below 0.7
            suffix = "@poolA" if cond in ("class1", "class2") else ""  # the k conditions were run on the base pool only
            lib_rank = per_molecule("cosine_library", tier, cond)["rank"].reindex(ids)
            rr = {m: per_molecule(m + suffix, tier, cond)["rr"].reindex(ids) for m in ("cosine_padded", "router", "formula_random")}
            rk = ranker_rr.reindex(ids).fillna(0.0)
            top = sub["cosine_library"].str.split(";").str[0]
            agree_rank = pd.Series([(lst.index(t) + 1 if h and isinstance(lst, list) and t in lst else 0) for t, lst, h in zip(top, ranker_list.reindex(ids), has)], index=ids)
            right = lib_rank == 1
            merged = np.where(confident.to_numpy(), rr["cosine_padded"].to_numpy(), rk.to_numpy())

            def agreement(mask) -> dict:
                r = agree_rank[mask].to_numpy()
                return {"n": int(len(r)), **({"ranker_top1": round(float((r == 1).mean()), 3), "ranker_top3": round(float(((r >= 1) & (r <= 3)).mean()), 3),
                                              "ranker_top25": round(float((r >= 1).mean()), 3)} if len(r) else {})}

            row = {"n": int(len(ids)), "pool": "A" if suffix else "base", "library_has_candidate": int(has.sum()), "confident_0.7": int(confident.sum()),
                   "confident_top1_right": int((confident & right).sum()), "confident_miss": int((confident & (lib_rank == 0)).sum()),
                   "unconfident": int((~confident).sum()), "unconfident_library_hit25": int((~confident & (lib_rank > 0)).sum()), "unconfident_library_top1": int((~confident & right).sum()),
                   "mrr": {"cosine_padded": round(float(rr["cosine_padded"].mean()), 3), "router": round(float(rr["router"].mean()), 3), "formula_random": round(float(rr["formula_random"].mean()), 3),
                           "ranker_alone": round(float(rk.mean()), 3), "library_when_confident_else_ranker": round(float(merged.mean()), 3)},
                   "ranker_rank_of_library_top_hit": {"confident_right": agreement(confident & right), "confident_wrong": agreement(confident & ~right),
                                                      "unconfident_right": agreement(~confident & has & right), "unconfident_wrong": agreement(~confident & has & ~right)},
                   "agreement_gates": {}}
            for k in (1, 3, 25):
                agree = (agree_rank >= 1) & (agree_rank <= k)
                for name, gate in (("confident_and_ranker_top", confident & agree), ("any_hit_and_ranker_top", has & agree)):
                    g = np.where(gate.to_numpy(), rr["cosine_padded"].to_numpy(), rk.to_numpy())
                    row["agreement_gates"][f"{name}{k}"] = {"gated": int(gate.sum()), "mrr": round(float(g.mean()), 3)}
            if tier == 1:
                df = pd.DataFrame({"merged": merged, "ranker": rk.to_numpy(), "cosine_padded": rr["cosine_padded"].to_numpy(), "router": rr["router"].to_numpy(),
                                   "confident": confident.to_numpy(), "slice": answers.loc[ids, "slice"].to_numpy(), "refs": answers.loc[ids, "refs"].to_numpy()})
                for col in ("slice", "refs"):
                    row[f"by_{col}"] = {s: {"n": int(len(g)), "confident_0.7": int(g["confident"].sum()), **{m: round(float(g[m].mean()), 3) for m in ("merged", "ranker", "cosine_padded", "router")}}
                                        for s, g in df.groupby(col)}
            out[f"t{tier}_{cond}"] = row
    return out


def mix_preview(gate: dict) -> dict:
    out = {}
    for tier in (1, 2):
        c1, c2 = gate[f"t{tier}_class1"]["mrr"], gate[f"t{tier}_class2"]["mrr"]
        for method in ("library_when_confident_else_ranker", "ranker_alone", "router", "cosine_padded"):
            out[f"t{tier}_{method}"] = {"class1": c1[method], "class2": c2[method], "class3": 0.0,
                                        **{name: round(w1 * c1[method] + w2 * c2[method], 3) for name, (w1, w2, _) in MIXES.items()}}
    return out


def main() -> None:
    gate = gate_preview()
    doc = {"ranker_row": RANKER, "would_be_tier": would_be_tier(), "gate_preview": gate, "mix_preview": mix_preview(gate)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc["mix_preview"], indent=1))
    print(f"written to {OUT}")


if __name__ == "__main__":
    main()
