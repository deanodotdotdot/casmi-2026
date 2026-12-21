"""Aggregate derivative_recall_<tag>.parquet into derivative_summary.json (recall by cohort / regime / family,
net-new over live Reach, decoy inflation against the index's own isomer counts at each target formula).

Usage: .venv/bin/python -I pipeline/results/w16_big2_db_coverage/summarize_derivatives.py [--tag full]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.formula import rules  # noqa: E402


def wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    z = 1.959964
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 2), round(100 * (c + h), 2)]


def pct(k: int, n: int) -> float:
    return round(100.0 * k / n, 2) if n else 0.0


def q(x, p):
    x = np.asarray([v for v in x if v is not None and not (isinstance(v, float) and np.isnan(v))], dtype=float)
    return round(float(np.percentile(x, p)), 1) if len(x) else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full")
    args = ap.parse_args()
    df = pd.read_parquet(C.WORK / f"derivative_recall_{args.tag}.parquet")
    n_rows = len(df)
    df = df[df["error"].isna() & df["hit_1step_3a"].notna()].reset_index(drop=True)
    n_dropped = n_rows - len(df)
    for c in ("families_1step_3a", "families_1step_3b", "family_pairs_2step", "novel_by_family_3a",
              "novel_by_family_3b", "hits_1step", "hits_2step"):
        df[c] = df[c].map(json.loads)
    fc = np.load(C.WORK / "formula_counts.npz")
    n_all = dict(zip(fc["fk"].tolist(), fc["n_all"].tolist()))
    n_bio = dict(zip(fc["fk_bio"].tolist(), fc["n_bio"].tolist()))
    fks = []
    for f in df["formula"]:
        cnt = rules.parse_formula(str(f))
        fks.append(int(rules.pack_keys(np.asarray(cnt, dtype=np.int64))[0]) if cnt is not None else 0)
    df["index_isomers_all"] = [n_all.get(k, 0) for k in fks]
    df["index_isomers_tierA"] = [n_bio.get(k, 0) for k in fks]
    fams = sorted({f for x in df["families_1step_3a"] for f in x} | {f for d in df["novel_by_family_3a"] for f in d})
    out = {"tag": args.tag, "n_targets": int(len(df)), "n_targets_not_evaluated": int(n_dropped), "two_step_truncated": int(df["two_step_truncated"].sum()),
           "cohorts": {}}
    for coh in C.COHORTS:
        sub = df[df[coh]]
        n = len(sub)
        co = {"n": int(n)}
        for reg in ("3a", "3b"):
            h1 = sub[f"hit_1step_{reg}"].astype(bool)
            h2 = sub[f"hit_2step_{reg}"].astype(bool)
            h12 = h1 | h2
            rg = sub[f"reach_gen_{reg}"].astype(bool) & sub["reach_cache_present"].astype(bool)
            fam_hits = Counter(f for x in sub[f"families_1step_{reg}"] for f in x)
            fam_unique = Counter(x[0] for x in sub[f"families_1step_{reg}"] if len(x) == 1)
            pair_hits = Counter(p for x, hh in zip(sub["family_pairs_2step"], h2) if hh for p in x)
            nov = sub[f"n_novel_decoys_1step_{reg}"]
            co[f"class{reg.upper()}"] = {
                "recall_1step": pct(int(h1.sum()), n), "recall_1step_ci95": wilson(int(h1.sum()), n),
                "hits_1step": int(h1.sum()),
                "net_new_2step": int((h2 & ~h1).sum()),
                "recall_1or2step": pct(int(h12.sum()), n), "recall_1or2step_ci95": wilson(int(h12.sum()), n),
                "live_reach_generated": int(rg.sum()), "live_reach_recall": pct(int(rg.sum()), n),
                "reach_cache_present": int(sub["reach_cache_present"].sum()),
                "net_new_over_reach_1step": int((h1 & ~rg).sum()),
                "net_new_over_reach_1or2step": int((h12 & ~rg).sum()),
                "reach_only_not_derivative": int((rg & ~h12).sum()),
                "by_family_1step": {f: {"hits": int(fam_hits.get(f, 0)), "recall": pct(fam_hits.get(f, 0), n),
                                        "only_this_family": int(fam_unique.get(f, 0))} for f in fams},
                "top_family_pairs_2step": dict(pair_hits.most_common(12)),
                "novel_decoys_1step_at_target_formula": {"median": q(nov, 50), "p90": q(nov, 90), "mean": round(float(nov.mean()), 1)},
                "novel_decoys_by_family_median": {f: q([d.get(f, 0) for d in sub[f"novel_by_family_{reg}"]], 50) for f in fams},
                "novel_decoys_by_family_p90": {f: q([d.get(f, 0) for d in sub[f"novel_by_family_{reg}"]], 90) for f in fams},
            }
        co["index_isomers_at_target_formula"] = {
            "all_median": q(sub["index_isomers_all"], 50), "all_p90": q(sub["index_isomers_all"], 90),
            "tierA_median": q(sub["index_isomers_tierA"], 50), "tierA_p90": q(sub["index_isomers_tierA"], 90)}
        ratio = sub["n_novel_decoys_1step_3a"] / sub["index_isomers_tierA"].clip(lower=1)
        co["novel_1step_decoys_over_tierA_isomers"] = {"median": q(ratio, 50), "p90": q(ratio, 90)}
        co["n_products_2step_new"] = {"median": q(sub.loc[sub["two_step_run"], "n_products_2step_new"], 50),
                                      "p90": q(sub.loc[sub["two_step_run"], "n_products_2step_new"], 90)}
        hits = [h for x in sub["hits_1step"] for h in x]
        if hits:
            tan = [h["tanimoto"] for h in hits]
            co["hit_parent_tanimoto"] = {"median": q(tan, 50), "p10": q(tan, 10), "p90": q(tan, 90),
                                         "share_parent_in_coconut": round(float(np.mean([h["parent_in_coconut"] for h in hits])), 3)}
        out["cohorts"][coh] = co
    C.write_json(C.RES_DIR / f"derivative_summary_{args.tag}.json", out)
    for coh, co in out["cohorts"].items():
        C.log(f"{coh} n={co['n']} 3A 1step={co['class3A']['recall_1step']} 1|2={co['class3A']['recall_1or2step']} "
              f"reach={co['class3A']['live_reach_recall']} | 3B 1step={co['class3B']['recall_1step']} "
              f"1|2={co['class3B']['recall_1or2step']} reach={co['class3B']['live_reach_recall']} "
              f"decoys3A med={co['class3A']['novel_decoys_1step_at_target_formula']['median']} "
              f"tierA med={co['index_isomers_at_target_formula']['tierA_median']}")


if __name__ == "__main__":
    main()
