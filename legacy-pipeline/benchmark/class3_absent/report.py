"""Experiment 2's readings (results/evaluation/class3-absent/exp2/README.md) from the per-molecule reads of read.py
(build/class3_absent/read_<panel>.parquet): reach, rank given reach, the channel's class-3 MRR with 95 % intervals from a
bootstrap over scaffold blocks (common.cluster_bootstrap), by stratum; the neutralised reading; the comparisons with the
would-be-3 proxy (results/rankers/class3/read_c3.json) and with the excluded multiplex panel; the tier-C coverage; the
pipeline check against read_c3.json's would-be-3 yield. Writes results/evaluation/class3-absent/exp2/readings.json.

  .venv/bin/python -I benchmark/class3_absent/report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmark.class3_absent.common import BUILD, EXP2, MASS_HI, MASS_LO, ROOT, cluster_bootstrap, git_commit, write_json  # noqa: E402

N_BOOT, SEED = 1000, 0
STRATUM_MIN_DEV = 100


def clopper_pearson(k: int, n: int) -> list[float]:
    from scipy.stats import beta
    lo = float(beta.ppf(0.025, k, n - k + 1)) if k > 0 else 0.0
    hi = float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0
    return [round(lo, 4), round(hi, 4)]


def reading(d: pd.DataFrame, clusters: str | None = "block") -> dict:
    """The readings of one group of molecules."""
    if len(d) == 0:
        return {"n": 0}
    cl = d[clusters] if clusters and clusters in d else d["molecule_id"]
    reached = d["reached"].astype(bool)
    r = d.loc[reached]
    pos = d.loc[d["answer_inserted"], "position"].value_counts().sort_index()
    return {"n": int(len(d)), "clusters": int(pd.Series(cl).nunique()),
            "with_analogues": int((d["n_analogues"] > 0).sum()), "with_candidates": int((d["n_candidates"] > 0).sum()),
            "candidates_median": float(d.loc[d["n_candidates"] > 0, "n_candidates"].median()) if (d["n_candidates"] > 0).any() else 0.0,
            "taking_candidates": int((d["n_inserted"] > 0).sum()), "taking_candidates_share": round(float((d["n_inserted"] > 0).mean()), 4),
            "reach": {"k": int(reached.sum()), **cluster_bootstrap(reached.astype(float), cl, N_BOOT, SEED)},
            "rank_given_reach": {"n": int(len(r)), "answer_rank_by_p": {"1": int((r["answer_rank_by_p"] == 1).sum()), "2-3": int(r["answer_rank_by_p"].between(2, 3).sum()),
                                                                       "4-10": int(r["answer_rank_by_p"].between(4, 10).sum()), ">10": int((r["answer_rank_by_p"] > 10).sum())},
                                 "answer_inserted": int(r["answer_inserted"].sum()), "mrr_given_reach": round(float(r["rr"].mean()), 4) if len(r) else None},
            "answer_at_position": {str(int(k)): int(v) for k, v in pos.items()},
            "mrr": cluster_bootstrap(d["rr"].to_numpy(float), cl, N_BOOT, SEED),
            "mrr_ranker_neutralised": cluster_bootstrap(d["neutral_rr"].to_numpy(float), cl, N_BOOT, SEED),
            "neutralised_answer_inserted": int(d["neutral_answer_inserted"].sum())}


def two_sample(a: pd.DataFrame, b: pd.DataFrame, col: str = "rr", n: int = N_BOOT, seed: int = SEED) -> dict:
    """The difference of means a - b with a 95 % interval from resampling each panel's scaffold blocks independently."""
    rng = np.random.default_rng(seed)

    def prep(d):
        cl = d["block"].astype(str).to_numpy() if "block" in d else d["molecule_id"].to_numpy()
        u, inv = np.unique(cl, return_inverse=True)
        return np.bincount(inv, weights=d[col].to_numpy(float), minlength=len(u)), np.bincount(inv, minlength=len(u)).astype(float)
    (sa, ca), (sb, cb) = prep(a), prep(b)
    diffs = np.empty(n)
    for i in range(n):
        wa = np.bincount(rng.integers(0, len(sa), len(sa)), minlength=len(sa))
        wb = np.bincount(rng.integers(0, len(sb), len(sb)), minlength=len(sb))
        diffs[i] = (wa @ sa) / (wa @ ca) - (wb @ sb) / (wb @ cb)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"difference": round(float(a[col].mean() - b[col].mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def overlap(a: list, b: list) -> bool:
    return not (a[1] < b[0] or b[1] < a[0])


def main() -> None:
    proxy_doc = json.loads((ROOT / "results" / "rankers" / "class3" / "read_c3.json").read_text())
    pr = proxy_doc["readings"]["class 3, would-be 3"]
    py = proxy_doc["yield"]["would-be 3"]
    proxy = {"source": "results/rankers/class3/read_c3.json (tier 1 dev, would-be 3, class-3 condition)", "n": pr["n"], "mrr": pr["with"],
             "mrr_ci95": pr["paired"]["ci95"], "reach_k": py["answer_generated"], "reach": round(py["answer_generated"] / py["molecules"], 4),
             "reach_ci95_clopper_pearson": clopper_pearson(py["answer_generated"], py["molecules"]), "answer_inserted": py["answer_inserted"]}
    wa = proxy_doc["yield"]["would-be A"]
    proxy_a = {"n": proxy_doc["readings"]["class 3, would-be A"]["n"], "mrr": proxy_doc["readings"]["class 3, would-be A"]["with"],
               "mrr_ci95": proxy_doc["readings"]["class 3, would-be A"]["paired"]["ci95"], "reach": round(wa["answer_generated"] / wa["molecules"], 4)}
    doc = {"git_commit": git_commit(), "bootstrap": f"{N_BOOT} resamples of scaffold blocks (common.cluster_bootstrap), seed {SEED}",
           "proxy_would_be_3": proxy, "would_be_A_for_reference": proxy_a, "panels": {}}
    panels = {}
    for name in ("cohort", "multiplex", "multiplexlike", "t1check"):
        p = BUILD / f"read_{name}.parquet"
        if p.exists():
            panels[name] = pd.read_parquet(p)
    c = panels["cohort"]
    c["exposure"] = np.where(c["in_tier1"].astype(bool) | (c["ranker_split"] != "train"), "exposure-free (tier 1, or outside the ranker's training split)",
                             "exposure-affected (in the ranker's training split)")
    n_tims = int((c["stratum"] == "timsTOF").sum())
    headline = "timsTOF" if n_tims >= STRATUM_MIN_DEV else "all instruments"
    head = c[c["stratum"] == "timsTOF"] if headline == "timsTOF" else c
    cd = {"headline_stratum": headline, "headline": reading(head), "by_instrument": {k: reading(g) for k, g in c.groupby("stratum")},
          "by_source": {k: reading(g) for k, g in c.groupby("source")}, "by_chem_class": {k: reading(g) for k, g in c.groupby("chem_class")},
          "by_exposure": {k: reading(g) for k, g in c.groupby("exposure")},
          "by_source_and_class": {f"{s} | {k}": reading(g) for (s, k), g in c.groupby(["source", "chem_class"]) if len(g) >= 20}}
    doc["panels"]["cohort dev"] = cd
    for name in ("multiplex", "multiplexlike"):
        if name in panels:
            doc["panels"][f"excluded {name} dev"] = {"all": reading(panels[name]),
                                                     "by_timsTOF": {("timsTOF" if k else "other"): reading(g) for k, g in panels[name].groupby(panels[name]["n_tims_test_adduct_unflagged"] > 0)}}
    # the comparisons (pre-registered: intervals that do not overlap)
    h = cd["headline"]
    other = cd["by_source"].get("other sources", {"n": 0})
    comp = {"headline_vs_proxy": {"mrr_intervals_overlap": overlap(h["mrr"]["ci95"], proxy["mrr_ci95"]),
                                  "reach_intervals_overlap": overlap(h["reach"]["ci95"], proxy["reach_ci95_clopper_pearson"])}}
    comp["headline_vs_proxy"]["differs"] = not comp["headline_vs_proxy"]["mrr_intervals_overlap"] or not comp["headline_vs_proxy"]["reach_intervals_overlap"]
    if other.get("n"):
        comp["other_sources_vs_proxy"] = {"mrr_intervals_overlap": overlap(other["mrr"]["ci95"], proxy["mrr_ci95"]),
                                          "reach_intervals_overlap": overlap(other["reach"]["ci95"], proxy["reach_ci95_clopper_pearson"])}
        comp["other_sources_vs_proxy"]["differs"] = not comp["other_sources_vs_proxy"]["mrr_intervals_overlap"] or not comp["other_sources_vs_proxy"]["reach_intervals_overlap"]
    if "multiplex" in panels:
        m = panels["multiplex"]
        comp["cohort_minus_excluded_multiplex"] = {"mrr": two_sample(c, m, "rr"), "reach": two_sample(c.assign(r=c["reached"].astype(float)), m.assign(r=m["reached"].astype(float)), "r")}
        comp["other_sources_minus_excluded_multiplex"] = {"mrr": two_sample(c[c["source"] == "other sources"], m, "rr")}
    doc["comparisons"] = comp
    # the tier-C coverage: the benchmark's tier-C table is the multiplex structures in range (plus their library-only twins)
    mx = pd.read_parquet(BUILD / "multiplex_structures.parquet", columns=["metric_key", "block", "exact_mass"])
    inr = mx[(mx["exact_mass"] >= MASS_LO) & (mx["exact_mass"] <= MASS_HI)]
    tc = set(inr["metric_key"].dropna()) | set(inr["block"].dropna())
    cov = {}
    for name, d in panels.items():
        if "molecule_key" in d:
            cov[name] = {"n": int(len(d)), "covered": int(d["molecule_key"].isin(tc).sum()), "share": round(float(d["molecule_key"].isin(tc).mean()), 4)}
    doc["tier_c_coverage"] = cov
    if "t1check" in panels:
        t = panels["t1check"]
        got = {"molecules": int(len(t)), "with_candidates": int((t["n_candidates"] > 0).sum()), "answer_generated": int(t["reached"].sum()),
               "answer_inserted": int(t["answer_inserted"].sum()), "answer_at_position": {str(int(k)): int(v) for k, v in t.loc[t["answer_inserted"], "position"].value_counts().sort_index().items()},
               "mrr": round(float(t["rr"].mean()), 4)}
        ok = abs(got["answer_generated"] - py["answer_generated"]) <= 2 and abs(got["answer_inserted"] - py["answer_inserted"]) <= 2
        doc["pipeline_check"] = {"recorded": py, "recorded_mrr": pr["with"], "this_pipeline": got, "passes": ok,
                                 "rule": "answer generated and answer inserted each within 2 molecules of read_c3.json's would-be-3 yield"}
    write_json(EXP2 / "readings.json", doc)
    print(json.dumps({"headline": headline, "n": h["n"], "mrr": h["mrr"], "reach": h["reach"], "comparisons": comp}, indent=1))


def exposure_evidence() -> dict:
    """The full-minus-neutralised MRR (the ranker-derived features' contribution), paired per molecule with a scaffold-
    block bootstrap, on the cohort's exposure groups: in the ranker's training split, its validation split (not trained
    on, the same population), and the tier-1 molecules (excluded from training; the timsTOF stratum). Written to
    exp2/exposure.json."""
    c = pd.read_parquet(BUILD / "read_cohort.parquet")
    c["delta"] = c["rr"] - c["neutral_rr"]
    groups = {"ranker training split": c["ranker_split"] == "train", "ranker validation split": c["ranker_split"] == "val",
              "tier 1 (excluded from training)": c["ranker_split"] == "excluded", "all dev": pd.Series(True, index=c.index)}
    out = {}
    for name, m in groups.items():
        g = c[m]
        out[name] = {"n": int(len(g)), "mrr": cluster_bootstrap(g["rr"], g["block"], N_BOOT, SEED),
                     "mrr_neutralised": cluster_bootstrap(g["neutral_rr"], g["block"], N_BOOT, SEED),
                     "full_minus_neutralised": cluster_bootstrap(g["delta"], g["block"], N_BOOT, SEED),
                     "reach": round(float(g["reached"].mean()), 4) if len(g) else None,
                     "by_source": {k: int(v) for k, v in g["source"].value_counts().items()}}
    tr, va = c[groups["ranker training split"]], c[groups["ranker validation split"]]
    doc = {"git_commit": git_commit(), "groups": out,
           "training_minus_validation_delta": two_sample(tr, va, "delta"),
           "note": "the validation split is the ranker's own held-out molecules (used for its model selection, not as positives); "
                   "the tier-1 group is the timsTOF proxy remainder, a different population"}
    write_json(EXP2 / "exposure.json", doc)
    return doc


if __name__ == "__main__":
    if "--exposure" in sys.argv:
        print(json.dumps(exposure_evidence(), indent=1))
    else:
        main()
