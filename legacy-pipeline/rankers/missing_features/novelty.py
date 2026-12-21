"""Post-hoc feature deltas on the existing novelty curves; no training or final-slice reads.

MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec python -I rankers/missing_features/novelty.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

INPUT = Path(os.environ.get("MASS_SPEC_INPUT_ROOT", ROOT))
RESULTS = ROOT / "results/missing_features"
CHART = INPUT.parent / "mass-spec-c3x-manager/results/c3x/manager/novelty/curves.json"
COST = INPUT.parent / "mass-spec-main/results/dn15/learned/cost_base.csv"
NOVELTY = ROOT / "results/evaluation/class3-radius/exp1/novelty_per_molecule.parquet"
BANDS = ("<0.5", "0.5-0.7", "0.7-0.85", ">=0.85")
BOOT, SEED = 4000, 20261108
LABELS = {"class1_refs": "Class 1 (references visible)", "class2_A": "Class 2, tier A",
          "class2_B": "Class 2, tier B, plain", "regrouped_mean": "Class 2, tier B, regrouped (test-like)"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bootstrap(v, rng):
    return v[rng.integers(0, len(v), (BOOT, len(v)))].mean(axis=1)


def interval(v):
    return [float(x) for x in np.percentile(v, [2.5, 97.5])]


def stats(f):
    if not len(f):
        return {"n": 0, "delta": None, "ci95": None}
    d = f.delta.to_numpy(float)
    return {"n": len(f), "baseline_mrr": float(f.baseline_rr.mean()), "candidate_mrr": float(f.candidate_rr.mean()),
            "delta": float(d.mean()), "ci95": interval(bootstrap(d, np.random.default_rng(SEED))),
            "better": int((d > 0).sum()), "worse": int((d < 0).sum()), "unchanged": int((d == 0).sum()),
            "baseline_perfect": int((f.baseline_rr == 1).sum()),
            "candidate_repairs_to_perfect": int(((f.baseline_rr < 1) & (f.candidate_rr == 1)).sum()),
            "candidate_breaks_perfect": int(((f.baseline_rr == 1) & (f.candidate_rr < 1)).sum())}


def interaction(first, second):
    """Difference in feature effect, first population minus second, not baseline MRR."""
    if not len(first) or not len(second):
        return {"n_first": len(first), "n_second": len(second), "delta": None, "ci95": None}
    a, b = first.delta.to_numpy(float), second.delta.to_numpy(float)
    rng = np.random.default_rng(SEED)
    return {"n_first": len(a), "n_second": len(b), "delta": float(a.mean() - b.mean()),
            "ci95": interval(bootstrap(a, rng) - bootstrap(b, rng))}


def main():
    target = RESULTS / "novelty.json"
    assert not target.exists(), "completed diagnosis cannot be overwritten"
    paths = {"novelty": NOVELTY, "chart": CHART, "cost_base": COST,
             "metadata": INPUT / "build/benchmark/tier1_answers.parquet",
             "folds": ROOT / "results/gap/crossfit/folds.json"}
    folds = json.loads(paths["folds"].read_text())["fold"]
    allowed = set(folds)
    assert len(allowed) == 609
    final_ids = {s.strip() for s in (ROOT / "benchmark/frozen/final_slice_t1.txt").read_text().splitlines()
                 if s.strip() and not s.startswith("#")}
    assert not allowed & final_ids
    meta = pd.read_parquet(paths["metadata"], columns=["molecule_id", "refs", "n_reference_spectra", "slice"])
    meta = meta[meta.molecule_id.isin(allowed)].copy()
    meta["no_reference"] = meta.refs.astype(str).eq("0")
    assert (meta.no_reference == meta.n_reference_spectra.eq(0)).all()
    assert int(meta.no_reference.sum()) == 129
    nov = pd.read_parquet(NOVELTY)
    nov = nov[(nov.condition == "exact") & nov.qid.isin(allowed)][["qid", "nn_lib"]]
    meta = meta.merge(nov, left_on="molecule_id", right_on="qid", validate="one_to_one").drop(columns="qid")
    assert len(meta) == 609 and np.isfinite(meta.nn_lib).all()
    meta["band"] = pd.cut(meta.nn_lib, [0, .5, .7, .85, 1.000001], labels=BANDS, right=False).astype(str)
    assert meta.band.isin(BANDS).all()
    cost = pd.read_csv(COST)
    chart = json.loads(CHART.read_text())
    doc = {"scope": "post-hoc; 609 existing crossfit molecules; no training or class-3/final-slice reads",
           "bootstrap": {"resamples": BOOT, "seed": SEED, "unit": "molecule", "multiplicity_adjusted": False},
           "definitions": {"nn_lib": "Exact class-3 visibility; other library structures, tier-1 answers and aliases excluded",
                           "no_reference": "refs=0: zero assembled non-query reference spectra; not global public-data absence"},
           "checks": {"molecules": len(meta), "refs0": int(meta.no_reference.sum()), "chart_parity": {}}, "arms": {}}
    joined_arms = []
    for arm in ("detail", "losses"):
        path = RESULTS / f"{arm}_seed0_per_molecule.csv"
        paths[arm] = path
        f = pd.read_csv(path)
        f = f[f.molecule_id.isin(allowed)].copy()
        check = f.merge(cost, on=["group", "fold", "molecule_id"], how="outer", validate="one_to_one", indicator=True)
        assert (check._merge == "both").all()
        assert (check.baseline_rank == check.base_rank).all()
        assert (f.molecule_id.map(folds) == f.fold).all()
        k = f[f.group == "regrouped_kept"].set_index("molecule_id").sort_index()
        s = f[f.group == "regrouped_resampled"].set_index("molecule_id").sort_index()
        assert k.index.equals(s.index)
        mean = k.reset_index()[["molecule_id", "fold"]]
        mean["group"] = "regrouped_mean"
        for col in ("baseline_rr", "candidate_rr"):
            mean[col] = (k[col].to_numpy() + s[col].to_numpy()) / 2
        f = pd.concat([f, mean], ignore_index=True)
        f = f.merge(meta, on="molecule_id", validate="many_to_one")
        f["delta"] = f.candidate_rr - f.baseline_rr
        f["arm"] = arm
        joined_arms.append(f)
        output = {}
        for group, g in f.groupby("group", sort=False):
            bands = {band: stats(g[g.band == band]) for band in BANDS}
            refs = {name: stats(g[g.no_reference == flag]) for flag, name in ((False, "has_reference"), (True, "no_reference"))}
            joint = {name: {band: stats(g[(g.no_reference == flag) & (g.band == band)]) for band in BANDS}
                     for flag, name in ((False, "has_reference"), (True, "no_reference"))}
            output[group] = {"overall": stats(g), "bands": bands, "references": refs, "joint": joint,
                             "near_minus_far_effect": interaction(g[g.nn_lib >= .7], g[g.nn_lib < .7]),
                             "no_reference_minus_reference_effect": interaction(g[g.no_reference], g[~g.no_reference]),
                             "near_minus_far_within_references": {
                                 name: interaction(g[(g.no_reference == flag) & (g.nn_lib >= .7)],
                                                   g[(g.no_reference == flag) & (g.nn_lib < .7)])
                                 for flag, name in ((False, "has_reference"), (True, "no_reference"))}}
            if group in LABELS:
                old = chart["populations"][LABELS[group]]
                assert len(g) == old["n"] and abs(g.baseline_rr.mean() - old["mrr"]) <= .000051
                for b in old["bands"]:
                    part = g[g.band == b["band"]]
                    assert len(part) == b["n"] and abs(part.baseline_rr.mean() - b["mrr"]) <= .000051
                doc["checks"]["chart_parity"][group] = {"n": len(g), "all_band_counts_and_means_match": True}
        doc["arms"][arm] = output
    doc["inputs_sha256"] = {name: {"path": str(p), "sha256": sha(p)} for name, p in paths.items()}
    pd.concat(joined_arms, ignore_index=True).to_csv(RESULTS / "novelty_per_molecule.csv", index=False)
    target.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    lines = ["# Feature deltas by novelty and reference coverage", "", "Post-hoc, paired held-out predictions; nominal 95% intervals.", ""]
    for arm, out in doc["arms"].items():
        lines += [f"## {arm}", "", "| Group / cut | n | Baseline MRR | Feature delta [95% CI] | Better / worse |",
                  "|---|---:|---:|---:|---:|"]
        for group in ("class1_refs", "class2_A", "class2_B", "regrouped_mean"):
            for cut, row in list(out[group]["bands"].items()) + list(out[group]["references"].items()):
                if row["n"]:
                    lo, hi = row["ci95"]
                    lines.append(f"| {group}: {cut} | {row['n']} | {row['baseline_mrr']:.4f} | {row['delta']:+.4f} [{lo:+.4f}, {hi:+.4f}] | {row['better']} / {row['worse']} |")
        lines += ["", "Feature-effect interactions (difference in deltas):", "",
                  "| Group | Near minus far [95% CI] | No reference minus reference [95% CI] |", "|---|---:|---:|"]
        for group in ("class2_A", "class2_B", "regrouped_mean"):
            formatted = []
            for name in ("near_minus_far_effect", "no_reference_minus_reference_effect"):
                row = out[group][name]
                lo, hi = row["ci95"]
                formatted.append(f"{row['delta']:+.4f} [{lo:+.4f}, {hi:+.4f}]")
            lines.append(f"| {group} | " + " | ".join(formatted) + " |")
        lines.append("")
    (RESULTS / "novelty_tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
