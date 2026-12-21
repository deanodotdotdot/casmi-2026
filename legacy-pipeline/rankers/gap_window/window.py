"""Gap window: why dev answers fall outside the method's mass window, and what a wider tier-B window costs.

  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec /home/dean/mass-spec/.venv/bin/python -I rankers/gap_window/window.py

A diagnosis only: nothing is fitted, no table is rebuilt. For every tier-1 dev molecule (tier 1 minus the final slice,
whose rows are never loaded) the method's consensus neutral mass (predict.merge.molecule_query: the median over the
molecule's spectra of predict.search.neutral_mass(precursor m/z, adduct)) is compared with the answer's exact mass:

  ppm = (answer exact mass - method neutral mass) / method neutral mass * 1e6      (signed; the window is |ppm| <= w)

Writes results/gap/window/window.json (refuses to overwrite) and build/gap_window/per_molecule.parquet (not committed).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

OUT = ROOT / "results" / "gap" / "window" / "window.json"
PER_MOLECULE = ROOT / "build" / "gap_window" / "per_molecule.parquet"
RECORD = ("build/lab/stage-store/objects/ac5658eb60c3ca0d1c2d9fde65af255c2f648a3dcda136ca5bf6a8d5a637ef26/"
          "outputs/evaluation/result.json")  # the champion's evaluation record (as rankers/gap_anatomy/anatomy.py)
KEEP = "build/rankers/regroup/dev_glacier_clean.txt"
RESAMPLES, SEED = 2000, 0
WITHIN = (3, 5, 10, 20, 50)
SAMPLE = 200
README_ADDUCTS = ["[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+", "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-",
                  "[2M+H]+", "[2M+Na]+", "[2M-H]-", "[M]+", "[M+C2H4O2-H]-", "[M+2H]2+"]  # README.md, "Adducts"
NAMED = {"13C isotope": 1.003355, "H": 1.007825, "H2": 2.015650, "CH2": 14.015650, "O": 15.994915, "H2O": 18.010565}  # Da
ALT_PPM = 10.0


def r(x, k=3):
    return round(float(x), k)


def boot_index(n):
    return np.random.default_rng(SEED).integers(0, n, (RESAMPLES, n))


def dist(v, vc, ci=True):
    """Signed errors `v` (ppm) and the same minus each molecule's slice median `vc`: median and shares within WITHIN."""
    v, vc = np.asarray(v, float), np.asarray(vc, float)
    if not len(v):
        return {"n": 0}
    idx = boot_index(len(v)) if ci else None
    out = {"n": int(len(v)), "median_ppm": r(np.median(v)), "q25_ppm": r(np.percentile(v, 25)), "q75_ppm": r(np.percentile(v, 75)),
           "median_abs_ppm": r(np.median(np.abs(v)))}
    if ci:
        out["median_ci95"] = [r(x) for x in np.percentile(np.median(v[idx], axis=1), [2.5, 97.5])]

    def share(mask):
        m = mask.astype(float)
        d = {"share": r(m.mean(), 4), "count": int(m.sum())}
        if ci:
            d["ci95"] = [r(x, 4) for x in np.percentile(m[idx].mean(axis=1), [2.5, 97.5])]
        return d
    out["within"] = {str(w): share(np.abs(v) <= w) for w in WITHIN}
    out["within_after_slice_median"] = {str(w): share(np.abs(vc) <= w) for w in WITHIN}
    return out


def mean_ci(values):
    v = np.asarray(values, float)
    if not len(v):
        return {"n": 0}
    lo, hi = np.percentile(v[boot_index(len(v))].mean(axis=1), [2.5, 97.5])
    return {"n": int(len(v)), "mean": r(v.mean(), 4), "ci95": [r(lo, 4), r(hi, 4)]}


def other_adducts(precursor, labelled, answer_mass, table):
    """Adducts of `table` with the labelled adduct's polarity, other than it, under which the precursor gives the
    answer's mass within ALT_PPM."""
    from clean.adducts import ADDUCTS
    from predict.search import neutral_mass
    sign = np.sign(ADDUCTS[labelled][0])
    out = []
    for a in table:
        if a == labelled or np.sign(ADDUCTS[a][0]) != sign:
            continue
        m = neutral_mass(precursor, a)
        if m > 0 and abs(answer_mass - m) / m * 1e6 <= ALT_PPM:
            out.append(a)
    return out


def named_delta(delta, mass):
    for name, d in NAMED.items():
        for s in (1, -1):
            if abs(delta - s * d) <= ALT_PPM * 1e-6 * mass:
                return f"{'+' if s > 0 else '-'}{name}"
    return None


def pool_counts(path, windows):
    """{name: per-molecule count of pool rows of one tier with lo <= exact_mass < hi}; `windows`: {name: (lo, hi, tier)}.
    The pool is sorted by exact_mass; it is read one row group at a time, the columns exact_mass and tier only."""
    pf = pq.ParquetFile(path)
    col = pf.schema_arrow.names.index("exact_mass")
    counts = {k: np.zeros(len(w[0]), np.int64) for k, w in windows.items()}
    lo_all, hi_all = min(w[0].min() for w in windows.values()), max(w[1].max() for w in windows.values())
    prev, tiers, read = -np.inf, set(), 0
    for i in range(pf.metadata.num_row_groups):
        st = pf.metadata.row_group(i).column(col).statistics
        if st.min < prev:
            raise SystemExit("the pool is not sorted by exact_mass")
        prev = st.max
        if st.max < lo_all or st.min > hi_all:
            continue
        t = pf.read_row_group(i, columns=["exact_mass", "tier"])
        mass = t.column("exact_mass").to_numpy()
        if np.isnan(mass).any() or (np.diff(mass) < 0).any():
            raise SystemExit(f"row group {i}: exact_mass is not sorted or has NaN")
        tier = t.column("tier").combine_chunks()
        tiers.update(pc.unique(tier).to_pylist())
        cum = {x: np.r_[0, np.cumsum(pc.equal(tier, x).to_numpy(zero_copy_only=False))] for x in ("A", "B")}
        for name, (lo, hi, x) in windows.items():
            counts[name] += cum[x][np.searchsorted(mass, hi)] - cum[x][np.searchsorted(mass, lo)]
        read += 1
    return counts, {"row_groups": pf.metadata.num_row_groups, "row_groups_read": read, "rows": pf.metadata.num_rows, "tiers_seen": sorted(tiers)}


def count_stats(c):
    c = np.asarray(c, float)
    return {"n": int(len(c)), "median": r(np.median(c), 1), "mean": r(c.mean(), 1), "p90": r(np.percentile(c, 90), 1), "max": int(c.max()), "sum": int(c.sum())}


def main():
    from labtools.artifacts import read_json
    from labtools.evaluate import Inputs, ids_file
    from predict.search import neutral_mass
    from clean.adducts import ADDUCTS
    from rankers.realistic import dev_mask
    if OUT.exists():
        raise SystemExit(f"{OUT} exists: completed evidence is not overwritten")
    inputs = Inputs(os.environ["MASS_SPEC_INPUT_ROOT"])
    params = read_json(ROOT / "predict" / "merge_params.json")
    w_b, w_a = float(params["window_ppm"]), float(params["variants"]["merge_rerank_combined3_regroup_top300_poolstruct"]["window_ppm_A"])

    # the dev molecules: tier 1 minus the final slice; final-slice rows are never loaded
    answers_path = inputs.path("build/benchmark/tier1_answers.parquet")
    all_ids = [str(m) for m in pq.read_table(answers_path, columns=["molecule_id"]).column(0).to_pylist()]
    dev = sorted(m for m, ok in zip(all_ids, dev_mask(all_ids)) if ok)
    only = [("molecule_id", "in", dev)]
    ans = pq.read_table(answers_path, columns=["molecule_id", "exact_mass", "slice", "query_lib", "refs", "molecular_formula"], filters=only).to_pandas()
    ans["molecule_id"] = ans["molecule_id"].astype(str)
    mol = ans.set_index("molecule_id").loc[dev]
    q = pq.read_table(inputs.path("build/benchmark/tier1_queries.parquet"), columns=["molecule_id", "spectrum_id", "adduct", "precursor_mz", "instrument_type"],
                      filters=only).to_pandas()
    q["molecule_id"] = q["molecule_id"].astype(str)
    feats = pq.read_table(inputs.path("build/merge/features_t1_AB.parquet"), columns=["molecule_id", "answer_in_window", "would_be", "ppm"],
                          filters=only + [("condition", "==", "class2")]).to_pandas()
    feats["molecule_id"] = feats["molecule_id"].astype(str)
    table_ppm = sorted(set(feats["ppm"].astype(float)))
    f1 = feats.drop_duplicates("molecule_id").set_index("molecule_id")
    if set(f1.index) != set(dev):
        raise SystemExit("the features table does not hold every dev molecule")
    keep = ids_file(inputs.path(KEEP))

    # 1. the signed error per spectrum and per molecule (the method's consensus mass: the median over the spectra)
    q["neutral"] = [neutral_mass(mz, a) for mz, a in zip(q["precursor_mz"], q["adduct"])]
    q["answer_mass"] = q["molecule_id"].map(mol["exact_mass"])
    q["ppm"] = (q["answer_mass"] - q["neutral"]) / q["neutral"] * 1e6
    q["slice"] = q["molecule_id"].map(mol["slice"])
    g = q.groupby("molecule_id")
    mol["mass_method"] = g["neutral"].median().reindex(dev)
    mol["n_spectra"] = g.size().reindex(dev)
    mol["ppm"] = (mol["exact_mass"] - mol["mass_method"]) / mol["mass_method"] * 1e6
    mol["best_spectrum_abs_ppm"] = g["ppm"].agg(lambda s: float(np.abs(s).min())).reindex(dev)
    mol["refs0"] = mol["refs"].astype(str) == "0"
    mol["would_be"] = f1["would_be"].reindex(dev)
    mol["answer_in_window"] = f1["answer_in_window"].reindex(dev).astype(bool)
    mol["glacier_clean"] = mol.index.isin(keep)
    slice_median = mol.groupby("slice")["ppm"].median()
    mol["ppm_centred"] = mol["ppm"] - mol["slice"].map(slice_median)
    q["ppm_centred"] = q["ppm"] - q["slice"].map(q.groupby("slice")["ppm"].median())
    ab = mol["would_be"].isin(["A", "B"])
    test_like = mol["glacier_clean"] & mol["refs0"]

    result = {"sign": "ppm = (answer exact mass - method neutral mass) / method neutral mass * 1e6; the method's neutral mass is the median over "
                      "the molecule's query spectra of predict.search.neutral_mass(precursor_mz, adduct) (predict.merge.molecule_query)",
              "bootstrap": {"resamples": RESAMPLES, "seed": SEED, "over": "molecules"},
              "method_windows_ppm": {"tier_B": w_b, "tier_A": w_a, "features_table_answer_in_window": table_ppm},
              "selection": {"n_dev": len(dev), "n_spectra": int(len(q)), "by_slice": mol["slice"].value_counts().to_dict(),
                            "by_would_be": mol["would_be"].value_counts().to_dict(), "refs0_by_slice": mol.loc[mol["refs0"], "slice"].value_counts().to_dict(),
                            "instrument_types": q["instrument_type"].value_counts().to_dict(), "n_glacier_clean_AB": int((mol["glacier_clean"] & ab).sum())}}

    # the check: |ppm| against the re-ranker table's mass_error_ppm of the answer's rows (features_t1_AB's `ppm` column is
    # the table's window width, a constant, so it cannot serve)
    rr_rows = pq.read_table(inputs.path("build/merge/rerank_t1_top300.parquet"), columns=["molecule_id", "mass_error_ppm"],
                            filters=only + [("condition", "==", "class2"), ("is_answer", "==", True)]).to_pandas()
    rr_rows["molecule_id"] = rr_rows["molecule_id"].astype(str)
    tab = rr_rows.groupby("molecule_id")["mass_error_ppm"].agg(["min", "max"])
    d = (mol["ppm"].abs().reindex(tab.index) - tab["min"]).abs()
    result["check_against_rerank_table"] = {
        "table": "build/merge/rerank_t1_top300.parquet, class2, is_answer rows, mass_error_ppm (predict/rerank.py)",
        "molecules_compared": int(len(tab)), "max_abs_difference_ppm": r(d.max(), 6), "agree_within_0.001_ppm": int((d <= 1e-3).sum()),
        "answer_rows_disagree_among_themselves": int((tab["max"] - tab["min"] > 1e-3).sum()),
        "note": "features_t1_AB.parquet's `ppm` is its window width (constant %s), not a row's error" % table_ppm}

    # 2. the distribution
    groups = {"all": np.ones(len(mol), bool)}
    for s in ("gnps", "np", "tb"):
        groups[f"slice_{s}"] = (mol["slice"] == s).to_numpy()
    groups["refs0"], groups["refs_ge1"] = mol["refs0"].to_numpy(), ~mol["refs0"].to_numpy()
    groups["slice_gnps_refs_ge1"] = ((mol["slice"] == "gnps") & ~mol["refs0"]).to_numpy()
    for wb in ("A", "B", "3"):
        groups[f"would_be_{wb}"] = (mol["would_be"] == wb).to_numpy()
        groups[f"would_be_{wb}_refs0"] = ((mol["would_be"] == wb) & mol["refs0"]).to_numpy()
        groups[f"would_be_{wb}_refs_ge1"] = ((mol["would_be"] == wb) & ~mol["refs0"]).to_numpy()
    one = (mol["n_spectra"] == 1).to_numpy()
    for name, base in (("slice_gnps_refs0", groups["refs0"]), ("slice_gnps_refs_ge1", groups["slice_gnps_refs_ge1"]), ("slice_np", groups["slice_np"])):
        groups[f"{name}_one_spectrum"], groups[f"{name}_two_or_more_spectra"] = base & one, base & ~one
    for wb in ("A", "B"):
        groups[f"glacier_clean_would_be_{wb}_refs0"] = (test_like & (mol["would_be"] == wb)).to_numpy()
        groups[f"glacier_clean_would_be_{wb}_refs_ge1"] = (mol["glacier_clean"] & ~mol["refs0"] & (mol["would_be"] == wb)).to_numpy()
    result["slice_median_ppm"] = {s: r(v) for s, v in slice_median.items()}
    result["distribution_per_molecule"] = {k: dist(mol.loc[m, "ppm"], mol.loc[m, "ppm_centred"]) for k, m in groups.items()}
    per_spec = {"all": np.ones(len(q), bool)}
    for s in ("gnps", "np", "tb"):
        per_spec[f"slice_{s}"] = (q["slice"] == s).to_numpy()
    for a in sorted(set(q["adduct"])):
        per_spec[f"adduct_{a}"] = (q["adduct"] == a).to_numpy()
        per_spec[f"slice_np_adduct_{a}"] = ((q["adduct"] == a) & (q["slice"] == "np")).to_numpy()
    result["distribution_per_spectrum"] = {k: dist(q.loc[m, "ppm"], q.loc[m, "ppm_centred"], ci=False) for k, m in per_spec.items() if m.any()}
    result["distribution_per_spectrum_note"] = "per spectrum, no intervals (spectra of one molecule are not independent); centred on the slice's per-spectrum median"

    edges = [-20, -15, -10, -5, -3, 0, 3, 5, 10, 15, 20]
    result["histogram_per_molecule"] = {"edges_ppm": edges, **{k: np.histogram(mol.loc[groups[k], "ppm"], bins=edges)[0].tolist()
                                                               for k in ("refs0", "slice_gnps_refs_ge1", "slice_np", "slice_tb")}}
    meta_ppm = pq.read_table(inputs.path("build/benchmark/tier1_meta.parquet"), columns=["precursor_error_ppm"], filters=only).column(0).to_numpy()
    from clean.schema import PPM_LIMIT
    result["error_range"] = {"max_abs_ppm_per_molecule": r(mol["ppm"].abs().max()), "max_abs_ppm_per_spectrum": r(q["ppm"].abs().max()),
                             "cleaning_limit_ppm": PPM_LIMIT, "tier1_meta_precursor_error_ppm_min_max": [r(meta_ppm.min()), r(meta_ppm.max())],
                             "note": "clean/schema.py drops records beyond PPM_LIMIT, so no dev record can be further out"}
    # answer-free: the scatter of the neutral mass between the spectra of one molecule (molecules with two or more spectra)
    spread = (g["neutral"].max() - g["neutral"].min()) / g["neutral"].median() * 1e6
    spread = spread.reindex(dev)
    result["within_molecule_spread_ppm"] = {}
    for name in ("slice_gnps_refs0", "slice_gnps_refs_ge1", "slice_np", "slice_tb"):
        v = spread[(groups["refs0"] if name == "slice_gnps_refs0" else groups[name]) & ~one].to_numpy(float)
        result["within_molecule_spread_ppm"][name] = {"n": int(len(v)), "median": r(np.median(v)), "p90": r(np.percentile(v, 90)),
                                                      "share_over_5": r((v > 5).mean(), 4), "share_over_10": r((v > 10).mean(), 4)}

    # the features table's flag against the error: is a miss a matter of mass?
    inside = mol["ppm"].abs() <= table_ppm[0]
    result["flag_against_error"] = {wb: {f"answer_in_window_{a}__abs_ppm_{'le' if b else 'gt'}_{table_ppm[0]:g}": int(((mol["would_be"] == wb) & (mol["answer_in_window"] == a) & (inside == b)).sum())
                                         for a in (True, False) for b in (True, False)} for wb in ("A", "B", "3")}

    # 3. the misses: would-be A or B molecules whose answer_in_window is False (the 5 ppm windows of the features table)
    record = read_json(inputs.path(RECORD))
    champion = {k: pd.DataFrame(record["per_molecule"][k]).assign(molecule_id=lambda x: x["molecule_id"].astype(str)).set_index("molecule_id")
                for k in ("class2_A", "regrouped_kept", "regrouped_resampled")}
    rows = []
    for m in mol.index[ab & ~mol["answer_in_window"]]:
        x, s = mol.loc[m], q[q["molecule_id"] == m]
        a_ppm = abs(x["ppm"])
        cls = "inside_5ppm" if a_ppm <= w_b else "a_within_10ppm" if a_ppm <= 10 else "b_10_to_50ppm" if a_ppm <= 50 else "c_beyond_50ppm"
        alt_readme = sorted({a for mz, lab in zip(s["precursor_mz"], s["adduct"]) for a in other_adducts(mz, lab, x["exact_mass"], README_ADDUCTS)})
        alt_all = sorted({a for mz, lab in zip(s["precursor_mz"], s["adduct"]) for a in other_adducts(mz, lab, x["exact_mass"], list(ADDUCTS))})
        delta = float(x["exact_mass"] - x["mass_method"])
        name = named_delta(delta, x["mass_method"])
        if cls != "c_beyond_50ppm":
            why = None
        elif alt_readme:
            why = "label: the precursor matches the answer as " + ", ".join(alt_readme)
        elif alt_all:
            why = "label: the precursor matches the answer as " + ", ".join(alt_all) + " (train's wider vocabulary)"
        elif x["best_spectrum_abs_ppm"] <= 10:
            why = "aggregation: one spectrum matches within 10 ppm, the median over the spectra does not"
        elif name:
            why = f"no adduct matches; the answer differs from the precursor's mass by {name}"
        else:
            why = "no adduct of the table matches: the record does not match its structure"
        key = "class2_A" if x["would_be"] == "A" else "regrouped_kept"
        rows.append({"molecule_id": m, "slice": x["slice"], "query_lib": x["query_lib"], "refs": str(x["refs"]), "would_be": x["would_be"],
                     "glacier_clean": bool(x["glacier_clean"]), "formula": x["molecular_formula"], "answer_mass": r(x["exact_mass"], 5),
                     "ppm": r(x["ppm"], 2), "delta_da": r(delta, 5), "class": cls, "n_query_spectra": int(x["n_spectra"]),
                     "adducts": s["adduct"].value_counts().to_dict(), "spectrum_ppm": [r(v, 2) for v in s["ppm"]],
                     "other_adducts_within_10ppm_readme": alt_readme, "other_adducts_within_10ppm_all": alt_all, "named_delta": name, "why": why,
                     "champion_retrieved": bool(champion[key]["retrieved"].get(m)) if m in champion[key].index else None})
    rows.sort(key=lambda z: (not z["glacier_clean"], z["refs"] != "0", abs(z["ppm"])))

    def tally(sel):
        out = {"n": len(sel), "by_class": {}, "by_why": {}, "by_would_be_and_class": {}, "one_query_spectrum": sum(z["n_query_spectra"] == 1 for z in sel)}
        for z in sel:
            out["by_class"][z["class"]] = out["by_class"].get(z["class"], 0) + 1
            k = f"{z['would_be']}:{z['class']}"
            out["by_would_be_and_class"][k] = out["by_would_be_and_class"].get(k, 0) + 1
            if z["why"]:
                w = z["why"].split(":")[0]
                out["by_why"][w] = out["by_why"].get(w, 0) + 1
        return out
    sets = {"glacier_clean_refs0": [z for z in rows if z["glacier_clean"] and z["refs"] == "0"],
            "glacier_clean_refs_ge1": [z for z in rows if z["glacier_clean"] and z["refs"] != "0"],
            "not_glacier_clean": [z for z in rows if not z["glacier_clean"]]}
    result["misses"] = {k: {"summary": tally(v), "molecules": v} for k, v in sets.items()}

    # 4. the cost of a wider tier-B window: pool rows per window, the seeded sample and every dev molecule
    m0 = mol["mass_method"].to_numpy(float)
    centre = m0 * (1 + mol["slice"].map(slice_median).to_numpy(float) * 1e-6)

    def bounds(c, w):
        return c * (1 - w * 1e-6), c * (1 + w * 1e-6)
    windows = {"B_5ppm": (*bounds(m0, 5), "B"), "B_10ppm": (*bounds(m0, 10), "B"), "B_recentred_3ppm": (*bounds(centre, 3), "B"),
               "B_recentred_5ppm": (*bounds(centre, 5), "B"), "A_10ppm": (*bounds(m0, 10), "A")}
    counts, pool_facts = pool_counts(inputs.path("build/pool/pool.parquet"), windows)
    for k, c in counts.items():
        mol[f"rows_{k}"] = c
    sample = np.sort(np.random.default_rng(SEED).choice(len(dev), SAMPLE, replace=False))
    in_sample = np.zeros(len(dev), bool)
    in_sample[sample] = True
    cost_groups = {"sample_200": in_sample, "all_dev": np.ones(len(dev), bool), "all_dev_would_be_AB": ab.to_numpy(),
                   "all_dev_slice_np": (mol["slice"] == "np").to_numpy(), "all_dev_slice_gnps": (mol["slice"] == "gnps").to_numpy()}
    result["window_cost"] = {"pool": pool_facts, "sample": {"n": SAMPLE, "seed": SEED, "from": "the sorted dev ids, without replacement",
                                                             "by_slice": mol.loc[in_sample, "slice"].value_counts().to_dict()},
                             "window_semantics": "lo <= exact_mass < hi with lo, hi = c (1 -/+ w 1e-6) (predict.merge); recentred: c = mass (1 + slice median ppm 1e-6)",
                             "rows": {g_: {k: count_stats(c[m]) for k, c in counts.items()} | {
                                 "ratio_of_sums_B_10_over_5": r(counts["B_10ppm"][m].sum() / counts["B_5ppm"][m].sum()),
                                 "ratio_of_sums_B_recentred_3_over_5": r(counts["B_recentred_3ppm"][m].sum() / counts["B_5ppm"][m].sum()),
                                 "ratio_of_sums_B_recentred_5_over_5": r(counts["B_recentred_5ppm"][m].sum() / counts["B_5ppm"][m].sum())}
                                      for g_, m in cost_groups.items()}}

    # what each tier-B window would hold of the answers (recall of the answer's mass; would-be B, and the test-like sets)
    def recall(m):
        v, vc = mol.loc[m, "ppm"].abs().to_numpy(), mol.loc[m, "ppm_centred"].abs().to_numpy()
        return {"n": int(m.sum()), "B_5ppm": int((v <= 5).sum()), "B_10ppm": int((v <= 10).sum()), "B_recentred_3ppm": int((vc <= 3).sum()),
                "B_recentred_5ppm": int((vc <= 5).sum()), "beyond_10ppm": int((v > 10).sum()), "beyond_50ppm": int((v > 50).sum())}
    result["answer_mass_recall_by_window"] = {k: recall(groups[k]) for k in (
        "glacier_clean_would_be_B_refs0", "glacier_clean_would_be_A_refs0", "glacier_clean_would_be_B_refs_ge1", "glacier_clean_would_be_A_refs_ge1",
        "would_be_B_refs0", "would_be_A_refs0", "would_be_B", "would_be_A", "slice_np", "slice_tb", "slice_gnps", "refs0", "refs_ge1")}

    # 5. the test-like reading with and without the records that no window reaches (the champion's recorded per-molecule RR)
    beyond10, beyond50 = set(mol.index[mol["ppm"].abs() > 10]), set(mol.index[mol["ppm"].abs() > 50])
    beyond5 = set(mol.index[mol["ppm"].abs() > 5])
    reading = {}
    for label, key, wb in (("T-A", "class2_A", "A"), ("T-B kept", "regrouped_kept", "B"), ("T-B resampled", "regrouped_resampled", "B")):
        for part, mask in (("refs0", test_like), ("refs_ge1", mol["glacier_clean"] & ~mol["refs0"])):
            ids = [m for m in champion[key].index if m in mol.index and mask[m] and mol.at[m, "would_be"] == wb]
            rr = champion[key]["candidate_rr"].reindex(ids).to_numpy(float)
            sel50, sel10 = np.array([m not in beyond50 for m in ids]), np.array([m not in beyond10 for m in ids])
            sel5 = np.array([m not in beyond5 for m in ids])
            reading[f"{label} {part}"] = {"within_5ppm": mean_ci(rr[sel5]), "rr_of_5_to_10ppm": mean_ci(rr[~sel5 & sel10]), "all": mean_ci(rr), "without_beyond_50ppm": mean_ci(rr[sel50]), "without_beyond_10ppm": mean_ci(rr[sel10]),
                                          "rr_of_beyond_10ppm": mean_ci(rr[~sel10])}
    result["champion_mrr_with_and_without_unreachable_records"] = reading
    p1, c1, p2a, p2b = 0.19, 0.914, 0.28, 0.16  # the manager's brief: board shares and the champion's class-1 reading
    share5 = result["distribution_per_molecule"]["slice_np"]["within"]["5"]["share"]
    board = {"source": "the brief's shares (p1 0.19, p2A 0.28, p2B 0.16) and class-1 reading 0.914; class 3 counted as 0",
             "np_like_note": "np_like: T-A without the records beyond 10 ppm (tier A is searched at 10 ppm); T-B as the np slice's share within 5 ppm "
                             "times the reading of the records within 5 ppm (an answer outside the window scores 0)", "np_share_within_5ppm": share5}
    for t in ("kept", "resampled"):
        a, b = reading["T-A refs0"], reading[f"T-B {t} refs0"]
        board[t] = {"all_refs0": r(p1 * c1 + p2a * a["all"]["mean"] + p2b * b["all"]["mean"], 4),
                    "without_beyond_10ppm": r(p1 * c1 + p2a * a["without_beyond_10ppm"]["mean"] + p2b * b["without_beyond_10ppm"]["mean"], 4),
                    "np_like": r(p1 * c1 + p2a * a["without_beyond_10ppm"]["mean"] + p2b * share5 * b["within_5ppm"]["mean"], 4)}
    result["expected_board"] = board
    tl = mol[test_like & ab]
    result["artefact_ids"] = {
        "note": "GLACIER-clean refs-0 would-be A/B dev molecules whose answer mass no window considered here reaches (beyond 10 ppm; none is "
                "beyond 20 ppm, the cleaning limit). They are noisy precursor records, not label or structure errors",
        "glacier_clean_refs0_beyond_50ppm": sorted(tl.index[tl["ppm"].abs() > 50]),
        "glacier_clean_refs0_10_to_50ppm": sorted(tl.index[(tl["ppm"].abs() > 10) & (tl["ppm"].abs() <= 50)]),
        "all_dev_beyond_50ppm": sorted(beyond50), "all_dev_10_to_50ppm": sorted(beyond10 - beyond50)}

    result["inputs"] = {k: v for k, v in sorted(inputs.identities.items())}
    result["git_commit"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    PER_MOLECULE.parent.mkdir(parents=True, exist_ok=True)
    mol.reset_index().to_parquet(PER_MOLECULE, index=False)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: result[k] for k in ("selection", "check_against_rerank_table", "slice_median_ppm", "flag_against_error")}, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
