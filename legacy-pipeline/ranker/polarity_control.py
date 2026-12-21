"""The count-controlled polarity split of several scored runs side by side, and paired between runs, from the committed
polarity JSONs alone (results/benchmark/ranker_<run>_polarity@pool<tiers>_t<tier>_class2.json, written by
score.py --split-polarity --polarity-draws N), with benchmark.scorer.paired_difference at its defaults.

  .venv/bin/python -I ranker/polarity_control.py results/ranker/polarity_control.json E2 E4 E0c --pairs E4:E2 E0c:E2 [--tiers 1 2] [--pool-tiers A]

Per run and tier, over the both-mode molecules (queries of both polarities): the all-spectra rows (`<combine>_positive_only`
against `<combine>_negative_only`, for max and mean) and their gap; the one-spectrum rows (one positive-mode and one
negative-mode spectrum per molecule, drawn by score.draw_spectra; each molecule's reciprocal rank averaged over the
draws; with one spectrum max and mean coincide) and their gap, with every draw's own gap; the every-spectrum limit; the
count control (the all-spectra gap minus the one-spectrum gap per molecule, and the share of the gap one spectrum per side
removes); the breakdowns by adduct and by peak count, copied from the JSON; and the adduct head-to-heads computed from its
per-spectrum ranks (`adduct_pairs`: on the molecules with spectra of both adducts, each molecule's reciprocal rank
averaged over its spectra of one adduct against the same over the other, paired; [M+H]+ against each negative adduct,
and each positive adduct against [M-H]-); and the peak-count breakdown by the drawn spectrum (`drawn_peaks`: each spectrum
weighted by its chance of being drawn, one over its molecule's spectra of that polarity, so every molecule weighs one per
polarity as in the one-spectrum rows; the expected number of molecules whose drawn spectrum falls in each bin, the
weighted MRR@25 with a bootstrap interval over molecules, and the spectrum-weighted MRR of each polarity for contrast).
Per pair (first minus second, the same
molecules and, by construction, the same drawn spectra, which is checked): the difference of the one-spectrum rows, of
the every-spectrum rows, of the all-spectra `max` rows, and the change of each gap ((rr_pos - rr_neg) of the first minus
the same of the second, per molecule).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmark import RESULTS as BENCH_RESULTS  # noqa: E402
from benchmark.scorer import paired_difference  # noqa: E402
from ranker.score import PEAK_BINS, peak_bin_label  # noqa: E402

SIDES = ("positive", "negative")
PROTONATED, DEPROTONATED = "[M+H]+", "[M-H]-"


def load(run: str, tier: int, pool_tiers: str = "A", condition: str = "class2", results=BENCH_RESULTS) -> dict:
    doc = json.loads((Path(results) / f"ranker_{run}_polarity@pool{pool_tiers}_t{tier}_{condition}.json").read_text())
    if "one_spectrum" not in doc:
        raise ValueError(f"{run} t{tier}: no one_spectrum key (score.py --split-polarity --polarity-draws N)")
    return doc


def table(ids, values) -> pd.DataFrame:
    return pd.DataFrame({"molecule_id": list(ids), "rr": [float(v) for v in values]})


def adduct_pairs(per_spectrum: dict) -> dict:
    """Head-to-heads of two adducts on the molecules with spectra of both: per molecule the reciprocal rank averaged over
    its spectra of each adduct (each spectrum ranking the window alone), then MRR of each and the paired difference
    first minus second. [M+H]+ against every negative adduct, and every positive adduct against [M-H]-."""
    s = pd.DataFrame(per_spectrum)
    s["rr"] = [1.0 / r if r else 0.0 for r in s["rank"]]
    mean_rr = s.groupby(["adduct", "molecule_id"])["rr"].mean()
    pol = dict(zip(s["adduct"], s["polarity"]))
    pairs = [(PROTONATED, a) for a in sorted(pol) if pol[a] == "negative"] + [(a, DEPROTONATED) for a in sorted(pol) if pol[a] == "positive" and a != PROTONATED]
    out = {}
    for first, second in pairs:
        if first not in mean_rr.index.get_level_values(0) or second not in mean_rr.index.get_level_values(0):
            continue
        a, b = mean_rr.loc[first], mean_rr.loc[second]
        common = sorted(set(a.index) & set(b.index))
        if not common:
            continue
        ta, tb = table(common, a.loc[common]), table(common, b.loc[common])
        out[f"{first} vs {second}"] = {"molecules": len(common), "first_mrr": float(ta["rr"].mean()), "second_mrr": float(tb["rr"].mean()),
                                       "first_minus_second": paired_difference(ta, tb)}
    return out


def drawn_peaks(per_spectrum: dict, n_boot: int = 1000, seed: int = 0) -> dict:
    """Per polarity and peak-count bin (score.PEAK_BINS), the reciprocal rank of the drawn spectrum: each spectrum weighted
    by one over its molecule's spectra of that polarity (its chance of being drawn), so the bins split each molecule's one
    draw. `molecules`: the expected number of molecules whose drawn spectrum falls in the bin; `mrr`: the weighted mean, with
    a percentile bootstrap interval over molecules (resampled with replacement, the ratio of the weighted sums); and per
    polarity the weighted MRR over all bins (the every-spectrum MRR) against the spectrum-weighted one."""
    s = pd.DataFrame(per_spectrum)
    s["rr"] = [1.0 / r if r else 0.0 for r in s["rank"]]
    s["w"] = 1.0 / s.groupby(["molecule_id", "polarity"])["rr"].transform("size")
    mols = sorted(s["molecule_id"].unique())
    pos = {m: i for i, m in enumerate(mols)}
    boots = np.random.default_rng(seed).integers(0, len(mols), (n_boot, len(mols)))
    out = {}
    for p in SIDES:
        sp = s[s["polarity"] == p]
        out[p] = {"draw_weighted_mrr": float((sp["w"] * sp["rr"]).sum() / sp["w"].sum()), "spectrum_weighted_mrr": float(sp["rr"].mean()), "bins": {}}
        for lo, hi in PEAK_BINS:
            b = sp[(sp["n_peaks"] >= lo) & ((sp["n_peaks"] <= hi) if hi is not None else True)]
            if not len(b):
                out[p]["bins"][peak_bin_label(lo, hi)] = {"molecules": 0.0, "spectra": 0}
                continue
            wr, w = np.zeros(len(mols)), np.zeros(len(mols))
            idx = b["molecule_id"].map(pos).to_numpy()
            np.add.at(wr, idx, (b["w"] * b["rr"]).to_numpy())
            np.add.at(w, idx, b["w"].to_numpy())
            ratios = wr[boots].sum(1) / np.maximum(w[boots].sum(1), 1e-12)
            ok = w[boots].sum(1) > 0
            out[p]["bins"][peak_bin_label(lo, hi)] = {"molecules": float(w.sum()), "spectra": int(len(b)), "mrr": float(wr.sum() / w.sum()),
                                                     "mrr_ci95": [float(np.percentile(ratios[ok], 2.5)), float(np.percentile(ratios[ok], 97.5))]}
    return out


def run_summary(doc: dict) -> dict:
    """One run and tier: the all-spectra rows and gap per combine, the one-spectrum rows and gap with every draw's own,
    the every-spectrum limit, the count control and the breakdowns."""
    one = doc["one_spectrum"]
    pick = ("n", "mrr", "mrr_ci95", "hit@1", "hit@25")
    return {"n": one["n"], "spectra": doc["counts"]["polarity_both_spectra"], "draws": one["draws"],
            "all_spectra": {c: {**{p: {k: r[p][k] for k in pick} for p in SIDES}, "gap": r["paired"]["positive_minus_negative"]} for c, r in doc["rows"].items()},
            "one_spectrum": {**{f"{p}_one": one[f"{p}_one"] for p in SIDES}, "gap": one["paired"]["positive_minus_negative"],
                             "per_draw": [{"draw": x["draw"], "positive_one_mrr": x["positive_one"]["mrr"], "negative_one_mrr": x["negative_one"]["mrr"],
                                           "gap": x["positive_minus_negative"]["difference"], "gap_ci95": x["positive_minus_negative"]["ci95"]} for x in one["per_draw"]],
                             "per_draw_gap_spread": one["per_draw_gap_spread"]},
            "every_spectrum": {**{p: one["every_spectrum"][p] for p in SIDES}, "gap": one["every_spectrum"]["paired"]["positive_minus_negative"]},
            "count_control": one["count_control"], "by_adduct": one["by_adduct"], "by_peaks": one["by_peaks"], "adduct_pairs": adduct_pairs(one["per_spectrum"]),
            "drawn_peaks": drawn_peaks(one["per_spectrum"])}


def pair(a: dict, b: dict) -> dict:
    """First minus second on the both-mode molecules, from the two polarity JSONs."""
    sa, sb = a["one_spectrum"]["per_spectrum"], b["one_spectrum"]["per_spectrum"]
    same = {k: sa[k] == sb[k] for k in ("molecule_id", "index", "polarity", "adduct", "n_peaks")}
    if not all(same.values()):
        raise ValueError(f"the two runs' both-mode spectra differ: {same}")
    out = {"n": a["one_spectrum"]["n"], "same_spectra_and_draws": True}
    for name, (pa, pb) in {"one": (a["one_spectrum"]["per_molecule"], b["one_spectrum"]["per_molecule"]),
                           "every": (a["one_spectrum"]["per_molecule"], b["one_spectrum"]["per_molecule"])}.items():
        for p in SIDES:
            out[f"{p}_{name}"] = paired_difference(table(pa["molecule_id"], pa[f"{p}_{name}"]), table(pb["molecule_id"], pb[f"{p}_{name}"]))
        gap = {k: table(pm["molecule_id"], [x - y for x, y in zip(pm[f"positive_{name}"], pm[f"negative_{name}"])]) for k, pm in (("a", pa), ("b", pb))}
        out[f"gap_{name}_change"] = paired_difference(gap["a"], gap["b"])
    for c in a["rows"]:
        if c not in b["rows"]:
            continue
        pa, pb = a["rows"][c]["per_molecule"], b["rows"][c]["per_molecule"]
        for p in (*SIDES, "all"):
            out[f"{c}_{p}_all"] = paired_difference(table(pa["molecule_id"], pa[p]), table(pb["molecule_id"], pb[p]))
        gap = {k: table(pm["molecule_id"], [x - y for x, y in zip(pm["positive"], pm["negative"])]) for k, pm in (("a", pa), ("b", pb))}
        out[f"{c}_gap_all_change"] = paired_difference(gap["a"], gap["b"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--pairs", nargs="*", default=[], help="FIRST:SECOND run names")
    ap.add_argument("--tiers", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--pool-tiers", default="A")
    args = ap.parse_args()
    docs = {(run, tier): load(run, tier, args.pool_tiers) for run in args.runs for tier in args.tiers}
    result = {"what": __doc__.strip(), "command": " ".join(["ranker/polarity_control.py"] + sys.argv[1:]),
              "runs": {run: {f"t{tier}": run_summary(docs[(run, tier)]) for tier in args.tiers} for run in args.runs}, "pairs": {}}
    for run in args.runs:
        for tier in args.tiers:
            r = result["runs"][run][f"t{tier}"]
            g_all, g_one, cc = r["all_spectra"]["max"]["gap"], r["one_spectrum"]["gap"], r["count_control"]["max"]
            print(f"{run} t{tier} (n {r['n']:,}): all-spectra gap (max) {g_all['difference']:+.4f} [{g_all['ci95'][0]:+.4f}, {g_all['ci95'][1]:+.4f}]; "
                  f"one-spectrum gap {g_one['difference']:+.4f} [{g_one['ci95'][0]:+.4f}, {g_one['ci95'][1]:+.4f}]; share removed {cc['share_of_gap_removed']:.2f}")
    for spec in args.pairs:
        first, second = spec.split(":")
        for tier in args.tiers:
            key = f"t{tier}_class2_{first}_minus_{second}"
            result["pairs"][key] = p = pair(docs[(first, tier)], docs[(second, tier)])
            print(f"{key}: one positive {p['positive_one']['difference']:+.4f}, one negative {p['negative_one']['difference']:+.4f} "
                  f"[{p['negative_one']['ci95'][0]:+.4f}, {p['negative_one']['ci95'][1]:+.4f}], gap change {p['gap_one_change']['difference']:+.4f} "
                  f"[{p['gap_one_change']['ci95'][0]:+.4f}, {p['gap_one_change']['ci95'][1]:+.4f}]")
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
