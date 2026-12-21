"""PI, the probability that a peak is a fragment of the true formula, estimated from labelled spectra
(pipeline/results/formula_rank/scorer_rank.md).

pipeline/formula_rank/score.py scores a formula under the model that the true formula explains a peak with probability PI and
the peak is otherwise noise, which a formula matches by chance with probability q (its ion windows' share of the
peak's Dalton). PI is a property of the spectra, not a knob: under the model the true formula's hit rate on a peak is
PI + (1 - PI) q, so with the answer's hits and chance terms in hand PI is the moment estimate

    PI = sum_p W_p (hit_p - q_p) / sum_p W_p (1 - q_p)

over the peaks of every spectrum of the chosen molecules, W_p the peak's weight in the score (frag2's square-root
intensity, summing to 1 per spectrum) divided by the molecule's number of usable spectra, so that each molecule counts
once as the score averages. The raw weighted hit share E = sum W hit / sum W and the mean chance term are reported
beside it, and the same with every peak weighted 1, by slice and by mass band, with the quantiles of the per-molecule
estimates. The default selection is tier 1's test-like slices (np and tb: the competition's labelled examples, measured
on its instrument), restricted to the molecules of pipeline/results/formula/recall_t*.csv (the stage's output, which
excludes the final slice).

  .venv/bin/python -I pipeline/results/formula_rank/scripts/pi_estimate.py [--tier 1] [--slices np,tb | all] [--results DIR]

Writes <results>/pi_estimate_t<tier>_<slices>.json and prints the estimates.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.formula_rank import score as PS  # noqa: E402
from pipeline.formula.rules import parse_formula  # noqa: E402
from pipeline.formula_rank import spectra as F  # noqa: E402

BANDS = [157, 300, 500, 700, 900, 1200]
BAND_LABELS = [f"{a}-{b}" for a, b in zip(BANDS[:-1], BANDS[1:])]


def specs_by_molecule(tier: int, ids: set) -> dict:
    q = pq.read_table(ROOT / "build" / "benchmark" / f"tier{tier}_queries.parquet",
                      columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]).to_pandas()
    q = q[q.molecule_id.isin(ids)]
    out: dict = {}
    for mid, g in q.groupby("molecule_id", sort=False):
        out[mid] = [(np.asarray(mz, np.float64), np.asarray(it, np.float64), float(p), a)
                    for mz, it, p, a in zip(g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz, g.adduct)]
    return out


def peaks_of(counts: np.ndarray, tg: F.Targets) -> pd.DataFrame | None:
    """Per peak of the molecule's usable spectra: weight, hit, chance term q, relative deviation (the scorer's own
    peak_terms); None above MAX_PAIRS."""
    p = PS.pairs(counts)
    if p is None:
        return None
    hit, q, rel = PS.peak_terms(p, tg)
    return pd.DataFrame({"w": tg.w, "hit": hit.astype(np.float64), "q": q, "spectrum": tg.peak_spectrum, "rel": np.where(hit, rel, np.nan)})


def estimate(d: pd.DataFrame, weight: str) -> dict:
    W = d[weight].to_numpy()
    hit, q = d.hit.to_numpy(), d.q.to_numpy()
    sw = W.sum()
    return {"PI": float((W * (hit - q)).sum() / (W * (1.0 - q)).sum()), "E": float((W * hit).sum() / sw), "q_mean": float((W * q).sum() / sw),
            "peaks": int(len(d)), "weight": weight}


def git_commit() -> str | None:
    try:
        h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        return h + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tier", type=int, choices=(1, 2), default=1)
    ap.add_argument("--slices", default="np,tb", help="comma-separated slice labels, or all")
    ap.add_argument("--results", default=str(ROOT / "pipeline" / "results" / "formula_rank"))
    a = ap.parse_args()
    t0 = time.time()
    rec = pd.read_csv(ROOT / "pipeline" / "results" / "formula" / f"recall_t{a.tier}.csv")
    ans = pq.read_table(ROOT / "build" / "benchmark" / f"tier{a.tier}_answers.parquet",
                        columns=["molecule_id", "molecular_formula", "exact_mass", "slice", "query_lib"]).to_pandas().set_index("molecule_id")
    found = ans.loc[rec[rec.found].molecule_id]
    if a.slices != "all":
        found = found[found.slice.isin(a.slices.split(","))]
    found = found.sort_index()
    specs = specs_by_molecule(a.tier, set(found.index))
    rows, per_mol = [], []
    for mid, r in found.iterrows():
        counts = parse_formula(r.molecular_formula)
        tg = F.Targets(F.spectra_of_specs(specs.get(mid, [])))
        if counts is None or tg.n_spectra == 0:
            per_mol.append({"molecule_id": mid, "n_spectra_usable": tg.n_spectra, "PI": np.nan, "E": np.nan, "q_mean": np.nan})
            continue
        d = peaks_of(counts, tg)
        if d is None:
            per_mol.append({"molecule_id": mid, "n_spectra_usable": tg.n_spectra, "PI": np.nan, "E": np.nan, "q_mean": np.nan})
            continue
        d["molecule_id"] = mid
        d["W"] = d.w / tg.n_spectra  # each molecule counts once, as the score averages over its spectra
        d["one"] = 1.0
        d["slice"] = r.slice
        d["query_lib"] = r.query_lib
        d["band"] = pd.cut([r.exact_mass], BANDS, right=False, labels=BAND_LABELS).astype(str)[0]
        rows.append(d)
        e = estimate(d, "W")
        per_mol.append({"molecule_id": mid, "n_spectra_usable": tg.n_spectra, **{k: e[k] for k in ("PI", "E", "q_mean")}})
    d = pd.concat(rows, ignore_index=True)
    pm = pd.DataFrame(per_mol)

    def block(g: pd.DataFrame) -> dict:
        return {"molecules": int(g.molecule_id.nunique()), "spectra": int(g.groupby("molecule_id").spectrum.nunique().sum()),
                "weighted": estimate(g, "W"), "unweighted": estimate(g, "one"),
                "rel_deviation_of_hits_median": float(g.rel.dropna().median()) if g.rel.notna().any() else None}

    out = {"tier": a.tier, "slices": a.slices, "molecules_selected": int(len(found)), "molecules_estimated": int(pm.PI.notna().sum()),
           "without_usable_spectrum_or_unscorable": int(pm.PI.isna().sum()), "git_commit": git_commit(), "seconds": round(time.time() - t0, 1),
           "scorer_parameters": {"version": PS.VERSION, "PI_in_module": PS.PI, "SIGMA_FRACTION": PS.SIGMA_FRACTION, "PHASE_BINS": PS.PHASE_BINS, "MAX_PAIRS": PS.MAX_PAIRS},
           "all": block(d),
           "by_slice": {s: block(d[d.slice == s]) for s in sorted(d.slice.dropna().unique())},
           "by_band": {b: block(d[d.band == b]) for b in BAND_LABELS if (d.band == b).any()},
           "per_molecule_PI_quantiles": {str(p): float(pm.PI.quantile(p)) for p in (0.1, 0.25, 0.5, 0.75, 0.9)},
           "per_molecule_E_quantiles": {str(p): float(pm.E.quantile(p)) for p in (0.1, 0.25, 0.5, 0.75, 0.9)}}
    if a.tier == 2:
        out["by_query_lib"] = {s: block(d[d.query_lib == s]) for s in sorted(d.query_lib.dropna().unique()) if d[d.query_lib == s].molecule_id.nunique() >= 20}
    results = Path(a.results)
    results.mkdir(parents=True, exist_ok=True)
    path = results / f"pi_estimate_t{a.tier}_{a.slices.replace(',', '+')}.json"
    path.write_text(json.dumps(out, indent=1) + "\n")

    def line(name: str, b: dict) -> str:
        w, u = b["weighted"], b["unweighted"]
        return (f"  {name:>22} {b['molecules']:>5} mols {b['spectra']:>5} spectra {w['peaks']:>7} peaks | weighted PI {w['PI']:.3f}  E {w['E']:.3f}  q {w['q_mean']:.3f}"
                f" | unweighted PI {u['PI']:.3f}  E {u['E']:.3f}  q {u['q_mean']:.3f}")
    print(f"tier {a.tier}, slices {a.slices}: {out['molecules_estimated']} of {out['molecules_selected']} molecules estimated "
          f"({out['without_usable_spectrum_or_unscorable']} without a usable spectrum or unscorable) in {out['seconds']} s; module PI {PS.PI}")
    print(line("all", out["all"]))
    for s, b in out["by_slice"].items():
        print(line(s, b))
    for s, b in out.get("by_query_lib", {}).items():
        print(line(s, b))
    for b_, b in out["by_band"].items():
        print(line(b_, b))
    print("  per-molecule PI quantiles 10/25/50/75/90: " + "  ".join(f"{v:.3f}" for v in out["per_molecule_PI_quantiles"].values()))
    print(f"  wrote {path}")


if __name__ == "__main__":
    main()
