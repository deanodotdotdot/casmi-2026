"""Is the density prior limited by the scale of each spectrum's evidence? A check on one tier's stored scores
(pipeline/results/formula_rank/scorer_rank.md, "Is it the scale of the evidence per spectrum?").

A spectrum's evidence is a weighted mean over its peaks (pipeline/formula_rank/score.py), so it does not grow with the number
of peaks. If that were what holds the prior back, a prior weakened on spectra with many peaks would rank the answer
better than one strength for every molecule. Without a prior a positive factor on a molecule's evidence moves no rank
within its table, so at the level of a molecule the scale is exactly a strength per molecule: rank by
llr - c x log_ions / N^alpha, N the molecule's peak count over the tier's median (alpha > 0 weakens the prior on
many peaks, alpha < 0 strengthens it, alpha = 0 is the one strength of `scorer_rank.py sweep`). What this cannot
reach is a reweighting of the spectra within a molecule, which needs a scoring run.

  .venv/bin/python -I pipeline/results/formula_rank/scripts/prior_scale.py [--tier 1] [--runs dalton=DIR,w5=DIR] [--results DIR]

Per run (scores.parquet with log_ions, molecules.parquet): the scaled prior over alpha with c chosen on the molecules
outside the test-like slice (the sweep's criterion), the bound of the best strength per molecule chosen with the
answer known, how the strength an answer needs relates to its peak count, and the answers a strength of 0.2 moves,
by the rank they had without it, with their explained share and peak count. Writes <results>/prior_scale_t<tier>.json.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[4]
SCRIPTS = Path(__file__).resolve().parent
ALPHAS = (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0)
CS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)
ORACLE = (0, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1, 1.5, 2, 3)  # the strengths the bound chooses from
PAIRED_AT = 0.2
RANK_BANDS = ((1, 1), (2, 10), (11, 100), (101, np.inf))
MEASURES = ("peaks_mean", "peaks_total")  # per usable spectrum, and over the molecule's usable spectra


def load_scorer_rank():
    spec = importlib.util.spec_from_file_location("scorer_rank", SCRIPTS / "scorer_rank.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def peak_counts(SR, tier: int, ids: set) -> pd.DataFrame:
    """Per molecule with a usable spectrum: its usable spectra, their mean peak count and their total."""
    from pipeline.formula_rank import spectra as F
    rows = {}
    for mid, specs in SR.specs_by_molecule(tier, ids).items():
        sp = F.spectra_of_specs(specs)
        if sp:
            n = [len(s[0]) for s in sp]
            rows[mid] = {"spectra": len(sp), "peaks_mean": float(np.mean(n)), "peaks_total": float(np.sum(n))}
    return pd.DataFrame.from_dict(rows, orient="index")


def med(x) -> float | None:
    x = np.asarray(x, np.float64)
    return float(np.nanmedian(x)) if np.isfinite(x).any() else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tier", type=int, default=1)
    ap.add_argument("--runs", default=None, help="name=scores directory, comma-separated (default: the two revision-3 tier runs)")
    ap.add_argument("--results", default=str(ROOT / "pipeline" / "results" / "formula_rank"))
    a = ap.parse_args()
    SR = load_scorer_rank()
    base = ROOT / "build" / "formula" / "scores"
    runs = (dict(x.split("=", 1) for x in a.runs.split(",")) if a.runs
            else {"dalton": str(base / "peaks_dalton_v3" / f"tier{a.tier}"), "w5": str(base / "peaks_w5_v3" / f"tier{a.tier}")})
    ans = pq.read_table(ROOT / "build" / "benchmark" / f"tier{a.tier}_answers.parquet", columns=["molecule_id", "slice"]).to_pandas().set_index("molecule_id")
    out = {"tier": a.tier, "alphas": list(ALPHAS), "strengths": list(CS), "oracle_strengths": list(ORACLE), "paired_at": PAIRED_AT,
           "selection": "c per alpha by the pessimistic recall at 1 of llr outside the test-like slice, the smallest on a tie",
           "runs": {}}
    counts = None
    for name, d in runs.items():
        d = Path(d)
        record = json.loads((d / "record.json").read_text())
        sc = pq.read_table(d / "scores.parquet", columns=["molecule_id", "llr", "explained", "log_ions", "is_answer"]).to_pandas()
        mols = pd.read_parquet(d / "molecules.parquet").set_index("molecule_id")
        mol_ids, mol_idx = np.unique(sc.molecule_id.to_numpy(), return_inverse=True)
        n = len(mol_ids)
        m = mols.reindex(mol_ids)
        scale = ((m.n_formulas - 1) / np.maximum(m.n_scored - 1, 1)).to_numpy(np.float64)
        isa, llr, li = sc.is_answer.to_numpy(bool), sc.llr.to_numpy(np.float64), sc.log_ions.to_numpy(np.float64)
        if counts is None:
            counts = peak_counts(SR, a.tier, set(mol_ids))
            out["spectra"] = {"molecules": int(len(counts)), "single_spectrum_share": float((counts.spectra == 1).mean()),
                              "spectra_quantiles": {str(p): float(counts.spectra.quantile(p)) for p in (0.1, 0.25, 0.5, 0.75, 0.9)},
                              "peaks_mean_quantiles": {str(p): float(counts.peaks_mean.quantile(p)) for p in (0.1, 0.25, 0.5, 0.75, 0.9)}}
        C = counts.reindex(mol_ids)

        def rank(values):  # pessimistic: ties counted against the answer, as the sweep selects
            return SR.ranks_of(values, mol_idx, isa, n, scale)[1]

        r0 = rank(llr)
        ok = (m.n_spectra_usable > 0).to_numpy() & ~np.isnan(r0)
        tl = ans.slice.reindex(mol_ids).isin(["np", "tb"]).to_numpy()
        sets = {"all": ok, "rest": ok & ~tl, "test_like": ok & tl}

        def recall(r, k=1, sel="all"):
            return float(np.mean(r[sets[sel]] <= k))

        def block(r):
            return {"first": {s: recall(r, 1, s) for s in sets}, "within_10": recall(r, 10), "within_50": recall(r, 50), "within_100": recall(r, 100)}

        blk = {"record": record["scorer_parameters"], "sets": {s: int(v.sum()) for s, v in sets.items()}, "no_prior": block(r0), "scaled": {}}
        # the scaled prior: c chosen per alpha on the rest
        for measure in MEASURES:
            N = C[measure].to_numpy(np.float64)
            N = N / np.nanmedian(N[ok])
            Nrow = np.where(np.isfinite(N), N, 1.0)[mol_idx]
            blk["scaled"][measure] = {}
            for alpha in ALPHAS:
                cand = [(c, rank(llr - c * li / Nrow ** alpha)) for c in CS]
                c, r = max(cand, key=lambda x: (recall(x[1], 1, "rest"), -x[0]))
                blk["scaled"][measure][f"{alpha:g}"] = {"c": c, **block(r)}
        # the bound: the best strength per molecule, chosen with the answer known
        R = np.stack([rank(llr - s * li) for s in ORACLE])
        best = np.min(R, axis=0)
        blk["best_strength_per_molecule"] = block(best)
        # the smallest strength that puts an answer first, among answers not first without a prior, against the peak count
        first = R <= 1
        need = ok & first.any(0) & (r0 > 1)
        lo = np.array(ORACLE)[np.argmax(first, axis=0)]
        rp = R[ORACLE.index(PAIRED_AT)]
        hurt = ok & (r0 <= 1) & (rp > 1)
        blk["strength_needed"] = {"first_only_with_a_prior": int(need.sum()), f"first_lost_at_{PAIRED_AT:g}": int(hurt.sum()),
                                  **{f"{c}_median": {"first_only_with_a_prior": med(C[c].to_numpy()[need]), f"first_lost_at_{PAIRED_AT:g}": med(C[c].to_numpy()[hurt]), "all": med(C[c].to_numpy()[ok])} for c in ("peaks_mean", "peaks_total", "spectra")},
                                  "spearman_smallest_strength": {c: float(pd.Series(lo[need]).corr(pd.Series(C[c].to_numpy()[need]), method="spearman")) for c in ("peaks_mean", "peaks_total", "spectra")}}
        # who a strength of PAIRED_AT moves, within the run, by the rank they had without it
        E = np.full(n, np.nan)
        E[mol_idx[isa]] = sc.explained.to_numpy(np.float64)[isa]
        P = C.peaks_mean.to_numpy(np.float64)
        better, worse = ok & (rp < r0), ok & (rp > r0)
        blk["moved"] = {"better": int(better.sum()), "worse": int(worse.sum()), "explained_median": {"better": med(E[better]), "worse": med(E[worse]), "same": med(E[ok & ~better & ~worse])},
                        "peaks_mean_median": {"better": med(P[better]), "worse": med(P[worse]), "same": med(P[ok & ~better & ~worse])},
                        "spearman_explained_peaks_mean": float(pd.Series(E[ok]).corr(pd.Series(P[ok]), method="spearman")), "by_rank_without": {}}
        for a_, b_ in RANK_BANDS:
            s = ok & (r0 >= a_) & (r0 <= b_)
            g = {"better": s & better, "worse": s & worse, "same": s & ~better & ~worse}
            blk["moved"]["by_rank_without"][f"{a_}-{b_:g}" if b_ != a_ else f"{a_}"] = {
                "molecules": int(s.sum()), **{k: {"molecules": int(v.sum()), "explained_median": med(E[v]), "peaks_mean_median": med(P[v])} for k, v in g.items()}}
        out["runs"][name] = blk

    path = Path(a.results) / f"prior_scale_t{a.tier}.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    sp = out["spectra"]
    print(f"tier {a.tier}: {sp['molecules']:,} molecules with a usable spectrum, {100 * sp['single_spectrum_share']:.1f} % with one; "
          f"peaks per spectrum (molecule mean) at the 10/25/50/75/90th percentile: " + " / ".join(f"{v:.0f}" for v in sp["peaks_mean_quantiles"].values()))

    def line(b):
        f = b["first"]
        return f"first {100 * f['rest']:5.1f} / {100 * f['test_like']:5.1f} / {100 * f['all']:5.1f} % | within 10 {100 * b['within_10']:5.1f} | 50 {100 * b['within_50']:5.1f} | 100 {100 * b['within_100']:5.1f}"

    for name, blk in out["runs"].items():
        print(f"\n{name} ({blk['record']}): {blk['sets']}")
        print("  llr - c x log_ions / N^alpha, pessimistic recall, first on rest / test-like / all:")
        print(f"    {'no prior':>22}: {line(blk['no_prior'])}")
        for measure in MEASURES:
            for alpha, b in blk["scaled"][measure].items():
                print(f"    {measure:>11} alpha {alpha:>5} c {b['c']:<4}: {line(b)}")
        print(f"    {'best strength/molecule':>22}: {line(blk['best_strength_per_molecule'])}")
        s = blk["strength_needed"]
        print(f"  first only with a prior: {s['first_only_with_a_prior']}; first lost at {PAIRED_AT:g}: {s[f'first_lost_at_{PAIRED_AT:g}']}; medians (needs a prior / lost / all): "
              + "; ".join(f"{c} {s[f'{c}_median']['first_only_with_a_prior']:.0f} / {s[f'{c}_median'][f'first_lost_at_{PAIRED_AT:g}']:.0f} / {s[f'{c}_median']['all']:.0f}" for c in ("peaks_mean", "peaks_total", "spectra"))
              + " | spearman of the smallest strength that puts the answer first: " + ", ".join(f"{c} {v:+.2f}" for c, v in s["spearman_smallest_strength"].items()))
        mv = blk["moved"]
        print(f"  a strength of {PAIRED_AT:g} against none, within the run: better {mv['better']} (explained {mv['explained_median']['better']:.3f}, peaks {mv['peaks_mean_median']['better']:.0f}), "
              f"worse {mv['worse']} (explained {mv['explained_median']['worse']:.3f}, peaks {mv['peaks_mean_median']['worse']:.0f}); spearman(explained, peaks) {mv['spearman_explained_peaks_mean']:+.2f}")
        for band, g in mv["by_rank_without"].items():
            cells = []
            for k in ("better", "worse", "same"):
                v = g[k]
                cells.append(f"{k} {v['molecules']}" + (f" (explained {v['explained_median']:.3f}, peaks {v['peaks_mean_median']:.0f})" if v["molecules"] else ""))
            print(f"    rank {band:>7} without (n {g['molecules']}): " + " | ".join(cells))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
