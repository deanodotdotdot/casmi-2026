"""Is the chance term calibrated? The scorer's q is its prediction that a wrong formula has an ion within tolerance of a
peak; the enumerated tables hold millions of wrong formulas, so the prediction can be checked against their observed
hit rate (pipeline/results/formula_rank/scorer_rank.md, "The chance band").

Per molecule of pipeline/results/formula/recall_t<tier>.csv (found; tier 1 without the final slice), the answer's row and a
uniform sample of --cap other rows of the stage's table (scorer_rank.extract). Each wrong formula's ions are
materialised exactly (pipeline.formula_rank.score.pairs, ions; formulas above ION_CAP ions are counted and skipped), and per
peak of the molecule's usable spectra, over its carriers as the scorer collapses them: whether an ion lies within
tolerance (hit), and the chance term 1 - exp(-lambda), lambda the sum over carriers of 2 tol x density, under six
definitions of the density around the target t:
  scorer    the scorer's own peak_terms under its current default (CHANCE_WINDOW None: the Dalton histogram's estimate
            with at least one ion for a matched peak; a number: the count within that many tolerances)
  dalton    the exact ion count in [floor(t), floor(t) + 1)
  local5/10/25  the ions within +-k tol of t, over 2 k tol
  half_da   the ions within +-0.5 Da of t
Reading: in bins of predicted q, the mean prediction against the observed hit rate (and intensity-weighted), for all
peaks, for the peaks the answer does not explain (a wrong formula's hit there is a chance hit under the model) and
for those it does (where formulas that share fragments with the answer hit by structure, not chance); the mean
Bernoulli log-likelihood and Brier score of each definition; by mass band; and the histogram's bias against the exact
Dalton count.

  .venv/bin/python -I pipeline/results/formula_rank/scripts/chance_calibration.py --tier 1 [--cap 60] [--processes N] [--limit N]

Writes <results>/chance_calibration_t<tier>.json and prints the tables. Spawn workers import only the scorer.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

BANDS = [157, 300, 500, 700, 900, 1200]
BAND_LABELS = [f"{a}-{b}" for a, b in zip(BANDS[:-1], BANDS[1:])]
KS = (5, 10, 25)
ION_CAP = 4_000_000
DEFS = ("scorer", "dalton") + tuple(f"local{k}" for k in KS) + ("half_da",)
Q_EDGES = np.array([0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0001])


def load_scorer_rank():
    spec = importlib.util.spec_from_file_location("scorer_rank", ROOT / "pipeline" / "results" / "formula_rank" / "scripts" / "scorer_rank.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def counts_in(ions: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.searchsorted(ions, hi, "right") - np.searchsorted(ions, lo, "left")


def task(args: tuple) -> dict:
    """One molecule: its wrong formulas' per-peak hits and chance terms under every definition."""
    mid, specs, counts, is_answer = args
    from pipeline.formula_rank import score as PS
    from pipeline.formula_rank import spectra as F
    t0 = time.perf_counter()
    tg = F.Targets(F.spectra_of_specs(specs))
    out = {"molecule_id": mid, "n_spectra_usable": tg.n_spectra, "formulas": 0, "unscorable": 0, "seconds": 0.0, "rows": None}
    if tg.n_spectra == 0:
        return out
    pa = PS.pairs(counts[is_answer][0].astype(np.int64))
    if pa is None:
        return out
    hit_ans = PS.peak_terms(pa, tg)[0]
    npk = len(tg.w)
    t, tol = tg.t, tg.tol
    cols: dict = {d: [] for d in DEFS}
    hits = []
    for c in counts[~is_answer].astype(np.int64):
        p = PS.pairs(c)
        if p is None or int((p.hmax - p.hmin + 1).sum()) > ION_CAP:
            out["unscorable"] += 1
            continue
        ions = PS.ions(p)
        hit_t = counts_in(ions, t - tol, t + tol) > 0
        dens = {"dalton": counts_in(ions, np.floor(t), np.floor(t) + 1.0).astype(np.float64),
                "half_da": counts_in(ions, t - 0.5, t + 0.5).astype(np.float64)}
        for k in KS:
            dens[f"local{k}"] = counts_in(ions, t - k * tol, t + k * tol) / (2.0 * k * tol)
        hit = np.zeros(npk, bool)
        np.logical_or.at(hit, tg.peak, hit_t)
        for d, dn in dens.items():
            lam = np.zeros(npk)
            np.add.at(lam, tg.peak, 2.0 * tol * dn)
            cols[d].append((1.0 - np.exp(-lam)).astype(np.float32))
        cols["scorer"].append(PS.peak_terms(p, tg)[1].astype(np.float32))
        hits.append(hit)
        out["formulas"] += 1
    if out["formulas"]:
        nf = out["formulas"]
        out["rows"] = {**{d: np.concatenate(cols[d]) for d in DEFS}, "hit": np.concatenate(hits),
                       "w": np.tile(tg.w.astype(np.float32), nf), "answer_hit": np.tile(hit_ans, nf)}
    out["seconds"] = time.perf_counter() - t0
    return out


def calibration(q: np.ndarray, hit: np.ndarray, w: np.ndarray) -> dict:
    qc = np.clip(q.astype(np.float64), 1e-6, 1 - 1e-6)
    h = hit.astype(np.float64)
    bins = []
    idx = np.digitize(q, Q_EDGES) - 1
    for b in range(len(Q_EDGES) - 1):
        m = idx == b
        if m.sum():
            bins.append({"q_from": float(Q_EDGES[b]), "q_to": float(min(Q_EDGES[b + 1], 1.0)), "peaks": int(m.sum()), "predicted": float(q[m].mean()),
                         "observed": float(h[m].mean()), "observed_weighted": float((w[m] * h[m]).sum() / w[m].sum())})
    return {"peaks": int(len(q)), "predicted_mean": float(q.mean()), "observed_mean": float(h.mean()),
            "log_likelihood_per_peak": float((h * np.log(qc) + (1 - h) * np.log(1 - qc)).mean()), "brier": float(((q - h) ** 2).mean()), "bins": bins}


def git_commit() -> str | None:
    try:
        h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        return h + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return None


def main() -> None:
    import multiprocessing as mp
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tier", type=int, choices=(1, 2), default=1)
    ap.add_argument("--cap", type=int, default=60, help="wrong formulas sampled per molecule (all of them when the table is smaller)")
    ap.add_argument("--processes", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: the N smallest molecules")
    ap.add_argument("--results", default=str(ROOT / "pipeline" / "results" / "formula_rank"))
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)  # noqa: E731
    t0 = time.time()
    SR = load_scorer_rank()
    from pipeline.formula.rules import pack_keys, parse_formula
    rec = pd.read_csv(ROOT / "pipeline" / "results" / "formula" / f"recall_t{a.tier}.csv")
    ans = pq.read_table(ROOT / "build" / "benchmark" / f"tier{a.tier}_answers.parquet", columns=["molecule_id", "molecular_formula", "exact_mass"]).to_pandas().set_index("molecule_id")
    sizes = rec.set_index("molecule_id").n_formulas
    found = sorted(rec[rec.found].molecule_id.tolist(), key=lambda m: -int(sizes[m]))
    if a.limit:
        found = found[-a.limit:]
    keys = {m: int(pack_keys(parse_formula(ans.molecular_formula[m]))[0]) for m in found}
    log(f"tier {a.tier}: {len(found):,} molecules; the answer and up to {a.cap} other formulas each")
    per = SR.extract(ROOT / "build" / "formula" / f"tier{a.tier}", found, sizes, keys, a.cap, log)
    specs = SR.specs_by_molecule(a.tier, set(found))
    tasks = [(m, specs.get(m, []), per[m][1], per[m][3]) for m in found]
    n_proc = a.processes or len(os.sched_getaffinity(0))
    log(f"{sum(int((~per[m][3]).sum()) for m in found):,} wrong formulas as {len(tasks):,} tasks on {n_proc} processes [{time.time() - t0:.0f}s]")
    results, done = [], 0
    with mp.get_context("spawn").Pool(n_proc, maxtasksperchild=50) as pool:
        for r in pool.imap_unordered(task, tasks, chunksize=1):
            results.append(r)
            done += 1
            if done % 200 == 0 or done == len(tasks):
                log(f"  {done:,}/{len(tasks):,} molecules [{time.time() - t0:.0f}s]")
    band_of = pd.cut(ans.exact_mass, BANDS, right=False, labels=BAND_LABELS).astype(str)
    rows = [r for r in results if r["rows"] is not None]
    cat = {k: np.concatenate([r["rows"][k] for r in rows]) for k in rows[0]["rows"]}
    band = np.repeat([band_of[r["molecule_id"]] for r in rows], [len(r["rows"]["hit"]) for r in rows])
    hit, w, ah = cat["hit"], cat["w"], cat["answer_hit"]
    out = {"tier": a.tier, "cap": a.cap, "molecules": len(results), "molecules_with_rows": len(rows),
           "wrong_formulas": int(sum(r["formulas"] for r in results)), "unscorable_formulas": int(sum(r["unscorable"] for r in results)),
           "peak_rows": int(len(hit)), "seconds_wall": round(time.time() - t0, 1), "seconds_cpu": round(sum(r["seconds"] for r in results), 1),
           "processes": n_proc, "ion_cap": ION_CAP, "git_commit": git_commit(), "definitions": list(DEFS),
           "histogram_bias": {"mean_q_scorer_minus_dalton": float((cat["scorer"] - cat["dalton"]).mean()),
                              "mean_lambda_ratio_where_dalton_q_in_0.01_0.9": float(np.mean((-np.log1p(-np.clip(cat["scorer"], 0, 1 - 1e-7)) / -np.log1p(-cat["dalton"]))[(cat["dalton"] > 0.01) & (cat["dalton"] < 0.9)]))},
           "by_definition": {}}
    subsets = {"all_peaks": np.ones(len(hit), bool), "peaks_the_answer_misses": ~ah, "peaks_the_answer_hits": ah}
    for d in DEFS:
        q = cat[d]
        out["by_definition"][d] = {s: calibration(q[m], hit[m], w[m]) for s, m in subsets.items()}
        out["by_definition"][d]["by_band_answer_misses"] = {b: calibration(q[(band == b) & ~ah], hit[(band == b) & ~ah], w[(band == b) & ~ah])
                                                            for b in BAND_LABELS if ((band == b) & ~ah).sum() > 0}
    res = Path(a.results)
    res.mkdir(parents=True, exist_ok=True)
    path = res / f"chance_calibration_t{a.tier}.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    log(f"\n{out['wrong_formulas']:,} wrong formulas of {out['molecules']:,} molecules ({out['unscorable_formulas']:,} above the ion cap skipped), "
        f"{out['peak_rows']:,} (peak, formula) rows; {out['seconds_wall']} s wall, {out['seconds_cpu']} s CPU")
    hb = out["histogram_bias"]
    log(f"the scorer's histogram against the exact Dalton count: mean q difference {hb['mean_q_scorer_minus_dalton']:+.4f}, mean lambda ratio {hb['mean_lambda_ratio_where_dalton_q_in_0.01_0.9']:.3f}")
    for s in subsets:
        log(f"\n{s}: per definition, the mean prediction against the observed hit rate, the Bernoulli log-likelihood per peak (higher is better) and the Brier score (lower is better)")
        log(f"  {'definition':>10} {'peaks':>10} {'predicted':>9} {'observed':>9} {'loglik':>8} {'brier':>7}")
        for d in DEFS:
            c = out["by_definition"][d][s]
            log(f"  {d:>10} {c['peaks']:>10,} {c['predicted_mean']:9.4f} {c['observed_mean']:9.4f} {c['log_likelihood_per_peak']:8.4f} {c['brier']:7.4f}")
    log("\npeaks the answer misses, by bin of predicted q: predicted -> observed (peaks)")
    for d in DEFS:
        c = out["by_definition"][d]["peaks_the_answer_misses"]
        log(f"  {d:>10}: " + "  ".join(f"{b['predicted']:.3f}->{b['observed']:.3f} ({b['peaks']:,})" for b in c["bins"]))
    log("\npeaks the answer misses, by band: predicted / observed")
    for d in DEFS:
        bb = out["by_definition"][d]["by_band_answer_misses"]
        log(f"  {d:>10}: " + "  ".join(f"{b}: {c['predicted_mean']:.3f}/{c['observed_mean']:.3f}" for b, c in bb.items()))
    log(f"wrote {path}")


if __name__ == "__main__":
    main()
