"""The analogue search's speed and the prefilter's recall (rankers/analogue/README.md, "The similarity and its speed").

  .venv/bin/python -I rankers/analogue/measure.py [--tier 1] [--condition class2] [--spectra 300] [--brute 40] [--threads 4]

On a seeded sample of the tier's query spectra under the condition's visible library:
  - the index build time and size;
  - the search time per spectrum (one thread, and `--threads` threads over the sample);
  - the prefilter's recall: for `--brute` spectra, every visible row of the window is scored exactly (the same kernel
    with the prefilter off) and the best rows (at least MIN_MATCHED matched peaks) are compared with what the
    prefiltered search returns: the share of the brute-force top 10 and top 100 rows found, and of the top 100 molecules.
  - the second cleaning: how many of each tier's already-cleaned query spectra clean.peaks changes again (the scorer
    cleans every row it gets, because Kaggle's rows are raw).
Output: results/rankers/analogue/speed.json.
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402

import predict.scorers.analogue as A  # noqa: E402
from rankers.common import RESULTS, ROOT, dump, git_commit, log, raw_rows  # noqa: E402


def brute(sc: A.AnalogueScorer, spec: tuple) -> tuple:
    """Every visible row of the window scored exactly (prefilter off)."""
    mz, it, prec, mass, sign = spec
    pol, vis = sc.index.pol[sign], sc.vis[sign]
    lo, hi = pol.window(mass)
    fb, fw, nb, nw = A.query_bins(mz, it, prec)
    lib = sc.index.lib
    pos, cos, ent, m = A._search(mz, it, prec, fb[:0], fw[:0].astype(np.float32), nb[:0], nw[:0].astype(np.float32), lo, hi, vis, *pol.f, *pol.nl,
                                 pol.rows, pol.prec, lib.off, lib.fm, lib.fi, hi - lo, -1.0, A.TOL_DA, A.LOSS_MIN)
    return pol.rows[pos], cos, ent, m, mass - pol.mass[pos]


def top_rows(res: tuple, n: int) -> list[int]:
    rows, cos, ent, m, _ = res
    ok = m >= A.MIN_MATCHED
    sim = cos if A.SIM == "cos" else ent
    r, s = rows[ok], sim[ok]
    o = np.lexsort((r, -s))[:n]
    return [int(v) for v in r[o]]


def top_molecules(sc, res: tuple, n: int) -> list[str]:
    seen = []
    for r in top_rows(res, 10**9):
        k = sc.index.lib.molecule_key[r]
        if k not in seen:
            seen.append(k)
        if len(seen) == n:
            break
    return seen


def recleaned(tier: int) -> dict:
    """Of the tier's (already cleaned) query spectra, how many a second clean.peaks pass changes."""
    import pandas as pd
    from clean.peaks import clean_peaks
    q = pd.read_parquet(ROOT / "build" / "benchmark" / f"tier{tier}_queries.parquet", columns=["ms2_mzs", "ms2_normalized_intensities", "precursor_mz"])
    changed = 0
    for mz, it, p in zip(q.ms2_mzs, q.ms2_normalized_intensities, q.precursor_mz):
        r = clean_peaks(mz, it, p)
        changed += r is None or len(r[0]) != len(mz) or not (np.allclose(r[0], mz) and np.allclose(r[1], it))
    return {"spectra": len(q), "changed": int(changed)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tier", type=int, default=1)
    ap.add_argument("--condition", default="class2")
    ap.add_argument("--spectra", type=int, default=300)
    ap.add_argument("--brute", type=int, default=40)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from benchmark.conditions import library_mask
    from predict import LIBRARY
    from predict.scorers import Context
    from predict.search import Library
    t = time.time()
    lib = Library(LIBRARY)
    t_lib = time.time() - t
    log(f"library {lib.n:,} rows ({t_lib:.0f} s)")
    visible = library_mask(lib.molecule_key, lib.observation_key, a.tier, a.condition)
    sc = A.AnalogueScorer()
    ctx = Context("benchmark", library=lib, index=None, visible=visible, processes=a.threads, log=log, key=(a.tier, a.condition))
    t = time.time()
    sc.prepare(ctx)
    t_prep = time.time() - t
    rows = raw_rows(a.tier)
    specs = [s for mid in sorted(rows) for s in A.query_spectra(rows[mid])]
    rng = np.random.default_rng(a.seed)
    sample = [specs[i] for i in rng.choice(len(specs), min(a.spectra, len(specs)), replace=False)]
    sc.search(sample[0])  # compile
    t = time.time()
    res = [sc.search(s) for s in sample]
    one = (time.time() - t) / len(sample)
    t = time.time()
    with ThreadPoolExecutor(a.threads) as ex:
        list(ex.map(sc.search, sample))
    many = (time.time() - t) / len(sample)
    windows = [np.subtract(*sc.index.pol[s[4]].window(s[3])[::-1]) for s in sample]
    log(f"search: {one * 1e3:.1f} ms per spectrum on one thread, {many * 1e3:.1f} ms on {a.threads}; window median {np.median(windows):,.0f} rows")
    rec10, rec100, recm = [], [], []
    t = time.time()
    for s, r in zip(sample[:a.brute], res[:a.brute]):
        b = brute(sc, s)
        for n, acc in ((10, rec10), (100, rec100)):
            want = top_rows(b, n)
            if want:
                acc.append(len(set(want) & set(top_rows(r, 10**9))) / len(want))
        want = top_molecules(sc, b, 100)
        if want:
            recm.append(len(set(want) & set(top_molecules(sc, r, 100))) / len(want))
    t_brute = (time.time() - t) / max(1, min(a.brute, len(sample)))
    log(f"recall: top-10 rows {np.mean(rec10):.3f}, top-100 rows {np.mean(rec100):.3f}, top-100 molecules {np.mean(recm):.3f} "
        f"(brute force {t_brute:.2f} s per spectrum)")
    p = {s: sc.index.pol[s] for s in (1, -1)}
    doc = {"tier": a.tier, "condition": a.condition, "git_commit": git_commit(), "scorer_version": A.SCORER.version,
           "parameters": {k: getattr(A, k) for k in ("TOL_DA", "BIN_DA", "WINDOW_DA", "PREFILTER_PEAKS", "QUERY_PEAKS", "EXACT_K", "MIN_PREFILTER",
                                                    "MIN_MATCHED", "N_ANALOGUES", "P", "ZERO_DA", "SIM", "LOSS_MIN")},
           "library_load_s": round(t_lib, 1), "index_and_structures_s": round(t_prep, 1),
           "index_rows": {"positive": len(p[1].rows), "negative": len(p[-1].rows)},
           "prefilter_entries": {"positive": p[1].entries, "negative": p[-1].entries},
           "index_bytes": int(sum(x.nbytes for q in p.values() for x in (*q.f, *q.nl, q.rows, q.mass, q.prec))),
           "sample_spectra": len(sample), "window_rows_median": float(np.median(windows)),
           "search_ms_per_spectrum": {"one_thread": round(one * 1e3, 2), f"{a.threads}_threads": round(many * 1e3, 2)},
           "brute_force": {"spectra": len(rec10), "s_per_spectrum": round(t_brute, 2), "recall_top10_rows": round(float(np.mean(rec10)), 4),
                           "recall_top100_rows": round(float(np.mean(rec100)), 4), "recall_top100_molecules": round(float(np.mean(recm)), 4)},
           "second_cleaning": {f"tier{t}": recleaned(t) for t in (1, 2)}, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    dump(doc, RESULTS / "analogue" / "speed.json")


if __name__ == "__main__":
    main()
