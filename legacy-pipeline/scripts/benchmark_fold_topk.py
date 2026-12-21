"""Validate and time fold-column reuse and analogue selection without writing to a source pipeline.

python -B -I scripts/benchmark_fold_topk.py --baseline da6408d --sample-root /path/to/completed/b75/checkout
The source is read-only. Temporary score tables live in a private temporary directory; JSON goes to stdout.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from numba import njit  # noqa: E402
from predict import scorers  # noqa: E402
from predict.scorers import analogue as A, frag2 as F  # noqa: E402
from scripts.benchmark_scorer_hotspots import compare, reference  # noqa: E402


@njit(cache=True)
def full_sort(v, k):
    return np.argsort(-v, kind="mergesort")[:k]


def analogue_checks(old):
    rng = np.random.default_rng(321)
    selection = {}
    for n in (20000, 100000, 500000):
        values = rng.integers(5, 1000, n).astype(np.float32) / 1000
        selection[str(n)] = compare(lambda: full_sort(values, 10000), lambda: A._stable_top(values, 10000), 11)
    n = 36000  # even one third of the visible rows exceeds the 10,000-row cutoff for shifted queries
    mz = np.array([65.0386, 77.0386, 103.0542, 117.0335, 140.1, 160.1, 190.1, 220.1])
    fm = mz[None, :] + rng.choice([-0.005, 0.0, 0.005], (n, len(mz)))
    fi = rng.uniform(0.1, 1, fm.shape)  # float64, like the cleaned library's intensity column
    lib = SimpleNamespace(adducts=["[M+H]+"], adduct_code=np.zeros(n, np.int64),
                          precursor=300.0 + (np.arange(n) % 3) * 14.01565,
                          off=np.arange(n + 1, dtype=np.int64) * len(mz), fm=fm.ravel(), fi=fi.ravel(),
                          molecule_key=np.array([f"L{i // 3}" for i in range(n)], dtype=object))
    index = A.AnalogueIndex(lib, log=lambda s: None)
    mask = np.ones(n, bool)
    mask[::17] = False
    visible = index.visible(mask)[1]
    pol = index.pol[1]
    checks = {}
    for shift in (0.0, 14.01565, -14.01565):
        qm, qi, qp = mz + shift, np.linspace(0.2, 1, len(mz)), 300.0 + shift
        fb, fw, nb, nw = A.query_bins(qm, qi, qp)
        okf, okn = (fb >= 0) & (fb < pol.n_bins - 1), (nb >= 0) & (nb < pol.n_bins - 1)
        lo, hi = pol.window(qp - 1.007276)
        args = (qm, qi, qp, fb[okf], fw[okf].astype(np.float32), nb[okn], nw[okn].astype(np.float32), lo, hi, visible,
                *pol.f, *pol.nl, pol.rows, pol.prec, lib.off, lib.fm, lib.fi, A.EXACT_K, A.MIN_PREFILTER, A.TOL_DA, A.LOSS_MIN)
        before, after = old._search(*args), A._search(*args)
        for a, b in zip(after, before):
            np.testing.assert_array_equal(a, b)
        assert len(after[0]) == A.EXACT_K
        # Stack only for the timing helper; equality of each original dtype was already checked above.
        checks[str(shift)] = compare(lambda: np.vstack(old._search(*args)), lambda: np.vstack(A._search(*args)), 5)
    return {"selection": selection, "full_search": checks, "library_rows": n, "selected_rows": A.EXACT_K}


def check_table(actual, path, ids):
    keys = ["condition", "molecule_id", "candidate_key"]
    saved = pq.read_table(path, filters=[("molecule_id", "in", ids)], columns=keys + list(F.COLUMNS), use_threads=False).to_pandas()
    for d in (actual, saved):
        d.sort_values(keys, inplace=True, ignore_index=True)
    pd.testing.assert_frame_equal(actual, saved, check_exact=True)
    return int(len(actual) * len(F.COLUMNS))


def frag2_checks(source, sample_size, output):
    """Run the real driver on a small selection from every completed b75 fold, always in a private output directory."""
    from rankers import folds as FO, score as driver, scope
    chosen = {}
    for k in range(5):
        p = source / f"build/rankers/frag2/scores_t2_retier_resample_top300_b75_fold{k}.parquet"
        ids = []
        for batch in pq.ParquetFile(p).iter_batches(columns=["molecule_id"], batch_size=8192, use_threads=False):
            ids = list(dict.fromkeys(ids + batch.column(0).to_pylist()))[:sample_size]
            if len(ids) >= sample_size:
                break
        chosen[k] = ids
    ids = sorted({mid for group in chosen.values() for mid in group})
    rows = pq.read_table(source / "build/benchmark/tier2_queries.parquet", filters=[("molecule_id", "in", ids)],
                         columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct"], use_threads=False).to_pandas()
    rows = dict(tuple(rows.groupby("molecule_id", sort=False)))
    driver.raw_rows = lambda tier: rows
    driver.log = lambda s: None
    FO.folds = lambda: chosen
    FO.loss_table = lambda k, *args: source / f"build/rankers/hygiene/frag2_losses_fold{k}.json"
    reports = {}
    for retier in (False, True):
        variant = "resample" if retier else None
        tag = "t2_retier_resample_top300_b75" if retier else "t2_top300_b75"
        table = pq.read_table(source / f"build/merge/rerank_{tag}.parquet", filters=[("molecule_id", "in", ids)],
                              columns=["condition", "molecule_id", "candidate_key", "position"], use_threads=False).to_pandas()
        keys = sorted(set(table.candidate_key))
        smiles = {}
        for path in (source / "build/rankers/_common/key_smiles.parquet", source / f"build/rankers/b75/key_smiles_{tag}.parquet"):
            key = next(c for c in pq.read_schema(path).names if c != "smiles")
            data = pq.read_table(path, filters=[(key, "in", keys)], columns=[key, "smiles"], use_threads=False).to_pydict()
            smiles.update(zip(data[key], data["smiles"]))
        driver.candidate_table = lambda *args, **kwargs: table.copy()
        driver.table_name = lambda *args: tag
        scope.key_smiles = lambda *args: smiles

        def path_of(name, tier, retier=False, limit=None, variant=None, fold=None, top=None):
            return output / f"scores_{tag}{'' if fold is None else '_fold' + str(fold)}.parquet"

        driver.score_path = path_of
        sc = F.Frag2Scorer()
        scorers.load = lambda name: sc
        full = driver.score_table("frag2", 2, retier=retier, variant=variant, top=300, processes=1)
        checked = check_table(full, source / f"build/rankers/frag2/scores_{tag}.parquet", ids)
        folds = {}
        for k in range(5):
            # Match separate CLI invocations: fresh structure cache for both the accelerated and reference runs.
            sc = F.Frag2Scorer()
            start = time.perf_counter()
            actual = driver.score_table("frag2", 2, retier=retier, variant=variant, fold=k, top=300, processes=1)
            fast_seconds = time.perf_counter() - start
            checked += check_table(actual, source / f"build/rankers/frag2/scores_{tag}_fold{k}.parquet", chosen[k])
            path = path_of("frag2", 2, fold=k)
            rec = json.loads(path.with_suffix(".json").read_text())["frag2_fold_reuse"]
            assert rec["reused_groups"] > 0 and rec["computed_groups"] == 0
            # Disable reuse in this temporary full-table manifest to time the original calculation through the same driver.
            path.unlink()
            full_meta = path_of("frag2", 2).with_suffix(".json")
            meta = full_meta.read_text()
            doc = json.loads(meta)
            del doc["frag2_reuse"]
            full_meta.write_text(json.dumps(doc))
            sc = F.Frag2Scorer()
            start = time.perf_counter()
            reference_table = driver.score_table("frag2", 2, retier=retier, variant=variant, fold=k, top=300, processes=1)
            old_seconds = time.perf_counter() - start
            full_meta.write_text(meta)
            for d in (actual, reference_table):
                d.sort_values(["condition", "molecule_id", "candidate_key"], inplace=True, ignore_index=True)
            pd.testing.assert_frame_equal(actual, reference_table, check_exact=True)
            folds[str(k)] = {"molecules": len(chosen[k]), "exact_equal": True, "reused_groups": rec["reused_groups"],
                             "full_seconds": old_seconds, "reuse_seconds": fast_seconds, "speedup": old_seconds / fast_seconds}
        reports[tag] = {"values_checked_against_saved_tables": checked, "folds": folds}
    return reports


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", default="da6408d", help="trusted local git revision before these changes")
    ap.add_argument("--sample-root", type=Path)
    ap.add_argument("--sample-molecules-per-fold", type=int, default=8)
    args = ap.parse_args()
    if args.sample_molecules_per_fold < 1:
        ap.error("--sample-molecules-per-fold must be positive")
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    with tempfile.TemporaryDirectory(prefix="fold-topk-check-") as tmp:
        doc = {"baseline": args.baseline, "analogue": analogue_checks(reference(args.baseline, "analogue", tmp)),
               "note": "small samples on one process, concurrent jobs affect timings; not a full-pipeline forecast"}
        if args.sample_root:
            doc["frag2"] = frag2_checks(args.sample_root, args.sample_molecules_per_fold, Path(tmp))
    print(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()
