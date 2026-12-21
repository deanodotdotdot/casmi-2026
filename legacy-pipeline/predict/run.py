"""Predict: a file of test spectra in test.parquet's schema in, a submission out.

  .venv/bin/python -I predict/run.py --method cosine_padded --out build/predict/cosine_padded.csv
      [--spectra data/competition/test.parquet] [--library build/clean/combined.parquet]
      [--pool build/benchmark/pool.parquet] [--timing-json build/predict/timing.json] [--cleaned]
  .venv/bin/python -I predict/run.py --method merge [--checkpoint build/ranker/checkpoints/final/best.pt]
      [--pool-embeddings build/ranker/pool_A_embeddings] [--merge-params predict/merge_params.json]
      [--pool-cache-dir build/ranker] [--processes N] [--threads N] [--pool-counts pool_counts.parquet]

Raw spectra are cleaned exactly once, the way every library spectrum was (clean.peaks, then the adduct vocabulary);
`--cleaned` says the file already went through that (the benchmark's query sets) and must not be cleaned again,
because the peak merging is not idempotent. Every molecule_id in the file gets a row: a molecule whose spectra
are all unusable (unknown adduct) gets the fallback guess. The same code runs in the Kaggle notebook.

The merge methods (predict/merge.py) read two views of the same cleaned spectra: the library search's vectors and
the ranker's input dicts (with the file's instrument_type and collision_energy_ev when present). They propose from
the pool tiers their parameters name (merge, merge_nolib, merge_prior and merge_rerank: A and B; merge_tierA and merge_random: A),
whatever --pool-tiers says; the tier-A rows come from the ranker's cache of the pool (pool_A.parquet under
--pool-cache-dir, built from --pool on first use) and the tier-B rows from --pool through pool/windows.py. merge_prior
also reads the pool's PubMed and patent counts (predict.merge.PoolCounts): from --pool-counts when given (a
pool_counts.parquet), otherwise from --pool's own columns; it stops when neither has them. merge_rerank (S5) is
merge_prior's order read to its first 100 keys and re-ranked by predict/rerank.py's trees (the model JSON named in the
parameters, next to predict/); it also needs the counts' n_taxa column and fragments the candidates on --processes
(their mass lists cached under --fragment-cache when given). A variant with a `ranker` block (predict.ranker.variant_ranker)
runs with that block's checkpoint and tier-A embeddings, found in its dataset, whatever --checkpoint and --pool-embeddings
say; every other variant runs with those two, as before.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from clean.adducts import ADDUCTS, norm_adduct  # noqa: E402
from clean.peaks import clean_peaks  # noqa: E402
from predict import BUILD, CHECKPOINT, LIBRARY, POOL, POOL_EMBEDDINGS, POOL_TIERS, RANKER_CACHE, TEST_PARQUET  # noqa: E402
from predict.methods import MERGE_METHODS, METHODS, Pool, guesses, rank, reference_counts  # noqa: E402
from predict.search import COMPILED, Library, queries  # noqa: E402
from predict.submission import FALLBACK_GUESS, write_submission  # noqa: E402

COLUMNS = ["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
RANKER_COLUMNS = ["instrument_type", "collision_energy_ev"]  # the ranker's condition tokens, when the file has them


def load_views(path, cleaned: bool) -> tuple[list[str], dict, dict, dict]:
    """(molecule ids in order of first appearance, library queries by molecule, the ranker's spectrum dicts by
    molecule, counts). Raw files are cleaned here, once; both views hold the same usable spectra in file order."""
    names = pq.read_schema(path).names
    t = pq.read_table(path, columns=COLUMNS + [c for c in RANKER_COLUMNS if c in names])
    ids = t.column("molecule_id").to_pylist()
    adducts, prec = t.column("adduct").to_pylist(), t.column("precursor_mz").to_pylist()
    instruments = t.column("instrument_type").to_pylist() if "instrument_type" in t.column_names else [None] * t.num_rows
    energies = t.column("collision_energy_ev").to_pylist() if "collision_energy_ev" in t.column_names else [None] * t.num_rows
    mz_col, it_col = t.column("ms2_mzs").combine_chunks(), t.column("ms2_normalized_intensities").combine_chunks()
    off = mz_col.offsets.to_numpy()
    fm, fi = mz_col.flatten().to_numpy(zero_copy_only=False), it_col.flatten().to_numpy(zero_copy_only=False)
    keep_ids, keep_adducts, keep_prec, mzs, its = [], [], [], [], []
    ranker_specs: dict[str, list[dict]] = {}
    counts = {"spectra": t.num_rows, "unknown_adduct": 0, "empty_after_cleaning": 0}
    for i in range(t.num_rows):
        a = adducts[i] if cleaned else norm_adduct(adducts[i])
        if a not in ADDUCTS:
            counts["unknown_adduct"] += 1
            continue
        mz, it = fm[off[i]:off[i + 1]], fi[off[i]:off[i + 1]]
        if not cleaned:
            res = clean_peaks(mz, it, prec[i]) if len(mz) else None
            if res is None:
                counts["empty_after_cleaning"] += 1
                mz, it = np.array([]), np.array([])
            else:
                mz, it = res[0], res[1]
        keep_ids.append(ids[i]); keep_adducts.append(a); keep_prec.append(prec[i]); mzs.append(mz); its.append(it)
        ranker_specs.setdefault(ids[i], []).append({"mz": np.asarray(mz, float), "it": np.asarray(it, float), "precursor": prec[i], "adduct": a,
                                                    "instrument": instruments[i], "energies": energies[i]})
    order = list(dict.fromkeys(ids))
    return order, queries(keep_ids, keep_adducts, keep_prec, mzs, its), ranker_specs, counts


def load_spectra(path, cleaned: bool) -> tuple[list[str], dict, dict]:
    """(molecule ids in order of first appearance, queries by molecule, counts). Raw files are cleaned here."""
    order, by_mol, _, counts = load_views(path, cleaned)
    return order, by_mol, counts


def predict(spectra, library, pool_path, method: str, out, cleaned: bool = False, timing_json=None, log=print, pool_tiers: str | None = POOL_TIERS,
            trace_path=None, **merge_kw) -> dict:
    """Run one method end to end; returns the timing record. The merge methods go to predict_merge (`merge_kw`)."""
    if method not in METHODS:
        raise ValueError(method)
    if method in MERGE_METHODS:
        return predict_merge(spectra, library, pool_path, method, out, cleaned, timing_json, log, trace_path=trace_path, **merge_kw)
    from predict.trace import Trace
    trace = Trace(trace_path) if trace_path else None
    t0 = time.time()
    stages = {}
    order, by_mol, counts = load_spectra(spectra, cleaned)
    stages["load"] = round(time.time() - t0, 1)
    log(f"spectra {counts['spectra']:,} of {len(order):,} molecules; unknown adduct {counts['unknown_adduct']}, "
        f"empty after cleaning {counts['empty_after_cleaning']} ({stages['load']} s)")
    t1 = time.time()
    lib = Library(library)
    index, ref_count = lib.index(), reference_counts(lib)
    pool = Pool.read(pool_path, pool_tiers)
    stages["index"] = round(time.time() - t1, 1)
    log(f"library {lib.n:,} spectra, {lib.X.nnz:,} peaks, {len(ref_count):,} molecules; pool {len(pool.keys):,} molecules; "
        f"matching loop {'compiled' if COMPILED else 'in Python'} ({stages['index']} s)")
    t2 = time.time()
    rng = np.random.default_rng(0)
    subs, fallback = {}, 0
    for mid in order:
        specs = by_mol.get(mid)
        if not specs:
            subs[mid] = [FALLBACK_GUESS]; fallback += 1
            continue
        keys = rank(specs, lib, index, pool, ref_count, set(), rng, want_cosine=method not in ("precursor_count", "formula_random"))[method]
        if trace:
            trace.keys(mid, "retrieval_after_limit", keys, pool.smiles_of.get)
            trace.emit(mid, "retrieval_before_limit", status="unknown", reason="simple retrieval internal limits are not instrumented")
        subs[mid] = guesses(keys, pool.smiles_of)
    if trace:
        for mid in order:
            for stage in ("generated_before_limit", "generated_after_limit", "generation_search", "selected", "inserted"):
                trace.emit(mid, stage, status="not-run", reason="method has no generator")
    stages["search"] = round(time.time() - t2, 1)
    df = write_submission(subs, out)
    if trace:
        for row in df.itertuples():
            trace.emit(row.molecule_id, "final25", row.smiles.split(";"))
    n = df.smiles.str.count(";") + 1
    record = {"method": method, "spectra": str(spectra), "library": str(library), "pool": str(pool_path), "pool_tiers": pool_tiers, "n_spectra": counts["spectra"],
              "n_molecules": len(order), "fallback_molecules": fallback, "guesses_min": int(n.min()), "guesses_mean": round(float(n.mean()), 2),
              "guesses_max": int(n.max()), "stages_s": stages, "total_s": round(time.time() - t0, 1)}
    log(f"wrote {out}: {len(df)} molecules, {record['guesses_min']}-{record['guesses_max']} guesses each (mean {record['guesses_mean']}), "
        f"{fallback} fallback; {record['total_s']} s")
    if timing_json:
        Path(timing_json).parent.mkdir(parents=True, exist_ok=True)
        Path(timing_json).write_text(json.dumps(record, indent=1) + "\n")
    return record


def scorer_rows(spectra, cleaned: bool) -> dict:
    """molecule_id -> its rows of the spectra file (test.parquet's schema) for the re-ranker's extra scorers, cleaned
    exactly as load_views cleans them (the adduct vocabulary, clean.peaks; rows of an unknown adduct dropped, a spectrum
    with nothing left after cleaning kept with no peaks), so that a scorer sees on Kaggle what it saw on the benchmark,
    whose query sets are already cleaned (`cleaned`: the file already went through that)."""
    import pandas as pd
    df = pd.read_parquet(spectra)
    df["molecule_id"] = df["molecule_id"].astype(str)
    if not cleaned:
        keep, mzs, its, adducts = [], [], [], []
        for mz, it, prec, ad in zip(df["ms2_mzs"], df["ms2_normalized_intensities"], df["precursor_mz"], df["adduct"]):
            a = norm_adduct(ad)
            keep.append(a in ADDUCTS)
            mz, it = np.asarray(mz if mz is not None else [], float), np.asarray(it if it is not None else [], float)
            res = clean_peaks(mz, it, prec) if a in ADDUCTS and len(mz) else None
            mzs.append(np.asarray(res[0], float) if res is not None else np.array([]))
            its.append(np.asarray(res[1], float) if res is not None else np.array([]))
            adducts.append(a)
        df = df.assign(adduct=adducts, ms2_mzs=mzs, ms2_normalized_intensities=its)[np.array(keep, bool)]
    return {mid: g.reset_index(drop=True) for mid, g in df.groupby("molecule_id", sort=False)}


def write_record(record: dict, timing_json) -> None:
    if timing_json:
        Path(timing_json).parent.mkdir(parents=True, exist_ok=True)
        Path(timing_json).write_text(json.dumps(record, indent=1) + "\n")


def predict_merge(spectra, library, pool_path, method: str, out, cleaned: bool = False, timing_json=None, log=print, checkpoint=CHECKPOINT,
                  pool_embeddings=POOL_EMBEDDINGS, merge_params=None, pool_cache_dir=RANKER_CACHE, processes: int | None = None,
                  threads: int | None = None, scorer=None, pool_counts=None, fragment_cache=None, trace_path=None) -> dict:
    """One merge method end to end (predict/merge.py): the two views of the cleaned spectra, the library hits, the
    ranker's windows, one list per molecule, the strict writer. `scorer` replaces the ranker (tests); `pool_counts` is
    the documentation prior's counts file (merge_prior; default: the pool file's own columns)."""
    from predict.merge import MergeRanker, PoolCounts, library_hits, load_params, molecule_query, random_generators, side_spec, variant_config
    from predict.trace import Trace
    trace = Trace(trace_path) if trace_path else None
    t0 = time.time()
    stages = {}
    params = load_params(merge_params)
    cfg = variant_config(method, params)
    from predict.ranker import RANKER_BLOCK, variant_ranker
    checkpoint, pool_embeddings, _ = variant_ranker(cfg, checkpoint, pool_embeddings, log)  # the variant's ranker block, if any (unchanged otherwise)
    processes = processes or len(os.sched_getaffinity(0)) or 1  # the CPUs this process may use
    order, by_mol, ranker_specs, counts = load_views(spectra, cleaned)
    stages["load"] = round(time.time() - t0, 1)
    log(f"spectra {counts['spectra']:,} of {len(order):,} molecules; unknown adduct {counts['unknown_adduct']}, "
        f"empty after cleaning {counts['empty_after_cleaning']} ({stages['load']} s); method {method}: tiers {cfg['tiers']}, "
        f"library {cfg['library']}, order {cfg['order']}")
    lib = index = None
    if cfg["library"]:
        t1 = time.time()
        lib = Library(library)
        index = lib.index()
        stages["index"] = round(time.time() - t1, 1)
        log(f"library {lib.n:,} spectra, {lib.X.nnz:,} peaks; matching loop {'compiled' if COMPILED else 'in Python'} ({stages['index']} s)")
    t1 = time.time()
    if scorer is None:
        from predict.ranker import RankerScorer
        scorer = RankerScorer(checkpoint, pool_embeddings, pool_path, "A", "cpu", pool_cache_dir=pool_cache_dir, log=log, threads=threads or len(os.sched_getaffinity(0)))
    stages["ranker_load"] = round(time.time() - t1, 1)
    log(f"ranker {checkpoint}: tier-A pool {len(scorer.pool.keys):,} rows ({stages['ranker_load']} s)")
    t1 = time.time()
    mids = [m for m in order if ranker_specs.get(m)]
    flat = [s for m in mids for s in ranker_specs[m]]
    emb = scorer.embed(flat) if flat else np.zeros((0, 1), np.float32)
    starts = np.r_[0, np.cumsum([len(ranker_specs[m]) for m in mids])].astype(int)
    mols = [molecule_query(m, ranker_specs[m], emb[starts[i]:starts[i + 1]], params, log) for i, m in enumerate(mids)]
    stages["embed_queries"] = round(time.time() - t1, 1)
    log(f"embedded {len(flat):,} query spectra ({stages['embed_queries']} s)")
    doc_counts = None  # the documentation prior's PubMed and patent counts (merge_prior)
    if side_spec(cfg)[1] is not None:
        t1 = time.time()
        doc_counts = PoolCounts.read(pool_counts or pool_path, cfg["tiers"], log=log)
        stages["pool_counts"] = round(time.time() - t1, 1)
    rerank = "rerank" in cfg
    t1 = time.time()
    side_kw = {}
    if rerank:
        from predict.rerank import side_kwargs
        side_kw = side_kwargs(cfg["rerank"])  # the variant's scope (rerank.keep; without it KEEP_RERANK, as before)
    side = MergeRanker.for_variant(scorer, params, method, pool_path, pool_counts=doc_counts, processes=processes, log=log, **side_kw)
    side.trace = trace
    side.prepare(mols, pool_order=cfg["order"] == "random")
    stages["windows"] = round(time.time() - t1, 1)
    t1 = time.time()
    rngs = random_generators(params, method) if cfg["order"] == "random" else None
    keep = scorer.smiles_of
    subs, fallback, promoted = {}, 0, 0
    hits_of = {}
    for mid in order:
        if not ranker_specs.get(mid):
            continue
        hits_of[mid] = library_hits(by_mol[mid], lib, index, params["library_ppm"], keep=keep) if cfg["library"] else None
        if trace:
            trace.keys(mid, "library_retrieval", hits_of[mid] or [], side.smiles_of)
        promoted += bool(hits_of[mid]) and max(h.mean for h in hits_of[mid].values()) >= params["cutoff"]
    lists, reranker = {}, None
    if rerank:  # S4's first 100 per molecule, the fragment check on them, the trees' order
        from predict.fragments import FragmentCache
        from predict.rerank import Reranker, molecule_context
        reranker = Reranker(params, doc_counts, cache=FragmentCache(fragment_cache, log=log), processes=processes, variant_name=method, log=log)
        reranker.trace = trace
        rows_of = scorer_context = None
        if reranker.extras:  # the extra scorers (predict/scorers) read the raw rows and the whole library
            from predict.scorers import Context
            rows_of = scorer_rows(spectra, cleaned)
            scorer_context = Context("serve", library=lib, index=index, smiles_of=side.smiles_of, processes=processes, log=log, key="serve")
        lists = reranker.lists(side, {m.molecule_id: molecule_context(m, ranker_specs[m.molecule_id]) for m in mols}, hits_of,
                               rows_of=rows_of, scorer_context=scorer_context)
    if trace and (reranker is None or reranker.channel is None):
        for mid in order:
            for stage in ("generated_before_limit", "generated_after_limit", "generation_search", "selected", "inserted"):
                trace.emit(mid, stage, status="not-run", reason="method has no generator")
    for mid in order:
        if not ranker_specs.get(mid):
            subs[mid] = [FALLBACK_GUESS]; fallback += 1
            continue
        keys = lists[mid] if rerank else side.keys(method, mid, hits_of[mid], rngs=rngs)
        subs[mid] = guesses(keys, {k: side.smiles_of(k) for k in keys})
        fallback += subs[mid] == [FALLBACK_GUESS]
    stages["lists"] = round(time.time() - t1, 1)
    if reranker is not None:
        stages["rerank"] = {k: round(v, 1) for k, v in reranker.timing.items()}
        if reranker.channel is not None:
            stages["class3"] = dict(reranker.channel.timing)
        stages["rerank"]["fragmented"] = reranker.cache.timing["computed"]
        stages["rerank"]["fragment_s"] = round(reranker.cache.timing["seconds"], 1)
        log(f"re-ranked {len(lists):,} molecules: {stages['rerank']}")
    df = write_submission(subs, out)
    if trace:
        for row in df.itertuples():
            trace.emit(row.molecule_id, "final25", row.smiles.split(";"))
    n = df.smiles.str.count(";") + 1
    record = {"method": method, "spectra": str(spectra), "library": str(library) if cfg["library"] else None, "pool": str(pool_path), "pool_tiers": cfg["tiers"],
              "checkpoint": str(checkpoint), **({"pool_embeddings": str(pool_embeddings)} if RANKER_BLOCK in cfg else {}),
              "merge_params": {k: v for k, v in params.items() if k not in ("provenance", "variants")}, "variant": cfg,
              "pool_counts": {"file": str(pool_counts or pool_path), "keys": len(doc_counts)} if doc_counts is not None else None,
              "n_spectra": counts["spectra"], "spectra_counts": counts, "n_molecules": len(order), "fallback_molecules": fallback, "molecules_with_promoted_hit": int(promoted),
              "guesses_min": int(n.min()), "guesses_mean": round(float(n.mean()), 2), "guesses_max": int(n.max()), "ranker_counts": dict(side.counts),
              "ranker_stages_s": {k: round(v, 1) for k, v in side.timing.items()}, "stages_s": stages, "total_s": round(time.time() - t0, 1)}
    log(f"wrote {out}: {len(df)} molecules, {record['guesses_min']}-{record['guesses_max']} guesses each (mean {record['guesses_mean']}), "
        f"{fallback} fallback, {promoted} with a promoted hit; {record['total_s']} s")
    write_record(record, timing_json)
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--spectra", default=str(TEST_PARQUET))
    ap.add_argument("--library", default=str(LIBRARY))
    ap.add_argument("--pool", default=str(POOL))
    ap.add_argument("--pool-tiers", default=POOL_TIERS, help="pool tiers to propose from, e.g. A or AB (default %(default)s)")
    ap.add_argument("--method", choices=METHODS, default="cosine_padded")
    ap.add_argument("--out", default=None, help="default build/predict/<method>.csv")
    ap.add_argument("--timing-json", default=None)
    ap.add_argument("--trace-path", default=None)
    ap.add_argument("--cleaned", action="store_true", help="the spectra are already cleaned (do not clean again)")
    ap.add_argument("--checkpoint", default=str(CHECKPOINT), help="merge methods: the ranker checkpoint")
    ap.add_argument("--pool-embeddings", default=str(POOL_EMBEDDINGS), help="merge methods: the stem of the precomputed tier-A embeddings")
    ap.add_argument("--merge-params", default=None, help="merge methods: the parameters file (default predict/merge_params.json)")
    ap.add_argument("--pool-cache-dir", default=str(RANKER_CACHE), help="merge methods: where the tier-A pool cache pool_A.parquet is (or is written)")
    ap.add_argument("--processes", type=int, default=None, help="merge methods: processes for tier-B fingerprints (default: the CPUs this process may use)")
    ap.add_argument("--threads", type=int, default=None, help="merge methods: torch threads (default: the CPUs this process may use)")
    ap.add_argument("--pool-counts", default=None, help="merge_prior: the pool's PubMed and patent counts (pool_counts.parquet; default: --pool's columns)")
    ap.add_argument("--fragment-cache", default=None, help="merge_rerank: a directory caching the candidates' fragment masses (default: none)")
    args = ap.parse_args()
    out = args.out or BUILD / f"{args.method}.csv"
    merge_kw = {"checkpoint": args.checkpoint, "pool_embeddings": args.pool_embeddings, "merge_params": args.merge_params,
                "pool_cache_dir": args.pool_cache_dir, "processes": args.processes, "threads": args.threads, "pool_counts": args.pool_counts, "fragment_cache": args.fragment_cache} if args.method in MERGE_METHODS else {}
    predict(args.spectra, args.library, args.pool, args.method, out, args.cleaned, args.timing_json, pool_tiers=args.pool_tiers, trace_path=args.trace_path, **merge_kw)


if __name__ == "__main__":
    main()
