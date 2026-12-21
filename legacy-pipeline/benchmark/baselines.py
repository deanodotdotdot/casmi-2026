"""Anchor methods, run on every tier and condition so that every later method has something to beat and the hiding
mechanics are exercised end to end. The methods are predict/methods.py (precursor_count, formula_random,
cosine_library, cosine_padded, router) and the search is predict/search.py: the benchmark runs exactly the code the
notebook submits, with the library restricted to the condition's visible rows and the class-3 keys forbidden.

Run: .venv/bin/python -I benchmark/baselines.py [--tiers 1 2] [--conditions class1 ...] [--methods ...] [--check]
Submissions go to build/benchmark/submissions/, scores to results/benchmark/. `--check` compares the fast cosine
with the exact per-pair one on random (query, window row) pairs and writes results/benchmark/similarity_check_t{tier}.json.

The merge methods (predict/merge.py: merge, merge_tierA, merge_nolib, merge_random, merge_prior) run through the
ranker hook:

  .venv/bin/python -I benchmark/baselines.py --methods merge merge_nolib --pool build/pool/pool.parquet --pool-tiers AB --label-suffix @poolAB
  .venv/bin/python -I benchmark/baselines.py --methods merge_tierA merge_random --pool build/pool/pool.parquet --pool-tiers A --label-suffix @poolA
  .venv/bin/python -I benchmark/baselines.py --methods merge_prior --pool build/pool/pool.parquet --pool-tiers AB --label-suffix @poolAB
  .venv/bin/python -I benchmark/baselines.py --methods merge_rerank --pool build/pool/pool.parquet --pool-tiers AB --label-suffix @poolAB
      [--checkpoint build/ranker/checkpoints/final/best.pt] [--pool-embeddings build/ranker/pool_A_embeddings]
      [--merge-params predict/merge_params.json] [--tier-b-fingerprints build/ranker/fingerprints/pool_B_t{tier}.parquet]

The ranker's side does not depend on the condition (it never reads the library), so it is computed once per tier:
the query spectra embedded once (cached in build/merge/query_embeddings_t{tier}.npy, checked against a fresh
embedding of a sample), every molecule's windows (predict.merge.MergeRanker); then per condition the library hits and
one list per method, exactly as predict.run.predict_merge does for the test file. `--pool-tiers` must be the tiers
the methods' parameters name, and the methods of one invocation must share one ranker side (predict.merge.side_spec:
merge_prior's prior and window run on their own). merge_prior reads the pool's PubMed and patent counts from
--pool-counts, or from --pool's own columns. merge_rerank shares merge_prior's side (with the re-ranker's detail) and
reads the fragment cache build/merge/fragments. The run's counts and seconds go to results/merge/build_runs.json
(merge_prior's to results/merge/prior_runs.json, merge_rerank's to results/merge/rerank_runs.json).
"""
from __future__ import annotations

import os
import argparse
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmark import BUILD, COMBINED, RESULTS, ROOT  # noqa: E402
from benchmark.conditions import CONDITIONS, hidden_candidate_keys, library_mask  # noqa: E402
from benchmark.pool import POOL  # noqa: E402
from benchmark.run import one_line, score_file  # noqa: E402
from predict import CHECKPOINT, POOL_EMBEDDINGS  # noqa: E402
from predict.methods import ANCHORS, MERGE_METHODS, METHODS, Pool, guesses, rank, reference_counts  # noqa: E402
from predict.search import BOUND_MIN, PPM_LIBRARY, Library, cosine_exact, queries_from_parquet, similarities  # noqa: E402
from predict.submission import write_submission  # noqa: E402


@lru_cache(maxsize=2)
def raw_query_rows(tier: int) -> dict:
    """molecule_id -> its query rows (tier{tier}_queries.parquet, test.parquet's schema, already cleaned), for the extra
    scorers."""
    df = pd.read_parquet(BUILD / f"tier{tier}_queries.parquet")
    df["molecule_id"] = df["molecule_id"].astype(str)
    return {mid: g.reset_index(drop=True) for mid, g in df.groupby("molecule_id", sort=False)}


def load_queries(tier: int) -> dict:
    return queries_from_parquet(BUILD / f"tier{tier}_queries.parquet")


def check_agreement(lib: Library, tier: int, n_pairs: int = 3000, seed: int = 0) -> dict:
    """Exact versus sparse cosine on random (query, same-adduct window row) pairs."""
    rng = np.random.default_rng(seed)
    queries = load_queries(tier)
    index = lib.index()
    specs = [s for v in queries.values() for s in v]
    diffs, exact_vals = [], []
    while len(diffs) < n_pairs:
        a, mz, qv, qn, (qm, qi) = specs[rng.integers(len(specs))]
        rows = Library.window(index, a, mz, PPM_LIBRARY)
        if len(rows) == 0:
            continue
        r = rows[rng.integers(len(rows))]
        rm, ri = lib.peaks(r)
        e = cosine_exact(qm, qi, rm, ri)
        s = float(similarities(lib, np.array([r]), qv, qn, qm, qi)[0])
        if e < BOUND_MIN:  # below the prefilter threshold the fast path returns 0 by design
            s = max(s, 0.0); e_cmp = 0.0 if s == 0.0 else e
        else:
            e_cmp = e
        diffs.append(s - e_cmp); exact_vals.append(e)
    d, e = np.abs(np.array(diffs)), np.array(exact_vals)
    out = {"tier": tier, "pairs": n_pairs, "abs_difference_median": float(np.median(d)), "abs_difference_p95": float(np.percentile(d, 95)), "abs_difference_max": float(d.max()),
           "share_equal_to_1e-6": float((d <= 1e-6).mean()), "exact_cosine_median": float(np.median(e)), "pairs_with_exact_above_0.5": int((e > 0.5).sum()),
           "abs_difference_max_above_0.5": float(d[e > 0.5].max()) if (e > 0.5).any() else None, "note": f"rows with an exact cosine below {BOUND_MIN} may be skipped by the bound and score 0"}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"similarity_check_t{tier}.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def run_tier(tier: int, conditions: list[str], methods: list[str], lib: Library, pool: Pool, processes: int, suffix: str = "") -> list[dict]:
    """Every method under every condition; `suffix` is appended to the method labels (a pool variant, say)."""
    queries = load_queries(tier)
    want_cosine = any(m not in ("precursor_count", "formula_random") for m in methods)
    results = []
    for condition in conditions:
        t0 = time.time()
        visible = library_mask(lib.molecule_key, lib.observation_key, tier, condition)
        index = lib.index(visible)
        ref_count = reference_counts(lib, visible)  # the tie-break counts only the references the condition leaves visible
        forbidden = hidden_candidate_keys(tier, condition)
        rng = np.random.default_rng(0)
        subs = {m: {} for m in methods}
        for mid, specs in queries.items():
            lists = rank(specs, lib, index, pool, ref_count, forbidden, rng, want_cosine)
            for m in methods:
                subs[m][mid] = guesses(lists[m], pool.smiles_of)
        for m in methods:
            path = BUILD / "submissions" / f"{m}{suffix}_t{tier}_{condition}.csv"
            write_submission(subs[m], path)
            s, _ = score_file(tier, condition, path, m + suffix, processes)
            results.append(s)
            print(one_line(s), f"({time.time() - t0:.0f}s)", flush=True)
    return results


MERGE_BUILD = ROOT / "build" / "merge"


def query_embeddings_path(tier: int, tag: str | None = None) -> Path:
    """The query embeddings' cache of a tier: build/merge/query_embeddings_t{tier}.npy (final30's), or for the ranker of a
    table tag (another checkpoint, predict.ranker.variant_ranker) build/rankers/<tag>/query_embeddings_t{tier}.npy."""
    if tag is None:
        return MERGE_BUILD / f"query_embeddings_t{tier}.npy"
    from rankers.common import check_tag
    return ROOT / "build" / "rankers" / check_tag(tag) / f"query_embeddings_t{tier}.npy"


MERGE_RUNS = ROOT / "results" / "merge" / "build_runs.json"
PRIOR_RUNS = ROOT / "results" / "merge" / "prior_runs.json"  # the runs of merge_prior (docs/merges/merge_prior.md)
RERANK_RUNS = ROOT / "results" / "merge" / "rerank_runs.json"  # the runs of merge_rerank (docs/merges/merge_reranker.md)
FRAGMENT_CACHE = ROOT / "build" / "merge" / "fragments"  # merge_rerank's fragment masses (benchmark/rerank_features.py fills it)
TIER_B_FINGERPRINTS = str(ROOT / "build" / "ranker" / "fingerprints" / "pool_B_t{tier}.parquet")


def merge_query_embeddings(scorer, tier: int, ranker_queries: dict, log=print, cache=None) -> tuple[dict, dict]:
    """{molecule_id: (n, d) query embeddings} of a tier, from build/merge/query_embeddings_t{tier}.npy (the answers'
    molecule order, then each molecule's spectra in file order, as benchmark/merge_features.py wrote it) when its length
    matches and a fresh embedding of its first 64 spectra agrees within 1e-4; otherwise embedded and saved there.
    `cache` names another file (another ranker checkpoint's: query_embeddings_path), written by an atomic replace."""
    import pandas as pd
    ids = list(pd.read_parquet(BUILD / f"tier{tier}_answers.parquet", columns=["molecule_id"])["molecule_id"].astype(str))
    flat = [s for m in ids for s in ranker_queries[m]]
    own = cache is not None
    cache = MERGE_BUILD / f"query_embeddings_t{tier}.npy" if cache is None else Path(cache)
    info = {"cache": str(cache.relative_to(ROOT)) if cache.is_relative_to(ROOT) else str(cache), "spectra": len(flat)}
    emb = np.load(cache) if cache.exists() else None
    if emb is not None and len(emb) == len(flat):
        diff = float(np.abs(scorer.embed(flat[:64]) - emb[:64]).max())
        info["sample_max_abs_difference"] = diff
        if diff > 1e-4:
            emb = None
    else:
        emb = None
    if emb is None:
        t0 = time.time()
        emb = scorer.embed(flat)
        if own:  # never through a hard link into another file: a new inode
            import os
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_name(f".{cache.stem}.{os.getpid()}.tmp.npy")
            np.save(tmp, emb)
            os.replace(tmp, cache)
        else:
            MERGE_BUILD.mkdir(parents=True, exist_ok=True)
            np.save(cache, emb)
        info["embedded_s"] = round(time.time() - t0, 1)
        log(f"tier {tier}: embedded {len(flat):,} query spectra ({info['embedded_s']} s), saved to {cache}")
    else:
        info["reused"] = True
        log(f"tier {tier}: query embeddings from {cache} (a fresh sample agrees to {info['sample_max_abs_difference']:.1e})")
    starts = np.r_[0, np.cumsum([len(ranker_queries[m]) for m in ids])].astype(int)
    return {m: emb[starts[i]:starts[i + 1]] for i, m in enumerate(ids)}, info


def seed_metric_keys() -> int:
    """predict.merge.METRIC_KEYS (the re-ranked lists' one guess per metric key) seeded from the caches of the same
    function, read only: the scorer's key cache and the candidate tables' metric keys (benchmark/hygiene.py metric-keys).
    Only a speed-up: a SMILES not in them is keyed on the spot."""
    from benchmark.merge_rerank import METRIC_KEYS
    from benchmark.scorer import KEY_CACHE
    from predict import merge as PM
    n = len(PM.METRIC_KEYS)
    if KEY_CACHE.exists():
        c = pd.read_parquet(KEY_CACHE, columns=["smiles", "key"])
        PM.METRIC_KEYS.update(zip(c["smiles"], c["key"].where(c["key"].notna(), None)))
    if METRIC_KEYS.exists():
        c = pd.read_parquet(METRIC_KEYS, columns=["smiles", "metric_key"])
        PM.METRIC_KEYS.update(zip(c["smiles"], c["metric_key"].where(c["metric_key"].notna(), None)))
    return len(PM.METRIC_KEYS) - n


def run_merge_tier(tier: int, conditions: list[str], methods: list[str], lib: Library, args, suffix: str = "") -> list[dict]:
    """The merge methods under every condition (the ranker hook): the ranker's side once per tier, then per condition
    the library hits and one list per method, through predict.merge as predict.run.predict_merge runs it."""
    from predict.merge import MergeRanker, PoolCounts, library_hits, load_params, molecule_query, random_generators, side_spec, variant_config
    from predict.ranker import RankerScorer
    from ranker import BENCHMARK_BUILD
    from ranker.score import load_queries as load_ranker_queries
    t_tier = time.time()
    params = load_params(args.merge_params)
    tiers = {variant_config(m, params)["tiers"] for m in methods}
    if tiers != {args.pool_tiers}:
        raise SystemExit(f"--pool-tiers {args.pool_tiers} but the methods propose from {sorted(tiers)}: run them separately")
    sides = {side_spec(variant_config(m, params)) for m in methods}
    if len(sides) != 1:
        raise SystemExit(f"the methods need different ranker sides {sorted(map(str, sides))}: run them separately")
    from predict.ranker import RANKER_BLOCK, variant_ranker
    blocks = {json.dumps(variant_config(m, params).get(RANKER_BLOCK), sort_keys=True) for m in methods}
    if len(blocks) != 1:  # one ranker serves every method of a run
        raise SystemExit(f"the methods run with different rankers ({sorted(blocks)}): run them separately")
    with_prior = next(iter(sides))[1] is not None
    log = lambda msg: print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)  # noqa: E731
    queries = load_queries(tier)
    rq = load_ranker_queries(BENCHMARK_BUILD / f"tier{tier}_queries.parquet")
    for mid, specs in queries.items():  # the two loaders read the same file in the same order
        r = rq[mid]
        if len(r) != len(specs) or any(a[0] != b["adduct"] or abs(a[1] - b["precursor"]) > 1e-9 for a, b in zip(specs, r)):
            raise ValueError(f"{mid}: the two query loaders disagree")
    if getattr(args, "molecules", None):  # --molecules: only these molecules are run (the others are absent from the submissions and score 0)
        keep_ids = {ln.split("#")[0].strip() for ln in Path(args.molecules).read_text().splitlines() if ln.split("#")[0].strip()}
        queries = {m: v for m, v in queries.items() if m in keep_ids}
    checkpoint, pool_embeddings, ranker_tag = variant_ranker(variant_config(methods[0], params), args.checkpoint, args.pool_embeddings, log)
    record = {"tier": tier, "methods": methods, "pool": args.pool, "pool_tiers": args.pool_tiers, "label_suffix": suffix, "checkpoint": str(checkpoint),
              "stages_s": {}, "conditions": {}}
    if getattr(args, "molecules", None):
        record["molecules"] = {"file": args.molecules, "run": len(queries)}
    if RANKER_BLOCK in variant_config(methods[0], params):
        if ranker_tag is None:
            raise SystemExit(f"{methods[0]}'s ranker block has no tag: the benchmark keeps another ranker's query embeddings under build/rankers/<tag>/")
        record.update({"pool_embeddings": str(pool_embeddings), "ranker_tag": ranker_tag})
    t0 = time.time()
    scorer = RankerScorer(checkpoint, pool_embeddings, args.pool, "A", "cpu", log=log)
    # another ranker's query embeddings go to its own cache, never over final30's (query_embeddings_path)
    emb_of, record["query_embeddings"] = merge_query_embeddings(scorer, tier, rq, log, None if ranker_tag is None else query_embeddings_path(tier, ranker_tag))
    mols = [molecule_query(mid, rq[mid], emb_of[mid], params, log) for mid in queries]
    record["stages_s"]["ranker_load_and_queries"] = round(time.time() - t0, 1)
    t0 = time.time()
    fp_cache = Path(args.tier_b_fingerprints.format(tier=tier)) if "B" in args.pool_tiers else None
    counts = PoolCounts.read(args.pool_counts or args.pool, args.pool_tiers, log=log) if with_prior else None
    if counts is not None:
        record["pool_counts"] = {"file": args.pool_counts or args.pool, "keys": len(counts)}
    rerank = [m for m in methods if "rerank" in variant_config(m, params)]
    side_kw = {}
    if rerank:
        from predict.fragments import FragmentCache
        from predict.rerank import Reranker, molecule_context, scope_of, side_kwargs
        scopes = {(scope_of(rc)[1], "keep" in rc) for rc in (variant_config(m, params)["rerank"] for m in rerank)}
        if len(scopes) != 1:  # one side serves every method: the same kept window candidates (results/rankers/scope/README.md)
            raise SystemExit(f"the re-rank methods keep different window scopes {sorted(scopes)}: run them separately")
        side_kw = side_kwargs(variant_config(rerank[0], params)["rerank"])  # the methods' scope (rerank.keep; KEEP_RERANK without it)
    side = MergeRanker.for_variant(scorer, params, methods[0], args.pool, pool_counts=counts, fingerprint_cache=fp_cache, processes=args.processes, log=log, **side_kw)
    side.prepare(mols, pool_order=any(variant_config(m, params)["order"] == "random" for m in methods))
    record["stages_s"]["windows"] = round(time.time() - t0, 1)
    side3 = None  # a tier-C variant under class 3 (predict/merge.py step 4b): tier C keeps the twins of the hidden answers and aliases
    if "class3" in conditions and side.tier_c is not None:
        from predict.merge import TierC
        if not getattr(args, "tier_c_table", None):
            raise SystemExit("a tier-C variant's class 3 needs --tier-c-table: the benchmark's table, which holds the library-only twins (rankers/tierc/build_table.py)")
        t0 = time.time()
        tc3 = TierC(args.tier_c_table, side.tier_c.factor, frozenset(hidden_candidate_keys(tier, "class3")))
        side3 = MergeRanker.for_variant(scorer, params, methods[0], args.pool, pool_counts=counts, fingerprint_cache=fp_cache, processes=args.processes, log=log,
                                        tier_c=tc3, **side_kw)
        side3.prepare(mols)
        record["stages_s"]["windows_class3"] = round(time.time() - t0, 1)
        record["class3_side"] = {"tier_c_table": args.tier_c_table, "tier_c_rows": tc3.n, "ranker_counts": dict(side3.counts)}
    record["ranker_stages_s"] = {k: round(v, 1) for k, v in side.timing.items()}
    record["ranker_counts"] = dict(side.counts)
    sizes = np.array([side.window[m.molecule_id].size for m in mols])
    record["window_size"] = {"median": float(np.median(sizes)), "mean": round(float(sizes.mean()), 1), "p90": float(np.percentile(sizes, 90)), "empty": int((sizes == 0).sum())}
    want_library = any(variant_config(m, params)["library"] for m in methods)
    rerankers, contexts = {}, {}
    if rerank:
        record["metric_keys_seeded"] = seed_metric_keys()
        cache = FragmentCache(args.fragment_cache or FRAGMENT_CACHE, log=log)
        rerankers = {m: Reranker(params, counts, cache=cache, processes=args.processes, variant_name=m, log=log) for m in rerank}
        contexts = {m.molecule_id: molecule_context(m, rq[m.molecule_id]) for m in mols}
    ref_rows = 0
    results = []
    serving_side = side
    for condition in conditions:
        t0 = time.time()
        side = side3 if (condition == "class3" and side3 is not None) else serving_side
        index = forbidden = None
        if want_library:
            visible = library_mask(lib.molecule_key, lib.observation_key, tier, condition)
            index = lib.index(visible)
            ref_rows = int(visible.sum())
        forbidden = hidden_candidate_keys(tier, condition)
        rngs = {m: random_generators(params, m) for m in methods if variant_config(m, params)["order"] == "random"}
        subs = {m: {} for m in methods}
        promoted = 0
        hits_of = {}
        for mid, specs in queries.items():
            hits = library_hits(specs, lib, index, params["library_ppm"], forbidden, keep=scorer.smiles_of) if want_library else None
            hits_of[mid] = hits
            promoted += bool(hits) and max(h.mean for h in hits.values()) >= params["cutoff"]
            for m in methods:
                if m in rerankers:
                    continue
                keys = side.keys(m, mid, hits, forbidden, rngs.get(m))
                subs[m][mid] = guesses(keys, {k: side.smiles_of(k) for k in keys})
        for m, rr in rerankers.items():  # S4's first 100 per molecule, the fragment check, the trees' order
            rows_of = scorer_context = None
            if rr.extras:  # the extra scorers (predict/scorers): the raw query rows and the condition's visible library
                from predict.scorers import Context
                rows_of = raw_query_rows(tier)
                scorer_context = Context("serve", library=lib, index=index, visible=visible if want_library else None, smiles_of=side.smiles_of,
                                         processes=args.processes, log=log, key=(tier, condition))
            lists = rr.lists(side, contexts, hits_of, forbidden, rows_of=rows_of, scorer_context=scorer_context)
            for mid in queries:
                subs[m][mid] = guesses(lists[mid], {k: side.smiles_of(k) for k in lists[mid]})
        t_lists = round(time.time() - t0, 1)
        record["conditions"][condition] = {"visible_library_rows": ref_rows if want_library else None, "molecules_with_promoted_hit": int(promoted) if want_library else None,
                                           "lists_s": t_lists, "scoring_s": {}}
        for m in methods:
            t1 = time.time()
            path = (Path(args.out_dir) if getattr(args, "out_dir", None) else BUILD) / "submissions" / f"{m}{suffix}_t{tier}_{condition}.csv"
            write_submission(subs[m], path)
            s, _ = score_file(tier, condition, path, m + suffix, args.processes)
            record["conditions"][condition]["scoring_s"][m] = round(time.time() - t1, 1)
            results.append(s)
            print(one_line(s), f"({time.time() - t0:.0f}s)", flush=True)
    record["stages_s"]["tier_total"] = round(time.time() - t_tier, 1)
    record["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    if rerankers:
        record["rerank_s"] = {m: {k: round(v, 1) for k, v in rr.timing.items()} for m, rr in rerankers.items()}
        record["fragments"] = {"computed": cache.timing["computed"], "seconds": round(cache.timing["seconds"], 1), "cached": len(cache.masses)}
    runs_file = RERANK_RUNS if rerankers else PRIOR_RUNS if counts is not None else MERGE_RUNS
    if set(rerankers) - {"merge_rerank"}:  # the extra-scorer variants (rankers/README.md) keep their own record, never S5's
        runs_file = ROOT / "results" / "rankers" / f"runs_{'_'.join(sorted(rerankers))}.json"
    if getattr(args, "results_dir", None):  # --results-dir: the run's record beside its score files
        runs_file = Path(args.results_dir) / runs_file.name
    runs = json.loads(runs_file.read_text()) if runs_file.exists() else {}
    runs[f"t{tier}{suffix}"] = record
    runs_file.parent.mkdir(parents=True, exist_ok=True)
    runs_file.write_text(json.dumps(runs, indent=1) + "\n")
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tiers", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS)
    ap.add_argument("--methods", nargs="+", default=ANCHORS, choices=METHODS)
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--pool", default=str(POOL), help="candidate pool parquet (default: the benchmark's COCONUT + library pool)")
    ap.add_argument("--pool-tiers", default=None, help="pool tiers to use when the pool has a tier column, e.g. A or AB")
    ap.add_argument("--label-suffix", default="", help="appended to the method labels and file names, e.g. @poolA")
    ap.add_argument("--check", action="store_true", help="agreement of the sparse cosine with the exact one, then exit")
    ap.add_argument("--checkpoint", default=str(CHECKPOINT), help="merge methods: the ranker checkpoint")
    ap.add_argument("--pool-embeddings", default=str(POOL_EMBEDDINGS), help="merge methods: the stem of the precomputed tier-A embeddings")
    ap.add_argument("--merge-params", default=None, help="merge methods: the parameters file (default predict/merge_params.json)")
    ap.add_argument("--tier-b-fingerprints", default=TIER_B_FINGERPRINTS, help="merge methods: the tier-B fingerprint cache per tier ({tier} is replaced)")
    ap.add_argument("--pool-counts", default=None, help="merge_prior: the pool's PubMed and patent counts (default: --pool's own columns)")
    ap.add_argument("--fragment-cache", default=None, help="merge_rerank*: the fragment-mass cache directory (default build/merge/fragments)")
    ap.add_argument("--key-cache", default=None, help="the scorer's metric-key cache file read and written by the scoring (default build/benchmark/key_cache.parquet)")
    ap.add_argument("--molecules", default=None, help="merge methods: run only these molecules (a file of ids; the others score 0)")
    ap.add_argument("--out-dir", default=None, help="merge methods: write the submissions to <out-dir>/submissions/ instead of build/benchmark/submissions/")
    ap.add_argument("--results-dir", default=None, help="write the score files and the run record here instead of results/benchmark/ and results/merge|rankers/")
    ap.add_argument("--tier-c-table", default=None, help="a tier-C variant's class 3: the benchmark's tier-C table with the library-only twins "
                                                        "(build/rankers/tierc/tierc_benchmark.parquet; results/rankers/tierc/README.md)")
    args = ap.parse_args()
    if args.key_cache:  # a run's own key cache (benchmark.scorer.keys_and_compositions reads KEY_CACHE at call time)
        import benchmark.scorer as BS
        BS.KEY_CACHE = Path(args.key_cache)
    if args.results_dir:  # benchmark.run.score_file writes under its module's RESULTS
        import benchmark.run as BR
        BR.RESULTS = Path(args.results_dir)
    t0 = time.time()
    anchors = [m for m in args.methods if m not in MERGE_METHODS]
    merges = [m for m in args.methods if m in MERGE_METHODS]
    lib = Library(COMBINED)
    print(f"library {lib.n:,} rows ({lib.X.nnz:,} peaks), loaded in {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    if args.check:
        for tier in args.tiers:
            print(json.dumps(check_agreement(lib, tier), indent=1))
        return
    pool = None
    if anchors:
        pool = Pool.read(args.pool, args.pool_tiers)
        print(f"pool {args.pool} tiers {args.pool_tiers or 'all'}: {len(pool.keys):,} molecules", file=sys.stderr, flush=True)
    for tier in args.tiers:
        if anchors:
            run_tier(tier, args.conditions, anchors, lib, pool, args.processes, args.label_suffix)
        if merges:
            run_merge_tier(tier, args.conditions, merges, lib, args, args.label_suffix)


if __name__ == "__main__":
    main()
