"""The check that the benchmark's tier-C table leaves classes 1 and 2 unchanged (results/rankers/tierc/README.md, "The
checks"): with nothing hidden, every library-only twin of the benchmark's table drops, so the table serves exactly the
serving table's rows; then, on a sample of dev molecules (every one whose 5 ppm window holds a twin's mass, and as many
others drawn with seed 0), merge_rerank's side with each table (P's scope: keep 350, the fill below 350) gives the same
main and fill windows (keys, scores, tiers, detail) and the same S4 order to 300. Writes results/rankers/tierc/check_twins.json.

  .venv/bin/python -I rankers/tierc/check_twins.py [--others 40]
"""
from __future__ import annotations

import os
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.tierc import BENCHMARK, DEV_IDS, RESULTS, SERVING, TAG, TOP  # noqa: E402


def same_window(a, b) -> bool:
    if a is None or b is None:
        return a is b
    if list(a.keys) != list(b.keys) or list(a.tiers) != list(b.tiers) or a.size != b.size or not np.array_equal(a.scores, b.scores):
        return False
    return set(a.detail) == set(b.detail) and all(np.array_equal(np.asarray(a.detail[k]), np.asarray(b.detail[k]), equal_nan=True) for k in a.detail)


def main() -> None:
    from benchmark.baselines import TIER_B_FINGERPRINTS, merge_query_embeddings
    from predict import CHECKPOINT, POOL, POOL_EMBEDDINGS
    from predict.merge import MergeRanker, PoolCounts, TierC, load_params, molecule_query, with_tier_c
    from predict.ranker import RankerScorer
    from predict.rerank import VARIANT, top_keys
    from rankers import scope as SC
    from rankers.common import git_commit, log, read_ids
    from ranker import BENCHMARK_BUILD
    from ranker.score import load_queries as load_ranker_queries
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--others", type=int, default=40)
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    a = ap.parse_args()
    t0 = time.time()
    SC.use_tag(TAG)  # the fingerprints the caches lack go to build/rankers/tierc/fingerprints/ (rankers.scope.ScopeFingerprints)
    serving, bench = TierC(SERVING), TierC(BENCHMARK)
    doc = {"exact": {"serving_rows": serving.n, "benchmark_rows_nothing_hidden": bench.n, "benchmark_twins_left_out": bench.duplicates_left_out,
                     "same_keys": bool(np.array_equal(serving.keys, bench.keys)), "same_masses": bool(np.array_equal(serving.mass, bench.mass)),
                     "same_smiles": bool(np.array_equal(serving.smiles, bench.smiles))}}
    params = with_tier_c(load_params(), VARIANT, {"table": str(BENCHMARK), "factor": 1.0})
    rq = load_ranker_queries(BENCHMARK_BUILD / "tier1_queries.parquet")
    dev = sorted(read_ids(DEV_IDS))
    scorer = SC.ScopeFingerprints(RankerScorer(CHECKPOINT, POOL_EMBEDDINGS, POOL, "A", "cpu", log=log))
    emb_of, _ = merge_query_embeddings(scorer, 1, rq, log)
    mols = {m: molecule_query(m, rq[m], emb_of[m], params, log) for m in dev}
    tw = pq.read_table(BENCHMARK, columns=["exact_mass", "pool_key"]).to_pandas()
    twin_mass = np.sort(tw.loc[tw["pool_key"].notna(), "exact_mass"].to_numpy())
    near = [m for m in dev if np.searchsorted(twin_mass, mols[m].mass * (1 + 5e-6)) > np.searchsorted(twin_mass, mols[m].mass * (1 - 5e-6))]
    rest = sorted(set(dev) - set(near))
    others = sorted(np.random.default_rng(0).choice(rest, min(a.others, len(rest)), replace=False).tolist())
    sample = sorted(near + others)
    log(f"sample: {len(near)} dev molecules with a twin within 5 ppm, {len(others)} others")
    counts = PoolCounts.read(POOL, "AB", log=log)
    keep = SC.keep_for(TOP)
    out = {}
    for name, tc in (("serving", serving), ("benchmark", bench)):
        s = MergeRanker.for_variant(scorer, params, VARIANT, POOL, pool_counts=counts, fingerprint_cache=Path(TIER_B_FINGERPRINTS.format(tier=1)),
                                    processes=a.processes, log=log, keep=keep, detail=True, fill_below=keep, tier_c=tc)
        s.prepare([mols[m] for m in sample])
        out[name] = s
    s1, s2 = out["serving"], out["benchmark"]
    diff_main = [m for m in sample if not same_window(s1.window[m], s2.window[m])]
    diff_fill = [m for m in sample if not same_window(s1.fill.get(m), s2.fill.get(m))]
    diff_s4 = [m for m in sample if top_keys(s1, m, None, top=TOP) != top_keys(s2, m, None, top=TOP)]
    with_c = sum(any(str(k).startswith("tc:") for k in s1.window[m].keys) for m in sample)
    doc["sample"] = {"molecules": len(sample), "with_a_twin_within_5_ppm": len(near), "others_seed0": len(others), "with_tier_c_in_the_kept_window": int(with_c),
                     "main_windows_differing": len(diff_main), "fill_windows_differing": len(diff_fill), "s4_orders_to_300_differing": len(diff_s4),
                     "examples": (diff_main + diff_fill + diff_s4)[:5], "ids": sample}
    doc["pass"] = bool(all(doc["exact"][k] for k in ("same_keys", "same_masses", "same_smiles")) and not (diff_main or diff_fill or diff_s4))
    doc["git_commit"] = git_commit()
    doc["seconds"] = round(time.time() - t0, 1)
    (RESULTS / "check_twins.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({k: v for k, v in doc.items() if k != "sample"} | {"sample": {k: v for k, v in doc["sample"].items() if k != "ids"}}, indent=1))
    sys.exit(0 if doc["pass"] else 1)


if __name__ == "__main__":
    main()
