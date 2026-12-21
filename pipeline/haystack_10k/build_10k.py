"""Build the K = 10,000 exact-formula haystack on CPU and run full integrity audit.

Preserves the exact 100 hard Class 3B queries and every realistic non-truth decoy from
`INPUTS / "w16_haystack_recog" / "haystack_pool.parquet"` (`tier="base_1k"`, `decoy_rank_order < 1000`),
then extends each query to `K_target = 10,000` (`tier="ext_10k"`) strictly from blind non-truth seeds
(NEVER truth!) using:
  - C++20/OpenMP `pipeline.tier1_fast.mutator.mutate_seeds` in iterative breadth-first rounds
  - Exact-formula `pipeline.glacier_search.operators.crossover_exact_formula` on blind elites
  - Strict deduplication by `competition_key` (`fast_chem.batch_competition_keys`), strictly
    excluding `truth_key`, `index.arrow` in-DB keys, and `identity.load_protected()` keys.

Usage:
    nice -n 10 .venv/bin/python -I pipeline/haystack_10k/build_10k.py
"""
from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline import fast_chem  # noqa: E402
from pipeline.glacier_search import operators as GS_OP  # noqa: E402
from pipeline.haystack_10k import (  # noqa: E402
    BASE_POOL_PATH,
    BASE_QUERIES_PATH,
    BUILD_SEED,
    CALIB_SEED,
    K_TARGET_DEFAULT,
    MAX_CPU_WORKERS,
    RESULTS,
    WORK,
    ReadGuard,
)
from pipeline.haystack_recog import common as C  # noqa: E402
from pipeline.tier1_fast import mutator as T1_MUT  # noqa: E402


def select_calib_25(queries: pd.DataFrame, *, non_empty_qids: set[int], seed: int = CALIB_SEED) -> set[int]:
    """Select the stratified 25-query unfiltered calibration slice:
      - All 15 Enveda queries (`D_enveda`)
      - 5 from `A_t_lt_0.45`
      - 5 from `0.45-0.72` (`B_0.45_0.60` U `C_0.60_0.72`), restricted to queries with realistic decoys.
    Deterministic for a fixed `seed`."""
    rng = np.random.default_rng(seed)
    q_ok = queries[queries["query_id"].isin(non_empty_qids)].sort_values("query_id")

    enveda = q_ok[q_ok["stratum"] == "D_enveda"]["query_id"].astype(int).tolist()
    a_pool = q_ok[q_ok["stratum"] == "A_t_lt_0.45"]["query_id"].astype(int).tolist()
    bc_pool = q_ok[q_ok["stratum"].isin(["B_0.45_0.60", "C_0.60_0.72"])]["query_id"].astype(int).tolist()

    n_a = min(5, len(a_pool))
    n_bc = min(5, len(bc_pool))
    pick_a = sorted(int(x) for x in rng.choice(a_pool, size=n_a, replace=False)) if n_a else []
    pick_bc = sorted(int(x) for x in rng.choice(bc_pool, size=n_bc, replace=False)) if n_bc else []
    return set(enveda) | set(pick_a) | set(pick_bc)


def expand_query_decoys_10k(
    *,
    query_id: int,
    truth_formula: str,
    truth_key: str,
    truth_smiles_canon: str,
    base_decoys: list[tuple[str, str, str]],
    banned_keys: set[str],
    k_target: int = K_TARGET_DEFAULT,
    max_rounds: int = 5,
    n_threads: int = MAX_CPU_WORKERS,
    seed: int = BUILD_SEED,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Expand a single query's blind realistic decoys from `base_1k` up to `k_target = 10,000`.

    `base_decoys` is a list of `(key, smiles, source)` tuples strictly from `base_1k` non-truth decoys.
    Truth is NEVER used as a seed!
    """
    rng = np.random.default_rng(seed + int(query_id) * 1009)
    accepted: list[dict[str, Any]] = []
    seen_keys: set[str] = {str(truth_key)}
    seen_smis: set[str] = {str(truth_smiles_canon)}

    # 1. Preserve exact nested base_1k realistic decoys first
    for rank_idx, (k, s, src) in enumerate(base_decoys):
        ks, ss = str(k), str(s)
        if ks in seen_keys or ks in banned_keys or ss in seen_smis:
            continue
        seen_keys.add(ks)
        seen_smis.add(ss)
        accepted.append(
            {
                "key": ks,
                "smiles": ss,
                "source": str(src),
                "tier": "base_1k",
                "decoy_rank_order": int(rank_idx),
            }
        )

    n_base = len(accepted)
    stats: dict[str, Any] = {
        "query_id": int(query_id),
        "n_base_1k": n_base,
        "rounds_run": 0,
        "ext_mutator": 0,
        "ext_crossover": 0,
    }

    if n_base == 0 or n_base >= k_target:
        stats["n_final"] = len(accepted)
        return accepted[:k_target], stats

    # 2. Iterative BFS expansion strictly from blind non-truth decoys (NEVER truth!)
    expanded_smis: set[str] = set()
    frontier_pool: list[str] = [r["smiles"] for r in accepted]
    next_rank = n_base

    for rd in range(1, max_rounds + 1):
        need = k_target - len(accepted)
        if need <= 0:
            break
        unexpanded = [s for s in frontier_pool if s not in expanded_smis]
        if not unexpanded:
            break

        stats["rounds_run"] = rd
        # Choose a diverse frontier slice for this round
        frontier_cap = 260 if rd == 1 else (360 if rd == 2 else 500)
        if len(unexpanded) > frontier_cap:
            pick_idx = rng.choice(len(unexpanded), size=frontier_cap, replace=False)
            frontier = [unexpanded[int(i)] for i in sorted(pick_idx)]
        else:
            frontier = list(unexpanded)
        expanded_smis.update(frontier)

        # 2a. C++20/OpenMP unary exact-formula mutations
        max_per_seed = 120 if need < 4000 else 180
        mut_res = T1_MUT.mutate_seeds(
            frontier,
            max_products_per_seed=max_per_seed,
            max_group=12,
            max_ring=7,
            carbonyl_reach=2,
            dedup_across_seeds=True,
            sort_output=True,
            n_threads=n_threads,
        )
        raw_cands: list[tuple[str, str]] = []
        local_seen: set[str] = set()
        for smi in mut_res["smiles"]:
            if not smi or smi in seen_smis or smi in local_seen:
                continue
            if "." in smi or any(tok in smi for tok in C.STEREO_TOKENS):
                continue
            local_seen.add(smi)
            raw_cands.append((smi, "ext_mutator"))

        # 2b. Exact-formula genetic BRICS crossover on blind seeds (adds structural jump diversity)
        if len(frontier) >= 2 and (len(raw_cands) < need * 1.5 or rd <= 2):
            xo_seeds = frontier[: min(30, len(frontier))]
            try:
                xo_prods = GS_OP.crossover_exact_formula(
                    xo_seeds,
                    truth_formula,
                    max_products=500,
                )
            except Exception:
                xo_prods = []
            for smi, _op in xo_prods:
                if not smi or smi in seen_smis or smi in local_seen:
                    continue
                if "." in smi or any(tok in smi for tok in C.STEREO_TOKENS):
                    continue
                local_seen.add(smi)
                raw_cands.append((smi, "ext_crossover"))

        if not raw_cands:
            continue

        # Shuffle deterministically so truncation to k_target samples across seeds/moves evenly
        order = rng.permutation(len(raw_cands))
        # Evaluate in tight batches (~5% buffer) to avoid computing extra competition_keys
        batch_sz = max(500, min(len(order), int(need * 1.05) + 100))
        new_frontier: list[str] = []
        for s0 in range(0, len(order), batch_sz):
            if len(accepted) >= k_target:
                break
            sub_idx = order[s0 : s0 + batch_sz]
            sub_smis = [raw_cands[int(i)][0] for i in sub_idx]
            sub_srcs = [raw_cands[int(i)][1] for i in sub_idx]
            ckeys = (
                fast_chem.batch_competition_keys(sub_smis, n_threads=n_threads)
                if fast_chem.native_available()
                else C.batch_competition_keys(sub_smis, n_threads=min(n_threads, C.MAX_CPU_WORKERS))
            )
            for smi, src, ck in zip(sub_smis, sub_srcs, ckeys):
                if len(accepted) >= k_target:
                    break
                if not ck or ck in seen_keys or ck in banned_keys or smi in seen_smis:
                    continue
                seen_keys.add(ck)
                seen_smis.add(smi)
                accepted.append(
                    {
                        "key": str(ck),
                        "smiles": str(smi),
                        "source": src,
                        "tier": "ext_10k",
                        "decoy_rank_order": int(next_rank),
                    }
                )
                next_rank += 1
                stats[src] = stats.get(src, 0) + 1
                new_frontier.append(smi)

        frontier_pool.extend(new_frontier)

    stats["n_final"] = len(accepted)
    return accepted, stats


def _verify_formulas_chunk(args: tuple[list[str], list[str]]) -> tuple[int, int, int]:
    """Verify exact formula, stereo-free, single-component SMILES on a chunk (for audit)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    smis, expected = args
    bad_formula = 0
    bad_stereo = 0
    bad_multicomp = 0
    for s, want in zip(smis, expected):
        if "." in s:
            bad_multicomp += 1
        if any(tok in s for tok in C.STEREO_TOKENS):
            bad_stereo += 1
        m = Chem.MolFromSmiles(s)
        if m is None or rdMolDescriptors.CalcMolFormula(m) != want:
            bad_formula += 1
    return bad_formula, bad_stereo, bad_multicomp


def audit_pool_10k(
    pool_10k: pd.DataFrame,
    queries_10k: pd.DataFrame,
    base_pool: pd.DataFrame,
    *,
    index_db_keys: set[str],
    protected_keys: set[str],
    k_target: int = K_TARGET_DEFAULT,
    n_workers: int = MAX_CPU_WORKERS,
) -> dict[str, Any]:
    """Run full automated integrity audit on `haystack_10k_pool.parquet`. Raises on any violation."""
    from concurrent.futures import ProcessPoolExecutor

    t0 = time.time()
    n_queries = int(queries_10k["query_id"].nunique())
    truth_rows = pool_10k[pool_10k["is_truth"].astype(bool)]
    decoy_rows = pool_10k[~pool_10k["is_truth"].astype(bool)]

    # 1. Exact truth rows & 0 truth leaks in decoys
    truth_key_by_q = dict(zip(queries_10k["query_id"].astype(int), queries_10k["truth_key"].astype(str)))
    truth_smi_by_q = dict(zip(queries_10k["query_id"].astype(int), queries_10k["truth_smiles_canon"].astype(str)))
    truth_key_leaks = int(
        sum(
            1
            for qid, k in zip(decoy_rows["query_id"].astype(int), decoy_rows["key"].astype(str))
            if k == truth_key_by_q[qid]
        )
    )
    truth_smi_leaks = int(
        sum(
            1
            for qid, s in zip(decoy_rows["query_id"].astype(int), decoy_rows["smiles"].astype(str))
            if s == truth_smi_by_q[qid]
        )
    )

    # 2. Duplicate (query_id, key) pairs
    dup_qk = int(pool_10k.duplicated(["query_id", "key"], keep=False).sum())

    # 3. In-DB and protected key leaks in decoys
    dec_keys = decoy_rows["key"].astype(str)
    in_db_leaks = int(dec_keys.isin(index_db_keys).sum())
    protected_leaks = int(dec_keys.isin(protected_keys).sum())

    # 4. Formula, stereo, and multi-component checks across EVERY row (parallel RDKit)
    smis_all = pool_10k["smiles"].astype(str).tolist()
    forms_all = pool_10k["truth_formula"].astype(str).tolist()
    nw = max(1, min(int(n_workers), MAX_CPU_WORKERS))
    chunk_sz = max(1, (len(smis_all) + nw - 1) // nw)
    chunks = [(smis_all[i : i + chunk_sz], forms_all[i : i + chunk_sz]) for i in range(0, len(smis_all), chunk_sz)]
    if nw == 1 or len(chunks) == 1:
        res_list = [_verify_formulas_chunk(ch) for ch in chunks]
    else:
        with ProcessPoolExecutor(max_workers=nw) as ex:
            res_list = list(ex.map(_verify_formulas_chunk, chunks))
    formula_mismatches = sum(r[0] for r in res_list)
    stereo_violations = sum(r[1] for r in res_list)
    multicomp_violations = sum(r[2] for r in res_list)

    # 5. Exact nested base_1k superset check
    base_real = base_pool[(~base_pool["is_truth"].astype(bool)) & (~base_pool["is_adversarial_regio"].astype(bool))]
    base_pairs = set(zip(base_real["query_id"].astype(int), base_real["key"].astype(str)))
    got_base = decoy_rows[decoy_rows["tier"] == "base_1k"]
    got_base_pairs = set(zip(got_base["query_id"].astype(int), got_base["key"].astype(str)))
    missing_base_1k = len(base_pairs - got_base_pairs)
    extra_base_1k = len(got_base_pairs - base_pairs)

    # 6. Per-query K statistics
    counts_by_q = decoy_rows.groupby("query_id").size().to_dict()
    k_per_q = [int(counts_by_q.get(int(qid), 0)) for qid in sorted(queries_10k["query_id"].astype(int))]
    k_nonempty = [k for k in k_per_q if k > 0]

    checks = {
        "truth_rows_exact": int(len(truth_rows)),
        "truth_key_leaks_in_decoys": truth_key_leaks,
        "truth_smiles_leaks_in_decoys": truth_smi_leaks,
        "duplicate_query_key_rows": dup_qk,
        "formula_mismatch_rows": int(formula_mismatches),
        "stereo_token_rows": int(stereo_violations),
        "multicomp_smiles_rows": int(multicomp_violations),
        "index_db_key_leaks": in_db_leaks,
        "protected_key_leaks": protected_leaks,
        "missing_base_1k_pairs": int(missing_base_1k),
        "extra_base_1k_pairs": int(extra_base_1k),
    }

    zero_required = (
        "truth_key_leaks_in_decoys",
        "truth_smiles_leaks_in_decoys",
        "duplicate_query_key_rows",
        "formula_mismatch_rows",
        "stereo_token_rows",
        "multicomp_smiles_rows",
        "index_db_key_leaks",
        "protected_key_leaks",
        "missing_base_1k_pairs",
        "extra_base_1k_pairs",
    )
    bad = {k: checks[k] for k in zero_required if checks[k] != 0}
    if checks["truth_rows_exact"] != n_queries:
        bad["truth_rows_exact"] = checks["truth_rows_exact"]

    # Per-stratum counts
    by_stratum: dict[str, dict[str, Any]] = {}
    for st, g in queries_10k.groupby("stratum", sort=True):
        ks = [int(counts_by_q.get(int(q), 0)) for q in g["query_id"].astype(int)]
        by_stratum[str(st)] = {
            "n_queries": len(ks),
            "n_nonempty": sum(1 for x in ks if x > 0),
            "n_reaching_k_target": sum(1 for x in ks if x >= k_target),
            "min_k": int(min(ks)) if ks else 0,
            "median_k": float(np.median(ks)) if ks else 0.0,
            "max_k": int(max(ks)) if ks else 0,
        }

    calib_qids = sorted(queries_10k.loc[queries_10k["full_10k_eval"].astype(bool), "query_id"].astype(int).tolist())
    calib_by_stratum = (
        queries_10k.loc[queries_10k["full_10k_eval"].astype(bool), "stratum"].value_counts().sort_index().to_dict()
    )

    audit = {
        "schema": "w16_haystack_10k_audit/v1",
        "n_queries": n_queries,
        "n_queries_nonempty": len(k_nonempty),
        "total_rows": int(len(pool_10k)),
        "k_target": int(k_target),
        "tier_counts": {str(k): int(v) for k, v in pool_10k["tier"].value_counts().items()},
        "source_counts": {str(k): int(v) for k, v in pool_10k["source"].value_counts().items()},
        "decoys_per_query_all": {
            "min": int(min(k_per_q)) if k_per_q else 0,
            "median": float(np.median(k_per_q)) if k_per_q else 0.0,
            "mean": round(float(np.mean(k_per_q)), 2) if k_per_q else 0.0,
            "max": int(max(k_per_q)) if k_per_q else 0,
            "n_reaching_k_target": sum(1 for x in k_per_q if x >= k_target),
            "n_reaching_5000": sum(1 for x in k_per_q if x >= 5000),
            "n_reaching_2000": sum(1 for x in k_per_q if x >= 2000),
            "n_reaching_1000": sum(1 for x in k_per_q if x >= 1000),
            "qids_below_k_target": [
                {"query_id": int(qid), "k": int(counts_by_q.get(int(qid), 0))}
                for qid in sorted(queries_10k["query_id"].astype(int))
                if int(counts_by_q.get(int(qid), 0)) < k_target
            ],
        },
        "decoys_per_query_nonempty": {
            "min": int(min(k_nonempty)) if k_nonempty else 0,
            "median": float(np.median(k_nonempty)) if k_nonempty else 0.0,
            "mean": round(float(np.mean(k_nonempty)), 2) if k_nonempty else 0.0,
            "max": int(max(k_nonempty)) if k_nonempty else 0,
        },
        "by_stratum": by_stratum,
        "calib_25": {
            "n_queries": len(calib_qids),
            "seed": CALIB_SEED,
            "by_stratum": {str(k): int(v) for k, v in calib_by_stratum.items()},
            "query_ids": calib_qids,
            "total_rows": int(pool_10k[pool_10k["query_id"].isin(calib_qids)].shape[0]),
        },
        "sanity_checks": checks,
        "passed": len(bad) == 0,
        "violations": bad,
        "audit_seconds": round(time.time() - t0, 1),
    }
    if bad:
        raise AssertionError(f"Haystack 10k integrity audit FAILED: {bad}")
    return audit


def build_all(a: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    n_threads = max(1, min(int(a.processes), 8))
    for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[_k] = "1"
    WORK.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    guard_path = RESULTS / f"build_10k{a.tag}_read_guard.json"
    with ReadGuard(guard_path) as _guard:
        queries = pd.read_parquet(a.base_queries).sort_values("query_id").reset_index(drop=True)
        base_pool = pd.read_parquet(a.base_pool)
        if a.limit > 0:
            keep_qids = sorted(queries["query_id"].unique())[: a.limit]
            queries = queries[queries["query_id"].isin(keep_qids)].reset_index(drop=True)
            base_pool = base_pool[base_pool["query_id"].isin(keep_qids)].reset_index(drop=True)

        C.log(
            f"Loaded {len(queries)} queries and {len(base_pool):,} base pool rows "
            f"(fast_chem native={fast_chem.native_available()}, threads={n_threads})"
        )

        # Load banned keys: index.arrow (filtered to our formula_keys) + identity.load_protected()
        fks = sorted(set(queries["formula_key"].astype(int).tolist()))
        index_db_keys = C.load_index_db_keys(fks)
        protected_keys = C.load_protected_keys()
        banned_keys = index_db_keys | protected_keys
        C.log(f"Loaded banned keys: {len(index_db_keys):,} index.arrow + {len(protected_keys):,} protected")

        # Group base realistic non-truth decoys by query_id
        base_real = base_pool[(~base_pool["is_truth"].astype(bool)) & (~base_pool["is_adversarial_regio"].astype(bool))]
        base_by_q: dict[int, list[tuple[str, str, str]]] = {}
        for qid, g in base_real.groupby("query_id", sort=False):
            base_by_q[int(qid)] = list(
                zip(g["key"].astype(str).tolist(), g["smiles"].astype(str).tolist(), g["source"].astype(str).tolist())
            )

        rows_all: list[dict[str, Any]] = []
        per_q_stats: list[dict[str, Any]] = []
        for idx, q in enumerate(queries.itertuples(index=False), 1):
            tq = time.time()
            qid = int(q.query_id)
            # Truth row (identical canonicalization)
            rows_all.append(
                {
                    "query_id": qid,
                    "dataset": str(q.dataset),
                    "molecule_id": str(q.molecule_id),
                    "stratum": str(q.stratum),
                    "fold": int(q.fold),
                    "cluster_id": str(q.cluster_id),
                    "truth_formula": str(q.truth_formula),
                    "formula_key": int(q.formula_key),
                    "key": str(q.truth_key),
                    "smiles": str(q.truth_smiles_canon),
                    "source": "truth",
                    "tier": "truth",
                    "decoy_rank_order": -1,
                    "is_truth": True,
                    "is_adversarial_regio": False,
                }
            )
            decs, st = expand_query_decoys_10k(
                query_id=qid,
                truth_formula=str(q.truth_formula),
                truth_key=str(q.truth_key),
                truth_smiles_canon=str(q.truth_smiles_canon),
                base_decoys=base_by_q.get(qid, []),
                banned_keys=banned_keys,
                k_target=a.k_target,
                max_rounds=a.max_rounds,
                n_threads=n_threads,
                seed=a.seed,
            )
            per_q_stats.append(st)
            for d in decs:
                rows_all.append(
                    {
                        "query_id": qid,
                        "dataset": str(q.dataset),
                        "molecule_id": str(q.molecule_id),
                        "stratum": str(q.stratum),
                        "fold": int(q.fold),
                        "cluster_id": str(q.cluster_id),
                        "truth_formula": str(q.truth_formula),
                        "formula_key": int(q.formula_key),
                        "key": d["key"],
                        "smiles": d["smiles"],
                        "source": d["source"],
                        "tier": d["tier"],
                        "decoy_rank_order": d["decoy_rank_order"],
                        "is_truth": False,
                        "is_adversarial_regio": False,
                    }
                )
            dt_q = time.time() - tq
            if idx % 5 == 0 or idx == len(queries) or dt_q >= 10.0:
                elapsed = time.time() - t0
                C.log(
                    f"  [{idx:3d}/{len(queries)}] qid={qid} ({q.truth_formula}): "
                    f"{st['n_base_1k']} -> {st['n_final']} decoys in {st['rounds_run']} rounds "
                    f"({dt_q:.1f}s; total rows={len(rows_all):,}, {elapsed:.1f}s)"
                )

        pool_10k = pd.DataFrame(rows_all)
        non_empty_qids = {int(s["query_id"]) for s in per_q_stats if s["n_final"] > 0}
        calib_qids = select_calib_25(queries, non_empty_qids=non_empty_qids, seed=CALIB_SEED)
        queries_10k = queries.copy()
        queries_10k["full_10k_eval"] = queries_10k["query_id"].astype(int).isin(calib_qids)
        pool_10k["full_10k_eval"] = pool_10k["query_id"].astype(int).isin(calib_qids)

        C.log(f"Running full integrity audit on {len(pool_10k):,} rows...")
        audit = audit_pool_10k(
            pool_10k,
            queries_10k,
            base_pool,
            index_db_keys=index_db_keys,
            protected_keys=protected_keys,
            k_target=a.k_target,
            n_workers=n_threads,
        )
        audit["build_seconds"] = round(time.time() - t0, 1)
        audit["max_rounds"] = int(a.max_rounds)
        audit["seed"] = int(a.seed)
        audit["fast_chem_native"] = bool(fast_chem.native_available())
        audit["read_guard_receipt"] = str(guard_path.relative_to(ROOT))

        q_out = Path(a.out_queries)
        p_out = Path(a.out_pool)
        q_out.parent.mkdir(parents=True, exist_ok=True)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        queries_10k.to_parquet(q_out, index=False)
        pool_10k.to_parquet(p_out, index=False)
        audit_path = RESULTS / f"haystack_10k_audit{a.tag}.json"
        C.dump_json(audit_path, audit)

    C.log(
        f"DONE: {len(pool_10k):,} rows across {len(queries_10k)} queries "
        f"({audit['decoys_per_query_all']['n_reaching_k_target']}/{len(queries_10k)} reached K={a.k_target:,}, "
        f"0 violations, {audit['build_seconds']}s) -> {audit_path}"
    )
    return audit


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-queries", type=Path, default=BASE_QUERIES_PATH)
    ap.add_argument("--base-pool", type=Path, default=BASE_POOL_PATH)
    ap.add_argument("--out-queries", type=Path, default=WORK / "queries_10k.parquet")
    ap.add_argument("--out-pool", type=Path, default=WORK / "haystack_10k_pool.parquet")
    ap.add_argument("--k-target", type=int, default=K_TARGET_DEFAULT)
    ap.add_argument("--max-rounds", type=int, default=5)
    ap.add_argument("--processes", type=int, default=MAX_CPU_WORKERS)
    ap.add_argument("--seed", type=int, default=BUILD_SEED)
    ap.add_argument("--limit", type=int, default=0, help="first N queries only (for testing)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    if a.processes > 8:
        raise SystemExit("processes capped at 8 (within 9-core CPU budget)")
    build_all(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
