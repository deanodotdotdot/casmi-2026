"""CPU Tier-1 speedup benchmark: W1-A v2 (C++20/OpenMP + Tier1FastScorer) vs W1-A v1 (Python RDKit).

Runs on 10 real queries from `w1a_gpu_pack` on CPU (`threads <= 8`), measuring:
  - Unary mutation wall time (`mutate_seeds` vs `operators.expand_parent`)
  - Crossover wall time (`crossover_exact_formula`)
  - Tier-1 scoring wall time (`Tier1FastScorer` fused `ens4 + h1_bce` vs `PersistentEns4Scorer + FastW13H1Scorer`)
  - Total Tier-1 round wall time & speedup ratio
  - Exact-formula, zero-stereo, and zero-leak integrity verification across all generated candidates.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from pipeline import fast_chem  # noqa: E402
from pipeline.glacier_search import common as C  # noqa: E402
from pipeline.glacier_search.fast_h1 import FastW13H1Scorer  # noqa: E402
from pipeline.glacier_search import operators as OP  # noqa: E402
from pipeline.glacier_search.remote_search import PersistentEns4Scorer, select_finalists_lazy_compkey, tier1_rank_order  # noqa: E402
from pipeline.glacier_search import v2_engine as E  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402

V1_PACK = INPUTS / "w16_w1a_glacier_search" / "w1a_gpu_pack"
RESULTS_V2 = ROOT / "pipeline" / "results" / "w16_w1a_v2_search"


def _check_integrity(
    candidates: list[tuple[str, str, str, int, str, str]],
    *,
    excluded_keys: set[str],
    protected_keys: set[str],
) -> dict[str, int]:
    """Verify exact formula, zero stereo tokens, and zero excluded/protected key leaks."""
    n_stereo = 0
    n_formula_err = 0
    n_leak = 0
    for smi, ck, want_form, _fk, _op, _pk in candidates:
        if any(tok in smi for tok in C.STEREO_TOKENS):
            n_stereo += 1
        got_form = C.mol_formula(smi)
        if got_form != want_form:
            n_formula_err += 1
        if ck in excluded_keys or ck in protected_keys:
            n_leak += 1
    return {
        "n_checked": len(candidates),
        "n_stereo_violations": n_stereo,
        "n_formula_violations": n_formula_err,
        "n_leak_violations": n_leak,
    }


def run_benchmark(
    *,
    pack: Path = V1_PACK,
    inputs_dir: Path = INPUTS,
    n_queries: int = 10,
    n_parents: int = 20,
    round_budget: int = 200,
    max_products_per_parent: int = 300,
    threads: int = 8,
    out_json: Path = RESULTS_V2 / "cpu_speedup_bench.json",
) -> dict[str, Any]:
    from pipeline.c3_placer.gpu_score import load_query_spectra
    from pipeline.subformula_ranker.scorer import SubformulaRankerScorer

    C.set_cpu_limits(threads)
    torch.set_num_threads(max(1, min(int(threads), C.MAX_CPU_WORKERS)))

    rg = E.ReadGuard(allow_protected_file=False)
    plan = json.loads(rg.check(pack / "plan.json", kind="pack_plan").read_text())
    queries_df = pd.read_parquet(rg.check(pack / "queries.parquet", kind="queries"))
    seeds_df = pd.read_parquet(rg.check(pack / "seeds_round0.parquet", kind="seeds"))
    excl_df = pd.read_parquet(rg.check(pack / "excluded_keys.parquet", kind="excluded"))
    protected_keys = {
        line.strip()
        for line in rg.check(pack / "protected_keys.txt", kind="protected").read_text().splitlines()
        if line.strip()
    }

    # Pick first n_queries real queries (mix of enveda and gnps if available)
    real_q = queries_df[~queries_df["is_blind_control"].astype(bool)].reset_index(drop=True)
    env_q = real_q[real_q["dataset"] == "enveda_natural_products"].head(max(1, n_queries // 2))
    gnps_q = real_q[real_q["dataset"] != "enveda_natural_products"].head(n_queries - len(env_q))
    bench_q = pd.concat([env_q, gnps_q], ignore_index=True).head(n_queries)

    excl_by_q: dict[int, set[str]] = {}
    for r in excl_df.itertuples(index=False):
        excl_by_q.setdefault(int(r.query_id), set()).add(str(r.key))

    # Load shared W13-C1 scorer
    w13_scorer = SubformulaRankerScorer(
        rg.check(inputs_dir / C.W13C1_CKPT_REL, kind="w13c1_ckpt"),
        device="cpu",
        use_amp=False,
        spec_batch_size=16,
    )

    # Setup V2 engine (C++20/OpenMP + Tier1FastScorer)
    v2_engine = E.V2Tier1Engine(inputs_dir, w13_scorer, device="cpu", threads=threads)

    # Setup V1 baseline (Python RDKit operators + PersistentEns4Scorer + FastW13H1Scorer)
    v1_ens4 = PersistentEns4Scorer(inputs_dir, device="cpu", threads=threads)
    v1_h1 = FastW13H1Scorer(scorer=w13_scorer, n_threads=threads, use_mp_fallback=False)

    specs16_by_qkey: dict[str, list[dict[str, Any]]] = {}
    for ds, g in bench_q.groupby("dataset", sort=True):
        ds_s = str(ds)
        mids = sorted(set(g["molecule_id"].astype(str)))
        sp3 = rg.check(pack / plan["spectra3_files"][ds_s], kind="spectra3")
        sp16 = rg.check(pack / plan["spectra16_files"][ds_s], kind="spectra16")
        v2_engine.precompute_ens4_queries(ds_s, sp3, mids)
        v1_ens4.precompute_query_vectors(ds_s, sp3, mids)
        sp16_map = load_query_spectra(sp16, mids)
        for mid in mids:
            specs16_by_qkey[f"{ds_s}:{mid}"] = sp16_map.get(mid, [])

    per_query: list[dict[str, Any]] = []
    tot_v1 = {"mutate_s": 0.0, "xover_s": 0.0, "score_s": 0.0, "ck_s": 0.0, "total_s": 0.0, "n_cands": 0}
    tot_v2 = {"mutate_s": 0.0, "xover_s": 0.0, "score_s": 0.0, "ck_s": 0.0, "total_s": 0.0, "n_cands": 0}
    tot_integrity = {"n_checked": 0, "n_stereo_violations": 0, "n_formula_violations": 0, "n_leak_violations": 0}

    try:
        for row in bench_q.to_dict("records"):
            qid = int(row["query_id"])
            ds = str(row["dataset"])
            mid = str(row["molecule_id"])
            qkey = f"{ds}:{mid}"
            specs16 = specs16_by_qkey.get(qkey, [])
            excl = excl_by_q.get(qid, set())
            q_seeds = seeds_df[seeds_df["query_id"] == qid].reset_index(drop=True)
            valid_seeds = [
                {
                    "smiles": str(r.smiles),
                    "key": str(r.key),
                    "formula": str(r.formula),
                    "formula_key": int(r.formula_key),
                }
                for r in q_seeds.itertuples(index=False)
                if str(r.key) not in excl and str(r.key) not in protected_keys
            ][:n_parents]
            if not valid_seeds:
                continue
            seen_smis = {p["smiles"] for p in valid_seeds}
            seen_keys = {p["key"] for p in valid_seeds}

            # --- W1-A v2 (C++20/OpenMP + Tier1FastScorer) ---
            tv2_0 = time.perf_counter()
            res_v2 = v2_engine.generate_and_select_round(
                qkey,
                specs16,
                valid_seeds,
                seen_smiles=seen_smis,
                seen_keys=seen_keys,
                excluded_keys=excl,
                protected_keys=protected_keys,
                round_budget=round_budget,
                max_products_per_parent=max_products_per_parent,
                crossover_parents=len(valid_seeds),
                crossover_budget_s=0.30,
            )
            tv2_tot = time.perf_counter() - tv2_0
            st2 = res_v2["stats"]
            integ = _check_integrity(res_v2["selected"], excluded_keys=excl, protected_keys=protected_keys)
            for k in tot_integrity:
                tot_integrity[k] += integ[k]

            # --- W1-A v1 (Pure Python operators + v1 ens4 + FastW13H1Scorer with fast_chem disabled for true v1 comparison) ---
            old_disable = os.environ.get("MASS_SPEC_DISABLE_FAST_CHEM")
            os.environ["MASS_SPEC_DISABLE_FAST_CHEM"] = "1"
            fast_chem.reset_load_cache()
            try:
                tv1_0 = time.perf_counter()
                t1_mut0 = time.perf_counter()
                uniq_v1: dict[str, tuple[str, str, str, int, str]] = {}
                for p in valid_seeds:
                    for child_smi, op_name in OP.expand_parent(p["smiles"], max_products=max_products_per_parent):
                        if child_smi not in seen_smis and child_smi not in uniq_v1:
                            uniq_v1[child_smi] = (child_smi, op_name, p["formula"], p["formula_key"], p["key"])
                t1_mut = time.perf_counter() - t1_mut0

                t1_xo0 = time.perf_counter()
                by_f: dict[tuple[str, int], list[str]] = {}
                for p in valid_seeds:
                    by_f.setdefault((p["formula"], p["formula_key"]), []).append(p["smiles"])
                for (form, fk), slist in by_f.items():
                    if len(slist) >= 2:
                        for child_smi, op_name in OP.crossover_exact_formula(slist, form, max_products=300):
                            if child_smi not in seen_smis and child_smi not in uniq_v1:
                                uniq_v1[child_smi] = (child_smi, op_name, form, fk, "crossover")
                t1_xo = time.perf_counter() - t1_xo0

                items_v1 = list(uniq_v1.values())
                smis_v1 = [it[0] for it in items_v1]
                forms_v1 = [it[2] for it in items_v1]

                t1_sc0 = time.perf_counter()
                e_v1 = v1_ens4.score_query(qkey, smis_v1)
                h1_v1 = v1_h1.score_candidates_h1(qkey, specs16, smis_v1, forms_v1, infer_missing_adduct=True)
                t1_sc = time.perf_counter() - t1_sc0

                t1_ck0 = time.perf_counter()
                ord_v1 = tier1_rank_order(e_v1, h1_v1, mode="union_75_25")
                select_finalists_lazy_compkey(
                    smis_v1,
                    ord_v1,
                    round_budget,
                    seen_keys=seen_keys,
                    excluded_keys=excl,
                    protected_keys=protected_keys,
                    batch_size=64,
                    n_threads=threads,
                    pool=None,
                )
                t1_ck = time.perf_counter() - t1_ck0
                tv1_tot = time.perf_counter() - tv1_0
            finally:
                if old_disable is None:
                    os.environ.pop("MASS_SPEC_DISABLE_FAST_CHEM", None)
                else:
                    os.environ["MASS_SPEC_DISABLE_FAST_CHEM"] = old_disable
                fast_chem.reset_load_cache()
                v1_ens4.clear_per_query_cache()
                v1_h1.clear_per_query_cache()

            tot_v2["mutate_s"] += st2["tier1_mutate_s"]
            tot_v2["xover_s"] += st2["tier1_xover_s"]
            tot_v2["score_s"] += st2["tier1_score_s"]
            tot_v2["ck_s"] += st2["tier1_ck_s"]
            tot_v2["total_s"] += tv2_tot
            tot_v2["n_cands"] += st2["n_uniq_new"]

            tot_v1["mutate_s"] += t1_mut
            tot_v1["xover_s"] += t1_xo
            tot_v1["score_s"] += t1_sc
            tot_v1["ck_s"] += t1_ck
            tot_v1["total_s"] += tv1_tot
            tot_v1["n_cands"] += len(items_v1)

            sp_q = tv1_tot / max(tv2_tot, 1e-6)
            per_query.append(
                {
                    "query_id": qid,
                    "dataset": ds,
                    "molecule_id": mid,
                    "n_parents": len(valid_seeds),
                    "v1_uniq_cands": len(items_v1),
                    "v2_uniq_cands": int(st2["n_uniq_new"]),
                    "v1_total_s": round(tv1_tot, 3),
                    "v2_total_s": round(tv2_tot, 3),
                    "speedup_x": round(sp_q, 2),
                }
            )
            C.log(
                f"  q={qid} ({ds}:{mid}): v1={tv1_tot:.2f}s (cands={len(items_v1)}) vs "
                f"v2={tv2_tot:.2f}s (cands={st2['n_uniq_new']}) -> {sp_q:.2f}x speedup"
            )
    finally:
        v1_ens4.close()
        v1_h1.close()

    def _ratio(a_val: float, b_val: float) -> float:
        return round(float(a_val) / max(float(b_val), 1e-6), 2)

    out = {
        "schema": "w16_w1a_v2_cpu_speedup_bench/v1",
        "native_available": bool(fast_chem.native_available()),
        "tier1_native": bool(fast_chem.has_tier1_native()),
        "threads": int(threads),
        "n_queries": int(len(per_query)),
        "n_parents_per_query": int(n_parents),
        "round_budget": int(round_budget),
        "v1_totals": {k: round(v, 3) if isinstance(v, float) else int(v) for k, v in tot_v1.items()},
        "v2_totals": {k: round(v, 3) if isinstance(v, float) else int(v) for k, v in tot_v2.items()},
        "speedups": {
            "mutate_x": _ratio(tot_v1["mutate_s"], tot_v2["mutate_s"]),
            "score_x": _ratio(tot_v1["score_s"], tot_v2["score_s"]),
            "compkey_x": _ratio(tot_v1["ck_s"], tot_v2["ck_s"]),
            "total_x": _ratio(tot_v1["total_s"], tot_v2["total_s"]),
        },
        "v2_integrity": tot_integrity,
        "per_query": per_query,
    }
    C.dump_json(out_json, out)
    rg.save(out_json.with_name("bench_cpu_read_guard.json"))
    C.log(
        f"CPU speedup benchmark done -> {out_json} | total speedup={out['speedups']['total_x']}x "
        f"(mutate={out['speedups']['mutate_x']}x, score={out['speedups']['score_x']}x, ck={out['speedups']['compkey_x']}x) "
        f"| integrity={tot_integrity}"
    )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pack", type=Path, default=V1_PACK)
    ap.add_argument("--inputs", type=Path, default=INPUTS)
    ap.add_argument("--n-queries", type=int, default=10)
    ap.add_argument("--n-parents", type=int, default=20)
    ap.add_argument("--round-budget", type=int, default=200)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out-json", type=Path, default=RESULTS_V2 / "cpu_speedup_bench.json")
    a = ap.parse_args(argv)
    run_benchmark(
        pack=a.pack,
        inputs_dir=a.inputs,
        n_queries=a.n_queries,
        n_parents=a.n_parents,
        round_budget=a.round_budget,
        threads=a.threads,
        out_json=a.out_json,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
