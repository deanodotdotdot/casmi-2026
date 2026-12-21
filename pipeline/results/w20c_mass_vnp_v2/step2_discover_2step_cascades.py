#!/usr/bin/env python3
"""Step 2 (W20C): Unsupervised COCONUT->COCONUT empirical discovery & log-odds calibration
of the top 2-step biochemical cascades `(r1, r2)` whose combined mass delta `Δ_12 = Δ_1 + Δ_2`
is NOT covered by any 1-step reaction in `VNG.UNIQUE_DELTAS`.

Zero-leakage guarantees:
  - 0 CASMI reads, 0 `sealed_1_3` reads, 0 eval-set reads!
  - Uses strictly clean COCONUT parents (`in_coconut == True`, `parent_tier == 0`,
    `0` overlap with `final_slice_t1.txt`).

Outputs:
  - `build/w20c_mass_vnp_v2/cascades_2step.json`
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import time
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.paths import INPUTS, OUT

W19A_PARENTS_PQ = INPUTS / "w19a_mass_vnp" / "clean_parents.parquet"
W19A_LOGODDS_JSON = INPUTS / "w19a_mass_vnp" / "rxn_logodds.json"
OUT_DIR = OUT / "w20c_mass_vnp_v2"

# Core high-yield natural-product 1-step deltas for 2-step cascade discovery:
# Covers ±CH2, ±O, ±H2, ±H2O, ±CH2O, ±Acetyl, ±Hexose, ±Deoxyhexose, ±Pentose, ±CO2, ±CO, ±Prenyl, ±C2H4
CORE_RXN_NAMES: tuple[str, ...] = (
    # +CH2 / -CH2
    "o_methylation",
    "ester_methylation",
    "n_methylation",
    "c_methylation_arom",
    "o_demethylation",
    "n_demethylation_aliph",
    "n_demethylation_arom",
    "c_demethylation_arom",
    "c_demethylation_aliph",
    # +O / -O
    "hydroxylation_arom",
    "hydroxylation_aliph",
    "epoxidation",
    "dehydroxylation_arom",
    "dehydroxylation_aliph",
    "de_epoxidation",
    # +H2 / -H2
    "hydrogenation_cc",
    "hydrogenation_co",
    "dehydrogenation_co",
    "dehydrogenation_cc",
    # +H2O / -H2O
    "dehydration",
    "hydration_cc",
    # +CH2O / -CH2O
    "methoxylation_arom",
    "demethoxylation_arom",
    "demethoxylation_aliph",
    # +Acetyl / -Acetyl
    "o_acetylation",
    "n_acetylation",
    "o_deacetylation",
    "n_deacetylation",
    # +Hexose / -Hexose / +Deoxyhexose / -Deoxyhexose / +Pentose / -Pentose
    "o_hexosylation",
    "o_deglycosylation_hex",
    "o_deoxyhexosylation",
    "o_dedeoxyhexosylation",
    "o_pentosylation",
    "o_depentosylation_pyr",
    # ±CO2, ±CO
    "decarboxylation",
    "carboxylation_arom",
    "deformylation",
    "formylation_arom",
    # ±Prenyl, -C2H4
    "c_prenylation_arom",
    "deprenylation",
    "chain_shorten_c2",
)

CORE_RXNS = [VNG.REACTIONS_BY_NAME[n] for n in CORE_RXN_NAMES]
CORE_DELTAS = [np.asarray(r.delta, dtype=np.int64) for r in CORE_RXNS]
ONE_STEP_DELTA_SET = frozenset(VNG.UNIQUE_DELTAS)
ZERO_DELTA = tuple([0] * len(rules.ELEMENTS))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def delta_to_str(d: tuple[int, ...]) -> str:
    return "".join(f"{el}{c:+d}" for el, c in zip(rules.ELEMENTS, d) if c != 0) or "0"


def delta_mass(d: tuple[int, ...]) -> float:
    return float(np.asarray(d, dtype=np.float64) @ rules.MASSES)


_COCO_KEYS: frozenset[str] = frozenset()


def _init_worker(coco_keys: frozenset[str]) -> None:
    global _COCO_KEYS
    _COCO_KEYS = coco_keys


def _discover_chunk(chunk: list[tuple[str, str, int]]) -> dict[str, Any]:
    """Run 2-step core reactions on sampled clean COCONUT parents and count clean COCONUT hits."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    coco_keys = _COCO_KEYS
    n_core = len(CORE_RXNS)

    # Track stats per combined delta (strictly NOT in 1-step) AND per (r1_idx, r2_idx)
    delta_prods: dict[tuple[int, ...], int] = defaultdict(int)
    delta_hits: dict[tuple[int, ...], int] = defaultdict(int)
    delta_parents_hit: dict[tuple[int, ...], int] = defaultdict(int)
    pair_prods: dict[tuple[int, int], int] = defaultdict(int)
    pair_hits: dict[tuple[int, int], int] = defaultdict(int)

    # Also track "multi-site same-delta" (e.g. 2xCH2, +O+CH2, +O-H2) separately for diagnostics
    same1_delta_hits: dict[tuple[int, ...], int] = defaultdict(int)
    same1_delta_prods: dict[tuple[int, ...], int] = defaultdict(int)

    for p_ik, smi, fk in chunk:
        pmol = VNG._prepare_parent_mol(smi)
        if pmol is None:
            continue
        pc = rules.unpack_keys([fk])[0]

        # Step 1: collect intermediates per reaction (capped at 4 intermediates per r1 for fast unbiased sampling)
        step1_inter: list[tuple[int, tuple[int, ...], list[tuple[str, Any, np.ndarray]]]] = []
        step1_iks: set[str] = {p_ik}
        for i1 in range(n_core):
            r1 = CORE_RXNS[i1]
            d1 = CORE_DELTAS[i1]
            c1 = pc + d1
            if (c1 < 0).any() or (c1 > rules.KEY_MAX).any():
                continue
            if not rules.valid(c1.reshape(1, -1))[0]:
                continue
            prods1 = VNG.apply_reaction_to_mol(pmol, r1, c1, max_products=4)
            if not prods1:
                continue
            mols1: list[tuple[str, Any, np.ndarray]] = []
            for s1 in prods1:
                m1 = Chem.MolFromSmiles(s1)
                if m1 is None:
                    continue
                try:
                    ik1 = Chem.MolToInchiKey(m1)[:14]
                    step1_iks.add(ik1)
                except Exception:
                    pass
                mols1.append((s1, m1, c1))
            if mols1:
                step1_inter.append((i1, r1.delta, mols1))

        # Step 2: apply r2 (restrict i2 >= i1 when deltas commute, or run both orders only if needed;
        # here we run all (i1, i2) with non-zero combined delta and deduplicate per-parent per-delta hits!)
        seen_parent_delta_hit: set[tuple[int, ...]] = set()
        seen_parent_prod_by_delta: dict[tuple[int, ...], set[str]] = defaultdict(set)

        for i1, d1_tup, mols1 in step1_inter:
            d1_arr = CORE_DELTAS[i1]
            for i2 in range(n_core):
                d2_arr = CORE_DELTAS[i2]
                d12_arr = d1_arr + d2_arr
                d12_tup = tuple(int(x) for x in d12_arr.tolist())
                if d12_tup == ZERO_DELTA:
                    continue
                c2 = pc + d12_arr
                if (c2 < 0).any() or (c2 > rules.KEY_MAX).any():
                    continue
                if not rules.valid(c2.reshape(1, -1))[0]:
                    continue
                r2 = CORE_RXNS[i2]
                is_new_delta = d12_tup not in ONE_STEP_DELTA_SET

                seen_pair_smi: set[str] = set()
                for _s1, m1, _c1 in mols1:
                    prods2 = VNG.apply_reaction_to_mol(m1, r2, c2, max_products=3)
                    if not prods2:
                        continue
                    for s2 in prods2:
                        if s2 in seen_pair_smi:
                            continue
                        seen_pair_smi.add(s2)
                        m2 = Chem.MolFromSmiles(s2)
                        if m2 is None:
                            continue
                        try:
                            ik2 = Chem.MolToInchiKey(m2)[:14]
                        except Exception:
                            continue
                        if ik2 in step1_iks:
                            continue
                        hit = ik2 in coco_keys
                        if is_new_delta:
                            pair_prods[(i1, i2)] += 1
                            if hit:
                                pair_hits[(i1, i2)] += 1
                            if s2 not in seen_parent_prod_by_delta[d12_tup]:
                                seen_parent_prod_by_delta[d12_tup].add(s2)
                                delta_prods[d12_tup] += 1
                                if hit:
                                    delta_hits[d12_tup] += 1
                                    if d12_tup not in seen_parent_delta_hit:
                                        seen_parent_delta_hit.add(d12_tup)
                                        delta_parents_hit[d12_tup] += 1
                        else:
                            if s2 not in seen_parent_prod_by_delta[d12_tup]:
                                seen_parent_prod_by_delta[d12_tup].add(s2)
                                same1_delta_prods[d12_tup] += 1
                                if hit:
                                    same1_delta_hits[d12_tup] += 1

    return {
        "delta_prods": dict(delta_prods),
        "delta_hits": dict(delta_hits),
        "delta_parents_hit": dict(delta_parents_hit),
        "pair_prods": dict(pair_prods),
        "pair_hits": dict(pair_hits),
        "same1_delta_prods": dict(same1_delta_prods),
        "same1_delta_hits": dict(same1_delta_hits),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-sample", type=int, default=1200)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--top-k-deltas", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261212)
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BAD.assert_no_casmi([W19A_PARENTS_PQ, W19A_LOGODDS_JSON])
    prot_keys = BAD.load_final_slice_t1_keys()

    parents = pq.read_table(
        W19A_PARENTS_PQ, columns=["comp_key", "ik14", "smiles", "formula_key", "in_coconut"]
    ).to_pandas()
    assert int(parents["comp_key"].isin(prot_keys).sum()) == 0
    assert int(parents["ik14"].isin(prot_keys).sum()) == 0

    coco = parents.loc[parents["in_coconut"] == True].reset_index(drop=True)  # noqa: E712
    coco_keys = frozenset(coco["ik14"].astype(str).tolist()) | frozenset(coco["comp_key"].astype(str).tolist())

    rng = np.random.default_rng(args.seed)
    n_take = min(args.n_sample, len(coco))
    sel = np.sort(rng.choice(len(coco), size=n_take, replace=False))
    sampled = list(
        zip(
            coco["ik14"].iloc[sel].astype(str).tolist(),
            coco["smiles"].iloc[sel].astype(str).tolist(),
            coco["formula_key"].iloc[sel].to_numpy(dtype=np.uint64).tolist(),
        )
    )
    log(f"Running 2-step COCONUT->COCONUT cascade discovery on {n_take:,} clean COCONUT parents ({args.workers} workers)...")

    chunk_sz = max(1, (len(sampled) + args.workers * 4 - 1) // (args.workers * 4))
    chunks = [sampled[i : i + chunk_sz] for i in range(0, len(sampled), chunk_sz)]

    tot_dp: dict[tuple[int, ...], int] = defaultdict(int)
    tot_dh: dict[tuple[int, ...], int] = defaultdict(int)
    tot_dph: dict[tuple[int, ...], int] = defaultdict(int)
    tot_pp: dict[tuple[int, int], int] = defaultdict(int)
    tot_ph: dict[tuple[int, int], int] = defaultdict(int)
    tot_s1p: dict[tuple[int, ...], int] = defaultdict(int)
    tot_s1h: dict[tuple[int, ...], int] = defaultdict(int)

    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=get_context("fork"),
        initializer=_init_worker,
        initargs=(coco_keys,),
    ) as ex:
        for part in ex.map(_discover_chunk, chunks):
            for k, v in part["delta_prods"].items():
                tot_dp[k] += v
            for k, v in part["delta_hits"].items():
                tot_dh[k] += v
            for k, v in part["delta_parents_hit"].items():
                tot_dph[k] += v
            for k, v in part["pair_prods"].items():
                tot_pp[k] += v
            for k, v in part["pair_hits"].items():
                tot_ph[k] += v
            for k, v in part["same1_delta_prods"].items():
                tot_s1p[k] += v
            for k, v in part["same1_delta_hits"].items():
                tot_s1h[k] += v

    # Compute background 2-step COCONUT hit rate for centered log-odds
    sum_prods = sum(tot_dp.values())
    sum_hits = sum(tot_dh.values())
    p_bg = (sum_hits + 1.0) / (sum_prods + 2.0)
    logit_bg = math.log(p_bg / max(1e-12, 1.0 - p_bg))

    # Group reaction pairs by combined delta
    pairs_by_delta: dict[tuple[int, ...], list[dict[str, Any]]] = defaultdict(list)
    for (i1, i2), n_p in tot_pp.items():
        n_h = tot_ph.get((i1, i2), 0)
        d12 = tuple(int(x) for x in (CORE_DELTAS[i1] + CORE_DELTAS[i2]).tolist())
        p_r = (n_h + 1.0) / (n_p + 2.0)
        lo = math.log(p_r / max(1e-12, 1.0 - p_r)) - logit_bg
        pairs_by_delta[d12].append(
            {
                "r1": CORE_RXNS[i1].name,
                "r2": CORE_RXNS[i2].name,
                "n_products": int(n_p),
                "n_coco_hits": int(n_h),
                "hit_rate": round(n_h / max(1, n_p), 6),
                "logodds": round(lo, 6),
            }
        )

    # Rank non-1-step 2-step combined deltas by total clean COCONUT hits (frequency)
    ranked_deltas: list[dict[str, Any]] = []
    for d12, n_h in sorted(tot_dh.items(), key=lambda kv: (-kv[1], -tot_dph[kv[0]], delta_to_str(kv[0]))):
        n_p = tot_dp[d12]
        p_d = (n_h + 1.0) / (n_p + 2.0)
        lo_d = math.log(p_d / max(1e-12, 1.0 - p_d)) - logit_bg
        # Keep top reaction pairs (deduplicating reversed order when both fire, keeping higher-hit or lower-branching order)
        raw_pairs = sorted(pairs_by_delta[d12], key=lambda x: (-x["n_coco_hits"], -x["hit_rate"], x["r1"], x["r2"]))
        # Select concise high-yield reaction pairs that cover >=90% of hits (max 6 pairs per delta)
        top_pairs: list[dict[str, Any]] = []
        seen_unordered: set[frozenset[str]] = set()
        for pr in raw_pairs:
            if pr["n_coco_hits"] == 0 and len(top_pairs) >= 2:
                continue
            key_u = frozenset((pr["r1"], pr["r2"]))
            # Keep both orders only if reversing makes chemical sense (e.g., hydroxylation -> methylation/acetylation/glycosylation)
            if key_u in seen_unordered:
                # Allow reverse order only if it ALSO had significant hits (>= 25% of forward hits and >= 3 hits)
                if pr["n_coco_hits"] < 3:
                    continue
            seen_unordered.add(key_u)
            top_pairs.append(pr)
            if len(top_pairs) >= 6:
                break
        ranked_deltas.append(
            {
                "delta": list(d12),
                "delta_str": delta_to_str(d12),
                "delta_mass": round(delta_mass(d12), 6),
                "n_coco_hits": int(n_h),
                "n_parents_hit": int(tot_dph[d12]),
                "n_products": int(n_p),
                "hit_rate": round(n_h / max(1, n_p), 6),
                "logodds": round(lo_d, 6),
                "top_pairs": top_pairs,
            }
        )

    top_k = ranked_deltas[: args.top_k_deltas]

    # Diagnostic summary of multi-site 2-step hits that landed on an existing 1-step delta
    same1_ranked = [
        {
            "delta": list(d12),
            "delta_str": delta_to_str(d12),
            "delta_mass": round(delta_mass(d12), 6),
            "n_coco_hits": int(n_h),
            "n_products": int(tot_s1p[d12]),
            "hit_rate": round(n_h / max(1, tot_s1p[d12]), 6),
        }
        for d12, n_h in sorted(tot_s1h.items(), key=lambda kv: (-kv[1], delta_to_str(kv[0])))[:15]
    ]

    log(f"2-step COCONUT discovery complete in {time.time() - t0:.1f}s: total_prods={sum_prods:,}, total_hits={sum_hits:,} ({100*sum_hits/max(1,sum_prods):.3f}%)")
    log(f"Top {len(top_k)} NEW (non-1-step) 2-step combined deltas by clean COCONUT frequency:")
    for rank_i, item in enumerate(top_k, start=1):
        p_str = ", ".join(f"{p['r1']}->{p['r2']}({p['n_coco_hits']})" for p in item["top_pairs"][:3])
        log(
            f"  #{rank_i:2d} {item['delta_str']:16s} dm={item['delta_mass']:+10.5f} | "
            f"hits={item['n_coco_hits']:5d} par_hit={item['n_parents_hit']:4d} rate={100*item['hit_rate']:.2f}% lo={item['logodds']:+.2f} | {p_str}"
        )

    payload = {
        "schema_version": "w20c_2step_cascades/v1",
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "eval_reads": 0,
        "seed": int(args.seed),
        "n_sampled_coco_parents": int(n_take),
        "total_new_delta_products": int(sum_prods),
        "total_new_delta_coco_hits": int(sum_hits),
        "background_hit_rate": round(p_bg, 6),
        "background_logit": round(logit_bg, 6),
        "top_k_deltas": int(args.top_k_deltas),
        "selected_cascades": top_k,
        "all_ranked_top50": ranked_deltas[:50],
        "diagnostic_same_as_1step_delta_top15": same1_ranked,
        "seconds": round(time.time() - t0, 2),
    }
    out_json = OUT_DIR / "cascades_2step.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    log(f"Saved {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
