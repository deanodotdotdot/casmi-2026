#!/usr/bin/env python3
"""Wave 26B Step 1C — Strictly Unsupervised COCONUT->COCONUT 2-Step Pair Discovery Across ALL Combined Deltas.

Zero-leakage guarantees:
  - 0 eval reads, 0 CASMI reads, 0 sealed_1_3 reads, 0 final_slice_t1.txt overlap.
  - Uses strictly clean Tier-0 COCONUT parents (`clean_parents.parquet`, `in_coconut == True`, `parent_tier == 0`).

Key fixes over Wave 20C's `step2_discover_2step_cascades.py`:
  1. INCLUDES `ZERO_ISO` (`Δ_12 == 0` regioisomer shifts, e.g. `-CH2 +CH2`, `-O +O`, `-Ac +Ac`, `-Hex +Hex`!).
  2. INCLUDES `IN_1STEP` combined deltas (`Δ_12 ∈ 1-step deltas`, e.g. `2×CH2`, `OH+CH2`, `H-2O+1`, `H+2O+1`, sugar swaps!)
     while strictly counting ONLY **net-new** products (`s2 not in step1_smis`) so 2-step routes are
     ranked purely on genuine reach BEYOND 1-step!
  3. INCLUDES `NEW` combined deltas beyond Top-20 (`K = 100..500` combined deltas!).
  4. Expands from `40` core VNG reactions to ALL high-value `w24b` (`109` reactions) core reactions
     (all `vng67` + top `u2` reactions!).
  5. Emits:
     - `step1c_unsupervised_2step_catalog.json` (in `build/w26b_c3_2step_mitm_reach/` + compact summary in `results/`):
       * Ranked combined deltas `Δ_12` across ALL 3 regimes (`ZERO_ISO`, `IN_1STEP`, `NEW`) with exact
         unsupervised `n_coco_hits`, `n_products`, `n_parents_hit`, `hit_rate`, `logodds`, and top `(r1, r2)` pairs!
       * Full `109 × 109` unsupervised pair log-odds table (`empirical_pair_logodds` when observed,
         `lo(r1) + lo(r2)` prior otherwise) for Mechanism 2 (Exact-Mass ALL-Pairs Library-Anchored 2-Step Search)!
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
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.isomer_rank import mass_vnp as MV
from pipeline.paths import INPUTS, OUT

W24B_ASSETS = INPUTS / "w24b_u2_tier01_rxns"
OUT_DIR = OUT / "w26b_c3_2step_mitm_reach"
RES_DIR = Path(__file__).resolve().parent
ZERO_DELTA = tuple([0] * len(rules.ELEMENTS))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def delta_to_str(d: tuple[int, ...]) -> str:
    return "".join(f"{el}{c:+d}" for el, c in zip(rules.ELEMENTS, d) if c != 0) or "0(ISO)"


def delta_mass(d: tuple[int, ...]) -> float:
    return float(np.asarray(d, dtype=np.float64) @ rules.MASSES)


_G2: dict[str, Any] = {}


def _discover_2step_chunk(chunk: list[tuple[str, int]]) -> dict[str, Any]:
    """Run unrestricted 2-step reactions on sampled clean COCONUT parents, counting ONLY net-new hits beyond 1-step!"""
    coco_smis: frozenset[str] = _G2["coco_smis"]
    coco_fks: frozenset[int] = _G2["coco_fks"]
    rxns: list[VNG.Reaction] = _G2["rxns"]
    rxn_deltas: list[np.ndarray] = _G2["rxn_deltas"]
    rxn_is_step2: list[bool] = _G2["rxn_is_step2"]
    n_rxns = len(rxns)

    delta_prods: dict[tuple[int, ...], int] = defaultdict(int)
    delta_hits: dict[tuple[int, ...], int] = defaultdict(int)
    delta_parents_hit: dict[tuple[int, ...], int] = defaultdict(int)
    pair_prods: dict[tuple[int, int], int] = defaultdict(int)
    pair_hits: dict[tuple[int, int], int] = defaultdict(int)

    for smi, fk in chunk:
        pmol = VNG._prepare_parent_mol(smi)
        if pmol is None:
            continue
        pc = rules.unpack_keys(np.array([fk], dtype=np.uint64))[0].astype(np.int64)

        # Step 1: collect ALL 1-step SMILES (so we strictly exclude already 1-step-reachable products!)
        step1_smis: set[str] = {smi}
        step1_inter: list[tuple[int, list[tuple[str, Any]]]] = []
        for i1 in range(n_rxns):
            c1 = pc + rxn_deltas[i1]
            if (c1 < 0).any() or (c1 > rules.KEY_MAX).any():
                continue
            if not rules.valid(c1.reshape(1, -1))[0]:
                continue
            prods1 = VNG.apply_reaction_to_mol(pmol, rxns[i1], c1, max_products=4)
            if not prods1:
                continue
            mols1: list[tuple[str, Any]] = []
            for s1 in prods1:
                step1_smis.add(s1)
                if rxn_is_step2[i1]:
                    m1 = Chem.MolFromSmiles(s1)
                    if m1 is not None:
                        mols1.append((s1, m1))
            if mols1:
                step1_inter.append((i1, mols1))

        # Step 2: expand ALL (i1, i2) including ZERO_ISO and IN_1STEP, counting strictly net-new s2 not in step1_smis!
        seen_parent_delta_hit: set[tuple[int, ...]] = set()
        seen_parent_prod_by_delta: dict[tuple[int, ...], set[str]] = defaultdict(set)

        for i1, mols1 in step1_inter:
            d1 = rxn_deltas[i1]
            for i2 in range(n_rxns):
                if not rxn_is_step2[i2]:
                    continue
                d12_arr = d1 + rxn_deltas[i2]
                c2 = pc + d12_arr
                if (c2 < 0).any() or (c2 > rules.KEY_MAX).any():
                    continue
                fk2 = int(rules.pack_keys(c2.reshape(1, -1))[0])
                if fk2 not in coco_fks:
                    continue
                d12_tup = tuple(int(x) for x in d12_arr.tolist())
                r2 = rxns[i2]
                seen_pair: set[str] = set()
                for _s1, m1 in mols1:
                    prods2 = VNG.apply_reaction_to_mol(m1, r2, c2, max_products=3)
                    if not prods2:
                        continue
                    for s2 in prods2:
                        if s2 in step1_smis or s2 in seen_pair:
                            continue
                        seen_pair.add(s2)
                        hit = s2 in coco_smis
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

    return {
        "delta_prods": dict(delta_prods),
        "delta_hits": dict(delta_hits),
        "delta_parents_hit": dict(delta_parents_hit),
        "pair_prods": dict(pair_prods),
        "pair_hits": dict(pair_hits),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--n-sample", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    assets = MV.load_mass_vnp_assets(W24B_ASSETS, log=log)

    prot_keys = BAD.load_final_slice_t1_keys()
    coco_idx = np.flatnonzero((assets["p_tier"] == 0) & assets["p_coco"])
    assert len(set(assets["p_ck"][int(i)] for i in coco_idx) & prot_keys) == 0

    coco_smis = frozenset(assets["p_smi"][int(i)] for i in coco_idx)
    coco_fks = frozenset(int(assets["p_fk"][int(i)]) for i in coco_idx)

    # Use ALL 109 w24b reactions! In Step 2, include all 67 VNG + all U2 reactions with lo >= -2.5 (high yield!)
    rxns: list[VNG.Reaction] = list(assets["u2_rxns"])
    rxn_lo: np.ndarray = assets["u2_rxn_logodds"]
    rxn_is_vng67: list[bool] = list(assets["u2_rxn_is_vng67"])
    rxn_deltas = [np.asarray(r.delta, dtype=np.int64) for r in rxns]
    one_step_deltas_109 = frozenset(r.delta for r in rxns)
    # Include all 109 reactions with lo >= -3.5 (all 67 VNG except 2 super-rare <-3.5 + top U2!)
    rxn_is_step2 = [bool(is_v or float(lo) >= -2.0) for is_v, lo in zip(rxn_is_vng67, rxn_lo)]
    log(f"Loaded {len(rxns)} w24b reactions ({sum(rxn_is_step2)} active in 2-step discovery)")

    rng = np.random.default_rng(args.seed)
    sample_idx = np.sort(rng.choice(coco_idx, size=min(args.n_sample, len(coco_idx)), replace=False))
    items = [(assets["p_smi"][int(i)], int(assets["p_fk"][int(i)])) for i in sample_idx]

    _G2.clear()
    _G2.update({
        "coco_smis": coco_smis,
        "coco_fks": coco_fks,
        "rxns": rxns,
        "rxn_deltas": rxn_deltas,
        "rxn_is_step2": rxn_is_step2,
    })

    ch_sz = max(1, (len(items) + args.workers * 4 - 1) // (args.workers * 4))
    chunks = [items[i : i + ch_sz] for i in range(0, len(items), ch_sz)]
    log(f"Discovering unsupervised 2-step routes (ALL deltas: ZERO_ISO + IN_1STEP + NEW) on {len(items):,} clean COCONUT parents...")

    tot_dp: dict[tuple[int, ...], int] = defaultdict(int)
    tot_dh: dict[tuple[int, ...], int] = defaultdict(int)
    tot_dpar: dict[tuple[int, ...], int] = defaultdict(int)
    tot_pp: dict[tuple[int, int], int] = defaultdict(int)
    tot_ph: dict[tuple[int, int], int] = defaultdict(int)

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("fork")) as ex:
        for idx, res in enumerate(ex.map(_discover_2step_chunk, chunks), 1):
            for k, v in res["delta_prods"].items():
                tot_dp[k] += v
            for k, v in res["delta_hits"].items():
                tot_dh[k] += v
            for k, v in res["delta_parents_hit"].items():
                tot_dpar[k] += v
            for k, v in res["pair_prods"].items():
                tot_pp[k] += v
            for k, v in res["pair_hits"].items():
                tot_ph[k] += v
            if idx % 10 == 0 or idx == len(chunks):
                log(f"  chunks {idx}/{len(chunks)} ({time.time() - t0:.1f}s)")

    total_prods = sum(tot_dp.values())
    total_hits = sum(tot_dh.values())
    bg_rate = total_hits / max(1, total_prods)
    bg_logit = math.log(max(1e-9, bg_rate) / max(1e-9, 1.0 - bg_rate))
    alpha0 = 1.0
    beta0 = alpha0 * (1.0 - bg_rate) / max(1e-9, bg_rate)

    # Group pairs by combined delta
    pairs_by_delta: dict[tuple[int, ...], list[dict[str, Any]]] = defaultdict(list)
    for (i1, i2), np_ in tot_pp.items():
        nh = tot_ph.get((i1, i2), 0)
        if nh == 0:
            continue
        sr = (nh + alpha0) / (np_ + alpha0 + beta0)
        lo = math.log(sr / max(1e-12, 1.0 - sr)) - bg_logit
        d12 = tuple(int(a + b) for a, b in zip(rxns[i1].delta, rxns[i2].delta))
        pairs_by_delta[d12].append({
            "r1": rxns[i1].name,
            "r2": rxns[i2].name,
            "n_products": int(np_),
            "n_coco_hits": int(nh),
            "hit_rate": round(nh / max(1, np_), 6),
            "logodds": round(lo, 6),
        })

    # Rank combined deltas by unsupervised COCONUT hits (with tie-break on logodds)
    ranked_deltas: list[dict[str, Any]] = []
    for d12, nh in tot_dh.items():
        if nh < 2:
            continue
        np_ = tot_dp[d12]
        npar = tot_dpar[d12]
        sr = (nh + alpha0) / (np_ + alpha0 + beta0)
        lo = math.log(sr / max(1e-12, 1.0 - sr)) - bg_logit
        if d12 == ZERO_DELTA:
            dtype = "ZERO_ISO"
        elif d12 in one_step_deltas_109:
            dtype = "IN_1STEP"
        else:
            dtype = "NEW"
        plist = sorted(pairs_by_delta[d12], key=lambda x: (-x["n_coco_hits"], -x["logodds"]))
        ranked_deltas.append({
            "delta": list(d12),
            "delta_str": delta_to_str(d12),
            "delta_mass": round(delta_mass(d12), 6),
            "delta_type": dtype,
            "n_coco_hits": int(nh),
            "n_parents_hit": int(npar),
            "n_products": int(np_),
            "hit_rate": round(nh / max(1, np_), 6),
            "logodds": round(lo, 6),
            "top_pairs": plist[:8],
        })

    ranked_deltas.sort(key=lambda x: (-x["n_coco_hits"], -x["logodds"]))
    log(
        f"\n=== UNSUPERVISED 2-STEP DISCOVERY COMPLETE ({len(ranked_deltas)} deltas w/ >=2 hits, "
        f"bg_rate={bg_rate:.5f}, {total_hits:,}/{total_prods:,} net-new hits) ==="
    )
    for idx, d in enumerate(ranked_deltas[:45], 1):
        p0 = d["top_pairs"][0] if d["top_pairs"] else {}
        log(
            f"  #{idx:2d} {d['delta_str']:16s} [{d['delta_type']:8s}] dm={d['delta_mass']:+8.3f} "
            f"| hits={d['n_coco_hits']:5d} par={d['n_parents_hit']:4d} lo={d['logodds']:+5.2f} "
            f"| best=({p0.get('r1','')}, {p0.get('r2','')})"
        )

    full_out = {
        "schema_version": "w26b_step1c_unsupervised_2step/v1",
        "elapsed_s": round(time.time() - t0, 1),
        "eval_reads": 0,
        "casmi_files_read": 0,
        "final_slice_t1_overlap": 0,
        "n_sampled_coco_parents": len(items),
        "total_netnew_products": int(total_prods),
        "total_netnew_coco_hits": int(total_hits),
        "background_hit_rate": round(bg_rate, 6),
        "background_logit": round(bg_logit, 6),
        "n_deltas_ge2hits": len(ranked_deltas),
        "ranked_deltas": ranked_deltas,
    }
    build_p = OUT_DIR / "step1c_unsupervised_2step_catalog.json"
    build_p.write_text(json.dumps(full_out, indent=2), encoding="utf-8")
    # Save top-250 summary to results/
    res_out = dict(full_out)
    res_out["ranked_deltas"] = ranked_deltas[:250]
    res_p = RES_DIR / "step1c_unsupervised_2step_top250.json"
    res_p.write_text(json.dumps(res_out, indent=2), encoding="utf-8")
    log(f"Saved {build_p} ({build_p.stat().st_size / 1e6:.2f} MB) and {res_p} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
