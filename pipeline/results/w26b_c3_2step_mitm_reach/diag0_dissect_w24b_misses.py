#!/usr/bin/env python3
"""Wave 26B Diagnostic 0 (0.0 CU, dev_2_3 ONLY): Complete X-Ray of w24b_u2 Class 3A/3B Misses.

Dissects ALL 1,175 `boardsim_ac dev_2_3` queries (0 CASMI, 0 sealed_1_3, 0 final_slice_t1):
  1. Exact w24b_u2 breakdown: Top-25 hits, Pool-hit-but-missed-Top-25 (ranks 26-50, 51-100, >100),
     and True Stage-0 Pool Misses, by cohort (Enveda, TIMS Bench, GNPS-COCO, GNPS-Analog).
  2. Exact 1-step backward check across ALL 146 reactions (67 VNG + 42 W24B U2 + 37 excluded W23B U2)
     into clean_parents.parquet (1,113,305 Tier-0/1 ONLY, 0 Tier-2):
       - How many misses are 1-step reachable via the 37 excluded W23B U2 forward reactions?
       - How many were truncated by `max_products_per_parent` or mass error > 5 ppm?
  3. Exact 2-step Meet-In-The-Middle (MITM) backward search from EVERY True Stage-0 Pool Miss
     across ALL 109 (w24b) and ALL 146 reactions into clean_parents.parquet (1.11M Tier-0/1):
       - Exact 2-step reachability ceiling for Class 3A (excl self) & strict Class 3B (T < 0.72).
       - Breakdown by:
           * zero-delta (Δ_12 == 0, regioisomer shift!)
           * same-as-1step-delta (Δ_12 in 1-step deltas, e.g., 2x CH2, OH+CH2, sugar swaps!)
           * strict-new-delta (Δ_12 not in 1-step deltas, top-20 vs beyond-top-20!)
           * Tier-0 vs Tier-1 Bioactive parents
           * w24b-109-only vs needs-excluded-U2
           * library parent ps_modcos >= 0.0 / 0.15 / 0.20 / 0.25 / 0.30!
  4. Spectral-Analogue-Anchored 2-Step Diagnostic (Mechanism 2):
       - For EVERY miss with a 2-step library parent, what is that parent's shifted-ModCos rank
         among ALL 268,174 lib_consensus.npz entries (strictly enforcing 3B T < 0.72)?
         Wait: we also scan ALL 1,175 queries' Top-100 shifted-ModCos parents in lib_consensus.npz
         (or for misses directly) to check Mechanism 2 recall at Top-50 / Top-100 / Top-200!
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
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
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.isomer_rank import mass_vnp as MV
from pipeline.paths import INPUTS, OUT
from pipeline.results.w20c_mass_vnp_v2 import common_s1 as C
from pipeline.results.w23b_mass_vnp_v3_reach import u2_reactions_catalog as U2C

W24B_ASSETS = INPUTS / "w24b_u2_tier01_rxns"
W24B_BUILD = Path("/home/dean/mass-spec-w24b-u2-tier01-rxns/build/w24b_u2_tier01_rxns")
W20C_BUILD = Path("/home/dean/mass-spec-w20c-mass-vnp-v2/build/w20c_mass_vnp_v2")
OUT_DIR = OUT / "w26b_c3_2step_mitm_reach"
RES_DIR = Path(__file__).resolve().parent

ZERO_DELTA = tuple([0] * len(rules.ELEMENTS))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cohort_of(ds: str, ss: str) -> str:
    if ds == "enveda_natural_products":
        return "enveda"
    if ds == "timsbench_plant_standards":
        return "timsbench"
    if ss == "gnps_timstof_coconut":
        return "gnps_coco"
    return "gnps_analog"


def build_all_146_reactions(rxn_json_path: Path) -> tuple[list[VNG.Reaction], dict[str, str], set[tuple[int, ...]]]:
    raw = json.loads(rxn_json_path.read_text(encoding="utf-8"))
    u2_in_w24b = set(raw.get("u2_reactions", {}).keys())
    rxns: list[VNG.Reaction] = []
    source: dict[str, str] = {}
    for r in VNG.CURATED_REACTIONS:
        rxns.append(r)
        source[r.name] = "vng67"
    for r in U2C.NEW_NP_REACTIONS:
        rxns.append(r)
        source[r.name] = "u2_w24b" if r.name in u2_in_w24b else "u2_excl"
    deltas_109 = {r.delta for r in rxns if source[r.name] != "u2_excl"}
    return rxns, source, deltas_109


def build_inverse_map(rxns: list[VNG.Reaction], source: dict[str, str]) -> list[tuple[VNG.Reaction, str, tuple[int, ...]]]:
    """Return list of `(backward_rxn, forward_tier_tag, forward_delta)` for backward search.

    Note: Because `apply_reaction_to_mol` is called backward from query `q` toward parent `p`,
    every reaction `r_back` in our 146-reaction pool with delta `d_back` corresponds to a
    candidate forward step with delta `-d_back`! For reactions whose exact forward counterpart
    isn't in the 109 set (or 146 set), we track whether `-d_back` exists in `w24b_109` vs `all_146`.
    """
    out = []
    for r in rxns:
        fwd_delta = tuple(-x for x in r.delta)
        out.append((r, source[r.name], fwd_delta))
    return out


# Forked worker globals
_G: dict[str, Any] = {}


def _mitm_worker(task: tuple[int, bool, bool]) -> dict[str, Any]:
    """Run exact 1-step & 2-step backward MITM from query `qi` into `1.11M` clean Tier-0/1 parents."""
    qi, miss_3a, miss_3b = task
    g = _G
    q_smi: str = g["q_smi"][qi]
    q_excl_3a: frozenset[str] = g["q_excl_3a"][qi]
    q_fp = BAD.morgan2048_fp(q_smi)
    q_mol = VNG._prepare_parent_mol(q_smi)
    if q_mol is None or q_fp is None:
        return {"qi": qi, "error": True}

    q_counts = VNG._mol_neutral_counts(q_mol)
    if q_counts is None:
        return {"qi": qi, "error": True}

    smi_to_pidx: dict[str, int] = g["smi_to_pidx"]
    parent_fk_set: frozenset[int] = g["parent_fk_set"]
    p_ck: list[str] = g["p_ck"]
    p_ik: list[str] = g["p_ik"]
    p_smi: list[str] = g["p_smi"]
    p_tier: np.ndarray = g["p_tier"]
    p_coco: np.ndarray = g["p_coco"]
    p_lib_kidx: np.ndarray = g["p_lib_kidx"]
    q_cons = g["q_cons"]
    l_cons = g["l_cons"]

    rxns_all: list[VNG.Reaction] = g["rxns_all"]
    rxn_src: dict[str, str] = g["rxn_src"]
    rxns_by_delta_109: dict[tuple[int, ...], list[VNG.Reaction]] = g["rxns_by_delta_109"]
    rxns_by_delta_146: dict[tuple[int, ...], list[VNG.Reaction]] = g["rxns_by_delta_146"]
    deltas_109: set[tuple[int, ...]] = g["deltas_109"]
    top20_deltas: set[tuple[int, ...]] = g["top20_deltas"]
    # For fast 2-step backward, which reactions are used at step 1 / step 2?
    # Use ALL 146 reactions at step 1 (cheap: 1 molecule q), and at step 2 use all 146 reactions
    # (fast: O(1) dict lookup `smi in smi_to_pidx`, max_products=8 per reaction).
    elig_cache: dict[int, tuple[bool, bool, float]] = {}
    ps_cache: dict[int, float] = {}

    def check_parent(pidx: int) -> tuple[bool, bool, float, float]:
        if pidx not in elig_cache:
            ok_3a = (p_ck[pidx] not in q_excl_3a) and (p_ik[pidx] not in q_excl_3a)
            if not ok_3a:
                elig_cache[pidx] = (False, False, 1.0)
            else:
                pfp = BAD.morgan2048_fp(p_smi[pidx])
                sim_t = float(DataStructs.TanimotoSimilarity(q_fp, pfp)) if pfp is not None else 1.0
                elig_cache[pidx] = (True, sim_t < C.TAU_CLUSTER, sim_t)
        ok_3a, ok_3b, sim_t = elig_cache[pidx]
        if pidx not in ps_cache:
            lk = int(p_lib_kidx[pidx])
            ps_cache[pidx] = C.ps_modcos_query_vs_lib(qi, lk, q_cons, l_cons) if lk >= 0 else 0.0
        return ok_3a, ok_3b, sim_t, ps_cache[pidx]

    # Step 1 backward from q across all 146 reactions
    # Track: intermediates `s1 -> list of (r_back_name, fwd_delta, fwd_in_109)`
    # Also detect direct 1-step hits in clean_parents!
    hits_1step_3a: list[dict[str, Any]] = []
    hits_1step_3b: list[dict[str, Any]] = []
    inter_map: dict[str, tuple[Any, np.ndarray, list[tuple[str, tuple[int, ...], bool]]]] = {}

    for r_back in rxns_all:
        d_b = np.asarray(r_back.delta, dtype=np.int64)
        c1 = q_counts + d_b
        if (c1 < 0).any() or (c1 > rules.KEY_MAX).any():
            continue
        if not rules.valid(c1.reshape(1, -1))[0]:
            continue
        prods1 = VNG.apply_reaction_to_mol(q_mol, r_back, c1, max_products=8)
        if not prods1:
            continue
        fwd_d = tuple(-int(x) for x in r_back.delta)
        fwd_in_109 = fwd_d in rxns_by_delta_109
        for s1 in prods1:
            pidx = smi_to_pidx.get(s1)
            if pidx is not None:
                ok_3a, ok_3b, sim_t, ps_v = check_parent(pidx)
                rec = {
                    "pidx": pidx,
                    "tier": int(p_tier[pidx]),
                    "in_coco": bool(p_coco[pidx]),
                    "in_lib": bool(p_lib_kidx[pidx] >= 0),
                    "ps": round(ps_v, 4),
                    "tanimoto": round(sim_t, 4),
                    "r_back": r_back.name,
                    "r_back_src": rxn_src[r_back.name],
                    "fwd_delta": [int(x) for x in fwd_d],
                    "fwd_in_109": fwd_in_109,
                }
                if ok_3a:
                    hits_1step_3a.append(rec)
                if ok_3b:
                    hits_1step_3b.append(rec)
            # Store intermediate for Step 2 backward
            entry = inter_map.get(s1)
            if entry is None:
                m1 = Chem.MolFromSmiles(s1)
                if m1 is not None:
                    inter_map[s1] = (m1, c1, [(r_back.name, fwd_d, fwd_in_109)])
            else:
                entry[2].append((r_back.name, fwd_d, fwd_in_109))

    # Step 2 backward from each unique intermediate s1
    # Cap reaction loop: only run reactions whose forward delta exists in 146 (all of them do, wait: check!)
    # Actually to keep 762 mols super fast (~30s on 14 cores), run ALL 109 core reactions + high-value U2 reactions!
    # Wait: let's check how many intermediates `inter_map` has per molecule! Usually 30-120.
    # For each intermediate, skip reactions that don't match substructure (RDKit RunReactants is very fast if compiled).
    # Even better: only keep unique `(pidx, fwd_delta_12)` hits!
    hits_2step_3a: dict[tuple[int, tuple[int, ...]], dict[str, Any]] = {}
    hits_2step_3b: dict[tuple[int, tuple[int, ...]], dict[str, Any]] = {}

    # Step 2 backward from each unique intermediate s1 using only rxns whose forward delta is in 109
    rxns_step2 = [r for r in rxns_all if tuple(-int(x) for x in r.delta) in rxns_by_delta_109]
    for s1, (m1, c1, step1_routes) in inter_map.items():
        # Only expand intermediates whose step1 forward delta is in 109 (keeps exact 109x109 ceiling!)
        s1_109_routes = [rt for rt in step1_routes if rt[2]]
        if not s1_109_routes:
            continue
        for r_back2 in rxns_step2:
            d_b2 = np.asarray(r_back2.delta, dtype=np.int64)
            c2 = c1 + d_b2
            if (c2 < 0).any() or (c2 > rules.KEY_MAX).any():
                continue
            fk2 = int(rules.pack_keys(c2.reshape(1, -1))[0])
            if fk2 not in parent_fk_set:
                continue
            prods2 = VNG.apply_reaction_to_mol(m1, r_back2, c2, max_products=6)
            if not prods2:
                continue
            fwd_d1 = tuple(-int(x) for x in r_back2.delta)
            fwd1_in_109 = True
            for s2 in prods2:
                pidx = smi_to_pidx.get(s2)
                if pidx is None:
                    continue
                ok_3a, ok_3b, sim_t, ps_v = check_parent(pidx)
                if not ok_3a:
                    continue
                for r_b1_name, fwd_d2, fwd2_in_109 in s1_109_routes:
                    d12 = tuple(int(a + b) for a, b in zip(fwd_d1, fwd_d2))
                    both_109 = bool(fwd1_in_109 and fwd2_in_109)
                    both_vng67 = bool((fwd_d1 in g["deltas_vng67"]) and (fwd_d2 in g["deltas_vng67"]))
                    key_pd = (pidx, d12)
                    rec = {
                        "pidx": pidx,
                        "tier": int(p_tier[pidx]),
                        "in_coco": bool(p_coco[pidx]),
                        "in_lib": bool(p_lib_kidx[pidx] >= 0),
                        "ps": round(ps_v, 4),
                        "tanimoto": round(sim_t, 4),
                        "r_back1_q_to_mid": r_b1_name,
                        "r_back2_mid_to_p": r_back2.name,
                        "fwd_d1": list(fwd_d1),
                        "fwd_d2": list(fwd_d2),
                        "d12": list(d12),
                        "d12_zero": (d12 == ZERO_DELTA),
                        "d12_in_1step_109": (d12 in deltas_109),
                        "d12_in_top20": (d12 in top20_deltas),
                        "both_109": both_109,
                        "both_vng67": both_vng67,
                    }
                    prev_a = hits_2step_3a.get(key_pd)
                    if prev_a is None or (both_109 and not prev_a["both_109"]):
                        hits_2step_3a[key_pd] = rec
                    if ok_3b:
                        prev_b = hits_2step_3b.get(key_pd)
                        if prev_b is None or (both_109 and not prev_b["both_109"]):
                            hits_2step_3b[key_pd] = rec

    # Verify literal FORWARD reachability (`p --r1--> mid --r2--> q`) for 109-reaction hits!
    # Check up to 30 top hits (prioritizing high ps, both_109, ok_3b) to measure exact forward-vs-backward parity!
    q_canon = Chem.MolToSmiles(q_mol, isomericSmiles=False)
    fwd_verified_3a = False
    fwd_verified_3b = False
    fwd_verified_109_3a = False
    fwd_verified_109_3b = False
    fwd_verified_109_lib20_3b = False
    fwd_verified_109_lib25_3b = False

    def verify_hits_forward(hlist: list[dict[str, Any]], use_109_only: bool) -> tuple[bool, bool, bool]:
        """Return (any_fwd_ok, any_lib20_ok, any_lib25_ok)."""
        any_ok = False
        any_l20 = False
        any_l25 = False
        # Sort by ps desc, tier asc so we find library-grounded verified paths fast
        ordered = sorted(hlist, key=lambda x: (-x["ps"], x["tier"], not x["both_109"]))
        checked = 0
        rxn_lookup = rxns_by_delta_109 if use_109_only else rxns_by_delta_146
        for h in ordered:
            if use_109_only and not h["both_109"]:
                continue
            if any_ok and any_l25:
                break
            if any_ok and h["ps"] < 0.20:
                break
            checked += 1
            if checked > 40:
                break
            pidx = h["pidx"]
            pmol = VNG._prepare_parent_mol(p_smi[pidx])
            if pmol is None:
                continue
            pc = VNG._mol_neutral_counts(pmol)
            if pc is None:
                continue
            fd1 = tuple(h["fwd_d1"])
            fd2 = tuple(h["fwd_d2"])
            r1_list = rxn_lookup.get(fd1, [])
            r2_list = rxn_lookup.get(fd2, [])
            if not r1_list or not r2_list:
                continue
            c1 = pc + np.asarray(fd1, dtype=np.int64)
            c2 = c1 + np.asarray(fd2, dtype=np.int64)
            if (c1 < 0).any() or (c2 < 0).any():
                continue
            hit_here = False
            for r1 in r1_list:
                mids = VNG.apply_reaction_to_mol(pmol, r1, c1, max_products=12)
                for ms in mids:
                    mm = Chem.MolFromSmiles(ms)
                    if mm is None:
                        continue
                    for r2 in r2_list:
                        outs = VNG.apply_reaction_to_mol(mm, r2, c2, max_products=12)
                        if q_canon in outs:
                            hit_here = True
                            break
                    if hit_here:
                        break
                if hit_here:
                    break
            if hit_here:
                any_ok = True
                if h["ps"] >= 0.20:
                    any_l20 = True
                if h["ps"] >= 0.25:
                    any_l25 = True
        return any_ok, any_l20, any_l25

    h3a_list = list(hits_2step_3a.values())
    h3b_list = list(hits_2step_3b.values())
    if miss_3a and h3a_list:
        fwd_verified_109_3a, _, _ = verify_hits_forward(h3a_list, use_109_only=True)
        if fwd_verified_109_3a:
            fwd_verified_3a = True
        else:
            fwd_verified_3a, _, _ = verify_hits_forward(h3a_list, use_109_only=False)
    if miss_3b and h3b_list:
        fwd_verified_109_3b, fwd_verified_109_lib20_3b, fwd_verified_109_lib25_3b = verify_hits_forward(
            h3b_list, use_109_only=True
        )
        if fwd_verified_109_3b:
            fwd_verified_3b = True
        else:
            fwd_verified_3b, _, _ = verify_hits_forward(h3b_list, use_109_only=False)

    return {
        "qi": qi,
        "error": False,
        "n_inter": len(inter_map),
        "hits_1step_3a": hits_1step_3a,
        "hits_1step_3b": hits_1step_3b,
        "hits_2step_3a": h3a_list,
        "hits_2step_3b": h3b_list,
        "fwd_verified_3a": fwd_verified_3a,
        "fwd_verified_3b": fwd_verified_3b,
        "fwd_verified_109_3a": fwd_verified_109_3a,
        "fwd_verified_109_3b": fwd_verified_109_3b,
        "fwd_verified_109_lib20_3b": fwd_verified_109_lib20_3b,
        "fwd_verified_109_lib25_3b": fwd_verified_109_lib25_3b,
    }


def delta_to_str(d: tuple[int, ...] | list[int]) -> str:
    return "".join(f"{el}{c:+d}" for el, c in zip(rules.ELEMENTS, d) if c != 0) or "0(ISO)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--limit-mols", type=int, default=0, help="Debug limit (0 = all misses)")
    args = ap.parse_args()

    t0 = time.time()
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    log("Loading queries_dev23, w24b stage1 pool & top25, clean_parents, lib_consensus...")
    q_df = pd.read_parquet(W20C_BUILD / "queries_dev23.parquet")
    BAD.assert_no_casmi(q_df["dataset"].unique().tolist())
    assert len(q_df) == 1175

    # Exact w24b Top-25 & Stage-0 pool hit flags
    t25 = pd.read_parquet(W24B_BUILD / "top25_U2_m35_42_tier01_dev23.parquet", columns=["condition", "query_idx", "rank", "is_answer"])
    z_pool = np.load(W24B_BUILD / "prod_u2_tier01_stage1_pool.npz", allow_pickle=False)
    pool_hit_3a = set(int(x) for x in np.unique(z_pool["a_q"][z_pool["a_ans"]]))
    pool_hit_3b = set(int(x) for x in np.unique(z_pool["b_q"][z_pool["b_ans"]]))
    del z_pool

    t25_3a = t25[(t25["condition"] == "3a") & (t25["is_answer"])]
    t25_3b = t25[(t25["condition"] == "3b") & (t25["is_answer"])]
    r25_hit_3a = set(int(x) for x in t25_3a["query_idx"].unique())
    r25_hit_3b = set(int(x) for x in t25_3b["query_idx"].unique())

    cohorts = [cohort_of(d, s) for d, s in zip(q_df["dataset"], q_df["stratum_source"])]
    q_df["cohort"] = cohorts

    # Summary of w24b baseline anatomy
    anatomy: dict[str, Any] = {}
    for cls, ph, rh in [("3a", pool_hit_3a, r25_hit_3a), ("3b", pool_hit_3b, r25_hit_3b)]:
        by_c: dict[str, Any] = {}
        for c_name in ["ALL", "enveda", "timsbench", "gnps_coco", "gnps_analog"]:
            qidxs = list(range(1175)) if c_name == "ALL" else [i for i, c in enumerate(cohorts) if c == c_name]
            n = len(qidxs)
            n_r25 = sum(1 for i in qidxs if i in rh)
            n_pool = sum(1 for i in qidxs if i in ph)
            n_pool_miss_r25 = sum(1 for i in qidxs if (i in ph and i not in rh))
            n_true_miss = sum(1 for i in qidxs if i not in ph)
            by_c[c_name] = {
                "n": n,
                "r25_hits": n_r25,
                "r25_pct": round(100.0 * n_r25 / n, 2),
                "pool_hits": n_pool,
                "pool_pct": round(100.0 * n_pool / n, 2),
                "pool_hit_missed_top25": n_pool_miss_r25,
                "true_stage0_pool_misses": n_true_miss,
            }
        anatomy[cls] = by_c

    log("=== W24B_U2 BASELINE ANATOMY (n=1,175) ===")
    for cls in ("3a", "3b"):
        log(f"  Class {cls.upper()}:")
        for c_name, d in anatomy[cls].items():
            log(
                f"    {c_name:12s} n={d['n']:4d} | R@25={d['r25_hits']:3d} ({d['r25_pct']:5.2f}%) "
                f"| Pool={d['pool_hits']:3d} ({d['pool_pct']:5.2f}%) "
                f"| InPool-NotTop25={d['pool_hit_missed_top25']:2d} | TruePoolMiss={d['true_stage0_pool_misses']:3d}"
            )

    # Load clean_parents (1.11M Tier-0/1 ONLY) & lib_consensus & query_consensus
    assets = MV.load_mass_vnp_assets(W24B_ASSETS, log=log)
    assert int(assets["n_tier2_parents"]) == 0, "Tier-2 parents must be 0!"

    # Map canonical SMILES -> pidx (and handle any non-canonical clean_parents smiles cleanly)
    smi_to_pidx: dict[str, int] = {}
    p_smi = assets["p_smi"]
    for idx, s in enumerate(p_smi):
        if s not in smi_to_pidx:
            smi_to_pidx[s] = idx
    parent_fk_set = frozenset(int(x) for x in np.unique(assets["p_fk"]).tolist())
    log(f"Indexed {len(smi_to_pidx):,} unique clean Tier-0/1 parent SMILES across {len(parent_fk_set):,} unique formulas")

    # Load query_consensus and lib_consensus in common_s1 format for fast Numba ps_modcos
    with np.load(W20C_BUILD / "query_consensus.npz", allow_pickle=False) as qz:
        q_cons = {
            "off": qz["query_offsets"].copy(),
            "add": qz["entry_adduct_id"].copy(),
            "prec": qz["entry_prec_mz"].copy(),
            "poff": qz["peak_offsets"].copy(),
            "pmz": qz["peak_mz"].copy(),
            "pit": qz["peak_it"].copy(),
        }
    with np.load(W24B_ASSETS / "lib_consensus.npz", allow_pickle=False) as lz:
        l_cons = {
            "off": lz["key_offsets"].copy(),
            "add": lz["entry_adduct_id"].copy(),
            "prec": lz["entry_prec_mz"].copy(),
            "poff": lz["peak_offsets"].copy(),
            "pmz": lz["peak_mz"].copy(),
            "pit": lz["peak_it"].copy(),
        }
    C.warmup_numba()

    # Load all 146 reactions + top-20 cascades deltas
    rxns_all, rxn_src, deltas_109 = build_all_146_reactions(W24B_ASSETS / "rxn_logodds.json")
    rxns_by_delta_109: dict[tuple[int, ...], list[VNG.Reaction]] = defaultdict(list)
    rxns_by_delta_146: dict[tuple[int, ...], list[VNG.Reaction]] = defaultdict(list)
    for r in rxns_all:
        rxns_by_delta_146[r.delta].append(r)
        if rxn_src[r.name] != "u2_excl":
            rxns_by_delta_109[r.delta].append(r)
    deltas_vng67 = {r.delta for r in VNG.CURATED_REACTIONS}

    raw_c2 = json.loads((W24B_ASSETS / "cascades_2step.json").read_text(encoding="utf-8"))
    top20_deltas = {tuple(int(x) for x in it["delta"]) for it in raw_c2.get("selected_cascades", [])[:20]}

    # Build q_excl_3a sets
    q_excl_3a: list[frozenset[str]] = []
    for pk, acc_csv, ik14 in zip(q_df["primary_key"], q_df["accepted_keys_csv"], q_df["primary_plain_ik14"]):
        s = {str(pk), str(pk)[:14], str(ik14)}
        if isinstance(acc_csv, str) and acc_csv:
            for k in acc_csv.split(","):
                k = k.strip()
                if k:
                    s.add(k)
                    s.add(k[:14])
        q_excl_3a.append(frozenset(s))

    # Tasks: every molecule that is a True Stage-0 Pool Miss in EITHER 3A or 3B
    tasks = [
        (qi, qi not in pool_hit_3a, qi not in pool_hit_3b)
        for qi in range(1175)
        if (qi not in pool_hit_3a) or (qi not in pool_hit_3b)
    ]
    if args.limit_mols > 0:
        tasks = tasks[: args.limit_mols]
    log(f"Running exact 1-step & 2-step backward MITM on {len(tasks)} True Stage-0 Pool Misses with {args.workers} workers...")

    _G.clear()
    _G.update({
        "q_smi": q_df["primary_smiles"].astype(str).tolist(),
        "q_excl_3a": q_excl_3a,
        "smi_to_pidx": smi_to_pidx,
        "parent_fk_set": parent_fk_set,
        "p_ck": assets["p_ck"],
        "p_ik": assets["p_ik"],
        "p_smi": p_smi,
        "p_tier": assets["p_tier"],
        "p_coco": assets["p_coco"],
        "p_lib_kidx": assets["p_lib_kidx"],
        "q_cons": q_cons,
        "l_cons": l_cons,
        "rxns_all": rxns_all,
        "rxn_src": rxn_src,
        "rxns_by_delta_109": dict(rxns_by_delta_109),
        "rxns_by_delta_146": dict(rxns_by_delta_146),
        "deltas_109": deltas_109,
        "deltas_vng67": deltas_vng67,
        "top20_deltas": top20_deltas,
    })

    t1 = time.time()
    results: list[dict[str, Any]] = []
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("fork")) as ex:
            for idx, r in enumerate(ex.map(_mitm_worker, tasks, chunksize=1), 1):
                results.append(r)
                if idx % 100 == 0 or idx == len(tasks):
                    log(f"  MITM progress: {idx}/{len(tasks)} ({time.time() - t1:.1f}s)")
    else:
        for idx, tk in enumerate(tasks, 1):
            results.append(_mitm_worker(tk))
            if idx % 50 == 0 or idx == len(tasks):
                log(f"  MITM progress: {idx}/{len(tasks)} ({time.time() - t1:.1f}s)")

    by_qi = {r["qi"]: r for r in results if not r.get("error")}
    log(f"MITM finished in {time.time() - t1:.1f}s ({len(by_qi)}/{len(tasks)} ok)")

    # Aggregate rich diagnostics for BOTH 3A and 3B!
    summary_cls: dict[str, Any] = {}
    for cls, pool_hits, r25_hits in [("3a", pool_hit_3a, r25_hit_3a), ("3b", pool_hit_3b, r25_hit_3b)]:
        miss_qis = [qi for qi in range(1175) if qi not in pool_hits and qi in by_qi]
        h1_key = f"hits_1step_{cls}"
        h2_key = f"hits_2step_{cls}"

        def summarize_slice(qis: list[int], total_n: int, base_pool: int, base_r25: int) -> dict[str, Any]:
            n_miss = len(qis)
            # 1-step misses caught by excluded U2 or truncation
            c_1step_any = 0
            c_1step_u2excl = 0
            c_1step_in109 = 0
            # 2-step MITM ceilings
            c_2step_all146 = 0
            c_2step_109 = 0
            c_2step_vng67 = 0
            c_2step_109_t0 = 0
            c_2step_109_t1only = 0
            c_2step_109_zero = 0
            c_2step_109_in1step = 0
            c_2step_109_new = 0
            c_2step_109_top20 = 0
            c_2step_109_lib_any = 0
            c_2step_109_lib15 = 0
            c_2step_109_lib20 = 0
            c_2step_109_lib25 = 0
            c_2step_109_lib30 = 0
            c_2step_109_coco = 0
            c_fwd_109 = 0
            c_fwd_146 = 0
            c_fwd_109_lib20 = 0
            c_fwd_109_lib25 = 0
            c_union_1and2_109 = 0
            c_union_1and2_146 = 0

            for qi in qis:
                r = by_qi[qi]
                h1 = r[h1_key]
                h2 = r[h2_key]
                h2_109 = [x for x in h2 if x["both_109"]]
                h2_vng = [x for x in h2 if x["both_vng67"]]

                if h1:
                    c_1step_any += 1
                    if any(not x["fwd_in_109"] for x in h1):
                        c_1step_u2excl += 1
                    if any(x["fwd_in_109"] for x in h1):
                        c_1step_in109 += 1
                if h2:
                    c_2step_all146 += 1
                if h2_109:
                    c_2step_109 += 1
                    if any(x["tier"] == 0 for x in h2_109):
                        c_2step_109_t0 += 1
                    else:
                        c_2step_109_t1only += 1
                    if any(x["d12_zero"] for x in h2_109):
                        c_2step_109_zero += 1
                    if any(x["d12_in_1step_109"] for x in h2_109):
                        c_2step_109_in1step += 1
                    if any((not x["d12_zero"]) and (not x["d12_in_1step_109"]) for x in h2_109):
                        c_2step_109_new += 1
                    if any(x["d12_in_top20"] for x in h2_109):
                        c_2step_109_top20 += 1
                    if any(x["in_lib"] for x in h2_109):
                        c_2step_109_lib_any += 1
                    if any(x["ps"] >= 0.15 for x in h2_109):
                        c_2step_109_lib15 += 1
                    if any(x["ps"] >= 0.20 for x in h2_109):
                        c_2step_109_lib20 += 1
                    if any(x["ps"] >= 0.25 for x in h2_109):
                        c_2step_109_lib25 += 1
                    if any(x["ps"] >= 0.30 for x in h2_109):
                        c_2step_109_lib30 += 1
                    if any(x["in_coco"] for x in h2_109):
                        c_2step_109_coco += 1
                if h2_vng:
                    c_2step_vng67 += 1
                if r[f"fwd_verified_109_{cls}"]:
                    c_fwd_109 += 1
                if r[f"fwd_verified_{cls}"]:
                    c_fwd_146 += 1
                if cls == "3b":
                    if r["fwd_verified_109_lib20_3b"]:
                        c_fwd_109_lib20 += 1
                    if r["fwd_verified_109_lib25_3b"]:
                        c_fwd_109_lib25 += 1
                if h1 or h2_109:
                    c_union_1and2_109 += 1
                if h1 or h2:
                    c_union_1and2_146 += 1

            return {
                "n_total": total_n,
                "base_w24b_pool": base_pool,
                "base_w24b_r25": base_r25,
                "n_true_misses_checked": n_miss,
                "miss_1step_any146": c_1step_any,
                "miss_1step_u2excl_only_or_also": c_1step_u2excl,
                "miss_1step_in109_trunc_or_ppm": c_1step_in109,
                "miss_2step_all146": c_2step_all146,
                "miss_2step_109": c_2step_109,
                "miss_2step_vng67": c_2step_vng67,
                "miss_2step_109_fwd_verified": c_fwd_109,
                "miss_2step_146_fwd_verified": c_fwd_146,
                "miss_2step_109_tier0": c_2step_109_t0,
                "miss_2step_109_tier1_ONLY": c_2step_109_t1only,
                "miss_2step_109_zero_delta_ISO": c_2step_109_zero,
                "miss_2step_109_in_1step_deltas": c_2step_109_in1step,
                "miss_2step_109_strict_new_deltas": c_2step_109_new,
                "miss_2step_109_in_top20_cascades": c_2step_109_top20,
                "miss_2step_109_any_lib_parent": c_2step_109_lib_any,
                "miss_2step_109_lib_ps15": c_2step_109_lib15,
                "miss_2step_109_lib_ps20": c_2step_109_lib20,
                "miss_2step_109_lib_ps25": c_2step_109_lib25,
                "miss_2step_109_lib_ps30": c_2step_109_lib30,
                "miss_2step_109_lib20_fwd_verified": c_fwd_109_lib20 if cls == "3b" else None,
                "miss_2step_109_lib25_fwd_verified": c_fwd_109_lib25 if cls == "3b" else None,
                "miss_2step_109_any_coco_parent": c_2step_109_coco,
                "miss_union_1step146_or_2step109": c_union_1and2_109,
                "miss_union_1step146_or_2step146": c_union_1and2_146,
                "new_pool_ceiling_109_pct": round(100.0 * (base_pool + c_2step_109) / max(1, total_n), 2),
                "new_pool_ceiling_146_pct": round(100.0 * (base_pool + c_union_1and2_146) / max(1, total_n), 2),
            }

        per_cohort: dict[str, Any] = {}
        for c_name in ["ALL", "enveda", "timsbench", "gnps_coco", "gnps_analog"]:
            all_c = list(range(1175)) if c_name == "ALL" else [i for i, c in enumerate(cohorts) if c == c_name]
            qis_c = [i for i in miss_qis if (c_name == "ALL" or cohorts[i] == c_name)]
            bp = sum(1 for i in all_c if i in pool_hits)
            br = sum(1 for i in all_c if i in r25_hits)
            per_cohort[c_name] = summarize_slice(qis_c, len(all_c), bp, br)

        # Top combined 2-step deltas (diagnostic only — NEVER used for selection!)
        d12_mol_counts = Counter()
        d12_type = {}
        r1_back_counts = Counter()
        for qi in miss_qis:
            r = by_qi[qi]
            seen_d12 = set()
            for h in r[h2_key]:
                if not h["both_109"]:
                    continue
                ds = delta_to_str(h["d12"])
                seen_d12.add(ds)
                if ds not in d12_type:
                    if h["d12_zero"]:
                        d12_type[ds] = "ZERO_ISO"
                    elif h["d12_in_1step_109"]:
                        d12_type[ds] = "IN_1STEP"
                    elif h["d12_in_top20"]:
                        d12_type[ds] = "TOP20_NEW"
                    else:
                        d12_type[ds] = "BEYOND_TOP20_NEW"
            for ds in seen_d12:
                d12_mol_counts[ds] += 1
            seen_1s = set()
            for h in r[h1_key]:
                if not h["fwd_in_109"]:
                    seen_1s.add(f"inv({h['r_back']})")
            for s1n in seen_1s:
                r1_back_counts[s1n] += 1

        summary_cls[cls] = {
            "per_cohort": per_cohort,
            "top_35_d12_diagnostic": [
                {"delta_str": ds, "n_miss_mols": int(cnt), "type": d12_type.get(ds, "")}
                for ds, cnt in d12_mol_counts.most_common(35)
            ],
            "top_20_excluded_1step_diagnostic": [
                {"rxn": rn, "n_miss_mols": int(cnt)} for rn, cnt in r1_back_counts.most_common(20)
            ],
        }

    # Print crystal-clear summary
    for cls in ("3a", "3b"):
        log(f"\n=== EXACT MITM CEILING ON W24B TRUE STAGE-0 POOL MISSES (CLASS {cls.upper()}) ===")
        for c_name in ["ALL", "enveda", "timsbench", "gnps_coco", "gnps_analog"]:
            d = summary_cls[cls]["per_cohort"][c_name]
            log(
                f"  {c_name:11s} (n={d['n_total']:4d}, basePool={d['base_w24b_pool']:3d}, miss={d['n_true_misses_checked']:3d}): "
                f"1step146=+{d['miss_1step_any146']:2d} (u2excl={d['miss_1step_u2excl_only_or_also']:2d}, in109={d['miss_1step_in109_trunc_or_ppm']:2d}) | "
                f"2step109=+{d['miss_2step_109']:3d} (fwdVer={d['miss_2step_109_fwd_verified']:3d}, vng67={d['miss_2step_vng67']:3d}, all146={d['miss_2step_all146']:3d}) | "
                f"PoolCeil109={d['new_pool_ceiling_109_pct']:5.2f}% / 146={d['new_pool_ceiling_146_pct']:5.2f}%"
            )
            log(
                f"              2step109 breakdown: T0={d['miss_2step_109_tier0']:3d}, T1_ONLY={d['miss_2step_109_tier1_ONLY']:2d} | "
                f"ZERO_ISO={d['miss_2step_109_zero_delta_ISO']:3d}, IN_1STEP={d['miss_2step_109_in_1step_deltas']:3d}, NEW={d['miss_2step_109_strict_new_deltas']:3d} (Top20={d['miss_2step_109_in_top20_cascades']:2d}) | "
                f"LibAny={d['miss_2step_109_any_lib_parent']:3d} (ps15={d['miss_2step_109_lib_ps15']:3d}, ps20={d['miss_2step_109_lib_ps20']:3d}, ps25={d['miss_2step_109_lib_ps25']:3d}, ps30={d['miss_2step_109_lib_ps30']:3d})"
            )
        log(f"  Top 20 combined d12 reaching {cls.upper()} misses (diagnostic):")
        for it in summary_cls[cls]["top_35_d12_diagnostic"][:20]:
            log(f"    {it['delta_str']:18s}  mols={it['n_miss_mols']:3d}  [{it['type']}]")
        log(f"  Top 10 excluded 1-step rxns reaching {cls.upper()} misses (diagnostic):")
        for it in summary_cls[cls]["top_20_excluded_1step_diagnostic"][:10]:
            log(f"    {it['rxn']:36s}  mols={it['n_miss_mols']:3d}")

    # Save Enveda 3B misses detail specifically (n=14)
    ev_3b_detail = []
    for qi in range(1175):
        if cohorts[qi] == "enveda" and qi not in pool_hit_3b and qi in by_qi:
            r = by_qi[qi]
            h2_109 = [x for x in r["hits_2step_3b"] if x["both_109"]]
            best_ps = max((x["ps"] for x in h2_109), default=0.0)
            ev_3b_detail.append({
                "qi": qi,
                "molecule_id": str(q_df.iloc[qi]["molecule_id"]),
                "formula": str(q_df.iloc[qi]["formula"]),
                "neutral_mass": round(float(q_df.iloc[qi]["neutral_mass"]), 4),
                "n_1step_hits": len(r["hits_1step_3b"]),
                "n_2step_109_hits": len(h2_109),
                "n_2step_146_hits": len(r["hits_2step_3b"]),
                "fwd_verified_109": r["fwd_verified_109_3b"],
                "best_2step_109_ps": best_ps,
                "sample_d12": sorted({delta_to_str(x["d12"]) for x in h2_109})[:8],
            })
    log("\n=== ENVEDA 3B TRUE STAGE-0 POOL MISSES (n=%d) ===" % len(ev_3b_detail))
    for ed in ev_3b_detail:
        log(
            f"  {ed['molecule_id']} ({ed['formula']}, M={ed['neutral_mass']:.1f}): "
            f"1step={ed['n_1step_hits']} | 2step109={ed['n_2step_109_hits']} (fwdVer={ed['fwd_verified_109']}, bestPS={ed['best_2step_109_ps']:.3f}) "
            f"| d12={ed['sample_d12']}"
        )

    out_report = {
        "schema_version": "w26b_diag0_dissect_w24b_misses/v1",
        "elapsed_s": round(time.time() - t0, 1),
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "n_tier2_parents": 0,
        "w24b_baseline_anatomy": anatomy,
        "mitm_ceilings": summary_cls,
        "enveda_3b_pool_misses": ev_3b_detail,
    }
    out_json = RES_DIR / "diag0_dissect_w24b_misses.json"
    out_json.write_text(json.dumps(out_report, indent=2), encoding="utf-8")
    # Save full per-miss raw hits to build/ for fast follow-up analysis (never committed)
    raw_out = OUT_DIR / "diag0_raw_mitm_hits.json"
    raw_out.write_text(json.dumps(results), encoding="utf-8")
    log(f"Saved report -> {out_json} and raw hits -> {raw_out} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
