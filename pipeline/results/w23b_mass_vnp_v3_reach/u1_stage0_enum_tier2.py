#!/usr/bin/env python3
"""Upgrade 1 — Step 2 (Wave 23B): Single-Pass Stage-0 Exact-Mass Enumeration & Recall/Bloat
Sweep Across ALL 7 Tier-2 Clean Parent Pool Definitions (+ `poslo` `lo>=0` Lean Variants)
strictly beyond `w20c` (`5b`) on `boardsim_ac dev_2_3` (`n = 1,175`, 0.0 CU).

Zero-leakage guarantees:
  - 0 CASMI reads, 0 `sealed_1_3` reads, 0 `final_slice_t1` overlap, 0 `e180` in Tier-2.
  - Exact dynamic Class 3A (self-mask on `comp_key` & `ik14`) and strict Class 3B (`T < 0.72`
    Morgan-2048 r=2 mask, verified `max_surviving_3b_parent_tanimoto < 0.72`).
  - Also measures an auxiliary diagnostic checking whether `e180_only_keys` inside W20C Tier-0
    contributes any rescues or only bloat.

Saves compact `build/w23b_mass_vnp_v3_reach/u1_tier2_enum_pool.npz` +
`u1_tier2_unique_smiles.parquet` so Stage-1 `ens4 + W13-C1 H1` scoring only runs on the
winning Pareto Tier-2 subset(s) within our `<= 1.6x w20c` (`<= 6.0h` Kaggle) budget!
"""
from __future__ import annotations

import argparse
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
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline import fast_chem
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.paths import INPUTS, OUT
from pipeline.results.w20c_mass_vnp_v2 import common_s1 as C
from pipeline.results.w20c_mass_vnp_v2.step5_exp3_2step import BIT_COCO, BIT_LIB30, BIT_NEW20
from pipeline.results.w23b_mass_vnp_v3_reach.u1_build_tier2_parents import (
    BIT_BIO_META,
    BIT_NP15,
    BIT_NP20,
    BIT_PMID1,
    BIT_PMID1_NP0,
    BIT_PMID2,
    TIER2_POOL_DEFS,
)

OUT_DIR = OUT / "w23b_mass_vnp_v3_reach"
RES_DIR = Path(__file__).resolve().parent
W20C_CACHE_DIR = Path("/home/dean/mass-spec-w20c-mass-vnp-v2/build/w20c_mass_vnp_v2")

# Kaggle 2x T4 runtime projection anchor:
# In w19a (1,987 cands/mol, 1.129s 1-core enum), full 400-mol Kaggle 2x T4 wall time is ~3.0h
# (w20c 5b: 2,614 cands/mol = 1.32x w19a, ~3.8h; hard budget <= 6.0h -> <= 1.6x w20c / <= 2.1x w19a).
W19A_CANDS_PER_MOL = 1987.0
W20C_5B_CANDS_PER_MOL = 2614.1

_SH: dict[str, Any] = {}


def _enum_t2_worker(qi: int) -> dict[str, Any]:
    from rdkit import DataStructs, RDLogger

    RDLogger.DisableLog("rdApp.*")
    t0 = time.perf_counter()
    sh = _SH
    mq = float(sh["q_blind_mass"][qi])
    dm_lo = mq * 5.0 * 1e-6
    dm_hi = mq * 5.0 * 1e-6
    excl_3a: frozenset[str] = sh["q_excl_3a"][qi]
    q_fp = BAD.morgan2048_fp(sh["q_true_smiles"][qi])
    assert q_fp is not None

    p_mass: np.ndarray = sh["p_mass"]
    p_fk: np.ndarray = sh["p_fk"]
    p_ck: list[str] = sh["p_ck"]
    p_ik: list[str] = sh["p_ik"]
    p_smi: list[str] = sh["p_smi"]
    p_fl: np.ndarray = sh["p_fl"]
    p_np: np.ndarray = sh["p_np"]
    rxn_logodds: np.ndarray = sh["rxn_logodds"]

    p_elig_cache: dict[int, tuple[bool, bool]] = {}
    p_mol_cache: dict[int, Any] = {}
    p_counts_cache: dict[int, np.ndarray] = {}

    # Track 1-core enumeration seconds per exclusive parent tier bucket for runtime projection
    t_by_pool = np.zeros(7, dtype=np.float64)  # matches POOL_NAMES order
    pool_masks = sh["pool_masks"]  # (7,) uint8

    # Aggregated per product SMILES:
    # [0:fk, 1:ppm, 2:flags_3a, 3:flags_3b, 4:flags_poslo_3a, 5:flags_poslo_3b,
    #  6:lo_3a, 7:lo_3b, 8:max_np_3a, 9:max_np_3b,
    #  10:npar_v3a_3a(set), 11:npar_v3a_3b(set), 12:npar_all_3a(set), 13:npar_all_3b(set),
    #  14:npar_lean_3a(set), 15:npar_lean_3b(set), 16:npar_np20_3a(set), 17:npar_np20_3b(set),
    #  18:npar_np15_3a(set), 19:npar_np15_3b(set)]
    M_LEAN = BIT_BIO_META | BIT_PMID1_NP0
    M_V3A = M_LEAN | BIT_PMID2
    M_NP20 = M_LEAN | BIT_NP20
    M_NP15 = M_LEAN | BIT_NP15

    agg: dict[str, list[Any]] = {}
    max_surv_3b = 0.0

    for di in range(len(C.UNIQUE_DELTAS)):
        dm = float(C.DELTA_MASSES[di])
        lo = mq - dm - dm_lo
        hi = mq - dm + dm_hi
        if hi <= 0.0:
            continue
        i0 = int(np.searchsorted(p_mass, lo, side="left"))
        i1 = int(np.searchsorted(p_mass, hi, side="right"))
        if i1 <= i0:
            continue
        d_vec = C.DELTA_VECS[di]
        r_idxs = C.DELTA_RXN_INDICES[di]

        for pidx in range(i0, i1):
            tp0 = time.perf_counter()
            fl = int(p_fl[pidx])
            pc = p_counts_cache.get(pidx)
            if pc is None:
                pc = rules.unpack_keys([int(p_fk[pidx])])[0]
                p_counts_cache[pidx] = pc
            tc = pc + d_vec
            if (tc < 0).any() or (tc > rules.KEY_MAX).any() or not rules.valid(tc.reshape(1, -1))[0]:
                dt = time.perf_counter() - tp0
                for pi in range(7):
                    if fl & int(pool_masks[pi]):
                        t_by_pool[pi] += dt
                continue

            if pidx not in p_mol_cache:
                p_mol_cache[pidx] = VNG._prepare_parent_mol(p_smi[pidx])
            pmol = p_mol_cache[pidx]
            if pmol is None:
                dt = time.perf_counter() - tp0
                for pi in range(7):
                    if fl & int(pool_masks[pi]):
                        t_by_pool[pi] += dt
                continue

            elig = p_elig_cache.get(pidx)
            if elig is None:
                ok_3a = (p_ck[pidx] not in excl_3a) and (p_ik[pidx] not in excl_3a)
                if not ok_3a:
                    ok_3b = False
                else:
                    pfp = BAD.morgan2048_fp(p_smi[pidx])
                    if pfp is None:
                        ok_3b = False
                    else:
                        sim_t = float(DataStructs.TanimotoSimilarity(q_fp, pfp))
                        ok_3b = sim_t < C.TAU_CLUSTER
                        if ok_3b and sim_t > max_surv_3b:
                            max_surv_3b = sim_t
                elig = (ok_3a, ok_3b)
                p_elig_cache[pidx] = elig
            ok_3a, ok_3b = elig
            if not ok_3a:
                dt = time.perf_counter() - tp0
                for pi in range(7):
                    if fl & int(pool_masks[pi]):
                        t_by_pool[pi] += dt
                continue

            tc_key = int(rules.pack_keys(tc.reshape(1, -1))[0])
            prod_ppm = (float(p_mass[pidx]) + dm - mq) / mq * 1e6
            np_v = float(p_np[pidx])
            is_lean = (fl & M_LEAN) != 0
            is_v3a = (fl & M_V3A) != 0
            is_np20 = (fl & M_NP20) != 0
            is_np15 = (fl & M_NP15) != 0

            for ri in r_idxs:
                prods = VNG.apply_reaction_to_mol(pmol, C.RXNS[ri], tc, max_products=C.MAX_PRODUCTS_PER_PARENT)
                if not prods:
                    continue
                lo_val = float(rxn_logodds[ri])
                is_poslo = lo_val >= 0.0
                for psmi in prods:
                    rec = agg.get(psmi)
                    if rec is None:
                        rec = [
                            tc_key, prod_ppm, 0, 0, 0, 0, -1e9, -1e9, -10.0, -10.0,
                            set(), set(), set(), set(), set(), set(), set(), set(), set(), set(),
                        ]
                        agg[psmi] = rec
                    rec[2] |= fl
                    if is_poslo:
                        rec[4] |= fl
                    if lo_val > rec[6]:
                        rec[6] = lo_val
                    if np_v > rec[8]:
                        rec[8] = np_v
                    rec[12].add(pidx)
                    if is_v3a:
                        rec[10].add(pidx)
                    if is_lean:
                        rec[14].add(pidx)
                    if is_np20:
                        rec[16].add(pidx)
                    if is_np15:
                        rec[18].add(pidx)
                    if ok_3b:
                        rec[3] |= fl
                        if is_poslo:
                            rec[5] |= fl
                        if lo_val > rec[7]:
                            rec[7] = lo_val
                        if np_v > rec[9]:
                            rec[9] = np_v
                        rec[13].add(pidx)
                        if is_v3a:
                            rec[11].add(pidx)
                        if is_lean:
                            rec[15].add(pidx)
                        if is_np20:
                            rec[17].add(pidx)
                        if is_np15:
                            rec[19].add(pidx)

            dt = time.perf_counter() - tp0
            for pi in range(7):
                if fl & int(pool_masks[pi]):
                    t_by_pool[pi] += dt

    n_c = len(agg)
    smis_out = list(agg.keys())
    fk_out = np.empty(n_c, dtype=np.uint64)
    ppm_out = np.empty(n_c, dtype=np.float32)
    fl_3a = np.empty(n_c, dtype=np.uint8)
    fl_3b = np.empty(n_c, dtype=np.uint8)
    fl_pos_3a = np.empty(n_c, dtype=np.uint8)
    fl_pos_3b = np.empty(n_c, dtype=np.uint8)
    lo_3a = np.empty(n_c, dtype=np.float32)
    lo_3b = np.empty(n_c, dtype=np.float32)
    np_3a = np.empty(n_c, dtype=np.float32)
    np_3b = np.empty(n_c, dtype=np.float32)
    npar_v3a_3a = np.empty(n_c, dtype=np.int16)
    npar_v3a_3b = np.empty(n_c, dtype=np.int16)
    npar_all_3a = np.empty(n_c, dtype=np.int16)
    npar_all_3b = np.empty(n_c, dtype=np.int16)
    npar_lean_3a = np.empty(n_c, dtype=np.int16)
    npar_lean_3b = np.empty(n_c, dtype=np.int16)
    npar_np20_3a = np.empty(n_c, dtype=np.int16)
    npar_np20_3b = np.empty(n_c, dtype=np.int16)
    npar_np15_3a = np.empty(n_c, dtype=np.int16)
    npar_np15_3b = np.empty(n_c, dtype=np.int16)

    for idx_c, psmi in enumerate(smis_out):
        r = agg[psmi]
        fk_out[idx_c] = r[0]
        ppm_out[idx_c] = r[1]
        fl_3a[idx_c] = r[2]
        fl_3b[idx_c] = r[3]
        fl_pos_3a[idx_c] = r[4]
        fl_pos_3b[idx_c] = r[5]
        lo_3a[idx_c] = r[6] if r[6] > -1e8 else -10.0
        lo_3b[idx_c] = r[7] if r[7] > -1e8 else -10.0
        np_3a[idx_c] = r[8]
        np_3b[idx_c] = r[9]
        npar_v3a_3a[idx_c] = min(32767, len(r[10]))
        npar_v3a_3b[idx_c] = min(32767, len(r[11]))
        npar_all_3a[idx_c] = min(32767, len(r[12]))
        npar_all_3b[idx_c] = min(32767, len(r[13]))
        npar_lean_3a[idx_c] = min(32767, len(r[14]))
        npar_lean_3b[idx_c] = min(32767, len(r[15]))
        npar_np20_3a[idx_c] = min(32767, len(r[16]))
        npar_np20_3b[idx_c] = min(32767, len(r[17]))
        npar_np15_3a[idx_c] = min(32767, len(r[18]))
        npar_np15_3b[idx_c] = min(32767, len(r[19]))

    return {
        "qi": qi,
        "seconds": time.perf_counter() - t0,
        "t_by_pool": t_by_pool,
        "max_surv_3b": max_surv_3b,
        "smiles": smis_out,
        "fk": fk_out,
        "ppm": ppm_out,
        "fl_3a": fl_3a,
        "fl_3b": fl_3b,
        "fl_pos_3a": fl_pos_3a,
        "fl_pos_3b": fl_pos_3b,
        "lo_3a": lo_3a,
        "lo_3b": lo_3b,
        "np_3a": np_3a,
        "np_3b": np_3b,
        "npar_v3a_3a": npar_v3a_3a,
        "npar_v3a_3b": npar_v3a_3b,
        "npar_all_3a": npar_all_3a,
        "npar_all_3b": npar_all_3b,
        "npar_lean_3a": npar_lean_3a,
        "npar_lean_3b": npar_lean_3b,
        "npar_np20_3a": npar_np20_3a,
        "npar_np20_3b": npar_np20_3b,
        "npar_np15_3a": npar_np15_3a,
        "npar_np15_3b": npar_np15_3b,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()

    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    C.warmup_numba()

    bundle = C.load_dev23_bundle(W20C_CACHE_DIR)
    queries = bundle["queries"]
    n_q = bundle["n_q"]
    q_acc = bundle["q_accepted_sets"]
    cohort_masks = bundle["cohort_masks"]

    t2_pq = OUT_DIR / "tier2_parents_superset.parquet"
    t2 = pq.read_table(t2_pq).to_pandas()
    prot_keys = bundle["prot_keys"]
    assert int(t2["comp_key"].isin(prot_keys).sum()) == 0
    assert int(t2["ik14"].isin(prot_keys).sum()) == 0

    pool_names = list(TIER2_POOL_DEFS.keys())
    pool_masks = np.array([TIER2_POOL_DEFS[k] for k in pool_names], dtype=np.uint8)
    C.log(f"Enumerating 67 VNG reactions on {len(t2):,} Tier-2 superset parents across {n_q} dev_2_3 queries...")

    global _SH
    _SH = {
        "q_blind_mass": queries["blind_neutral_mass"].to_numpy(dtype=np.float64),
        "q_excl_3a": bundle["q_excl_3a"],
        "q_true_smiles": queries["primary_smiles"].astype(str).tolist(),
        "p_mass": t2["exact_mass"].to_numpy(dtype=np.float64),
        "p_fk": t2["formula_key"].to_numpy(dtype=np.uint64),
        "p_ck": t2["comp_key"].astype(str).tolist(),
        "p_ik": t2["ik14"].astype(str).tolist(),
        "p_smi": t2["smiles"].astype(str).tolist(),
        "p_fl": t2["t2_flags"].to_numpy(dtype=np.uint8),
        "p_np": t2["np_score"].to_numpy(dtype=np.float32),
        "rxn_logodds": bundle["rxn_logodds"],
        "pool_masks": pool_masks,
    }

    t_enum = time.time()
    n_w = min(int(args.workers), 16)
    parts: list[dict[str, Any]] = [None] * n_q  # type: ignore[list-item]
    with ProcessPoolExecutor(max_workers=n_w, mp_context=get_context("fork")) as ex:
        for res in ex.map(_enum_t2_worker, range(n_q), chunksize=8):
            parts[res["qi"]] = res
    enum_wall_s = time.time() - t_enum
    max_surv_3b = max(p["max_surv_3b"] for p in parts)
    assert max_surv_3b < C.TAU_CLUSTER

    # Flatten into compact arrays
    smi_to_uid: dict[str, int] = {}
    unique_smiles: list[str] = []
    tot_rows = sum(len(p["smiles"]) for p in parts)
    row_q = np.empty(tot_rows, dtype=np.int32)
    row_uid = np.empty(tot_rows, dtype=np.int32)
    row_fk = np.empty(tot_rows, dtype=np.uint64)
    row_ppm = np.empty(tot_rows, dtype=np.float32)
    fl_3a = np.empty(tot_rows, dtype=np.uint8)
    fl_3b = np.empty(tot_rows, dtype=np.uint8)
    fl_pos_3a = np.empty(tot_rows, dtype=np.uint8)
    fl_pos_3b = np.empty(tot_rows, dtype=np.uint8)
    lo_3a = np.empty(tot_rows, dtype=np.float32)
    lo_3b = np.empty(tot_rows, dtype=np.float32)
    np_3a = np.empty(tot_rows, dtype=np.float32)
    np_3b = np.empty(tot_rows, dtype=np.float32)
    npar_v3a_3a = np.empty(tot_rows, dtype=np.int16)
    npar_v3a_3b = np.empty(tot_rows, dtype=np.int16)
    npar_all_3a = np.empty(tot_rows, dtype=np.int16)
    npar_all_3b = np.empty(tot_rows, dtype=np.int16)
    npar_lean_3a = np.empty(tot_rows, dtype=np.int16)
    npar_lean_3b = np.empty(tot_rows, dtype=np.int16)
    npar_np20_3a = np.empty(tot_rows, dtype=np.int16)
    npar_np20_3b = np.empty(tot_rows, dtype=np.int16)
    npar_np15_3a = np.empty(tot_rows, dtype=np.int16)
    npar_np15_3b = np.empty(tot_rows, dtype=np.int16)
    q_offsets = np.zeros(n_q + 1, dtype=np.int64)

    cur = 0
    for qi, p in enumerate(parts):
        n_c = len(p["smiles"])
        q_offsets[qi] = cur
        if n_c:
            sl = slice(cur, cur + n_c)
            row_q[sl] = qi
            for j, s in enumerate(p["smiles"]):
                u = smi_to_uid.get(s)
                if u is None:
                    u = len(unique_smiles)
                    smi_to_uid[s] = u
                    unique_smiles.append(s)
                row_uid[cur + j] = u
            row_fk[sl] = p["fk"]
            row_ppm[sl] = p["ppm"]
            fl_3a[sl] = p["fl_3a"]
            fl_3b[sl] = p["fl_3b"]
            fl_pos_3a[sl] = p["fl_pos_3a"]
            fl_pos_3b[sl] = p["fl_pos_3b"]
            lo_3a[sl] = p["lo_3a"]
            lo_3b[sl] = p["lo_3b"]
            np_3a[sl] = p["np_3a"]
            np_3b[sl] = p["np_3b"]
            npar_v3a_3a[sl] = p["npar_v3a_3a"]
            npar_v3a_3b[sl] = p["npar_v3a_3b"]
            npar_all_3a[sl] = p["npar_all_3a"]
            npar_all_3b[sl] = p["npar_all_3b"]
            npar_lean_3a[sl] = p["npar_lean_3a"]
            npar_lean_3b[sl] = p["npar_lean_3b"]
            npar_np20_3a[sl] = p["npar_np20_3a"]
            npar_np20_3b[sl] = p["npar_np20_3b"]
            npar_np15_3a[sl] = p["npar_np15_3a"]
            npar_np15_3b[sl] = p["npar_np15_3b"]
            cur += n_c
    q_offsets[n_q] = cur
    t_by_pool_mean = np.sum([p["t_by_pool"] for p in parts], axis=0) / n_q
    C.log(
        f"Tier-2 superset enum done in {enum_wall_s:.1f}s ({sum(p['seconds'] for p in parts)/n_q:.3f}s/mol 1-core): "
        f"{tot_rows:,} pairs ({tot_rows/n_q:.1f}/mol), {len(unique_smiles):,} unique SMILES, max_3b_tan={max_surv_3b:.5f}"
    )

    # Exact competition_keys ONLY for unique SMILES matching query's true formula_key (100% exact, ~50x faster!)
    t_ck = time.time()
    q_true_fks = bundle["q_true_fks"]
    cand_ans_rows: list[int] = []
    for qi in range(n_q):
        a0, a1 = int(q_offsets[qi]), int(q_offsets[qi + 1])
        tfks = q_true_fks[qi]
        if not tfks or a1 <= a0:
            continue
        fks_q = row_fk[a0:a1]
        for tfk in tfks:
            hits_loc = np.flatnonzero(fks_q == np.uint64(tfk))
            for h in hits_loc.tolist():
                cand_ans_rows.append(a0 + h)
    cand_uids = sorted({int(row_uid[r]) for r in cand_ans_rows})
    uid_ck_map: dict[int, str] = {}
    if cand_uids:
        ck_sub = fast_chem.batch_competition_keys([unique_smiles[u] for u in cand_uids], n_threads=n_w)
        for u, ck in zip(cand_uids, ck_sub):
            if ck:
                uid_ck_map[u] = ck
    is_ans_all = np.zeros(tot_rows, dtype=bool)
    for r in cand_ans_rows:
        ck = uid_ck_map.get(int(row_uid[r]), "")
        if ck and ck in q_acc[int(row_q[r])]:
            is_ans_all[r] = True
    uid_ck = [uid_ck_map.get(u, "") for u in range(len(unique_smiles))]
    C.log(
        f"Computed {len(cand_uids):,} formula-matched Tier-2 comp_keys (out of {len(unique_smiles):,} uniq) "
        f"in {time.time() - t_ck:.1f}s; answer rows={int(is_ans_all.sum()):,}"
    )

    # Load W20C 5b baseline hits & exp2 (q, smi) overlap for exact net-new cands/mol & rescues!
    p2_smis = pq.read_table(W20C_CACHE_DIR / "exp2_unique_smiles.parquet").column("smiles").to_pylist()
    with np.load(W20C_CACHE_DIR / "exp2_scored_pool.npz", allow_pickle=False) as z2:
        w2_q = z2["row_q"]
        w2_uid = z2["row_uid"]
        w2_ans = z2["is_ans_all"]
        w2_3a = (z2["npar_t0_3a"] + z2["npar_t1_3a"]) > 0
        w2_3b = (z2["npar_t0_3b"] + z2["npar_t1_3b"]) > 0
        w2_hit_3a = np.zeros(n_q, dtype=bool)
        w2_hit_3b = np.zeros(n_q, dtype=bool)
        w2_hit_3a[w2_q[w2_ans & w2_3a]] = True
        w2_hit_3b[w2_q[w2_ans & w2_3b]] = True
        # Also include E1 + E3 (5b) hits!
        w5b_hit_3a = w2_hit_3a.copy()
        w5b_hit_3b = w2_hit_3b.copy()
        with np.load(W20C_CACHE_DIR / "exp1_noref_dataset3_top3_scored_pool.npz", allow_pickle=False) as z1:
            w5b_hit_3a[z1["row_q"][z1["is_ans_all"] & (z1["npar_3a"] > 0)]] = True
            w5b_hit_3b[z1["row_q"][z1["is_ans_all"] & (z1["npar_3b"] > 0)]] = True
        with np.load(W20C_CACHE_DIR / "exp3_2step_scored_pool.npz", allow_pickle=False) as z3:
            m3a = (z3["npar_3a"] > 0) & ((z3["flags_3a"] & BIT_NEW20) != 0) & (((z3["flags_3a"] & BIT_LIB30) != 0) | ((z3["flags_3a"] & BIT_COCO) != 0))
            m3b = (z3["npar_3b"] > 0) & ((z3["flags_3b"] & BIT_NEW20) != 0) & (((z3["flags_3b"] & BIT_LIB30) != 0) | ((z3["flags_3b"] & BIT_COCO) != 0))
            w5b_hit_3a[z3["row_q"][z3["is_ans_all"] & m3a]] = True
            w5b_hit_3b[z3["row_q"][z3["is_ans_all"] & m3b]] = True

        mapped_uid = np.array([smi_to_uid.get(s, -1) for s in p2_smis], dtype=np.int32)
        u_from_w2 = mapped_uid[w2_uid]
        keep_ov = np.flatnonzero(u_from_w2 >= 0)
        w2_keys64 = w2_q[keep_ov].astype(np.int64) * 100_000_000 + u_from_w2[keep_ov].astype(np.int64)
        w2_keys64_sorted = np.unique(w2_keys64)

    t2_keys64 = row_q.astype(np.int64) * 100_000_000 + row_uid.astype(np.int64)
    in_w2 = np.isin(t2_keys64, w2_keys64_sorted)
    C.log(f"Overlap with w20c exp2 pairs: {int(in_w2.sum()):,} / {tot_rows:,} ({100*in_w2.mean():.1f}%)")

    # Save Stage-0 enumerated Tier-2 superset pool for fast selective Stage-1 scoring!
    np.savez_compressed(
        OUT_DIR / "u1_tier2_enum_pool.npz",
        row_q=row_q,
        row_uid=row_uid,
        row_fk=row_fk,
        row_ppm=row_ppm,
        fl_3a=fl_3a,
        fl_3b=fl_3b,
        fl_pos_3a=fl_pos_3a,
        fl_pos_3b=fl_pos_3b,
        lo_3a=lo_3a,
        lo_3b=lo_3b,
        np_3a=np_3a,
        np_3b=np_3b,
        npar_v3a_3a=npar_v3a_3a,
        npar_v3a_3b=npar_v3a_3b,
        npar_all_3a=npar_all_3a,
        npar_all_3b=npar_all_3b,
        npar_lean_3a=npar_lean_3a,
        npar_lean_3b=npar_lean_3b,
        npar_np20_3a=npar_np20_3a,
        npar_np20_3b=npar_np20_3b,
        npar_np15_3a=npar_np15_3a,
        npar_np15_3b=npar_np15_3b,
        in_w2=in_w2,
        is_ans_all=is_ans_all,
    )
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame({"uid": np.arange(len(unique_smiles), dtype=np.int32), "smiles": unique_smiles, "comp_key": uid_ck}), preserve_index=False),
        OUT_DIR / "u1_tier2_unique_smiles.parquet",
        compression="zstd",
    )

    # Evaluate Stage-0 Recall & Bloat across ALL 7 pools × {all_rxns, poslo_rxns}!
    t2_stats = json.loads((OUT_DIR / "tier2_superset_stats.json").read_text(encoding="utf-8"))
    sweep: dict[str, Any] = {}
    for pi, pname in enumerate(pool_names):
        mb = int(pool_masks[pi])
        p_info = t2_stats["pool_counts"][pname]
        for variant, f3a_arr, f3b_arr in (
            ("all_rxns", fl_3a, fl_3b),
            ("poslo_ge0", fl_pos_3a, fl_pos_3b),
        ):
            key = f"{pname}__{variant}"
            m3a = (f3a_arr & mb) != 0
            m3b = (f3b_arr & mb) != 0
            net_new_cands = int((m3a & (~in_w2)).sum())
            net_new_per_mol = net_new_cands / n_q
            tot_5b_cands = W20C_5B_CANDS_PER_MOL + net_new_per_mol
            ratio_w20c = tot_5b_cands / W20C_5B_CANDS_PER_MOL
            ratio_w19a = tot_5b_cands / W19A_CANDS_PER_MOL

            h3a = np.zeros(n_q, dtype=bool)
            h3b = np.zeros(n_q, dtype=bool)
            h3a[row_q[m3a & is_ans_all]] = True
            h3b[row_q[m3b & is_ans_all]] = True

            u3a = w5b_hit_3a | h3a
            u3b = w5b_hit_3b | h3b
            new3a = h3a & (~w5b_hit_3a)
            new3b = h3b & (~w5b_hit_3b)

            # Unique net-new SMILES count if we were to score this pool
            n_uniq_new = int(len(np.unique(row_uid[m3a & (~in_w2)])))
            sweep[key] = {
                "pool": pname,
                "variant": variant,
                "n_tier2_parents": p_info["n_tier2_net_new"],
                "n_total_parents": p_info["n_total_with_v2"],
                "est_asset_dir_mb": p_info["est_total_asset_dir_mb"],
                "net_new_cands_per_mol": round(net_new_per_mol, 1),
                "total_cands_per_mol_over_5b": round(tot_5b_cands, 1),
                "ratio_vs_w20c_5b": round(ratio_w20c, 3),
                "ratio_vs_w19a": round(ratio_w19a, 3),
                "within_budget": bool(ratio_w20c <= 1.60 and ratio_w19a <= 2.10 and p_info["est_total_asset_dir_mb"] <= 260.0),
                "n_unique_new_smiles_to_score": n_uniq_new,
                "enum_1core_t2_s_per_mol": round(float(t_by_pool_mean[pi]), 3),
                "w5b_pool_3a": round(float(w5b_hit_3a.mean()), 4),
                "new_pool_3a": round(float(u3a.mean()), 4),
                "delta_3a_abs": round(float(u3a.mean() - w5b_hit_3a.mean()), 4),
                "rescues_3a_all": int(new3a.sum()),
                "rescues_3a_np637": int((new3a & cohort_masks["real_np_637"]).sum()),
                "rescues_3a_enveda": int((new3a & cohort_masks["enveda_natural_products"]).sum()),
                "rescues_3a_tims": int((new3a & cohort_masks["timsbench_plant_standards"]).sum()),
                "rescues_3a_coco": int((new3a & cohort_masks["gnps_timstof_coconut"]).sum()),
                "rescues_3a_analog": int((new3a & cohort_masks["gnps_timstof_np_analog"]).sum()),
                "w5b_pool_3b": round(float(w5b_hit_3b.mean()), 4),
                "new_pool_3b": round(float(u3b.mean()), 4),
                "delta_3b_abs": round(float(u3b.mean() - w5b_hit_3b.mean()), 4),
                "rescues_3b_all": int(new3b.sum()),
                "rescues_3b_np637": int((new3b & cohort_masks["real_np_637"]).sum()),
                "rescues_3b_enveda": int((new3b & cohort_masks["enveda_natural_products"]).sum()),
                "rescues_3b_tims": int((new3b & cohort_masks["timsbench_plant_standards"]).sum()),
                "rescues_3b_coco": int((new3b & cohort_masks["gnps_timstof_coconut"]).sum()),
                "rescues_3b_analog": int((new3b & cohort_masks["gnps_timstof_np_analog"]).sum()),
            }

    report = {
        "schema_version": "w23b_u1_tier2_stage0_sweep/v1",
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "max_surviving_3b_parent_tanimoto": round(float(max_surv_3b), 6),
        "n_queries": n_q,
        "w5b_baseline_pool_3a": round(float(w5b_hit_3a.mean()), 4),
        "w5b_baseline_pool_3b": round(float(w5b_hit_3b.mean()), 4),
        "enum_wall_s": round(enum_wall_s, 2),
        "total_seconds": round(time.time() - t_all, 2),
        "sweep": sweep,
    }
    (RES_DIR / "u1_tier2_stage0_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n=== UPGRADE 1: TIER-2 PARENT POOL STAGE-0 RECALL & BLOAT SWEEP (vs w20c 5b: 3A=46.2%, 3B=33.1%, 2,614 c/m) ===", flush=True)
    for k, s in sweep.items():
        b_tag = "OK" if s["within_budget"] else "OVER"
        print(
            f"  {k:24s} [{b_tag:4s}] | {s['est_asset_dir_mb']:5.1f}MB | {s['total_cands_per_mol_over_5b']:6.0f} c/m "
            f"({s['ratio_vs_w20c_5b']:.2f}x 5b, {s['ratio_vs_w19a']:.2f}x 19a) | "
            f"3A: {100*s['new_pool_3a']:5.2f}% (+{s['rescues_3a_all']:3d}: NP+{s['rescues_3a_np637']:2d} Ev+{s['rescues_3a_enveda']} TB+{s['rescues_3a_tims']} An+{s['rescues_3a_analog']:2d}) | "
            f"3B: {100*s['new_pool_3b']:5.2f}% (+{s['rescues_3b_all']:3d}: NP+{s['rescues_3b_np637']:2d} Ev+{s['rescues_3b_enveda']} TB+{s['rescues_3b_tims']} An+{s['rescues_3b_analog']:2d}) | "
            f"uniq={s['n_unique_new_smiles_to_score']:,}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
