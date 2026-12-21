#!/usr/bin/env python3
"""Upgrade 2 — Step 2 (Wave 23B): Enumerate & Score All 79 Net-New NP Biochemical Reactions
on `P_v2` (`1,113,305` Clean Parents) across `boardsim_ac dev_2_3` (`n = 1,175`, 0.0 CU).

Zero-leakage & exact W20C parity:
  - Uses exact W20C `dev_2_3` blind query caches (`queries_dev23.parquet`, `query_consensus.npz`,
    `query_ens4_embs.npz`, `query_w13c1_h1.npz`).
  - Exact dynamic Class 3A (self-exclusion on `comp_key` & `ik14`) and strict Class 3B
    (`T < 0.72` Morgan-2048 r=2 exclusion, verified `max_surviving_3b_parent_tanimoto < 0.72`).
  - Records **per-reaction** net-new Stage-0 recall (C3A & C3B across ALL, NP-637, Enveda,
    TIMS Bench, GNPS-COCO, GNPS-Analog) and net-new `cands/mol` strictly beyond `w20c` (`5b`),
    PLUS tracks reaction-group bitmasks per `(q, smi)` so downstream Stage-1 fusion can ablate
    clean unsupervised reaction subsets (e.g., `U2_poslo`, `U2_hits5`, `U2_all79`, `U2_compact`)!
  - Reuses cached `ens4` + `W13-C1 H1` scores from W20C's `exp2_scored_pool.npz` whenever a
    `(q, smi)` already exists, and scores ONLY net-new unique SMILES!
"""
from __future__ import annotations

import argparse
from collections import defaultdict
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
from pipeline.results.w23b_mass_vnp_v3_reach.u2_reactions_catalog import NEW_NP_REACTIONS

OUT_DIR = OUT / "w23b_mass_vnp_v3_reach"
RES_DIR = Path(__file__).resolve().parent
W20C_CACHE_DIR = Path("/home/dean/mass-spec-w20c-mass-vnp-v2/build/w20c_mass_vnp_v2")
V2_PARENTS_PQ = INPUTS / "w20c_mass_vnp_v2" / "clean_parents.parquet"

_SH: dict[str, Any] = {}


def _build_rxn_delta_index(rxns):
    by_delta: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for i, r in enumerate(rxns):
        by_delta[r.delta].append(i)
    u_deltas = list(by_delta.keys())
    d_vecs = [np.asarray(d, dtype=np.int64) for d in u_deltas]
    d_masses = np.array([float(np.asarray(d, dtype=np.float64) @ rules.MASSES) for d in u_deltas], dtype=np.float64)
    d_ridxs = [by_delta[d] for d in u_deltas]
    return u_deltas, d_vecs, d_masses, d_ridxs


def _enum_u2_worker(qi: int) -> dict[str, Any]:
    from rdkit import DataStructs, RDLogger

    RDLogger.DisableLog("rdApp.*")
    t0 = time.perf_counter()
    sh = _SH
    mq = float(sh["q_blind_mass"][qi])
    dm_lo = mq * float(sh["ppm_lo"]) * 1e-6
    dm_hi = mq * float(sh["ppm_hi"]) * 1e-6
    excl_3a: frozenset[str] = sh["q_excl_3a"][qi]
    q_fp = BAD.morgan2048_fp(sh["q_true_smiles"][qi])
    assert q_fp is not None

    p_mass: np.ndarray = sh["p_mass"]
    p_fk: np.ndarray = sh["p_fk"]
    p_ck: list[str] = sh["p_ck"]
    p_ik: list[str] = sh["p_ik"]
    p_smi: list[str] = sh["p_smi"]
    p_tier: np.ndarray = sh["p_tier"]
    p_lib_kidx: np.ndarray = sh["p_lib_kidx"]
    q_cons = sh["q_cons"]
    l_cons = sh["l_cons"]

    rxns = sh["rxns"]
    d_vecs = sh["d_vecs"]
    d_masses = sh["d_masses"]
    d_ridxs = sh["d_ridxs"]
    rxn_lo: np.ndarray = sh["rxn_lo"]
    rxn_gmask: np.ndarray = sh["rxn_gmask"]
    n_rxn = len(rxns)

    p_elig_cache: dict[int, tuple[bool, bool]] = {}
    p_modcos_cache: dict[int, float] = {}
    p_mol_cache: dict[int, Any] = {}
    p_counts_cache: dict[int, np.ndarray] = {}

    # Per-reaction candidate sets for exact per-reaction net-new recall/bloat accounting
    per_rxn_3a: list[set[str]] = [set() for _ in range(n_rxn)]
    per_rxn_3b: list[set[str]] = [set() for _ in range(n_rxn)]
    per_rxn_s = np.zeros(n_rxn, dtype=np.float64)

    # Aggregated per product SMILES:
    # [0:fk, 1:ppm, 2:par_t0_3a, 3:par_t0_3b, 4:par_t1_3a, 5:par_t1_3b,
    #  6:ps_3a, 7:ps_3b, 8:lo_3a, 9:lo_3b, 10:gmask_3a, 11:gmask_3b, 12:best_ri_3a, 13:best_ri_3b]
    agg: dict[str, list[Any]] = {}
    max_surv_3b = 0.0

    for di in range(len(d_masses)):
        dm = float(d_masses[di])
        lo = mq - dm - dm_lo
        hi = mq - dm + dm_hi
        if hi <= 0.0:
            continue
        i0 = int(np.searchsorted(p_mass, lo, side="left"))
        i1 = int(np.searchsorted(p_mass, hi, side="right"))
        if i1 <= i0:
            continue
        d_vec = d_vecs[di]
        r_idxs = d_ridxs[di]

        for pidx in range(i0, i1):
            pc = p_counts_cache.get(pidx)
            if pc is None:
                pc = rules.unpack_keys([int(p_fk[pidx])])[0]
                p_counts_cache[pidx] = pc
            tc = pc + d_vec
            if (tc < 0).any() or (tc > rules.KEY_MAX).any():
                continue
            if not rules.valid(tc.reshape(1, -1))[0]:
                continue

            if pidx not in p_mol_cache:
                p_mol_cache[pidx] = VNG._prepare_parent_mol(p_smi[pidx])
            pmol = p_mol_cache[pidx]
            if pmol is None:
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
                continue

            tier = int(p_tier[pidx])
            tc_key = int(rules.pack_keys(tc.reshape(1, -1))[0])
            prod_ppm = (float(p_mass[pidx]) + dm - mq) / mq * 1e6
            ps_val: float | None = None if tier == 0 else 0.0

            for ri in r_idxs:
                tr0 = time.perf_counter()
                prods = VNG.apply_reaction_to_mol(pmol, rxns[ri], tc, max_products=rxns[ri].max_products_per_parent)
                per_rxn_s[ri] += time.perf_counter() - tr0
                if not prods:
                    continue
                if ps_val is None:
                    if pidx in p_modcos_cache:
                        ps_val = p_modcos_cache[pidx]
                    else:
                        lk = int(p_lib_kidx[pidx])
                        ps_val = C.ps_modcos_query_vs_lib(qi, lk, q_cons, l_cons) if lk >= 0 else 0.0
                        p_modcos_cache[pidx] = ps_val

                lo_val = float(rxn_lo[ri])
                gm = int(rxn_gmask[ri])
                s3a = per_rxn_3a[ri]
                s3b = per_rxn_3b[ri]
                for psmi in prods:
                    s3a.add(psmi)
                    if ok_3b:
                        s3b.add(psmi)
                    rec = agg.get(psmi)
                    if rec is None:
                        rec = [tc_key, prod_ppm, set(), set(), set(), set(), 0.0, 0.0, -1e9, -1e9, 0, 0, -1, -1]
                        agg[psmi] = rec
                    rec[10] |= gm
                    if lo_val > rec[8]:
                        rec[8] = lo_val
                        rec[12] = ri
                    if tier == 0:
                        rec[2].add(pidx)
                        if ps_val > rec[6]:
                            rec[6] = ps_val
                        if ok_3b:
                            rec[3].add(pidx)
                            if ps_val > rec[7]:
                                rec[7] = ps_val
                    else:
                        rec[4].add(pidx)
                        if ok_3b:
                            rec[5].add(pidx)
                    if ok_3b:
                        rec[11] |= gm
                        if lo_val > rec[9]:
                            rec[9] = lo_val
                            rec[13] = ri

    n_c = len(agg)
    smis_out = list(agg.keys())
    fk_out = np.empty(n_c, dtype=np.uint64)
    ppm_out = np.empty(n_c, dtype=np.float32)
    nt0_3a = np.empty(n_c, dtype=np.int16)
    nt0_3b = np.empty(n_c, dtype=np.int16)
    nt1_3a = np.empty(n_c, dtype=np.int16)
    nt1_3b = np.empty(n_c, dtype=np.int16)
    ps_3a = np.empty(n_c, dtype=np.float32)
    ps_3b = np.empty(n_c, dtype=np.float32)
    lo_3a = np.empty(n_c, dtype=np.float32)
    lo_3b = np.empty(n_c, dtype=np.float32)
    gm_3a = np.empty(n_c, dtype=np.uint16)
    gm_3b = np.empty(n_c, dtype=np.uint16)
    bri_3a = np.empty(n_c, dtype=np.int16)
    bri_3b = np.empty(n_c, dtype=np.int16)

    for idx_c, psmi in enumerate(smis_out):
        r = agg[psmi]
        fk_out[idx_c] = r[0]
        ppm_out[idx_c] = r[1]
        nt0_3a[idx_c] = min(32767, len(r[2]))
        nt0_3b[idx_c] = min(32767, len(r[3]))
        nt1_3a[idx_c] = min(32767, len(r[4]))
        nt1_3b[idx_c] = min(32767, len(r[5]))
        ps_3a[idx_c] = r[6]
        ps_3b[idx_c] = r[7]
        lo_3a[idx_c] = r[8] if r[8] > -1e8 else -10.0
        lo_3b[idx_c] = r[9] if r[9] > -1e8 else -10.0
        gm_3a[idx_c] = r[10]
        gm_3b[idx_c] = r[11]
        bri_3a[idx_c] = r[12]
        bri_3b[idx_c] = r[13]

    # Store per-reaction counts & lists of produced SMILES only if small? Better: map psmi -> local index!
    smi_to_loc = {s: i for i, s in enumerate(smis_out)}
    rxn_loc_3a = [np.array([smi_to_loc[s] for s in per_rxn_3a[ri]], dtype=np.int32) for ri in range(n_rxn)]
    rxn_loc_3b = [np.array([smi_to_loc[s] for s in per_rxn_3b[ri]], dtype=np.int32) for ri in range(n_rxn)]

    return {
        "qi": qi,
        "seconds": time.perf_counter() - t0,
        "per_rxn_s": per_rxn_s,
        "max_surv_3b": max_surv_3b,
        "smiles": smis_out,
        "fk": fk_out,
        "ppm": ppm_out,
        "nt0_3a": nt0_3a,
        "nt0_3b": nt0_3b,
        "nt1_3a": nt1_3a,
        "nt1_3b": nt1_3b,
        "ps_3a": ps_3a,
        "ps_3b": ps_3b,
        "lo_3a": lo_3a,
        "lo_3b": lo_3b,
        "gm_3a": gm_3a,
        "gm_3b": gm_3b,
        "bri_3a": bri_3a,
        "bri_3b": bri_3b,
        "rxn_loc_3a": rxn_loc_3a,
        "rxn_loc_3b": rxn_loc_3b,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--torch-threads", type=int, default=14)
    args = ap.parse_args()

    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    C.warmup_numba()

    bundle = C.load_dev23_bundle(W20C_CACHE_DIR)
    queries = bundle["queries"]
    n_q = bundle["n_q"]
    q_acc = bundle["q_accepted_sets"]
    cohort_masks = bundle["cohort_masks"]

    # Load unsupervised COCONUT log-odds for all 79 new reactions
    u2_lo_data = json.loads((OUT_DIR / "u2_rxn_logodds.json").read_text(encoding="utf-8"))
    rxns = list(NEW_NP_REACTIONS)
    rxn_lo = np.array([float(u2_lo_data["new_logodds"][r.name]) for r in rxns], dtype=np.float64)
    rxn_meta = u2_lo_data["new_reactions"]

    # Unsupervised reaction group bitmasks (ZERO eval reads used to define these!)
    # bit 0: ALL 79 new reactions
    # bit 1: unsupervised COCONUT hits >= 1 (any empirical COCONUT evidence)
    # bit 2: unsupervised COCONUT logodds >= 0.0 AND hits >= 1 (high-precision deacylations/chain/halogens/etc.)
    # bit 3: unsupervised COCONUT hits >= 5 OR (lo >= 1.5 AND hits >= 2)
    # bit 4: curated NP core (phenolic/aliph acylation + glycosides + chain_elongate_c2 + geranyl + heteroatom + aa_conj with hits >= 1)
    # bit 5: ultra-lean positive-lo (lo >= 1.0 AND hits >= 2)
    # bit 6: hits >= 2 (broader empirical evidence)
    # bit 7: hits >= 1 AND (lo >= -3.5) (excludes ultra-noisy high-branching 0/1-hit reactions)
    rxn_gmask = np.zeros(len(rxns), dtype=np.uint16)
    for ri, r in enumerate(rxns):
        m = rxn_meta[r.name]
        hits = int(m["n_coco_hits"])
        lo = float(m["logodds"])
        gm = 1 << 0
        if hits >= 1:
            gm |= 1 << 1
        if hits >= 1 and lo >= 0.0:
            gm |= 1 << 2
        if hits >= 5 or (lo >= 1.5 and hits >= 2):
            gm |= 1 << 3
        if hits >= 1 and r.category in ("phenolic_acylation", "aliph_acylation", "glycosylation_ext", "chain_ext", "terpene_ext", "heteroatom_ext", "aa_conjugation"):
            gm |= 1 << 4
        if hits >= 2 and lo >= 1.0:
            gm |= 1 << 5
        if hits >= 2:
            gm |= 1 << 6
        if hits >= 1 and lo >= -3.5:
            gm |= 1 << 7
        rxn_gmask[ri] = gm

    # Load P_v2 clean_parents.parquet (exact 1.11M parents)
    parents = pq.read_table(V2_PARENTS_PQ).to_pandas()
    assert len(parents) == 1113305
    p_ck = parents["comp_key"].astype(str).tolist()
    p_ik = parents["ik14"].astype(str).tolist()
    p_smi = parents["smiles"].astype(str).tolist()
    p_mass = parents["exact_mass"].to_numpy(dtype=np.float64)
    p_fk = parents["formula_key"].to_numpy(dtype=np.uint64)
    p_tier = parents["parent_tier"].to_numpy(dtype=np.int8)
    lib_map = bundle["lib_ck_to_idx"]
    p_lib_kidx = np.array([lib_map.get(ck, -1) if t == 0 else -1 for ck, t in zip(p_ck, p_tier)], dtype=np.int32)

    u_deltas, d_vecs, d_masses, d_ridxs = _build_rxn_delta_index(rxns)
    C.log(f"Enumerating {len(rxns)} new NP reactions ({len(u_deltas)} deltas) on 1.11M P_v2 parents across {n_q} queries...")

    global _SH
    _SH = {
        "q_blind_mass": queries["blind_neutral_mass"].to_numpy(dtype=np.float64),
        "q_excl_3a": bundle["q_excl_3a"],
        "q_true_smiles": queries["primary_smiles"].astype(str).tolist(),
        "ppm_lo": 5.0,
        "ppm_hi": 5.0,
        "p_mass": p_mass,
        "p_fk": p_fk,
        "p_ck": p_ck,
        "p_ik": p_ik,
        "p_smi": p_smi,
        "p_tier": p_tier,
        "p_lib_kidx": p_lib_kidx,
        "q_cons": bundle["q_cons"],
        "l_cons": bundle["l_cons"],
        "rxns": rxns,
        "d_vecs": d_vecs,
        "d_masses": d_masses,
        "d_ridxs": d_ridxs,
        "rxn_lo": rxn_lo,
        "rxn_gmask": rxn_gmask,
    }

    t_enum = time.time()
    n_w = min(int(args.workers), 16)
    parts: list[dict[str, Any]] = [None] * n_q  # type: ignore[list-item]
    with ProcessPoolExecutor(max_workers=n_w, mp_context=get_context("fork")) as ex:
        for res in ex.map(_enum_u2_worker, range(n_q), chunksize=8):
            parts[res["qi"]] = res
    enum_wall_s = time.time() - t_enum
    max_surv_3b = max(p["max_surv_3b"] for p in parts)
    assert max_surv_3b < C.TAU_CLUSTER, f"3B Tanimoto violation: {max_surv_3b}"

    # Build global unique SMILES registry and compute exact competition_keys
    smi_to_uid: dict[str, int] = {}
    unique_smiles: list[str] = []
    tot_rows = sum(len(p["smiles"]) for p in parts)
    row_q = np.empty(tot_rows, dtype=np.int32)
    row_uid = np.empty(tot_rows, dtype=np.int32)
    row_fk = np.empty(tot_rows, dtype=np.uint64)
    row_ppm = np.empty(tot_rows, dtype=np.float32)
    row_nt0_3a = np.empty(tot_rows, dtype=np.int16)
    row_nt0_3b = np.empty(tot_rows, dtype=np.int16)
    row_nt1_3a = np.empty(tot_rows, dtype=np.int16)
    row_nt1_3b = np.empty(tot_rows, dtype=np.int16)
    row_ps_3a = np.empty(tot_rows, dtype=np.float32)
    row_ps_3b = np.empty(tot_rows, dtype=np.float32)
    row_lo_3a = np.empty(tot_rows, dtype=np.float32)
    row_lo_3b = np.empty(tot_rows, dtype=np.float32)
    row_gm_3a = np.empty(tot_rows, dtype=np.uint16)
    row_gm_3b = np.empty(tot_rows, dtype=np.uint16)
    row_bri_3a = np.empty(tot_rows, dtype=np.int16)
    row_bri_3b = np.empty(tot_rows, dtype=np.int16)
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
            row_nt0_3a[sl] = p["nt0_3a"]
            row_nt0_3b[sl] = p["nt0_3b"]
            row_nt1_3a[sl] = p["nt1_3a"]
            row_nt1_3b[sl] = p["nt1_3b"]
            row_ps_3a[sl] = p["ps_3a"]
            row_ps_3b[sl] = p["ps_3b"]
            row_lo_3a[sl] = p["lo_3a"]
            row_lo_3b[sl] = p["lo_3b"]
            row_gm_3a[sl] = p["gm_3a"]
            row_gm_3b[sl] = p["gm_3b"]
            row_bri_3a[sl] = p["bri_3a"]
            row_bri_3b[sl] = p["bri_3b"]
            cur += n_c
    q_offsets[n_q] = cur
    C.log(
        f"U2 enum done in {enum_wall_s:.1f}s ({sum(p['seconds'] for p in parts)/n_q:.3f}s/mol 1-core): "
        f"{tot_rows:,} pairs ({tot_rows/n_q:.1f}/mol), {len(unique_smiles):,} unique SMILES, max_3b_tan={max_surv_3b:.5f}"
    )

    # Compute exact competition_keys for all unique U2 SMILES to identify exact answers & compare vs w20c!
    t_ck = time.time()
    ck_list = fast_chem.batch_competition_keys(unique_smiles, n_threads=n_w)
    uid_ck = [ck if ck else "" for ck in ck_list]
    is_ans_all = np.zeros(tot_rows, dtype=bool)
    for qi in range(n_q):
        a0, a1 = int(q_offsets[qi]), int(q_offsets[qi + 1])
        acc = q_acc[qi]
        for r in range(a0, a1):
            if uid_ck[row_uid[r]] in acc:
                is_ans_all[r] = True
    C.log(f"Computed {len(uid_ck):,} U2 comp_keys in {time.time() - t_ck:.1f}s; answer rows={int(is_ans_all.sum()):,}")

    # Load W20C 5b baseline hit sets per query (3a & 3b) to measure STRICTLY NET-NEW rescues per reaction!
    p2_smis = pq.read_table(W20C_CACHE_DIR / "exp2_unique_smiles.parquet").column("smiles").to_pylist()
    with np.load(W20C_CACHE_DIR / "exp2_scored_pool.npz", allow_pickle=False) as z2:
        w2_q = z2["row_q"]
        w2_uid = z2["row_uid"]
        w2_ans = z2["is_ans_all"]
        w2_3a = (z2["npar_t0_3a"] + z2["npar_t1_3a"]) > 0
        w2_3b = (z2["npar_t0_3b"] + z2["npar_t1_3b"]) > 0
        w2_e4 = z2["raw_ens4_ckpt"]
        w2_h1 = z2["raw_h1"]

        w2_hit_3a = np.zeros(n_q, dtype=bool)
        w2_hit_3b = np.zeros(n_q, dtype=bool)
        w2_hit_3a[w2_q[w2_ans & w2_3a]] = True
        w2_hit_3b[w2_q[w2_ans & w2_3b]] = True

        # Also include E1 & E3 hits from w20c 5b so "net-new vs w20c 5b" is strictly exact!
        with np.load(W20C_CACHE_DIR / "exp1_noref_dataset3_top3_scored_pool.npz", allow_pickle=False) as z1:
            w2_hit_3a[z1["row_q"][z1["is_ans_all"] & (z1["npar_3a"] > 0)]] = True
            w2_hit_3b[z1["row_q"][z1["is_ans_all"] & (z1["npar_3b"] > 0)]] = True
        with np.load(W20C_CACHE_DIR / "exp3_2step_scored_pool.npz", allow_pickle=False) as z3:
            from pipeline.results.w20c_mass_vnp_v2.step5_exp3_2step import BIT_COCO, BIT_LIB30, BIT_NEW20
            m3a = (z3["npar_3a"] > 0) & ((z3["flags_3a"] & BIT_NEW20) != 0) & (((z3["flags_3a"] & BIT_LIB30) != 0) | ((z3["flags_3a"] & BIT_COCO) != 0))
            m3b = (z3["npar_3b"] > 0) & ((z3["flags_3b"] & BIT_NEW20) != 0) & (((z3["flags_3b"] & BIT_LIB30) != 0) | ((z3["flags_3b"] & BIT_COCO) != 0))
            w2_hit_3a[z3["row_q"][z3["is_ans_all"] & m3a]] = True
            w2_hit_3b[z3["row_q"][z3["is_ans_all"] & m3b]] = True

        # Build fast lookup for existing (q, smi) in w20c exp2 so we know exact net-new cands AND reuse scores!
        p2_smi_to_u2uid = {s: smi_to_uid[s] for s in p2_smis if s in smi_to_uid}
        w2_smi_set_per_q: list[set[int]] = [set() for _ in range(n_q)]
        # Map (q, u2_uid) -> row index in w2 for score reuse
        w2_lookup: dict[int, int] = {}
        mapped_uid = np.array([smi_to_uid.get(s, -1) for s in p2_smis], dtype=np.int32)
        u2_from_w2 = mapped_uid[w2_uid]
        keep_ov = np.flatnonzero(u2_from_w2 >= 0)
        for idx_w in keep_ov.tolist():
            qi_w = int(w2_q[idx_w])
            u_w = int(u2_from_w2[idx_w])
            w2_smi_set_per_q[qi_w].add(u_w)
            w2_lookup[qi_w * 100_000_000 + u_w] = idx_w

        # Reuse cached ens4/h1 where (q, smi) overlaps w20c, score only net-new pairs!
        raw_ens4_ckpt = np.full((4, tot_rows), np.nan, dtype=np.float32)
        raw_h1 = np.full(tot_rows, np.nan, dtype=np.float32)
        need_idx = []
        n_reused = 0
        for r in range(tot_rows):
            k64 = int(row_q[r]) * 100_000_000 + int(row_uid[r])
            iw = w2_lookup.get(k64)
            if iw is not None:
                raw_ens4_ckpt[:, r] = w2_e4[:, iw]
                raw_h1[r] = w2_h1[iw]
                n_reused += 1
            else:
                need_idx.append(r)

    need_arr = np.asarray(need_idx, dtype=np.int64)
    C.log(f"Score cache reuse vs w20c: {n_reused:,}/{tot_rows:,} reused; scoring {len(need_arr):,} net-new pairs...")
    if len(need_arr) > 0:
        # Compact unique SMILES among need_arr
        need_uids_u, inv_u = np.unique(row_uid[need_arr], return_inverse=True)
        need_smis = [unique_smiles[u] for u in need_uids_u.tolist()]
        e4_new, h1_new, s_timing = C.score_candidates_ens4_h1(
            need_smis, row_q[need_arr], inv_u.astype(np.int32),
            bundle["ens4"], bundle["q_h1_logits"], torch_threads=int(args.torch_threads),
        )
        raw_ens4_ckpt[:, need_arr] = e4_new
        raw_h1[need_arr] = h1_new
        C.log(f"Scored {len(need_smis):,} net-new U2 SMILES in {s_timing['score_wall_s']:.1f}s")

    # Per-reaction exact diagnostics (net-new Stage-0 rescues vs w20c 5b + net-new cands/mol + 1-core ms/mol!)
    per_rxn_diag = []
    tot_rxn_s = np.sum([p["per_rxn_s"] for p in parts], axis=0)
    for ri, r in enumerate(rxns):
        n_cands_3a = 0
        n_new_cands_3a = 0
        hits_3a = np.zeros(n_q, dtype=bool)
        hits_3b = np.zeros(n_q, dtype=bool)
        for qi, p in enumerate(parts):
            a0 = int(q_offsets[qi])
            locs_3a = p["rxn_loc_3a"][ri]
            if len(locs_3a):
                n_cands_3a += len(locs_3a)
                ov_set = w2_smi_set_per_q[qi]
                for loc in locs_3a.tolist():
                    rr = a0 + loc
                    if int(row_uid[rr]) not in ov_set:
                        n_new_cands_3a += 1
                    if is_ans_all[rr]:
                        hits_3a[qi] = True
            locs_3b = p["rxn_loc_3b"][ri]
            if len(locs_3b):
                for loc in locs_3b.tolist():
                    if is_ans_all[a0 + loc]:
                        hits_3b[qi] = True
        new_3a = hits_3a & (~w2_hit_3a)
        new_3b = hits_3b & (~w2_hit_3b)
        per_rxn_diag.append({
            "name": r.name,
            "category": r.category,
            "delta_mass": round(float(rxn_meta[r.name]["delta_mass"]), 4),
            "coco_hits": int(rxn_meta[r.name]["n_coco_hits"]),
            "coco_logodds": float(rxn_lo[ri]),
            "cands_per_mol_raw": round(n_cands_3a / n_q, 2),
            "net_new_cands_per_mol": round(n_new_cands_3a / n_q, 2),
            "enum_1core_ms_per_mol": round(1000.0 * float(tot_rxn_s[ri]) / n_q, 2),
            "hits_3a_total": int(hits_3a.sum()),
            "hits_3b_total": int(hits_3b.sum()),
            "net_new_rescues_3a_all": int(new_3a.sum()),
            "net_new_rescues_3b_all": int(new_3b.sum()),
            "net_new_rescues_3a_np637": int((new_3a & cohort_masks["real_np_637"]).sum()),
            "net_new_rescues_3b_np637": int((new_3b & cohort_masks["real_np_637"]).sum()),
            "net_new_rescues_3a_enveda": int((new_3a & cohort_masks["enveda_natural_products"]).sum()),
            "net_new_rescues_3b_enveda": int((new_3b & cohort_masks["enveda_natural_products"]).sum()),
            "net_new_rescues_3a_tims": int((new_3a & cohort_masks["timsbench_plant_standards"]).sum()),
            "net_new_rescues_3b_tims": int((new_3b & cohort_masks["timsbench_plant_standards"]).sum()),
            "net_new_rescues_3a_analog": int((new_3a & cohort_masks["gnps_timstof_np_analog"]).sum()),
            "net_new_rescues_3b_analog": int((new_3b & cohort_masks["gnps_timstof_np_analog"]).sum()),
        })

    # Save scored U2 pool for zero-recompute combination with U1 & W20C!
    np.savez_compressed(
        OUT_DIR / "u2_newrxns_v2parents_scored_pool.npz",
        row_q=row_q,
        row_uid=row_uid,
        row_fk=row_fk,
        row_ppm=row_ppm,
        npar_t0_3a=row_nt0_3a,
        npar_t0_3b=row_nt0_3b,
        npar_t1_3a=row_nt1_3a,
        npar_t1_3b=row_nt1_3b,
        ps_3a=row_ps_3a,
        ps_3b=row_ps_3b,
        lo_3a=row_lo_3a,
        lo_3b=row_lo_3b,
        gmask_3a=row_gm_3a,
        gmask_3b=row_gm_3b,
        bri_3a=row_bri_3a,
        bri_3b=row_bri_3b,
        raw_ens4_ckpt=raw_ens4_ckpt,
        raw_h1=raw_h1,
        is_ans_all=is_ans_all,
    )
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame({"uid": np.arange(len(unique_smiles), dtype=np.int32), "smiles": unique_smiles, "comp_key": uid_ck}), preserve_index=False),
        OUT_DIR / "u2_newrxns_v2parents_unique_smiles.parquet",
        compression="zstd",
    )

    # Summarize group-level net-new Stage-0 recall & bloat
    group_defs = [
        ("U2_all79", 1 << 0),
        ("U2_hits1", 1 << 1),
        ("U2_poslo_hits1", 1 << 2),
        ("U2_high_conf", 1 << 3),
        ("U2_np_core_hits1", 1 << 4),
        ("U2_ultra_lean_lo1", 1 << 5),
        ("U2_hits2", 1 << 6),
        ("U2_hits1_lo_ge_m35", 1 << 7),
    ]
    group_summary = {}
    for gname, gbit in group_defs:
        m3a = (row_gm_3a & gbit) != 0
        m3b = (row_gm_3b & gbit) != 0
        h3a = np.zeros(n_q, dtype=bool)
        h3b = np.zeros(n_q, dtype=bool)
        h3a[row_q[m3a & is_ans_all]] = True
        h3b[row_q[m3b & is_ans_all]] = True
        n3a = h3a & (~w2_hit_3a)
        n3b = h3b & (~w2_hit_3b)
        # Exact net-new cands/mol (excluding (q, smi) already in w20c exp2)
        n_net_new = sum(1 for r in np.flatnonzero(m3a).tolist() if int(row_uid[r]) not in w2_smi_set_per_q[int(row_q[r])])
        n_rxns_g = int(((rxn_gmask & gbit) != 0).sum())
        rxn_s_g = float(tot_rxn_s[(rxn_gmask & gbit) != 0].sum()) / n_q
        group_summary[gname] = {
            "n_rxns": n_rxns_g,
            "raw_cands_per_mol": round(float(m3a.sum()) / n_q, 2),
            "net_new_cands_per_mol": round(n_net_new / n_q, 2),
            "cands_ratio_vs_w20c_5b": round((2614.1 + n_net_new / n_q) / 2614.1, 4),
            "enum_1core_s_per_mol": round(rxn_s_g, 3),
            "net_new_3a_all": int(n3a.sum()),
            "net_new_3b_all": int(n3b.sum()),
            "net_new_3a_np637": int((n3a & cohort_masks["real_np_637"]).sum()),
            "net_new_3b_np637": int((n3b & cohort_masks["real_np_637"]).sum()),
            "net_new_3a_enveda": int((n3a & cohort_masks["enveda_natural_products"]).sum()),
            "net_new_3b_enveda": int((n3b & cohort_masks["enveda_natural_products"]).sum()),
            "net_new_3a_tims": int((n3a & cohort_masks["timsbench_plant_standards"]).sum()),
            "net_new_3b_tims": int((n3b & cohort_masks["timsbench_plant_standards"]).sum()),
            "net_new_3a_analog": int((n3a & cohort_masks["gnps_timstof_np_analog"]).sum()),
            "net_new_3b_analog": int((n3b & cohort_masks["gnps_timstof_np_analog"]).sum()),
            "pool_recall_3a_all": round(float((w2_hit_3a | h3a).mean()), 4),
            "pool_recall_3b_all": round(float((w2_hit_3b | h3b).mean()), 4),
            "pool_recall_3a_w20c_5b": round(float(w2_hit_3a.mean()), 4),
            "pool_recall_3b_w20c_5b": round(float(w2_hit_3b.mean()), 4),
        }

    report = {
        "schema_version": "w23b_u2_newrxns_bench/v1",
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "max_surviving_3b_parent_tanimoto": round(float(max_surv_3b), 6),
        "n_queries": n_q,
        "enum_wall_s": round(enum_wall_s, 2),
        "total_seconds": round(time.time() - t_all, 2),
        "group_summary": group_summary,
        "per_reaction": sorted(per_rxn_diag, key=lambda d: (-d["net_new_rescues_3a_all"] - d["net_new_rescues_3b_all"], d["net_new_cands_per_mol"])),
    }
    (RES_DIR / "u2_newrxns_stage0_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n=== UPGRADE 2: UNSUPERVISED REACTION GROUPS vs w20c (5b) STAGE-0 POOL RECALL ===", flush=True)
    for gname, gs in group_summary.items():
        print(
            f"  {gname:20s} ({gs['n_rxns']:2d} rxns) | +{gs['net_new_cands_per_mol']:6.1f} cands/mol ({gs['cands_ratio_vs_w20c_5b']:.3f}x 5b) | "
            f"+3A: +{gs['net_new_3a_all']:2d} (NP:{gs['net_new_3a_np637']:2d} Ev:{gs['net_new_3a_enveda']} TB:{gs['net_new_3a_tims']} An:{gs['net_new_3a_analog']:2d}) | "
            f"+3B: +{gs['net_new_3b_all']:2d} (NP:{gs['net_new_3b_np637']:2d} Ev:{gs['net_new_3b_enveda']} TB:{gs['net_new_3b_tims']} An:{gs['net_new_3b_analog']:2d}) | "
            f"1c={gs['enum_1core_s_per_mol']:.3f}s",
            flush=True,
        )
    print("\n=== TOP 25 INDIVIDUAL NEW REACTIONS BY NET-NEW RESCUES ===", flush=True)
    for d in report["per_reaction"][:25]:
        print(
            f"  {d['name']:26s} | lo={d['coco_logodds']:+5.2f} ch={d['coco_hits']:3d} | +{d['net_new_cands_per_mol']:5.1f} c/m | "
            f"new3A=+{d['net_new_rescues_3a_all']:2d} (NP:{d['net_new_rescues_3a_np637']:2d} Ev:{d['net_new_rescues_3a_enveda']} An:{d['net_new_rescues_3a_analog']:2d}) | "
            f"new3B=+{d['net_new_rescues_3b_all']:2d} (NP:{d['net_new_rescues_3b_np637']:2d} Ev:{d['net_new_rescues_3b_enveda']} An:{d['net_new_rescues_3b_analog']:2d})",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
