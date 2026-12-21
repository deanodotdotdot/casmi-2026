#!/usr/bin/env python3
"""Step 4 (W20C): Expansion 2 — Bioactive-898k Tiered Parent Pool (`693k -> 1.11M` Clean Parents)
vs Exact W19A Stage-1 Baseline (`n = 1,175` `boardsim_ac dev_2_3`, 0 CU).

Single-pass multi-tier, multi-condition (`3a` + strict `3b` `T < 0.72`) enumeration & Stage-1 scoring:
  - `parent_tier == 0`: exact W19A `693,218` COCONUT + public-library parents (verifies W19A baseline).
  - `parent_tier == 1`: `420,087` net-new validated, zero-leakage Bioactive-898k parents.
  - Compares:
      1. `w19a_baseline`    (Tier-0 only, 5-fold OOF)
      2. `exp2_bio_naive`   (Tier-0 + Tier-1 unweighted, 5-fold OOF)
      3. `exp2_bio_tiered`  (Tier-0 + Tier-1 with `log1p(npar_t0)`, `log1p(npar_t1)`, `any_t0` provenance features, w >= 0, 5-fold OOF)
      4. `exp2_bio_t1_poslo` (Tier-0 + Tier-1 pruned to `lo_t1 >= 0.0` lean variant, 5-fold OOF)
  - Saves compact scored full-pool cache (`build/w20c_mass_vnp_v2/exp2_scored_pool.npz` +
    `exp2_unique_smiles.parquet`) for exact zero-recompute combination in Step 6.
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

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.isomer_rank import scorers as rank_scorers
from pipeline.results.w20c_mass_vnp_v2 import common_s1 as C

OUT_DIR = C.OUT_DIR
RES_DIR = Path(__file__).resolve().parent

_SH: dict[str, Any] = {}


def _enumerate_one_query_tiered(qi: int) -> dict[str, Any]:
    from rdkit import DataStructs, RDLogger

    RDLogger.DisableLog("rdApp.*")
    t0 = time.perf_counter()
    sh = _SH
    mq = float(sh["q_blind_mass"][qi])
    ppm_lo = float(sh["ppm_lo"])
    ppm_hi = float(sh["ppm_hi"])
    excl_3a: frozenset[str] = sh["q_excl_3a"][qi]
    q_smi: str = sh["q_true_smiles"][qi]
    q_fp = BAD.morgan2048_fp(q_smi)
    assert q_fp is not None

    p_mass: np.ndarray = sh["p_mass"]
    p_fk: np.ndarray = sh["p_fk"]
    p_ck: list[str] = sh["p_ck"]
    p_ik: list[str] = sh["p_ik"]
    p_smi: list[str] = sh["p_smi"]
    p_tier: np.ndarray = sh["p_tier"]
    p_lib_kidx: np.ndarray = sh["p_lib_kidx"]
    rxn_logodds: np.ndarray = sh["rxn_logodds"]
    q_cons = sh["q_cons"]
    l_cons = sh["l_cons"]

    dm_lo = mq * ppm_lo * 1e-6
    dm_hi = mq * ppm_hi * 1e-6

    p_elig_cache: dict[int, tuple[bool, bool]] = {}
    p_modcos_cache: dict[int, float] = {}
    p_mol_cache: dict[int, Any] = {}
    p_counts_cache: dict[int, np.ndarray] = {}

    # Product aggregation keyed by canonical stereo-free product SMILES:
    # [0:fk, 1:ppm,
    #  2:par_t0_3a, 3:par_t0_3b, 4:par_t1_3a, 5:par_t1_3b,
    #  6:ps_3a, 7:ps_3b,
    #  8:lo_t0_3a, 9:lo_t0_3b, 10:lo_t1_3a, 11:lo_t1_3b]
    agg: dict[str, list[Any]] = {}
    n_3a_excl_t0 = 0
    n_3b_excl_t0 = 0
    n_3a_excl_t1 = 0
    n_3b_excl_t1 = 0
    max_surv_3b_tan = 0.0
    n_rxn_t0 = 0
    n_rxn_t1 = 0
    t_t0_acc = 0.0
    t_t1_acc = 0.0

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
            t_p0 = time.perf_counter()
            tier = int(p_tier[pidx])
            pc = p_counts_cache.get(pidx)
            if pc is None:
                pc = rules.unpack_keys([int(p_fk[pidx])])[0]
                p_counts_cache[pidx] = pc
            tc = pc + d_vec
            if (tc < 0).any() or (tc > rules.KEY_MAX).any():
                if tier == 0:
                    t_t0_acc += time.perf_counter() - t_p0
                else:
                    t_t1_acc += time.perf_counter() - t_p0
                continue
            if not rules.valid(tc.reshape(1, -1))[0]:
                if tier == 0:
                    t_t0_acc += time.perf_counter() - t_p0
                else:
                    t_t1_acc += time.perf_counter() - t_p0
                continue

            if pidx not in p_mol_cache:
                p_mol_cache[pidx] = VNG._prepare_parent_mol(p_smi[pidx])
            pmol = p_mol_cache[pidx]
            if pmol is None:
                if tier == 0:
                    t_t0_acc += time.perf_counter() - t_p0
                else:
                    t_t1_acc += time.perf_counter() - t_p0
                continue

            elig = p_elig_cache.get(pidx)
            if elig is None:
                ck = p_ck[pidx]
                ik = p_ik[pidx]
                ok_3a = (ck not in excl_3a) and (ik not in excl_3a)
                if not ok_3a:
                    ok_3b = False
                    if tier == 0:
                        n_3a_excl_t0 += 1
                        n_3b_excl_t0 += 1
                    else:
                        n_3a_excl_t1 += 1
                        n_3b_excl_t1 += 1
                else:
                    pfp = BAD.morgan2048_fp(p_smi[pidx])
                    if pfp is None:
                        ok_3b = False
                        if tier == 0:
                            n_3b_excl_t0 += 1
                        else:
                            n_3b_excl_t1 += 1
                    else:
                        sim_t = float(DataStructs.TanimotoSimilarity(q_fp, pfp))
                        ok_3b = sim_t < C.TAU_CLUSTER
                        if ok_3b:
                            if sim_t > max_surv_3b_tan:
                                max_surv_3b_tan = sim_t
                        else:
                            if tier == 0:
                                n_3b_excl_t0 += 1
                            else:
                                n_3b_excl_t1 += 1
                elig = (ok_3a, ok_3b)
                p_elig_cache[pidx] = elig
            ok_3a, ok_3b = elig
            if not ok_3a:
                if tier == 0:
                    t_t0_acc += time.perf_counter() - t_p0
                else:
                    t_t1_acc += time.perf_counter() - t_p0
                continue

            tc_key = int(rules.pack_keys(tc.reshape(1, -1))[0])
            prod_ppm = (float(p_mass[pidx]) + dm - mq) / mq * 1e6
            ps_val: float | None = None if tier == 0 else 0.0

            for ri in r_idxs:
                if tier == 0:
                    n_rxn_t0 += 1
                else:
                    n_rxn_t1 += 1
                prods = VNG.apply_reaction_to_mol(pmol, C.RXNS[ri], tc, max_products=C.MAX_PRODUCTS_PER_PARENT)
                if not prods:
                    continue
                if ps_val is None:
                    if pidx in p_modcos_cache:
                        ps_val = p_modcos_cache[pidx]
                    else:
                        lk = int(p_lib_kidx[pidx])
                        ps_val = C.ps_modcos_query_vs_lib(qi, lk, q_cons, l_cons) if lk >= 0 else 0.0
                        p_modcos_cache[pidx] = ps_val

                lo_val = float(rxn_logodds[ri])
                for psmi in prods:
                    rec = agg.get(psmi)
                    if rec is None:
                        rec = [
                            tc_key,
                            prod_ppm,
                            set(),
                            set(),
                            set(),
                            set(),
                            0.0,
                            0.0,
                            -1e9,
                            -1e9,
                            -1e9,
                            -1e9,
                        ]
                        agg[psmi] = rec
                    if tier == 0:
                        rec[2].add(pidx)
                        if ps_val > rec[6]:
                            rec[6] = ps_val
                        if lo_val > rec[8]:
                            rec[8] = lo_val
                        if ok_3b:
                            rec[3].add(pidx)
                            if ps_val > rec[7]:
                                rec[7] = ps_val
                            if lo_val > rec[9]:
                                rec[9] = lo_val
                    else:
                        rec[4].add(pidx)
                        if lo_val > rec[10]:
                            rec[10] = lo_val
                        if ok_3b:
                            rec[5].add(pidx)
                            if lo_val > rec[11]:
                                rec[11] = lo_val

            if tier == 0:
                t_t0_acc += time.perf_counter() - t_p0
            else:
                t_t1_acc += time.perf_counter() - t_p0

    n_c = len(agg)
    smis_out = list(agg.keys())
    fk_out = np.empty(n_c, dtype=np.uint64)
    ppm_out = np.empty(n_c, dtype=np.float32)
    npar_t0_3a = np.empty(n_c, dtype=np.int16)
    npar_t0_3b = np.empty(n_c, dtype=np.int16)
    npar_t1_3a = np.empty(n_c, dtype=np.int16)
    npar_t1_3b = np.empty(n_c, dtype=np.int16)
    ps_3a = np.empty(n_c, dtype=np.float32)
    ps_3b = np.empty(n_c, dtype=np.float32)
    lo_t0_3a = np.empty(n_c, dtype=np.float32)
    lo_t0_3b = np.empty(n_c, dtype=np.float32)
    lo_t1_3a = np.empty(n_c, dtype=np.float32)
    lo_t1_3b = np.empty(n_c, dtype=np.float32)

    for idx_c, psmi in enumerate(smis_out):
        r = agg[psmi]
        fk_out[idx_c] = r[0]
        ppm_out[idx_c] = r[1]
        npar_t0_3a[idx_c] = min(32767, len(r[2]))
        npar_t0_3b[idx_c] = min(32767, len(r[3]))
        npar_t1_3a[idx_c] = min(32767, len(r[4]))
        npar_t1_3b[idx_c] = min(32767, len(r[5]))
        ps_3a[idx_c] = r[6]
        ps_3b[idx_c] = r[7]
        lo_t0_3a[idx_c] = r[8] if r[2] else -10.0
        lo_t0_3b[idx_c] = r[9] if r[3] else -10.0
        lo_t1_3a[idx_c] = r[10] if r[4] else -10.0
        lo_t1_3b[idx_c] = r[11] if r[5] else -10.0

    return {
        "qi": qi,
        "seconds_total": time.perf_counter() - t0,
        "seconds_t0": t_t0_acc,
        "seconds_t1": t_t1_acc,
        "n_rxn_t0": n_rxn_t0,
        "n_rxn_t1": n_rxn_t1,
        "n_3a_excl_t0": n_3a_excl_t0,
        "n_3b_excl_t0": n_3b_excl_t0,
        "n_3a_excl_t1": n_3a_excl_t1,
        "n_3b_excl_t1": n_3b_excl_t1,
        "max_surv_3b_tan": max_surv_3b_tan,
        "smiles": smis_out,
        "fk": fk_out,
        "ppm": ppm_out,
        "npar_t0_3a": npar_t0_3a,
        "npar_t0_3b": npar_t0_3b,
        "npar_t1_3a": npar_t1_3a,
        "npar_t1_3b": npar_t1_3b,
        "ps_3a": ps_3a,
        "ps_3b": ps_3b,
        "lo_t0_3a": lo_t0_3a,
        "lo_t0_3b": lo_t0_3b,
        "lo_t1_3a": lo_t1_3a,
        "lo_t1_3b": lo_t1_3b,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--torch-threads", type=int, default=14)
    ap.add_argument("--ppm-lo", type=float, default=5.0)
    ap.add_argument("--ppm-hi", type=float, default=5.0)
    args = ap.parse_args()

    t_all = time.time()
    C.warmup_numba()
    C.log("Loading dev_2_3 bundle & clean_parents_bioactive.parquet...")
    bundle = C.load_dev23_bundle(OUT_DIR)
    queries = bundle["queries"]
    n_q = bundle["n_q"]

    parents = pq.read_table(OUT_DIR / "clean_parents_bioactive.parquet").to_pandas()
    prot_keys = bundle["prot_keys"]
    assert int(parents["comp_key"].isin(prot_keys).sum()) == 0
    assert int(parents["ik14"].isin(prot_keys).sum()) == 0
    assert int((parents["parent_tier"] == 0).sum()) == 693218

    p_ck = parents["comp_key"].astype(str).tolist()
    p_ik = parents["ik14"].astype(str).tolist()
    p_smi = parents["smiles"].astype(str).tolist()
    p_mass = parents["exact_mass"].to_numpy(dtype=np.float64)
    p_fk = parents["formula_key"].to_numpy(dtype=np.uint64)
    p_tier = parents["parent_tier"].to_numpy(dtype=np.int8)
    lib_map = bundle["lib_ck_to_idx"]
    p_lib_kidx = np.array([lib_map.get(ck, -1) if t == 0 else -1 for ck, t in zip(p_ck, p_tier)], dtype=np.int32)
    assert np.all(np.diff(p_mass) >= -1e-12)

    global _SH
    _SH = {
        "q_blind_mass": queries["blind_neutral_mass"].to_numpy(dtype=np.float64),
        "q_excl_3a": bundle["q_excl_3a"],
        "q_true_smiles": queries["primary_smiles"].astype(str).tolist(),
        "ppm_lo": float(args.ppm_lo),
        "ppm_hi": float(args.ppm_hi),
        "p_mass": p_mass,
        "p_fk": p_fk,
        "p_ck": p_ck,
        "p_ik": p_ik,
        "p_smi": p_smi,
        "p_tier": p_tier,
        "p_lib_kidx": p_lib_kidx,
        "rxn_logodds": bundle["rxn_logodds"],
        "q_cons": bundle["q_cons"],
        "l_cons": bundle["l_cons"],
    }

    C.log(f"Enumerating 1-step tiered Bioactive-898k ({len(parents):,} parents) across {n_q:,} queries ({args.workers} workers)...")
    t_enum = time.time()
    q_results: list[dict[str, Any] | None] = [None] * n_q
    n_done = 0
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("fork")) as ex:
        for res in ex.map(_enumerate_one_query_tiered, range(n_q), chunksize=4):
            q_results[int(res["qi"])] = res
            n_done += 1
            if n_done % 150 == 0 or n_done == n_q:
                el = time.time() - t_enum
                C.log(f"  enumerated {n_done}/{n_q} queries in {el:.1f}s ({el / n_done:.3f}s wall/mol)")

    enum_wall_s = time.time() - t_enum
    _SH.clear()

    max_surv_3b_tan = float(max(r["max_surv_3b_tan"] for r in q_results))
    assert max_surv_3b_tan < C.TAU_CLUSTER, f"LEAK: surviving 3B parent Tanimoto {max_surv_3b_tan} >= {C.TAU_CLUSTER}!"

    per_q_s_tot = np.array([r["seconds_total"] for r in q_results], dtype=np.float64)
    per_q_s_t0 = np.array([r["seconds_t0"] for r in q_results], dtype=np.float64)
    per_q_s_t1 = np.array([r["seconds_t1"] for r in q_results], dtype=np.float64)
    n_cands_t0_3a = np.array([int((r["npar_t0_3a"] > 0).sum()) for r in q_results], dtype=np.int32)
    n_cands_all_3a = np.array([int(((r["npar_t0_3a"] + r["npar_t1_3a"]) > 0).sum()) for r in q_results], dtype=np.int32)
    n_cands_t0_3b = np.array([int((r["npar_t0_3b"] > 0).sum()) for r in q_results], dtype=np.int32)
    n_cands_all_3b = np.array([int(((r["npar_t0_3b"] + r["npar_t1_3b"]) > 0).sum()) for r in q_results], dtype=np.int32)
    n_cands_poslo_3a = np.array(
        [int(((r["npar_t0_3a"] > 0) | ((r["npar_t1_3a"] > 0) & (r["lo_t1_3a"] >= 0.0))).sum()) for r in q_results],
        dtype=np.int32,
    )

    C.log(
        f"Enumeration done in {enum_wall_s:.1f}s wall | "
        f"1-core mean: t0={per_q_s_t0.mean():.3f}s, t1={per_q_s_t1.mean():.3f}s, tot={per_q_s_tot.mean():.3f}s ({per_q_s_tot.mean()/max(1e-6,per_q_s_t0.mean()):.2f}x) | "
        f"3A cands/mol: t0={n_cands_t0_3a.mean():.1f}, all={n_cands_all_3a.mean():.1f} ({n_cands_all_3a.mean()/max(1.0,n_cands_t0_3a.mean()):.2f}x), "
        f"poslo={n_cands_poslo_3a.mean():.1f} ({n_cands_poslo_3a.mean()/max(1.0,n_cands_t0_3a.mean()):.2f}x)"
    )

    # Flatten rows & deduplicate unique product SMILES
    n_tot = int(sum(len(r["smiles"]) for r in q_results))
    C.log(f"Flattening {n_tot:,} (query, product) pairs...")
    smi_to_uid: dict[str, int] = {}
    unique_smiles: list[str] = []

    row_q = np.empty(n_tot, dtype=np.int32)
    row_uid = np.empty(n_tot, dtype=np.int32)
    row_fk = np.empty(n_tot, dtype=np.uint64)
    row_ppm = np.empty(n_tot, dtype=np.float32)
    npar_t0_3a = np.empty(n_tot, dtype=np.int16)
    npar_t0_3b = np.empty(n_tot, dtype=np.int16)
    npar_t1_3a = np.empty(n_tot, dtype=np.int16)
    npar_t1_3b = np.empty(n_tot, dtype=np.int16)
    ps_3a = np.empty(n_tot, dtype=np.float32)
    ps_3b = np.empty(n_tot, dtype=np.float32)
    lo_t0_3a = np.empty(n_tot, dtype=np.float32)
    lo_t0_3b = np.empty(n_tot, dtype=np.float32)
    lo_t1_3a = np.empty(n_tot, dtype=np.float32)
    lo_t1_3b = np.empty(n_tot, dtype=np.float32)
    cand_matches_true_fk = np.zeros(n_tot, dtype=bool)
    q_true_fks = bundle["q_true_fks"]

    cur = 0
    for qi, r in enumerate(q_results):
        nc = len(r["smiles"])
        if nc == 0:
            q_results[qi] = None
            continue
        sl = slice(cur, cur + nc)
        row_q[sl] = qi
        uids = np.empty(nc, dtype=np.int32)
        for j, s in enumerate(r["smiles"]):
            u = smi_to_uid.get(s)
            if u is None:
                u = len(unique_smiles)
                smi_to_uid[s] = u
                unique_smiles.append(s)
            uids[j] = u
        row_uid[sl] = uids
        row_fk[sl] = r["fk"]
        row_ppm[sl] = r["ppm"]
        npar_t0_3a[sl] = r["npar_t0_3a"]
        npar_t0_3b[sl] = r["npar_t0_3b"]
        npar_t1_3a[sl] = r["npar_t1_3a"]
        npar_t1_3b[sl] = r["npar_t1_3b"]
        ps_3a[sl] = r["ps_3a"]
        ps_3b[sl] = r["ps_3b"]
        lo_t0_3a[sl] = r["lo_t0_3a"]
        lo_t0_3b[sl] = r["lo_t0_3b"]
        lo_t1_3a[sl] = r["lo_t1_3a"]
        lo_t1_3b[sl] = r["lo_t1_3b"]

        tfks = q_true_fks[qi]
        if tfks:
            fka = r["fk"]
            m_tfk = np.zeros(nc, dtype=bool)
            for tfk in tfks:
                m_tfk |= fka == np.uint64(tfk)
            cand_matches_true_fk[sl] = m_tfk
        else:
            cand_matches_true_fk[sl] = True
        cur += nc
        q_results[qi] = None

    del q_results, smi_to_uid
    n_uniq = len(unique_smiles)
    C.log(f"Flattened {n_tot:,} pairs -> {n_uniq:,} unique SMILES (true-formula rows={int(cand_matches_true_fk.sum()):,})")

    # Batched ens4 + W13-C1 H1 scoring
    raw_ens4_ckpt, raw_h1, score_timing = C.score_candidates_ens4_h1(
        unique_smiles,
        row_q,
        row_uid,
        bundle["ens4"],
        bundle["q_h1_logits"],
        torch_threads=args.torch_threads,
    )
    C.log(f"Stage-1 scoring complete in {score_timing['score_wall_s']}s")

    # Exact raw pool answer matches via true-formula comp_keys
    uid_to_ck: dict[int, str] = {}
    tfk_uids = sorted(set(row_uid[cand_matches_true_fk].tolist()))
    C.log(f"Computing exact comp_keys for {len(tfk_uids):,} true-formula unique SMILES...")
    C.compute_comp_keys_for_uids(tfk_uids, unique_smiles, uid_to_ck, n_threads=args.torch_threads)

    is_ans_all = np.zeros(n_tot, dtype=bool)
    q_accepted_sets = bundle["q_accepted_sets"]
    for r in np.flatnonzero(cand_matches_true_fk).tolist():
        ck = uid_to_ck.get(int(row_uid[r]))
        if ck is not None and ck in q_accepted_sets[int(row_q[r])]:
            is_ans_all[r] = True
    C.log(f"Exact raw pool answer matches: {int(is_ans_all.sum()):,} rows across {len(np.unique(row_q[is_ans_all]))} queries")

    # Save full scored pool for exact Step-6 combination (allow_pickle=False)
    C.log("Saving compact scored pool for Step 6 combination...")
    pq.write_table(
        pa.Table.from_pydict({"uid": np.arange(n_uniq, dtype=np.int32), "smiles": unique_smiles}),
        OUT_DIR / "exp2_unique_smiles.parquet",
        compression="zstd",
    )
    np.savez_compressed(
        OUT_DIR / "exp2_scored_pool.npz",
        row_q=row_q,
        row_uid=row_uid,
        row_fk=row_fk,
        row_ppm=row_ppm,
        npar_t0_3a=npar_t0_3a,
        npar_t0_3b=npar_t0_3b,
        npar_t1_3a=npar_t1_3a,
        npar_t1_3b=npar_t1_3b,
        ps_3a=ps_3a,
        ps_3b=ps_3b,
        lo_t0_3a=lo_t0_3a,
        lo_t0_3b=lo_t0_3b,
        lo_t1_3a=lo_t1_3a,
        lo_t1_3b=lo_t1_3b,
        raw_ens4_ckpt=raw_ens4_ckpt,
        raw_h1=raw_h1,
        is_ans_all=is_ans_all,
    )

    # Evaluate all variants under Class 3A and strict Class 3B
    fold_arr = bundle["fold_arr"]
    cohort_masks = bundle["cohort_masks"]
    cluster_ids = queries["cluster_id"].astype(str).tolist()

    variants_eval: dict[str, dict[str, Any]] = {"3a": {}, "3b": {}}
    per_q_outputs: dict[str, dict[str, dict[str, np.ndarray]]] = {"3a": {}, "3b": {}}
    top_uids_needed: set[int] = set()
    prepared_scores: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[float], dict[str, list[float]]]] = {}

    for cond in ("3a", "3b"):
        nt0 = npar_t0_3a if cond == "3a" else npar_t0_3b
        nt1 = npar_t1_3a if cond == "3a" else npar_t1_3b
        psc = ps_3a if cond == "3a" else ps_3b
        lot0 = lo_t0_3a if cond == "3a" else lo_t0_3b
        lot1 = lo_t1_3a if cond == "3a" else lo_t1_3b

        variant_masks = {
            "w19a_baseline": nt0 > 0,
            "exp2_bio_naive": (nt0 + nt1) > 0,
            "exp2_bio_tiered": (nt0 + nt1) > 0,
            "exp2_bio_t1_poslo": (nt0 > 0) | ((nt1 > 0) & (lot1 >= 0.0)),
        }

        for vname, mask in variant_masks.items():
            idx = np.flatnonzero(mask)
            q_e = row_q[idx]
            u_e = row_uid[idx]
            ans_e = is_ans_all[idx]

            ens4_e = rank_scorers.combine_checkpoint_cosines(
                [raw_ens4_ckpt[ci, idx].astype(np.float64) for ci in range(4)],
                q_e,
                mode="zscore_mean",
            )
            z_e4 = C.zscore_per_query(ens4_e, q_e, n_q)
            z_h1 = C.zscore_per_query(raw_h1[idx].astype(np.float64), q_e, n_q)
            ps_e = psc[idx].astype(np.float64)

            if vname == "w19a_baseline":
                lo_e = lot0[idx].astype(np.float64)
                lnp_e = np.log1p(nt0[idx].astype(np.float64))
                X = np.column_stack([z_e4, z_h1, ps_e, lo_e, lnp_e])
                init_w = (1.0, 0.5, 2.0, 0.25, 0.6)
            elif vname == "exp2_bio_naive":
                lo_e = np.where(nt0[idx] > 0, np.where(nt1[idx] > 0, np.maximum(lot0[idx], lot1[idx]), lot0[idx]), lot1[idx]).astype(np.float64)
                lnp_e = np.log1p((nt0[idx].astype(np.int32) + nt1[idx].astype(np.int32)).astype(np.float64))
                X = np.column_stack([z_e4, z_h1, ps_e, lo_e, lnp_e])
                init_w = (1.0, 0.5, 2.0, 0.25, 0.6)
            else:
                # Tier-aware non-negative feature vector:
                # [z_ens4, z_h1, ps_modcos, best_lo_all, log1p(npar_t0), log1p(npar_t1), any_t0]
                nt1_eff = np.where((nt1[idx] > 0) & ((vname != "exp2_bio_t1_poslo") | (lot1[idx] >= 0.0)), nt1[idx], 0)
                lo_e = np.where(nt0[idx] > 0, np.where(nt1_eff > 0, np.maximum(lot0[idx], lot1[idx]), lot0[idx]), lot1[idx]).astype(np.float64)
                lnp0 = np.log1p(nt0[idx].astype(np.float64))
                lnp1 = np.log1p(nt1_eff.astype(np.float64))
                any_t0 = (nt0[idx] > 0).astype(np.float64)
                X = np.column_stack([z_e4, z_h1, ps_e, lo_e, lnp0, lnp1, any_t0])
                init_w = (1.0, 0.4, 1.8, 0.35, 1.2, 0.5, 0.5)

            sc_oof, w_fold, w_mean = C.fit_5fold_oof_scores(X, ans_e, q_e, fold_arr, init_w=init_w)
            top_uids_needed |= C.collect_top_uids(sc_oof, q_e, u_e, top_k=100)
            prepared_scores[(cond, vname)] = (sc_oof, q_e, u_e, ans_e, w_mean, w_fold)

    C.log(f"Computing comp_keys for {len(top_uids_needed - set(uid_to_ck)):,} unique Top-100 SMILES...")
    C.compute_comp_keys_for_uids(sorted(top_uids_needed), unique_smiles, uid_to_ck, n_threads=args.torch_threads)

    # Save uid_to_ck map for Step 6 fast reuse
    ck_uids = sorted(uid_to_ck.keys())
    pq.write_table(
        pa.Table.from_pydict({"uid": np.array(ck_uids, dtype=np.int32), "comp_key": [uid_to_ck[u] for u in ck_uids]}),
        OUT_DIR / "exp2_uid_compkeys.parquet",
        compression="zstd",
    )

    for cond in ("3a", "3b"):
        for vname in ("w19a_baseline", "exp2_bio_naive", "exp2_bio_tiered", "exp2_bio_t1_poslo"):
            sc_oof, q_e, u_e, ans_e, w_mean, w_fold = prepared_scores[(cond, vname)]
            metrics, rr25, fr, ph = C.eval_stage1_dedup(
                sc_oof, q_e, u_e, ans_e, n_q, uid_to_ck, q_accepted_sets, cohort_masks
            )
            variants_eval[cond][vname] = {
                "oof_weights_mean": w_mean,
                "oof_weights_by_fold": w_fold,
                "cohorts": metrics,
            }
            per_q_outputs[cond][vname] = {"rr25": rr25, "first_rank": fr, "pool_hit": ph}

        # Paired differences + NEW rescues vs w19a_baseline
        base_rr = per_q_outputs[cond]["w19a_baseline"]["rr25"]
        base_fr = per_q_outputs[cond]["w19a_baseline"]["first_rank"]
        base_ph = per_q_outputs[cond]["w19a_baseline"]["pool_hit"]
        for vname in ("exp2_bio_naive", "exp2_bio_tiered", "exp2_bio_t1_poslo"):
            cand_rr = per_q_outputs[cond][vname]["rr25"]
            cand_fr = per_q_outputs[cond][vname]["first_rank"]
            cand_ph = per_q_outputs[cond][vname]["pool_hit"]
            paired: dict[str, Any] = {}
            for cname, cmask in cohort_masks.items():
                ci_mrr = C.paired_bootstrap_ci(cand_rr, base_rr, cluster_ids, cmask)
                base_r25 = (base_fr >= 1) & (base_fr <= 25)
                cand_r25 = (cand_fr >= 1) & (cand_fr <= 25)
                new_pool = int((cand_ph & (~base_ph) & cmask).sum())
                new_r25 = int((cand_r25 & (~base_r25) & cmask).sum())
                lost_r25 = int((base_r25 & (~cand_r25) & cmask).sum())
                paired[cname] = {
                    **ci_mrr,
                    "new_pool_rescues": new_pool,
                    "new_r25_rescues": new_r25,
                    "lost_r25": lost_r25,
                    "net_r25_hits": new_r25 - lost_r25,
                    "delta_r25_abs": round((new_r25 - lost_r25) / max(1, int(cmask.sum())), 5),
                }
            variants_eval[cond][vname]["vs_w19a_baseline"] = paired

        C.log(f"\n=== EXPANSION 2 (Bioactive-898k) — Class {cond.upper()} ===")
        for vname in ("w19a_baseline", "exp2_bio_naive", "exp2_bio_tiered", "exp2_bio_t1_poslo"):
            m = variants_eval[cond][vname]["cohorts"]
            ov = m["overall_dev_2_3"]
            np6 = m["real_np_637"]
            ev = m["enveda_natural_products"]
            tb = m["timsbench_plant_standards"]
            gc = m["gnps_timstof_coconut"]
            ga = m["gnps_timstof_np_analog"]
            C.log(
                f"  {vname:18s} | ALL: pool={ov['recall_pool']:.3f} R25={ov['recall_at_25']:.3f} MRR={ov['mrr_at_25']:.4f} | "
                f"NP637: R25={np6['recall_at_25']:.3f} MRR={np6['mrr_at_25']:.4f} | "
                f"Ev={ev['mrr_at_25']:.4f} TB={tb['mrr_at_25']:.4f} COCO={gc['mrr_at_25']:.4f} "
                f"Analog: pool={ga['recall_pool']:.3f} R25={ga['recall_at_25']:.3f} MRR={ga['mrr_at_25']:.4f}"
            )

    # Save per-query baseline & exp2 vectors for Step 6
    np.savez_compressed(
        OUT_DIR / "exp2_per_query_eval.npz",
        w19a_3a_rr25=per_q_outputs["3a"]["w19a_baseline"]["rr25"],
        w19a_3a_fr=per_q_outputs["3a"]["w19a_baseline"]["first_rank"],
        w19a_3a_ph=per_q_outputs["3a"]["w19a_baseline"]["pool_hit"],
        w19a_3b_rr25=per_q_outputs["3b"]["w19a_baseline"]["rr25"],
        w19a_3b_fr=per_q_outputs["3b"]["w19a_baseline"]["first_rank"],
        w19a_3b_ph=per_q_outputs["3b"]["w19a_baseline"]["pool_hit"],
        exp2_tiered_3a_rr25=per_q_outputs["3a"]["exp2_bio_tiered"]["rr25"],
        exp2_tiered_3a_fr=per_q_outputs["3a"]["exp2_bio_tiered"]["first_rank"],
        exp2_tiered_3a_ph=per_q_outputs["3a"]["exp2_bio_tiered"]["pool_hit"],
        exp2_tiered_3b_rr25=per_q_outputs["3b"]["exp2_bio_tiered"]["rr25"],
        exp2_tiered_3b_fr=per_q_outputs["3b"]["exp2_bio_tiered"]["first_rank"],
        exp2_tiered_3b_ph=per_q_outputs["3b"]["exp2_bio_tiered"]["pool_hit"],
    )

    payload = {
        "schema_version": "w20c_exp2_bioactive/v1",
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "max_surviving_3b_parent_tanimoto": round(max_surv_3b_tan, 6),
        "n_queries": int(n_q),
        "n_parents_tier0": 693218,
        "n_parents_tier1": int((p_tier == 1).sum()),
        "n_parents_total": int(len(parents)),
        "pool_overhead": {
            "t0_3a_cands_per_mol": C.dist_summary(n_cands_t0_3a),
            "all_3a_cands_per_mol": C.dist_summary(n_cands_all_3a),
            "poslo_3a_cands_per_mol": C.dist_summary(n_cands_poslo_3a),
            "t0_3b_cands_per_mol": C.dist_summary(n_cands_t0_3b),
            "all_3b_cands_per_mol": C.dist_summary(n_cands_all_3b),
            "mean_cands_ratio_all_vs_w19a_3a": round(float(n_cands_all_3a.mean() / max(1.0, n_cands_t0_3a.mean())), 4),
            "mean_cands_ratio_poslo_vs_w19a_3a": round(float(n_cands_poslo_3a.mean() / max(1.0, n_cands_t0_3a.mean())), 4),
            "total_pairs_all": int(n_tot),
            "total_unique_smiles_all": int(n_uniq),
        },
        "runtime": {
            "enum_wall_s": round(enum_wall_s, 2),
            "enum_1core_t0_s": C.dist_summary(per_q_s_t0),
            "enum_1core_t1_s": C.dist_summary(per_q_s_t1),
            "enum_1core_total_s": C.dist_summary(per_q_s_tot),
            "enum_runtime_ratio_all_vs_w19a": round(float(per_q_s_tot.mean() / max(1e-6, per_q_s_t0.mean())), 4),
            **score_timing,
            "total_seconds": round(time.time() - t_all, 2),
        },
        "results": variants_eval,
    }
    out_json = RES_DIR / "exp2_bioactive_report.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    C.log(f"Saved {out_json} in {payload['runtime']['total_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
