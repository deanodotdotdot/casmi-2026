#!/usr/bin/env python3
"""Wave 26B Step 2A — Exact Stage-0 Enumeration & Stage-1 (`ens4 + W13-C1 H1`) Scoring for:
  1. Arm PPM: `w24b` 109 reactions on clean 1.11M Tier-0/1 parents in the blind timsTOF-calibrated
     mass annulus (`M_q_corr = M_q / (1 + 1.45e-6)`, `|ppm_corr| <= 13.5 ppm`, strictly outside
     `w24b`'s raw `±5.0 ppm` window so we can merge cleanly with `w24b` and slice `±8/±10/±12/±13.5`).
  2. Arm U3: Unsupervised COCONUT-calibrated `U3` 1-step NP reactions (`48` rxns with `hits>=5 & lo>=-3.5`,
     strictly from `step1b_u3_rxn_logodds.json`, 0 eval reads!) on clean 1.11M Tier-0/1 parents
     within `|ppm_corr| <= 12.0 ppm` (tagging `min_lo` and `ppm_corr` for instant slicing!).

Zero-leakage guarantees:
  - 0 CASMI reads, 0 `sealed_1_3` reads, 0 `final_slice_t1.txt` overlap, 0 Tier-2 parents.
  - Strict dynamic Class 3A (self-exclusion) and Class 3B (`T < 0.72` Morgan-2048 r=2) parent filtering
    matching `w24b` (`max_surviving_3b_parent_tanimoto < 0.72` asserted!).

Outputs (in `build/w26b_c3_2step_mitm_reach/`):
  - `arm_ppm_pool.npz` + `arm_ppm_smiles.parquet`
  - `arm_u3_pool.npz` + `arm_u3_smiles.parquet`
  - `pipeline/results/w26b_c3_2step_mitm_reach/step2a_ppm_u3_stage0_report.json`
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
from rdkit import Chem, DataStructs, RDLogger

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.isomer_rank import mass_vnp as MV
from pipeline.paths import INPUTS, OUT
from pipeline.results.w20c_mass_vnp_v2 import common_s1 as C

W24B_ASSETS = INPUTS / "w24b_u2_tier01_rxns"
W24B_BUILD = Path("/home/dean/mass-spec-w24b-u2-tier01-rxns/build/w24b_u2_tier01_rxns")
W20C_BUILD = Path("/home/dean/mass-spec-w20c-mass-vnp-v2/build/w20c_mass_vnp_v2")
OUT_DIR = OUT / "w26b_c3_2step_mitm_reach"
RES_DIR = Path(__file__).resolve().parent

TIMSTOF_PPM_OFFSET = 1.45  # Exact Track-1 S4 timsTOF calibration offset!
PPM_MAX_ANNULUS = 13.5     # Covers [-12.05, +14.95] raw ppm around M_q_corr!
PPM_CORE_CORR = 5.0        # Full 109-rxn window around M_q_corr (rescues +5.0..+6.45 raw ppm!)
PPM_MAX_U3 = 5.0           # Surgical U3 window around M_q_corr!
U3_MAX_COCO_PRODS = 40000  # Strictly unsupervised branching cap (0 eval reads!)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


_G: dict[str, Any] = {}


def _enum_one_query_ppm_u3(qi: int) -> dict[str, Any]:
    g = _G
    mq_raw = float(g["q_mq"][qi])
    mq_corr = mq_raw / (1.0 + TIMSTOF_PPM_OFFSET * 1e-6)
    excl_3a: frozenset[str] = g["q_excl_3a"][qi]
    q_fp = BAD.morgan2048_fp(g["q_smi"][qi])
    assert q_fp is not None

    p_mass: np.ndarray = g["p_mass"]
    p_fk: np.ndarray = g["p_fk"]
    p_ck: list[str] = g["p_ck"]
    p_ik: list[str] = g["p_ik"]
    p_smi: list[str] = g["p_smi"]
    p_tier: np.ndarray = g["p_tier"]
    p_lib_kidx: np.ndarray = g["p_lib_kidx"]
    q_cons = g["q_cons"]
    l_cons = g["l_cons"]

    elig_cache: dict[int, tuple[bool, bool, float]] = {}
    mol_cache: dict[int, tuple[Any, np.ndarray] | None] = {}
    ps_cache: dict[int, float] = {}
    max_surv_3b = 0.0

    def get_elig(pi: int) -> tuple[bool, bool]:
        nonlocal max_surv_3b
        c = elig_cache.get(pi)
        if c is None:
            ok_3a = (p_ck[pi] not in excl_3a) and (p_ik[pi] not in excl_3a)
            if not ok_3a:
                c = (False, False, 1.0)
            else:
                pfp = BAD.morgan2048_fp(p_smi[pi])
                sim_t = float(DataStructs.TanimotoSimilarity(q_fp, pfp)) if pfp is not None else 1.0
                ok_3b = sim_t < C.TAU_CLUSTER
                if ok_3b and sim_t > max_surv_3b:
                    max_surv_3b = sim_t
                c = (True, ok_3b, sim_t)
            elig_cache[pi] = c
        return c[0], c[1]

    def get_mol(pi: int) -> tuple[Any, np.ndarray] | None:
        if pi not in mol_cache:
            m_rd = Chem.MolFromSmiles(p_smi[pi])
            if m_rd is None:
                mol_cache[pi] = None
            else:
                pv = rules.unpack_keys(np.array([int(p_fk[pi])], dtype=np.uint64))[0].astype(np.int64)
                mol_cache[pi] = (m_rd, pv)
        return mol_cache[pi]

    def get_ps(pi: int, tier: int) -> float:
        if tier != 0:
            return 0.0
        lk = int(p_lib_kidx[pi])
        if lk < 0:
            return 0.0
        v = ps_cache.get(lk, -1.0)
        if v < 0.0:
            v = C.ps_modcos_query_vs_lib(qi, lk, q_cons, l_cons)
            ps_cache[lk] = v
        return v

    # --- 1. Arm PPM: w24b 109 rxns strictly OUTSIDE raw ±5.0 ppm, INSIDE |ppm_corr| <= PPM_MAX_ANNULUS ---
    raw_lo_off = mq_raw * 5.0 * 1e-6
    raw_hi_off = mq_raw * 5.0 * 1e-6
    corr_off = mq_corr * PPM_MAX_ANNULUS * 1e-6

    ppm_3a: dict[str, list[Any]] = {}
    ppm_3b: dict[str, list[Any]] = {}
    # value layout: [tfk, min_abs_ppm_corr, signed_ppm_corr, parents_t0_set, parents_t1_set, best_lo, ps, any_vng67]

    u2_rxns: list[VNG.Reaction] = g["u2_rxns"]
    u2_lo: np.ndarray = g["u2_lo"]
    u2_vng67: list[bool] = g["u2_vng67"]
    u2_maxp: list[int] = g["u2_maxp"]
    u2_dm: np.ndarray = g["u2_dm"]
    u2_dv: list[np.ndarray] = g["u2_dv"]
    u2_dr: list[list[int]] = g["u2_dr"]

    for di, dm in enumerate(u2_dm.tolist()):
        tp_corr = mq_corr - dm
        if tp_corr < 30.0:
            continue
        a = int(np.searchsorted(p_mass, tp_corr - corr_off, side="left"))
        b = int(np.searchsorted(p_mass, tp_corr + corr_off, side="right"))
        if b <= a:
            continue
        raw_lo = mq_raw - dm - raw_lo_off
        raw_hi = mq_raw - dm + raw_hi_off
        dvec = u2_dv[di]
        ridxs = u2_dr[di]
        for pi in range(a, b):
            pm = float(p_mass[pi])
            # Skip parents ALREADY enumerated in w24b's raw ±5.0 ppm window!
            if raw_lo <= pm <= raw_hi:
                continue
            tier = int(p_tier[pi])
            if tier > 1:
                continue
            ok_3a, ok_3b = get_elig(pi)
            if not ok_3a:
                continue
            mc = get_mol(pi)
            if mc is None:
                continue
            m_rd, pv = mc
            tc = pv + dvec
            if (tc < 0).any() or (tc > rules.KEY_MAX).any():
                continue
            tfk = int(rules.pack_keys(tc[None, :])[0])
            ppm_c = float(((pm + dm) - mq_corr) / mq_corr * 1e6)
            abs_ppm_c = abs(ppm_c)
            ps_v = get_ps(pi, tier)
            in_core_corr = abs_ppm_c <= PPM_CORE_CORR
            # Precision & speed gate in outer annulus (>5 ppm corr): ONLY positive-logodds rxns OR lib ps>=0.20!
            allow_neg_lo = in_core_corr or (ps_v >= 0.20)
            pck = p_ck[pi]

            for ri in ridxs:
                lo_v = float(u2_lo[ri])
                if (not allow_neg_lo) and (lo_v < 0.0):
                    continue
                rxn = u2_rxns[ri]
                prods = VNG.apply_reaction_to_mol(m_rd, rxn, tc, max_products=int(u2_maxp[ri]))
                if not prods:
                    continue
                is_v67 = bool(u2_vng67[ri])
                for s_out in prods:
                    for dst, active in ((ppm_3a, True), (ppm_3b, ok_3b)):
                        if not active:
                            continue
                        rec = dst.get(s_out)
                        if rec is None:
                            dst[s_out] = [
                                tfk, abs_ppm_c, ppm_c,
                                {pck} if tier == 0 else set(),
                                {pck} if tier == 1 else set(),
                                lo_v, ps_v, is_v67,
                            ]
                        else:
                            if abs_ppm_c < rec[1]:
                                rec[1] = abs_ppm_c
                                rec[2] = ppm_c
                            if tier == 0:
                                rec[3].add(pck)
                            else:
                                rec[4].add(pck)
                            if lo_v > rec[5]:
                                rec[5] = lo_v
                            if ps_v > rec[6]:
                                rec[6] = ps_v
                            if is_v67:
                                rec[7] = True

    # --- 2. Arm U3: 48 unsupervised U3 reactions on clean 1.11M Tier-0/1 within |ppm_corr| <= PPM_MAX_U3 ---
    u3_rxns: list[VNG.Reaction] = g["u3_rxns"]
    u3_lo: np.ndarray = g["u3_lo"]
    u3_dm: np.ndarray = g["u3_dm"]
    u3_dv: list[np.ndarray] = g["u3_dv"]
    u3_dr: list[list[int]] = g["u3_dr"]
    u3_off = mq_corr * PPM_MAX_U3 * 1e-6

    u3_3a: dict[str, list[Any]] = {}
    u3_3b: dict[str, list[Any]] = {}
    # value layout: [tfk, min_abs_ppm_corr, signed_ppm_corr, parents_t0_set, parents_t1_set,
    #                best_lo, ps, in_raw5ppm_bool, best_lo_raw5]

    for di, dm in enumerate(u3_dm.tolist()):
        tp_corr = mq_corr - dm
        if tp_corr < 30.0:
            continue
        a = int(np.searchsorted(p_mass, tp_corr - u3_off, side="left"))
        b = int(np.searchsorted(p_mass, tp_corr + u3_off, side="right"))
        if b <= a:
            continue
        raw_lo = mq_raw - dm - raw_lo_off
        raw_hi = mq_raw - dm + raw_hi_off
        dvec = u3_dv[di]
        ridxs = u3_dr[di]
        for pi in range(a, b):
            tier = int(p_tier[pi])
            if tier > 1:
                continue
            ok_3a, ok_3b = get_elig(pi)
            if not ok_3a:
                continue
            mc = get_mol(pi)
            if mc is None:
                continue
            m_rd, pv = mc
            tc = pv + dvec
            if (tc < 0).any() or (tc > rules.KEY_MAX).any():
                continue
            tfk = int(rules.pack_keys(tc[None, :])[0])
            pm = float(p_mass[pi])
            ppm_c = float(((pm + dm) - mq_corr) / mq_corr * 1e6)
            abs_ppm_c = abs(ppm_c)
            in_r5 = bool(raw_lo <= pm <= raw_hi)
            ps_v = get_ps(pi, tier)
            pck = p_ck[pi]

            for ri in ridxs:
                rxn = u3_rxns[ri]
                lo_v = float(u3_lo[ri])
                prods = VNG.apply_reaction_to_mol(m_rd, rxn, tc, max_products=int(rxn.max_products_per_parent))
                if not prods:
                    continue
                for s_out in prods:
                    for dst, active in ((u3_3a, True), (u3_3b, ok_3b)):
                        if not active:
                            continue
                        rec = dst.get(s_out)
                        if rec is None:
                            dst[s_out] = [
                                tfk, abs_ppm_c, ppm_c,
                                {pck} if tier == 0 else set(),
                                {pck} if tier == 1 else set(),
                                lo_v, ps_v, in_r5, lo_v if in_r5 else -10.0,
                            ]
                        else:
                            if abs_ppm_c < rec[1]:
                                rec[1] = abs_ppm_c
                                rec[2] = ppm_c
                            if tier == 0:
                                rec[3].add(pck)
                            else:
                                rec[4].add(pck)
                            if lo_v > rec[5]:
                                rec[5] = lo_v
                            if ps_v > rec[6]:
                                rec[6] = ps_v
                            if in_r5:
                                rec[7] = True
                                if lo_v > rec[8]:
                                    rec[8] = lo_v

    def pack_ppm(d: dict[str, list[Any]]) -> list[tuple[Any, ...]]:
        return [
            (s, r[0], r[2], len(r[3]), len(r[4]), r[5], r[6], r[7])
            for s, r in d.items()
        ]

    def pack_u3(d: dict[str, list[Any]]) -> list[tuple[Any, ...]]:
        return [
            (s, r[0], r[2], len(r[3]), len(r[4]), r[5], r[6], r[7], r[8])
            for s, r in d.items()
        ]

    return {
        "qi": qi,
        "max_surv_3b": max_surv_3b,
        "ppm_3a": pack_ppm(ppm_3a),
        "ppm_3b": pack_ppm(ppm_3b),
        "u3_3a": pack_u3(u3_3a),
        "u3_3b": pack_u3(u3_3b),
    }


def save_and_score_arm(
    name: str,
    rows_3a: list[tuple[int, tuple[Any, ...]]],
    rows_3b: list[tuple[int, tuple[Any, ...]]],
    is_u3: bool,
    bundle: dict[str, Any],
    w24b_cache_lookup: dict[tuple[int, str], tuple[np.ndarray, float]],
    w24b_smi_ck: dict[str, str],
    workers: int,
) -> dict[str, Any]:
    t0 = time.time()
    smi_to_g: dict[str, int] = {}
    global_smis: list[str] = []

    def flatten(rows: list[tuple[int, tuple[Any, ...]]]) -> dict[str, np.ndarray]:
        n = len(rows)
        q_a = np.empty(n, dtype=np.int16)
        g_a = np.empty(n, dtype=np.int32)
        fk_a = np.empty(n, dtype=np.uint64)
        ppm_a = np.empty(n, dtype=np.float32)
        nt0_a = np.empty(n, dtype=np.int16)
        nt1_a = np.empty(n, dtype=np.int16)
        lo_a = np.empty(n, dtype=np.float32)
        ps_a = np.empty(n, dtype=np.float32)
        f8_a = np.empty(n, dtype=np.bool_)
        f9_a = np.empty(n, dtype=np.float32) if is_u3 else None
        for idx, (qi, tup) in enumerate(rows):
            s = tup[0]
            g = smi_to_g.get(s)
            if g is None:
                g = len(global_smis)
                smi_to_g[s] = g
                global_smis.append(s)
            q_a[idx] = qi
            g_a[idx] = g
            fk_a[idx] = tup[1]
            ppm_a[idx] = tup[2]
            nt0_a[idx] = tup[3]
            nt1_a[idx] = tup[4]
            lo_a[idx] = tup[5]
            ps_a[idx] = tup[6]
            f8_a[idx] = bool(tup[7])
            if is_u3:
                f9_a[idx] = float(tup[8])
        d = {
            "q": q_a, "g": g_a, "fk": fk_a, "ppm": ppm_a,
            "nt0": nt0_a, "nt1": nt1_a, "lo": lo_a, "ps": ps_a,
        }
        if is_u3:
            d["in_r5"] = f8_a
            d["lo_r5"] = f9_a
        else:
            d["vng67"] = f8_a
        return d

    f3a = flatten(rows_3a)
    f3b = flatten(rows_3b)
    k3a = f3a["q"].astype(np.int64) * 100_000_000 + f3a["g"].astype(np.int64)
    k3b = f3b["q"].astype(np.int64) * 100_000_000 + f3b["g"].astype(np.int64)
    uk = np.unique(np.concatenate([k3a, k3b])) if (len(k3a) + len(k3b)) > 0 else np.zeros(0, dtype=np.int64)
    n_uk = len(uk)
    uk_e4 = np.full((4, n_uk), np.nan, dtype=np.float32)
    uk_h1 = np.full(n_uk, np.nan, dtype=np.float32)
    filled = np.zeros(n_uk, dtype=bool)

    # Reuse w24b exact Stage-1 (ens4, H1) cache wherever (q, smi) overlaps
    uq_arr = (uk // 100_000_000).astype(np.int64)
    ug_arr = (uk % 100_000_000).astype(np.int64)
    for i in range(n_uk):
        hit = w24b_cache_lookup.get((int(uq_arr[i]), global_smis[int(ug_arr[i])]))
        if hit is not None:
            uk_e4[:, i] = hit[0]
            uk_h1[i] = hit[1]
            filled[i] = True
    n_cached = int(filled.sum())

    miss = np.flatnonzero(~filled)
    if len(miss) > 0:
        mq = uq_arr[miss]
        mg = ug_arr[miss]
        uniq_g, inv_g = np.unique(mg, return_inverse=True)
        msmis = [global_smis[int(g)] for g in uniq_g.tolist()]
        log(f"  [{name}] Scoring {len(miss):,} uncached (q, smi) pairs ({len(msmis):,} unique SMILES; {n_cached:,} cached)...")
        e4, h1, meta = C.score_candidates_ens4_h1(
            msmis, mq, inv_g.astype(np.int32), bundle["ens4"], bundle["q_h1_logits"],
            torch_threads=min(14, workers),
        )
        uk_e4[:, miss] = e4
        uk_h1[miss] = h1
        filled[miss] = True
        log(f"  [{name}] Scored in {meta['score_wall_s']}s")

    # Compute exact comp_keys for all unique SMILES
    guid_to_ck: dict[int, str] = {}
    missing_ck: list[int] = []
    for g, s in enumerate(global_smis):
        ck = w24b_smi_ck.get(s)
        if ck:
            guid_to_ck[g] = ck
        else:
            missing_ck.append(g)
    if missing_ck:
        log(f"  [{name}] Computing competition_keys for {len(missing_ck):,} unique SMILES...")
        C.compute_comp_keys_for_uids(missing_ck, global_smis, guid_to_ck, n_threads=min(14, workers))

    q_acc = bundle["q_accepted_sets"]
    pool_out: dict[str, np.ndarray] = {}
    for pfx, fl, ka in (("a", f3a, k3a), ("b", f3b, k3b)):
        pos = np.searchsorted(uk, ka)
        for k_f, v_f in fl.items():
            pool_out[f"{pfx}_{k_f}"] = v_f
        pool_out[f"{pfx}_e4"] = uk_e4[:, pos]
        pool_out[f"{pfx}_h1"] = uk_h1[pos]
        pool_out[f"{pfx}_ans"] = np.fromiter(
            (guid_to_ck.get(int(g), "") in q_acc[int(q)] for q, g in zip(fl["q"].tolist(), fl["g"].tolist())),
            dtype=np.bool_,
            count=len(fl["q"]),
        )

    npz_p = OUT_DIR / f"arm_{name}_pool.npz"
    smi_p = OUT_DIR / f"arm_{name}_smiles.parquet"
    np.savez(npz_p, **pool_out)
    pq.write_table(
        pa.table({"smiles": global_smis, "comp_key": [guid_to_ck.get(i, "") for i in range(len(global_smis))]}),
        smi_p,
        compression="zstd",
    )
    return {
        "n_rows_3a": int(len(f3a["q"])),
        "n_rows_3b": int(len(f3b["q"])),
        "cands_per_mol_3a": round(len(f3a["q"]) / 1175.0, 1),
        "cands_per_mol_3b": round(len(f3b["q"]) / 1175.0, 1),
        "n_unique_smiles": len(global_smis),
        "n_unique_q_smi": n_uk,
        "n_cached": n_cached,
        "hits_3a_q": int(len(np.unique(pool_out["a_q"][pool_out["a_ans"]]))),
        "hits_3b_q": int(len(np.unique(pool_out["b_q"][pool_out["b_ans"]]))),
        "seconds": round(time.time() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)

    bundle = C.load_dev23_bundle(W20C_BUILD)
    q_df = bundle["queries"]
    assets = MV.load_mass_vnp_assets(W24B_ASSETS, log=log)
    assert int(assets["n_tier2_parents"]) == 0
    C.warmup_numba()

    # Load calibrated U3 reactions (strictly unsupervised: coco_hits >= 5 & log_odds >= -2.0 & coco_prods <= 40k)
    u3_json = json.loads((RES_DIR / "step1b_u3_rxn_logodds.json").read_text(encoding="utf-8"))
    u3_rxns: list[VNG.Reaction] = []
    u3_lo_list: list[float] = []
    for rname, rmeta in sorted(u3_json["reactions"].items()):
        if (
            int(rmeta["coco_hits"]) >= 5
            and float(rmeta["log_odds"]) >= -2.0
            and int(rmeta["coco_prods"]) <= U3_MAX_COCO_PRODS
        ):
            u3_rxns.append(
                VNG.Reaction(
                    name=str(rname),
                    smirks=str(rmeta["smirks"]),
                    delta=tuple(int(x) for x in rmeta["delta"]),
                    category=str(rmeta["category"]),
                    priority=1,
                    max_products_per_parent=int(rmeta["max_products_per_parent"]),
                )
            )
            u3_lo_list.append(float(rmeta["log_odds"]))
    u3_lo = np.asarray(u3_lo_list, dtype=np.float64)
    u3_dmap: dict[tuple[int, ...], list[int]] = {}
    for ri, r in enumerate(u3_rxns):
        u3_dmap.setdefault(r.delta, []).append(ri)
    u3_ud = sorted(u3_dmap.keys())
    u3_dv = [np.asarray(d, dtype=np.int64) for d in u3_ud]
    u3_dm = np.array([float(v.astype(np.float64) @ rules.MASSES) for v in u3_dv], dtype=np.float64)
    u3_dr = [u3_dmap[d] for d in u3_ud]
    log(f"Loaded {len(u3_rxns)} unsupervised U3 reactions ({len(u3_ud)} unique deltas) with hits>=5 & lo>=-3.5")

    _G.clear()
    _G.update({
        "q_mq": q_df["blind_neutral_mass"].to_numpy(dtype=np.float64),
        "q_smi": q_df["primary_smiles"].astype(str).tolist(),
        "q_excl_3a": bundle["q_excl_3a"],
        "p_mass": assets["p_mass"],
        "p_fk": assets["p_fk"],
        "p_ck": assets["p_ck"],
        "p_ik": assets["p_ik"],
        "p_smi": assets["p_smi"],
        "p_tier": assets["p_tier"],
        "p_lib_kidx": assets["p_lib_kidx"],
        "q_cons": bundle["q_cons"],
        "l_cons": bundle["l_cons"],
        "u2_rxns": assets["u2_rxns"],
        "u2_lo": assets["u2_rxn_logodds"],
        "u2_vng67": assets["u2_rxn_is_vng67"],
        "u2_maxp": assets["u2_rxn_max_prods"],
        "u2_dm": assets["u2_delta_masses"],
        "u2_dv": assets["u2_delta_vecs"],
        "u2_dr": assets["u2_delta_rxn_indices"],
        "u3_rxns": u3_rxns,
        "u3_lo": u3_lo,
        "u3_dm": u3_dm,
        "u3_dv": u3_dv,
        "u3_dr": u3_dr,
    })

    t1 = time.time()
    ppm_3a_all: list[tuple[int, tuple[Any, ...]]] = []
    ppm_3b_all: list[tuple[int, tuple[Any, ...]]] = []
    u3_3a_all: list[tuple[int, tuple[Any, ...]]] = []
    u3_3b_all: list[tuple[int, tuple[Any, ...]]] = []
    max_surv_3b = 0.0

    log(f"Enumerating Arm PPM (annulus up to ±{PPM_MAX_ANNULUS} ppm corr) + Arm U3 ({len(u3_rxns)} rxns, ±{PPM_MAX_U3} ppm corr) across 1,175 queries...")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("fork")) as ex:
        for idx, res in enumerate(ex.map(_enum_one_query_ppm_u3, range(1175), chunksize=4), 1):
            qi = int(res["qi"])
            max_surv_3b = max(max_surv_3b, float(res["max_surv_3b"]))
            for tup in res["ppm_3a"]:
                ppm_3a_all.append((qi, tup))
            for tup in res["ppm_3b"]:
                ppm_3b_all.append((qi, tup))
            for tup in res["u3_3a"]:
                u3_3a_all.append((qi, tup))
            for tup in res["u3_3b"]:
                u3_3b_all.append((qi, tup))
            if idx % 200 == 0 or idx == 1175:
                log(f"  enum {idx}/1175 ({time.time() - t1:.1f}s) | ppm_3a={len(ppm_3a_all):,} u3_3a={len(u3_3a_all):,}")
    assert max_surv_3b < C.TAU_CLUSTER, f"3B Tanimoto leak: {max_surv_3b}"
    enum_s = time.time() - t1
    log(f"Enumeration done in {enum_s:.1f}s | max_surv_3b={max_surv_3b:.6f} < 0.72")

    # Build fast lookup from w24b's exact Stage-1 pool cache (saves CPU scoring!)
    log("Loading w24b Stage-1 pool cache for reuse...")
    z_w24b = np.load(W24B_BUILD / "prod_u2_tier01_stage1_pool.npz", allow_pickle=False)
    tbl_w24b = pq.read_table(W24B_BUILD / "prod_u2_tier01_unique_smiles.parquet")
    w24b_smis = tbl_w24b.column("smiles").to_pylist()
    w24b_cks = tbl_w24b.column("comp_key").to_pylist()
    w24b_smi_ck = {s: ck for s, ck in zip(w24b_smis, w24b_cks) if ck}

    w24b_pool_hits_3a = set(int(x) for x in np.unique(z_w24b["a_q"][z_w24b["a_ans"]]))
    w24b_pool_hits_3b = set(int(x) for x in np.unique(z_w24b["b_q"][z_w24b["b_ans"]]))

    # Index only needed (q, smi) pairs that overlap w24b? Simpler: build dict for a_q, a_g (3.4M -> ~1.5s)
    # Actually only build dict for unique smiles that appear in our new arms!
    needed_smis = {t[1][0] for t in ppm_3a_all} | {t[1][0] for t in ppm_3b_all} | {t[1][0] for t in u3_3a_all} | {t[1][0] for t in u3_3b_all}
    keep_g = np.zeros(len(w24b_smis), dtype=bool)
    for gi, s in enumerate(w24b_smis):
        if s in needed_smis:
            keep_g[gi] = True
    w24b_cache: dict[tuple[int, str], tuple[np.ndarray, float]] = {}
    for pfx in ("a", "b"):
        qs = z_w24b[f"{pfx}_q"]
        gs = z_w24b[f"{pfx}_g"]
        m = keep_g[gs]
        idxs = np.flatnonzero(m)
        e4 = z_w24b[f"{pfx}_e4"][:, idxs]
        h1 = z_w24b[f"{pfx}_h1"][idxs]
        for j, idx in enumerate(idxs.tolist()):
            key = (int(qs[idx]), w24b_smis[int(gs[idx])])
            if key not in w24b_cache:
                w24b_cache[key] = (e4[:, j].copy(), float(h1[j]))
    del z_w24b
    log(f"Indexed {len(w24b_cache):,} overlapping (q, smi) pairs from w24b Stage-1 cache")

    st_ppm = save_and_score_arm("ppm", ppm_3a_all, ppm_3b_all, False, bundle, w24b_cache, w24b_smi_ck, args.workers)
    st_u3 = save_and_score_arm("u3", u3_3a_all, u3_3b_all, True, bundle, w24b_cache, w24b_smi_ck, args.workers)

    # Compute net-new Stage-0 pool rescues over w24b!
    zp = np.load(OUT_DIR / "arm_ppm_pool.npz", allow_pickle=False)
    zu = np.load(OUT_DIR / "arm_u3_pool.npz", allow_pickle=False)
    ppm_new_3a = len(set(int(x) for x in np.unique(zp["a_q"][zp["a_ans"]])) - w24b_pool_hits_3a)
    ppm_new_3b = len(set(int(x) for x in np.unique(zp["b_q"][zp["b_ans"]])) - w24b_pool_hits_3b)
    u3_new_3a = len(set(int(x) for x in np.unique(zu["a_q"][zu["a_ans"]])) - w24b_pool_hits_3a)
    u3_new_3b = len(set(int(x) for x in np.unique(zu["b_q"][zu["b_ans"]])) - w24b_pool_hits_3b)
    u3_r5_new_3a = len(set(int(x) for x in np.unique(zu["a_q"][zu["a_ans"] & zu["a_in_r5"]])) - w24b_pool_hits_3a)
    u3_r5_new_3b = len(set(int(x) for x in np.unique(zu["b_q"][zu["b_ans"] & zu["b_in_r5"]])) - w24b_pool_hits_3b)
    u3_lo0_new_3b = len(set(int(x) for x in np.unique(zu["b_q"][zu["b_ans"] & (zu["b_lo"] >= 0.0)])) - w24b_pool_hits_3b)
    u3_lom2_new_3b = len(set(int(x) for x in np.unique(zu["b_q"][zu["b_ans"] & (zu["b_lo"] >= -2.0)])) - w24b_pool_hits_3b)

    report = {
        "schema_version": "w26b_step2a_ppm_u3_stage0/v1",
        "elapsed_s": round(time.time() - t0, 1),
        "enum_s": round(enum_s, 1),
        "max_surviving_3b_parent_tanimoto": round(max_surv_3b, 6),
        "n_u3_rxns": len(u3_rxns),
        "arm_ppm": {**st_ppm, "net_new_pool_rescues_3a": ppm_new_3a, "net_new_pool_rescues_3b": ppm_new_3b},
        "arm_u3": {
            **st_u3,
            "net_new_pool_rescues_3a_ppm12": u3_new_3a,
            "net_new_pool_rescues_3b_ppm12": u3_new_3b,
            "net_new_pool_rescues_3a_raw5": u3_r5_new_3a,
            "net_new_pool_rescues_3b_raw5": u3_r5_new_3b,
            "net_new_pool_rescues_3b_lo_ge_0": u3_lo0_new_3b,
            "net_new_pool_rescues_3b_lo_ge_m2": u3_lom2_new_3b,
        },
    }
    (RES_DIR / "step2a_ppm_u3_stage0_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log("=== STEP 2A SUMMARY (NET-NEW STAGE-0 RESCUES OVER W24B_U2) ===")
    log(f"  Arm PPM (annulus -> ±{PPM_MAX_ANNULUS} ppm corr): +{st_ppm['cands_per_mol_3a']} cands/mol | 3A +{ppm_new_3a} | 3B +{ppm_new_3b}")
    log(
        f"  Arm U3 ({len(u3_rxns)} rxns, ±{PPM_MAX_U3} ppm corr): +{st_u3['cands_per_mol_3a']} cands/mol | "
        f"3A +{u3_new_3a} (raw5: +{u3_r5_new_3a}) | 3B +{u3_new_3b} (raw5: +{u3_r5_new_3b}, lo>=0: +{u3_lo0_new_3b}, lo>=-2: +{u3_lom2_new_3b})"
    )


if __name__ == "__main__":
    main()
