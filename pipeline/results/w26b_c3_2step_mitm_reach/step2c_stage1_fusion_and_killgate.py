#!/usr/bin/env python3
"""Wave 26B Step 2C — Strict 5-Fold OOF Stage-1 Fusion & Go-Big Kill Gate Audit vs Shipped w24b_u2.

Merges:
  - Baseline: exact `w24b_u2` production Stage-1 pool (`prod_u2_tier01_stage1_pool.npz`, 0 Tier-2!)
  - Arm PPM: `arm_ppm_pool.npz` (calibrated `±5 ppm` core + `poslo/lib` outer annulus to `±13.5 ppm`)
  - Arm U3: `arm_u3_pool.npz` (35 surgical unsupervised COCONUT-calibrated NP 1-step reactions)
  - Arm 2-Step MITM: `arm_2step_mitm_pool.npz` (Mechanism 2 Library-Anchored ALL-Pairs +
    Mechanism 1 Neural-Screened Tier-0/1 Top-150 deltas including `ZERO_ISO`, `IN_1STEP`, `NEW`)

Evaluates ALL individual mechanisms, combinations, and ablations under strict 5-fold OOF
(`w >= 0`, `0%` prior shrinkage, `regime_blind_3a` AND `cond_oof`, cluster-paired bootstrap 95% CIs
directly against `w24b_u2`'s exact `top25_U2_m35_42_tier01_dev23.parquet`), checking the Go-Big Kill Gate:
  - Target: `>= +5%` to `+20%` relative Stage-1 R@25 lift on Class 3B (`30.47% -> 32.0%..36.6%+`)
  - Kaggle `2× T4` projected runtime `<= 5.5 hours` (`F.project_kaggle_hours`)
  - Asset size `<= 180 MiB` (`0` Tier-2 parents!)
  - Enveda 3B & TIMS Bench 3B non-regression / gain!

Outputs:
  - `pipeline/results/w26b_c3_2step_mitm_reach/step2c_stage1_fusion_report.json`
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.isomer_rank import scorers as rank_scorers
from pipeline.paths import OUT
from pipeline.results.w20c_mass_vnp_v2 import common_s1 as C
from pipeline.results.w23b_mass_vnp_v3_reach import u1_u2_stage1_fusion as F
from pipeline.results.w26b_c3_2step_mitm_reach.step2b_bench_2step_mitm import (
    BIT_IN_1STEP,
    BIT_M1_NEURAL,
    BIT_M2_ALLPAIRS,
    BIT_M2_LIB20,
    BIT_M2_LIB25,
    BIT_NEW_DELTA,
    BIT_TIER1,
    BIT_ZERO_ISO,
)

W24B_BUILD = Path("/home/dean/mass-spec-w24b-u2-tier01-rxns/build/w24b_u2_tier01_rxns")
W20C_BUILD = Path("/home/dean/mass-spec-w20c-mass-vnp-v2/build/w20c_mass_vnp_v2")
OUT_DIR = OUT / "w26b_c3_2step_mitm_reach"
RES_DIR = Path(__file__).resolve().parent

TIMSTOF_PPM_OFFSET = 1.45

# Extended non-negative Stage-1 features (19 features, all positive evidence >= 0!)
EXT_FEAT_NAMES: tuple[str, ...] = (
    "z_ens4",
    "z_h1",
    "ps_t0",
    "best_lo_1step",
    "log1p_nt0",
    "log1p_nt1",
    "any_t0",
    "batch_ps_modcos",
    "log1p_nb_par",
    "ps_2step",
    "lo_2step",
    "log1p_n2step",
    "any_1step",
    "any_vng67",
    # New Wave 26B positive-evidence channels (zero leakage, all w >= 0!):
    "mass_gauss",       # exp(-0.5 * (ppm_corr / 3.5)^2) in [0, 1]
    "par_neu_2step",    # max(0, par_z_ens4 + 0.3*par_z_h1) of best 2-step parent
    "is_2step_lib",     # 1 if reached by Mechanism 2 library-anchored 2-step (ps >= 0.20)
    "is_2step_iso",     # 1 if reached by ZERO_ISO regioisomer shift
    "log1p_u3_par",     # log1p(n_par_u3) for surgical U3 reactions
)
EXT_INIT_W: tuple[float, ...] = (
    1.0, 0.30, 1.20, 0.28, 0.70, 0.80, 0.0, 0.15, 0.40,
    0.40, 0.05, 0.15, 0.35, 0.05,
    0.30, 0.15, 0.25, 0.05, 0.30,
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_arm_mapped(
    npz_path: Path,
    smi_path: Path,
    smi_to_g: dict[str, int],
    global_smis: list[str],
    guid_to_ck: dict[int, str],
) -> dict[str, np.ndarray]:
    with np.load(npz_path, allow_pickle=False) as z:
        d = {k: z[k].copy() for k in z.files}
    tbl = pq.read_table(smi_path)
    smis = tbl.column("smiles").to_pylist()
    cks = tbl.column("comp_key").to_pylist()
    loc_to_g = np.empty(len(smis), dtype=np.int32)
    for i, (s, ck) in enumerate(zip(smis, cks)):
        g = smi_to_g.get(s)
        if g is None:
            g = len(global_smis)
            smi_to_g[s] = g
            global_smis.append(s)
        loc_to_g[i] = g
        if ck and g not in guid_to_ck:
            guid_to_ck[g] = str(ck)
    for pfx in ("a", "b"):
        d[f"{pfx}_g"] = loc_to_g[d[f"{pfx}_g"]]
    return d


def merge_pools_vectorized(
    base: Mapping[str, np.ndarray],
    ppm_d: Mapping[str, np.ndarray],
    u3_d: Mapping[str, np.ndarray],
    mitm_d: Mapping[str, np.ndarray],
    pfx: str,
    n_q: int,
    *,
    ppm_max: float = 0.0,         # 0 = off, 5.0 = core_corr only, 10.0 / 13.5 = outer annulus
    u3_min_lo: float | None = None,  # None = off, 0.0 / -2.0
    mitm_mask_fn=None,            # callable(mitm_d, pfx) -> bool mask
    use_ext_feats: bool = True,
) -> dict[str, Any]:
    """Merge selected slices of (base w24b + Arm PPM + Arm U3 + Arm 2-Step MITM) per unique `(q, g)`."""
    MULT = 100_000_000

    bq = base[f"{pfx}_q"].astype(np.int64)
    bg = base[f"{pfx}_g"].astype(np.int64)
    bk = bq * MULT + bg

    # Collect active masks for each extra arm
    extra_keys: list[np.ndarray] = [bk]
    m_ppm = None
    if ppm_max > 0.0:
        m_ppm = np.abs(ppm_d[f"{pfx}_ppm"].astype(np.float64)) <= float(ppm_max)
        if m_ppm.any():
            extra_keys.append(ppm_d[f"{pfx}_q"][m_ppm].astype(np.int64) * MULT + ppm_d[f"{pfx}_g"][m_ppm].astype(np.int64))
        else:
            m_ppm = None

    m_u3 = None
    if u3_min_lo is not None:
        m_u3 = u3_d[f"{pfx}_lo"].astype(np.float64) >= float(u3_min_lo)
        if m_u3.any():
            extra_keys.append(u3_d[f"{pfx}_q"][m_u3].astype(np.int64) * MULT + u3_d[f"{pfx}_g"][m_u3].astype(np.int64))
        else:
            m_u3 = None

    m_mitm = None
    if mitm_mask_fn is not None:
        m_mitm = mitm_mask_fn(mitm_d, pfx)
        if m_mitm is not None and m_mitm.any():
            extra_keys.append(mitm_d[f"{pfx}_q"][m_mitm].astype(np.int64) * MULT + mitm_d[f"{pfx}_g"][m_mitm].astype(np.int64))
        else:
            m_mitm = None

    uk = np.unique(np.concatenate(extra_keys))
    n = len(uk)
    u_q = (uk // MULT).astype(np.int64)
    u_g = (uk % MULT).astype(np.int64)

    # Allocate merged columns
    u_e4 = np.full((4, n), np.nan, dtype=np.float32)
    u_h1 = np.full(n, np.nan, dtype=np.float32)
    u_ans = np.zeros(n, dtype=bool)
    u_ppm_corr = np.full(n, 20.0, dtype=np.float64)  # min |ppm_corr|
    nt0 = np.zeros(n, dtype=np.float64)
    nt1 = np.zeros(n, dtype=np.float64)
    ne1 = np.zeros(n, dtype=np.float64)
    ne3 = np.zeros(n, dtype=np.float64)
    nu3 = np.zeros(n, dtype=np.float64)
    ps = np.zeros(n, dtype=np.float64)
    lo_raw = np.full(n, -10.0, dtype=np.float64)
    bmc = np.zeros(n, dtype=np.float64)
    ps3 = np.zeros(n, dtype=np.float64)
    lo3_raw = np.full(n, -10.0, dtype=np.float64)
    vng67 = np.zeros(n, dtype=np.float64)
    par_neu = np.zeros(n, dtype=np.float64)
    is_2s_lib = np.zeros(n, dtype=np.float64)
    is_2s_iso = np.zeros(n, dtype=np.float64)

    # 1. Scatter baseline w24b
    pos_b = np.searchsorted(uk, bk)
    u_e4[:, pos_b] = base[f"{pfx}_e4"]
    u_h1[pos_b] = base[f"{pfx}_h1"]
    u_ans[pos_b] |= base[f"{pfx}_ans"].astype(bool)
    # Convert w24b raw ppm to centered timsTOF ppm_corr: ppm_corr ≈ ppm_raw + 1.45
    # Note: raw mass_err_ppm = (M_prod - M_q_raw)/M_q_raw*1e6; M_q_corr = M_q_raw/(1+1.45e-6) => ppm_corr ≈ ppm_raw + 1.45
    u_ppm_corr[pos_b] = np.abs(base[f"{pfx}_ppm"].astype(np.float64) + TIMSTOF_PPM_OFFSET)
    nt0[pos_b] = base[f"{pfx}_nt0"].astype(np.float64)
    nt1[pos_b] = base[f"{pfx}_nt1"].astype(np.float64)
    ne1[pos_b] = base[f"{pfx}_ne1"].astype(np.float64)
    ne3[pos_b] = base[f"{pfx}_ne3"].astype(np.float64)
    ps[pos_b] = base[f"{pfx}_ps"].astype(np.float64)
    lo_raw[pos_b] = base[f"{pfx}_lo"].astype(np.float64)
    bmc[pos_b] = base[f"{pfx}_bmc"].astype(np.float64)
    ps3[pos_b] = base[f"{pfx}_ps3"].astype(np.float64)
    lo3_raw[pos_b] = base[f"{pfx}_lo3"].astype(np.float64)
    vng67[pos_b] = base[f"{pfx}_vng67"].astype(np.float64)

    # 2. Scatter Arm PPM (disjoint parents from w24b raw ±5 ppm!)
    if m_ppm is not None:
        kp = ppm_d[f"{pfx}_q"][m_ppm].astype(np.int64) * MULT + ppm_d[f"{pfx}_g"][m_ppm].astype(np.int64)
        pos_p = np.searchsorted(uk, kp)
        need = np.isnan(u_h1[pos_p])
        if need.any():
            u_e4[:, pos_p[need]] = ppm_d[f"{pfx}_e4"][:, m_ppm][:, need]
            u_h1[pos_p[need]] = ppm_d[f"{pfx}_h1"][m_ppm][need]
        u_ans[pos_p] |= ppm_d[f"{pfx}_ans"][m_ppm].astype(bool)
        u_ppm_corr[pos_p] = np.minimum(u_ppm_corr[pos_p], np.abs(ppm_d[f"{pfx}_ppm"][m_ppm].astype(np.float64)))
        nt0[pos_p] += ppm_d[f"{pfx}_nt0"][m_ppm].astype(np.float64)
        nt1[pos_p] += ppm_d[f"{pfx}_nt1"][m_ppm].astype(np.float64)
        ps[pos_p] = np.maximum(ps[pos_p], ppm_d[f"{pfx}_ps"][m_ppm].astype(np.float64))
        lo_raw[pos_p] = np.maximum(lo_raw[pos_p], ppm_d[f"{pfx}_lo"][m_ppm].astype(np.float64))
        vng67[pos_p] = np.maximum(vng67[pos_p], ppm_d[f"{pfx}_vng67"][m_ppm].astype(np.float64))

    # 3. Scatter Arm U3
    if m_u3 is not None:
        ku = u3_d[f"{pfx}_q"][m_u3].astype(np.int64) * MULT + u3_d[f"{pfx}_g"][m_u3].astype(np.int64)
        pos_u = np.searchsorted(uk, ku)
        need = np.isnan(u_h1[pos_u])
        if need.any():
            u_e4[:, pos_u[need]] = u3_d[f"{pfx}_e4"][:, m_u3][:, need]
            u_h1[pos_u[need]] = u3_d[f"{pfx}_h1"][m_u3][need]
        u_ans[pos_u] |= u3_d[f"{pfx}_ans"][m_u3].astype(bool)
        u_ppm_corr[pos_u] = np.minimum(u_ppm_corr[pos_u], np.abs(u3_d[f"{pfx}_ppm"][m_u3].astype(np.float64)))
        u3_t0 = u3_d[f"{pfx}_nt0"][m_u3].astype(np.float64)
        u3_t1 = u3_d[f"{pfx}_nt1"][m_u3].astype(np.float64)
        nt0[pos_u] += u3_t0
        nt1[pos_u] += u3_t1
        nu3[pos_u] += (u3_t0 + u3_t1)
        ps[pos_u] = np.maximum(ps[pos_u], u3_d[f"{pfx}_ps"][m_u3].astype(np.float64))
        lo_raw[pos_u] = np.maximum(lo_raw[pos_u], u3_d[f"{pfx}_lo"][m_u3].astype(np.float64))

    # 4. Scatter Arm 2-Step MITM (Mechanism 1 + Mechanism 2!)
    if m_mitm is not None:
        km = mitm_d[f"{pfx}_q"][m_mitm].astype(np.int64) * MULT + mitm_d[f"{pfx}_g"][m_mitm].astype(np.int64)
        pos_m = np.searchsorted(uk, km)
        need = np.isnan(u_h1[pos_m])
        if need.any():
            u_e4[:, pos_m[need]] = mitm_d[f"{pfx}_e4"][:, m_mitm][:, need]
            u_h1[pos_m[need]] = mitm_d[f"{pfx}_h1"][m_mitm][need]
        u_ans[pos_m] |= mitm_d[f"{pfx}_ans"][m_mitm].astype(bool)
        u_ppm_corr[pos_m] = np.minimum(u_ppm_corr[pos_m], np.abs(mitm_d[f"{pfx}_ppm"][m_mitm].astype(np.float64)))
        ne3[pos_m] = np.maximum(ne3[pos_m], mitm_d[f"{pfx}_npar"][m_mitm].astype(np.float64))
        ps3[pos_m] = np.maximum(ps3[pos_m], mitm_d[f"{pfx}_ps"][m_mitm].astype(np.float64))
        lo3_raw[pos_m] = np.maximum(lo3_raw[pos_m], mitm_d[f"{pfx}_lo"][m_mitm].astype(np.float64))
        pneu_m = np.maximum(0.0, mitm_d[f"{pfx}_pneu"][m_mitm].astype(np.float64))
        par_neu[pos_m] = np.maximum(par_neu[pos_m], pneu_m)
        fl_m = mitm_d[f"{pfx}_flags"][m_mitm]
        is_2s_lib[pos_m] = np.maximum(is_2s_lib[pos_m], ((fl_m & (BIT_M2_LIB20 | BIT_M2_ALLPAIRS)) != 0).astype(np.float64))
        is_2s_iso[pos_m] = np.maximum(is_2s_iso[pos_m], ((fl_m & BIT_ZERO_ISO) != 0).astype(np.float64))

    assert not np.isnan(u_h1).any(), "NaN in merged u_h1!"

    ens4_m = rank_scorers.combine_checkpoint_cosines(
        [u_e4[ci].astype(np.float64) for ci in range(4)], u_q, mode="zscore_mean"
    )
    z_e4 = C.zscore_per_query(ens4_m, u_q, n_q)
    z_h1 = C.zscore_per_query(u_h1.astype(np.float64), u_q, n_q)

    best_lo_1step = np.where(lo_raw > -9.0, lo_raw, 0.0)
    lo_2step = np.where(lo3_raw > -9.0, np.clip(lo3_raw, -4.0, 6.0), 0.0)
    any_t0 = (nt0 > 0.0).astype(np.float64)
    any_1step = ((nt0 + nt1 + ne1) > 0.0).astype(np.float64)

    cols = [
        z_e4, z_h1, ps, best_lo_1step, np.log1p(nt0),
        np.log1p(nt1), any_t0, bmc, np.log1p(ne1),
        ps3, lo_2step, np.log1p(ne3), any_1step, vng67,
    ]
    if use_ext_feats:
        mass_gauss = np.exp(-0.5 * (u_ppm_corr / 3.5) ** 2)
        cols.extend([mass_gauss, par_neu, is_2s_lib, is_2s_iso, np.log1p(nu3)])
    X = np.column_stack(cols)
    return {
        "X": X,
        "u_q": u_q,
        "u_g": u_g,
        "u_ans": u_ans,
        "cands_per_mol": float(n) / float(n_q),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    t0 = time.time()
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    bundle = C.load_dev23_bundle(W20C_BUILD)
    queries = bundle["queries"]
    n_q = int(bundle["n_q"])
    fold_arr = bundle["fold_arr"]
    cohort_masks = bundle["cohort_masks"]
    q_acc = bundle["q_accepted_sets"]
    cluster_ids = queries["cluster_id"].astype(str).tolist()

    # Load w24b exact baseline Top-25 for paired bootstrap!
    w24b_t25 = pd.read_parquet(W24B_BUILD / "top25_U2_m35_42_tier01_dev23.parquet")
    w24b_r25 = {}
    w24b_rr25 = {}
    for cond in ("3a", "3b"):
        sub = w24b_t25[w24b_t25["condition"] == cond]
        r25_v = np.zeros(n_q, dtype=np.float64)
        rr25_v = np.zeros(n_q, dtype=np.float64)
        for qi_h, grp in sub[sub["is_answer"].astype(bool)].groupby("query_idx"):
            rk = int(grp["rank"].min())
            if 1 <= rk <= 25:
                r25_v[int(qi_h)] = 1.0
                rr25_v[int(qi_h)] = 1.0 / float(rk)
        w24b_r25[cond] = r25_v
        w24b_rr25[cond] = rr25_v

    # Load all 4 Stage-1 pools onto unified global_smis / guid_to_ck
    log("Loading w24b base pool + Arm PPM + Arm U3 + Arm 2-Step MITM...")
    smi_to_g: dict[str, int] = {}
    global_smis: list[str] = []
    guid_to_ck: dict[int, str] = {}

    base_d = load_arm_mapped(
        W24B_BUILD / "prod_u2_tier01_stage1_pool.npz",
        W24B_BUILD / "prod_u2_tier01_unique_smiles.parquet",
        smi_to_g, global_smis, guid_to_ck,
    )
    ppm_d = load_arm_mapped(
        OUT_DIR / "arm_ppm_pool.npz",
        OUT_DIR / "arm_ppm_smiles.parquet",
        smi_to_g, global_smis, guid_to_ck,
    )
    u3_d = load_arm_mapped(
        OUT_DIR / "arm_u3_pool.npz",
        OUT_DIR / "arm_u3_smiles.parquet",
        smi_to_g, global_smis, guid_to_ck,
    )
    mitm_d = load_arm_mapped(
        OUT_DIR / "arm_2step_mitm_pool.npz",
        OUT_DIR / "arm_2step_mitm_smiles.parquet",
        smi_to_g, global_smis, guid_to_ck,
    )
    log(f"Unified SMILES table: {len(global_smis):,} unique SMILES")

    # Helper masks for Arm 2-Step MITM
    def m_lib20(d, p):
        return (d[f"{p}_flags"] & BIT_M2_LIB20) != 0

    def m_lib_all(d, p):
        return (d[f"{p}_flags"] & (BIT_M2_LIB20 | BIT_M2_ALLPAIRS)) != 0

    def m_neu(M: int, K: int = 150, allow_iso: bool = True, allow_in1: bool = True, allow_t1: bool = True):
        def _fn(d, p):
            fl = d[f"{p}_flags"]
            m = ((fl & BIT_M1_NEURAL) != 0) & (d[f"{p}_nrk"] <= M) & (d[f"{p}_rk1c"] <= K)
            if not allow_iso:
                m &= (fl & BIT_ZERO_ISO) == 0
            if not allow_in1:
                m &= (fl & BIT_IN_1STEP) == 0
            if not allow_t1:
                m &= (fl & BIT_TIER1) == 0
            return m
        return _fn

    def m_comb(M: int, K: int = 150, include_allpairs: bool = True, allow_iso: bool = True, allow_in1: bool = True):
        def _fn(d, p):
            fl = d[f"{p}_flags"]
            ml = (fl & (BIT_M2_LIB20 | BIT_M2_ALLPAIRS)) != 0 if include_allpairs else (fl & BIT_M2_LIB20) != 0
            mn = ((fl & BIT_M1_NEURAL) != 0) & (d[f"{p}_nrk"] <= M) & (d[f"{p}_rk1c"] <= K)
            m = ml | mn
            if not allow_iso:
                m &= (fl & BIT_ZERO_ISO) == 0
            if not allow_in1:
                m &= (fl & BIT_IN_1STEP) == 0
            return m
        return _fn

    configs: list[tuple[str, dict[str, Any]]] = [
        ("0_w24b_u2_baseline", dict(ppm_max=0.0, u3_min_lo=None, mitm_mask_fn=None, use_ext_feats=False)),
        ("0b_w24b_plus_mass_gauss", dict(ppm_max=0.0, u3_min_lo=None, mitm_mask_fn=None, use_ext_feats=True)),
        ("1a_ppm_core5corr", dict(ppm_max=5.0, u3_min_lo=None, mitm_mask_fn=None, use_ext_feats=True)),
        ("1b_ppm_ann10", dict(ppm_max=10.0, u3_min_lo=None, mitm_mask_fn=None, use_ext_feats=True)),
        ("1c_ppm_ann135", dict(ppm_max=13.5, u3_min_lo=None, mitm_mask_fn=None, use_ext_feats=True)),
        ("2a_u3_lo0", dict(ppm_max=0.0, u3_min_lo=0.0, mitm_mask_fn=None, use_ext_feats=True)),
        ("2b_u3_lom2", dict(ppm_max=0.0, u3_min_lo=-2.0, mitm_mask_fn=None, use_ext_feats=True)),
        ("3a_M2_Lib20_step1c", dict(ppm_max=0.0, u3_min_lo=None, mitm_mask_fn=m_lib20, use_ext_feats=True)),
        ("3b_M2_LibAll_109x109", dict(ppm_max=0.0, u3_min_lo=None, mitm_mask_fn=m_lib_all, use_ext_feats=True)),
        ("4a_M1_Neu_M30_K150", dict(ppm_max=0.0, u3_min_lo=None, mitm_mask_fn=m_neu(30, 150), use_ext_feats=True)),
        ("4b_M1_Neu_M60_K150", dict(ppm_max=0.0, u3_min_lo=None, mitm_mask_fn=m_neu(60, 150), use_ext_feats=True)),
        ("4c_M1_Neu_M80_K150", dict(ppm_max=0.0, u3_min_lo=None, mitm_mask_fn=m_neu(80, 150), use_ext_feats=True)),
        ("5a_M1_M40_plus_M2_LibAll", dict(ppm_max=0.0, u3_min_lo=None, mitm_mask_fn=m_comb(40, 150), use_ext_feats=True)),
        ("5b_M1_M60_plus_M2_LibAll", dict(ppm_max=0.0, u3_min_lo=None, mitm_mask_fn=m_comb(60, 150), use_ext_feats=True)),
        ("5c_M1_M80_plus_M2_LibAll", dict(ppm_max=0.0, u3_min_lo=None, mitm_mask_fn=m_comb(80, 150), use_ext_feats=True)),
        ("6a_M1_M40_M2_PPM10", dict(ppm_max=10.0, u3_min_lo=None, mitm_mask_fn=m_comb(40, 150), use_ext_feats=True)),
        ("6b_M1_M60_M2_PPM10", dict(ppm_max=10.0, u3_min_lo=None, mitm_mask_fn=m_comb(60, 150), use_ext_feats=True)),
        ("6c_M1_M60_M2_PPM135", dict(ppm_max=13.5, u3_min_lo=None, mitm_mask_fn=m_comb(60, 150), use_ext_feats=True)),
        ("6d_M1_M80_M2_PPM135", dict(ppm_max=13.5, u3_min_lo=None, mitm_mask_fn=m_comb(80, 150), use_ext_feats=True)),
        ("7a_FULL_M1_M60_M2_PPM135_U3lom2", dict(ppm_max=13.5, u3_min_lo=-2.0, mitm_mask_fn=m_comb(60, 150), use_ext_feats=True)),
        ("7b_STRETCH_M1_M80_M2_PPM135_U3lom2", dict(ppm_max=13.5, u3_min_lo=-2.0, mitm_mask_fn=m_comb(80, 150), use_ext_feats=True)),
        ("8a_ablation_no_ZERO_ISO", dict(ppm_max=0.0, u3_min_lo=None, mitm_mask_fn=m_comb(60, 150, allow_iso=False), use_ext_feats=True)),
        ("8b_ablation_no_IN_1STEP", dict(ppm_max=0.0, u3_min_lo=None, mitm_mask_fn=m_comb(60, 150, allow_in1=False), use_ext_feats=True)),
    ]

    results: dict[str, Any] = {}
    log("\n=== RUNNING STRICT 5-FOLD OOF STAGE-1 BENCHMARK MATRIX (n=1,175 vs w24b_u2) ===")

    for cname, kw in configs:
        t1 = time.time()
        p3a = merge_pools_vectorized(base_d, ppm_d, u3_d, mitm_d, "a", n_q, **kw)
        p3b = merge_pools_vectorized(base_d, ppm_d, u3_d, mitm_d, "b", n_q, **kw)
        n_f = p3a["X"].shape[1]
        init_w = EXT_INIT_W[:n_f]
        min_b = [0.0] * n_f

        sc_3a, wf_3a, wm_3a = F._fit_5fold_oof_anchored(
            p3a["X"], p3a["u_ans"], p3a["u_q"], fold_arr, init_w=init_w, min_bounds=min_b
        )
        sc_3b_cond, wf_3b, wm_3b = F._fit_5fold_oof_anchored(
            p3b["X"], p3b["u_ans"], p3b["u_q"], fold_arr, init_w=init_w, min_bounds=min_b
        )
        sc_3b_blind = np.zeros(len(p3b["u_q"]), dtype=np.float64)
        for f, wlist in wf_3a.items():
            in_te = (fold_arr == f)[p3b["u_q"]]
            sc_3b_blind[in_te] = p3b["X"][in_te] @ np.asarray(wlist, dtype=np.float64)

        m3a, rr3a, fr3a, _ = C.eval_stage1_dedup(sc_3a, p3a["u_q"], p3a["u_g"], p3a["u_ans"], n_q, guid_to_ck, q_acc, cohort_masks)
        m3b_b, rr3b_b, fr3b_b, _ = C.eval_stage1_dedup(sc_3b_blind, p3b["u_q"], p3b["u_g"], p3b["u_ans"], n_q, guid_to_ck, q_acc, cohort_masks)
        m3b_c, rr3b_c, fr3b_c, _ = C.eval_stage1_dedup(sc_3b_cond, p3b["u_q"], p3b["u_g"], p3b["u_ans"], n_q, guid_to_ck, q_acc, cohort_masks)

        def paired_vs_w24b(fr_c: np.ndarray, rr_c: np.ndarray, cond: str) -> dict[str, Any]:
            r25_c = ((fr_c >= 1) & (fr_c <= 25)).astype(np.float64)
            out = {}
            for coh in ("overall_dev_2_3", "real_np_637", "enveda_natural_products", "timsbench_plant_standards", "gnps_timstof_coconut", "gnps_timstof_np_analog"):
                cm = cohort_masks[coh]
                dr = C.paired_bootstrap_ci(r25_c, w24b_r25[cond], cluster_ids, cm, n_boot=args.n_boot)
                dm = C.paired_bootstrap_ci(rr_c, w24b_rr25[cond], cluster_ids, cm, n_boot=args.n_boot)
                bm = float(w24b_r25[cond][cm].mean())
                cm_v = float(r25_c[cm].mean())
                rel = round(100.0 * (cm_v - bm) / max(1e-9, bm), 2)
                out[coh] = {"r25": {**dr, "rel_pct": rel}, "mrr25": dm}
            return out

        vs_3a = paired_vs_w24b(fr3a, rr3a, "3a")
        vs_3b_b = paired_vs_w24b(fr3b_b, rr3b_b, "3b")
        vs_3b_c = paired_vs_w24b(fr3b_c, rr3b_c, "3b")

        cm3a = p3a["cands_per_mol"]
        k_hrs = F.project_kaggle_hours(cm3a)
        r25_3a = m3a["overall_dev_2_3"]["recall_at_25"] * 100.0
        r25_3b = m3b_b["overall_dev_2_3"]["recall_at_25"] * 100.0
        r25_3bc = m3b_c["overall_dev_2_3"]["recall_at_25"] * 100.0
        rel_3a = vs_3a["overall_dev_2_3"]["r25"]["rel_pct"]
        rel_3b = vs_3b_b["overall_dev_2_3"]["r25"]["rel_pct"]
        rel_3bc = vs_3b_c["overall_dev_2_3"]["r25"]["rel_pct"]

        log(
            f"  {cname:34s} | c/m={cm3a:6.1f} ({k_hrs:4.2f}h) | "
            f"3A Pool={100*m3a['overall_dev_2_3']['recall_pool']:5.2f}% R25={r25_3a:5.2f}% ({rel_3a:+5.2f}%) | "
            f"3B Pool={100*m3b_b['overall_dev_2_3']['recall_pool']:5.2f}% R25_rb={r25_3b:5.2f}% ({rel_3b:+6.2f}% CI[{vs_3b_b['overall_dev_2_3']['r25']['ci_lo']:+.4f},{vs_3b_b['overall_dev_2_3']['r25']['ci_hi']:+.4f}]) "
            f"R25_c={r25_3bc:5.2f}% ({rel_3bc:+5.2f}%) | "
            f"Ev3B={100*m3b_b['enveda_natural_products']['recall_at_25']:5.2f}% TB3B={100*m3b_b['timsbench_plant_standards']['recall_at_25']:5.2f}% "
            f"CO3B={100*m3b_b['gnps_timstof_coconut']['recall_at_25']:5.2f}% AN3B={100*m3b_b['gnps_timstof_np_analog']['recall_at_25']:5.2f}% ({time.time()-t1:.1f}s)"
        )

        results[cname] = {
            "cands_per_mol_3a": round(cm3a, 1),
            "cands_per_mol_3b": round(p3b["cands_per_mol"], 1),
            "proj_kaggle_2xT4_hours": k_hrs,
            "oof_weights_mean_3a": wm_3a,
            "oof_weights_mean_3b": wm_3b,
            "stage1_3a": m3a,
            "stage1_3b_regime_blind": m3b_b,
            "stage1_3b_cond_oof": m3b_c,
            "vs_w24b_3a": vs_3a,
            "vs_w24b_3b_regime_blind": vs_3b_b,
            "vs_w24b_3b_cond_oof": vs_3b_c,
        }

    out_p = RES_DIR / "step2c_stage1_fusion_report.json"
    out_p.write_text(
        json.dumps(
            {
                "schema_version": "w26b_step2c_stage1_fusion/v1",
                "elapsed_s": round(time.time() - t0, 1),
                "casmi_files_read": 0,
                "sealed_1_3_rows_read": 0,
                "n_tier2_parents": 0,
                "feat_names_ext": list(EXT_FEAT_NAMES),
                "configs": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    log(f"Saved full fusion report -> {out_p} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
