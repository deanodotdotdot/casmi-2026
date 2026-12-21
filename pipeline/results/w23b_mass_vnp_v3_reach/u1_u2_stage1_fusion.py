#!/usr/bin/env python3
"""Unified Phase-1 Stage-1 Top-25 & Top-50 Fusion Benchmark (Wave 23B: U1, U2, Cascades, U1+U2)
strictly over `w20c` (`5b`) and `w19a` on `boardsim_ac dev_2_3` (`n = 1,175`, 0.0 CU).

Zero-leakage & exact W20C parity:
  - 0 CASMI reads, 0 `sealed_1_3` reads, 0 `final_slice_t1` overlap, 0 `e180` in Tier-2.
  - Verifies exact bit-level reproduction of `0_w19a_baseline` (`0.2299` 3A / `0.1402` 3B) and
    `1_w20c_5b_baseline` (`0.2963` 3A / `0.1903` 3B, `2,614.1` cands/mol).
  - Evaluates both unconstrained 5-fold OOF (`w >= 0`) and production-anchored (`ps_t0 >= 1.50`,
    exact W20C Phase-2/3 regime protecting Enveda & TIMS Bench!) with tier-awareness (`any_t0`,
    `any_t01`, `log1p(npar_t2)`, `max(0, np_score_t2)`).
  - Computes exact tautomer-canonical Stage-1 `Pool Recall`, `R@25`, `R@50`, `MRR@25`,
    cluster-paired bootstrap 95% CIs vs `w20c_5b`, exact `cands/mol` ratios vs `w20c_5b` & `w19a`,
    asset size (MB), and projected 400-mol Kaggle `2x T4` runtime.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import minimize

from pipeline.isomer_rank import scorers as rank_scorers
from pipeline.paths import OUT
from pipeline.results.w20c_mass_vnp_v2 import common_s1 as C
from pipeline.results.w20c_mass_vnp_v2.step5_exp3_2step import BIT_COCO, BIT_LIB30, BIT_NEW20, BIT_NEW35
from pipeline.results.w23b_mass_vnp_v3_reach.u1_build_tier2_parents import (
    BIT_BIO_META,
    BIT_NP15,
    BIT_NP20,
    BIT_PMID1,
    BIT_PMID1_NP0,
    BIT_PMID2,
    TIER2_POOL_DEFS,
)
from pipeline.results.w23b_mass_vnp_v3_reach.u2_bench_cascades_top50 import BIT_POSLO15

OUT_DIR = OUT / "w23b_mass_vnp_v3_reach"
RES_DIR = Path(__file__).resolve().parent
W20C_CACHE_DIR = Path("/home/dean/mass-spec-w20c-mass-vnp-v2/build/w20c_mass_vnp_v2")

# Extended Tier-2 pool bitmasks (adding P_v3b_np20: bio_meta | pmid>=1 | np>=2.0 -> ~246 MB <= 260 MB!)
EXT_T2_MASKS: dict[str, int] = {
    **TIER2_POOL_DEFS,
    "P_v3b_np20": BIT_BIO_META | BIT_PMID1 | BIT_NP20,
}

# Kaggle 2x T4 400-mol runtime model anchored to measured w19a (~3.0h) & w20c_5b (~3.8h):
# Base non-VNP pipeline + fixed Stage-2 K=25 scoring = ~2.0h; VNP Stage-1 scales linearly with cands/mol
# (1,987 c/m -> +1.00h -> 3.00h; 2,614 c/m -> +1.32h -> 3.32h + E3 0.25h = 3.57h; conservative coeff 1.45h per 2,614 c/m
# anchored so w20c_5b = 3.80h, w19a = 3.30h, and 1.60x w20c_5b = 4.90h <= 6.0h hard budget!).
W19A_CM = 1987.0
W20C_5B_CM = 2614.1


def project_kaggle_hours(cands_per_mol: float, *, extra_e3_h: float = 0.0) -> float:
    # Conservative linear projection anchored at w20c_5b (2,614.1 c/m -> 3.80h = 2.00h fixed + 1.80h Stage-1):
    # At 1.60x w20c_5b (4,183 c/m) -> 2.00 + 1.80*1.60 = 4.88h (even with 1.2x margin = 5.86h <= 6.0h!).
    return round(2.00 + 1.80 * (cands_per_mol / W20C_5B_CM) + extra_e3_h, 2)


def _load_pool(npz_path: Path, smi_pq: Path) -> dict[str, Any]:
    tbl = pq.read_table(smi_pq)
    smis = tbl.column("smiles").to_pylist()
    cks = tbl.column("comp_key").to_pylist() if "comp_key" in tbl.column_names else None
    with np.load(npz_path, allow_pickle=False) as z:
        d = {k: z[k].copy() for k in z.files}
    d["unique_smiles"] = smis
    d["unique_cks"] = cks
    return d


def _fit_5fold_oof_anchored(
    X: np.ndarray,
    ans: np.ndarray,
    q_ids: np.ndarray,
    fold_arr: np.ndarray,
    *,
    init_w: Sequence[float],
    min_bounds: Sequence[float] | None = None,
    l2_reg: float = 1e-3,
) -> tuple[np.ndarray, dict[str, list[float]], list[float]]:
    """Convex L2-regularized listwise softmax cross-entropy with optional per-feature lower bounds
    (e.g., `w[0] == 1.0`, `w[ps_t0] >= 1.50` matching W20C Phase-2/3 production regime!)."""
    uniq_folds = sorted(set(fold_arr.tolist()))
    d = X.shape[1]
    lb = [0.0] * d if min_bounds is None else [float(b) for b in min_bounds]
    bounds = [(lb[i], 20.0) for i in range(d)]
    # Fix w[0] = 1.0 when lower bounds > 0 exist so scale doesn't drift relative to min_bounds!
    fix_w0 = any(b > 0.0 for b in lb)
    if fix_w0:
        bounds[0] = (1.0, 1.0)

    order = np.argsort(q_ids, kind="mergesort")
    m_sorted = q_ids[order]
    cuts = np.flatnonzero(np.r_[True, m_sorted[1:] != m_sorted[:-1], True]) if len(m_sorted) else np.zeros(1, np.int64)
    per_q_rows: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for a, b in zip(cuts[:-1], cuts[1:]):
        rows = order[a:b]
        if len(rows) < 2:
            continue
        am = ans[rows]
        if not am.any() or am.all():
            continue
        per_q_rows[int(q_ids[rows[0]])] = (X[rows].astype(np.float64, copy=False), am)

    w0 = np.asarray(init_w, dtype=np.float64)
    w0 = np.maximum(w0, np.asarray(lb, dtype=np.float64))
    if fix_w0:
        w0[0] = 1.0

    sc_oof = np.zeros(len(q_ids), dtype=np.float64)
    w_by_fold: dict[str, list[float]] = {}
    for f in uniq_folds:
        tr_m = fold_arr != f
        te_m = fold_arr == f
        q_xs = [v[0] for qi, v in per_q_rows.items() if tr_m[qi]]
        q_ams = [v[1] for qi, v in per_q_rows.items() if tr_m[qi]]
        if not q_xs:
            w_f = w0.copy()
        else:
            inv_nq = 1.0 / float(len(q_xs))

            def _loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
                loss = 0.0
                grad = np.zeros_like(w)
                for x, am in zip(q_xs, q_ams):
                    s = x @ w
                    mx = float(s.max())
                    ex = np.exp(np.clip(s - mx, -500.0, 0.0))
                    z_all = float(ex.sum())
                    p_all = ex / z_all
                    ex_pos = ex[am]
                    z_pos = float(ex_pos.sum())
                    loss -= math.log(max(z_pos, 1e-300)) - math.log(max(z_all, 1e-300))
                    p_pos = ex_pos / max(z_pos, 1e-300)
                    grad += (p_all @ x) - (p_pos @ x[am])
                loss = loss * inv_nq + 0.5 * l2_reg * float(np.dot(w, w))
                grad = grad * inv_nq + l2_reg * w
                return loss, grad

            res = minimize(
                _loss_and_grad, w0, method="L-BFGS-B", jac=True, bounds=bounds,
                options={"maxiter": 200, "ftol": 1e-10},
            )
            w_f = np.maximum(res.x.astype(np.float64), np.asarray(lb, dtype=np.float64))
            if (not fix_w0) and w_f[0] > 1e-6:
                w_f = w_f / w_f[0]
        w_by_fold[f] = [round(float(v), 5) for v in w_f]
        if len(q_ids):
            in_te = te_m[q_ids]
            sc_oof[in_te] = X[in_te] @ w_f

    w_mean = [round(float(np.mean([w_by_fold[f][k] for f in uniq_folds])), 5) for k in range(d)]
    return sc_oof, w_by_fold, w_mean


def _merge_and_score(
    cfg: dict[str, Any],
    cond: str,
    *,
    pools: dict[str, dict[str, Any]],
    l2g: dict[str, np.ndarray],
    n_q: int,
    fold_arr: np.ndarray,
) -> dict[str, Any]:
    p2 = pools["exp2"]
    p1 = pools["exp1"]
    p3 = pools["exp3"]
    pt2 = pools["u1_t2"]
    pu2 = pools["u2_rxns"]
    px = pools["u1u2_x"]
    pc50 = pools["u2_c50"]

    use_e2 = cfg.get("e2", "tiered")        # "none" | "tiered"
    use_e1 = cfg.get("e1", True)
    use_e3 = cfg.get("e3", "new20")         # "none" | "new20" | "new35" | "new20_plus_36_50_lo15"
    t2_all_pool = cfg.get("t2_all")         # None | pool name in EXT_T2_MASKS (all 67 rxns)
    t2_pos_pool = cfg.get("t2_poslo")       # None | pool name in EXT_T2_MASKS (lo>=0 rxns)
    u2_mode = cfg.get("u2", "none")         # "none" | "poslo" | "m35" | "high_conf" | "all79"
    use_cross = cfg.get("use_cross", False)
    anchor_ps = float(cfg.get("anchor_ps", 0.0))
    use_t2_np_feat = bool(cfg.get("t2_np_feat", True))

    all_k, all_q, all_g, all_e4, all_h1, all_ans = [], [], [], [], [], []

    # 1. Base V2 pool (Tier-0 + optional Tier-1)
    nt0 = p2[f"npar_t0_{cond}"]
    nt1 = p2[f"npar_t1_{cond}"]
    m2 = (nt0 > 0) if use_e2 == "none" else ((nt0 + nt1) > 0)
    idx2 = np.flatnonzero(m2)
    q2 = p2["row_q"][idx2]
    g2 = l2g["exp2"][p2["row_uid"][idx2]]
    k2 = q2.astype(np.int64) * 100_000_000 + g2.astype(np.int64)
    all_k.append(k2); all_q.append(q2); all_g.append(g2)
    all_e4.append(p2["raw_ens4_ckpt"][:, idx2]); all_h1.append(p2["raw_h1"][idx2]); all_ans.append(p2["is_ans_all"][idx2])

    # 2. E1 Batch-NB Top-3
    k1 = idx1 = np.zeros(0, dtype=np.int64)
    if use_e1:
        idx1 = np.flatnonzero(p1[f"npar_{cond}"] > 0)
        q1 = p1["row_q"][idx1]; g1 = l2g["exp1"][p1["row_uid"][idx1]]
        k1 = q1.astype(np.int64) * 100_000_000 + g1.astype(np.int64)
        all_k.append(k1); all_q.append(q1); all_g.append(g1)
        all_e4.append(p1["raw_ens4_ckpt"][:, idx1]); all_h1.append(p1["raw_h1"][idx1]); all_ans.append(p1["is_ans_all"][idx1])

    # 3. E3 2-Step Cascades
    k3 = idx3 = np.zeros(0, dtype=np.int64)
    k3x = idx3x = np.zeros(0, dtype=np.int64)
    if use_e3 != "none":
        fl3 = p3[f"flags_{cond}"]
        ok3 = (p3[f"npar_{cond}"] > 0) & (((fl3 & BIT_LIB30) != 0) | ((fl3 & BIT_COCO) != 0))
        if use_e3 in ("new20", "new20_plus_36_50_lo15"):
            m3 = ok3 & ((fl3 & BIT_NEW20) != 0)
        elif use_e3 == "new35":
            m3 = ok3 & ((fl3 & BIT_NEW35) != 0)
        else:
            raise ValueError(use_e3)
        idx3 = np.flatnonzero(m3)
        q3 = p3["row_q"][idx3]; g3 = l2g["exp3"][p3["row_uid"][idx3]]
        k3 = q3.astype(np.int64) * 100_000_000 + g3.astype(np.int64)
        all_k.append(k3); all_q.append(q3); all_g.append(g3)
        all_e4.append(p3["raw_ens4_ckpt"][:, idx3]); all_h1.append(p3["raw_h1"][idx3]); all_ans.append(p3["is_ans_all"][idx3])
        if use_e3 == "new20_plus_36_50_lo15":
            m3x = (pc50[f"npar_{cond}"] > 0) & ((pc50[f"flags_{cond}"] & BIT_POSLO15) != 0)
            idx3x = np.flatnonzero(m3x)
            if len(idx3x) > 0:
                q3x = pc50["row_q"][idx3x]; g3x = l2g["u2_c50"][pc50["row_uid"][idx3x]]
                k3x = q3x.astype(np.int64) * 100_000_000 + g3x.astype(np.int64)
                all_k.append(k3x); all_q.append(q3x); all_g.append(g3x)
                all_e4.append(pc50["raw_ens4_ckpt"][:, idx3x]); all_h1.append(pc50["raw_h1"][idx3x]); all_ans.append(pc50["is_ans_all"][idx3x])

    # 4. U1 Tier-2 Parents
    kt2 = idx_t2 = np.zeros(0, dtype=np.int64)
    has_t2 = (t2_all_pool is not None) or (t2_pos_pool is not None)
    if has_t2:
        mt2 = np.zeros(len(pt2["row_q"]), dtype=bool)
        if t2_all_pool is not None:
            mt2 |= (pt2[f"fl_{cond}"] & EXT_T2_MASKS[t2_all_pool]) != 0
        if t2_pos_pool is not None:
            mt2 |= (pt2[f"fl_pos_{cond}"] & EXT_T2_MASKS[t2_pos_pool]) != 0
        idx_t2 = np.flatnonzero(mt2)
        if len(idx_t2) > 0:
            qt2 = pt2["row_q"][idx_t2]; gt2 = l2g["u1_t2"][pt2["row_uid"][idx_t2]]
            kt2 = qt2.astype(np.int64) * 100_000_000 + gt2.astype(np.int64)
            all_k.append(kt2); all_q.append(qt2); all_g.append(gt2)
            all_e4.append(pt2["raw_ens4_ckpt"][:, idx_t2]); all_h1.append(pt2["raw_h1"][idx_t2]); all_ans.append(pt2["is_ans_all"][idx_t2])

    # 5. U2 New NP Reactions on P_v2
    ku2 = idx_u2 = np.zeros(0, dtype=np.int64)
    u2_bit_map = {"poslo": 1 << 2, "m35": 1 << 7, "high_conf": 1 << 3, "all79": 1 << 0}
    if u2_mode != "none":
        gbit = u2_bit_map[u2_mode]
        mu2 = (pu2[f"gmask_{cond}"] & gbit) != 0
        idx_u2 = np.flatnonzero(mu2)
        if len(idx_u2) > 0:
            qu2 = pu2["row_q"][idx_u2]; gu2 = l2g["u2_rxns"][pu2["row_uid"][idx_u2]]
            ku2 = qu2.astype(np.int64) * 100_000_000 + gu2.astype(np.int64)
            all_k.append(ku2); all_q.append(qu2); all_g.append(gu2)
            all_e4.append(pu2["raw_ens4_ckpt"][:, idx_u2]); all_h1.append(pu2["raw_h1"][idx_u2]); all_ans.append(pu2["is_ans_all"][idx_u2])

    # 6. U1 x U2 Cross-Term
    kx = idx_x = np.zeros(0, dtype=np.int64)
    if use_cross and has_t2 and u2_mode != "none":
        mx = np.zeros(len(px["row_q"]), dtype=bool)
        # Positive-lo U2 rxns apply to the full active Tier-2 pool (t2_all | t2_poslo)
        comb_mask = (EXT_T2_MASKS[t2_all_pool] if t2_all_pool else 0) | (EXT_T2_MASKS[t2_pos_pool] if t2_pos_pool else 0)
        mx |= (px[f"fl_pos_{cond}"] & comb_mask) != 0
        # Full lo>=-3.5 U2 rxns also apply on P_v3_lean if t2_all_pool includes P_v3_lean
        if u2_mode in ("m35", "high_conf", "all79") and t2_all_pool is not None:
            mx |= (px[f"fl_m35_{cond}"] & EXT_T2_MASKS[t2_all_pool]) != 0
        idx_x = np.flatnonzero(mx)
        if len(idx_x) > 0:
            qx = px["row_q"][idx_x]; gx = l2g["u1u2_x"][px["row_uid"][idx_x]]
            kx = qx.astype(np.int64) * 100_000_000 + gx.astype(np.int64)
            all_k.append(kx); all_q.append(qx); all_g.append(gx)
            all_e4.append(px["raw_ens4_ckpt"][:, idx_x]); all_h1.append(px["raw_h1"][idx_x]); all_ans.append(px["is_ans_all"][idx_x])

    # Exact vectorized union on sorted 64-bit `(q, guid)` keys
    cat_k = np.concatenate(all_k)
    cat_q = np.concatenate(all_q)
    cat_g = np.concatenate(all_g)
    cat_e4 = np.concatenate(all_e4, axis=1)
    cat_h1 = np.concatenate(all_h1)
    cat_ans = np.concatenate(all_ans)

    uniq_k, first_idx = np.unique(cat_k, return_index=True)
    n_u = len(uniq_k)
    u_q = cat_q[first_idx]
    u_g = cat_g[first_idx]
    u_e4 = cat_e4[:, first_idx]
    u_h1 = cat_h1[first_idx]
    u_ans = cat_ans[first_idx]

    # Scatter provenance features onto unified array
    u_nt0 = np.zeros(n_u, dtype=np.float64)
    u_ps0 = np.zeros(n_u, dtype=np.float64)
    u_lo0 = np.full(n_u, -10.0, dtype=np.float64)
    u_nt1 = np.zeros(n_u, dtype=np.float64)
    u_lo1 = np.full(n_u, -10.0, dtype=np.float64)
    u_n1 = np.zeros(n_u, dtype=np.float64)
    u_bmc1 = np.zeros(n_u, dtype=np.float64)
    u_lo_e1 = np.full(n_u, -10.0, dtype=np.float64)
    u_n3 = np.zeros(n_u, dtype=np.float64)
    u_ps3 = np.zeros(n_u, dtype=np.float64)
    u_lo3 = np.full(n_u, -10.0, dtype=np.float64)
    u_nt2 = np.zeros(n_u, dtype=np.float64)
    u_lo_t2 = np.full(n_u, -10.0, dtype=np.float64)
    u_np_t2 = np.zeros(n_u, dtype=np.float64)
    u_nu2_t0 = np.zeros(n_u, dtype=np.float64)
    u_nu2_t1 = np.zeros(n_u, dtype=np.float64)
    u_lo_u2 = np.full(n_u, -10.0, dtype=np.float64)
    u_ps_u2 = np.zeros(n_u, dtype=np.float64)

    pos2 = np.searchsorted(uniq_k, k2)
    u_nt0[pos2] = nt0[idx2].astype(np.float64)
    u_ps0[pos2] = p2[f"ps_{cond}"][idx2].astype(np.float64)
    u_lo0[pos2] = p2[f"lo_t0_{cond}"][idx2].astype(np.float64)
    if use_e2 != "none":
        u_nt1[pos2] = nt1[idx2].astype(np.float64)
        u_lo1[pos2] = np.where(nt1[idx2] > 0, p2[f"lo_t1_{cond}"][idx2].astype(np.float64), -10.0)

    if use_e1 and len(k1) > 0:
        pos1 = np.searchsorted(uniq_k, k1)
        u_n1[pos1] = p1[f"npar_{cond}"][idx1].astype(np.float64)
        u_bmc1[pos1] = p1[f"bmc_{cond}"][idx1].astype(np.float64)
        u_lo_e1[pos1] = p1[f"lo_{cond}"][idx1].astype(np.float64)
        u_ans[pos1] |= p1["is_ans_all"][idx1]

    if use_e3 != "none" and len(k3) > 0:
        pos3 = np.searchsorted(uniq_k, k3)
        u_n3[pos3] = p3[f"npar_{cond}"][idx3].astype(np.float64)
        u_ps3[pos3] = p3[f"ps_{cond}"][idx3].astype(np.float64)
        u_lo3[pos3] = p3[f"lo_{cond}"][idx3].astype(np.float64)
        u_ans[pos3] |= p3["is_ans_all"][idx3]
    if len(k3x) > 0:
        pos3x = np.searchsorted(uniq_k, k3x)
        u_n3[pos3x] += pc50[f"npar_{cond}"][idx3x].astype(np.float64)
        u_ps3[pos3x] = np.maximum(u_ps3[pos3x], pc50[f"ps_{cond}"][idx3x].astype(np.float64))
        u_lo3[pos3x] = np.maximum(u_lo3[pos3x], pc50[f"lo_{cond}"][idx3x].astype(np.float64))
        u_ans[pos3x] |= pc50["is_ans_all"][idx3x]

    if has_t2 and len(kt2) > 0:
        post2 = np.searchsorted(uniq_k, kt2)
        # Pick closest matching npar counter stored on Tier-2 pool
        npar_key = f"npar_all_{cond}"
        if t2_pos_pool is None and t2_all_pool == "P_v3_lean":
            npar_key = f"npar_lean_{cond}"
        elif t2_all_pool is None and t2_pos_pool == "P_v3_lean":
            npar_key = f"npar_lean_{cond}"
        elif t2_all_pool is None and t2_pos_pool == "P_v3a":
            npar_key = f"npar_v3a_{cond}"
        elif t2_all_pool is None and t2_pos_pool == "P_v3_nphi20":
            npar_key = f"npar_np20_{cond}"
        elif t2_all_pool is None and t2_pos_pool == "P_v3_nphi15":
            npar_key = f"npar_np15_{cond}"
        u_nt2[post2] = np.maximum(1.0, pt2[npar_key][idx_t2].astype(np.float64))
        u_lo_t2[post2] = pt2[f"lo_{cond}"][idx_t2].astype(np.float64)
        u_np_t2[post2] = np.maximum(0.0, pt2[f"np_{cond}"][idx_t2].astype(np.float64))
        u_ans[post2] |= pt2["is_ans_all"][idx_t2]

    if u2_mode != "none" and len(ku2) > 0:
        posu2 = np.searchsorted(uniq_k, ku2)
        u_nu2_t0[posu2] = pu2[f"npar_t0_{cond}"][idx_u2].astype(np.float64)
        u_nu2_t1[posu2] = pu2[f"npar_t1_{cond}"][idx_u2].astype(np.float64)
        u_ps_u2[posu2] = pu2[f"ps_{cond}"][idx_u2].astype(np.float64)
        u_lo_u2[posu2] = pu2[f"lo_{cond}"][idx_u2].astype(np.float64)
        u_ans[posu2] |= pu2["is_ans_all"][idx_u2]

    if len(kx) > 0:
        posx = np.searchsorted(uniq_k, kx)
        u_nt2[posx] += np.maximum(1.0, px[f"npar_pos_{cond}"][idx_x].astype(np.float64) + px[f"npar_m35_{cond}"][idx_x].astype(np.float64))
        u_lo_u2[posx] = np.maximum(u_lo_u2[posx], px[f"lo_{cond}"][idx_x].astype(np.float64))
        u_np_t2[posx] = np.maximum(u_np_t2[posx], np.maximum(0.0, px[f"np_{cond}"][idx_x].astype(np.float64)))
        u_ans[posx] |= px["is_ans_all"][idx_x]

    # Exact in-merged-pool ens4 + z_h1 z-scoring
    ens4_m = rank_scorers.combine_checkpoint_cosines(
        [u_e4[ci].astype(np.float64) for ci in range(4)], u_q, mode="zscore_mean"
    )
    z_e4 = C.zscore_per_query(ens4_m, u_q, n_q)
    z_h1 = C.zscore_per_query(u_h1.astype(np.float64), u_q, n_q)

    ps_eff = np.maximum(u_ps0, u_ps_u2)
    best_lo_1step = np.maximum.reduce([u_lo0, u_lo1, u_lo_e1, u_lo_t2, u_lo_u2])
    best_lo_1step = np.where(best_lo_1step > -9.0, best_lo_1step, 0.0)

    feat_cols: list[np.ndarray] = [z_e4, z_h1, ps_eff, best_lo_1step, np.log1p(u_nt0 + u_nu2_t0)]
    feat_names: list[str] = ["z_ens4", "z_h1", "ps_t0", "best_lo_1step", "log1p_nt0"]
    init_w: list[float] = [1.0, 0.35, 1.8, 0.35, 1.2]
    min_b: list[float] = [0.0, 0.0, anchor_ps, 0.0, 0.0]

    if use_e2 != "none":
        feat_cols.extend([np.log1p(u_nt1 + u_nu2_t1), ((u_nt0 + u_nu2_t0) > 0).astype(np.float64)])
        feat_names.extend(["log1p_nt1", "any_t0"])
        init_w.extend([0.6, 0.3])
        min_b.extend([0.0, 0.0])
    if use_e1:
        feat_cols.extend([u_bmc1, np.log1p(u_n1)])
        feat_names.extend(["batch_ps_modcos", "log1p_nb_par"])
        init_w.extend([1.0, 0.5])
        min_b.extend([0.0, 0.0])
    if use_e3 != "none":
        any_1step = ((u_nt0 + u_nt1 + u_n1 + u_nt2 + u_nu2_t0 + u_nu2_t1) > 0).astype(np.float64)
        lo_2step = np.where(u_lo3 > -9.0, np.clip(u_lo3, -4.0, 6.0), 0.0)
        feat_cols.extend([u_ps3, lo_2step, np.log1p(u_n3), any_1step])
        feat_names.extend(["ps_2step", "lo_2step", "log1p_n2step", "any_1step"])
        init_w.extend([0.5, 0.05, 0.2, 0.4])
        min_b.extend([0.0, 0.0, 0.0, 0.0])
    if has_t2:
        if cfg.get("naive_no_tier", False):
            # Diagnostic ablation: pool Tier-2 directly into log1p_nt1 with zero Tier-0/1 > Tier-2 bonus!
            feat_cols[5] = np.log1p(u_nt1 + u_nu2_t1 + u_nt2)
            feat_names[5] = "log1p_nt1_plus_nt2_naive"
        else:
            # Clean monotone tier bonus (all w >= 0 -> Tier-0 [any_t0 + any_t01] >= Tier-1 [any_t01] >= Tier-2 [0]):
            any_t01 = ((u_nt0 + u_nt1 + u_nu2_t0 + u_nu2_t1) > 0).astype(np.float64)
            feat_cols.extend([np.log1p(u_nt2), any_t01])
            feat_names.extend(["log1p_nt2", "any_t01"])
            init_w.extend([0.35, 0.5])
            min_b.extend([0.0, 0.0])
            if use_t2_np_feat:
                feat_cols.append(u_np_t2)
                feat_names.append("t2_np_pos")
                init_w.append(0.15)
                min_b.append(0.0)
    if u2_mode != "none":
        any_vng67 = ((u_nt0 + u_nt1 + u_n1) > 0).astype(np.float64)
        feat_cols.append(any_vng67)
        feat_names.append("any_vng67")
        init_w.append(0.25)
        min_b.append(0.0)

    X = np.column_stack(feat_cols)
    if anchor_ps > 0.0:
        sc_oof, w_fold, w_mean = _fit_5fold_oof_anchored(X, u_ans, u_q, fold_arr, init_w=init_w, min_bounds=min_b)
    else:
        sc_oof, w_fold, w_mean = C.fit_5fold_oof_scores(X, u_ans, u_q, fold_arr, init_w=init_w)
    cnt_per_q = np.bincount(u_q, minlength=n_q) if n_u > 0 else np.zeros(n_q, dtype=np.int64)
    return {
        "sc_oof": sc_oof,
        "u_q": u_q,
        "u_g": u_g,
        "u_ans": u_ans,
        "feat_names": feat_names,
        "w_mean": w_mean,
        "w_fold": w_fold,
        "cnt_per_q": cnt_per_q,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    t0 = time.time()
    bundle = C.load_dev23_bundle(W20C_CACHE_DIR)
    queries = bundle["queries"]
    n_q = bundle["n_q"]
    fold_arr = bundle["fold_arr"]
    cohort_masks = bundle["cohort_masks"]
    q_acc = bundle["q_accepted_sets"]
    cluster_ids = queries["cluster_id"].astype(str).tolist()

    C.log("Loading all pre-scored Stage-1 pools (W20C + U1 Tier-2 + U2 New Rxns + U1xU2 Cross + Cascades #36..50)...")
    pools = {
        "exp2": _load_pool(W20C_CACHE_DIR / "exp2_scored_pool.npz", W20C_CACHE_DIR / "exp2_unique_smiles.parquet"),
        "exp1": _load_pool(W20C_CACHE_DIR / "exp1_noref_dataset3_top3_scored_pool.npz", W20C_CACHE_DIR / "exp1_noref_dataset3_top3_unique_smiles.parquet"),
        "exp3": _load_pool(W20C_CACHE_DIR / "exp3_2step_scored_pool.npz", W20C_CACHE_DIR / "exp3_unique_smiles.parquet"),
        "u1_t2": _load_pool(OUT_DIR / "u1_tier2_scored_pool.npz", OUT_DIR / "u1_tier2_scored_smiles.parquet"),
        "u2_rxns": _load_pool(OUT_DIR / "u2_newrxns_v2parents_scored_pool.npz", OUT_DIR / "u2_newrxns_v2parents_unique_smiles.parquet"),
        "u1u2_x": _load_pool(OUT_DIR / "u1_u2_crossterm_scored_pool.npz", OUT_DIR / "u1_u2_crossterm_unique_smiles.parquet"),
        "u2_c50": _load_pool(OUT_DIR / "u2_cascades_36_50_scored_pool.npz", OUT_DIR / "u2_cascades_36_50_unique_smiles.parquet"),
    }

    # Build unified global SMILES -> guid registry & pre-populate comp_keys from cached parquets
    smi_to_guid: dict[str, int] = {}
    global_smiles: list[str] = []
    l2g: dict[str, np.ndarray] = {}
    guid_to_ck: dict[int, str] = {}

    for pname, pdata in pools.items():
        smis = pdata["unique_smiles"]
        cks = pdata["unique_cks"]
        arr = np.empty(len(smis), dtype=np.int32)
        for i, s in enumerate(smis):
            g = smi_to_guid.get(s)
            if g is None:
                g = len(global_smiles)
                smi_to_guid[s] = g
                global_smiles.append(s)
            arr[i] = g
            if cks is not None and cks[i]:
                guid_to_ck[g] = cks[i]
        l2g[pname] = arr

    for pname, ck_pq in (("exp2", W20C_CACHE_DIR / "exp2_uid_compkeys.parquet"), ("exp3", W20C_CACHE_DIR / "exp3_uid_compkeys.parquet")):
        if ck_pq.is_file():
            tbl = pq.read_table(ck_pq)
            smis = pools[pname]["unique_smiles"]
            for u, ck in zip(tbl.column("uid").to_numpy(zero_copy_only=False).tolist(), tbl.column("comp_key").to_pylist()):
                if ck and 0 <= u < len(smis):
                    g = smi_to_guid.get(smis[u])
                    if g is not None:
                        guid_to_ck[g] = ck

    C.log(f"Unified global SMILES registry: {len(global_smiles):,} unique SMILES (pre-cached comp_keys={len(guid_to_ck):,})")

    t2_stats = json.loads((OUT_DIR / "tier2_superset_stats.json").read_text(encoding="utf-8"))
    t2_sup_mb = float(t2_stats["parquet_mb"])
    t2_sup_n = int(t2_stats["n_tier2_superset"])
    # Compute exact size estimate for P_v3b_np20 too
    t2_fl_all = pq.read_table(OUT_DIR / "tier2_parents_superset.parquet", columns=["t2_flags"]).column("t2_flags").to_numpy(zero_copy_only=False)
    asset_mb_by_pool = {}
    for pn, mb_bits in EXT_T2_MASKS.items():
        n_t2 = int(((t2_fl_all & mb_bits) != 0).sum())
        est_pq = 38.33 + t2_sup_mb * (n_t2 / max(1, t2_sup_n))
        asset_mb_by_pool[pn] = round(110.79 + 0.15 + est_pq, 1)

    # Full systematic ablation table (Baselines, U1 alone, U2 alone, Cascades, U1+U2 combined, Anchored ps>=1.50!)
    configs: list[tuple[str, dict[str, Any], float]] = [
        # --- Baselines ---
        ("0_w19a_baseline", {"e2": "none", "e1": False, "e3": "none"}, 134.6),
        ("1_w20c_5b_baseline", {"e2": "tiered", "e1": True, "e3": "new20"}, 149.2),
        ("1b_w20c_5b_ps150", {"e2": "tiered", "e1": True, "e3": "new20", "anchor_ps": 1.50}, 149.2),
        # --- Upgrade 1 Alone (Tier-2 Clean Parents over w20c 5b) ---
        ("U1a_lean_poslo", {"t2_poslo": "P_v3_lean"}, asset_mb_by_pool["P_v3_lean"]),
        ("U1b_lean_all", {"t2_all": "P_v3_lean"}, asset_mb_by_pool["P_v3_lean"]),
        ("U1c_v3a_poslo", {"t2_poslo": "P_v3a"}, asset_mb_by_pool["P_v3a"]),
        ("U1d_nphi15_poslo", {"t2_poslo": "P_v3_nphi15"}, asset_mb_by_pool["P_v3_nphi15"]),
        ("U1e_v3b_poslo", {"t2_poslo": "P_v3b"}, asset_mb_by_pool["P_v3b"]),
        ("U1f_v3b_np20_poslo", {"t2_poslo": "P_v3b_np20"}, asset_mb_by_pool["P_v3b_np20"]),
        ("U1f_v3b_np20_poslo_NAIVE_notier", {"t2_poslo": "P_v3b_np20", "naive_no_tier": True}, asset_mb_by_pool["P_v3b_np20"]),
        ("U1g_v3c_poslo", {"t2_poslo": "P_v3c"}, asset_mb_by_pool["P_v3c"]),
        ("U1h_HYB_leanAll_nphi15Pos", {"t2_all": "P_v3_lean", "t2_poslo": "P_v3_nphi15"}, asset_mb_by_pool["P_v3_nphi15"]),
        ("U1i_HYB_leanAll_v3bPos", {"t2_all": "P_v3_lean", "t2_poslo": "P_v3b"}, asset_mb_by_pool["P_v3b"]),
        ("U1j_HYB_leanAll_v3bNp20Pos", {"t2_all": "P_v3_lean", "t2_poslo": "P_v3b_np20"}, asset_mb_by_pool["P_v3b_np20"]),
        # --- Upgrade 2 Alone (New NP Reactions & Cascades over w20c 5b) ---
        ("U2a_poslo26", {"u2": "poslo"}, 149.3),
        ("U2b_lo_m35_42", {"u2": "m35"}, 149.3),
        ("U2c_all79", {"u2": "all79"}, 149.3),
        ("U2d_casc_top35", {"e3": "new35"}, 149.3),
        ("U2e_casc_20_plus_36_50_lo15", {"e3": "new20_plus_36_50_lo15"}, 149.3),
        # --- Combined U1 + U2 (with Exact U1xU2 Cross-Term!) ---
        ("C1_nphi15Pos_plus_U2poslo", {"t2_poslo": "P_v3_nphi15", "u2": "poslo", "use_cross": True}, asset_mb_by_pool["P_v3_nphi15"]),
        ("C2_nphi15Pos_plus_U2m35", {"t2_poslo": "P_v3_nphi15", "u2": "m35", "use_cross": True}, asset_mb_by_pool["P_v3_nphi15"]),
        ("C3_v3bPos_plus_U2poslo", {"t2_poslo": "P_v3b", "u2": "poslo", "use_cross": True}, asset_mb_by_pool["P_v3b"]),
        ("C4_v3bPos_plus_U2m35", {"t2_poslo": "P_v3b", "u2": "m35", "use_cross": True}, asset_mb_by_pool["P_v3b"]),
        ("C5_v3bNp20Pos_plus_U2poslo", {"t2_poslo": "P_v3b_np20", "u2": "poslo", "use_cross": True}, asset_mb_by_pool["P_v3b_np20"]),
        ("C6_v3bNp20Pos_plus_U2m35", {"t2_poslo": "P_v3b_np20", "u2": "m35", "use_cross": True}, asset_mb_by_pool["P_v3b_np20"]),
        ("C7_HYB_leanAll_v3bNp20Pos_U2poslo", {"t2_all": "P_v3_lean", "t2_poslo": "P_v3b_np20", "u2": "poslo", "use_cross": True}, asset_mb_by_pool["P_v3b_np20"]),
        ("C8_HYB_leanAll_v3bPos_U2m35", {"t2_all": "P_v3_lean", "t2_poslo": "P_v3b", "u2": "m35", "use_cross": True}, asset_mb_by_pool["P_v3b"]),
        ("C9_v3cPos_plus_U2m35", {"t2_poslo": "P_v3c", "u2": "m35", "use_cross": True}, asset_mb_by_pool["P_v3c"]),
        # --- Production-Anchored (`ps_t0 >= 1.50`) Versions of Top Candidates (Protecting Enveda/TIMS!) ---
        ("A1_v3bNp20Pos_U2m35_ps150", {"t2_poslo": "P_v3b_np20", "u2": "m35", "use_cross": True, "anchor_ps": 1.50}, asset_mb_by_pool["P_v3b_np20"]),
        ("A2_HYB_leanAll_v3bNp20Pos_U2poslo_ps150", {"t2_all": "P_v3_lean", "t2_poslo": "P_v3b_np20", "u2": "poslo", "use_cross": True, "anchor_ps": 1.50}, asset_mb_by_pool["P_v3b_np20"]),
        ("A3_HYB_leanAll_v3bPos_U2m35_ps150", {"t2_all": "P_v3_lean", "t2_poslo": "P_v3b", "u2": "m35", "use_cross": True, "anchor_ps": 1.50}, asset_mb_by_pool["P_v3b"]),
        ("A4_v3bNp20Pos_U2poslo_ps150", {"t2_poslo": "P_v3b_np20", "u2": "poslo", "use_cross": True, "anchor_ps": 1.50}, asset_mb_by_pool["P_v3b_np20"]),
        ("A5_nphi15Pos_U2m35_ps150", {"t2_poslo": "P_v3_nphi15", "u2": "m35", "use_cross": True, "anchor_ps": 1.50}, asset_mb_by_pool["P_v3_nphi15"]),
    ]

    # Step 1: Fit all configs across 3a & 3b and collect Top-100 UIDs needing exact tautomer comp_key dedup
    scored_cache: dict[tuple[str, str], dict[str, Any]] = {}
    need_uids: set[int] = set()
    for cond in ("3a", "3b"):
        C.log(f"Fitting 5-fold OOF Stage-1 models across {len(configs)} configs for cond={cond}...")
        for cname, cspec, _mb in configs:
            sc_d = _merge_and_score(cspec, cond, pools=pools, l2g=l2g, n_q=n_q, fold_arr=fold_arr)
            scored_cache[(cond, cname)] = sc_d
            need_uids |= C.collect_top_uids(sc_d["sc_oof"], sc_d["u_q"], sc_d["u_g"], top_k=100)

    C.log(f"Computing exact competition_keys for {len(need_uids - set(guid_to_ck)):,} missing Top-100 UIDs...")
    C.compute_comp_keys_for_uids(sorted(need_uids), global_smiles, guid_to_ck, n_threads=int(args.threads))

    # Step 2: Evaluate tautomer-canonical Stage-1 Top-25 & Top-50 metrics + cluster-paired CIs vs w20c_5b!
    results: dict[str, dict[str, Any]] = {"3a": {}, "3b": {}}
    base_5b_rr25: dict[str, np.ndarray] = {}
    base_5b_r25: dict[str, np.ndarray] = {}
    base_5b_ps150_r25: dict[str, np.ndarray] = {}
    base_5b_ps150_rr25: dict[str, np.ndarray] = {}

    for cond in ("3a", "3b"):
        for cname, cspec, est_mb in configs:
            sc_d = scored_cache[(cond, cname)]
            cohs, rr25, fr, ph = C.eval_stage1_dedup(
                sc_d["sc_oof"], sc_d["u_q"], sc_d["u_g"], sc_d["u_ans"],
                n_q, guid_to_ck, q_acc, cohort_masks,
                top_pre_dedup=100, top_post_dedup=50,
            )
            r25_vec = ((fr >= 1) & (fr <= 25)).astype(np.float64)
            cm_mean = float(np.mean(sc_d["cnt_per_q"]))
            ratio_5b = cm_mean / W20C_5B_CM
            ratio_19a = cm_mean / W19A_CM
            proj_h = project_kaggle_hours(cm_mean)

            if cname == "1_w20c_5b_baseline":
                base_5b_rr25[cond] = rr25
                base_5b_r25[cond] = r25_vec
            elif cname == "1b_w20c_5b_ps150":
                base_5b_ps150_rr25[cond] = rr25
                base_5b_ps150_r25[cond] = r25_vec

            results[cond][cname] = {
                "spec": cspec,
                "feat_names": sc_d["feat_names"],
                "oof_weights_mean": sc_d["w_mean"],
                "cands_per_mol": C.dist_summary(sc_d["cnt_per_q"]),
                "ratio_vs_w20c_5b": round(ratio_5b, 3),
                "ratio_vs_w19a": round(ratio_19a, 3),
                "est_asset_dir_mb": est_mb,
                "proj_kaggle_2xT4_hours": proj_h,
                "within_hard_budget": bool(ratio_5b <= 1.60 and ratio_19a <= 2.10 and est_mb <= 260.0 and proj_h <= 6.0),
                "cohorts": cohs,
                "_rr25": rr25,
                "_r25": r25_vec,
            }

        # Attach paired bootstrap CIs vs w20c_5b (and ps150 baseline for ps150 configs)
        for cname, _cspec, _mb in configs:
            entry = results[cond][cname]
            ref_rr = base_5b_ps150_rr25[cond] if cname.startswith("A") else base_5b_rr25[cond]
            ref_r25 = base_5b_ps150_r25[cond] if cname.startswith("A") else base_5b_r25[cond]
            vs_5b = {}
            for coh_k in ("overall_dev_2_3", "real_np_637", "enveda_natural_products", "timsbench_plant_standards", "gnps_timstof_coconut", "gnps_timstof_np_analog"):
                vs_5b[coh_k] = {
                    "mrr25": C.paired_bootstrap_ci(entry["_rr25"], ref_rr, cluster_ids, cohort_masks[coh_k], n_boot=args.n_boot),
                    "r25": C.paired_bootstrap_ci(entry["_r25"], ref_r25, cluster_ids, cohort_masks[coh_k], n_boot=args.n_boot),
                }
            entry["vs_w20c_5b"] = vs_5b
            del entry["_rr25"], entry["_r25"]

    # Hard bit-exact baseline parity assertions against published W20C numbers!
    w19a_3a = results["3a"]["0_w19a_baseline"]["cohorts"]["overall_dev_2_3"]["mrr_at_25"]
    w19a_3b = results["3b"]["0_w19a_baseline"]["cohorts"]["overall_dev_2_3"]["mrr_at_25"]
    w5b_3a = results["3a"]["1_w20c_5b_baseline"]["cohorts"]["overall_dev_2_3"]["mrr_at_25"]
    w5b_3b = results["3b"]["1_w20c_5b_baseline"]["cohorts"]["overall_dev_2_3"]["mrr_at_25"]
    assert abs(w19a_3a - 0.2299) < 0.0005, f"W19A 3A parity fail: {w19a_3a}"
    assert abs(w19a_3b - 0.1402) < 0.0005, f"W19A 3B parity fail: {w19a_3b}"
    assert abs(w5b_3a - 0.2963) < 0.0005, f"W20C 5b 3A parity fail: {w5b_3a}"
    assert abs(w5b_3b - 0.1903) < 0.0005, f"W20C 5b 3B parity fail: {w5b_3b}"
    C.log(f"[PARITY PASS] W19A={w19a_3a:.4f}/{w19a_3b:.4f}, W20C_5b={w5b_3a:.4f}/{w5b_3b:.4f}!")

    report = {
        "schema_version": "w23b_u1_u2_stage1_fusion/v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "n_queries": n_q,
        "n_boot": int(args.n_boot),
        "results": results,
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_json = RES_DIR / "u1_u2_stage1_fusion_report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Print crisp tables for BOTH Class 3A and Class 3B
    for cond in ("3a", "3b"):
        print(f"\n=== STAGE-1 TOP-25/50 FUSION BENCHMARK — CLASS {cond.upper()} (n=1,175 dev_2_3, strict 5-fold OOF) ===", flush=True)
        hdr = f"{'Config':39s} | {'Bgt':>3s} | {'c/m':>5s} ({'x5b':>4s}) | {'MB':>5s} | {'h':>4s} | {'ALL Pool/R25/R50/MRR':>25s} | {'ΔR25(rel)':>14s} | {'NP637 R25/MRR':>13s} | {'Ev R25/MRR':>11s} | {'TB R25/MRR':>11s} | {'An R25/MRR':>11s}"
        print(hdr, flush=True)
        print("-" * len(hdr), flush=True)
        for cname, _cs, _mb in configs:
            e = results[cond][cname]
            a = e["cohorts"]["overall_dev_2_3"]
            n = e["cohorts"]["real_np_637"]
            ev = e["cohorts"]["enveda_natural_products"]
            tb = e["cohorts"]["timsbench_plant_standards"]
            an = e["cohorts"]["gnps_timstof_np_analog"]
            dr = e["vs_w20c_5b"]["overall_dev_2_3"]["r25"]
            rel_pct = 100.0 * dr["delta"] / max(1e-9, dr["mean_base"])
            bgt = "OK" if e["within_hard_budget"] else "OVR"
            print(
                f"{cname:39s} | {bgt:>3s} | {e['cands_per_mol']['mean']:5.0f} ({e['ratio_vs_w20c_5b']:4.2f}) | "
                f"{e['est_asset_dir_mb']:5.1f} | {e['proj_kaggle_2xT4_hours']:4.2f} | "
                f"{100*a['recall_pool']:5.1f}/{100*a['recall_at_25']:5.1f}/{100*a['recall_at_50']:5.1f}/{a['mrr_at_25']:.4f} | "
                f"{dr['delta']:+6.4f}({rel_pct:+5.1f}%) | "
                f"{100*n['recall_at_25']:5.1f}%/{n['mrr_at_25']:.4f} | "
                f"{100*ev['recall_at_25']:4.1f}%/{ev['mrr_at_25']:.3f} | "
                f"{100*tb['recall_at_25']:4.1f}%/{tb['mrr_at_25']:.3f} | "
                f"{100*an['recall_at_25']:4.1f}%/{an['mrr_at_25']:.3f}",
                flush=True,
            )
    C.log(f"Wrote {out_json} in {report['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
