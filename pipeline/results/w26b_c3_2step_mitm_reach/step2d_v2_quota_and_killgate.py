#!/usr/bin/env python3
"""Wave 26B Step 2D — High-Reach v2 2-Step MITM + Dedicated 2-Step Quota Slots + Calibrated PPM Go-Big Kill Gate Audit.

Evaluates on `boardsim_ac dev_2_3` (`n = 1,175`, strict 5-fold OOF, `w >= 0`, `0%` prior shrinkage,
cluster-paired bootstrap 95% CIs directly against shipped `w24b_u2`):
  1. Deduplicated High-Reach 2-Step MITM v2 (`M1_Neural` + `M2_LibAll`, `ZERO_ISO + IN_1STEP + NEW`)
  2. Calibrated timsTOF `±5.0 ppm corr` (`M_q_corr = M_q / (1 + 1.45e-6)`, `~1.00x` candidates!)
     vs `±10.0 ppm corr` (`poslo/lib` outer annulus)
  3. Dedicated 2-Step Quota Merging into EXACT Top-25 (`Top-(25-Q)` unified + `Top-Q` best 2-step-only,
     `Q ∈ {0, 3, 4, 5, 6}`, ZERO extra Stage-2 GPU cost — strictly deduplicated by `comp_key`!)
     AND `K_stage2 = 30` (`Top-25 + Top-5`) stretch check!
  4. Strict OOF 2-step sub-ranker (`w_2step >= 0` fit strictly on training folds 0..4, regime-blind 3A
     weights applied identically to 3B — ZERO leakage!).

Outputs:
  - `pipeline/results/w26b_c3_2step_mitm_reach/step2d_v2_killgate_report.json`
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

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.isomer_rank import scorers as rank_scorers
from pipeline.paths import OUT
from pipeline.results.w20c_mass_vnp_v2 import common_s1 as C
from pipeline.results.w23b_mass_vnp_v3_reach import u1_u2_stage1_fusion as F
from pipeline.results.w26b_c3_2step_mitm_reach import step2c_stage1_fusion_and_killgate as S2C
from pipeline.results.w26b_c3_2step_mitm_reach.step2b_v2_highreach_mitm import (
    BIT_IN_1STEP,
    BIT_M1_NEURAL,
    BIT_M2_ALLPAIRS,
    BIT_M2_LIB20,
    BIT_NEW_DELTA,
    BIT_ZERO_ISO,
)

W24B_BUILD = Path("/home/dean/mass-spec-w24b-u2-tier01-rxns/build/w24b_u2_tier01_rxns")
W20C_BUILD = Path("/home/dean/mass-spec-w20c-mass-vnp-v2/build/w20c_mass_vnp_v2")
OUT_DIR = OUT / "w26b_c3_2step_mitm_reach"
RES_DIR = Path(__file__).resolve().parent
TIMSTOF_PPM_OFFSET = 1.45

# Pure 2-step sub-ranker features (all strictly non-negative positive evidence!)
S2_FEAT_NAMES: tuple[str, ...] = (
    "z_ens4_2s",
    "z_h1_2s",
    "ps_2step",
    "lo_2step_clip",
    "log1p_npar_2s",
    "par_neu_pos",
    "mass_gauss",
    "is_lib",
    "is_iso",
)
S2_INIT_W: tuple[float, ...] = (1.0, 0.30, 1.50, 0.05, 0.35, 0.25, 0.50, 0.30, 0.05)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_2step_subpool(
    mitm_d: Mapping[str, np.ndarray],
    pfx: str,
    n_q: int,
    mask: np.ndarray,
) -> dict[str, Any]:
    q = mitm_d[f"{pfx}_q"][mask].astype(np.int64)
    g = mitm_d[f"{pfx}_g"][mask].astype(np.int64)
    ans = mitm_d[f"{pfx}_ans"][mask].astype(bool)
    e4_raw = mitm_d[f"{pfx}_e4"][:, mask]
    h1_raw = mitm_d[f"{pfx}_h1"][mask].astype(np.float64)
    ps = mitm_d[f"{pfx}_ps"][mask].astype(np.float64)
    lo = np.clip(mitm_d[f"{pfx}_lo"][mask].astype(np.float64), -4.0, 6.0)
    npar = np.log1p(mitm_d[f"{pfx}_npar"][mask].astype(np.float64))
    pneu = np.maximum(0.0, mitm_d[f"{pfx}_pneu"][mask].astype(np.float64))
    ppm_c = np.abs(mitm_d[f"{pfx}_ppm"][mask].astype(np.float64))
    mg = np.exp(-0.5 * (ppm_c / 3.5) ** 2)
    fl = mitm_d[f"{pfx}_flags"][mask]
    is_lib = ((fl & (BIT_M2_LIB20 | BIT_M2_ALLPAIRS)) != 0).astype(np.float64)
    is_iso = ((fl & BIT_ZERO_ISO) != 0).astype(np.float64)

    e4_m = rank_scorers.combine_checkpoint_cosines([e4_raw[i].astype(np.float64) for i in range(4)], q, mode="zscore_mean")
    z_e4 = C.zscore_per_query(e4_m, q, n_q)
    z_h1 = C.zscore_per_query(h1_raw, q, n_q)
    X = np.column_stack([z_e4, z_h1, ps, lo, npar, pneu, mg, is_lib, is_iso])
    return {"X": X, "u_q": q, "u_g": g, "u_ans": ans, "cands_per_mol": float(len(q)) / float(n_q)}


def eval_quota_merged_topk(
    u_q: np.ndarray,
    u_g: np.ndarray,
    u_ans: np.ndarray,
    u_sc: np.ndarray,
    m_q: np.ndarray,
    m_g: np.ndarray,
    m_ans: np.ndarray,
    m_sc: np.ndarray,
    *,
    k_total: int,
    k_2step_reserve: int,
    n_q: int,
    guid_to_ck: Mapping[int, str],
    q_acc: list[frozenset[str]],
    cohort_masks: Mapping[str, np.ndarray],
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Exact tautomer-deduplicated Quota Merge into `k_total` slots:
      1. Take up to `k_primary = k_total - k_2step_reserve` top-ranked unique `comp_key`s from the
         unified Stage-1 pool `(u_q, u_g, u_sc)`.
      2. Fill up to `k_2step_reserve` dedicated slots with the top-ranked unique `comp_key`s from
         the 2-step MITM pool `(m_q, m_g, m_sc)` NOT ALREADY in the primary list!
      3. If fewer than `k_2step_reserve` net-new 2-step candidates exist for a query, backfill
         the remaining slots from unified Stage-1 ranks `k_primary+1 ..` so EVERY query gets full
         `k_total` candidates!
    """
    # Group unified indices by query, sorted by score desc
    ord_u = np.lexsort((u_g, -np.nan_to_num(u_sc, nan=-1e30), u_q))
    qu = u_q[ord_u]
    cuts_u = np.flatnonzero(np.r_[True, qu[1:] != qu[:-1], True]) if len(qu) else np.zeros(1, np.int64)
    u_by_q: dict[int, np.ndarray] = {}
    for ca, cb in zip(cuts_u[:-1], cuts_u[1:]):
        u_by_q[int(qu[ca])] = ord_u[ca:cb]

    # Group 2-step indices by query, sorted by 2-step score desc
    ord_m = np.lexsort((m_g, -np.nan_to_num(m_sc, nan=-1e30), m_q))
    qm = m_q[ord_m]
    cuts_m = np.flatnonzero(np.r_[True, qm[1:] != qm[:-1], True]) if len(qm) else np.zeros(1, np.int64)
    m_by_q: dict[int, np.ndarray] = {}
    for ca, cb in zip(cuts_m[:-1], cuts_m[1:]):
        m_by_q[int(qm[ca])] = ord_m[ca:cb]

    # Compute pool hit (union of u and m) and exact first rank in merged Top-`k_total`!
    pool_hit = np.zeros(n_q, dtype=bool)
    first_rank = np.zeros(n_q, dtype=np.int32)
    rr_at_k = np.zeros(n_q, dtype=np.float64)

    k_prim = k_total - k_2step_reserve

    for qi in range(n_q):
        acc = q_acc[qi]
        u_rows = u_by_q.get(qi)
        m_rows = m_by_q.get(qi)
        if u_rows is not None and bool(u_ans[u_rows].any()):
            pool_hit[qi] = True
        if m_rows is not None and bool(m_ans[m_rows].any()):
            pool_hit[qi] = True

        picked_cks: list[str] = []
        seen_ck: set[str] = set()
        # 1. Primary unified slots (`k_prim`)
        u_cursor = 0
        if u_rows is not None:
            n_u = len(u_rows)
            while u_cursor < n_u and len(picked_cks) < k_prim:
                r = int(u_rows[u_cursor])
                u_cursor += 1
                ck = guid_to_ck.get(int(u_g[r]))
                if not ck or ck in seen_ck:
                    continue
                seen_ck.add(ck)
                picked_cks.append(ck)

        # 2. Dedicated 2-step MITM slots (`k_2step_reserve`)
        if k_2step_reserve > 0 and m_rows is not None:
            added_2s = 0
            for r in m_rows.tolist():
                if added_2s >= k_2step_reserve or len(picked_cks) >= k_total:
                    break
                ck = guid_to_ck.get(int(m_g[r]))
                if not ck or ck in seen_ck:
                    continue
                seen_ck.add(ck)
                picked_cks.append(ck)
                added_2s += 1

        # 3. Backfill any unused slots from unified pool so total == k_total!
        if u_rows is not None and len(picked_cks) < k_total:
            n_u = len(u_rows)
            while u_cursor < n_u and len(picked_cks) < k_total:
                r = int(u_rows[u_cursor])
                u_cursor += 1
                ck = guid_to_ck.get(int(u_g[r]))
                if not ck or ck in seen_ck:
                    continue
                seen_ck.add(ck)
                picked_cks.append(ck)

        for rk, ck in enumerate(picked_cks, 1):
            if ck in acc:
                first_rank[qi] = rk
                rr_at_k[qi] = 1.0 / float(rk)
                break

    # Compute per-cohort metrics
    metrics: dict[str, Any] = {}
    for coh, cm in cohort_masks.items():
        n_c = int(cm.sum())
        ph_c = int(pool_hit[cm].sum())
        fr_c = first_rank[cm]
        rk_c = int(((fr_c >= 1) & (fr_c <= k_total)).sum())
        r1_c = int((fr_c == 1).sum())
        r5_c = int(((fr_c >= 1) & (fr_c <= 5)).sum())
        r10_c = int(((fr_c >= 1) & (fr_c <= 10)).sum())
        metrics[coh] = {
            "n": n_c,
            "hits_pool": ph_c,
            "recall_pool": round(ph_c / max(1, n_c), 5),
            "hits_at_k": rk_c,
            "recall_at_k": round(rk_c / max(1, n_c), 5),
            "mrr_at_k": round(float(rr_at_k[cm].mean()), 5),
            "recall_at_1": round(r1_c / max(1, n_c), 5),
            "recall_at_5": round(r5_c / max(1, n_c), 5),
            "recall_at_10": round(r10_c / max(1, n_c), 5),
        }
    return metrics, rr_at_k, first_rank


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

    w24b_t25 = pd.read_parquet(W24B_BUILD / "top25_U2_m35_42_tier01_dev23.parquet")
    w24b_r25, w24b_rr25 = {}, {}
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

    log("Loading w24b base pool + Arm PPM + Arm 2-Step MITM v2...")
    smi_to_g: dict[str, int] = {}
    global_smis: list[str] = []
    guid_to_ck: dict[int, str] = {}

    base_d = S2C.load_arm_mapped(
        W24B_BUILD / "prod_u2_tier01_stage1_pool.npz",
        W24B_BUILD / "prod_u2_tier01_unique_smiles.parquet",
        smi_to_g, global_smis, guid_to_ck,
    )
    ppm_d = S2C.load_arm_mapped(
        OUT_DIR / "arm_ppm_pool.npz",
        OUT_DIR / "arm_ppm_smiles.parquet",
        smi_to_g, global_smis, guid_to_ck,
    )
    mitm_d = S2C.load_arm_mapped(
        OUT_DIR / "arm_2step_mitm_v2_pool.npz",
        OUT_DIR / "arm_2step_mitm_v2_smiles.parquet",
        smi_to_g, global_smis, guid_to_ck,
    )
    # Dummy empty u3_d since U3 was dropped on 3B!
    empty_u3 = {f"{p}_{k}": np.zeros(0, dtype=np.int16) for p in ("a", "b") for k in ("q", "g", "nt0", "nt1", "lo", "ps", "ppm", "ans", "h1")}
    log(f"Unified SMILES table: {len(global_smis):,} unique SMILES")

    def m_v2(M: int, K: int = 200, ppm_neu_cap: float = 8.5, include_allpairs: bool = True):
        def _fn(d, p):
            fl = d[f"{p}_flags"]
            ml = (fl & (BIT_M2_LIB20 | BIT_M2_ALLPAIRS)) != 0 if include_allpairs else (fl & BIT_M2_LIB20) != 0
            mn = (
                ((fl & BIT_M1_NEURAL) != 0)
                & (d[f"{p}_nrk"] <= M)
                & (d[f"{p}_rk1c"] <= K)
                & (np.abs(d[f"{p}_ppm"].astype(np.float64)) <= ppm_neu_cap)
            )
            return ml | mn
        return _fn

    def m_lib_only():
        def _fn(d, p):
            return (d[f"{p}_flags"] & (BIT_M2_LIB20 | BIT_M2_ALLPAIRS)) != 0
        return _fn

    # Configs: (name, ppm_max, mitm_fn, quota_sweeps [(k_total, k_2s_reserve)])
    configs = [
        ("V2_0_LibAll_only", 0.0, m_lib_only(), [(25, 0), (25, 3), (25, 4), (30, 5)]),
        ("V2_1_M60_K200_LibAll", 0.0, m_v2(60, 200, 8.5), [(25, 0), (25, 3), (25, 4), (25, 5), (25, 6), (30, 5)]),
        ("V2_2_M100_K200_LibAll", 0.0, m_v2(100, 200, 8.5), [(25, 0), (25, 4), (25, 5), (25, 6), (30, 5), (30, 6)]),
        ("V2_3_M160_K200_LibAll", 0.0, m_v2(160, 200, 8.5), [(25, 0), (25, 4), (25, 5), (25, 6), (30, 5), (30, 6)]),
        ("V2_4_M100_K200_LibAll_PPM5corr", 5.0, m_v2(100, 200, 8.5), [(25, 0), (25, 4), (25, 5), (25, 6), (30, 5)]),
        ("V2_5_M160_K200_LibAll_PPM5corr", 5.0, m_v2(160, 200, 8.5), [(25, 0), (25, 4), (25, 5), (25, 6), (30, 5)]),
        ("V2_6_M100_K200_LibAll_PPM10", 10.0, m_v2(100, 200, 8.5), [(25, 0), (25, 4), (25, 5), (25, 6), (30, 5)]),
        ("V2_7_M160_K200_LibAll_PPM10", 10.0, m_v2(160, 200, 8.5), [(25, 0), (25, 4), (25, 5), (25, 6), (30, 5)]),
    ]

    all_reports: dict[str, Any] = {}
    log("\n=== WAVE 26B STEP 2D: HIGH-REACH V2 2-STEP MITM + DEDICATED 2-STEP QUOTA SLOTS (vs w24b_u2) ===")

    for cname, ppm_max, mfn, quotas in configs:
        t1 = time.time()
        # 1. Fit unified Stage-1 OOF weights (3A regime-blind applied to 3B!)
        p3a = S2C.merge_pools_vectorized(base_d, ppm_d, empty_u3, mitm_d, "a", n_q, ppm_max=ppm_max, u3_min_lo=None, mitm_mask_fn=mfn, use_ext_feats=True)
        p3b = S2C.merge_pools_vectorized(base_d, ppm_d, empty_u3, mitm_d, "b", n_q, ppm_max=ppm_max, u3_min_lo=None, mitm_mask_fn=mfn, use_ext_feats=True)
        n_f = p3a["X"].shape[1]
        sc_3a, wf_3a, wm_3a = F._fit_5fold_oof_anchored(
            p3a["X"], p3a["u_ans"], p3a["u_q"], fold_arr, init_w=S2C.EXT_INIT_W[:n_f], min_bounds=[0.0] * n_f
        )
        sc_3b_rb = np.zeros(len(p3b["u_q"]), dtype=np.float64)
        for f, wlist in wf_3a.items():
            in_te = (fold_arr == f)[p3b["u_q"]]
            sc_3b_rb[in_te] = p3b["X"][in_te] @ np.asarray(wlist, dtype=np.float64)

        # 2. Fit dedicated 2-step MITM sub-ranker strictly 5-fold OOF (`w >= 0`, regime-blind 3A -> 3B!)
        m3a = build_2step_subpool(mitm_d, "a", n_q, mfn(mitm_d, "a"))
        m3b = build_2step_subpool(mitm_d, "b", n_q, mfn(mitm_d, "b"))
        s2_3a, wf_s2, wm_s2 = F._fit_5fold_oof_anchored(
            m3a["X"], m3a["u_ans"], m3a["u_q"], fold_arr, init_w=S2_INIT_W, min_bounds=[0.0] * len(S2_FEAT_NAMES)
        )
        s2_3b_rb = np.zeros(len(m3b["u_q"]), dtype=np.float64)
        for f, wlist in wf_s2.items():
            in_te = (fold_arr == f)[m3b["u_q"]]
            s2_3b_rb[in_te] = m3b["X"][in_te] @ np.asarray(wlist, dtype=np.float64)

        cm3a = p3a["cands_per_mol"]
        k_hrs = F.project_kaggle_hours(cm3a)
        log(f"\n--- {cname} | cands/mol={cm3a:.1f} (2step={m3a['cands_per_mol']:.1f}) | proj Kaggle 2xT4={k_hrs:.2f}h ({time.time()-t1:.1f}s) ---")

        q_results: dict[str, Any] = {}
        for k_tot, k_res in quotas:
            qtag = f"K{k_tot}_Q{k_res}"
            met3a, rr3a, fr3a = eval_quota_merged_topk(
                p3a["u_q"], p3a["u_g"], p3a["u_ans"], sc_3a,
                m3a["u_q"], m3a["u_g"], m3a["u_ans"], s2_3a,
                k_total=k_tot, k_2step_reserve=k_res, n_q=n_q, guid_to_ck=guid_to_ck, q_acc=q_acc, cohort_masks=cohort_masks,
            )
            met3b, rr3b, fr3b = eval_quota_merged_topk(
                p3b["u_q"], p3b["u_g"], p3b["u_ans"], sc_3b_rb,
                m3b["u_q"], m3b["u_g"], m3b["u_ans"], s2_3b_rb,
                k_total=k_tot, k_2step_reserve=k_res, n_q=n_q, guid_to_ck=guid_to_ck, q_acc=q_acc, cohort_masks=cohort_masks,
            )

            def paired_ci(fr_c: np.ndarray, cond: str) -> dict[str, Any]:
                rk_c = ((fr_c >= 1) & (fr_c <= k_tot)).astype(np.float64)
                out = {}
                for coh in ("overall_dev_2_3", "real_np_637", "enveda_natural_products", "timsbench_plant_standards", "gnps_timstof_coconut", "gnps_timstof_np_analog"):
                    cm = cohort_masks[coh]
                    dr = C.paired_bootstrap_ci(rk_c, w24b_r25[cond], cluster_ids, cm, n_boot=args.n_boot)
                    bm = float(w24b_r25[cond][cm].mean())
                    cm_v = float(rk_c[cm].mean())
                    rel = round(100.0 * (cm_v - bm) / max(1e-9, bm), 2)
                    out[coh] = {**dr, "rel_pct": rel}
                return out

            ci3a = paired_ci(fr3a, "3a")
            ci3b = paired_ci(fr3b, "3b")
            # Adjust Kaggle projection if k_tot > 25 (Stage-2 is ~1.6h at K=25 -> +0.32h per +5)
            k_hrs_eff = round(k_hrs + (k_tot - 25) * 0.064, 2)
            log(
                f"  {qtag:8s} ({k_hrs_eff:4.2f}h) | "
                f"3A Pool={100*met3a['overall_dev_2_3']['recall_pool']:5.2f}% R@K={100*met3a['overall_dev_2_3']['recall_at_k']:5.2f}% ({ci3a['overall_dev_2_3']['rel_pct']:+6.2f}%) | "
                f"3B Pool={100*met3b['overall_dev_2_3']['recall_pool']:5.2f}% R@K={100*met3b['overall_dev_2_3']['recall_at_k']:5.2f}% ({ci3b['overall_dev_2_3']['rel_pct']:+6.2f}% CI[{ci3b['overall_dev_2_3']['ci_lo']:+.4f},{ci3b['overall_dev_2_3']['ci_hi']:+.4f}]) | "
                f"Ev3B={100*met3b['enveda_natural_products']['recall_at_k']:5.2f}% TB3B={100*met3b['timsbench_plant_standards']['recall_at_k']:5.2f}% "
                f"CO3B={100*met3b['gnps_timstof_coconut']['recall_at_k']:5.2f}% AN3B={100*met3b['gnps_timstof_np_analog']['recall_at_k']:5.2f}%"
            )
            q_results[qtag] = {
                "k_total": k_tot,
                "k_2step_reserve": k_res,
                "proj_kaggle_2xT4_hours": k_hrs_eff,
                "stage1_3a": met3a,
                "stage1_3b_regime_blind": met3b,
                "vs_w24b_3a": ci3a,
                "vs_w24b_3b_regime_blind": ci3b,
            }

        all_reports[cname] = {
            "cands_per_mol_3a": round(cm3a, 1),
            "cands_per_mol_3b": round(p3b["cands_per_mol"], 1),
            "cands_per_mol_2step": round(m3a["cands_per_mol"], 1),
            "oof_weights_unified_3a": wm_3a,
            "oof_weights_2step_3a": wm_s2,
            "quotas": q_results,
        }

    out_p = RES_DIR / "step2d_v2_killgate_report.json"
    out_p.write_text(
        json.dumps(
            {
                "schema_version": "w26b_step2d_v2_killgate/v1",
                "elapsed_s": round(time.time() - t0, 1),
                "casmi_files_read": 0,
                "sealed_1_3_rows_read": 0,
                "n_tier2_parents": 0,
                "configs": all_reports,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    log(f"Saved Step 2D report -> {out_p} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
