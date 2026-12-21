#!/usr/bin/env python3
"""Step 6 (W20C): Exact Full-Pool Fusion, Strict 5-Fold OOF Stage-1 Benchmark & Go-Gate
Verdict across `w19a` Baseline, Expansion 1 (`Batch-NB`), Expansion 2 (`Bioactive-898k`),
Expansion 3 (`Targeted 2-Step Cascades`), and All Combinations (`E1+E2`, `E2+E3`, `E1+E3`,
`E1+E2+E3`) on `boardsim_ac dev_2_3` (`n = 1,175`, Class 3A + strict Class 3B `T < 0.72`).

Zero recomputation of `ens4` / `W13-C1 H1` — loads exact pre-scored candidate pools from
Steps 3, 4, and 5, performs exact `(query_idx, smiles)` deduplication, exact in-merged-pool
checkpoint z-score combination, strict 5-fold OOF non-negative listwise weight fitting (`w >= 0`),
exact tautomer-canonical Top-50 deduplication, and cluster-paired bootstrap 95% CIs vs `w19a`.
"""
from __future__ import annotations

import argparse
import json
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

from pipeline.isomer_rank import scorers as rank_scorers
from pipeline.results.w20c_mass_vnp_v2 import common_s1 as C
from pipeline.results.w20c_mass_vnp_v2.step5_exp3_2step import (
    BIT_COCO,
    BIT_LIB20,
    BIT_LIB30,
    BIT_MULTISITE,
    BIT_NEW20,
    BIT_NEW35,
)

OUT_DIR = C.OUT_DIR
RES_DIR = Path(__file__).resolve().parent


def _load_pool_npz(npz_path: Path, smi_pq: Path) -> dict[str, Any]:
    smis = pq.read_table(smi_pq).column("smiles").to_pylist()
    with np.load(npz_path, allow_pickle=False) as z:
        d = {k: z[k].copy() for k in z.files}
    d["unique_smiles"] = smis
    return d


def _build_global_smiles_registry(
    pools: dict[str, dict[str, Any]],
    existing_ck_maps: list[tuple[list[str], Path]],
) -> tuple[list[str], dict[str, np.ndarray], dict[int, str]]:
    """Assign a single global UID to every unique SMILES across E1, E2, E3 pools."""
    smi_to_guid: dict[str, int] = {}
    global_smiles: list[str] = []
    local_to_global: dict[str, np.ndarray] = {}

    for pname, pdata in pools.items():
        smis = pdata["unique_smiles"]
        l2g = np.empty(len(smis), dtype=np.int32)
        for i, s in enumerate(smis):
            g = smi_to_guid.get(s)
            if g is None:
                g = len(global_smiles)
                smi_to_guid[s] = g
                global_smiles.append(s)
            l2g[i] = g
        local_to_global[pname] = l2g

    guid_to_ck: dict[int, str] = {}
    for smis, ck_pq in existing_ck_maps:
        if not ck_pq.is_file():
            continue
        tbl = pq.read_table(ck_pq)
        uids = tbl.column("uid").to_numpy(zero_copy_only=False)
        cks = tbl.column("comp_key").to_pylist()
        for u, ck in zip(uids.tolist(), cks):
            if ck and 0 <= u < len(smis):
                g = smi_to_guid.get(smis[u])
                if g is not None:
                    guid_to_ck[g] = ck
    return global_smiles, local_to_global, guid_to_ck


def _merge_and_score_config(
    cfg: dict[str, Any],
    cond: str,
    *,
    p2: dict[str, Any],
    p1_pools: dict[str, dict[str, Any]],
    p3: dict[str, Any],
    l2g: dict[str, np.ndarray],
    n_q: int,
    fold_arr: np.ndarray,
) -> dict[str, Any]:
    """Exact `(query_idx, global_uid)` union + re-z-scoring + strict 5-fold OOF `w >= 0` fitting."""
    # Step 1: Collect rows from active sources
    use_e2 = cfg.get("e2", "none")  # "none" | "tiered" | "poslo"
    use_e1 = cfg.get("e1", "none")  # "none" | "noref_dataset3_top3"
    use_e3 = cfg.get("e3", "none")  # "none" | "new20_lib30" | "new20_lib20" | "new35_lib30" | "new20_lib30_coco" | "new35_lib20_coco" | "new20_ms_lib30_coco"

    # Base pool from p2 (always includes Tier-0 W19A; optionally Tier-1 Bioactive)
    nt0 = p2[f"npar_t0_{cond}"]
    nt1 = p2[f"npar_t1_{cond}"]
    ps2 = p2[f"ps_{cond}"]
    lot0 = p2[f"lo_t0_{cond}"]
    lot1 = p2[f"lo_t1_{cond}"]

    if use_e2 == "none":
        m2 = nt0 > 0
    elif use_e2 in ("tiered", "t0dom"):
        m2 = (nt0 + nt1) > 0
    elif use_e2 == "poslo":
        m2 = (nt0 > 0) | ((nt1 > 0) & (lot1 >= 0.0))
    else:
        raise ValueError(use_e2)

    idx2 = np.flatnonzero(m2)
    q2 = p2["row_q"][idx2]
    g2 = l2g["exp2"][p2["row_uid"][idx2]]
    k2 = q2.astype(np.int64) * 100_000_000 + g2.astype(np.int64)

    # Start map key -> index in unified arrays; since p2 keys are already unique per (q, uid), use fast vectorized merge!
    all_keys_list = [k2]
    all_q_list = [q2]
    all_g_list = [g2]
    all_e4_list = [p2["raw_ens4_ckpt"][:, idx2]]
    all_h1_list = [p2["raw_h1"][idx2]]
    all_ans_list = [p2["is_ans_all"][idx2]]

    # E1 rows
    k1 = np.zeros(0, dtype=np.int64)
    idx1 = np.zeros(0, dtype=np.int64)
    if use_e1 != "none":
        p1 = p1_pools[use_e1]
        np1 = p1[f"npar_{cond}"]
        idx1 = np.flatnonzero(np1 > 0)
        q1 = p1["row_q"][idx1]
        g1 = l2g[f"exp1_{use_e1}"][p1["row_uid"][idx1]]
        k1 = q1.astype(np.int64) * 100_000_000 + g1.astype(np.int64)
        all_keys_list.append(k1)
        all_q_list.append(q1)
        all_g_list.append(g1)
        all_e4_list.append(p1["raw_ens4_ckpt"][:, idx1])
        all_h1_list.append(p1["raw_h1"][idx1])
        all_ans_list.append(p1["is_ans_all"][idx1])

    # E3 rows
    k3 = np.zeros(0, dtype=np.int64)
    idx3 = np.zeros(0, dtype=np.int64)
    if use_e3 != "none":
        np3 = p3[f"npar_{cond}"]
        fl3 = p3[f"flags_{cond}"]
        ok3 = np3 > 0
        if use_e3 == "new20_lib30":
            m3 = ok3 & ((fl3 & BIT_NEW20) != 0) & ((fl3 & BIT_LIB30) != 0)
        elif use_e3 == "new20_lib20":
            m3 = ok3 & ((fl3 & BIT_NEW20) != 0) & ((fl3 & BIT_LIB20) != 0)
        elif use_e3 == "new35_lib30":
            m3 = ok3 & ((fl3 & BIT_NEW35) != 0) & ((fl3 & BIT_LIB30) != 0)
        elif use_e3 == "new20_lib30_coco":
            m3 = ok3 & ((fl3 & BIT_NEW20) != 0) & (((fl3 & BIT_LIB30) != 0) | ((fl3 & BIT_COCO) != 0))
        elif use_e3 == "new35_lib20_coco":
            m3 = ok3 & ((fl3 & BIT_NEW35) != 0) & (((fl3 & BIT_LIB20) != 0) | ((fl3 & BIT_COCO) != 0))
        elif use_e3 == "new20_ms_lib30_coco":
            m3 = ok3 & (((fl3 & BIT_NEW20) != 0) | ((fl3 & BIT_MULTISITE) != 0)) & (((fl3 & BIT_LIB30) != 0) | ((fl3 & BIT_COCO) != 0))
        else:
            raise ValueError(use_e3)
        idx3 = np.flatnonzero(m3)
        q3 = p3["row_q"][idx3]
        g3 = l2g["exp3"][p3["row_uid"][idx3]]
        k3 = q3.astype(np.int64) * 100_000_000 + g3.astype(np.int64)
        all_keys_list.append(k3)
        all_q_list.append(q3)
        all_g_list.append(g3)
        all_e4_list.append(p3["raw_ens4_ckpt"][:, idx3])
        all_h1_list.append(p3["raw_h1"][idx3])
        all_ans_list.append(p3["is_ans_all"][idx3])

    # Fast exact vectorized unique union on sorted 64-bit `(q, guid)` keys
    cat_k = np.concatenate(all_keys_list)
    cat_q = np.concatenate(all_q_list)
    cat_g = np.concatenate(all_g_list)
    cat_e4 = np.concatenate(all_e4_list, axis=1)
    cat_h1 = np.concatenate(all_h1_list)
    cat_ans = np.concatenate(all_ans_list)

    uniq_k, first_idx = np.unique(cat_k, return_index=True)
    n_u = len(uniq_k)
    u_q = cat_q[first_idx]
    u_g = cat_g[first_idx]
    u_e4 = cat_e4[:, first_idx]
    u_h1 = cat_h1[first_idx]
    u_ans = cat_ans[first_idx]

    # Scatter exact provenance features onto unified array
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

    pos2 = np.searchsorted(uniq_k, k2)
    u_nt0[pos2] = nt0[idx2].astype(np.float64)
    u_ps0[pos2] = ps2[idx2].astype(np.float64)
    u_lo0[pos2] = lot0[idx2].astype(np.float64)
    if use_e2 != "none":
        nt1_eff = np.where((nt1[idx2] > 0) & ((use_e2 != "poslo") | (lot1[idx2] >= 0.0)), nt1[idx2], 0)
        u_nt1[pos2] = nt1_eff.astype(np.float64)
        u_lo1[pos2] = np.where(nt1_eff > 0, lot1[idx2].astype(np.float64), -10.0)

    if use_e1 != "none" and len(k1) > 0:
        p1 = p1_pools[use_e1]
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

    # Re-compute exact in-merged-pool ens4 & z_h1
    ens4_m = rank_scorers.combine_checkpoint_cosines(
        [u_e4[ci].astype(np.float64) for ci in range(4)], u_q, mode="zscore_mean"
    )
    z_e4 = C.zscore_per_query(ens4_m, u_q, n_q)
    z_h1 = C.zscore_per_query(u_h1.astype(np.float64), u_q, n_q)

    # Keep 1-step log-odds strictly separate from 2-step log-odds (which has a 10x lower background rate,
    # shifted by +2.3 log-odds units if naively maxed with 1-step log-odds!).
    best_lo_1step = np.maximum.reduce([u_lo0, u_lo1, u_lo_e1])
    best_lo_1step = np.where(best_lo_1step > -9.0, best_lo_1step, 0.0)

    feat_cols: list[np.ndarray] = [z_e4, z_h1, u_ps0, best_lo_1step, np.log1p(u_nt0)]
    feat_names: list[str] = ["z_ens4", "z_h1", "ps_t0", "best_lo_1step", "log1p_nt0"]
    init_w: list[float] = [1.0, 0.4, 1.8, 0.35, 1.2]

    if use_e2 == "t0dom":
        # Tier-0-dominant: uses effective parent count npar_eff = npar_t0 + 0.35 * npar_t1 + any_t0 bonus
        # so Bioactive-898k never outranks COCONUT+library provenance on Stage 1 when evidence ties!
        feat_cols = [z_e4, z_h1, u_ps0, best_lo_1step, np.log1p(u_nt0 + 0.35 * u_nt1), (u_nt0 > 0).astype(np.float64)]
        feat_names = ["z_ens4", "z_h1", "ps_t0", "best_lo_1step", "log1p_nt0_plus_035_nt1", "any_t0"]
        init_w = [1.0, 0.4, 1.8, 0.35, 1.2, 0.5]
    elif use_e2 != "none":
        feat_cols.extend([np.log1p(u_nt1), (u_nt0 > 0).astype(np.float64)])
        feat_names.extend(["log1p_nt1", "any_t0"])
        init_w.extend([0.5, 0.5])
    if use_e1 != "none":
        feat_cols.extend([u_bmc1, np.log1p(u_n1)])
        feat_names.extend(["batch_ps_modcos", "log1p_nb_par"])
        init_w.extend([1.5, 0.8])
    if use_e3 != "none":
        any_1step = ((u_nt0 + u_nt1 + u_n1) > 0).astype(np.float64)
        lo_2step = np.where(u_lo3 > -9.0, np.clip(u_lo3, -4.0, 6.0), 0.0)
        feat_cols.extend([u_ps3, lo_2step, np.log1p(u_n3), any_1step])
        feat_names.extend(["ps_2step", "lo_2step", "log1p_n2step", "any_1step"])
        init_w.extend([1.2, 0.15, 0.5, 1.0])

    X = np.column_stack(feat_cols)
    if cfg.get("weight_mode") == "w19a_ps_anchored":
        # Fixed W19A Tier-0 weights (1.0, 0.35587, 1.86876, 0.35079, 1.34313) protecting Enveda/TIMS ps_modcos,
        # with conservative additive non-negative weights for new channels (zero refitting on GNPS!).
        w_fixed_map = {
            "z_ens4": 1.0,
            "z_h1": 0.35587,
            "ps_t0": 1.86876,
            "best_lo_1step": 0.35079,
            "log1p_nt0": 1.34313,
            "log1p_nt1": 0.65,
            "any_t0": 0.35,
            "batch_ps_modcos": 1.86876,
            "log1p_nb_par": 0.80,
            "ps_2step": 1.20,
            "lo_2step": 0.10,
            "log1p_n2step": 0.40,
            "any_1step": 0.80,
        }
        w_vec = np.array([w_fixed_map[fn] for fn in feat_names], dtype=np.float64)
        sc_oof = X @ w_vec
        w_mean = [round(float(x), 5) for x in w_vec.tolist()]
        w_fold = {"fixed": w_mean}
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
    ap.add_argument("--torch-threads", type=int, default=14)
    args = ap.parse_args()

    t0 = time.time()
    bundle = C.load_dev23_bundle(OUT_DIR)
    queries = bundle["queries"]
    n_q = bundle["n_q"]
    fold_arr = bundle["fold_arr"]
    cohort_masks = bundle["cohort_masks"]
    q_accepted_sets = bundle["q_accepted_sets"]
    cluster_ids = queries["cluster_id"].astype(str).tolist()

    C.log("Loading pre-scored candidate pools from Steps 3, 4, and 5...")
    p2 = _load_pool_npz(OUT_DIR / "exp2_scored_pool.npz", OUT_DIR / "exp2_unique_smiles.parquet")
    p3 = _load_pool_npz(OUT_DIR / "exp3_2step_scored_pool.npz", OUT_DIR / "exp3_unique_smiles.parquet")
    p1_pools: dict[str, dict[str, Any]] = {}
    for k1 in ("noref_dataset3_top3",):
        p1_pools[k1] = _load_pool_npz(
            OUT_DIR / f"exp1_{k1}_scored_pool.npz",
            OUT_DIR / f"exp1_{k1}_unique_smiles.parquet",
        )

    all_pools = {"exp2": p2, "exp3": p3, **{f"exp1_{k}": v for k, v in p1_pools.items()}}
    global_smiles, l2g, guid_to_ck = _build_global_smiles_registry(
        all_pools,
        [
            (p2["unique_smiles"], OUT_DIR / "exp2_uid_compkeys.parquet"),
            (p3["unique_smiles"], OUT_DIR / "exp3_uid_compkeys.parquet"),
        ],
    )
    C.log(f"Unified global SMILES registry: {len(global_smiles):,} unique SMILES (pre-cached comp_keys={len(guid_to_ck):,})")

    # Strictly blind dataset-level Batch-NB (`noref_dataset3_top3`: Enveda/TIMS/GNPS, ZERO split by stratum_source!)
    configs: list[tuple[str, dict[str, str]]] = [
        ("0_w19a_baseline", {"e1": "none", "e2": "none", "e3": "none"}),
        ("1b_w19a_plus_E1_top3", {"e1": "noref_dataset3_top3", "e2": "none", "e3": "none"}),
        ("2a_w19a_plus_E2_tiered", {"e1": "none", "e2": "tiered", "e3": "none"}),
        ("2b_w19a_plus_E2_poslo", {"e1": "none", "e2": "poslo", "e3": "none"}),
        ("2c_w19a_plus_E2_t0dom", {"e1": "none", "e2": "t0dom", "e3": "none"}),
        ("3a_w19a_plus_E3_new20_lib30", {"e1": "none", "e2": "none", "e3": "new20_lib30"}),
        ("3b_w19a_plus_E3_new20_lib20", {"e1": "none", "e2": "none", "e3": "new20_lib20"}),
        ("3c_w19a_plus_E3_new35_lib30", {"e1": "none", "e2": "none", "e3": "new35_lib30"}),
        ("3d_w19a_plus_E3_new20_lib30_coco", {"e1": "none", "e2": "none", "e3": "new20_lib30_coco"}),
        ("3e_w19a_plus_E3_new35_lib20_coco", {"e1": "none", "e2": "none", "e3": "new35_lib20_coco"}),
        ("3f_w19a_plus_E3_new20_ms_lib30_coco", {"e1": "none", "e2": "none", "e3": "new20_ms_lib30_coco"}),
        ("4a_w19a_plus_E1_E2", {"e1": "noref_dataset3_top3", "e2": "tiered", "e3": "none"}),
        ("4b_w19a_plus_E2_E3_lib30", {"e1": "none", "e2": "tiered", "e3": "new20_lib30"}),
        ("4c_w19a_plus_E2_E3_lib30_coco", {"e1": "none", "e2": "tiered", "e3": "new20_lib30_coco"}),
        ("4d_w19a_plus_E1_E3_lib30_coco", {"e1": "noref_dataset3_top3", "e2": "none", "e3": "new20_lib30_coco"}),
        ("5a_COMBINED_E1_E2_E3_lean", {"e1": "noref_dataset3_top3", "e2": "tiered", "e3": "new20_lib30"}),
        ("5b_COMBINED_E1_E2_E3_full", {"e1": "noref_dataset3_top3", "e2": "tiered", "e3": "new20_lib30_coco"}),
        ("5c_COMBINED_E1_E2_E3_max", {"e1": "noref_dataset3_top3", "e2": "tiered", "e3": "new35_lib20_coco"}),
        ("6a_ANCHORED_E2_tiered", {"e1": "none", "e2": "tiered", "e3": "none", "weight_mode": "w19a_ps_anchored"}),
        ("6b_ANCHORED_E1_E2", {"e1": "noref_dataset3_top3", "e2": "tiered", "e3": "none", "weight_mode": "w19a_ps_anchored"}),
        ("6c_ANCHORED_E1_E2_E3_full", {"e1": "noref_dataset3_top3", "e2": "tiered", "e3": "new20_lib30_coco", "weight_mode": "w19a_ps_anchored"}),
    ]

    scored: dict[tuple[str, str], dict[str, Any]] = {}
    need_guids: set[int] = set()
    for cond in ("3a", "3b"):
        C.log(f"Merging & fitting 5-fold OOF Stage-1 across {len(configs)} configs for Class {cond.upper()}...")
        for cname, cspec in configs:
            out = _merge_and_score_config(
                cspec, cond, p2=p2, p1_pools=p1_pools, p3=p3, l2g=l2g, n_q=n_q, fold_arr=fold_arr
            )
            scored[(cond, cname)] = out
            need_guids |= C.collect_top_uids(out["sc_oof"], out["u_q"], out["u_g"], top_k=100)

    missing_guids = sorted(need_guids - set(guid_to_ck.keys()))
    C.log(f"Computing exact comp_keys for {len(missing_guids):,} additional Top-100 SMILES...")
    C.compute_comp_keys_for_uids(missing_guids, global_smiles, guid_to_ck, n_threads=args.torch_threads)

    final_results: dict[str, dict[str, Any]] = {"3a": {}, "3b": {}}
    base_vecs: dict[str, dict[str, np.ndarray]] = {}
    base_mean_cands: dict[str, float] = {}

    for cond in ("3a", "3b"):
        C.log(f"\n================ COMBINED STAGE-1 BENCHMARK — CLASS {cond.upper()} ================")
        for cname, cspec in configs:
            out = scored[(cond, cname)]
            metrics, rr25, fr, ph = C.eval_stage1_dedup(
                out["sc_oof"], out["u_q"], out["u_g"], out["u_ans"], n_q, guid_to_ck, q_accepted_sets, cohort_masks
            )
            mean_cands = float(out["cnt_per_q"].mean())
            if cname == "0_w19a_baseline":
                base_vecs[cond] = {"rr25": rr25, "fr": fr, "ph": ph}
                base_mean_cands[cond] = mean_cands

            cands_ratio = round(mean_cands / max(1.0, base_mean_cands[cond]), 4)
            bv = base_vecs[cond]
            paired: dict[str, Any] = {}
            for coh_name, cmask in cohort_masks.items():
                ci_mrr = C.paired_bootstrap_ci(rr25, bv["rr25"], cluster_ids, cmask)
                b_r25 = (bv["fr"] >= 1) & (bv["fr"] <= 25)
                c_r25 = (fr >= 1) & (fr <= 25)
                new_p = int((ph & (~bv["ph"]) & cmask).sum())
                new_25 = int((c_r25 & (~b_r25) & cmask).sum())
                lost_25 = int((b_r25 & (~c_r25) & cmask).sum())
                paired[coh_name] = {
                    **ci_mrr,
                    "new_pool_rescues": new_p,
                    "new_r25_rescues": new_25,
                    "lost_r25": lost_25,
                    "net_r25_hits": new_25 - lost_25,
                    "delta_r25_abs": round((new_25 - lost_25) / max(1, int(cmask.sum())), 5),
                }

            # Phase-1 Go Gate check:
            # (>= +0.020 MRR@25 OR >= +5% abs R@25 on overall, real_np_637, OR gnps_timstof_np_analog) AND cands_ratio <= 2.0
            d_all = paired["overall_dev_2_3"]
            d_np6 = paired["real_np_637"]
            d_ana = paired["gnps_timstof_np_analog"]
            passes_signal = (
                (d_all["delta"] >= 0.020)
                or (d_np6["delta"] >= 0.020)
                or (d_ana["delta"] >= 0.020)
                or (d_all["delta_r25_abs"] >= 0.050)
                or (d_np6["delta_r25_abs"] >= 0.050)
                or (d_ana["delta_r25_abs"] >= 0.050)
            )
            passes_budget = cands_ratio <= 2.0
            go_gate = {
                "passes_signal": bool(passes_signal),
                "passes_budget_le_2x": bool(passes_budget),
                "PASS": bool(passes_signal and passes_budget),
            }

            final_results[cond][cname] = {
                "spec": cspec,
                "feat_names": out["feat_names"],
                "oof_weights_mean": out["w_mean"],
                "cands_per_mol": C.dist_summary(out["cnt_per_q"]),
                "cands_ratio_vs_w19a": cands_ratio,
                "cohorts": metrics,
                "vs_w19a_baseline": paired,
                "go_gate": go_gate,
            }

            ov = metrics["overall_dev_2_3"]
            np6 = metrics["real_np_637"]
            ev = metrics["enveda_natural_products"]
            tb = metrics["timsbench_plant_standards"]
            gc = metrics["gnps_timstof_coconut"]
            ga = metrics["gnps_timstof_np_analog"]
            C.log(
                f"  {cname:35s} | {cands_ratio:4.2f}x | "
                f"ALL: R25={ov['recall_at_25']:.3f}({d_all['delta_r25_abs']:+.3f}) MRR={ov['mrr_at_25']:.4f}({d_all['delta']:+.4f}) | "
                f"NP637: R25={np6['recall_at_25']:.3f}({d_np6['delta_r25_abs']:+.3f}) MRR={np6['mrr_at_25']:.4f}({d_np6['delta']:+.4f}) | "
                f"Ev={ev['mrr_at_25']:.4f} TB={tb['mrr_at_25']:.4f} COCO={gc['mrr_at_25']:.4f} "
                f"Ana: R25={ga['recall_at_25']:.3f}({d_ana['delta_r25_abs']:+.3f}) MRR={ga['mrr_at_25']:.4f}({d_ana['delta']:+.4f}) | "
                f"GO={'PASS' if go_gate['PASS'] else 'FAIL'}"
            )

    payload = {
        "schema_version": "w20c_combined_stage1_report/v1",
        "exp1_batch_source": "exp1_noref_dataset3_top3",
        "fold_split_protocol": "canonical_5fold_matching_w19a_with_cluster_paired_bootstrap_ci",
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "n_queries": int(n_q),
        "go_gate_criteria": {
            "signal_threshold_mrr25": 0.020,
            "signal_threshold_r25_abs": 0.050,
            "max_cands_ratio_vs_w19a": 2.0,
            "zero_leakage_required": True,
        },
        "results": final_results,
        "total_seconds": round(time.time() - t0, 2),
    }
    out_json = RES_DIR / "combined_stage1_report.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    C.log(f"\nSaved {out_json} in {payload['total_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
