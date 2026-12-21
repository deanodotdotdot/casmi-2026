#!/usr/bin/env python3
"""Wave 32A Phase 1 — Step 3C (0.0 CU Local CPU):
Verify Top-K (`K = 100, 200, 400, ALL`) Stage-1 reranking feasibility, exact net-new Top-25
answer counts, and exact Kaggle `2× T4` runtime + serialized model disk budget for
`U3_B2_bio + clean_lp_full` (100% zero-leakage, 0 extra candidates, 0 VT0 attach).

Outputs:
  - `pipeline/results/w32a_vt0_mass_vnp_bridge/step3c_clean_lp_feasibility.json`
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.paths import INPUTS, OUT
from pipeline.results.w20c_mass_vnp_v2 import common_s1 as C
from pipeline.results.w23b_mass_vnp_v3_reach import u1_u2_stage1_fusion as F
from pipeline.results.w24b_u2_tier01_rxns import phase2_build_delta_pool as W24B
from pipeline.results.w32a_vt0_mass_vnp_bridge import step3b_eval_stage1_stage2_and_sizing as S3B

W20C_BUILD = Path("/home/dean/mass-spec-w20c-mass-vnp-v2/build/w20c_mass_vnp_v2")
W30A_BUILD = Path("/home/dean/mass-spec-w30a-u3-clean-np-rxns/build/w30a_u3_clean_np_rxns")
W30A_ASSETS = INPUTS / "w30a_u3_clean_np_rxns"
DATA_DIR = OUT / "w32a_vt0_mass_vnp_bridge"
RES_DIR = Path(__file__).resolve().parent


def main() -> int:
    t0 = time.time()
    bundle = C.load_dev23_bundle(W20C_BUILD)
    queries = bundle["queries"].sort_values(["dataset", "molecule_id"], kind="mergesort").reset_index(drop=True)
    BAD.assert_no_casmi(queries["dataset"].astype(str).unique().tolist())
    n_q = len(queries)
    fold_arr = bundle["fold_arr"]
    q_acc = bundle["q_accepted_sets"]
    q_excl_3a = bundle["q_excl_3a"]
    q_mq = queries["blind_neutral_mass"].to_numpy(dtype=np.float64)
    cluster_ids = queries["cluster_id"].astype(str).tolist()
    cohort_masks = dict(bundle["cohort_masks"])

    with np.load(DATA_DIR / "vt_code/lprior_split_keys.npz", allow_pickle=False) as lpz:
        vtlp_tr_pos = {x.decode("ascii") for x in lpz["tr_pos"].tolist()}
    in_vtlp_tr = np.fromiter(
        ((str(pk) in vtlp_tr_pos) or (str(pl) in vtlp_tr_pos) for pk, pl in zip(queries["primary_key"], queries["primary_plain_ik14"])),
        dtype=np.bool_, count=n_q,
    )
    cohort_masks["vtlp_strictly_heldout_855"] = ~in_vtlp_tr

    with np.load(W30A_BUILD / "prod_U3_B2_bio_stage1_pool.npz", allow_pickle=False) as zw:
        u3_raw = {k: zw[k].copy() for k in zw.files}
    u3_tbl = pq.read_table(W30A_BUILD / "prod_U3_B2_bio_unique_smiles.parquet")
    u3_smis = u3_tbl.column("smiles").to_pylist()
    u3_cks = u3_tbl.column("comp_key").to_pylist()
    u3_g2ck = {i: ck for i, ck in enumerate(u3_cks) if ck}

    with np.load(DATA_DIR / "vt0_predrop_dev23_pool.npz", allow_pickle=False) as zv:
        vt_raw = {k: zv[k].copy() for k in zv.files}
    vt_smis = pq.read_table(DATA_DIR / "vt0_predrop_unique_smiles.parquet").column("smiles").to_pylist()
    union_smis = pq.read_table(DATA_DIR / "union_lp52_smiles.parquet").column("smiles").to_pylist()
    with np.load(DATA_DIR / "union_lp52_descs.npz", allow_pickle=False) as zlp:
        union_descs = zlp["descs"].copy()
    ud_map = {s: i for i, s in enumerate(union_smis)}
    u3_g_to_ud = np.array([ud_map[s] for s in u3_smis], dtype=np.int32)
    vt_g_to_ud = np.array([ud_map[s] for s in vt_smis], dtype=np.int32)

    # Exact w30a U3_B2_bio baseline
    p3a = W24B._build_stage1_feature_matrix(u3_raw, "a", n_q)
    p3b = W24B._build_stage1_feature_matrix(u3_raw, "b", n_q)
    min_b14 = [0.0] * len(W24B.STAGE1_FEAT_NAMES)
    sc3a_b, wf3a_b, _ = F._fit_5fold_oof_anchored(p3a["X"], p3a["u_ans"], p3a["u_q"], fold_arr, init_w=W24B.STAGE1_INIT_W, min_bounds=min_b14)
    sc3b_b = np.zeros(len(p3b["u_q"]), dtype=np.float64)
    for f, wl in wf3a_b.items():
        in_te = (fold_arr == f)[p3b["u_q"]]
        sc3b_b[in_te] = p3b["X"][in_te] @ np.asarray(wl, dtype=np.float64)
    _, rr3a_b, fr3a_b, _ = C.eval_stage1_dedup(sc3a_b, p3a["u_q"], p3a["u_g"], p3a["u_ans"], n_q, u3_g2ck, q_acc, cohort_masks)
    _, rr3b_b, fr3b_b, _ = C.eval_stage1_dedup(sc3b_b, p3b["u_q"], p3b["u_g"], p3b["u_ans"], n_q, u3_g2ck, q_acc, cohort_masks)
    r25_3a_b = ((fr3a_b >= 1) & (fr3a_b <= 25)).astype(np.float64)
    r25_3b_b = ((fr3b_b >= 1) & (fr3b_b <= 25)).astype(np.float64)

    # Recompute exact deterministic 5-fold OOF clean_lp_full & measure UBJSON model size
    cp_df = pd.read_parquet(W30A_ASSETS / "clean_parents.parquet", columns=["comp_key", "ik14", "parent_tier"])
    clean_all_keys = set(cp_df["comp_key"].astype(str)) | set(cp_df["ik14"].astype(str))
    clean_t0_keys = set(cp_df.loc[cp_df["parent_tier"] == 0, "comp_key"].astype(str)) | set(cp_df.loc[cp_df["parent_tier"] == 0, "ik14"].astype(str))
    q_excl_all = set(BAD.load_final_slice_t1_keys())
    for s in q_excl_3a:
        q_excl_all.update(s)
    for s in q_acc:
        q_excl_all.update(s)

    lp_res = S3B.train_5fold_clean_lp_oof(
        u3_raw, u3_g_to_ud, u3_cks, vt_raw, vt_g_to_ud, union_descs, q_mq, fold_arr,
        q_excl_all, clean_t0_keys, clean_all_keys, n_threads=4,
    )

    # Fit one representative XGB model with exact same hyperparams to measure UBJSON byte size & inference speed
    X_sample = np.random.default_rng(7).normal(size=(200_000, 61)).astype(np.float32)
    y_sample = (np.random.default_rng(8).random(200_000) < 0.04).astype(np.float32)
    clf_sz = xgb.XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.06,
        subsample=0.75, colsample_bytree=0.75, reg_lambda=5.0,
        tree_method="hist", n_jobs=4, random_state=42, eval_metric="auc",
    )
    clf_sz.fit(X_sample, y_sample)
    with tempfile.TemporaryDirectory() as td:
        p_ubj = Path(td) / "clean_lp_full.ubj"
        clf_sz.get_booster().save_model(str(p_ubj))
        ubj_bytes = p_ubj.stat().st_size
    t_inf0 = time.time()
    _ = clf_sz.predict(X_sample[:100_000], output_margin=True)
    xgb_inf_ms_per_1k = 1000.0 * (time.time() - t_inf0) / 100.0

    # Fit u3_plus_clean_lp_full_0leak scores (exact parity with step3b)
    z_lpf_a = S3B._zscore_per_q_subset(lp_res["u3_a_full"], p3a["u_q"], n_q)
    z_lpf_b = S3B._zscore_per_q_subset(lp_res["u3_b_full"], p3b["u_q"], n_q)
    Xa = np.column_stack([p3a["X"], z_lpf_a])
    Xb = np.column_stack([p3b["X"], z_lpf_b])
    rep_all, sca_all, scb_all = S3B.eval_stage1_arm(
        Xa, p3a["u_ans"], p3a["u_q"], p3a["u_g"],
        Xb, p3b["u_ans"], p3b["u_q"], p3b["u_g"],
        fold_arr, n_q, u3_g2ck, q_acc, cohort_masks, cluster_ids,
        r25_3a_b, rr3a_b, r25_3b_b, rr3b_b, list(W24B.STAGE1_INIT_W) + [0.5], 10000,
        extra_cohorts=("vtlp_strictly_heldout_855",),
    )

    # Exact gain/loss molecule counts at Top-25 for full pool AND Top-K pre-filtered reranking (K=100, 200, 400)
    def _topk_mask(sc_base: np.ndarray, q_arr: np.ndarray, k_cap: int) -> np.ndarray:
        keep = np.zeros(len(q_arr), dtype=np.bool_)
        order = np.lexsort((-np.nan_to_num(sc_base, nan=-1e30), q_arr))
        qo = q_arr[order]
        cuts = np.flatnonzero(np.r_[True, qo[1:] != qo[:-1], True])
        for ca, cb in zip(cuts[:-1], cuts[1:]):
            keep[order[ca:min(cb, ca + k_cap)]] = True
        return keep

    topk_results: dict[str, Any] = {}
    for k_cap in (100, 200, 400, 999999):
        tag = "ALL" if k_cap > 100000 else f"top{k_cap}"
        if k_cap > 100000:
            ma = np.ones(len(p3a["u_q"]), dtype=np.bool_)
            mb = np.ones(len(p3b["u_q"]), dtype=np.bool_)
        else:
            ma = _topk_mask(sc3a_b, p3a["u_q"], k_cap)
            mb = _topk_mask(sc3b_b, p3b["u_q"], k_cap)
        # Re-zscore clean_lp_full strictly within the Top-K subset (matching real runtime!)
        z_ka = S3B._zscore_per_q_subset(lp_res["u3_a_full"][ma], p3a["u_q"][ma], n_q)
        z_kb = S3B._zscore_per_q_subset(lp_res["u3_b_full"][mb], p3b["u_q"][mb], n_q)
        Xa_k = np.column_stack([p3a["X"][ma], z_ka])
        Xb_k = np.column_stack([p3b["X"][mb], z_kb])
        rep_k, sca_k, scb_k = S3B.eval_stage1_arm(
            Xa_k, p3a["u_ans"][ma], p3a["u_q"][ma], p3a["u_g"][ma],
            Xb_k, p3b["u_ans"][mb], p3b["u_q"][mb], p3b["u_g"][mb],
            fold_arr, n_q, u3_g2ck, q_acc, cohort_masks, cluster_ids,
            r25_3a_b, rr3a_b, r25_3b_b, rr3b_b, list(W24B.STAGE1_INIT_W) + [0.5], 10000,
            extra_cohorts=("vtlp_strictly_heldout_855",),
        )
        _, _, fr_ka, _ = C.eval_stage1_dedup(sca_k, p3a["u_q"][ma], p3a["u_g"][ma], p3a["u_ans"][ma], n_q, u3_g2ck, q_acc, cohort_masks)
        _, _, fr_kb, _ = C.eval_stage1_dedup(scb_k, p3b["u_q"][mb], p3b["u_g"][mb], p3b["u_ans"][mb], n_q, u3_g2ck, q_acc, cohort_masks)
        h3a = (fr_ka >= 1) & (fr_ka <= 25)
        h3b = (fr_kb >= 1) & (fr_kb <= 25)
        g3a, l3a = int((h3a & (r25_3a_b < 0.5)).sum()), int(((~h3a) & (r25_3a_b > 0.5)).sum())
        g3b, l3b = int((h3b & (r25_3b_b < 0.5)).sum()), int(((~h3b) & (r25_3b_b > 0.5)).sum())

        # Exact runtime projection on Kaggle 2x T4 (4 CPU cores, measured 0.167 ms/SMILES on 4 cores = 702.7s / 4.212M SMILES)
        avg_cands = float(ma.sum()) / n_q
        est_1200_smiles = int(round(1200 * avg_cands))
        est_lp52_s_4core = round(est_1200_smiles * (702.7 / 4_212_076.0), 1)
        est_xgb_s_4core = round((est_1200_smiles / 1000.0) * xgb_inf_ms_per_1k / 1000.0, 2)

        topk_results[tag] = {
            "avg_cands_scored_per_mol": round(avg_cands, 1),
            "est_kaggle_1200mol_lp52_s_4core": est_lp52_s_4core,
            "est_kaggle_1200mol_xgb_s_4core": est_xgb_s_4core,
            "est_kaggle_1200mol_total_s": round(est_lp52_s_4core + est_xgb_s_4core, 1),
            "net_hits_3a": {"gained": g3a, "lost": l3a, "net": g3a - l3a},
            "net_hits_3b": {"gained": g3b, "lost": l3b, "net": g3b - l3b},
            "vs_w30a_3a": rep_k["vs_w30a_3a"],
            "vs_w30a_3b_regime_blind": rep_k["vs_w30a_3b_regime_blind"],
        }
        d3a = rep_k["vs_w30a_3a"]["overall_dev_2_3"]["r25"]
        d3b = rep_k["vs_w30a_3b_regime_blind"]["overall_dev_2_3"]["r25"]
        dnp = rep_k["vs_w30a_3b_regime_blind"]["real_np_637"]["r25"]
        print(
            f"[TopK `{tag:6s}` | {avg_cands:6.1f} c/m | Kaggle 1200-mol={est_lp52_s_4core+est_xgb_s_4core:5.1f}s] "
            f"3A R@25 Δ={d3a['delta']:+.5f} [{d3a['ci_lo']:+.5f},{d3a['ci_hi']:+.5f}] (+{g3a}/-{l3a}) | "
            f"3B R@25 Δ={d3b['delta']:+.5f} [{d3b['ci_lo']:+.5f},{d3b['ci_hi']:+.5f}] (+{g3b}/-{l3b}) | "
            f"NP637 3B Δ={dnp['delta']:+.5f} [{dnp['ci_lo']:+.5f},{dnp['ci_hi']:+.5f}]",
            flush=True,
        )

    out = {
        "schema_version": "w32a_step3c_clean_lp_feasibility/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "xgb_ubjson_bytes": int(ubj_bytes),
        "xgb_ubjson_mib": round(ubj_bytes / (1024 * 1024), 3),
        "xgb_inf_ms_per_1k_4core": round(xgb_inf_ms_per_1k, 2),
        "lp52_measured_ms_per_smiles_4core": round(1000.0 * 702.7 / 4_212_076.0, 4),
        "topk_rerank_ablations": topk_results,
        "seconds": round(time.time() - t0, 1),
    }
    out_p = RES_DIR / "step3c_clean_lp_feasibility.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_p} (UBJSON={out['xgb_ubjson_mib']} MiB) in {out['seconds']}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
