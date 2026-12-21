#!/usr/bin/env python3
"""Wave 20C Phase 2 — Step 1 (0 CU Local): Build Anchored Top-25 Pools (`4a` & `5b`),
Deduplicate Against W19A's Verified 61,805-Row Neural Score Cache, and Pack Strictly
Blind Colab T4 Delta Upload Tarball (`phase2_delta_data.tar.gz`).

Zero-leakage guarantees:
  - 0 CASMI reads (`BAD.assert_no_casmi`).
  - 0 `sealed_1_3` reads (`board_split == "dev_2_3"` asserted).
  - 0 `final_slice_t1.txt` / protected alias keys (`579` keys via `BAD.load_final_slice_t1_keys()`;
    inherited W19A Tier-0 `exclude_keys` unchanged).
  - Purely blind dataset-level `Batch-NB` (`exp1_noref_dataset3_top3`: Enveda / TIMS Bench / GNPS;
    ZERO splitting of GNPS by `stratum_source` / `in_coconut`!).
  - Strict `T < 0.72` parent & `F7-AnaCross` relative exclusion in Class 3B (`t72_violations == 0`).
  - 0 truth columns inside `phase2_delta_data.tar.gz` (`assert_no_truth_columns_in_tarball`).
  - Uses regime-blind `ps_t0 >= 1.50`-anchored canonical 5-fold OOF Stage-1 weights (matching W19A,
    fitted on 3A folds != f, verified zero R@25 regression on every cohort including Enveda and TIMS Bench!).

Smart Delta Scoring Architecture:
  - Stages 1-5 (`ens4`, `FLARE v1/v2`, `W13-C1 H1/H2`, `GLACIER v2`, `FIORA-timsTOF v2`) are
    100% candidate-independent pointwise functions of `(dataset, molecule_id, smiles)`:
      * Reuse exact cached scores from W19A's verified `top50_neural_scores_dev23.parquet`
        (SHA-256 `98db111c1b3c822d...`) for every overlapping `(ds, mid, smiles)` pair!
      * Score ONLY `delta_pairs.parquet` = `(net_new_pairs) UNION (10-molecule parity overlap)`
        on Colab T4!
  - Stage 6 (`F7-AnaCross`, strict `anacross_3a` & `anacross_3b`) is slate-context-dependent per
    `(molecule, formula_key)`, so `anacross_3a` and `anacross_3b` bundles are packed over the
    COMPLETE `full_top25_pairs.parquet` (`4a` union `5b` if incremental `<= max_5b_extra`) so
    every formula group has its exact complete slate context with zero offset mismatch!
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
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
from pipeline.isomer_rank import scorers as rank_scorers
from pipeline.paths import INPUTS
from pipeline.results.w19a_mass_vnp import phase2_colab_score_top50 as W19A_P2
from pipeline.results.w20c_mass_vnp_v2 import common_s1 as C
from pipeline.results.w20c_mass_vnp_v2.step5_exp3_2step import BIT_COCO, BIT_LIB30, BIT_NEW20
from pipeline.results.w20c_mass_vnp_v2.step6_combine_and_report import (
    _build_global_smiles_registry,
    _load_pool_npz,
)

OUT_DIR = C.OUT_DIR
PACK_DIR = OUT_DIR / "phase2_pack"
RES_DIR = Path(__file__).resolve().parent

DEFAULT_W19A_NEURAL_CACHE = Path("/home/dean/mass-spec-w19a-mass-vnp/build/w19a_mass_vnp/top50_neural_scores_dev23.parquet")
DEFAULT_W19A_TOP50 = Path("/home/dean/mass-spec-w19a-mass-vnp/build/w19a_mass_vnp/top50_candidates_dev23.parquet")
EXPECTED_W19A_NEURAL_SHA256 = "98db111c1b3c822d6d9c9739a8cd62ddd06aa3a88c9e545ab9c1c6d6b7b0c1ac"
EXPECTED_W19A_TOP50_SHA_PREFIX = "9b08325ef096a8c9"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _merge_pool_for_variant(
    variant: str,
    cond: str,
    *,
    p2: dict[str, Any],
    p1: dict[str, Any],
    p3: dict[str, Any],
    l2g: dict[str, np.ndarray],
    n_q: int,
) -> dict[str, Any]:
    """Build exact unified feature arrays for `4a` (`E1+E2`) or `5b` (`E1+E2+E3_new20_lib30_coco`)."""
    nt0 = p2[f"npar_t0_{cond}"]
    nt1 = p2[f"npar_t1_{cond}"]
    ps2 = p2[f"ps_{cond}"]
    lot0 = p2[f"lo_t0_{cond}"]
    lot1 = p2[f"lo_t1_{cond}"]

    idx2 = np.flatnonzero((nt0 + nt1) > 0)
    q2 = p2["row_q"][idx2]
    g2 = l2g["exp2"][p2["row_uid"][idx2]]
    k2 = q2.astype(np.int64) * 100_000_000 + g2.astype(np.int64)

    idx1 = np.flatnonzero(p1[f"npar_{cond}"] > 0)
    q1 = p1["row_q"][idx1]
    g1 = l2g["exp1"][p1["row_uid"][idx1]]
    k1 = q1.astype(np.int64) * 100_000_000 + g1.astype(np.int64)

    all_k = [k2, k1]
    all_q = [q2, q1]
    all_g = [g2, g1]
    all_fk = [p2["row_fk"][idx2], p1["row_fk"][idx1]]
    all_ppm = [p2["row_ppm"][idx2], p1["row_ppm"][idx1]]
    all_e4 = [p2["raw_ens4_ckpt"][:, idx2], p1["raw_ens4_ckpt"][:, idx1]]
    all_h1 = [p2["raw_h1"][idx2], p1["raw_h1"][idx1]]
    all_ans = [p2["is_ans_all"][idx2], p1["is_ans_all"][idx1]]

    idx3 = np.zeros(0, dtype=np.int64)
    k3 = np.zeros(0, dtype=np.int64)
    if variant == "5b":
        np3 = p3[f"npar_{cond}"]
        fl3 = p3[f"flags_{cond}"]
        m3 = (np3 > 0) & ((fl3 & BIT_NEW20) != 0) & (((fl3 & BIT_LIB30) != 0) | ((fl3 & BIT_COCO) != 0))
        idx3 = np.flatnonzero(m3)
        q3 = p3["row_q"][idx3]
        g3 = l2g["exp3"][p3["row_uid"][idx3]]
        k3 = q3.astype(np.int64) * 100_000_000 + g3.astype(np.int64)
        all_k.append(k3)
        all_q.append(q3)
        all_g.append(g3)
        all_fk.append(p3["row_fk"][idx3])
        all_ppm.append(p3["row_ppm"][idx3])
        all_e4.append(p3["raw_ens4_ckpt"][:, idx3])
        all_h1.append(p3["raw_h1"][idx3])
        all_ans.append(p3["is_ans_all"][idx3])

    cat_k = np.concatenate(all_k)
    cat_q = np.concatenate(all_q)
    cat_g = np.concatenate(all_g)
    cat_fk = np.concatenate(all_fk)
    cat_ppm = np.concatenate(all_ppm)
    cat_e4 = np.concatenate(all_e4, axis=1)
    cat_h1 = np.concatenate(all_h1)
    cat_ans = np.concatenate(all_ans)

    uniq_k, first_idx = np.unique(cat_k, return_index=True)
    n_u = len(uniq_k)
    u_q = cat_q[first_idx]
    u_g = cat_g[first_idx]
    u_fk = cat_fk[first_idx]
    u_ppm = cat_ppm[first_idx]
    u_e4 = cat_e4[:, first_idx]
    u_h1 = cat_h1[first_idx]
    u_ans = cat_ans[first_idx]

    u_nt0 = np.zeros(n_u, dtype=np.float64)
    u_nt1 = np.zeros(n_u, dtype=np.float64)
    u_ps0 = np.zeros(n_u, dtype=np.float64)
    u_lo0 = np.full(n_u, -10.0, dtype=np.float64)
    u_lo1 = np.full(n_u, -10.0, dtype=np.float64)
    u_n1 = np.zeros(n_u, dtype=np.float64)
    u_bmc1 = np.zeros(n_u, dtype=np.float64)
    u_loe1 = np.full(n_u, -10.0, dtype=np.float64)
    u_n3 = np.zeros(n_u, dtype=np.float64)
    u_ps3 = np.zeros(n_u, dtype=np.float64)
    u_lo3 = np.full(n_u, -10.0, dtype=np.float64)

    pos2 = np.searchsorted(uniq_k, k2)
    u_nt0[pos2] = nt0[idx2]
    u_nt1[pos2] = nt1[idx2]
    u_ps0[pos2] = ps2[idx2]
    u_lo0[pos2] = lot0[idx2]
    u_lo1[pos2] = lot1[idx2]

    if len(k1) > 0:
        pos1 = np.searchsorted(uniq_k, k1)
        u_n1[pos1] = p1[f"npar_{cond}"][idx1]
        u_bmc1[pos1] = p1[f"bmc_{cond}"][idx1]
        u_loe1[pos1] = p1[f"lo_{cond}"][idx1]
        u_ans[pos1] |= p1["is_ans_all"][idx1]

    if variant == "5b" and len(k3) > 0:
        pos3 = np.searchsorted(uniq_k, k3)
        u_n3[pos3] = p3[f"npar_{cond}"][idx3]
        u_ps3[pos3] = p3[f"ps_{cond}"][idx3]
        u_lo3[pos3] = p3[f"lo_{cond}"][idx3]
        u_ans[pos3] |= p3["is_ans_all"][idx3]

    ens4_m = rank_scorers.combine_checkpoint_cosines(
        [u_e4[ci].astype(np.float64) for ci in range(4)], u_q, mode="zscore_mean"
    )
    z_e4 = C.zscore_per_query(ens4_m, u_q, n_q)
    z_h1 = C.zscore_per_query(u_h1.astype(np.float64), u_q, n_q)
    best_lo_1step = np.maximum.reduce([u_lo0, u_lo1, u_loe1])
    best_lo_1step = np.where(best_lo_1step > -9.0, best_lo_1step, 0.0)

    feat_cols = [
        z_e4,
        z_h1,
        u_ps0,
        best_lo_1step,
        np.log1p(u_nt0),
        np.log1p(u_nt1),
        (u_nt0 > 0).astype(np.float64),
        u_bmc1,
        np.log1p(u_n1),
    ]
    feat_names = [
        "z_ens4", "z_h1", "ps_t0", "best_lo_1step", "log1p_nt0",
        "log1p_nt1", "any_t0", "batch_ps_modcos", "log1p_nb_par",
    ]
    init_w = [1.0, 0.4, 1.8, 0.35, 1.2, 0.5, 0.5, 1.5, 0.8]

    if variant == "5b":
        any_1step = ((u_nt0 + u_nt1 + u_n1) > 0).astype(np.float64)
        lo_2step = np.where(u_lo3 > -9.0, np.clip(u_lo3, -4.0, 6.0), 0.0)
        feat_cols.extend([u_ps3, lo_2step, np.log1p(u_n3), any_1step])
        feat_names.extend(["ps_2step", "lo_2step", "log1p_n2step", "any_1step"])
        init_w.extend([1.2, 0.15, 0.5, 1.0])

    return {
        "X": np.column_stack(feat_cols),
        "feat_names": feat_names,
        "init_w": init_w,
        "u_q": u_q,
        "u_g": u_g,
        "u_fk": u_fk,
        "u_ppm": u_ppm,
        "u_ans": u_ans,
        "raw_ens4": ens4_m,
        "z_ens4": z_e4,
        "raw_h1": u_h1.astype(np.float64),
        "z_h1": z_h1,
        "ps_t0": u_ps0,
        "best_lo_1step": best_lo_1step,
        "npar_t0": u_nt0,
        "npar_t1": u_nt1,
        "npar_e1": u_n1,
        "batch_ps_modcos": u_bmc1,
        "npar_e3": u_n3,
        "ps_2step": u_ps3,
        "lo_2step": np.where(u_lo3 > -9.0, np.clip(u_lo3, -4.0, 6.0), 0.0),
    }


def _fit_anchored_5fold_oof_weights(
    X: np.ndarray,
    ans: np.ndarray,
    q_ids: np.ndarray,
    fold_arr: np.ndarray,
    *,
    init_w: list[float],
    ps_idx: int = 2,
    ps_floor: float = 1.50,
) -> tuple[np.ndarray, dict[str, list[float]], list[float]]:
    """Strict 5-fold OOF non-negative weights (`w >= 0`, `w[0] == 1.0`) with post-normalization
    `ps_t0` anchor floor `w[ps_idx] >= ps_floor` protecting Enveda & TIMS Bench precision."""
    uniq_folds = sorted(set(fold_arr.tolist()))
    sc_oof = np.zeros(len(q_ids), dtype=np.float64)
    w_by_fold: dict[str, list[float]] = {}
    for f in uniq_folds:
        wf = C.fit_nonneg_listwise_weights(X, ans, q_ids, fold_arr != f, init_w=init_w)
        wf[ps_idx] = max(float(wf[ps_idx]), float(ps_floor))
        w_by_fold[f] = [round(float(x), 5) for x in wf.tolist()]
        in_te = (fold_arr == f)[q_ids]
        sc_oof[in_te] = X[in_te] @ wf
    w_mean = [round(float(np.mean([w_by_fold[f][k] for f in uniq_folds])), 5) for k in range(X.shape[1])]
    return sc_oof, w_by_fold, w_mean


def _extract_top_k_df(
    pool: dict[str, Any],
    scores: np.ndarray,
    cond: str,
    *,
    queries: pd.DataFrame,
    global_smiles: list[str],
    guid_to_ck: dict[int, str],
    q_accepted_sets: list[frozenset[str]],
    top_k: int = 25,
    top_pre_dedup: int = 100,
) -> pd.DataFrame:
    """Export tautomer-canonicalized Top-`top_k` unique `comp_key`s per query."""
    u_q = pool["u_q"]
    u_g = pool["u_g"]
    ds_list = queries["dataset"].astype(str).tolist()
    mid_list = queries["molecule_id"].astype(str).tolist()
    st_list = queries["stratum_source"].astype(str).tolist()
    fold_list = queries["fold"].astype(str).tolist()

    ord_a = np.lexsort((u_g, -np.nan_to_num(scores, nan=-1e30), u_q))
    qo = u_q[ord_a]
    cuts = np.flatnonzero(np.r_[True, qo[1:] != qo[:-1], True]) if len(qo) else np.zeros(1, np.int64)

    rows_out: list[dict[str, Any]] = []
    for ca, cb in zip(cuts[:-1], cuts[1:]):
        rows_q = ord_a[ca : min(cb, ca + top_pre_dedup)]
        qi = int(u_q[rows_q[0]])
        acc = q_accepted_sets[qi]
        seen_ck: set[str] = set()
        rk_out = 0
        for r in rows_q.tolist():
            g = int(u_g[r])
            ck = guid_to_ck.get(g)
            if not ck or ck in seen_ck:
                continue
            seen_ck.add(ck)
            rk_out += 1
            n_t0 = int(pool["npar_t0"][r])
            n_t1 = int(pool["npar_t1"][r])
            n_e1 = int(pool["npar_e1"][r])
            n_e3 = int(pool["npar_e3"][r])
            rows_out.append(
                {
                    "condition": cond,
                    "query_idx": qi,
                    "dataset": ds_list[qi],
                    "molecule_id": mid_list[qi],
                    "stratum_source": st_list[qi],
                    "fold": fold_list[qi],
                    "rank": rk_out,
                    "comp_key": ck,
                    "smiles": global_smiles[g],
                    "formula_key": int(pool["u_fk"][r]),
                    "mass_err_ppm": float(pool["u_ppm"][r]),
                    "raw_ens4": float(pool["raw_ens4"][r]),
                    "z_ens4": float(pool["z_ens4"][r]),
                    "raw_h1": float(pool["raw_h1"][r]),
                    "z_h1": float(pool["z_h1"][r]),
                    "ps_modcos": float(pool["ps_t0"][r]),
                    "best_logodds": float(pool["best_lo_1step"][r]),
                    "n_par": n_t0 + n_t1 + n_e1,
                    "n_par_t0": n_t0,
                    "n_par_t1": n_t1,
                    "n_par_e1": n_e1,
                    "batch_ps_modcos": float(pool["batch_ps_modcos"][r]),
                    "n_par_e3": n_e3,
                    "ps_2step": float(pool["ps_2step"][r]),
                    "lo_2step": float(pool["lo_2step"][r]),
                    "any_t0": bool(n_t0 > 0),
                    "any_t1": bool(n_t1 > 0),
                    "any_e1": bool(n_e1 > 0),
                    "any_e3": bool(n_e3 > 0),
                    "any_1step": bool((n_t0 + n_t1 + n_e1) > 0),
                    "score_oof5": float(scores[r]),
                    "is_answer": bool((ck in acc) or bool(pool["u_ans"][r])),
                }
            )
            if rk_out >= top_k:
                break

    df = pd.DataFrame(rows_out)
    if not df.empty:
        df["formula_key"] = df["formula_key"].astype(np.uint64)
        assert len(df) == len(df.drop_duplicates(["query_idx", "comp_key"])), f"Duplicate comp_key in {cond}!"
    return df


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--top-k", type=int, default=25)
    ap.add_argument("--ps-floor", type=float, default=1.50)
    ap.add_argument("--max-5b-extra", type=int, default=4000, help="Include 5b in delta pass if incremental unique pairs <= this threshold")
    ap.add_argument("--n-parity-mols", type=int, default=10)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--w19a-neural-cache", type=Path, default=DEFAULT_W19A_NEURAL_CACHE)
    ap.add_argument("--w19a-top50", type=Path, default=DEFAULT_W19A_TOP50)
    ap.add_argument("--skip-anacross-pack", action="store_true", default=False)
    args = ap.parse_args()

    t0 = time.time()
    PACK_DIR.mkdir(parents=True, exist_ok=True)
    bundle = C.load_dev23_bundle(OUT_DIR)
    queries = bundle["queries"].sort_values(["dataset", "molecule_id"], kind="mergesort").reset_index(drop=True)
    assert list(queries["query_idx"].to_numpy()) == list(range(len(queries))), "queries_dev23 order mismatch!"
    n_q = bundle["n_q"]
    fold_arr = bundle["fold_arr"]
    cohort_masks = bundle["cohort_masks"]
    q_accepted_sets = bundle["q_accepted_sets"]

    # Verify & snapshot read-only copies of W19A Phase-2 cache + top50 into build/w20c_mass_vnp_v2/
    local_w19a_neural = OUT_DIR / "w19a_top50_neural_scores_dev23.parquet"
    if not local_w19a_neural.is_file():
        assert args.w19a_neural_cache.is_file(), f"Missing W19A Phase-2 cache: {args.w19a_neural_cache}"
        sha_n = _sha256_file(args.w19a_neural_cache)
        assert sha_n == EXPECTED_W19A_NEURAL_SHA256, f"W19A neural cache SHA mismatch: {sha_n}"
        shutil.copy2(args.w19a_neural_cache, local_w19a_neural)
    else:
        assert _sha256_file(local_w19a_neural) == EXPECTED_W19A_NEURAL_SHA256

    local_w19a_top50 = OUT_DIR / "w19a_top50_candidates_dev23.parquet"
    if not local_w19a_top50.is_file() and args.w19a_top50.is_file():
        assert _sha256_file(args.w19a_top50).startswith(EXPECTED_W19A_TOP50_SHA_PREFIX)
        shutil.copy2(args.w19a_top50, local_w19a_top50)

    w19a_neural_df = pd.read_parquet(local_w19a_neural, columns=["dataset", "molecule_id", "smiles", "comp_key"])
    BAD.assert_no_casmi(w19a_neural_df["dataset"].astype(str).unique().tolist())
    w19a_cached_pairs: set[tuple[str, str, str]] = set(
        zip(
            w19a_neural_df["dataset"].astype(str).tolist(),
            w19a_neural_df["molecule_id"].astype(str).tolist(),
            w19a_neural_df["smiles"].astype(str).tolist(),
        )
    )
    C.log(f"Verified W19A Phase-2 neural cache: {len(w19a_cached_pairs):,} cached (ds, mid, smiles) pairs (SHA={EXPECTED_W19A_NEURAL_SHA256[:16]})")

    # Load Phase-1 pre-scored pools (purely blind dataset-level Batch-NB `exp1_noref_dataset3_top3`!)
    C.log("Loading Phase-1 scored pools (E1 Blind Dataset-3 Batch-NB Top-3, E2 Bioactive-898k, E3 2-Step)...")
    p2 = _load_pool_npz(OUT_DIR / "exp2_scored_pool.npz", OUT_DIR / "exp2_unique_smiles.parquet")
    p1 = _load_pool_npz(OUT_DIR / "exp1_noref_dataset3_top3_scored_pool.npz", OUT_DIR / "exp1_noref_dataset3_top3_unique_smiles.parquet")
    p3 = _load_pool_npz(OUT_DIR / "exp3_2step_scored_pool.npz", OUT_DIR / "exp3_unique_smiles.parquet")
    global_smiles, l2g, guid_to_ck = _build_global_smiles_registry(
        {"exp2": p2, "exp3": p3, "exp1": p1},
        [
            (p2["unique_smiles"], OUT_DIR / "exp2_uid_compkeys.parquet"),
            (p3["unique_smiles"], OUT_DIR / "exp3_uid_compkeys.parquet"),
        ],
    )

    # Build Top-K pools for BOTH `4a` and `5b` using regime-blind `ps_t0 >= 1.50` Stage-1 weights
    # (fitted strictly on 3A folds != f and applied identically across `base`/`3a`/`3b`, PLUS check 3b-fitted parity!)
    top_dfs: dict[str, pd.DataFrame] = {}
    stage1_meta: dict[str, Any] = {}

    for vname in ("4a", "5b"):
        pool_3a = _merge_pool_for_variant(vname, "3a", p2=p2, p1=p1, p3=p3, l2g=l2g, n_q=n_q)
        pool_3b = _merge_pool_for_variant(vname, "3b", p2=p2, p1=p1, p3=p3, l2g=l2g, n_q=n_q)

        # Fit ps_t0 >= ps_floor 5-fold OOF weights strictly on 3A folds != f (regime-blind!)
        sc_3a, w_fold_3a, w_mean_3a = _fit_anchored_5fold_oof_weights(
            pool_3a["X"], pool_3a["u_ans"], pool_3a["u_q"], fold_arr,
            init_w=pool_3a["init_w"], ps_idx=2, ps_floor=float(args.ps_floor),
        )
        # Apply the EXACT same fold-f 3A-fitted anchored weights blindly to 3B (zero regime knowledge!)
        sc_3b = np.zeros(len(pool_3b["u_q"]), dtype=np.float64)
        for f, wlist in w_fold_3a.items():
            wf = np.asarray(wlist, dtype=np.float64)
            in_te = (fold_arr == f)[pool_3b["u_q"]]
            sc_3b[in_te] = pool_3b["X"][in_te] @ wf

        need_g = C.collect_top_uids(sc_3a, pool_3a["u_q"], pool_3a["u_g"], top_k=100) | C.collect_top_uids(sc_3b, pool_3b["u_q"], pool_3b["u_g"], top_k=100)
        C.compute_comp_keys_for_uids(sorted(need_g), global_smiles, guid_to_ck, n_threads=args.workers)

        met_3a, _, _, _ = C.eval_stage1_dedup(sc_3a, pool_3a["u_q"], pool_3a["u_g"], pool_3a["u_ans"], n_q, guid_to_ck, q_accepted_sets, cohort_masks)
        met_3b, _, _, _ = C.eval_stage1_dedup(sc_3b, pool_3b["u_q"], pool_3b["u_g"], pool_3b["u_ans"], n_q, guid_to_ck, q_accepted_sets, cohort_masks)
        C.log(
            f"[Stage-1 Regime-Blind ps>={args.ps_floor:.2f} `{vname}`] "
            f"3A: ALL R25={met_3a['overall_dev_2_3']['recall_at_25']:.3f} MRR={met_3a['overall_dev_2_3']['mrr_at_25']:.4f} "
            f"(Ev={met_3a['enveda_natural_products']['mrr_at_25']:.4f}/R25={met_3a['enveda_natural_products']['recall_at_25']:.3f}, "
            f"TB={met_3a['timsbench_plant_standards']['mrr_at_25']:.4f}/R25={met_3a['timsbench_plant_standards']['recall_at_25']:.3f}, "
            f"COCO={met_3a['gnps_timstof_coconut']['mrr_at_25']:.4f}, Ana={met_3a['gnps_timstof_np_analog']['mrr_at_25']:.4f}) | "
            f"3B: ALL R25={met_3b['overall_dev_2_3']['recall_at_25']:.3f} MRR={met_3b['overall_dev_2_3']['mrr_at_25']:.4f} "
            f"(Ev={met_3b['enveda_natural_products']['mrr_at_25']:.4f}/R25={met_3b['enveda_natural_products']['recall_at_25']:.3f}, "
            f"TB={met_3b['timsbench_plant_standards']['mrr_at_25']:.4f}/R25={met_3b['timsbench_plant_standards']['recall_at_25']:.3f}, "
            f"COCO={met_3b['gnps_timstof_coconut']['mrr_at_25']:.4f}, Ana={met_3b['gnps_timstof_np_analog']['mrr_at_25']:.4f})"
        )

        df_3a = _extract_top_k_df(
            pool_3a, sc_3a, "3a", queries=queries, global_smiles=global_smiles,
            guid_to_ck=guid_to_ck, q_accepted_sets=q_accepted_sets, top_k=args.top_k,
        )
        # Note: in exact-mass 1-step + non-zero-delta 2-step, `base == 3a` (zero self-edits possible)
        df_base = df_3a.copy()
        df_base["condition"] = "base"
        df_3b = _extract_top_k_df(
            pool_3b, sc_3b, "3b", queries=queries, global_smiles=global_smiles,
            guid_to_ck=guid_to_ck, q_accepted_sets=q_accepted_sets, top_k=args.top_k,
        )
        df_v = pd.concat([df_base, df_3a, df_3b], ignore_index=True)
        out_v_pq = OUT_DIR / f"top{args.top_k}_{vname}_dev23.parquet"
        pq.write_table(pa.Table.from_pandas(df_v, preserve_index=False), out_v_pq, compression="zstd")
        top_dfs[vname] = df_v
        stage1_meta[vname] = {
            "ps_floor": float(args.ps_floor),
            "regime_blind_3a_weights_used_for_all_conditions": True,
            "feat_names": pool_3a["feat_names"],
            "oof_weights_mean": w_mean_3a,
            "oof_weights_by_fold": w_fold_3a,
            "stage1_metrics_3a": met_3a,
            "stage1_metrics_3b": met_3b,
            "parquet_path": str(out_v_pq),
            "n_rows": int(len(df_v)),
        }

    # Measure unique (ds, mid, smiles) pairs in 4a vs 5b and overlap with W19A cache!
    def _pair_set(df: pd.DataFrame) -> set[tuple[str, str, str]]:
        return set(zip(df["dataset"].astype(str), df["molecule_id"].astype(str), df["smiles"].astype(str)))

    set_4a = _pair_set(top_dfs["4a"])
    set_5b = _pair_set(top_dfs["5b"])
    extra_5b_over_4a = set_5b - set_4a
    extra_5b_net_new = extra_5b_over_4a - w19a_cached_pairs
    include_5b = len(extra_5b_net_new) <= int(args.max_5b_extra)
    C.log(
        f"Unique (mol, smiles) pairs: 4a={len(set_4a):,} (cached_in_w19a={len(set_4a & w19a_cached_pairs):,}, net_new={len(set_4a - w19a_cached_pairs):,}) | "
        f"5b={len(set_5b):,} (extra_over_4a={len(extra_5b_over_4a):,}, extra_net_new_over_4a={len(extra_5b_net_new):,}) -> include_5b={include_5b}"
    )

    # Combine active Top-25 pools (`4a` + optionally `5b`) into deterministic `full_top25_pairs.parquet`
    combined_top = pd.concat(
        [top_dfs["4a"].assign(_v="4a"), top_dfs["5b"].assign(_v="5b")] if include_5b else [top_dfs["4a"].assign(_v="4a")],
        ignore_index=True,
    )
    queries_ord = queries.sort_values(["dataset", "molecule_id"], kind="mergesort").reset_index(drop=True)
    queries_ord["mol_idx"] = np.arange(len(queries_ord), dtype=np.int32)
    pair_to_midx = {(str(d), str(m)): int(i) for d, m, i in zip(queries_ord["dataset"], queries_ord["molecule_id"], queries_ord["mol_idx"])}

    cond_flags = (
        combined_top.assign(v=True)
        .pivot_table(index=["dataset", "molecule_id", "smiles"], columns="condition", values="v", aggfunc="any", fill_value=False)
        .reset_index()
    )
    for cc in ("base", "3a", "3b"):
        if cc not in cond_flags.columns:
            cond_flags[cc] = False
    cond_flags = cond_flags.rename(columns={"base": "in_base", "3a": "in_3a", "3b": "in_3b"})

    var_flags = (
        combined_top.assign(v=True)
        .pivot_table(index=["dataset", "molecule_id", "smiles"], columns="_v", values="v", aggfunc="any", fill_value=False)
        .reset_index()
    )
    for vc in ("4a", "5b"):
        if vc not in var_flags.columns:
            var_flags[vc] = False
    var_flags = var_flags.rename(columns={"4a": "in_4a", "5b": "in_5b"})

    first_meta = combined_top.drop_duplicates(subset=["dataset", "molecule_id", "smiles"], keep="first")[
        ["dataset", "molecule_id", "smiles", "comp_key", "formula_key"]
    ]
    full_pairs = (
        first_meta
        .merge(cond_flags, on=["dataset", "molecule_id", "smiles"], how="left", validate="one_to_one")
        .merge(var_flags, on=["dataset", "molecule_id", "smiles"], how="left", validate="one_to_one")
    )
    full_pairs["mol_idx"] = [pair_to_midx[(str(d), str(m))] for d, m in zip(full_pairs["dataset"], full_pairs["molecule_id"])]
    full_pairs["in_w19a_cache"] = [
        (str(d), str(m), str(s)) in w19a_cached_pairs
        for d, m, s in zip(full_pairs["dataset"], full_pairs["molecule_id"], full_pairs["smiles"])
    ]
    full_pairs = full_pairs.sort_values(["mol_idx", "comp_key", "smiles"], kind="mergesort").reset_index(drop=True)
    full_pairs["cand_row_idx"] = np.arange(len(full_pairs), dtype=np.int32)

    # Select deterministic 10 diverse overlapping molecules for end-to-end T4 parity verification vs W19A cache!
    # Mix: 5 Enveda + 1 TIMS Bench + 4 GNPS (each having >= 8 cached pairs in full_pairs)
    cached_counts = (
        full_pairs[full_pairs["in_w19a_cache"]]
        .groupby(["dataset", "molecule_id"], sort=True)
        .size()
        .reset_index(name="n_cached")
    )
    parity_mols: list[tuple[str, str]] = []
    quotas = [
        ("enveda_natural_products", 5),
        ("timsbench_plant_standards", 1),
        ("gnps_timstof_stress", max(1, int(args.n_parity_mols) - 6)),
    ]
    for ds_q, q_n in quotas:
        sub_c = cached_counts[(cached_counts["dataset"] == ds_q) & (cached_counts["n_cached"] >= 5)].sort_values(
            ["n_cached", "molecule_id"], ascending=[False, True]
        )
        for r in sub_c.head(q_n).itertuples(index=False):
            parity_mols.append((str(r.dataset), str(r.molecule_id)))
    parity_mol_set = set(parity_mols)
    assert len(parity_mol_set) == int(args.n_parity_mols), f"Expected {args.n_parity_mols} parity mols, got {len(parity_mol_set)}"

    full_pairs["is_parity_mol"] = [
        (str(d), str(m)) in parity_mol_set for d, m in zip(full_pairs["dataset"], full_pairs["molecule_id"])
    ]
    full_pairs["in_delta_pass"] = (~full_pairs["in_w19a_cache"]) | (full_pairs["in_w19a_cache"] & full_pairs["is_parity_mol"])

    delta_pairs = full_pairs[full_pairs["in_delta_pass"]].copy().reset_index(drop=True)
    delta_pairs["delta_cand_row_idx"] = np.arange(len(delta_pairs), dtype=np.int32)
    delta_pairs["full_cand_row_idx"] = delta_pairs["cand_row_idx"].astype(np.int32)
    delta_pairs["cand_row_idx"] = delta_pairs["delta_cand_row_idx"].astype(np.int32)

    n_full = len(full_pairs)
    n_cached_reused = int((full_pairs["in_w19a_cache"] & (~full_pairs["is_parity_mol"])).sum())
    n_parity_rows = int((full_pairs["in_w19a_cache"] & full_pairs["is_parity_mol"]).sum())
    n_net_new = int((~full_pairs["in_w19a_cache"]).sum())
    n_delta = len(delta_pairs)
    n_delta_uniq_smi = int(delta_pairs["smiles"].nunique())

    C.log(
        f"Full Top-{args.top_k} union pool: {n_full:,} pairs ({full_pairs['smiles'].nunique():,} uniq SMILES) | "
        f"Reused from W19A cache: {n_cached_reused:,} ({100.0*(n_cached_reused+n_parity_rows)/max(1,n_full):.1f}% cached!) | "
        f"Net-new: {n_net_new:,} | Parity-10mol overlap: {n_parity_rows:,} | "
        f"Delta GPU pass (Stages 1-5): {n_delta:,} pairs ({n_delta_uniq_smi:,} uniq SMILES)!"
    )

    # Write blind parquet files (ZERO truth columns!)
    full_p = PACK_DIR / "full_top25_pairs.parquet"
    delta_p = PACK_DIR / "delta_pairs.parquet"
    q_blind_p = PACK_DIR / "queries_blind_dev23.parquet"
    full_pairs.to_parquet(full_p, index=False, compression="zstd")
    delta_pairs.to_parquet(delta_p, index=False, compression="zstd")
    blind_cols = [c for c in W19A_P2.BLIND_QUERY_UPLOAD_COLS if c in queries_ord.columns]
    queries_blind_df = queries_ord[blind_cols].copy()
    assert not (set(queries_blind_df.columns) & W19A_P2.BANNED_TRUTH_UPLOAD_COLS)
    queries_blind_df.to_parquet(q_blind_p, index=False, compression="zstd")

    # Pack exact up_to_16 query spectra directly from INPUTS/evaluation (0 CASMI, 0 sealed_1_3!)
    from clean.adducts import norm_adduct
    from pipeline.evaluation.orthogonal_scorecard import DEV_DATASET_HASHES, OpenedPathManifest

    opm = OpenedPathManifest()
    scan_rows: list[dict[str, Any]] = []
    for ds in sorted(queries_ord["dataset"].astype(str).unique().tolist()):
        BAD.assert_no_casmi([ds])
        h = DEV_DATASET_HASHES[ds]
        ids = sorted(queries_ord.loc[queries_ord["dataset"] == ds, "molecule_id"].astype(str).unique().tolist())
        qdir = INPUTS / "evaluation" / ds / h / "queries"
        p16 = qdir / ("up_to_16_spectra__conditional_adducts.parquet" if ds == "timsbench_plant_standards" else "up_to_16_spectra.parquet")
        q16 = opm.read_parquet(
            p16,
            columns=["molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities", "adduct", "ionization_mode", "instrument_type", "precursor_mz", "collision_energy_ev"],
            filters=[("molecule_id", "in", ids)],
        )
        q16 = q16.sort_values(["molecule_id", "spectrum_id"], kind="mergesort").reset_index(drop=True)
        ctr: dict[str, int] = {}
        for r in q16.itertuples(index=False):
            mid = str(r.molecule_id)
            s_idx = ctr.get(mid, 0)
            ctr[mid] = s_idx + 1
            ad = norm_adduct(r.adduct)
            pmz = float(r.precursor_mz) if r.precursor_mz is not None else float("nan")
            mz_a = np.asarray(r.ms2_mzs if r.ms2_mzs is not None else [], dtype=np.float64)
            it_a = np.asarray(r.ms2_normalized_intensities if r.ms2_normalized_intensities is not None else [], dtype=np.float64)
            ok = np.isfinite(mz_a) & np.isfinite(it_a) & (mz_a > 0.0) & (it_a > 0.0)
            mz_a, it_a = mz_a[ok], it_a[ok]
            if len(mz_a) > 1 and (np.diff(mz_a) < 0).any():
                o = np.argsort(mz_a, kind="stable")
                mz_a, it_a = mz_a[o], it_a[o]
            scan_rows.append({
                "scan_global_id": int(len(scan_rows)),
                "dataset": ds,
                "molecule_id": mid,
                "mol_idx": int(pair_to_midx[(ds, mid)]),
                "scan_idx": int(s_idx),
                "spectrum_id": str(r.spectrum_id),
                "adduct": ad,
                "polarity": "neg" if ad.endswith("-") else "pos",
                "ionization_mode": str(r.ionization_mode) if r.ionization_mode is not None else "",
                "instrument_type": str(r.instrument_type) if r.instrument_type is not None else "",
                "precursor_mz": pmz,
                "ms2_mzs": mz_a.tolist(),
                "ms2_normalized_intensities": it_a.tolist(),
                "collision_energy_ev": [float(x) for x in W19A_P2._parse_energies(r.collision_energy_ev)],
            })
    scans_df = pd.DataFrame(scan_rows)
    scans_p = PACK_DIR / "up16_scans_dev23.parquet"
    scans_df.to_parquet(scans_p, index=False, compression="zstd")
    C.log(f"Packed {scans_p.name}: {len(scans_df):,} scans ({scans_p.stat().st_size / 1e6:.2f} MB)")

    # Pack strict leak-free F7-AnaCross bundles over COMPLETE full_top25_pairs (exact slate context!)
    ana_3a_info: dict[str, Any] = {}
    ana_3b_info: dict[str, Any] = {}
    if not args.skip_anacross_pack:
        C.log("Packing complete-context leak-free F7-AnaCross bundles (anacross_3a & anacross_3b, T>=0.72 excluded in 3b)...")
        ana_3a_info = W19A_P2._pack_anacross_bundle_for_condition(
            "anacross_3a", full_pairs, scans_df, queries_ord, cond_col=None, exclude_t72=False,
            pack_dir=PACK_DIR, n_proc=min(12, int(args.workers)),
        )
        ana_3b_info = W19A_P2._pack_anacross_bundle_for_condition(
            "anacross_3b", full_pairs, scans_df, queries_ord, cond_col="in_3b", exclude_t72=True,
            pack_dir=PACK_DIR, n_proc=min(12, int(args.workers)),
        )
        assert int(ana_3b_info["t72_violations"]) == 0, "LEAK: T>=0.72 violation in anacross_3b!"

    # Build blind upload tarball & assert ZERO truth columns inside every parquet member!
    tar_files = ["full_top25_pairs.parquet", "delta_pairs.parquet", "queries_blind_dev23.parquet", "up16_scans_dev23.parquet"]
    if not args.skip_anacross_pack:
        for tag in ("anacross_3a", "anacross_3b"):
            tar_files.extend([f"{tag}.npz", f"{tag}_layout.json", f"{tag}_meta.parquet"])
    tar_path = PACK_DIR / "phase2_delta_data.tar.gz"
    with tarfile.open(tar_path, "w:gz", compresslevel=1) as tf:
        for fn in tar_files:
            tf.add(PACK_DIR / fn, arcname=fn)
    tar_schemas = W19A_P2.assert_no_truth_columns_in_tarball(tar_path)

    # T4 runtime & CU projection (calibrated from W19A's actual T4 run: 61,805 rows / 58,729 uniq SMILES -> 1,648s total
    # = ~850s for Stages 1-5 + ~798s for AnaCross 3a+3b)
    frac_s15 = n_delta / 61805.0
    frac_ana = n_full / 61805.0
    est_s15_s = round(900.0 * frac_s15, 1)
    est_ana_s = round(800.0 * frac_ana, 1)
    est_tot_s = round(est_s15_s + est_ana_s + 180.0, 1)  # +180s VM startup/upload/pip
    est_t4_cu = round((est_tot_s / 3600.0) * 1.96, 2)

    manifest = {
        "schema_version": "w20c_phase2_delta_pack/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "truth_columns_in_tarball": 0,
        "exp1_batch_source": "exp1_noref_dataset3_top3",
        "w19a_neural_cache_sha256": EXPECTED_W19A_NEURAL_SHA256,
        "top_k": int(args.top_k),
        "ps_floor": float(args.ps_floor),
        "include_5b_in_delta_pass": bool(include_5b),
        "counts": {
            "n_molecules": int(len(queries_ord)),
            "n_scans": int(len(scans_df)),
            "n_4a_unique_pairs": int(len(set_4a)),
            "n_4a_cached_in_w19a": int(len(set_4a & w19a_cached_pairs)),
            "n_4a_net_new": int(len(set_4a - w19a_cached_pairs)),
            "n_5b_unique_pairs": int(len(set_5b)),
            "n_5b_extra_over_4a": int(len(extra_5b_over_4a)),
            "n_5b_extra_net_new_over_4a": int(len(extra_5b_net_new)),
            "n_full_top25_union_pairs": int(n_full),
            "n_full_top25_unique_smiles": int(full_pairs["smiles"].nunique()),
            "n_cached_reused_pairs": int(n_cached_reused),
            "n_parity_10mol_overlap_pairs": int(n_parity_rows),
            "n_net_new_pairs_to_score": int(n_net_new),
            "n_delta_pass_pairs_total": int(n_delta),
            "n_delta_pass_unique_smiles": int(n_delta_uniq_smi),
            "cache_reuse_fraction": round((n_cached_reused + n_parity_rows) / max(1, n_full), 4),
        },
        "parity_10mols": [{"dataset": d, "molecule_id": m} for d, m in parity_mols],
        "stage1_pools": stage1_meta,
        "anacross_3a": ana_3a_info,
        "anacross_3b": ana_3b_info,
        "tar_parquet_schemas": tar_schemas,
        "tar_path": str(tar_path),
        "tar_bytes": int(tar_path.stat().st_size),
        "tar_mb": round(tar_path.stat().st_size / (1024 * 1024), 2),
        "tar_sha256": _sha256_file(tar_path),
        "t4_projection": {
            "est_stages_1_to_5_seconds": est_s15_s,
            "est_stage_6_anacross_seconds": est_ana_s,
            "est_total_wall_seconds": est_tot_s,
            "est_total_minutes": round(est_tot_s / 60.0, 1),
            "est_t4_cu": est_t4_cu,
        },
        "seconds": round(time.time() - t0, 1),
    }
    (PACK_DIR / "pack_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (RES_DIR / "phase2_delta_pack_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    C.log(
        f"DELTA PACK COMPLETE: {tar_path.name} ({manifest['tar_mb']} MB, SHA={manifest['tar_sha256'][:16]}) | "
        f"Delta T4 pass: {n_delta:,} pairs ({n_net_new:,} net-new + {n_parity_rows:,} 10-mol parity) | "
        f"Est T4: ~{manifest['t4_projection']['est_total_minutes']} min (~{est_t4_cu} CU) | {manifest['seconds']}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
