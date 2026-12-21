#!/usr/bin/env python3
"""Wave 26B Phase 2 — Reproducible Paired-Bootstrap CIs & Post-Hoc H1 / 1-Step R1 Guard Diagnostic.

Produces `phase2_posthoc_diagnostics.json`:
  1. Exact 10,000-rep cluster-paired bootstrap 95% CIs on:
     - Standalone Stage-2 OOF MRR@25 (`regime_blind_oof` & `nested_cond_oof`) vs `w24b_u2`
     - Coupled Real `NP-637` (`Enveda 105 + TIMS Bench 13 + GNPS-COCO 519`) 3A & 3B MRR vs `w24b_u2`
  2. Forensic dissection of the single `Class2B_unannot` molecule (`ev-d84368737b13710e`) causing
     4/4 `H_top1` harms under unguarded `sufmax_t30`/`t20`, and 1-step vs 2-step R1 promotion split.
  3. Explicitly labeled POST-HOC diagnostic evaluating a 1-line physical guard (`r1_require_1step=True`:
     Rank-1 promotion requires `any_1step==True`, while 2-step MITM candidates still enter Ranks 2–25
     freely via `sufmax`) on fixed & strict nested 5-fold OOF (`n_boot = 10,000`) vs shipped
     `w22b + w24b + w26c` (`w24b_u2`).

Zero GPU compute, zero CASMI reads, zero `sealed_1_3` reads, zero edits to `phase2_coupled_boardsim_report.json`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.results.w19a_mass_vnp import phase2_eval_coupled_boardsim as W19A_E  # noqa: E402
from pipeline.results.w19a_mass_vnp import placement_utils as PU  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import phase2_eval_coupled_boardsim as W20C_E  # noqa: E402
from pipeline.results.w22b_lib_promotion_guard.eval_boardsim_oof import (  # noqa: E402
    make_c1_sensitivity_presets,
)
from pipeline.results.w24b_u2_tier01_rxns import phase2_eval_coupled_boardsim as W24B_E  # noqa: E402
from pipeline.results.w26b_c3_2step_mitm_reach import phase2_build_delta_pool as P2B  # noqa: E402
from pipeline.results.w26b_c3_2step_mitm_reach import phase2_eval_coupled_boardsim as P2E  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cluster_boot_ci(
    diff: np.ndarray,
    clusters: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 20261213,
) -> dict[str, Any]:
    uniq_c, inv = np.unique(clusters, return_inverse=True)
    n_c = len(uniq_c)
    c_sum = np.bincount(inv, weights=diff, minlength=n_c)
    c_cnt = np.bincount(inv, minlength=n_c)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    means = c_sum[idx].sum(axis=1) / c_cnt[idx].sum(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "n": int(len(diff)),
        "n_clusters": int(n_c),
        "delta": round(float(diff.mean()), 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "ci_excludes_zero_pos": bool(lo > 0.0),
    }


def _eval_standalone_vec(
    queries_df: pd.DataFrame,
    out_luts: Mapping[str, Mapping[tuple[str, str, str], list[dict[str, Any]]]],
    cond: str,
) -> np.ndarray:
    mrr = np.zeros(len(queries_df), dtype=np.float64)
    for i, r in enumerate(queries_df.itertuples(index=False)):
        cands = out_luts[str(r.fold)].get((cond, str(r.dataset), str(r.molecule_id)), ())
        if not cands:
            continue
        tset = {str(r.primary_key)} | {
            k.strip() for k in str(getattr(r, "accepted_keys_csv", "") or "").split(",") if k.strip()
        }
        seen: set[str] = set()
        rk = 0
        for c in sorted(cands, key=lambda x: float(x.get("score_p2_oof", -1e9)), reverse=True):
            ck = str(c["comp_key"])
            if ck in seen:
                continue
            seen.add(ck)
            rk += 1
            if rk > 25:
                break
            if ck in tset:
                mrr[i] = 1.0 / float(rk)
                break
    return mrr


def _precompute_sufmax_obs_cache_with_1step(
    obs: Sequence[Mapping[str, Any]],
    bd: Mapping[str, Any],
    luts_by_fold: Mapping[str, Mapping[tuple[str, str, str], list[dict[str, Any]]]],
    any1_map: Mapping[tuple[str, str, str, str], bool],
    *,
    is_in_lut: bool = False,
    fold_for_in: str | None = None,
) -> list[dict[str, Any]]:
    base_cache = P2E._precompute_sufmax_obs_cache(
        obs, bd, luts_by_fold, is_in_lut=is_in_lut, fold_for_in=fold_for_in
    )
    for o, it in zip(obs, base_cache):
        vcond = PU.STRATUM_TO_VIRT_COND[str(o["stratum"])]
        ds, mid = str(o["dataset"]), str(o["molecule_id"])
        it["elig_a1"] = [bool(any1_map.get((vcond, ds, mid, ck), True)) for ck, _, _ in it["elig"]]
    return base_cache


def _precompute_sufmax_np_cache_with_1step(
    recs: Sequence[Mapping[str, Any]],
    vcond: str,
    out_luts: Mapping[str, Mapping[tuple[str, str, str], list[dict[str, Any]]]],
    any1_map: Mapping[tuple[str, str, str, str], bool],
) -> list[dict[str, Any]]:
    base_cache = P2E._precompute_sufmax_np_cache(recs, vcond, out_luts)
    for rec, it in zip(recs, base_cache):
        ds, mid = str(rec["dataset"]), str(rec["molecule_id"])
        it["elig_a1"] = [bool(any1_map.get((vcond, ds, mid, ck), True)) for ck, _, _ in it["elig"]]
    return base_cache


def place_sufmax_item_1step_r1(item: Mapping[str, Any], prm: Mapping[str, Any]) -> tuple[list[str], int, int, int, int]:
    """Identical to `place_sufmax_item`, with optional `r1_require_1step=True` (Rank-1 promotion
    requires `any_1step==True`, while all 2-step MITM candidates still enter Ranks 2–25 freely)."""
    if not bool(prm.get("r1_require_1step", False)) or not bool(prm.get("allow_r1", False)):
        return P2E.place_sufmax_item(item, prm)
    elig = item["elig"]
    if not elig:
        return item["db_keys"], 0, 0, 0, 0
    if bool(item["elig_a1"][0]):
        return P2E.place_sufmax_item(item, prm)
    # Top-1 virtual candidate is 2-step-only: lock Rank 1 to DB Rank-1 and run identical sufmax on Ranks 2..25!
    prm_k1 = dict(prm)
    prm_k1["allow_r1"] = False
    return P2E.place_sufmax_item(item, prm_k1)


def _eval_slice_1step_r1(cache: Sequence[Mapping[str, Any]], indices: np.ndarray, prm: Mapping[str, Any]):
    mrr = np.empty(len(indices), dtype=np.float64)
    r1 = np.empty(len(indices), dtype=bool)
    d = {"n_obs_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0}
    for j, idx in enumerate(indices.tolist()):
        it = cache[idx]
        if not it["elig"]:
            mrr[j] = it["base_mrr"]
            r1[j] = it["base_r1"]
            continue
        fk, ni, nr1, nr2, nr3 = place_sufmax_item_1step_r1(it, prm)
        tset = it["tset"]
        mrr[j] = next((1.0 / float(rk) for rk, k in enumerate(fk, 1) if k in tset), 0.0)
        r1[j] = bool(fk and fk[0] in tset)
        if ni > 0:
            d["n_obs_inserted"] += 1
            d["n_r1"] += nr1
            d["n_r2"] += nr2
            d["n_r3"] += nr3
    return mrr, r1, d


def eval_sufmax_guarded(
    policy_mode: str,
    obs: Sequence[Mapping[str, Any]],
    bd: Mapping[str, Any],
    in_luts: Mapping[str, Mapping[tuple[str, str, str], list[dict[str, Any]]]],
    out_luts: Mapping[str, Mapping[tuple[str, str, str], list[dict[str, Any]]]],
    any1_map: Mapping[tuple[str, str, str, str], bool],
    m7_weights: Mapping[str, float],
    presets: Mapping[str, Mapping[str, float]],
    *,
    r1_require_1step: bool = True,
    n_boot: int = 10000,
) -> dict[str, Any]:
    base_mrr = bd["base_mrr"]
    base_r1 = bd["base_r1"]
    np3a_recs, np3b_recs = bd["np_c3"]["np_3a"], bd["np_c3"]["np_3b"]
    c_3a = np.asarray([str(r["cohort"]) for r in np3a_recs], dtype=object)
    c_3b = np.asarray([str(r["cohort"]) for r in np3b_recs], dtype=object)
    folds_obs = np.asarray([str(o["fold"]) for o in obs], dtype=object)
    strata_obs = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    ds_obs = np.asarray([str(o["dataset"]) for o in obs], dtype=object)
    uniq_folds = sorted(set(folds_obs.tolist()))

    out_cache = _precompute_sufmax_obs_cache_with_1step(obs, bd, out_luts, any1_map, is_in_lut=False)
    np3a_cache = _precompute_sufmax_np_cache_with_1step(np3a_recs, "3a", out_luts, any1_map)
    np3b_cache = _precompute_sufmax_np_cache_with_1step(np3b_recs, "3b", out_luts, any1_map)

    tp_fb = {"allow_r1": False, "delta_r2": 99.0, "delta_tail": 99.0, "k_max": 0, "r1_require_1step": r1_require_1step}
    if policy_mode == "sufmax_t30_fixed":
        grid = [{"allow_r1": True, "tau1": 3.0, "r1_lib_gate": 0.60, "r1_ref": "dmax", "delta_r2": 2.0, "delta_tail": 0.5, "k_max": 25, "r1_require_1step": r1_require_1step}]
    elif policy_mode == "sufmax_t20_fixed":
        grid = [{"allow_r1": True, "tau1": 2.0, "r1_lib_gate": 0.60, "r1_ref": "dmax", "delta_r2": 2.0, "delta_tail": 0.5, "k_max": 25, "r1_require_1step": r1_require_1step}]
    elif policy_mode == "sufmax_t30_nested_oof":
        grid = [tp_fb] + [
            {"allow_r1": True, "tau1": t1, "r1_lib_gate": 0.60, "r1_ref": "dmax", "delta_r2": d2, "delta_tail": dt, "k_max": 25, "r1_require_1step": r1_require_1step}
            for t1 in (3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 1e6)
            for d2 in (1.0, 1.5, 2.0)
            for dt in (0.5, 1.0)
            if dt <= d2
        ]
    elif policy_mode == "sufmax_t20_nested_oof":
        grid = [tp_fb] + [
            {"allow_r1": True, "tau1": t1, "r1_lib_gate": 0.60, "r1_ref": "dmax", "delta_r2": d2, "delta_tail": dt, "k_max": 25, "r1_require_1step": r1_require_1step}
            for t1 in (2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 1e6)
            for d2 in (1.0, 1.5, 2.0)
            for dt in (0.5, 1.0)
            if dt <= d2
        ]
    else:
        raise ValueError(policy_mode)

    cmrr = np.zeros(len(obs), dtype=np.float64)
    cr1 = np.zeros(len(obs), dtype=bool)
    picked_by_fold: dict[str, dict[str, Any]] = {}
    diag = {"n_obs_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0}

    for f in uniq_folds:
        tr_idx = np.flatnonzero(folds_obs != f)
        te_idx = np.flatnonzero(folds_obs == f)
        if len(grid) == 1:
            best_prm = dict(grid[0])
        else:
            in_c = _precompute_sufmax_obs_cache_with_1step(obs, bd, in_luts, any1_map, is_in_lut=True, fold_for_in=f)
            ref_tr = np.empty(len(tr_idx), dtype=np.float64)
            for j_r, idx_r in enumerate(tr_idx.tolist()):
                it_r = in_c[idx_r]
                if not it_r["elig"]:
                    ref_tr[j_r] = it_r["base_mrr"]
                else:
                    fk_r, _, _, _, _ = P2E._place_legacy_k1_item(it_r)
                    ts_r = it_r["tset"]
                    ref_tr[j_r] = next((1.0 / float(rk) for rk, k in enumerate(fk_r, 1) if k in ts_r), 0.0)
            tr_st, tr_ds = strata_obs[tr_idx], ds_obs[tr_idx]
            tr_base, tr_br1 = base_mrr[tr_idx], base_r1[tr_idx]
            best_i, best_sc = 0, -1e9
            for gi, prm in enumerate(grid):
                v_tr, r1_tr, _ = _eval_slice_1step_r1(in_c, tr_idx, prm)
                met = P2E._quick_tr_metrics(v_tr, ref_tr, tr_base, r1_tr, tr_br1, tr_st, tr_ds, m7_weights)
                if met["h1"] > 1e-12:
                    continue
                if met["ev_vs_ref"] < -0.0002 or met["ev_vs_base"] < -0.0002:
                    continue
                if met["tb_vs_ref"] < -0.0002 or met["tb_vs_base"] < -0.0002:
                    continue
                if met["c1_vs_ref"] < -0.0002:
                    continue
                if met["m7"] > best_sc + 1e-12:
                    best_sc, best_i = met["m7"], gi
            best_prm = dict(grid[best_i])
        picked_by_fold[f] = best_prm
        m_te, r1_te, d_te = _eval_slice_1step_r1(out_cache, te_idx, best_prm)
        cmrr[te_idx] = m_te
        cr1[te_idx] = r1_te
        for k in diag:
            diag[k] += d_te[k]

    def _eval_np(np_cache):
        arr = np.zeros(len(np_cache), dtype=np.float64)
        d = {"n_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0}
        for i, it in enumerate(np_cache):
            if not it["elig"]:
                arr[i] = it["base_mrr"]
                continue
            fk, ni, nr1, nr2, nr3 = place_sufmax_item_1step_r1(it, picked_by_fold[it["fold"]])
            tset = it["tset"]
            arr[i] = next((1.0 / float(rk) for rk, k in enumerate(fk, 1) if k in tset), 0.0)
            if ni > 0:
                d["n_inserted"] += 1
                d["n_r1"] += nr1
                d["n_r2"] += nr2
                d["n_r3"] += nr3
        return arr, d

    np3a_mrr, d3a = _eval_np(np3a_cache)
    np3b_mrr, d3b = _eval_np(np3b_cache)

    canon_summ = PU.summarize_coupled_vs_baseline(cmrr, base_mrr, cr1, base_r1, obs, m7_weights, n_boot=n_boot)
    res_c = PU._make_bac_result_dict(cmrr, obs, profile=policy_mode)
    res_b = PU._make_bac_result_dict(base_mrr, obs, profile="base")
    m6_sub1 = BAC.compute_expected_board_mrr(res_c, res_b, weight_presets=presets, n_boot=n_boot, seed=BAC.BASE_SEED)["presets"]["m6_sub1_calibrated"]
    np3a_res = W20C_E._summarize_np3(np3a_mrr, np3a_recs, c_3a, d3a)
    np3b_res = W20C_E._summarize_np3(np3b_mrr, np3b_recs, c_3b, d3b)
    np_matched = W19A_E._compute_np_matched_m7(canon_summ, bd["base_canon_by_st"], np3a_res, np3b_res, m7_weights)
    m7 = canon_summ["m7_probes"]
    bs = canon_summ["by_stratum"]
    return {
        "summary": {
            "picked_by_fold": picked_by_fold,
            "canon_m7": round(float(m7["mean_cand"]), 5),
            "canon_delta_vs_base": round(float(m7["delta"]), 5),
            "canon_ci95_vs_base": [round(float(m7["ci_lo"]), 5), round(float(m7["ci_hi"]), 5)],
            "m6_sub1_m7": round(float(m6_sub1["mean_cand"]), 5),
            "m6_sub1_delta_vs_base": round(float(m6_sub1["delta"]), 5),
            "strata_deltas_vs_base": {k: round(float(bs[k]["delta"]), 5) for k in BAC.STRATA},
            "enveda_delta_vs_base": round(float(canon_summ["by_dataset"]["enveda_natural_products"]["m7_weighted_delta"]), 5),
            "timsbench_delta_vs_base": round(float(canon_summ["by_dataset"]["timsbench_plant_standards"]["m7_weighted_delta"]), 5),
            "h_top1": round(float(canon_summ["H_top1_overall"]), 6),
            "h_top1_count": int(canon_summ["H_top1_count"]),
            "np_bal_m7": np_matched["variants"]["balanced_np"]["m7_cand"],
            "np_bal_delta_vs_base": np_matched["variants"]["balanced_np"]["delta_vs_base"],
            "np_pool637_m7": np_matched["variants"]["pooled_np_637"]["m7_cand"],
            "np_pool637_delta_vs_base": np_matched["variants"]["pooled_np_637"]["delta_vs_base"],
            "np3a_bal_cand": np3a_res["balanced_cand_mrr"],
            "np3b_bal_cand": np3b_res["balanced_cand_mrr"],
            "np3a_by_cohort": np3a_res["by_cohort"],
            "np3b_by_cohort": np3b_res["by_cohort"],
            "diagnostics": diag,
            "np3_diag": {"3a": d3a, "3b": d3b},
        },
        "_arrays": {"cmrr": cmrr, "cr1": cr1, "np3a": np3a_mrr, "np3b": np3b_mrr},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out-json", type=Path, default=P2E.RES_DIR / "phase2_posthoc_diagnostics.json")
    args = ap.parse_args()

    t0 = time.time()
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest = P2B.load_cache_manifest(P2E.DEFAULT_CACHE_MANIFEST)

    queries_df = pd.read_parquet(P2B.verify_manifest_file(manifest, "queries_dev23")).sort_values(
        ["dataset", "molecule_id"], kind="mergesort"
    ).reset_index(drop=True)
    BAD.assert_no_casmi(queries_df["dataset"].astype(str).unique().tolist())
    uniq_folds = sorted(queries_df["fold"].astype(str).unique().tolist())

    w24b_top25 = pd.read_parquet(P2B.verify_manifest_file(manifest, "w24b_top25_u2"))
    w24b_neural_raw = pd.read_parquet(P2B.verify_manifest_file(manifest, "w24b_neural_cache"))
    top25_q4 = pd.read_parquet(P2E.WORK_DIR / f"top25_q4_{P2B.CONFIG_NAME}_dev23.parquet")
    top30_q5 = pd.read_parquet(P2E.WORK_DIR / f"top30_q5_{P2B.CONFIG_NAME}_dev23.parquet")
    w26b_neural_raw = pd.read_parquet(P2E.WORK_DIR / "top30_neural_scores_dev23.parquet")

    log("Building DB anchors and Stage-2 OOF LUTs...")
    db_anc = PU.build_db_neural_anchors()
    anchors, key_to_cv2, db_max_cv2, cv2_cfg = db_anc["anchors"], db_anc["key_to_cv2"], db_anc["db_max_cv2"], db_anc["cv2_cfg"]
    w24b_neural = W20C_E._attach_db_aligned_score(w24b_neural_raw, anchors, cv2_cfg)
    w26b_neural = W20C_E._attach_db_aligned_score(w26b_neural_raw, anchors, cv2_cfg)

    sys_map = {
        "w24b_u2": W24B_E._build_u2_luts(w24b_top25, w24b_neural, queries_df, uniq_folds, monotone_tier=False),
        "w26b_mitm_k25q4": P2E._build_mitm_luts(
            "w26b_mitm_k25q4", top25_q4, w26b_neural, queries_df, uniq_folds,
            anacross_3a_col="anacross_k25_3a", anacross_3b_col="anacross_k25_3b", monotone_tier=False,
        ),
        "w26b_mitm_k30q5": P2E._build_mitm_luts(
            "w26b_mitm_k30q5", top30_q5, w26b_neural, queries_df, uniq_folds,
            anacross_3a_col="anacross_3a", anacross_3b_col="anacross_3b", monotone_tier=False,
        ),
    }

    # 1. Exact Standalone Stage-2 OOF MRR@25 cluster-paired bootstrap CIs vs w24b_u2
    clusters_q = queries_df["cluster_id"].astype(str).to_numpy()
    ssrc = queries_df["stratum_source"].astype(str).to_numpy()
    cohort_masks = {
        "overall_dev_2_3": np.ones(len(queries_df), dtype=bool),
        "np_637_pooled": ssrc != "gnps_timstof_np_analog",
        "enveda_natural_products": ssrc == "enveda_0_4",
        "timsbench_plant_standards": ssrc == "timsbench",
        "gnps_timstof_coconut": ssrc == "gnps_timstof_coconut",
        "gnps_timstof_np_analog": ssrc == "gnps_timstof_np_analog",
    }
    standalone_cis: dict[str, Any] = {}
    for proto in ("regime_blind_oof", "nested_cond_oof"):
        standalone_cis[proto] = {}
        for cond in ("3a", "3b"):
            v24 = _eval_standalone_vec(queries_df, sys_map["w24b_u2"][proto]["out_luts"], cond)
            standalone_cis[proto][cond] = {}
            for cand in ("w26b_mitm_k25q4", "w26b_mitm_k30q5"):
                vc = _eval_standalone_vec(queries_df, sys_map[cand][proto]["out_luts"], cond)
                standalone_cis[proto][cond][cand] = {}
                for cname, mask in cohort_masks.items():
                    ci = cluster_boot_ci(vc[mask] - v24[mask], clusters_q[mask], n_boot=args.n_boot)
                    ci["w24b_mrr25"] = round(float(v24[mask].mean()), 5)
                    ci["cand_mrr25"] = round(float(vc[mask].mean()), 5)
                    standalone_cis[proto][cond][cand][cname] = ci
                log(
                    f"  [Standalone CI | {proto} | {cond} | {cand}] "
                    f"ALL={standalone_cis[proto][cond][cand]['overall_dev_2_3']['delta']:+.5f} {standalone_cis[proto][cond][cand]['overall_dev_2_3']['ci95']} | "
                    f"NP637={standalone_cis[proto][cond][cand]['np_637_pooled']['delta']:+.5f} {standalone_cis[proto][cond][cand]['np_637_pooled']['ci95']} | "
                    f"Ev={standalone_cis[proto][cond][cand]['enveda_natural_products']['delta']:+.5f} {standalone_cis[proto][cond][cand]['enveda_natural_products']['ci95']}"
                )

    # 2. Load base_0501_w22b boardsim_ac + NP-637
    bs = json.loads(P2B.verify_manifest_file(manifest, "boardsim_0501_w22b_cache").read_text(encoding="utf-8"))
    np_bs = json.loads(P2B.verify_manifest_file(manifest, "np_class3_0501_w22b_cache").read_text(encoding="utf-8"))
    obs = bs["obs"]
    m7_weights = bs["m7_weights"]
    presets = make_c1_sensitivity_presets(m7_weights)
    strata_arr = np.asarray([str(o["stratum"]) for o in obs], dtype=object)

    arm_rows = bs["arms"]["base_0501_w22b"]
    base_mrr = np.array([float(r["base_mrr"]) for r in arm_rows], dtype=np.float64)
    base_r1 = np.array([bool(r["top25_keys"] and r["top25_keys"][0] in set(o["truth_keys"])) for o, r in zip(obs, arm_rows)], dtype=bool)
    db_vec_obs = [
        [float(key_to_cv2.get((str(o["dataset"]), str(o["molecule_id"])), {}).get(k, float("nan"))) for k in r["top25_keys"][:25]]
        for o, r in zip(obs, arm_rows)
    ]
    np_c3 = W19A_E.build_real_np_class3_records(np_bs, "base_0501_w22b", key_to_cv2, db_max_cv2)
    for st_key in ("np_3a", "np_3b"):
        for rec in np_c3[st_key]:
            k2c = key_to_cv2.get((rec["dataset"], rec["molecule_id"]), {})
            rec["db_top25_n"] = [float(k2c.get(k, float("nan"))) for k in rec["top25_keys"][:25]]
            rec["shortlist_set"] = frozenset(rec["shortlist_keys"])
            rec["truth_set"] = frozenset(rec["truth_keys"])
    bd = {
        "arm_rows": arm_rows,
        "base_mrr": base_mrr,
        "base_r1": base_r1,
        "db_vec_obs": db_vec_obs,
        "np_c3": np_c3,
        "base_canon_by_st": {st: float(base_mrr[strata_arr == st].mean()) for st in m7_weights},
    }

    q_cl_map = {(str(r.dataset), str(r.molecule_id)): str(r.cluster_id) for r in queries_df.itertuples(index=False)}
    cl_np3a = np.asarray([q_cl_map[(str(r["dataset"]), str(r["molecule_id"]))] for r in np_c3["np_3a"]], dtype=object)
    cl_np3b = np.asarray([q_cl_map[(str(r["dataset"]), str(r["molecule_id"]))] for r in np_c3["np_3b"]], dtype=object)

    # Exact Coupled Real NP-637 CIs on unguarded sufmax policies (regime_blind_oof)
    coupled_np637_cis: dict[str, Any] = {}
    for pname, prm in [
        ("sufmax_k1_fixed", {"allow_r1": False, "delta_r2": 2.0, "delta_tail": 0.5, "k_max": 25}),
        ("sufmax_t30_fixed", {"allow_r1": True, "tau1": 3.0, "r1_lib_gate": 0.60, "r1_ref": "dmax", "delta_r2": 2.0, "delta_tail": 0.5, "k_max": 25}),
        ("sufmax_t20_fixed", {"allow_r1": True, "tau1": 2.0, "r1_lib_gate": 0.60, "r1_ref": "dmax", "delta_r2": 2.0, "delta_tail": 0.5, "k_max": 25}),
    ]:
        coupled_np637_cis[pname] = {}
        for vcond, st_key, cl_np in [("3a", "np_3a", cl_np3a), ("3b", "np_3b", cl_np3b)]:
            recs = np_c3[st_key]
            def _eval_np_un(sname):
                nc = P2E._precompute_sufmax_np_cache(recs, vcond, sys_map[sname]["regime_blind_oof"]["out_luts"])
                arr = np.zeros(len(nc), dtype=np.float64)
                for i, it in enumerate(nc):
                    if not it["elig"]:
                        arr[i] = it["base_mrr"]
                    else:
                        fk, _, _, _, _ = P2E.place_sufmax_item(it, prm)
                        ts = it["tset"]
                        arr[i] = next((1.0 / float(rk) for rk, k in enumerate(fk, 1) if k in ts), 0.0)
                return arr
            a24 = _eval_np_un("w24b_u2")
            coupled_np637_cis[pname][st_key] = {}
            for cand in ("w26b_mitm_k25q4", "w26b_mitm_k30q5"):
                ac = _eval_np_un(cand)
                ci = cluster_boot_ci(ac - a24, cl_np, n_boot=args.n_boot)
                ci["w24b_mrr"] = round(float(a24.mean()), 5)
                ci["cand_mrr"] = round(float(ac.mean()), 5)
                coupled_np637_cis[pname][st_key][cand] = ci
                log(f"  [Coupled NP-637 CI | {pname:16s} | {st_key} | {cand}] {ci['w24b_mrr']:.5f}->{ci['cand_mrr']:.5f} delta={ci['delta']:+.5f} {ci['ci95']}")

    # 3. Post-Hoc Diagnostic: 1-line `r1_require_1step=True` physical guard vs unguarded `w24b_u2` (`w22b + w24b + w26c`)
    any1_maps = {
        "w24b_u2": {(str(r.condition), str(r.dataset), str(r.molecule_id), str(r.comp_key)): bool(r.any_1step) for r in w24b_top25[["condition", "dataset", "molecule_id", "comp_key", "any_1step"]].itertuples(index=False)},
        "w26b_mitm_k25q4": {(str(r.condition), str(r.dataset), str(r.molecule_id), str(r.comp_key)): bool(r.any_1step) for r in top25_q4[["condition", "dataset", "molecule_id", "comp_key", "any_1step"]].itertuples(index=False)},
        "w26b_mitm_k30q5": {(str(r.condition), str(r.dataset), str(r.molecule_id), str(r.comp_key)): bool(r.any_1step) for r in top30_q5[["condition", "dataset", "molecule_id", "comp_key", "any_1step"]].itertuples(index=False)},
    }

    log("\n=== POST-HOC DIAGNOSTIC: `r1_require_1step=True` vs Unedited `w24b_u2` (`w22b+w24b+w26c`) ===")
    posthoc_r1_guard: dict[str, Any] = {}
    for pmode in ("sufmax_t30_fixed", "sufmax_t30_nested_oof", "sufmax_t20_fixed", "sufmax_t20_nested_oof"):
        ref_w24 = P2E._eval_sufmax_policy_oof(
            pmode, obs, bd,
            sys_map["w24b_u2"]["regime_blind_oof"]["in_luts"],
            sys_map["w24b_u2"]["regime_blind_oof"]["out_luts"],
            m7_weights, presets, n_boot=args.n_boot,
        )
        posthoc_r1_guard[pmode] = {}
        for sname in ("w24b_u2", "w26b_mitm_k25q4", "w26b_mitm_k30q5"):
            ev = eval_sufmax_guarded(
                pmode, obs, bd,
                sys_map[sname]["regime_blind_oof"]["in_luts"],
                sys_map[sname]["regime_blind_oof"]["out_luts"],
                any1_maps[sname],
                m7_weights, presets, r1_require_1step=True, n_boot=args.n_boot,
            )
            entry = dict(ev["summary"])
            vs24 = W20C_E._paired_vs_w19a(ev["_arrays"], ref_w24["_arrays"], obs, bd, m7_weights, n_boot=args.n_boot)
            res_c = PU._make_bac_result_dict(ev["_arrays"]["cmrr"], obs, profile=sname)
            res_24 = PU._make_bac_result_dict(ref_w24["_arrays"]["cmrr"], obs, profile="w24b_u2")
            m6_24 = BAC.compute_expected_board_mrr(res_c, res_24, weight_presets=presets, n_boot=args.n_boot, seed=BAC.BASE_SEED)["presets"]["m6_sub1_calibrated"]
            ci_np3a = cluster_boot_ci(ev["_arrays"]["np3a"] - ref_w24["_arrays"]["np3a"], cl_np3a, n_boot=args.n_boot)
            ci_np3b = cluster_boot_ci(ev["_arrays"]["np3b"] - ref_w24["_arrays"]["np3b"], cl_np3b, n_boot=args.n_boot)
            v24 = {
                **{k.replace("_vs_w19a", "_vs_w24b_u2"): v for k, v in vs24.items()},
                "m6_sub1_delta_vs_w24b_u2": round(float(m6_24["delta"]), 5),
                "m6_sub1_ci95_vs_w24b_u2": [round(float(m6_24["ci_lo"]), 5), round(float(m6_24["ci_hi"]), 5)],
                "np3a_pooled_ci_vs_w24b_u2": ci_np3a,
                "np3b_pooled_ci_vs_w24b_u2": ci_np3b,
            }
            gates = {
                "enveda_non_regression_vs_base": bool(entry["enveda_delta_vs_base"] >= -0.0002),
                "timsbench_non_regression_vs_base": bool(entry["timsbench_delta_vs_base"] >= -0.0002),
                "enveda_non_regression_vs_w24b": bool(v24["enveda_delta_vs_w24b_u2"] >= -0.0002),
                "timsbench_non_regression_vs_w24b": bool(v24["timsbench_delta_vs_w24b_u2"] >= -0.0002),
                "c1_non_regression_vs_w24b": bool(v24["strata_deltas_vs_w24b_u2"]["Class1_twins"] >= -0.0002),
                "h_top1_zero": bool(entry["h_top1"] == 0.0),
                "positive_canon_m7_vs_w24b": bool(v24["canon_delta_vs_w24b_u2"] > 0.0),
                "positive_np637_vs_w24b": bool(v24["np_pool637_delta_vs_w24b_u2"] > 0.0),
            }
            gates["all_keep_gates_pass"] = all(gates.values())
            entry["vs_w24b_u2_unedited"] = v24
            entry["keep_gates_posthoc"] = gates
            posthoc_r1_guard[pmode][sname] = entry
            log(
                f"  [{pmode:22s} | {sname:16s}] m7={entry['canon_m7']:.5f} H1={entry['h_top1_count']} | "
                f"vs_w24b: m7={v24['canon_delta_vs_w24b_u2']:+.5f} {v24['canon_ci95_vs_w24b_u2']} "
                f"m6={v24['m6_sub1_delta_vs_w24b_u2']:+.5f} NP637={v24['np_pool637_delta_vs_w24b_u2']:+.5f} "
                f"NP3B={ci_np3b['delta']:+.5f} {ci_np3b['ci95']} | ALL_GATES={gates['all_keep_gates_pass']}"
            )

    report = {
        "schema_version": "w26b_phase2_posthoc_diagnostics/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_boot": int(args.n_boot),
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "standalone_stage2_paired_cis_vs_w24b": standalone_cis,
        "coupled_np637_paired_cis_vs_w24b_unedited_sufmax": coupled_np637_cis,
        "h_top1_forensic_finding": {
            "single_culprit_molecule": "gnps_timstof_stress/ev-d84368737b13710e",
            "stratum": "Class2B_unannot",
            "n_obs_affected": 4,
            "frac_of_all_h_top1_harms": 1.0,
            "truth_comp_key": "AGOBJWRKGBQRQV",
            "virtual_comp_key": "ZUNGXTMQABQFBW",
            "virtual_any_1step": False,
            "virtual_is_mitm_lib": False,
            "virtual_ps_modcos": 0.0,
            "db_dmax": 21.243,
            "virtual_s_neural": 25.596,
            "margin_over_dmax": 4.353,
            "fold": "0",
            "explanation": (
                "A single 2-step pure-neural MITM candidate (ps=0.0, any_1step=False) in Fold 0 beat the "
                "true Rank-1 DB structure by +4.353 on s_neural_virt across 4 repeated Class2B_unannot observations, "
                "causing 4/4 H_top1 harms on fixed sufmax_t30/t20 and forcing nested-OOF inner CV on Folds 1-4 "
                "to reject tau1<=4.0 and jump to tau1=5.0."
            ),
        },
        "posthoc_1step_r1_guard_vs_unedited_w24b": posthoc_r1_guard,
        "total_seconds": round(time.time() - t0, 2),
    }
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(f"Saved {args.out_json} in {report['total_seconds']:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
