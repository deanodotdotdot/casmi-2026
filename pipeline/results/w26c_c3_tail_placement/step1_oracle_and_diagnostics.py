#!/usr/bin/env python3
"""Wave 26C Step 1: Baseline Parity, Exact Theoretical Oracle Headroom, and
Virtual-vs-DB Placement Diagnostics on `w22b + w24b` (`boardsim_ac dev_2_3`, 0 CU).

Zero CASMI reads, zero `sealed_1_3` reads, zero `final_slice_t1` leakage.
Reads ONLY verified W24B caches (read-only) + `dev04_cube/base_candidates.parquet` priors.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation.orthogonal_scorecard import DEV_DATASET_HASHES  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.results.w19a_mass_vnp import phase2_eval_coupled_boardsim as W19A_E  # noqa: E402
from pipeline.results.w19a_mass_vnp import placement_utils as PU  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import eval_w20c_cal_r1_oof as CAL_R1  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import phase2_eval_coupled_boardsim as W20C_E  # noqa: E402
from pipeline.results.w22b_lib_promotion_guard.eval_boardsim_oof import (  # noqa: E402
    make_c1_sensitivity_presets,
)
from pipeline.results.w24b_u2_tier01_rxns import phase2_build_delta_pool as P2B  # noqa: E402
from pipeline.results.w24b_u2_tier01_rxns import phase2_eval_coupled_boardsim as W24B_E  # noqa: E402

W24B_BUILD = Path("/home/dean/mass-spec-w24b-u2-tier01-rxns/build/w24b_u2_tier01_rxns")
W24B_TOP25_PQ = W24B_BUILD / f"top25_{P2B.CONFIG_NAME}_dev23.parquet"
W24B_NEURAL_PQ = W24B_BUILD / "top25_neural_scores_dev23.parquet"
W24B_MANIFEST = ROOT / "pipeline" / "results" / "w24b_u2_tier01_rxns" / "phase2_cache_manifest.json"
RES_DIR = Path(__file__).resolve().parent


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_db_priors_lookup() -> dict[tuple[str, str], dict[str, float]]:
    """Load exact DB candidate `prior` (and `formula_rank`) per `(dataset, molecule_id, key)`
    from `dev04_cube/base_candidates.parquet` (0 CASMI)."""
    dev_ds = sorted(DEV_DATASET_HASHES.keys())
    BAD.assert_no_casmi(dev_ds)
    tbl = pq.read_table(
        INPUTS / "dev04_cube" / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "prior", "formula_rank"],
        filters=[("dataset", "in", dev_ds)],
    ).to_pandas()
    key_to_prior: dict[tuple[str, str], dict[str, float]] = {}
    for (ds, mid), g in tbl.groupby(["dataset", "molecule_id"], sort=False):
        dm = (str(ds), str(mid))
        pmap: dict[str, float] = {}
        for k, pr in zip(g["key"].astype(str).tolist(), g["prior"].to_numpy(dtype=np.float64).tolist()):
            if k not in pmap or (math.isfinite(pr) and pr > pmap[k]):
                pmap[k] = float(pr)
        key_to_prior[dm] = pmap
    return key_to_prior


def load_w24b_eval_context() -> dict[str, Any]:
    t0 = time.time()
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest = P2B.load_cache_manifest(W24B_MANIFEST)

    queries_p = P2B.verify_manifest_file(manifest, "queries_dev23")
    bs_p = P2B.verify_manifest_file(manifest, "boardsim_0501_w22b_cache")
    np_p = P2B.verify_manifest_file(manifest, "np_class3_0501_w22b_cache")

    queries_df = pd.read_parquet(queries_p).sort_values(["dataset", "molecule_id"], kind="mergesort").reset_index(drop=True)
    BAD.assert_no_casmi(queries_df["dataset"].astype(str).unique().tolist())
    assert set(queries_df["board_split"].astype(str)) == {"dev_2_3"}
    uniq_folds = sorted(queries_df["fold"].astype(str).unique().tolist())

    top25_u2 = pd.read_parquet(W24B_TOP25_PQ)
    w24b_neural_raw = pd.read_parquet(W24B_NEURAL_PQ)

    log("Building exact DB neural anchors + prior lookup...")
    db_anc = PU.build_db_neural_anchors()
    anchors, key_to_cv2, db_max_cv2, cv2_cfg = (
        db_anc["anchors"], db_anc["key_to_cv2"], db_anc["db_max_cv2"], db_anc["cv2_cfg"]
    )
    key_to_prior = load_db_priors_lookup()

    w24b_neural = W20C_E._attach_db_aligned_score(w24b_neural_raw, anchors, cv2_cfg)
    w24b_sys = W24B_E._build_u2_luts(top25_u2, w24b_neural, queries_df, uniq_folds, monotone_tier=False)

    bs = json.loads(bs_p.read_text(encoding="utf-8"))
    np_bs = json.loads(np_p.read_text(encoding="utf-8"))
    obs = bs["obs"]
    m7_weights = bs["m7_weights"]
    presets = make_c1_sensitivity_presets(m7_weights)
    strata_arr = np.asarray([str(o["stratum"]) for o in obs], dtype=object)

    bname = "base_0501_w22b"
    arm_rows = bs["arms"][bname]
    base_mrr = np.array([float(r["base_mrr"]) for r in arm_rows], dtype=np.float64)
    base_r1 = np.array(
        [bool(r["top25_keys"] and r["top25_keys"][0] in set(o["truth_keys"])) for o, r in zip(obs, arm_rows)],
        dtype=bool,
    )
    db_vec_obs = [
        [float(key_to_cv2.get((str(o["dataset"]), str(o["molecule_id"])), {}).get(k, float("nan"))) for k in r["top25_keys"][:25]]
        for o, r in zip(obs, arm_rows)
    ]
    db_prior_obs = [
        [float(key_to_prior.get((str(o["dataset"]), str(o["molecule_id"])), {}).get(k, float("nan"))) for k in r["top25_keys"][:25]]
        for o, r in zip(obs, arm_rows)
    ]

    np_c3 = W19A_E.build_real_np_class3_records(np_bs, bname, key_to_cv2, db_max_cv2)
    for st_key in ("np_3a", "np_3b"):
        for rec in np_c3[st_key]:
            dm = (rec["dataset"], rec["molecule_id"])
            k2c = key_to_cv2.get(dm, {})
            k2p = key_to_prior.get(dm, {})
            rec["db_top25_n"] = [float(k2c.get(k, float("nan"))) for k in rec["top25_keys"][:25]]
            rec["db_top25_prior"] = [float(k2p.get(k, float("nan"))) for k in rec["top25_keys"][:25]]
            rec["shortlist_set"] = frozenset(rec["shortlist_keys"])
            rec["truth_set"] = frozenset(rec["truth_keys"])

    bd = {
        "arm_rows": arm_rows,
        "base_mrr": base_mrr,
        "base_r1": base_r1,
        "db_vec_obs": db_vec_obs,
        "db_prior_obs": db_prior_obs,
        "np_c3": np_c3,
        "base_canon_by_st": {st: float(base_mrr[strata_arr == st].mean()) for st in m7_weights},
    }
    log(f"Loaded W24B eval context in {time.time() - t0:.1f}s (n_obs={len(obs)})")
    return {
        "obs": obs,
        "bd": bd,
        "m7_weights": m7_weights,
        "presets": presets,
        "uniq_folds": uniq_folds,
        "w24b_sys": w24b_sys,
        "queries_df": queries_df,
        "key_to_cv2": key_to_cv2,
        "key_to_prior": key_to_prior,
    }


def _dedup_elig(db_keys: list[str], sl_set: frozenset[str], vcands: list[dict[str, Any]]) -> list[dict[str, Any]]:
    excl = set(db_keys) | sl_set
    elig = []
    seen: set[str] = set()
    for vc in sorted(vcands, key=lambda c: float(c.get("score_p2_oof", -1e9)), reverse=True):
        ck = str(vc["comp_key"])
        if ck in excl or ck in seen:
            continue
        seen.add(ck)
        elig.append(vc)
    return elig


def _summarize_quick(mrr: np.ndarray, ref_mrr: np.ndarray, r1: np.ndarray, ref_r1: np.ndarray, obs, m7_weights) -> dict[str, Any]:
    strata = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    ds_arr = np.asarray([str(o["dataset"]) for o in obs], dtype=object)
    by_st = {}
    m7_c = 0.0
    m7_r = 0.0
    for st in BAC.STRATA:
        m = strata == st
        mc = float(mrr[m].mean())
        mr = float(ref_mrr[m].mean())
        by_st[st] = round(mc - mr, 5)
        w = float(m7_weights[st])
        m7_c += w * mc
        m7_r += w * mr
    ds_d = {}
    for ds in ("enveda_natural_products", "timsbench_plant_standards"):
        md = ds_arr == ds
        wsum = 0.0
        dc = 0.0
        for st in BAC.STRATA:
            ms = md & (strata == st)
            if ms.any():
                w = float(m7_weights[st])
                dc += w * float(mrr[ms].mean() - ref_mrr[ms].mean())
                wsum += w
        ds_d[ds] = round(dc / max(wsum, 1e-12), 5)
    h1 = float(np.mean(ref_r1 & (~r1)))
    return {
        "m7": round(m7_c, 5),
        "d_m7": round(m7_c - m7_r, 5),
        "strata": by_st,
        "Ev": ds_d["enveda_natural_products"],
        "TB": ds_d["timsbench_plant_standards"],
        "H1": round(h1, 6),
    }


def main() -> int:
    ctx = load_w24b_eval_context()
    obs = ctx["obs"]
    bd = ctx["bd"]
    m7_weights = ctx["m7_weights"]
    presets = ctx["presets"]
    luts_rb = ctx["w24b_sys"]["regime_blind_oof"]

    # 1. Verify exact 0.00000 baseline parity against w22b + w24b (regime_blind_oof)
    log("\n=== 1. Verifying exact baseline parity vs w22b + w24b (regime_blind_oof) ===")
    ev_k1 = W24B_E._eval_policy_oof("keep1", obs, bd, luts_rb["in_luts"], luts_rb["out_luts"], m7_weights, presets, n_boot=200)
    ev_cal_fix = W24B_E._eval_policy_oof("cal_r1_t9_lg60", obs, bd, luts_rb["in_luts"], luts_rb["out_luts"], m7_weights, presets, n_boot=200)
    ev_cal_oof = W24B_E._eval_policy_oof("cal_r1_nested_oof", obs, bd, luts_rb["in_luts"], luts_rb["out_luts"], m7_weights, presets, n_boot=200)

    s_k1 = ev_k1["summary"]
    s_cf = ev_cal_fix["summary"]
    s_co = ev_cal_oof["summary"]
    log(f"  KEEP1            : m7={s_k1['canon_m7']:.5f} (expected 0.51260) d_base={s_k1['canon_delta_vs_base']:+.5f} NP637={s_k1['np_pool637_delta_vs_base']:+.5f} H1={s_k1['h_top1']:.6f}")
    log(f"  cal_r1 fixed     : m7={s_cf['canon_m7']:.5f} (expected 0.51416) d_base={s_cf['canon_delta_vs_base']:+.5f} NP637={s_cf['np_pool637_delta_vs_base']:+.5f} H1={s_cf['h_top1']:.6f}")
    log(f"  cal_r1 nested OOF: m7={s_co['canon_m7']:.5f} (expected 0.51293) d_base={s_co['canon_delta_vs_base']:+.5f} NP637={s_co['np_pool637_delta_vs_base']:+.5f} H1={s_co['h_top1']:.6f}")
    assert abs(s_k1["canon_m7"] - 0.51260) < 1e-5, f"KEEP1 parity mismatch: {s_k1['canon_m7']}"
    assert abs(s_cf["canon_m7"] - 0.51416) < 1e-5, f"cal_r1 fixed parity mismatch: {s_cf['canon_m7']}"
    assert abs(s_co["canon_m7"] - 0.51293) < 1e-5, f"cal_r1 nested OOF parity mismatch: {s_co['canon_m7']}"
    log("  [PARITY PASS] Exact 0.00000 baseline match across all 3 reference policies!")

    # 2. Exact Theoretical Oracle Headroom
    log("\n=== 2. Computing Exact Theoretical Oracle Headroom (w24b Top-25 virtual pool, regime_blind_oof) ===")
    arm_rows = bd["arm_rows"]
    base_mrr = bd["base_mrr"]
    base_r1 = bd["base_r1"]
    k1_mrr = ev_k1["_arrays"]["cmrr"]
    k1_r1 = ev_k1["_arrays"]["cr1"]
    cf_mrr = ev_cal_fix["_arrays"]["cmrr"]
    cf_r1 = ev_cal_fix["_arrays"]["cr1"]
    db_vec_obs = bd["db_vec_obs"]
    db_prior_obs = bd["db_prior_obs"]
    out_luts = luts_rb["out_luts"]

    n_obs = len(obs)
    # Oracle variants:
    # (a) KEEP1, Rank 2..25, score_p2 order preserved (exact upper bound for ANY placement rule preserving score_p2 & KEEP1!)
    ora_k1_ord = base_mrr.copy()
    # (b) KEEP1, Rank 2..25, arbitrary virtual rank (if truth anywhere in top-25 virtuals -> put at Rank 2)
    ora_k1_any = base_mrr.copy()
    # (c) KEEP1, ONLY tail slots Ranks 4..25 ON TOP of w24b KEEP1 (score_p2 order preserved; if truth at virtual rank r, put after R3 at rank max(4, ...))
    ora_k1_tail_ord = k1_mrr.copy()
    # (d) KEEP1, ONLY tail slots Ranks 4..25 ON TOP of w24b KEEP1 (arbitrary: put truth at Rank 4)
    ora_k1_tail_any = k1_mrr.copy()
    # (e) Rank 1 unlocked, score_p2 order preserved (exact upper bound for ANY placement rule preserving score_p2!)
    ora_r1_ord = base_mrr.copy()
    # (f) Rank 1 unlocked, arbitrary virtual rank (put truth at Rank 1)
    ora_r1_any = base_mrr.copy()
    # (g) Same as (a) & (e) WITHOUT lib_max < 0.80 gate (to see how much lib_gate costs on C3!)
    ora_k1_ord_nolib = base_mrr.copy()

    # Diagnostic records for every obs with lib_max < 0.80 and eligible virtuals
    diag_rows: list[dict[str, Any]] = []
    c3_hit_rows: list[dict[str, Any]] = []
    db_rank_rows: list[dict[str, Any]] = []

    for i, (om, ar) in enumerate(zip(obs, arm_rows)):
        st = str(om["stratum"])
        ds = str(om["dataset"])
        mid = str(om["molecule_id"])
        f = str(om["fold"])
        lm = float(ar["lib_max"])
        tset = frozenset(om["truth_keys"])
        db_keys = ar["top25_keys"][:25]
        sl_set = frozenset(ar["shortlist_keys"])
        db_n = db_vec_obs[i]
        db_p = db_prior_obs[i]
        vcond = PU.STRATUM_TO_VIRT_COND[st]
        vcands = out_luts[f].get((vcond, ds, mid), ())
        elig = _dedup_elig(db_keys, sl_set, vcands)

        # True DB rank (1-based, 0 if not in top25)
        db_truth_rk = 0
        for rk, k in enumerate(db_keys, 1):
            if k in tset:
                db_truth_rk = rk
                break

        # True virtual rank in elig (1-based, 0 if not in elig)
        v_truth_rk = 0
        v_truth_vc = None
        for rk, vc in enumerate(elig, 1):
            if str(vc["comp_key"]) in tset:
                v_truth_rk = rk
                v_truth_vc = vc
                break

        # Check what w24b KEEP1 did on this obs
        fk_k1, info_k1 = W20C_E.place_tiered_keep1_bounded(
            db_keys, db_n, vcands, lib_max=lm, lib_gate=0.80,
            db_shortlist_keys=sl_set, score_key="score_p2_oof", neural_key="s_neural_virt",
            top_k=25, k2=2, tau2=3.0, k3=1, tau3=3.0, k_tail=0,
        )
        k1_truth_rk = 0
        for rk, k in enumerate(fk_k1, 1):
            if k in tset:
                k1_truth_rk = rk
                break

        # Oracles
        if v_truth_rk > 0:
            if (v_truth_rk + 1) <= 25:
                ora_k1_ord_nolib[i] = max(base_mrr[i], 1.0 / float(v_truth_rk + 1))
            if lm < 0.80:
                ora_k1_any[i] = max(base_mrr[i], 0.5)
                ora_r1_any[i] = max(base_mrr[i], 1.0)
                if (v_truth_rk + 1) <= 25:
                    ora_k1_ord[i] = max(base_mrr[i], 1.0 / float(v_truth_rk + 1))
                if v_truth_rk <= 25:
                    ora_r1_ord[i] = max(base_mrr[i], 1.0 / float(v_truth_rk))
                # Tail-only on top of w24b KEEP1:
                # If w24b KEEP1 didn't already capture it in R2/R3, best tail rank preserving score_p2 order
                # is inserting remaining elig up to v_truth_vc starting at slot 4 (after DB[0..2] + n_r2 + n_r3)
                if k1_truth_rk == 0:
                    ora_k1_tail_any[i] = max(k1_mrr[i], 0.25)
                    # Remaining index among unused virtuals + 3 DB slots + inserted
                    n_used = int(info_k1.get("n_r2", 0)) + int(info_k1.get("n_r3", 0))
                    # At best, place starting at rank 4 (if n_used==0) or after DB[2]
                    # More simply: v_truth_rk virtuals before+including truth, minus those already inserted in R2/R3
                    rem_before_incl = max(1, v_truth_rk - n_used)
                    best_tail_rk = 3 + n_used + rem_before_incl
                    if best_tail_rk <= 25:
                        ora_k1_tail_ord[i] = max(k1_mrr[i], 1.0 / float(best_tail_rk))

        d0 = db_n[0] if len(db_n) >= 1 else float("nan")
        d1 = db_n[1] if len(db_n) >= 2 else float("nan")
        d2 = db_n[2] if len(db_n) >= 3 else float("nan")
        d3 = db_n[3] if len(db_n) >= 4 else float("nan")
        d5 = db_n[5] if len(db_n) >= 6 else float("nan")
        p0 = db_p[0] if len(db_p) >= 1 else float("nan")

        db_rank_rows.append({
            "stratum": st,
            "dataset": ds,
            "lib_max": lm,
            "is_promoted": bool(ar["is_promoted"]),
            "db_truth_rk": db_truth_rk,
            "v_truth_rk": v_truth_rk,
            "k1_truth_rk": k1_truth_rk,
            "p0": p0,
            "d0": d0,
            "d0_m_d1": d0 - d1 if (math.isfinite(d0) and math.isfinite(d1)) else float("nan"),
            "has_elig": len(elig) > 0,
            "v0_n": float(elig[0]["s_neural_virt"]) if elig else float("nan"),
            "v0_m_d0": (float(elig[0]["s_neural_virt"]) - d0) if (elig and math.isfinite(d0)) else float("nan"),
            "v0_m_d1": (float(elig[0]["s_neural_virt"]) - d1) if (elig and math.isfinite(d1)) else float("nan"),
            "v0_m_d3": (float(elig[0]["s_neural_virt"]) - d3) if (elig and math.isfinite(d3)) else float("nan"),
            "v0_m_d5": (float(elig[0]["s_neural_virt"]) - d5) if (elig and math.isfinite(d5)) else float("nan"),
            "v0_sc": float(elig[0]["score_p2_oof"]) if elig else float("nan"),
        })

        if v_truth_rk > 0 and st in ("Class3A_1hop", "Class3B_cluster"):
            vn = float(v_truth_vc["s_neural_virt"])
            c3_hit_rows.append({
                "stratum": st,
                "dataset": ds,
                "lib_max": lm,
                "v_rk": v_truth_rk,
                "k1_captured": k1_truth_rk > 0,
                "k1_rk": k1_truth_rk,
                "vn": vn,
                "vn_m_d0": vn - d0 if math.isfinite(d0) else float("nan"),
                "vn_m_d1": vn - d1 if math.isfinite(d1) else float("nan"),
                "vn_m_d2": vn - d2 if math.isfinite(d2) else float("nan"),
                "vn_m_d3": vn - d3 if math.isfinite(d3) else float("nan"),
                "vn_m_d5": vn - d5 if math.isfinite(d5) else float("nan"),
                "v_sc": float(v_truth_vc["score_p2_oof"]),
                "v_ps": max(float(v_truth_vc.get("ps_modcos", 0.0)), float(v_truth_vc.get("batch_ps_modcos", 0.0))),
                "p0": p0,
                "d0": d0,
            })

    oracles = {
        "base_0501_w22b": _summarize_quick(base_mrr, base_mrr, base_r1, base_r1, obs, m7_weights),
        "w24b_KEEP1_vs_base": _summarize_quick(k1_mrr, base_mrr, k1_r1, base_r1, obs, m7_weights),
        "w24b_calR1_fix_vs_base": _summarize_quick(cf_mrr, base_mrr, cf_r1, base_r1, obs, m7_weights),
        "ORACLE_KEEP1_scoreP2_order_vs_w24bK1": _summarize_quick(ora_k1_ord, k1_mrr, k1_r1, k1_r1, obs, m7_weights),
        "ORACLE_KEEP1_scoreP2_order_vs_base": _summarize_quick(ora_k1_ord, base_mrr, k1_r1, base_r1, obs, m7_weights),
        "ORACLE_KEEP1_scoreP2_nolib_vs_w24bK1": _summarize_quick(ora_k1_ord_nolib, k1_mrr, k1_r1, k1_r1, obs, m7_weights),
        "ORACLE_KEEP1_anyRank_at_R2_vs_w24bK1": _summarize_quick(ora_k1_any, k1_mrr, k1_r1, k1_r1, obs, m7_weights),
        "ORACLE_KEEP1_tailOnly_R4plus_ord_vs_w24bK1": _summarize_quick(ora_k1_tail_ord, k1_mrr, k1_r1, k1_r1, obs, m7_weights),
        "ORACLE_KEEP1_tailOnly_R4plus_any_vs_w24bK1": _summarize_quick(ora_k1_tail_any, k1_mrr, k1_r1, k1_r1, obs, m7_weights),
        "ORACLE_R1_unlocked_scoreP2_order_vs_w24bK1": _summarize_quick(ora_r1_ord, k1_mrr, k1_r1, k1_r1, obs, m7_weights),
        "ORACLE_R1_unlocked_scoreP2_order_vs_calR1fix": _summarize_quick(ora_r1_ord, cf_mrr, cf_r1, cf_r1, obs, m7_weights),
        "ORACLE_R1_unlocked_anyRank_at_R1_vs_w24bK1": _summarize_quick(ora_r1_any, k1_mrr, k1_r1, k1_r1, obs, m7_weights),
    }

    for name, s in oracles.items():
        log(f"  {name:46s} | m7={s['m7']:.5f} (d={s['d_m7']:+.5f}) | C3A={s['strata']['Class3A_1hop']:+.5f} C3B={s['strata']['Class3B_cluster']:+.5f} C2A={s['strata']['Class2A_coconut']:+.5f} C2B={s['strata']['Class2B_unannot']:+.5f}")

    # 3. Diagnostics on C3 hits in w24b Top-25 (Captured vs Missed by w24b KEEP1!)
    log("\n=== 3. Diagnostics: True Class 3A/3B Hits in w24b Top-25 (Captured vs Missed by w24b KEEP1) ===")
    df_c3 = pd.DataFrame(c3_hit_rows)
    for st in ("Class3A_1hop", "Class3B_cluster"):
        sub = df_c3[df_c3["stratum"] == st]
        n_tot = int((np.asarray([o["stratum"] for o in obs]) == st).sum())
        n_in = len(sub)
        n_cap = int(sub["k1_captured"].sum())
        n_miss = n_in - n_cap
        miss = sub[~sub["k1_captured"]]
        cap = sub[sub["k1_captured"]]
        log(f"\n  [{st}] total_obs={n_tot}, in_elig_top25={n_in} ({100*n_in/n_tot:.1f}%), captured_by_w24b_K1={n_cap} ({100*n_cap/max(n_in,1):.1f}%), MISSED={n_miss} ({100*n_miss/max(n_in,1):.1f}%)")
        if len(miss):
            n_lib = int((miss["lib_max"] >= 0.80).sum())
            miss_elig = miss[miss["lib_max"] < 0.80]
            log(f"    Missed breakdown: lib_max>=0.80: {n_lib} | lib_max<0.80: {len(miss_elig)}")
            for label, mask in [
                ("v_rk == 1", miss_elig["v_rk"] == 1),
                ("v_rk == 2", miss_elig["v_rk"] == 2),
                ("v_rk == 3", miss_elig["v_rk"] == 3),
                ("v_rk 4..5", (miss_elig["v_rk"] >= 4) & (miss_elig["v_rk"] <= 5)),
                ("v_rk 6..10", (miss_elig["v_rk"] >= 6) & (miss_elig["v_rk"] <= 10)),
                ("v_rk 11..25", miss_elig["v_rk"] >= 11),
            ]:
                sm = miss_elig[mask]
                if len(sm):
                    q_d0 = np.nanpercentile(sm["vn_m_d0"], [25, 50, 75])
                    q_d1 = np.nanpercentile(sm["vn_m_d1"], [25, 50, 75])
                    q_d3 = np.nanpercentile(sm["vn_m_d3"], [25, 50, 75])
                    q_d5 = np.nanpercentile(sm["vn_m_d5"], [25, 50, 75])
                    log(
                        f"      {label:12s}: n={len(sm):4d} | "
                        f"vn-d0 q50={q_d0[1]:+.2f} [{q_d0[0]:+.2f},{q_d0[2]:+.2f}] | "
                        f"vn-d1 q50={q_d1[1]:+.2f} | vn-d3 q50={q_d3[1]:+.2f} | vn-d5 q50={q_d5[1]:+.2f}"
                    )
            if len(cap):
                log(
                    f"    (Ref CAPTURED n={len(cap)}: "
                    f"vn-d0 q50={np.nanmedian(cap['vn_m_d0']):+.2f}, "
                    f"vn-d1 q50={np.nanmedian(cap['vn_m_d1']):+.2f}, "
                    f"v_rk<=3: {100*(cap['v_rk']<=3).mean():.1f}%)"
                )

    # 4. Diagnostics on DB-true strata (Class 1, 2A, 2B, Enveda, TIMS Bench)
    log("\n=== 4. Diagnostics: DB Answer Rank & Margin Separation Across Strata (lib_max < 0.80) ===")
    df_all = pd.DataFrame(db_rank_rows)
    for label, m in [
        ("Class1_twins (lm<.8)", (df_all["stratum"] == "Class1_twins") & (df_all["lib_max"] < 0.80)),
        ("Class2A_coco (lm<.8)", (df_all["stratum"] == "Class2A_coconut") & (df_all["lib_max"] < 0.80)),
        ("Class2B_unan (lm<.8)", (df_all["stratum"] == "Class2B_unannot") & (df_all["lib_max"] < 0.80)),
        ("Class3A_1hop (lm<.8)", (df_all["stratum"] == "Class3A_1hop") & (df_all["lib_max"] < 0.80)),
        ("Class3B_clst (lm<.8)", (df_all["stratum"] == "Class3B_cluster") & (df_all["lib_max"] < 0.80)),
        ("Enveda ALL   (lm<.8)", (df_all["dataset"] == "enveda_natural_products") & (df_all["lib_max"] < 0.80)),
        ("TIMS ALL     (lm<.8)", (df_all["dataset"] == "timsbench_plant_standards") & (df_all["lib_max"] < 0.80)),
    ]:
        s = df_all[m]
        rk = s["db_truth_rk"]
        p0_zero = (s["p0"] <= 1e-6).mean() if len(s) else 0.0
        log(
            f"  {label:22s}: n={len(s):4d} | DB_rk: 1={100*(rk==1).mean():4.1f}% 2-3={100*((rk>=2)&(rk<=3)).mean():4.1f}% "
            f"4-5={100*((rk>=4)&(rk<=5)).mean():4.1f}% 6-10={100*((rk>=6)&(rk<=10)).mean():4.1f}% 11-25={100*((rk>=11)&(rk<=25)).mean():4.1f}% | "
            f"p0==0:{100*p0_zero:4.1f}% | v0-d0 q50={np.nanmedian(s['v0_m_d0']):+.2f} v0-d3 q50={np.nanmedian(s['v0_m_d3']):+.2f} | "
            f"d0 q50={np.nanmedian(s['d0']):+.2f} d0-d1 q50={np.nanmedian(s['d0_m_d1']):+.2f}"
        )

    # Check prior distribution for DB top-1 across strata!
    log("\n=== 5. DB Top-1 Prior Distribution Across Strata (lib_max < 0.80) ===")
    for st in BAC.STRATA:
        s = df_all[(df_all["stratum"] == st) & (df_all["lib_max"] < 0.80)]
        p0 = s["p0"].to_numpy()
        qs = np.nanpercentile(p0, [10, 25, 50, 75, 90]) if np.isfinite(p0).any() else [0]*5
        log(f"  {st:18s}: n={len(s):4d} | p0 quantiles [10,25,50,75,90] = {[round(float(x), 3) for x in qs]}")

    out_path = RES_DIR / "step1_oracle_and_diagnostics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"oracles": oracles}, indent=2) + "\n", encoding="utf-8")
    log(f"\nSaved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
