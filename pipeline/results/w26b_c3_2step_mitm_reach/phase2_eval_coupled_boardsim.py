#!/usr/bin/env python3
"""Wave 26B Phase 2 — Step 3: Post-Neural Standalone Reranking & Coupled 5-Condition
`boardsim_ac dev_2_3` (`m7_probes` + `m6_sub1` + Real `637-NP` Class 3A/3B) Evaluation directly vs:
  1. `w22b + w24b` (legacy KEEP1 `0.51260`, `cal_r1` fixed `0.51416`, `cal_r1` nested OOF `0.51293`)
  2. `w22b + w24b + w26c` (newly merged `main` flagship `sufmax` two-pointer placement:
     `sufmax_k1` `0.51385` OOF / `0.51405` frozen, `sufmax_t30` `0.51603` OOF / `0.51623` frozen,
     `sufmax_t20` `0.51666` OOF / `0.51686` frozen)!

Directly compares:
  - `w20c_5b` (historical baseline)
  - `w24b_u2` (PRIMARY flagship candidate-generation baseline on `main`!)
  - `w26b_mitm_k25q4` (`K=25, Q=4`, exact slate-matched `anacross_k25_3a/3b`, ZERO extra Stage-2 GPU cost!)
  - `w26b_mitm_k30q5` (`K=30, Q=5`, exact slate-matched `anacross_3a/3b`, `<= 4.63h` Kaggle `2× T4`!)
  - `w26b_mitm_k25q4_mono` (monotone cumulative `log1p(t0)` + `log1p(t0+t1)` Tier-0/1 ablation)
on top of BOTH `base_0501_w22b` (primary flagship) and `base_0501` (clean hedge), reporting BOTH
fixed-parameter AND strict nested 5-fold OOF (`regime_blind_oof` + `nested_cond_oof`) with
10,000-repeat paired cluster bootstrap 95% CIs.

Explicit Wave 26B Keep Gates vs `w22b + w24b` AND `w22b + w24b + w26c`:
  - Net `boardsim_ac dev_2_3` lift (`m7_probes > 0` vs `w24b_u2` same policy, plus `NP-637 > 0`)
  - `Enveda >= -0.0002` (vs both `base` and `w24b_u2` same policy)
  - `TIMS Bench >= -0.0002` (vs both `base` and `w24b_u2` same policy)
  - `Class 1 >= -0.0002` (vs `w24b_u2` same policy)
  - Strict `H_top1 == 0.000000` on ALL KEEP1 & `sufmax` policies
  - Every weight on positive evidence `>= 0`, `0%` prior shrinkage, `0` CASMI, `0` `sealed_1_3`, `0` Tier-2!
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
from pipeline.paths import OUT  # noqa: E402
from pipeline.results.w19a_mass_vnp import phase2_eval_coupled_boardsim as W19A_E  # noqa: E402
from pipeline.results.w19a_mass_vnp import placement_utils as PU  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import phase2_eval_coupled_boardsim as W20C_E  # noqa: E402
from pipeline.results.w22b_lib_promotion_guard.eval_boardsim_oof import (  # noqa: E402
    make_c1_sensitivity_presets,
)
from pipeline.results.w24b_u2_tier01_rxns import phase2_eval_coupled_boardsim as W24B_E  # noqa: E402
from pipeline.results.w26b_c3_2step_mitm_reach import phase2_build_delta_pool as P2B  # noqa: E402
from pipeline.results.w26b_c3_2step_mitm_reach import phase2_colab_score_delta as P2S  # noqa: E402

WORK_DIR = OUT / "w26b_c3_2step_mitm_reach"
PACK_DIR = WORK_DIR / "phase2_pack"
RES_DIR = Path(__file__).resolve().parent
DEFAULT_CACHE_MANIFEST = RES_DIR / "phase2_cache_manifest.json"

# Clean 18-feature Stage-2 sets (W24B's 16 features + `mass_gauss` + `is_mitm_lib_f`; ALL >= 0, ZERO Tier-2!)
W26B_MITM_FEAT_COLS: list[str] = [
    "z_cv2", "z_w13_h2", "z_w13_h1", "z_ana",
    "ps_modcos", "best_logodds",
    "log1p_npar_t0", "log1p_npar_t1", "any_t0_f",
    "batch_ps_modcos", "log1p_npar_e1",
    "ps_2step", "lo_2step", "log1p_npar_e3", "any_1step_f", "any_vng67_f",
    "mass_gauss", "is_mitm_lib_f",
]
W26B_MITM_MONO_FEAT_COLS: list[str] = [
    "z_cv2", "z_w13_h2", "z_w13_h1", "z_ana",
    "ps_modcos", "best_logodds",
    "log1p_npar_t0", "log1p_npar_t01", "any_t0_f",
    "batch_ps_modcos", "log1p_npar_e1",
    "ps_2step", "lo_2step", "log1p_npar_e3", "any_1step_f", "any_vng67_f",
    "mass_gauss", "is_mitm_lib_f",
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Exact Bit-for-Bit W26C Monotone Suffix-Maximum Two-Pointer Placement
# (Identical to merged `main:pipeline/isomer_rank/mass_vnp.py:place_mass_vnp_sufmax`!)
# ---------------------------------------------------------------------------

def _compute_suffix_max_guarded(db_n: Sequence[float]) -> tuple[list[float], float]:
    n = len(db_n)
    if n == 0:
        return [], float("nan")
    suf = [float("-inf")] * n
    cur = float("-inf")
    for i in range(n - 1, -1, -1):
        v = float(db_n[i])
        if math.isfinite(v) and v > cur:
            cur = v
        suf[i] = cur
    dmax = cur if math.isfinite(cur) else float("nan")
    guarded = [
        suf[i] if (math.isfinite(float(db_n[i])) and math.isfinite(suf[i])) else float("nan")
        for i in range(n)
    ]
    return guarded, dmax


def _precompute_sufmax_obs_cache(
    obs: Sequence[Mapping[str, Any]],
    bd: Mapping[str, Any],
    luts_by_fold: Mapping[str, Mapping[tuple[str, str, str], list[dict[str, Any]]]],
    *,
    is_in_lut: bool = False,
    fold_for_in: str | None = None,
) -> list[dict[str, Any]]:
    arm_rows = bd["arm_rows"]
    db_vec_obs = bd["db_vec_obs"]
    base_mrr = bd["base_mrr"]
    base_r1 = bd["base_r1"]
    out: list[dict[str, Any]] = []
    for i, (om, ar) in enumerate(zip(obs, arm_rows)):
        f = str(fold_for_in) if is_in_lut else str(om["fold"])
        lm = float(ar["lib_max"])
        db_keys = [str(k) for k in ar["top25_keys"][:25]]
        db_n = db_vec_obs[i]
        suf_max, dmax = _compute_suffix_max_guarded(db_n)
        d0 = float(db_n[0]) if db_n else float("nan")
        elig: list[tuple[str, float, float]] = []
        if lm < 0.80 and db_keys:
            vcond = PU.STRATUM_TO_VIRT_COND[str(om["stratum"])]
            vcands = luts_by_fold[f].get((vcond, str(om["dataset"]), str(om["molecule_id"])), ())
            if vcands:
                excl = set(db_keys) | frozenset(ar["shortlist_keys"])
                seen: set[str] = set()
                for vc in sorted(vcands, key=lambda c: float(c.get("score_p2_oof", -1e9)), reverse=True):
                    ck = str(vc["comp_key"])
                    if ck in excl or ck in seen:
                        continue
                    seen.add(ck)
                    vn = float(vc.get("s_neural_virt", float("nan")))
                    vps = max(float(vc.get("ps_modcos", 0.0)), float(vc.get("batch_ps_modcos", 0.0)))
                    elig.append((ck, vn, vps))
        out.append({
            "db_keys": db_keys,
            "db_n": db_n,
            "suf_max": suf_max,
            "dmax": dmax,
            "d0": d0,
            "lm": lm,
            "tset": frozenset(om["truth_keys"]),
            "base_mrr": float(base_mrr[i]),
            "base_r1": bool(base_r1[i]),
            "elig": elig,
            "fold": str(om["fold"]),
        })
    return out


def _precompute_sufmax_np_cache(
    recs: Sequence[Mapping[str, Any]],
    vcond: str,
    out_luts: Mapping[str, Mapping[tuple[str, str, str], list[dict[str, Any]]]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for rec in recs:
        f = str(rec["fold"])
        lm = float(rec["lib_max"])
        db_keys = [str(k) for k in rec["top25_keys"][:25]]
        db_n = rec["db_top25_n"]
        suf_max, dmax = _compute_suffix_max_guarded(db_n)
        d0 = float(db_n[0]) if db_n else float("nan")
        elig: list[tuple[str, float, float]] = []
        if lm < 0.80 and db_keys:
            vcands = out_luts[f].get((vcond, str(rec["dataset"]), str(rec["molecule_id"])), ())
            if vcands:
                excl = set(db_keys) | rec["shortlist_set"]
                seen: set[str] = set()
                for vc in sorted(vcands, key=lambda c: float(c.get("score_p2_oof", -1e9)), reverse=True):
                    ck = str(vc["comp_key"])
                    if ck in excl or ck in seen:
                        continue
                    seen.add(ck)
                    vn = float(vc.get("s_neural_virt", float("nan")))
                    vps = max(float(vc.get("ps_modcos", 0.0)), float(vc.get("batch_ps_modcos", 0.0)))
                    elig.append((ck, vn, vps))
        out.append({
            "db_keys": db_keys,
            "db_n": db_n,
            "suf_max": suf_max,
            "dmax": dmax,
            "d0": d0,
            "lm": lm,
            "tset": rec["truth_set"],
            "base_mrr": float(rec["base_mrr"]),
            "base_r1": bool(db_keys and db_keys[0] in rec["truth_set"]),
            "elig": elig,
            "fold": f,
        })
    return out


def place_sufmax_item(item: Mapping[str, Any], prm: Mapping[str, Any]) -> tuple[list[str], int, int, int, int]:
    """Exact bit-for-bit W26C `place_mass_vnp_sufmax` on a precomputed obs/np item.
    Returns `(final_keys[:25], n_inserted, n_r1, n_r2, n_r3)`."""
    db_keys: list[str] = item["db_keys"]
    elig: list[tuple[str, float, float]] = item["elig"]
    k_max = int(prm.get("k_max", 25))
    if item["lm"] >= 0.80 or not elig or not db_keys or k_max <= 0:
        return db_keys, 0, 0, 0, 0

    n_db = len(db_keys)
    v_pool = elig[:k_max]
    suf_max: list[float] = item["suf_max"]
    allow_r1 = bool(prm.get("allow_r1", False))
    d2 = float(prm.get("delta_r2", prm.get("delta", 2.0)))
    dt = float(prm.get("delta_tail", prm.get("delta", 0.5)))

    out: list[str] = []
    vi = 0
    di = 0
    n_r1 = n_r2 = n_r3 = n_tail = 0

    if allow_r1 and v_pool:
        v0_ck, v0_n, v0_ps = v_pool[0]
        r1_ref_val = float(item["dmax"]) if str(prm.get("r1_ref", "dmax")) == "dmax" else float(item["d0"])
        if (
            (float(item["lm"]) < float(prm.get("r1_lib_gate", 0.60)))
            and math.isfinite(v0_n)
            and math.isfinite(r1_ref_val)
            and ((v0_n - r1_ref_val) >= float(prm.get("tau1", 3.0)))
            and (v0_ps >= float(prm.get("ps1_min", 0.0)))
        ):
            out.append(v0_ck)
            vi = 1
            n_r1 = 1
            if len(out) < 25:
                out.append(db_keys[0])
            di = 1
        else:
            out.append(db_keys[0])
            di = 1
    else:
        out.append(db_keys[0])
        di = 1

    while len(out) < 25 and di < n_db:
        if vi < len(v_pool):
            v_ck, vn, _ = v_pool[vi]
            sn = suf_max[di]
            if math.isfinite(vn) and math.isfinite(sn):
                req = d2 if di == 1 else dt
                if (vn - sn) >= req:
                    out.append(v_ck)
                    if di == 1:
                        n_r2 += 1
                    elif di == 2:
                        n_r3 += 1
                    else:
                        n_tail += 1
                    vi += 1
                    continue
        out.append(db_keys[di])
        di += 1

    out = out[:25]
    if not allow_r1:
        assert out[0] == db_keys[0], "sufmax KEEP1 Rank-1 lock violated!"
    return out, n_r1 + n_r2 + n_r3 + n_tail, n_r1, n_r2, n_r3


def _place_legacy_k1_item(item: Mapping[str, Any]) -> tuple[list[str], int, int, int, int]:
    """Exact W24B legacy KEEP1 (`k2=2, tau2=3.0, k3=1, tau3=3.0`) on precomputed item (for exact W26C OOF ref)."""
    db_keys: list[str] = item["db_keys"]
    elig: list[tuple[str, float, float]] = item["elig"]
    if item["lm"] >= 0.80 or not elig or not db_keys:
        return db_keys, 0, 0, 0, 0
    db_n: list[float] = item["db_n"]
    n_db = len(db_keys)
    r2_l: list[str] = []
    r3_l: list[str] = []
    used: set[int] = set()
    if n_db >= 2 and math.isfinite(db_n[1]):
        for vi, (ck, vn, _) in enumerate(elig):
            if len(r2_l) >= 2:
                break
            if math.isfinite(vn) and (vn - db_n[1]) >= 3.0:
                r2_l.append(ck)
                used.add(vi)
            elif not r2_l:
                break
    if n_db >= 3 and math.isfinite(db_n[2]):
        for vi, (ck, vn, _) in enumerate(elig):
            if vi in used:
                continue
            if len(r3_l) >= 1:
                break
            if math.isfinite(vn) and (vn - db_n[2]) >= 3.0:
                r3_l.append(ck)
                used.add(vi)
            elif not r3_l:
                break
    if not r2_l and not r3_l:
        return db_keys, 0, 0, 0, 0
    out: list[str] = [db_keys[0]]
    out.extend(r2_l)
    if n_db >= 2:
        out.append(db_keys[1])
    out.extend(r3_l)
    if n_db >= 3:
        out.extend(db_keys[2:])
    return out[:25], len(r2_l) + len(r3_l), 0, len(r2_l), len(r3_l)


def _eval_sufmax_slice(cache: Sequence[Mapping[str, Any]], indices: np.ndarray, prm: Mapping[str, Any]):
    mrr = np.empty(len(indices), dtype=np.float64)
    r1 = np.empty(len(indices), dtype=bool)
    d = {"n_obs_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0}
    for j, idx in enumerate(indices.tolist()):
        it = cache[idx]
        if not it["elig"]:
            mrr[j] = it["base_mrr"]
            r1[j] = it["base_r1"]
            continue
        fk, ni, nr1, nr2, nr3 = place_sufmax_item(it, prm)
        tset = it["tset"]
        val = 0.0
        for rk, k in enumerate(fk, 1):
            if k in tset:
                val = 1.0 / float(rk)
                break
        mrr[j] = val
        r1[j] = bool(fk and fk[0] in tset)
        if ni > 0:
            d["n_obs_inserted"] += 1
            d["n_r1"] += nr1
            d["n_r2"] += nr2
            d["n_r3"] += nr3
    return mrr, r1, d


def _quick_tr_metrics(
    mrr: np.ndarray,
    ref_mrr: np.ndarray,
    base_mrr: np.ndarray,
    r1: np.ndarray,
    base_r1: np.ndarray,
    strata: np.ndarray,
    ds_arr: np.ndarray,
    m7_weights: Mapping[str, float],
) -> dict[str, float]:
    m7_c = 0.0
    st_vs_ref: dict[str, float] = {}
    for st in BAC.STRATA:
        m = strata == st
        mc = float(mrr[m].mean())
        mr = float(ref_mrr[m].mean())
        m7_c += float(m7_weights[st]) * mc
        st_vs_ref[st] = mc - mr

    def _ds_delta(ds_name: str, cmp_mrr: np.ndarray) -> float:
        md = ds_arr == ds_name
        ws = dc = 0.0
        for st in BAC.STRATA:
            ms = md & (strata == st)
            if ms.any():
                w = float(m7_weights[st])
                dc += w * float(mrr[ms].mean() - cmp_mrr[ms].mean())
                ws += w
        return dc / max(ws, 1e-12)

    return {
        "m7": m7_c,
        "ev_vs_ref": _ds_delta("enveda_natural_products", ref_mrr),
        "tb_vs_ref": _ds_delta("timsbench_plant_standards", ref_mrr),
        "ev_vs_base": _ds_delta("enveda_natural_products", base_mrr),
        "tb_vs_base": _ds_delta("timsbench_plant_standards", base_mrr),
        "c1_vs_ref": st_vs_ref["Class1_twins"],
        "h1": float(np.mean(base_r1 & (~r1))),
    }


def _eval_sufmax_policy_oof(
    policy_mode: str,
    obs: Sequence[Mapping[str, Any]],
    bd: Mapping[str, Any],
    in_luts: Mapping[str, Mapping[tuple[str, str, str], list[dict[str, Any]]]],
    out_luts: Mapping[str, Mapping[tuple[str, str, str], list[dict[str, Any]]]],
    m7_weights: Mapping[str, float],
    presets: Mapping[str, Mapping[str, float]],
    *,
    n_boot: int = 10000,
) -> dict[str, Any]:
    """Evaluate exact W26C `sufmax` fixed or strict nested 5-fold OOF policy on `obs` + `NP-637`."""
    base_mrr = bd["base_mrr"]
    base_r1 = bd["base_r1"]
    np3a_recs, np3b_recs = bd["np_c3"]["np_3a"], bd["np_c3"]["np_3b"]
    c_3a = np.asarray([str(r["cohort"]) for r in np3a_recs], dtype=object)
    c_3b = np.asarray([str(r["cohort"]) for r in np3b_recs], dtype=object)
    folds_obs = np.asarray([str(o["fold"]) for o in obs], dtype=object)
    strata_obs = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    ds_obs = np.asarray([str(o["dataset"]) for o in obs], dtype=object)
    uniq_folds = sorted(set(folds_obs.tolist()))

    out_cache = _precompute_sufmax_obs_cache(obs, bd, out_luts, is_in_lut=False)
    np3a_cache = _precompute_sufmax_np_cache(np3a_recs, "3a", out_luts)
    np3b_cache = _precompute_sufmax_np_cache(np3b_recs, "3b", out_luts)

    tp_fb = {"allow_r1": False, "delta_r2": 99.0, "delta_tail": 99.0, "k_max": 0}
    if policy_mode == "sufmax_k1_fixed":
        grid = [{"allow_r1": False, "delta_r2": 2.0, "delta_tail": 0.5, "k_max": 25}]
    elif policy_mode == "sufmax_t30_fixed":
        grid = [{"allow_r1": True, "tau1": 3.0, "r1_lib_gate": 0.60, "r1_ref": "dmax", "delta_r2": 2.0, "delta_tail": 0.5, "k_max": 25}]
    elif policy_mode == "sufmax_t20_fixed":
        grid = [{"allow_r1": True, "tau1": 2.0, "r1_lib_gate": 0.60, "r1_ref": "dmax", "delta_r2": 2.0, "delta_tail": 0.5, "k_max": 25}]
    elif policy_mode == "sufmax_k1_nested_oof":
        grid = [tp_fb] + [
            {"allow_r1": False, "delta_r2": d2, "delta_tail": dt, "k_max": 25}
            for d2 in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
            for dt in (0.5, 1.0, 1.5)
            if dt <= d2
        ]
    elif policy_mode == "sufmax_t30_nested_oof":
        grid = [tp_fb] + [
            {"allow_r1": True, "tau1": t1, "r1_lib_gate": 0.60, "r1_ref": "dmax", "delta_r2": d2, "delta_tail": dt, "k_max": 25}
            for t1 in (3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 1e6)
            for d2 in (1.0, 1.5, 2.0)
            for dt in (0.5, 1.0)
            if dt <= d2
        ]
    elif policy_mode == "sufmax_t20_nested_oof":
        grid = [tp_fb] + [
            {"allow_r1": True, "tau1": t1, "r1_lib_gate": 0.60, "r1_ref": "dmax", "delta_r2": d2, "delta_tail": dt, "k_max": 25}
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
            in_c = _precompute_sufmax_obs_cache(obs, bd, in_luts, is_in_lut=True, fold_for_in=f)
            # Compute exact legacy KEEP1 ref on `in_c[tr_idx]` (bit-exact W26C `run_strict_nested_oof` protocol!)
            ref_tr = np.empty(len(tr_idx), dtype=np.float64)
            for j_r, idx_r in enumerate(tr_idx.tolist()):
                it_r = in_c[idx_r]
                if not it_r["elig"]:
                    ref_tr[j_r] = it_r["base_mrr"]
                else:
                    fk_r, _, _, _, _ = _place_legacy_k1_item(it_r)
                    ts_r = it_r["tset"]
                    ref_tr[j_r] = next((1.0 / float(rk) for rk, k in enumerate(fk_r, 1) if k in ts_r), 0.0)
            tr_st, tr_ds = strata_obs[tr_idx], ds_obs[tr_idx]
            tr_base, tr_br1 = base_mrr[tr_idx], base_r1[tr_idx]
            best_i, best_sc = 0, -1e9
            for gi, prm in enumerate(grid):
                v_tr, r1_tr, _ = _eval_sufmax_slice(in_c, tr_idx, prm)
                met = _quick_tr_metrics(v_tr, ref_tr, tr_base, r1_tr, tr_br1, tr_st, tr_ds, m7_weights)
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
        m_te, r1_te, d_te = _eval_sufmax_slice(out_cache, te_idx, best_prm)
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
            fk, ni, nr1, nr2, nr3 = place_sufmax_item(it, picked_by_fold[it["fold"]])
            tset = it["tset"]
            val = 0.0
            for rk, k in enumerate(fk, 1):
                if k in tset:
                    val = 1.0 / float(rk)
                    break
            arr[i] = val
            if ni > 0:
                d["n_inserted"] += 1
                d["n_r1"] += nr1
                d["n_r2"] += nr2
                d["n_r3"] += nr3
        return arr, d

    np3a_mrr, d3a = _eval_np(np3a_cache)
    np3b_mrr, d3b = _eval_np(np3b_cache)

    canon_summ = PU.summarize_coupled_vs_baseline(cmrr, base_mrr, cr1, base_r1, obs, m7_weights, n_boot=n_boot)
    if policy_mode in ("sufmax_k1_fixed", "sufmax_k1_nested_oof"):
        assert canon_summ["H_top1_overall"] == 0.0, f"KEEP1 H_top1 violation: {canon_summ['H_top1_overall']}"

    res_c = PU._make_bac_result_dict(cmrr, obs, profile=policy_mode)
    res_b = PU._make_bac_result_dict(base_mrr, obs, profile="base")
    sens = BAC.compute_expected_board_mrr(res_c, res_b, weight_presets=presets, n_boot=n_boot, seed=BAC.BASE_SEED)["presets"]
    m6_sub1 = sens["m6_sub1_calibrated"]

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
            "m6_sub1_ci95_vs_base": [round(float(m6_sub1["ci_lo"]), 5), round(float(m6_sub1["ci_hi"]), 5)],
            "strata_deltas_vs_base": {k: round(float(bs[k]["delta"]), 5) for k in BAC.STRATA},
            "enveda_delta_vs_base": round(float(canon_summ["by_dataset"]["enveda_natural_products"]["m7_weighted_delta"]), 5),
            "timsbench_delta_vs_base": round(float(canon_summ["by_dataset"]["timsbench_plant_standards"]["m7_weighted_delta"]), 5),
            "h_top1": round(float(canon_summ["H_top1_overall"]), 6),
            "h_top1_count": int(canon_summ["H_top1_count"]),
            "np_bal_m7": np_matched["variants"]["balanced_np"]["m7_cand"],
            "np_bal_delta_vs_base": np_matched["variants"]["balanced_np"]["delta_vs_base"],
            "np_pool637_m7": np_matched["variants"]["pooled_np_637"]["m7_cand"],
            "np_pool637_delta_vs_base": np_matched["variants"]["pooled_np_637"]["delta_vs_base"],
            "np_enveda_delta_vs_base": np_matched["variants"]["enveda_np"]["delta_vs_base"],
            "np_timsbench_delta_vs_base": np_matched["variants"]["timsbench_np"]["delta_vs_base"],
            "np3a_bal_cand": np3a_res["balanced_cand_mrr"],
            "np3b_bal_cand": np3b_res["balanced_cand_mrr"],
            "np3a_by_cohort": np3a_res["by_cohort"],
            "np3b_by_cohort": np3b_res["by_cohort"],
            "diagnostics": diag,
            "np3_diag": {"3a": d3a, "3b": d3b},
        },
        "_arrays": {"cmrr": cmrr, "cr1": cr1, "np3a": np3a_mrr, "np3b": np3b_mrr},
    }


def _make_hybrid_synthetic_neural_w26b(
    full_pairs: pd.DataFrame,
    ref_pw_df: pd.DataFrame,
    src_caches: Sequence[pd.DataFrame],
    top30_meta: pd.DataFrame,
) -> pd.DataFrame:
    """0-CU dry-run neural score table using REAL verified W19A/W20C/W23B/W24B scores on cached rows
    and deterministic synthetic scores ONLY on net-new rows (ZERO 3A->3B AnaCross copy!)."""
    key_cols = ["dataset", "molecule_id", "smiles"]
    meta_u = top30_meta.drop_duplicates(subset=key_cols, keep="first")[
        key_cols + ["raw_ens4", "raw_h1", "is_answer"]
    ]
    df = full_pairs[
        key_cols + [
            "comp_key", "formula_key", "mol_idx",
            "in_k25_q4_3a", "in_k25_q4_3b", "in_3a", "in_3b",
            "in_pw_cache", "has_cached_anacross_3a", "has_cached_anacross_3b",
        ]
    ].merge(
        meta_u, on=key_cols, how="left", validate="one_to_one"
    ).merge(
        ref_pw_df[key_cols + list(P2S.POINTWISE_COLS)], on=key_cols, how="left", validate="one_to_one"
    )

    a3a_map: dict[tuple[str, str, str], float] = {}
    a3b_map: dict[tuple[str, str, str], float] = {}
    for src_df in src_caches:
        m3a = src_df["in_3a"].astype(bool) & np.isfinite(src_df["anacross_3a"].to_numpy(dtype=np.float64))
        for r in src_df.loc[m3a, ["dataset", "molecule_id", "smiles", "anacross_3a"]].itertuples(index=False):
            a3a_map[(str(r.dataset), str(r.molecule_id), str(r.smiles))] = float(r.anacross_3a)
        m3b = src_df["in_3b"].astype(bool) & np.isfinite(src_df["anacross_3b"].to_numpy(dtype=np.float64))
        for r in src_df.loc[m3b, ["dataset", "molecule_id", "smiles", "anacross_3b"]].itertuples(index=False):
            a3b_map[(str(r.dataset), str(r.molecule_id), str(r.smiles))] = float(r.anacross_3b)

    rng = np.random.default_rng(20261213)
    miss_pw = ~df["in_pw_cache"].astype(bool).to_numpy()
    n_m = int(miss_pw.sum())
    ans_all = df["is_answer"].fillna(False).to_numpy(dtype=np.float64)
    if n_m > 0:
        ans_m = ans_all[miss_pw]
        e4_m = np.nan_to_num(df.loc[miss_pw, "raw_ens4"].to_numpy(dtype=np.float64), nan=0.35)
        for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B"):
            df.loc[miss_pw, k] = (e4_m + rng.normal(0.0, 0.015, n_m)).astype(np.float32)
        df.loc[miss_pw, "rk_mean"] = np.mean([df.loc[miss_pw, k].to_numpy() for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")], axis=0).astype(np.float32)
        g2 = np.clip(0.25 + 0.35 * ans_m + 0.25 * e4_m + rng.normal(0.0, 0.08, n_m), 0.0, 1.0).astype(np.float32)
        fi = np.clip(0.22 + 0.32 * ans_m + 0.22 * e4_m + rng.normal(0.0, 0.09, n_m), 0.0, 1.0).astype(np.float32)
        df.loc[miss_pw, "g2_hybrid"] = g2
        df.loc[miss_pw, "g2_cos"] = g2
        df.loc[miss_pw, "g2_ent"] = g2
        df.loc[miss_pw, "fiora_hybrid"] = fi
        df.loc[miss_pw, "fiora_entropy"] = fi
        df.loc[miss_pw, "fiora_cosine"] = fi
        df.loc[miss_pw, "fiora_n_spec"] = np.int32(3)
        df.loc[miss_pw, "flare_v1"] = (0.20 + 0.12 * ans_m + rng.normal(0.0, 0.04, n_m)).astype(np.float32)
        df.loc[miss_pw, "flare_v2"] = (0.22 + 0.14 * ans_m + rng.normal(0.0, 0.04, n_m)).astype(np.float32)
        df.loc[miss_pw, "w13_h2"] = (0.15 + 0.10 * ans_m + rng.normal(0.0, 0.04, n_m)).astype(np.float32)
        df.loc[miss_pw, "w13_h1"] = np.nan_to_num(df.loc[miss_pw, "raw_h1"].to_numpy(dtype=np.float32), nan=0.0)

    syn_a3a = (0.50 * ans_all + rng.normal(0.0, 0.4, len(df))).astype(np.float32)
    syn_a3b = (0.25 * ans_all + rng.normal(0.0, 0.4, len(df))).astype(np.float32)
    out_a3a = np.full(len(df), np.nan, dtype=np.float32)
    out_a3b = np.full(len(df), np.nan, dtype=np.float32)
    for i, r in enumerate(df.itertuples(index=False)):
        k = (str(r.dataset), str(r.molecule_id), str(r.smiles))
        if bool(r.in_3a):
            out_a3a[i] = np.float32(a3a_map[k]) if (bool(r.has_cached_anacross_3a) and k in a3a_map) else syn_a3a[i]
        if bool(r.in_3b):
            out_a3b[i] = np.float32(a3b_map[k]) if (bool(r.has_cached_anacross_3b) and k in a3b_map) else syn_a3b[i]
    df["anacross_3a"] = out_a3a
    df["anacross_3b"] = out_a3b
    df["anacross_k25_3a"] = np.where(df["in_k25_q4_3a"].astype(bool).to_numpy(), out_a3a, np.float32(np.nan))
    df["anacross_k25_3b"] = np.where(df["in_k25_q4_3b"].astype(bool).to_numpy(), out_a3b, np.float32(np.nan))
    df["g2_fiora_14"] = (0.86 * df["g2_hybrid"].fillna(0.0) + 0.14 * df["fiora_hybrid"].fillna(0.0)).astype(np.float32)
    df["comb_v2_fiora"] = (
        4.654318 * (
            0.201548 * df["rk_mean"].fillna(0.0) / 0.066721
            + 0.374135 * df["g2_fiora_14"] / 0.113369
            + 0.181710 * df["flare_v1"].fillna(0.0) / 0.045764
            + 0.242607 * df["flare_v2"].fillna(0.0) / 0.039133
        )
    ).astype(np.float32)
    return df.drop(columns=["raw_ens4", "raw_h1", "is_answer"])


def _build_mitm_luts(
    sname: str,
    cand_df: pd.DataFrame,
    neural_df: pd.DataFrame,
    queries_df: pd.DataFrame,
    uniq_folds: list[str],
    *,
    anacross_3a_col: str = "anacross_3a",
    anacross_3b_col: str = "anacross_3b",
    monotone_tier: bool = False,
) -> dict[str, Any]:
    cdf = cand_df.copy()
    cdf["log1p_npar_t01"] = np.log1p(np.maximum((cdf["n_par_t0"] + cdf["n_par_t1"]).to_numpy(dtype=np.float64), 0.0))
    cdf["any_vng67_f"] = cdf["any_vng67"].astype(np.float64)
    cdf["is_mitm_lib_f"] = cdf["is_mitm_lib"].astype(np.float64)
    ndf = neural_df.copy()
    ndf["anacross_3a"] = ndf[anacross_3a_col]
    ndf["anacross_3b"] = ndf[anacross_3b_col]
    fcols = W26B_MITM_MONO_FEAT_COLS if monotone_tier else W26B_MITM_FEAT_COLS
    res = W20C_E._build_system_luts(sname, cdf, ndf, queries_df, fcols, uniq_folds)
    for w_list in list(res["weights_cond"].values()) + [res["weights_regime_blind_base"]]:
        if isinstance(w_list, dict):
            for v in w_list.values():
                if isinstance(v, list):
                    assert all(float(x) >= 0.0 for x in v), f"Negative Stage-2 weight in {sname}: {v}"
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--top25-q4-parquet", type=Path, default=WORK_DIR / f"top25_q4_{P2B.CONFIG_NAME}_dev23.parquet")
    ap.add_argument("--top30-q5-parquet", type=Path, default=WORK_DIR / f"top30_q5_{P2B.CONFIG_NAME}_dev23.parquet")
    ap.add_argument("--cache-manifest", type=Path, default=DEFAULT_CACHE_MANIFEST)
    ap.add_argument("--neural-parquet", type=Path, default=WORK_DIR / "top30_neural_scores_dev23.parquet")
    ap.add_argument("--delta-parquet", type=Path, default=WORK_DIR / "delta_pointwise_scores.parquet")
    ap.add_argument("--anacross-parquet", type=Path, default=WORK_DIR / "full_top30_anacross_scores.parquet")
    ap.add_argument("--dry-run-synthetic", action="store_true", default=False)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.time()
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest = P2B.load_cache_manifest(args.cache_manifest)

    queries_p = P2B.verify_manifest_file(manifest, "queries_dev23")
    w19a_n_p = P2B.verify_manifest_file(manifest, "w19a_neural_cache")
    w20c_n_p = P2B.verify_manifest_file(manifest, "w20c_neural_cache")
    w20c_c_p = P2B.verify_manifest_file(manifest, "w20c_top25_5b")
    w23b_n_p = P2B.verify_manifest_file(manifest, "w23b_neural_cache")
    w24b_n_p = P2B.verify_manifest_file(manifest, "w24b_neural_cache")
    w24b_c_p = P2B.verify_manifest_file(manifest, "w24b_top25_u2")
    bs_p = P2B.verify_manifest_file(manifest, "boardsim_0501_w22b_cache")
    np_p = P2B.verify_manifest_file(manifest, "np_class3_0501_w22b_cache")

    queries_df = pd.read_parquet(queries_p).sort_values(["dataset", "molecule_id"], kind="mergesort").reset_index(drop=True)
    BAD.assert_no_casmi(queries_df["dataset"].astype(str).unique().tolist())
    assert set(queries_df["board_split"].astype(str)) == {"dev_2_3"}
    uniq_folds = sorted(queries_df["fold"].astype(str).unique().tolist())

    w19a_neural_raw = pd.read_parquet(w19a_n_p)
    w20c_top25 = pd.read_parquet(w20c_c_p)
    w20c_neural_raw = pd.read_parquet(w20c_n_p)
    w23b_neural_raw = pd.read_parquet(w23b_n_p)
    w24b_top25 = pd.read_parquet(w24b_c_p)
    w24b_neural_raw = pd.read_parquet(w24b_n_p)
    top25_q4_mitm = pd.read_parquet(args.top25_q4_parquet)
    top30_q5_mitm = pd.read_parquet(args.top30_q5_parquet)

    if args.dry_run_synthetic:
        log("[DRY-RUN SYNTHETIC] Reusing REAL verified W19A/W20C/W23B/W24B scores on cached rows + synthetic on net-new (0 CU)...")
        ref_pw, _ = P2S._load_verified_pointwise_reference(args.cache_manifest)
        full_pairs = pd.read_parquet(PACK_DIR / "full_top30_pairs.parquet")
        union_meta = pd.concat([top30_q5_mitm, top25_q4_mitm], ignore_index=True)
        w26b_neural_raw = _make_hybrid_synthetic_neural_w26b(
            full_pairs, ref_pw, [w24b_neural_raw, w23b_neural_raw, w20c_neural_raw, w19a_neural_raw], union_meta
        )
        n_boot = min(200, int(args.n_boot))
        out_p = args.out_json or (WORK_DIR / "phase2_coupled_boardsim_dryrun.json")
    else:
        if not args.neural_parquet.is_file():
            if args.delta_parquet.is_file() and args.anacross_parquet.is_file():
                P2S.verify_and_merge_scores(
                    PACK_DIR, args.delta_parquet, args.anacross_parquet, args.cache_manifest, args.neural_parquet
                )
            else:
                raise FileNotFoundError(
                    f"Missing merged {args.neural_parquet} (and delta {args.delta_parquet}). "
                    "Run Colab GPU scoring or pass --dry-run-synthetic for 0-CU check."
                )
        w26b_neural_raw = pd.read_parquet(args.neural_parquet)
        n_boot = int(args.n_boot)
        out_p = args.out_json or (RES_DIR / "phase2_coupled_boardsim_report.json")

    log("Building exact DB shortlist neural anchors (sp_cv2_fiora + DB scale stats)...")
    db_anc = PU.build_db_neural_anchors()
    anchors, key_to_cv2, db_max_cv2, cv2_cfg = db_anc["anchors"], db_anc["key_to_cv2"], db_anc["db_max_cv2"], db_anc["cv2_cfg"]

    w20c_neural = W20C_E._attach_db_aligned_score(w20c_neural_raw, anchors, cv2_cfg)
    w24b_neural = W20C_E._attach_db_aligned_score(w24b_neural_raw, anchors, cv2_cfg)
    w26b_neural = W20C_E._attach_db_aligned_score(w26b_neural_raw, anchors, cv2_cfg)

    systems: dict[str, dict[str, Any]] = {
        "w20c_5b": W20C_E._build_system_luts("w20c_5b", w20c_top25, w20c_neural, queries_df, W20C_E.W20C_5B_FEAT_COLS, uniq_folds),
        "w24b_u2": W24B_E._build_u2_luts(w24b_top25, w24b_neural, queries_df, uniq_folds, monotone_tier=False),
        "w26b_mitm_k25q4": _build_mitm_luts(
            "w26b_mitm_k25q4", top25_q4_mitm, w26b_neural, queries_df, uniq_folds,
            anacross_3a_col="anacross_k25_3a", anacross_3b_col="anacross_k25_3b", monotone_tier=False,
        ),
        "w26b_mitm_k30q5": _build_mitm_luts(
            "w26b_mitm_k30q5", top30_q5_mitm, w26b_neural, queries_df, uniq_folds,
            anacross_3a_col="anacross_3a", anacross_3b_col="anacross_3b", monotone_tier=False,
        ),
        "w26b_mitm_k25q4_mono": _build_mitm_luts(
            "w26b_mitm_k25q4_mono", top25_q4_mitm, w26b_neural, queries_df, uniq_folds,
            anacross_3a_col="anacross_k25_3a", anacross_3b_col="anacross_k25_3b", monotone_tier=True,
        ),
    }
    standalone_all = {
        sname: {
            "weights_cond": sinfo["weights_cond"],
            "weights_regime_blind_base": sinfo["weights_regime_blind_base"],
            "nested_cond_oof": sinfo["nested_cond_oof"]["standalone"],
            "regime_blind_oof": sinfo["regime_blind_oof"]["standalone"],
        }
        for sname, sinfo in systems.items()
    }

    for sname, sinfo in systems.items():
        for proto in ("nested_cond_oof", "regime_blind_oof"):
            s3a = sinfo[proto]["standalone"]["3a"]
            s3b = sinfo[proto]["standalone"]["3b"]
            log(
                f"  [Standalone {sname:20s} | {proto:16s}] "
                f"3A: ALL={s3a['overall_dev_2_3']['mrr_at_25']:.4f}/R25={s3a['overall_dev_2_3']['recall_at_25']:.3f} "
                f"NP637={s3a['np_637_pooled']['mrr_at_25']:.4f} (Ev={s3a['enveda_natural_products']['mrr_at_25']:.4f} "
                f"TB={s3a['timsbench_plant_standards']['mrr_at_25']:.4f} COCO={s3a['gnps_timstof_coconut']['mrr_at_25']:.4f} "
                f"Ana={s3a['gnps_timstof_np_analog']['mrr_at_25']:.4f}) | "
                f"3B: ALL={s3b['overall_dev_2_3']['mrr_at_25']:.4f}/R25={s3b['overall_dev_2_3']['recall_at_25']:.3f} "
                f"NP637={s3b['np_637_pooled']['mrr_at_25']:.4f} (Ev={s3b['enveda_natural_products']['mrr_at_25']:.4f} "
                f"TB={s3b['timsbench_plant_standards']['mrr_at_25']:.4f} COCO={s3b['gnps_timstof_coconut']['mrr_at_25']:.4f} "
                f"Ana={s3b['gnps_timstof_np_analog']['mrr_at_25']:.4f})"
            )

    bs = json.loads(bs_p.read_text(encoding="utf-8"))
    np_bs = json.loads(np_p.read_text(encoding="utf-8"))
    obs = bs["obs"]
    m7_weights = bs["m7_weights"]
    presets = make_c1_sensitivity_presets(m7_weights)
    strata_arr = np.asarray([str(o["stratum"]) for o in obs], dtype=object)

    base_data: dict[str, dict[str, Any]] = {}
    for bname in ("base_0501_w22b", "base_0501"):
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
        np_c3 = W19A_E.build_real_np_class3_records(np_bs, bname, key_to_cv2, db_max_cv2)
        for st_key in ("np_3a", "np_3b"):
            for rec in np_c3[st_key]:
                k2c = key_to_cv2.get((rec["dataset"], rec["molecule_id"]), {})
                rec["db_top25_n"] = [float(k2c.get(k, float("nan"))) for k in rec["top25_keys"][:25]]
                rec["shortlist_set"] = frozenset(rec["shortlist_keys"])
                rec["truth_set"] = frozenset(rec["truth_keys"])
        base_data[bname] = {
            "arm_rows": arm_rows,
            "base_mrr": base_mrr,
            "base_r1": base_r1,
            "db_vec_obs": db_vec_obs,
            "np_c3": np_c3,
            "base_canon_by_st": {st: float(base_mrr[strata_arr == st].mean()) for st in m7_weights},
        }

    # Evaluate BOTH legacy W24B placement policies AND newly merged W26C `sufmax` two-pointer placement policies!
    policy_specs = [
        # Legacy W24B policies (apples-to-apples vs w22b + w24b)
        ("k1_r2r3_t30_k25__regime_blind", "legacy", "keep1", "regime_blind_oof"),
        ("cal_r1_shipped_t9_lg60__regime_blind", "legacy", "cal_r1_t9_lg60", "regime_blind_oof"),
        ("cal_r1_nested_oof__regime_blind", "legacy", "cal_r1_nested_oof", "regime_blind_oof"),
        # Newly merged W26C `sufmax` policies (apples-to-apples vs main flagship `w22b + w24b + w26c`!)
        ("sufmax_k1_fixed__regime_blind", "sufmax", "sufmax_k1_fixed", "regime_blind_oof"),
        ("sufmax_k1_nested_oof__regime_blind", "sufmax", "sufmax_k1_nested_oof", "regime_blind_oof"),
        ("sufmax_t30_fixed__regime_blind", "sufmax", "sufmax_t30_fixed", "regime_blind_oof"),
        ("sufmax_t30_nested_oof__regime_blind", "sufmax", "sufmax_t30_nested_oof", "regime_blind_oof"),
        ("sufmax_t20_fixed__regime_blind", "sufmax", "sufmax_t20_fixed", "regime_blind_oof"),
        ("sufmax_t20_nested_oof__regime_blind", "sufmax", "sufmax_t20_nested_oof", "regime_blind_oof"),
        # Also nested_cond_oof diagnostics on the primary policies
        ("sufmax_t30_fixed__nested_cond", "sufmax", "sufmax_t30_fixed", "nested_cond_oof"),
        ("sufmax_t20_fixed__nested_cond", "sufmax", "sufmax_t20_fixed", "nested_cond_oof"),
        ("sufmax_t30_nested_oof__nested_cond", "sufmax", "sufmax_t30_nested_oof", "nested_cond_oof"),
    ]

    cand_systems = ("w26b_mitm_k25q4", "w26b_mitm_k30q5", "w26b_mitm_k25q4_mono")
    coupled_report: dict[str, Any] = {}
    phase2_gates: dict[str, Any] = {}
    for bname in ("base_0501_w22b", "base_0501"):
        bd = base_data[bname]
        coupled_report[bname] = {}
        phase2_gates[bname] = {}
        ref_arrs: dict[str, dict[str, dict[str, np.ndarray]]] = {"w20c_5b": {}, "w24b_u2": {}}
        log(f"\n=== Coupled Strict Nested-OOF Evaluation on `{bname}` (n_boot={n_boot:,}) ===")
        for sname in ("w20c_5b", "w24b_u2", *cand_systems):
            coupled_report[bname][sname] = {}
            for pname, pkind, pmode, proto in policy_specs:
                luts = systems[sname][proto]
                if pkind == "legacy":
                    ev = W24B_E._eval_policy_oof(
                        pmode, obs, bd, luts["in_luts"], luts["out_luts"], m7_weights, presets, n_boot=n_boot
                    )
                else:
                    ev = _eval_sufmax_policy_oof(
                        pmode, obs, bd, luts["in_luts"], luts["out_luts"], m7_weights, presets, n_boot=n_boot
                    )
                entry = dict(ev["summary"])
                if sname in ref_arrs:
                    ref_arrs[sname][pname] = ev["_arrays"]
                if sname in cand_systems:
                    vs_w20c = W20C_E._paired_vs_w19a(ev["_arrays"], ref_arrs["w20c_5b"][pname], obs, bd, m7_weights, n_boot=n_boot)
                    vs_w24b = W20C_E._paired_vs_w19a(ev["_arrays"], ref_arrs["w24b_u2"][pname], obs, bd, m7_weights, n_boot=n_boot)
                    res_c = PU._make_bac_result_dict(ev["_arrays"]["cmrr"], obs, profile=sname)
                    res_24 = PU._make_bac_result_dict(ref_arrs["w24b_u2"][pname]["cmrr"], obs, profile="w24b_u2")
                    m6_24 = BAC.compute_expected_board_mrr(res_c, res_24, weight_presets=presets, n_boot=n_boot, seed=BAC.BASE_SEED)["presets"]["m6_sub1_calibrated"]
                    entry["vs_w20c_5b_same_policy"] = {k.replace("_vs_w19a", "_vs_w20c_5b"): v for k, v in vs_w20c.items()}
                    entry["vs_w24b_u2_same_policy"] = {
                        **{k.replace("_vs_w19a", "_vs_w24b_u2"): v for k, v in vs_w24b.items()},
                        "m6_sub1_delta_vs_w24b_u2": round(float(m6_24["delta"]), 5),
                        "m6_sub1_ci95_vs_w24b_u2": [round(float(m6_24["ci_lo"]), 5), round(float(m6_24["ci_hi"]), 5)],
                    }
                    if sname in ("w26b_mitm_k25q4", "w26b_mitm_k30q5"):
                        v24 = entry["vs_w24b_u2_same_policy"]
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
                        phase2_gates[bname].setdefault(sname, {})[pname] = gates
                coupled_report[bname][sname][pname] = entry
                vs24_s = ""
                if sname in cand_systems:
                    v24 = entry["vs_w24b_u2_same_policy"]
                    vs24_s = (
                        f" | vs_w24b: m7={v24['canon_delta_vs_w24b_u2']:+.5f} {v24['canon_ci95_vs_w24b_u2']} "
                        f"m6={v24['m6_sub1_delta_vs_w24b_u2']:+.5f} NP637={v24['np_pool637_delta_vs_w24b_u2']:+.5f}"
                    )
                log(
                    f"  [{sname:20s}] {pname:38s} | m7={entry['canon_m7']:.5f} ({entry['canon_delta_vs_base']:+.5f}) "
                    f"m6={entry['m6_sub1_delta_vs_base']:+.5f} | NP637={entry['np_pool637_delta_vs_base']:+.5f} | "
                    f"Ev={entry['enveda_delta_vs_base']:+.4f} TB={entry['timsbench_delta_vs_base']:+.4f} H1={entry['h_top1']:.4f}{vs24_s}"
                )

    report = {
        "schema_version": "w26b_phase2_coupled_boardsim/v2",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": P2B.CONFIG_NAME,
        "top25_q4_parquet": str(args.top25_q4_parquet),
        "top25_q4_parquet_sha256": P2B.sha256_file(args.top25_q4_parquet),
        "top30_q5_parquet": str(args.top30_q5_parquet),
        "top30_q5_parquet_sha256": P2B.sha256_file(args.top30_q5_parquet),
        "dry_run_synthetic": bool(args.dry_run_synthetic),
        "n_boot": int(n_boot),
        "strict_nested_oof": True,
        "includes_w26c_sufmax_flagship_policies": True,
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "cache_manifest_sha256": P2B.sha256_file(args.cache_manifest),
        "systems_evaluated": list(systems.keys()),
        "standalone_phase2": standalone_all,
        "coupled_boardsim": coupled_report,
        "phase2_keep_gates": phase2_gates,
        "total_seconds": round(time.time() - t0, 2),
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(f"Saved {out_p} in {report['total_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
