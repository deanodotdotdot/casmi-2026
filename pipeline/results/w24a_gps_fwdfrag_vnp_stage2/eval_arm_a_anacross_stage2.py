#!/usr/bin/env python3
"""Wave 24A Arm A (0.0 CU): AnaCross-Aware & Multi-Verifier Agreement Stage-2 Reranking
and Placement on top of Shipped Day-3 Flagship `w22b + w20c` (`0.51194` KEEP1 / `0.51350` cal_r1).

Zero GPU compute (0.0 CU), zero extra production runtime (`F7-AnaCross`, `GLACIER v2`,
`FIORA-timsTOF v2`, `W13-C1` are already computed in `pipeline/isomer_rank/mass_vnp.py`).
Zero CASMI reads, zero `sealed_1_3` reads, zero `final_slice_t1.txt` overlap, zero `pickle`.

Strict scientific protocol:
  - All Stage-2 reranking weights strictly `>= 0`, `0%` prior shrinkage, regime-blind 5-fold OOF
    (outer weights fit on `base` folds `!= f`, applied identically to `base`, `3a`, `3b`;
    inner 4-fold OOF weights fit on `folds not in {f_out, f_in}` for zero 2nd-order leak).
  - Evaluates BOTH fixed-parameter principled rules AND strict nested 5-fold OOF placement
    selection for BOTH `KEEP1` (`H_top1 == 0.0000` unconditionally asserted) AND `cal_r1`.
  - Reports exact paired deltas & cluster-paired 95% CIs (`n_boot=2000`) vs BOTH `w22b` alone
    AND shipped `w22b + w20c`, across `m7_probes`, C1-sensitivity presets, all 5 strata,
    `Enveda`, `TIMS Bench`, and real `637-NP` Class 3A/3B.
"""
from __future__ import annotations

import argparse
from collections import Counter
import datetime
import hashlib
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
from pipeline.results.w20c_mass_vnp_v2 import eval_w20c_cal_r1_oof as CAL_R1  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import phase2_eval_coupled_boardsim as W20C_E  # noqa: E402
from pipeline.results.w22b_lib_promotion_guard.eval_boardsim_oof import (  # noqa: E402
    make_c1_sensitivity_presets,
)
from pipeline.results.w23b_mass_vnp_v3_reach import upgrade0_w22b_w20c_synergy as U0  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
W20C_CACHE_DIR = Path("/home/dean/mass-spec-w20c-mass-vnp-v2/build/w20c_mass_vnp_v2")
W23B_CACHE_DIR = Path("/home/dean/mass-spec-w23b-mass-vnp-v3-reach/build/w23b_mass_vnp_v3_reach")

# Hash-pinned read-only upstream caches (fail closed on mismatch)
PINNED_SHA256_PREFIX: dict[Path, str] = {
    W20C_CACHE_DIR / "top25_5b_dev23.parquet": "42301b7d5e291b31",
    W20C_CACHE_DIR / "top25_neural_scores_dev23.parquet": "9ea32e62073077f0",
    W20C_CACHE_DIR / "queries_dev23.parquet": "f4a81a31cc798d36",
    W23B_CACHE_DIR / "boardsim_0501_w22b_cache.json": "12bf48b538988f31",
    W23B_CACHE_DIR / "np_class3_0501_w22b_cache.json": "e1b7d7286ab0329e",
}

LIB_GATE = 0.80
ANA_CLIP_LO = -2.0
ANA_CLIP_HI = 3.0

# Training-fold guardrails for strict nested 5-fold OOF placement selection
GUARD_MAX_H_TOP1 = 0.0005
GUARD_MIN_ENVEDA_DELTA = -0.0002
GUARD_MIN_TIMS_DELTA = -1e-6
GUARD_MIN_C1_DELTA = -0.0002

# Stage-2 reranking feature sets (every column computed in production `mass_vnp.py` at 0.0s extra!)
FEAT_R0_W20C_5B: list[str] = list(W20C_E.W20C_5B_FEAT_COLS)
FEAT_R1A_ZG2_ZFI: list[str] = FEAT_R0_W20C_5B + ["z_g2", "z_fiora"]
FEAT_R1C_ZG2_ZFI_ANA: list[str] = FEAT_R0_W20C_5B + ["z_g2", "z_fiora", "ana_clip", "ana_pos"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def verify_pinned_inputs() -> dict[str, str]:
    verified: dict[str, str] = {}
    for p, pref in PINNED_SHA256_PREFIX.items():
        if not p.is_file():
            raise FileNotFoundError(f"Missing required read-only cache: {p}")
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if not sha.startswith(pref):
            raise RuntimeError(f"SHA-256 mismatch for {p}: got {sha[:16]}, expected {pref}")
        verified[p.name] = sha
    return verified


def place_anacross_aware(
    db_top25_keys: Sequence[str],
    db_top25_neural: Sequence[float],
    virtual_cands: Sequence[Mapping[str, Any]],
    *,
    mode: str,  # "k1" | "cal_r1"
    lib_max: float,
    lib_gate: float = LIB_GATE,
    r1_lib_gate: float = 0.60,
    db_shortlist_keys: set[str] | frozenset[str] | None = None,
    score_key: str = "score_p2_oof",
    neural_key: str = "s_neural_virt",
    top_k: int = 25,
    tau1: float = 9.0,
    ps1_min: float = 0.0,
    k2: int = 2,
    tau2: float = 3.0,
    k3: int = 1,
    tau3: float = 3.0,
    alpha_ana: float = 0.0,
    alpha_ana_r1: float | None = None,
    ana_veto: float = -1e9,
    ana_veto_r1: float | None = None,
    ana_lo: float = ANA_CLIP_LO,
    ana_hi: float = ANA_CLIP_HI,
) -> tuple[list[str], dict[str, Any]]:
    """AnaCross-aware tiered placement (`KEEP1` or `cal_r1`) with exact parity to `mass_vnp.py`
    when `alpha_ana == 0.0`, `alpha_ana_r1 == 0.0`, `ana_veto <= -1e8`.

    Effective margin (monotone non-decreasing in positive spectral evidence, `alpha_ana >= 0`):
      `m_eff(vc, slot) = (s_neural_virt(vc) - db_neural[slot]) + alpha_ana * clip(ana(vc), ana_lo, ana_hi)`
      subject to optional `ana(vc) >= ana_veto` whenever `ana(vc)` is finite (NaN treated as neutral `0.0`).
    """
    if alpha_ana < 0.0:
        raise ValueError(f"alpha_ana must be >= 0 (positive spectral evidence rule), got {alpha_ana}")
    eff_aa_r1 = float(alpha_ana if alpha_ana_r1 is None else alpha_ana_r1)
    if eff_aa_r1 < 0.0:
        raise ValueError(f"alpha_ana_r1 must be >= 0, got {eff_aa_r1}")
    eff_av_r1 = float(ana_veto if ana_veto_r1 is None else ana_veto_r1)

    base_keys = [str(k) for k in db_top25_keys[:top_k]]
    if lib_max >= lib_gate or not virtual_cands or not base_keys:
        return base_keys, {"n_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0, "lib_gated": bool(lib_max >= lib_gate)}

    excl = set(base_keys)
    if db_shortlist_keys is not None:
        excl = excl | set(db_shortlist_keys)

    elig: list[Mapping[str, Any]] = []
    seen_v: set[str] = set()
    for vc in sorted(virtual_cands, key=lambda c: float(c.get(score_key, -1e9)), reverse=True):
        ck = str(vc["comp_key"])
        if ck in excl or ck in seen_v:
            continue
        seen_v.add(ck)
        elig.append(vc)
    if not elig:
        return base_keys, {"n_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0, "lib_gated": False}

    n_db = len(base_keys)
    db_n = [float(db_top25_neural[i]) if i < len(db_top25_neural) else float("nan") for i in range(n_db)]

    def _eff_margin(vc: Mapping[str, Any], slot_i: int, aa: float, av: float) -> float:
        vn = float(vc.get(neural_key, float("nan")))
        dn = db_n[slot_i] if slot_i < n_db else float("nan")
        if not (math.isfinite(vn) and math.isfinite(dn)):
            return float("-inf")
        ana = float(vc.get("ana_cond", float("nan")))
        if math.isfinite(ana) and ana < av:
            return float("-inf")
        m = vn - dn
        if aa > 0.0 and math.isfinite(ana):
            m += aa * max(float(ana_lo), min(float(ana_hi), ana))
        return m

    fire_r1 = False
    if mode == "cal_r1" and float(lib_max) < float(r1_lib_gate):
        v0 = elig[0]
        v0_ps = max(float(v0.get("ps_modcos", 0.0)), float(v0.get("batch_ps_modcos", 0.0)))
        if v0_ps >= float(ps1_min) and _eff_margin(v0, 0, eff_aa_r1, eff_av_r1) >= float(tau1):
            fire_r1 = True

    if fire_r1:
        v0_ck = str(elig[0]["comp_key"])
        rem_elig = elig[1:]
        eff_k2 = max(0, int(k2) - 1)
    else:
        v0_ck = None
        rem_elig = elig
        eff_k2 = int(k2)

    before_slot: dict[int, list[str]] = {}
    used_idx: set[int] = set()
    n_r2 = 0
    n_r3 = 0

    if eff_k2 > 0 and n_db >= 2 and math.isfinite(db_n[1]):
        for vi, vc in enumerate(rem_elig):
            if n_r2 >= eff_k2:
                break
            if _eff_margin(vc, 1, float(alpha_ana), float(ana_veto)) >= float(tau2):
                before_slot.setdefault(1, []).append(str(vc["comp_key"]))
                used_idx.add(vi)
                n_r2 += 1
            elif n_r2 == 0:
                break

    if int(k3) > 0 and n_db >= 3 and math.isfinite(db_n[2]):
        for vi, vc in enumerate(rem_elig):
            if n_r3 >= int(k3):
                break
            if vi in used_idx:
                continue
            if _eff_margin(vc, 2, float(alpha_ana), float(ana_veto)) >= float(tau3):
                before_slot.setdefault(2, []).append(str(vc["comp_key"]))
                used_idx.add(vi)
                n_r3 += 1

    if (not fire_r1) and (not used_idx):
        return base_keys, {"n_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0, "lib_gated": False}

    out: list[str] = [v0_ck] if fire_r1 and v0_ck is not None else []
    for i, db_k in enumerate(base_keys):
        if i > 0 and i in before_slot:
            out.extend(before_slot[i])
        out.append(db_k)
        if len(out) >= top_k:
            break
    final_keys = out[:top_k]
    assert len(final_keys) <= top_k
    assert len(final_keys) == len(set(final_keys)), "Duplicate comp_key in place_anacross_aware!"
    if mode == "k1":
        assert not fire_r1 and final_keys[0] == base_keys[0], "KEEP1 Rank-1 lock violated!"
    return final_keys, {
        "n_inserted": int(fire_r1) + n_r2 + n_r3,
        "n_r1": int(fire_r1),
        "n_r2": n_r2,
        "n_r3": n_r3,
        "lib_gated": False,
    }


def prepare_stage2_subframes(
    top25_5b: pd.DataFrame,
    w20c_neural: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Build per-condition (`base`, `3a`, `3b`) Stage-2 feature tables with exact 0-CU columns."""
    join_cols = [
        "dataset", "molecule_id", "smiles",
        "rk_mean", "g2_hybrid", "fiora_hybrid", "fiora_entropy", "g2_fiora_14",
        "flare_v1", "flare_v2", "w13_h2", "w13_h1",
        "anacross_3a", "anacross_3b", "comb_v2_fiora", "s_neural_virt",
    ]
    merged = top25_5b.merge(w20c_neural[join_cols], on=["dataset", "molecule_id", "smiles"], how="left", validate="many_to_one")
    n_miss = int(merged["s_neural_virt"].isna().sum())
    assert n_miss == 0, f"{n_miss} rows missing neural scores!"

    merged["anacross_cond"] = np.where(
        merged["condition"].astype(str) == "3b",
        merged["anacross_3b"].to_numpy(dtype=np.float64),
        merged["anacross_3a"].to_numpy(dtype=np.float64),
    )
    ana_f = np.nan_to_num(merged["anacross_cond"].to_numpy(dtype=np.float64), nan=0.0)
    merged["ana_pos"] = np.maximum(ana_f, 0.0)
    merged["ana_clip"] = np.clip(ana_f, -2.0, 4.0)
    merged["log1p_npar"] = np.log1p(np.maximum(merged["n_par"].to_numpy(dtype=np.float64), 0.0))
    merged["log1p_npar_t0"] = np.log1p(np.maximum(merged["n_par_t0"].to_numpy(dtype=np.float64), 0.0))
    merged["log1p_npar_t1"] = np.log1p(np.maximum(merged["n_par_t1"].to_numpy(dtype=np.float64), 0.0))
    merged["log1p_npar_e1"] = np.log1p(np.maximum(merged["n_par_e1"].to_numpy(dtype=np.float64), 0.0))
    merged["any_t0_f"] = merged["any_t0"].astype(np.float64)
    merged["log1p_npar_e3"] = np.log1p(np.maximum(merged["n_par_e3"].to_numpy(dtype=np.float64), 0.0))
    merged["any_1step_f"] = merged["any_1step"].astype(np.float64)

    sub_by: dict[str, pd.DataFrame] = {}
    for cond in ("base", "3a", "3b"):
        sub = merged[merged["condition"] == cond].copy().reset_index(drop=True)
        q_int = sub["query_idx"].to_numpy(dtype=np.int64)
        for src, dst in (
            ("s_neural_virt", "z_cv2"),
            ("w13_h2", "z_w13_h2"),
            ("w13_h1", "z_w13_h1"),
            ("anacross_cond", "z_ana"),
            ("g2_hybrid", "z_g2"),
            ("fiora_hybrid", "z_fiora"),
        ):
            sub[dst] = W19A_E._zscore_within_group(sub[src].to_numpy(dtype=np.float64), q_int)
        sub_by[cond] = sub
    return sub_by


def build_regime_blind_luts(
    name: str,
    sub_by: Mapping[str, pd.DataFrame],
    queries_df: pd.DataFrame,
    feat_cols: Sequence[str],
    uniq_folds: Sequence[str],
    *,
    l2: float = 1e-2,
) -> dict[str, Any]:
    """Strict 5-fold regime-blind OOF (`outer` weights fit on `base` folds `!= f`,
    `inner` weights fit strictly on `base` folds not in `{f_out, f_in}`; all weights `>= 0`)."""
    sub_b = sub_by["base"]
    X_b = np.nan_to_num(sub_b[list(feat_cols)].to_numpy(dtype=np.float64), nan=0.0)
    fit_b = W19A_E.fit_strict_nested_oof_scores(
        X_b,
        sub_b["is_answer"].to_numpy(dtype=bool),
        sub_b["query_idx"].to_numpy(dtype=np.int64),
        sub_b["fold"].astype(str).to_numpy(),
        l2=l2,
    )
    w_outer = {f: np.asarray(fit_b["outer_weights"][f], dtype=np.float64) for f in uniq_folds}
    for f, wv in w_outer.items():
        assert bool(np.all(wv >= -1e-12)), f"[{name}] negative weight in fold {f}: {wv}"

    q_grps_b = W19A_E._pregroup_queries(
        sub_b["is_answer"].to_numpy(dtype=bool),
        sub_b["query_idx"].to_numpy(dtype=np.int64),
        sub_b["fold"].astype(str).to_numpy(),
    )
    w_inner: dict[tuple[str, str], np.ndarray] = {}
    for f_out in uniq_folds:
        for f_in in uniq_folds:
            if f_in == f_out:
                continue
            tr_in = [(rr, al) for qf, rr, al in q_grps_b if qf != f_out and qf != f_in]
            w_in = W19A_E._fit_nonneg_weights_on_groups(X_b, tr_in, l2=l2)
            assert bool(np.all(w_in >= -1e-12)), f"[{name}] negative inner weight ({f_out},{f_in})"
            w_inner[(f_out, f_in)] = w_in

    out_luts: dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]] = {f: {} for f in uniq_folds}
    in_luts: dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]] = {f: {} for f in uniq_folds}
    sa_rep: dict[str, Any] = {}
    sa_mrr_vec: dict[str, np.ndarray] = {}

    for cond in ("base", "3a", "3b"):
        sub = sub_by[cond]
        X = np.nan_to_num(sub[list(feat_cols)].to_numpy(dtype=np.float64), nan=0.0)
        fc = sub["fold"].astype(str).to_numpy()
        sc_o = np.zeros(len(sub), dtype=np.float64)
        for f_out in uniq_folds:
            m_te = fc == f_out
            if m_te.any():
                sc_o[m_te] = X[m_te] @ w_outer[f_out]

        if cond in ("3a", "3b"):
            se = sub.copy()
            se["_sc"] = sc_o
            sa_rep[cond], sa_mrr_vec[cond] = W20C_E._standalone_metrics_w20c(se, "_sc", queries_df)

        ds_c = sub["dataset"].astype(str).to_numpy()
        mid_c = sub["molecule_id"].astype(str).to_numpy()
        ck_c = sub["comp_key"].astype(str).to_numpy()
        sn_c = sub["s_neural_virt"].to_numpy(dtype=np.float64)
        ps_c = sub["ps_modcos"].to_numpy(dtype=np.float64)
        bps_c = sub["batch_ps_modcos"].to_numpy(dtype=np.float64)
        ana_c = sub["anacross_cond"].to_numpy(dtype=np.float64)

        for f_out in uniq_folds:
            te_r = np.flatnonzero(fc == f_out)
            if len(te_r):
                df_te = pd.DataFrame({
                    "ds": ds_c[te_r], "mid": mid_c[te_r], "ck": ck_c[te_r],
                    "sc": sc_o[te_r], "sn": sn_c[te_r], "ps": ps_c[te_r],
                    "bps": bps_c[te_r], "ana": ana_c[te_r],
                }).sort_values(["ds", "mid", "sc"], ascending=[True, True, False], kind="mergesort")
                for (dk, mk), grp in df_te.groupby(["ds", "mid"], sort=False):
                    out_luts[f_out][(cond, str(dk), str(mk))] = [
                        {
                            "comp_key": str(r.ck), "score_p2_oof": float(r.sc),
                            "s_neural_virt": float(r.sn), "ps_modcos": float(r.ps),
                            "batch_ps_modcos": float(r.bps), "ana_cond": float(r.ana),
                        }
                        for r in grp.itertuples(index=False)
                    ]

            tr_r = np.flatnonzero(fc != f_out)
            if len(tr_r):
                sc_in = np.zeros(len(tr_r), dtype=np.float64)
                fc_tr = fc[tr_r]
                for f_in in uniq_folds:
                    if f_in == f_out:
                        continue
                    m_in = fc_tr == f_in
                    if m_in.any():
                        sc_in[m_in] = X[tr_r[m_in]] @ w_inner[(f_out, f_in)]
                df_tr = pd.DataFrame({
                    "ds": ds_c[tr_r], "mid": mid_c[tr_r], "ck": ck_c[tr_r],
                    "sc": sc_in, "sn": sn_c[tr_r], "ps": ps_c[tr_r],
                    "bps": bps_c[tr_r], "ana": ana_c[tr_r],
                }).sort_values(["ds", "mid", "sc"], ascending=[True, True, False], kind="mergesort")
                for (dk, mk), grp in df_tr.groupby(["ds", "mid"], sort=False):
                    in_luts[f_out][(cond, str(dk), str(mk))] = [
                        {
                            "comp_key": str(r.ck), "score_p2_oof": float(r.sc),
                            "s_neural_virt": float(r.sn), "ps_modcos": float(r.ps),
                            "batch_ps_modcos": float(r.bps), "ana_cond": float(r.ana),
                        }
                        for r in grp.itertuples(index=False)
                    ]

    w_mat = np.stack([w_outer[f] for f in uniq_folds], axis=0)
    w_mean = {c: round(float(v), 5) for c, v in zip(feat_cols, w_mat.mean(axis=0))}
    w_std = {c: round(float(v), 5) for c, v in zip(feat_cols, w_mat.std(axis=0))}
    return {
        "name": name,
        "feat_cols": list(feat_cols),
        "outer_weights": fit_b["outer_weights"],
        "mean_weights": w_mean,
        "std_weights": w_std,
        "out_luts": out_luts,
        "in_luts": in_luts,
        "standalone": sa_rep,
        "sa_mrr": sa_mrr_vec,
    }


def eval_policy_nested_or_fixed(
    *,
    name: str,
    mode: str,  # "k1" | "cal_r1"
    grid: Sequence[Mapping[str, Any]],
    obs: Sequence[Mapping[str, Any]],
    arm_rows: Sequence[Mapping[str, Any]],
    db_vec_obs: Sequence[Sequence[float]],
    np3a_recs: Sequence[Mapping[str, Any]],
    np3b_recs: Sequence[Mapping[str, Any]],
    in_luts: Mapping[str, Mapping],
    out_luts: Mapping[str, Mapping],
    m7_weights: Mapping[str, float],
) -> dict[str, Any]:
    """Evaluate a fixed policy (`len(grid) == 1`) or strict nested 5-fold OOF policy
    (`len(grid) > 1`, selecting params inside each 4-fold training split via `in_luts`
    subject to strict H_top1 / Enveda / TIMS / C1 guardrails)."""
    n_obs = len(obs)
    folds = np.asarray([str(o["fold"]) for o in obs], dtype=object)
    strata = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    ds_arr = np.asarray([str(o["dataset"]) for o in obs], dtype=object)
    uniq_folds = sorted(set(folds.tolist()))
    f_3a = np.asarray([str(r["fold"]) for r in np3a_recs], dtype=object)
    f_3b = np.asarray([str(r["fold"]) for r in np3b_recs], dtype=object)

    obs_sl = [frozenset(ar["shortlist_keys"]) for ar in arm_rows]
    obs_ts = [frozenset(om["truth_keys"]) for om in obs]
    obs_lk = [(PU.STRATUM_TO_VIRT_COND[str(om["stratum"])], str(om["dataset"]), str(om["molecule_id"])) for om in obs]
    obs_lm = [float(ar["lib_max"]) for ar in arm_rows]
    obs_t25 = [ar["top25_keys"] for ar in arm_rows]
    base_mrr = np.asarray([float(ar["base_mrr"]) for ar in arm_rows], dtype=np.float64)
    base_r1 = np.asarray([bool(ar["top25_keys"] and ar["top25_keys"][0] in ts) for ar, ts in zip(arm_rows, obs_ts)], dtype=bool)

    def _eval_obs(indices: np.ndarray, lut: Mapping, prm: Mapping[str, Any]):
        mrrs = np.zeros(len(indices), dtype=np.float64)
        r1s = np.zeros(len(indices), dtype=bool)
        d = {"n_obs_inserted": 0, "n_inserted_total": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0}
        for j, idx in enumerate(indices.tolist()):
            lm = obs_lm[idx]
            if lm >= LIB_GATE:
                mrrs[j] = base_mrr[idx]
                r1s[j] = base_r1[idx]
                continue
            vc = lut.get(obs_lk[idx], ())
            if not vc:
                mrrs[j] = base_mrr[idx]
                r1s[j] = base_r1[idx]
                continue
            fk, info = place_anacross_aware(
                obs_t25[idx],
                db_vec_obs[idx],
                vc,
                mode=mode,
                lib_max=lm,
                lib_gate=LIB_GATE,
                r1_lib_gate=float(prm.get("r1_lib_gate", 0.60)),
                db_shortlist_keys=obs_sl[idx],
                tau1=float(prm.get("tau1", 9.0)),
                ps1_min=float(prm.get("ps1_min", 0.0)),
                k2=int(prm.get("k2", 2)),
                tau2=float(prm.get("tau2", 3.0)),
                k3=int(prm.get("k3", 1)),
                tau3=float(prm.get("tau3", 3.0)),
                alpha_ana=float(prm.get("alpha_ana", 0.0)),
                alpha_ana_r1=prm.get("alpha_ana_r1", None),
                ana_veto=float(prm.get("ana_veto", -1e9)),
                ana_veto_r1=prm.get("ana_veto_r1", None),
            )
            mrrs[j] = PU.mrr_at_k(fk, obs_ts[idx], k=25)
            r1s[j] = bool(fk and fk[0] in obs_ts[idx])
            if info["n_inserted"] > 0:
                d["n_obs_inserted"] += 1
                d["n_inserted_total"] += int(info["n_inserted"])
                d["n_r1"] += int(info["n_r1"])
                d["n_r2"] += int(info["n_r2"])
                d["n_r3"] += int(info["n_r3"])
        return mrrs, r1s, d

    def _eval_np(recs: Sequence[Mapping], indices: np.ndarray, vcond: str, lut: Mapping, prm: Mapping[str, Any]):
        mrrs = np.zeros(len(indices), dtype=np.float64)
        d = {"n_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0}
        for j, idx in enumerate(indices.tolist()):
            rec = recs[idx]
            lm = float(rec["lib_max"])
            if lm >= LIB_GATE:
                mrrs[j] = float(rec["base_mrr"])
                continue
            vc = lut.get((vcond, str(rec["dataset"]), str(rec["molecule_id"])), ())
            if not vc:
                mrrs[j] = float(rec["base_mrr"])
                continue
            fk, info = place_anacross_aware(
                rec["top25_keys"],
                rec["db_top25_n"],
                vc,
                mode=mode,
                lib_max=lm,
                lib_gate=LIB_GATE,
                r1_lib_gate=float(prm.get("r1_lib_gate", 0.60)),
                db_shortlist_keys=rec["shortlist_set"],
                tau1=float(prm.get("tau1", 9.0)),
                ps1_min=float(prm.get("ps1_min", 0.0)),
                k2=int(prm.get("k2", 2)),
                tau2=float(prm.get("tau2", 3.0)),
                k3=int(prm.get("k3", 1)),
                tau3=float(prm.get("tau3", 3.0)),
                alpha_ana=float(prm.get("alpha_ana", 0.0)),
                alpha_ana_r1=prm.get("alpha_ana_r1", None),
                ana_veto=float(prm.get("ana_veto", -1e9)),
                ana_veto_r1=prm.get("ana_veto_r1", None),
            )
            mrrs[j] = PU.mrr_at_k(fk, rec["truth_set"], k=25)
            if info["n_inserted"] > 0:
                d["n_inserted"] += 1
                d["n_r1"] += int(info["n_r1"])
                d["n_r2"] += int(info["n_r2"])
                d["n_r3"] += int(info["n_r3"])
        return mrrs, d

    def _m7_ds_delta(v_arr: np.ndarray, b_arr: np.ndarray, st_arr: np.ndarray, ds_mask: np.ndarray) -> float:
        wsum = 0.0
        dc = 0.0
        for st in BAC.STRATA:
            ms = ds_mask & (st_arr == st)
            if not ms.any():
                continue
            w = float(m7_weights.get(st, 0.0))
            wsum += w
            dc += w * float(v_arr[ms].mean() - b_arr[ms].mean())
        return dc / max(wsum, 1e-12) if wsum > 0.0 else 0.0

    cmrr = np.zeros(n_obs, dtype=np.float64)
    cr1 = np.zeros(n_obs, dtype=bool)
    np3a_mrr = np.zeros(len(np3a_recs), dtype=np.float64)
    np3b_mrr = np.zeros(len(np3b_recs), dtype=np.float64)
    picked: dict[str, dict[str, Any]] = {}
    agg_d = {"n_obs_inserted": 0, "n_inserted_total": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0}
    d3a = {"n_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0}
    d3b = {"n_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0}

    for f in uniq_folds:
        tr_idx = np.flatnonzero(folds != f)
        te_idx = np.flatnonzero(folds == f)
        te_3a = np.flatnonzero(f_3a == f)
        te_3b = np.flatnonzero(f_3b == f)
        if len(grid) == 1:
            best_prm = dict(grid[0])
            train_diag = dict(best_prm)
        else:
            in_lut = in_luts[f]
            tr_st = strata[tr_idx]
            tr_ds = ds_arr[tr_idx]
            tr_base = base_mrr[tr_idx]
            tr_br1 = base_r1[tr_idx]
            ev_m = tr_ds == "enveda_natural_products"
            tb_m = tr_ds == "timsbench_plant_standards"
            c1_m = tr_st == "Class1_twins"
            ok_cands: list[tuple[float, float, float, float, dict[str, Any]]] = []
            for prm in grid:
                v_tr, r1_tr, d_tr = _eval_obs(tr_idx, in_lut, prm)
                h1_cnt = int(np.sum(tr_br1 & (~r1_tr)))
                h1_rate = h1_cnt / float(len(tr_idx))
                if h1_rate > GUARD_MAX_H_TOP1 + 1e-12:
                    continue
                ev_d = _m7_ds_delta(v_tr, tr_base, tr_st, ev_m)
                tb_d = _m7_ds_delta(v_tr, tr_base, tr_st, tb_m)
                c1_d = float(v_tr[c1_m].mean() - tr_base[c1_m].mean()) if c1_m.any() else 0.0
                if ev_d < GUARD_MIN_ENVEDA_DELTA:
                    continue
                if tb_d < GUARD_MIN_TIMS_DELTA:
                    continue
                if c1_d < GUARD_MIN_C1_DELTA:
                    continue
                sc = W19A_E._m7_on_slice(v_tr, tr_st, m7_weights)
                ok_cands.append((
                    round(sc, 8),
                    -h1_rate,
                    -float(prm.get("r1_lib_gate", 0.60)),
                    float(prm.get("tau1", 9.0)) + float(prm.get("tau2", 3.0)),
                    {
                        **dict(prm),
                        "train_m7": round(float(sc), 6),
                        "train_h_top1": round(h1_rate, 6),
                        "train_h_top1_count": h1_cnt,
                        "train_ev_d": round(ev_d, 6),
                        "train_tb_d": round(tb_d, 6),
                        "train_c1_d": round(c1_d, 6),
                        "train_n_r1": int(d_tr["n_r1"]),
                    },
                ))
            if not ok_cands:
                # Conservative fallback to baseline grid[0]
                best_prm = dict(grid[0])
                train_diag = {**best_prm, "fallback": True}
            else:
                ok_cands.sort(key=lambda t: (t[0], t[1], t[2], t[3]), reverse=True)
                train_diag = ok_cands[0][4]
                best_prm = {k: v for k, v in train_diag.items() if not k.startswith("train_")}
        picked[f] = train_diag

        m_te, r1_te, dt = _eval_obs(te_idx, out_luts[f], best_prm)
        cmrr[te_idx] = m_te
        cr1[te_idx] = r1_te
        for k in agg_d:
            agg_d[k] += dt[k]

        m3a, d3a_f = _eval_np(np3a_recs, te_3a, "3a", out_luts[f], best_prm)
        np3a_mrr[te_3a] = m3a
        for k in d3a:
            d3a[k] += d3a_f[k]

        m3b, d3b_f = _eval_np(np3b_recs, te_3b, "3b", out_luts[f], best_prm)
        np3b_mrr[te_3b] = m3b
        for k in d3b:
            d3b[k] += d3b_f[k]

    if mode == "k1":
        h1_total = int(np.sum(base_r1 & (~cr1)))
        assert h1_total == 0, f"[{name}] KEEP1 violated H_top1 == 0: {h1_total}"

    return {
        "name": name,
        "mode": mode,
        "cmrr": cmrr,
        "cr1": cr1,
        "np3a": np3a_mrr,
        "np3b": np3b_mrr,
        "diag": agg_d,
        "np3_diag": {"3a": d3a, "3b": d3b},
        "picked_by_fold": picked,
    }


def summarize_vs_ref(
    cand: Mapping[str, Any],
    ref: Mapping[str, Any],
    obs: Sequence[Mapping[str, Any]],
    presets: Mapping[str, Mapping[str, float]],
    np3a_base_recs: Sequence[Mapping[str, Any]],
    np3b_base_recs: Sequence[Mapping[str, Any]],
    c_3a: np.ndarray,
    c_3b: np.ndarray,
    ref_canon_by_st: Mapping[str, float],
    *,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Summarize `cand` paired against `ref` with exact cluster-paired 95% CIs."""
    res = U0._summarize_against_ref(
        cand, ref, obs, presets, np3a_base_recs, np3b_base_recs, c_3a, c_3b, ref_canon_by_st, n_boot=n_boot,
    )
    # Also attach per-cohort NP-637 deltas vs ref (paired)
    np3a_d = cand["np3a"] - ref["np3a"]
    np3b_d = cand["np3b"] - ref["np3b"]
    np_vs_ref: dict[str, Any] = {}
    for cond_tag, arr_d, coh_arr in (("3a", np3a_d, c_3a), ("3b", np3b_d, c_3b)):
        by_c = {}
        for ck in W19A_E.NP_COHORTS:
            m = coh_arr == ck
            by_c[ck] = round(float(arr_d[m].mean()), 5) if m.any() else 0.0
        np_vs_ref[cond_tag] = {
            "pooled_delta_vs_ref": round(float(arr_d.mean()), 5),
            "balanced_delta_vs_ref": round(float(np.mean(list(by_c.values()))), 5),
            "by_cohort_delta_vs_ref": by_c,
        }
    res["np637_vs_ref"] = np_vs_ref
    if "picked_by_fold" in cand:
        res["picked_by_fold"] = cand["picked_by_fold"]
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out-json", type=Path, default=RES_DIR / "arm_a_anacross_stage2_report.json")
    args = ap.parse_args()

    t0 = time.time()
    BAD.assert_no_casmi([])
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    verified_shas = verify_pinned_inputs()
    log("Verified all 5 pinned read-only cache SHA-256 prefixes.")

    bs = json.loads((W23B_CACHE_DIR / "boardsim_0501_w22b_cache.json").read_text(encoding="utf-8"))
    np_bs = json.loads((W23B_CACHE_DIR / "np_class3_0501_w22b_cache.json").read_text(encoding="utf-8"))
    obs = bs["obs"]
    m7_w = bs["m7_weights"]
    presets = make_c1_sensitivity_presets(m7_w)
    strata = np.asarray([str(o["stratum"]) for o in obs], dtype=object)

    arows_w22b = bs["arms"]["base_0501_w22b"]
    queries_df = pd.read_parquet(W20C_CACHE_DIR / "queries_dev23.parquet")
    uniq_folds = sorted(queries_df["fold"].astype(str).unique().tolist())
    top25_5b = pd.read_parquet(W20C_CACHE_DIR / "top25_5b_dev23.parquet")
    w20c_neural_raw = pd.read_parquet(W20C_CACHE_DIR / "top25_neural_scores_dev23.parquet")

    log("Building exact DB neural anchors (`PU.build_db_neural_anchors`)...")
    db_anc = PU.build_db_neural_anchors()
    k2c = db_anc["key_to_cv2"]
    w20c_neural = W20C_E._attach_db_aligned_score(w20c_neural_raw, db_anc["anchors"], db_anc["cv2_cfg"])

    db_vec_obs = [
        [float(k2c.get((str(o["dataset"]), str(o["molecule_id"])), {}).get(k, float("nan"))) for k in r["top25_keys"][:25]]
        for o, r in zip(obs, arows_w22b)
    ]
    np_c3_w22b = U0._build_np_recs(np_bs, "base_0501_w22b", k2c, db_anc["db_max_cv2"])
    np3a_recs = np_c3_w22b["np_3a"]
    np3b_recs = np_c3_w22b["np_3b"]
    c_3a = np.asarray([str(r["cohort"]) for r in np3a_recs], dtype=object)
    c_3b = np.asarray([str(r["cohort"]) for r in np3b_recs], dtype=object)

    # Pure w22b base reference object
    base_w22b_ev = {
        "name": "base_w22b",
        "cmrr": np.asarray([float(r["base_mrr"]) for r in arows_w22b], dtype=np.float64),
        "cr1": np.asarray([bool(r["top25_keys"] and r["top25_keys"][0] in set(o["truth_keys"])) for o, r in zip(obs, arows_w22b)], dtype=bool),
        "np3a": np.asarray([float(r["base_mrr"]) for r in np3a_recs], dtype=np.float64),
        "np3b": np.asarray([float(r["base_mrr"]) for r in np3b_recs], dtype=np.float64),
        "diag": {},
        "np3_diag": {"3a": {}, "3b": {}},
    }

    log("Fitting strict regime-blind 5-fold OOF Stage-2 rerankers (R0, R1a, R1c)...")
    sub_by = prepare_stage2_subframes(top25_5b, w20c_neural)
    rerankers = {
        "R0_w20c_5b": build_regime_blind_luts("R0_w20c_5b", sub_by, queries_df, FEAT_R0_W20C_5B, uniq_folds),
        "R1a_zg2_zfi": build_regime_blind_luts("R1a_zg2_zfi", sub_by, queries_df, FEAT_R1A_ZG2_ZFI, uniq_folds),
        "R1c_zg2_zfi_ana": build_regime_blind_luts("R1c_zg2_zfi_ana", sub_by, queries_df, FEAT_R1C_ZG2_ZFI_ANA, uniq_folds),
    }

    # Coarse principled grids for strict nested 5-fold OOF placement
    grid_k1_ana = [
        {"tau2": 3.0, "tau3": 3.0, "alpha_ana": 0.0, "ana_veto": -1e9},
        {"tau2": 3.0, "tau3": 3.0, "alpha_ana": 0.0, "ana_veto": 0.0},
        {"tau2": 3.5, "tau3": 3.5, "alpha_ana": 1.0, "ana_veto": 0.0},
        {"tau2": 4.0, "tau3": 4.0, "alpha_ana": 1.25, "ana_veto": 0.0},
        {"tau2": 4.0, "tau3": 4.0, "alpha_ana": 1.5, "ana_veto": 0.0},
        {"tau2": 4.5, "tau3": 4.5, "alpha_ana": 1.5, "ana_veto": 0.0},
    ]
    grid_calr1_base = [
        {"tau1": t1, "r1_lib_gate": lg, "tau2": 3.0, "tau3": 3.0, "alpha_ana": 0.0, "ana_veto": -1e9}
        for t1 in (6.0, 7.0, 8.0, 9.0, 1e6)
        for lg in (0.60, 0.70)
    ]
    grid_calr1_ana = [
        {"tau1": t1, "r1_lib_gate": lg, "tau2": t23, "tau3": t23, "alpha_ana": aa, "alpha_ana_r1": aa_r1, "ana_veto": av, "ana_veto_r1": av}
        for (aa, t23, av) in ((0.0, 3.0, -1e9), (0.0, 3.0, 0.0), (1.0, 3.5, 0.0), (1.5, 4.0, 0.0), (1.5, 4.5, 0.0))
        for t1 in (7.0, 8.0, 9.0, 10.0, 1e6)
        for lg in (0.60,)
        for aa_r1 in (0.0, aa)
    ]
    # Deduplicate grid_calr1_ana preserving order
    seen_g = set()
    grid_calr1_ana_dedup = []
    for g in grid_calr1_ana:
        key = tuple(sorted(g.items()))
        if key not in seen_g:
            seen_g.add(key)
            grid_calr1_ana_dedup.append(g)

    # Define all Arm A systems to evaluate
    arm_specs: list[tuple[str, str, str, list[dict[str, Any]]]] = [
        # --- Shipped references (`w22b + w20c`) ---
        ("REF_w22b_w20c_k1", "R0_w20c_5b", "k1", [{"tau2": 3.0, "tau3": 3.0}]),
        ("REF_w22b_w20c_calr1_fixed", "R0_w20c_5b", "cal_r1", [{"tau1": 9.0, "r1_lib_gate": 0.60, "tau2": 3.0, "tau3": 3.0}]),
        ("REF_w22b_w20c_calr1_nested_oof", "R0_w20c_5b", "cal_r1", grid_calr1_base),

        # --- Arm A KEEP1 (`H_top1 == 0.0000` strictly!) ---
        ("A1_R0_k1_anaVeto0", "R0_w20c_5b", "k1", [{"tau2": 3.0, "tau3": 3.0, "ana_veto": 0.0}]),
        ("A2_R0_k1_a1.5_t4.0_v0", "R0_w20c_5b", "k1", [{"tau2": 4.0, "tau3": 4.0, "alpha_ana": 1.5, "ana_veto": 0.0}]),
        ("A3_R1a_k1_std", "R1a_zg2_zfi", "k1", [{"tau2": 3.0, "tau3": 3.0}]),
        ("A4_R1a_k1_anaVeto0", "R1a_zg2_zfi", "k1", [{"tau2": 3.0, "tau3": 3.0, "ana_veto": 0.0}]),
        ("A5_R1a_k1_a1.25_t4.0_v0", "R1a_zg2_zfi", "k1", [{"tau2": 4.0, "tau3": 4.0, "alpha_ana": 1.25, "ana_veto": 0.0}]),
        ("A6_R1a_k1_a1.5_t4.0_v0", "R1a_zg2_zfi", "k1", [{"tau2": 4.0, "tau3": 4.0, "alpha_ana": 1.5, "ana_veto": 0.0}]),
        ("A7_R1a_k1_a1.5_t4.5_v0", "R1a_zg2_zfi", "k1", [{"tau2": 4.5, "tau3": 4.5, "alpha_ana": 1.5, "ana_veto": 0.0}]),
        ("A8_R1a_k1_nested_oof", "R1a_zg2_zfi", "k1", grid_k1_ana),
        ("A9_R1c_k1_std", "R1c_zg2_zfi_ana", "k1", [{"tau2": 3.0, "tau3": 3.0}]),
        ("A10_R1c_k1_a1.5_t4.0_v0", "R1c_zg2_zfi_ana", "k1", [{"tau2": 4.0, "tau3": 4.0, "alpha_ana": 1.5, "ana_veto": 0.0}]),

        # --- Arm A cal_r1 (fixed & strict nested 5-fold OOF!) ---
        ("B1_R0_calr1_anaVeto0", "R0_w20c_5b", "cal_r1", [{"tau1": 9.0, "r1_lib_gate": 0.60, "tau2": 3.0, "tau3": 3.0, "ana_veto": 0.0, "ana_veto_r1": 0.0}]),
        ("B2_R0_calr1_a1.5_t9_t4_v0", "R0_w20c_5b", "cal_r1", [{"tau1": 9.0, "r1_lib_gate": 0.60, "tau2": 4.0, "tau3": 4.0, "alpha_ana": 1.5, "alpha_ana_r1": 1.5, "ana_veto": 0.0, "ana_veto_r1": 0.0}]),
        ("B3_R1a_calr1_std", "R1a_zg2_zfi", "cal_r1", [{"tau1": 9.0, "r1_lib_gate": 0.60, "tau2": 3.0, "tau3": 3.0}]),
        ("B4_R1a_calr1_anaVeto0", "R1a_zg2_zfi", "cal_r1", [{"tau1": 9.0, "r1_lib_gate": 0.60, "tau2": 3.0, "tau3": 3.0, "ana_veto": 0.0, "ana_veto_r1": 0.0}]),
        ("B5_R1a_calr1_a1.5_t9_t4_v0_r1plain", "R1a_zg2_zfi", "cal_r1", [{"tau1": 9.0, "r1_lib_gate": 0.60, "tau2": 4.0, "tau3": 4.0, "alpha_ana": 1.5, "alpha_ana_r1": 0.0, "ana_veto": 0.0, "ana_veto_r1": 0.0}]),
        ("B6_R1a_calr1_a1.5_t9_t4_v0", "R1a_zg2_zfi", "cal_r1", [{"tau1": 9.0, "r1_lib_gate": 0.60, "tau2": 4.0, "tau3": 4.0, "alpha_ana": 1.5, "alpha_ana_r1": 1.5, "ana_veto": 0.0, "ana_veto_r1": 0.0}]),
        ("B7_R1a_calr1_a1.25_t9_t4_v0", "R1a_zg2_zfi", "cal_r1", [{"tau1": 9.0, "r1_lib_gate": 0.60, "tau2": 4.0, "tau3": 4.0, "alpha_ana": 1.25, "alpha_ana_r1": 1.25, "ana_veto": 0.0, "ana_veto_r1": 0.0}]),
        ("B8_R1a_calr1_a1.5_t9_t4.5_v0", "R1a_zg2_zfi", "cal_r1", [{"tau1": 9.0, "r1_lib_gate": 0.60, "tau2": 4.5, "tau3": 4.5, "alpha_ana": 1.5, "alpha_ana_r1": 1.5, "ana_veto": 0.0, "ana_veto_r1": 0.0}]),
        ("B9_R1a_calr1_nested_oof", "R1a_zg2_zfi", "cal_r1", grid_calr1_ana_dedup),
        ("B10_R1c_calr1_std", "R1c_zg2_zfi_ana", "cal_r1", [{"tau1": 9.0, "r1_lib_gate": 0.60, "tau2": 3.0, "tau3": 3.0}]),
        ("B11_R1c_calr1_nested_oof", "R1c_zg2_zfi_ana", "cal_r1", grid_calr1_ana_dedup),
    ]

    evals: dict[str, dict[str, Any]] = {}
    for aname, rk_key, mode, grid in arm_specs:
        rk = rerankers[rk_key]
        evals[aname] = eval_policy_nested_or_fixed(
            name=aname,
            mode=mode,
            grid=grid,
            obs=obs,
            arm_rows=arows_w22b,
            db_vec_obs=db_vec_obs,
            np3a_recs=np3a_recs,
            np3b_recs=np3b_recs,
            in_luts=rk["in_luts"],
            out_luts=rk["out_luts"],
            m7_weights=m7_w,
        )

    # Hard parity assertions against published W23B Upgrade 0 (`w22b + w20c`) numbers!
    ref_k1 = evals["REF_w22b_w20c_k1"]
    ref_r1_fix = evals["REF_w22b_w20c_calr1_fixed"]
    ref_r1_oof = evals["REF_w22b_w20c_calr1_nested_oof"]

    m7_ref_k1 = W19A_E._m7_on_slice(ref_k1["cmrr"], strata, m7_w)
    m7_ref_r1_fix = W19A_E._m7_on_slice(ref_r1_fix["cmrr"], strata, m7_w)
    m7_ref_r1_oof = W19A_E._m7_on_slice(ref_r1_oof["cmrr"], strata, m7_w)
    assert abs(m7_ref_k1 - 0.51194) < 2e-5, f"REF k1 mismatch: {m7_ref_k1:.5f}"
    assert abs(m7_ref_r1_fix - 0.51350) < 2e-5, f"REF cal_r1 fixed mismatch: {m7_ref_r1_fix:.5f}"
    log(f"[PARITY PASS] REF w22b+w20c: KEEP1={m7_ref_k1:.5f}, cal_r1_fixed={m7_ref_r1_fix:.5f}, cal_r1_nested_oof={m7_ref_r1_oof:.5f}")

    base_by_st = {st: float(base_w22b_ev["cmrr"][strata == st].mean()) for st in BAC.STRATA}
    ref_k1_by_st = {st: float(ref_k1["cmrr"][strata == st].mean()) for st in BAC.STRATA}
    ref_r1_fix_by_st = {st: float(ref_r1_fix["cmrr"][strata == st].mean()) for st in BAC.STRATA}
    ref_r1_oof_by_st = {st: float(ref_r1_oof["cmrr"][strata == st].mean()) for st in BAC.STRATA}

    vs_w22b: dict[str, Any] = {}
    vs_w20c_ship: dict[str, Any] = {}
    vs_w20c_nested_oof: dict[str, Any] = {}

    for aname, ev in evals.items():
        vs_w22b[aname] = summarize_vs_ref(ev, base_w22b_ev, obs, presets, np3a_recs, np3b_recs, c_3a, c_3b, base_by_st, n_boot=args.n_boot)
        if ev["mode"] == "k1":
            vs_w20c_ship[aname] = summarize_vs_ref(ev, ref_k1, obs, presets, np3a_recs, np3b_recs, c_3a, c_3b, ref_k1_by_st, n_boot=args.n_boot)
        else:
            vs_w20c_ship[aname] = summarize_vs_ref(ev, ref_r1_fix, obs, presets, np3a_recs, np3b_recs, c_3a, c_3b, ref_r1_fix_by_st, n_boot=args.n_boot)
            vs_w20c_nested_oof[aname] = summarize_vs_ref(ev, ref_r1_oof, obs, presets, np3a_recs, np3b_recs, c_3a, c_3b, ref_r1_oof_by_st, n_boot=args.n_boot)

    # Gate checks vs w22b+w20c shipped (and vs w22b base for Enveda/TIMS/C1)
    gate_table: dict[str, dict[str, Any]] = {}
    for aname in evals:
        r_ship = vs_w20c_ship[aname]
        r_base = vs_w22b[aname]
        ev_d_base = float(r_base["enveda_delta"])
        tb_d_base = float(r_base["timsbench_delta"])
        c1_d_base = float(r_base["by_stratum_delta"]["Class1_twins"])
        ev_d_ship = float(r_ship["enveda_delta"])
        tb_d_ship = float(r_ship["timsbench_delta"])
        c1_d_ship = float(r_ship["by_stratum_delta"]["Class1_twins"])
        ci_pos = bool(r_ship["ci_pos"])
        passes_safety = (
            ev_d_base >= -0.0002 and ev_d_ship >= -0.0002
            and tb_d_base >= -0.0002 and tb_d_ship >= -0.0002
            and c1_d_base >= -0.0002 and c1_d_ship >= -0.0002
            and (evals[aname]["mode"] != "k1" or int(r_base["h_top1_count"]) == 0)
        )
        gate_table[aname] = {
            "passes_safety": passes_safety,
            "ci_pos_vs_w22b_w20c": ci_pos,
            "delta_vs_w22b_w20c": r_ship["canon_delta"],
            "ci95_vs_w22b_w20c": r_ship["canon_ci95"],
            "delta_vs_w22b_w20c_nested_oof": vs_w20c_nested_oof[aname]["canon_delta"] if aname in vs_w20c_nested_oof else None,
            "ci95_vs_w22b_w20c_nested_oof": vs_w20c_nested_oof[aname]["canon_ci95"] if aname in vs_w20c_nested_oof else None,
            "ev_delta_vs_w22b": ev_d_base,
            "tb_delta_vs_w22b": tb_d_base,
            "c1_delta_vs_w22b": c1_d_base,
            "h_top1_vs_w22b": r_base["h_top1_count"],
        }

    report = {
        "schema_version": "w24a_arm_a_anacross_stage2/v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "gpu_cu_spent": 0.0,
        "n_boot": int(args.n_boot),
        "pinned_input_sha256": verified_shas,
        "rerankers": {
            k: {
                "feat_cols": v["feat_cols"],
                "mean_weights": v["mean_weights"],
                "std_weights": v["std_weights"],
                "outer_weights": v["outer_weights"],
                "standalone": v["standalone"],
            }
            for k, v in rerankers.items()
        },
        "gate_summary": gate_table,
        "systems_vs_w22b": vs_w22b,
        "systems_vs_w22b_w20c_ship": vs_w20c_ship,
        "systems_vs_w22b_w20c_nested_oof": vs_w20c_nested_oof,
        "elapsed_s": round(time.time() - t0, 2),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Print crisp summary tables
    print("\n=== ARM A (0.0 CU): STANDALONE STAGE-2 RERANKING (n=1,175, STRICT 5-FOLD REGIME-BLIND OOF) ===", flush=True)
    for rk_k, rk_v in rerankers.items():
        s3a = rk_v["standalone"]["3a"]
        s3b = rk_v["standalone"]["3b"]
        print(
            f"  {rk_k:18s} | 3A ALL={s3a['overall_dev_2_3']['mrr_at_25']:.5f} (R1={s3a['overall_dev_2_3']['recall_at_1']:.4f}, NP637={s3a['np_637_pooled']['mrr_at_25']:.5f}, Ev={s3a['enveda_natural_products']['mrr_at_25']:.4f}, TB={s3a['timsbench_plant_standards']['mrr_at_25']:.4f}) | "
            f"3B ALL={s3b['overall_dev_2_3']['mrr_at_25']:.5f} (R1={s3b['overall_dev_2_3']['recall_at_1']:.4f}, NP637={s3b['np_637_pooled']['mrr_at_25']:.5f}, Ev={s3b['enveda_natural_products']['mrr_at_25']:.4f}, TB={s3b['timsbench_plant_standards']['mrr_at_25']:.4f})",
            flush=True,
        )

    print("\n=== ARM A (0.0 CU): COUPLED boardsim_ac dev_2_3 vs w22b+w20c (20x400, n_boot=2000) ===", flush=True)
    hdr = f"{'Arm':34s} | {'m7':>7s} | {'Δw20c':>8s} | {'95% CI vs w20c':>19s} | {'C1':>7s} | {'C2A':>7s} | {'C2B':>7s} | {'C3A':>7s} | {'C3B':>7s} | {'EvΔ':>7s} | {'TBΔ':>7s} | {'NP3AΔ':>7s} | {'NP3BΔ':>7s} | {'H1':>2s} | Gate"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for aname in evals:
        rs = vs_w20c_ship[aname]
        rb = vs_w22b[aname]
        gt = gate_table[aname]
        sd = rs["by_stratum_delta"]
        ci = f"[{rs['canon_ci95'][0]:+.5f},{rs['canon_ci95'][1]:+.5f}]"
        n3a = rs["np637_vs_ref"]["3a"]["pooled_delta_vs_ref"]
        n3b = rs["np637_vs_ref"]["3b"]["pooled_delta_vs_ref"]
        gstr = "PASS" if (gt["passes_safety"] and gt["ci_pos_vs_w22b_w20c"]) else ("SAFE" if gt["passes_safety"] else "FAIL")
        print(
            f"{aname:34s} | {rs['canon_m7']:7.5f} | {rs['canon_delta']:+8.5f} | {ci:>19s} | "
            f"{sd['Class1_twins']:+7.4f} | {sd['Class2A_coconut']:+7.4f} | {sd['Class2B_unannot']:+7.4f} | "
            f"{sd['Class3A_1hop']:+7.4f} | {sd['Class3B_cluster']:+7.4f} | "
            f"{rb['enveda_delta']:+7.4f} | {rb['timsbench_delta']:+7.4f} | {n3a:+7.4f} | {n3b:+7.4f} | "
            f"{rb['h_top1_count']:2d} | {gstr}",
            flush=True,
        )

    print("\n=== STRICT NESTED 5-FOLD OOF cal_r1 vs w22b+w20c nested OOF (0.51227) ===", flush=True)
    for aname in ("REF_w22b_w20c_calr1_nested_oof", "B9_R1a_calr1_nested_oof", "B11_R1c_calr1_nested_oof"):
        ro = vs_w20c_nested_oof[aname]
        print(
            f"  {aname:34s} | m7={ro['canon_m7']:.5f} | Δoof={ro['canon_delta']:+.5f} {ro['canon_ci95']} | "
            f"picks={[(f, p.get('tau1'), p.get('alpha_ana'), p.get('alpha_ana_r1'), p.get('tau2'), p.get('ana_veto')) for f, p in ro['picked_by_fold'].items()]}",
            flush=True,
        )
    print("\n=== STRICT NESTED 5-FOLD OOF KEEP1 PICKS (A8_R1a_k1_nested_oof) ===", flush=True)
    for f, p in evals["A8_R1a_k1_nested_oof"]["picked_by_fold"].items():
        print(f"  fold {f}: alpha_ana={p.get('alpha_ana')}, tau2={p.get('tau2')}, ana_veto={p.get('ana_veto')}, train_m7={p.get('train_m7')}", flush=True)

    print(f"\nWrote {args.out_json} in {report['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
