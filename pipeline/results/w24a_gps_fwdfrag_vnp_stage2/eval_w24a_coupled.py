#!/usr/bin/env python3
"""Wave 24A Coupled Evaluator (`eval_w24a_coupled.py`): Exact `boardsim_ac dev_2_3` (`20x400`,
`m7_probes`) + Real `637-NP` Class 3A/3B Evaluation of `GPS-FwdFrag` (`Arm B`) + `AnaCross`-Aware
Stage-2 (`Arm A`) on top of Shipped Day-3 Flagship `w22b + w20c` (`0.51194` KEEP1 / `0.51350` cal_r1).

Zero CASMI reads, zero `sealed_1_3` reads, zero `final_slice_t1.txt` overlap, zero `pickle`.
All Stage-2 weights strictly `>= 0`, `0%` prior shrinkage, regime-blind 5-fold OOF + strict
nested 5-fold OOF placement selection (with zero 2nd-order fold leakage via inner 4-fold `in_luts`).

Supports:
  - `--dry-run-synthetic`: 0-CU end-to-end verification before Colab GPU using deterministic
    synthetic `GPS-FwdFrag` scores on uncached virtual pairs (clearly tagged `DRY_RUN_SYNTHETIC`).
  - `--gps-scores <parquet>`: Real post-GPU evaluation on `w20c_5b_gps_fwdfrag_m204060.parquet`.
"""
from __future__ import annotations

import argparse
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
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.paths import OUT  # noqa: E402
from pipeline.results.w19a_mass_vnp import phase2_eval_coupled_boardsim as W19A_E  # noqa: E402
from pipeline.results.w19a_mass_vnp import placement_utils as PU  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import phase2_eval_coupled_boardsim as W20C_E  # noqa: E402
from pipeline.results.w22b_lib_promotion_guard.eval_boardsim_oof import (  # noqa: E402
    make_c1_sensitivity_presets,
)
from pipeline.results.w23b_mass_vnp_v3_reach import upgrade0_w22b_w20c_synergy as U0  # noqa: E402
from pipeline.results.w24a_gps_fwdfrag_vnp_stage2 import eval_arm_a_anacross_stage2 as ARM_A  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = OUT / "w24a_gps_fwdfrag_vnp_stage2"
W20C_CACHE_DIR = ARM_A.W20C_CACHE_DIR
W23B_CACHE_DIR = ARM_A.W23B_CACHE_DIR
W20A_DEV04_GPS_PQ = Path("/home/dean/mass-spec-w20a-gps-fwdfrag/build/w20a_gps_fwdfrag/colab_out/full/dev04_scores_full_best_m204060.parquet")

LIB_GATE = 0.80
ANA_CLIP_LO = -2.0
ANA_CLIP_HI = 3.0

GPS_SCORE_COLS: tuple[str, ...] = (
    "gps_exact_cos", "gps_exact_ent", "gps_exact_hyb",
    "gps_rearr_cos", "gps_rearr_ent", "gps_rearr_hyb",
    "gps_joint", "gps_joint_ent",
)
GPS_COLS: tuple[str, ...] = (*GPS_SCORE_COLS, "gps_n_spec")

FEAT_R0: list[str] = list(ARM_A.FEAT_R0_W20C_5B)
FEAT_R1A: list[str] = list(ARM_A.FEAT_R1A_ZG2_ZFI)
FEAT_G1_W20C_GPS_JOINT: list[str] = FEAT_R0 + ["z_gps_joint"]
FEAT_G2_W20C_GPS_DUAL: list[str] = FEAT_R0 + ["z_gps_ex_ent", "z_gps_re_ent", "z_gps_joint"]
FEAT_G3_ARMA_GPS_DUAL: list[str] = FEAT_R1A + ["z_gps_ex_ent", "z_gps_re_ent", "z_gps_joint"]
FEAT_G4_ARMA_GPS_DUAL_RAW: list[str] = FEAT_G3_ARMA_GPS_DUAL + ["gps_joint_f"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _make_synthetic_gps_df(top25_5b: pd.DataFrame) -> pd.DataFrame:
    """Deterministic 0-CU synthetic `GPS-FwdFrag` score table for `--dry-run-synthetic`."""
    uniq = (
        top25_5b[["dataset", "molecule_id", "smiles", "comp_key", "is_answer"]]
        .drop_duplicates(["dataset", "molecule_id", "smiles"], keep="first")
        .sort_values(["dataset", "molecule_id", "smiles"], kind="mergesort")
        .reset_index(drop=True)
    )
    rng = np.random.default_rng(2026121224)
    n = len(uniq)
    ans = uniq["is_answer"].to_numpy(dtype=np.float64)
    ex_cos = np.clip(0.20 + 0.38 * ans + rng.normal(0.0, 0.08, n), 0.0, 1.0)
    ex_ent = np.clip(0.18 + 0.36 * ans + rng.normal(0.0, 0.08, n), 0.0, 1.0)
    ex_hyb = 0.5 * (ex_cos + ex_ent)
    re_cos = np.clip(0.16 + 0.30 * ans + rng.normal(0.0, 0.09, n), 0.0, 1.0)
    re_ent = np.clip(0.15 + 0.28 * ans + rng.normal(0.0, 0.09, n), 0.0, 1.0)
    re_hyb = 0.5 * (re_cos + re_ent)
    joint = 0.65 * ex_hyb + 0.35 * re_hyb
    joint_ent = 0.65 * ex_ent + 0.35 * re_ent
    return pd.DataFrame({
        "dataset": uniq["dataset"],
        "molecule_id": uniq["molecule_id"],
        "smiles": uniq["smiles"],
        "comp_key": uniq["comp_key"],
        "gps_exact_cos": ex_cos.astype(np.float32),
        "gps_exact_ent": ex_ent.astype(np.float32),
        "gps_exact_hyb": ex_hyb.astype(np.float32),
        "gps_rearr_cos": re_cos.astype(np.float32),
        "gps_rearr_ent": re_ent.astype(np.float32),
        "gps_rearr_hyb": re_hyb.astype(np.float32),
        "gps_joint": joint.astype(np.float32),
        "gps_joint_ent": joint_ent.astype(np.float32),
        "gps_n_spec": np.full(n, 3, dtype=np.int32),
    })


def _load_db_gps_lut() -> dict[tuple[str, str], dict[str, float]]:
    """Load audited `w20a` DB shortlist `GPS-FwdFrag` (`merge204060`) `u16_s_joint` LUT (`0.0 CU`),
    masking `u16_n_spec == 0` to `NaN` to match FIORA production semantics."""
    if not W20A_DEV04_GPS_PQ.is_file():
        return {}
    df = pq.read_table(
        W20A_DEV04_GPS_PQ, columns=["dataset", "molecule_id", "key", "u16_s_joint", "u16_n_spec"]
    ).to_pandas()
    lut: dict[tuple[str, str], dict[str, float]] = {}
    for (ds, mid), g in df.groupby(["dataset", "molecule_id"], sort=False):
        kmap: dict[str, float] = {}
        vals = np.where(
            g["u16_n_spec"].to_numpy(dtype=np.int64) > 0,
            g["u16_s_joint"].to_numpy(dtype=np.float64),
            np.nan,
        )
        for k, v in zip(g["key"].astype(str), vals):
            fv = float(v)
            if k not in kmap or (math.isfinite(fv) and (not math.isfinite(kmap[k]) or fv > kmap[k])):
                kmap[k] = fv
        lut[(str(ds), str(mid))] = kmap
    return lut


def place_w24a(
    db_top25_keys: Sequence[str],
    db_top25_neural: Sequence[float],
    db_top25_gps: Sequence[float],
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
    alpha_gps: float = 0.0,
    alpha_gps_r1: float | None = None,
    gps_veto: float = -1e9,
    pre_filtered_elig: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Unified Wave 24A placement supporting AnaCross + symmetric DB-vs-virtual GPS-FwdFrag margin.

    All evidence weights strictly `>= 0`:
      `m_eff(vc, slot) = (s_neural_virt - db_n[slot])
                         + alpha_ana * clip(ana_virt, -2, 3)
                         + alpha_gps * (gps_joint_virt - gps_joint_db[slot])`
    Exact parity with `place_anacross_aware` when `alpha_gps == 0` and `gps_veto <= -1e8`,
    and exact parity with shipped `mass_vnp.py` when `alpha_ana == 0`, `alpha_gps == 0`, `veto <= -1e8`.
    """
    if alpha_ana < 0.0 or alpha_gps < 0.0:
        raise ValueError(f"Evidence weights must be >= 0: alpha_ana={alpha_ana}, alpha_gps={alpha_gps}")
    eff_aa_r1 = float(alpha_ana if alpha_ana_r1 is None else alpha_ana_r1)
    eff_ag_r1 = float(alpha_gps if alpha_gps_r1 is None else alpha_gps_r1)
    eff_av_r1 = float(ana_veto if ana_veto_r1 is None else ana_veto_r1)
    if eff_aa_r1 < 0.0 or eff_ag_r1 < 0.0:
        raise ValueError(f"R1 evidence weights must be >= 0: aa_r1={eff_aa_r1}, ag_r1={eff_ag_r1}")

    base_keys = [str(k) for k in db_top25_keys[:top_k]]
    if lib_max >= lib_gate or not base_keys:
        return base_keys, {"n_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0, "lib_gated": bool(lib_max >= lib_gate)}

    if pre_filtered_elig is not None:
        elig = pre_filtered_elig
    else:
        if not virtual_cands:
            return base_keys, {"n_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0, "lib_gated": False}
        excl = set(base_keys)
        if db_shortlist_keys is not None:
            excl = excl | set(db_shortlist_keys)
        elig_l: list[Mapping[str, Any]] = []
        seen_v: set[str] = set()
        for vc in sorted(virtual_cands, key=lambda c: float(c.get(score_key, -1e9)), reverse=True):
            ck = str(vc["comp_key"])
            if ck in excl or ck in seen_v:
                continue
            seen_v.add(ck)
            elig_l.append(vc)
        elig = elig_l
    if not elig:
        return base_keys, {"n_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0, "lib_gated": False}

    n_db = len(base_keys)
    db_n = db_top25_neural
    db_g = db_top25_gps

    def _eff_margin(vc: Mapping[str, Any], slot_i: int, aa: float, av: float, ag: float) -> float:
        vn = float(vc.get(neural_key, float("nan")))
        dn = float(db_n[slot_i]) if slot_i < len(db_n) else float("nan")
        if not (math.isfinite(vn) and math.isfinite(dn)):
            return float("-inf")
        ana = float(vc.get("ana_cond", float("nan")))
        if math.isfinite(ana) and ana < av:
            return float("-inf")
        vg = float(vc.get("gps_joint", float("nan")))
        if math.isfinite(vg) and vg < gps_veto:
            return float("-inf")
        m = vn - dn
        if aa > 0.0 and math.isfinite(ana):
            m += aa * max(ANA_CLIP_LO, min(ANA_CLIP_HI, ana))
        if ag > 0.0 and math.isfinite(vg):
            dg = float(db_g[slot_i]) if slot_i < len(db_g) else float("nan")
            if math.isfinite(dg):
                m += ag * (vg - dg)
        return m

    fire_r1 = False
    if mode == "cal_r1" and float(lib_max) < float(r1_lib_gate):
        v0 = elig[0]
        v0_ps = max(float(v0.get("ps_modcos", 0.0)), float(v0.get("batch_ps_modcos", 0.0)))
        if v0_ps >= float(ps1_min) and _eff_margin(v0, 0, eff_aa_r1, eff_av_r1, eff_ag_r1) >= float(tau1):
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

    if eff_k2 > 0 and n_db >= 2 and math.isfinite(float(db_n[1])):
        for vi, vc in enumerate(rem_elig):
            if n_r2 >= eff_k2:
                break
            if _eff_margin(vc, 1, float(alpha_ana), float(ana_veto), float(alpha_gps)) >= float(tau2):
                before_slot.setdefault(1, []).append(str(vc["comp_key"]))
                used_idx.add(vi)
                n_r2 += 1
            elif n_r2 == 0:
                break

    if int(k3) > 0 and n_db >= 3 and math.isfinite(float(db_n[2])):
        for vi, vc in enumerate(rem_elig):
            if n_r3 >= int(k3):
                break
            if vi in used_idx:
                continue
            if _eff_margin(vc, 2, float(alpha_ana), float(ana_veto), float(alpha_gps)) >= float(tau3):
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
    assert len(final_keys) == len(set(final_keys)), "Duplicate comp_key in place_w24a!"
    if mode == "k1":
        assert not fire_r1 and final_keys[0] == base_keys[0], "KEEP1 Rank-1 lock violated!"
    return final_keys, {
        "n_inserted": int(fire_r1) + n_r2 + n_r3,
        "n_r1": int(fire_r1),
        "n_r2": n_r2,
        "n_r3": n_r3,
        "lib_gated": False,
    }


def prepare_gps_subframes(
    top25_5b: pd.DataFrame,
    w20c_neural: pd.DataFrame,
    gps_df: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    sub_by = ARM_A.prepare_stage2_subframes(top25_5b, w20c_neural)
    gps_sub = gps_df[["dataset", "molecule_id", "smiles", *GPS_COLS]].drop_duplicates(
        ["dataset", "molecule_id", "smiles"], keep="first"
    )
    out: dict[str, pd.DataFrame] = {}
    for cond, sub in sub_by.items():
        m = sub.merge(gps_sub, on=["dataset", "molecule_id", "smiles"], how="left", validate="many_to_one")
        n_miss = int(m["gps_n_spec"].isna().sum())
        assert n_miss == 0, f"[{cond}] {n_miss} rows missing GPS-FwdFrag merge rows!"
        # Opus review note #1: mask gps_n_spec == 0 to NaN (matches FIORA production semantics)
        zero_spec = m["gps_n_spec"].to_numpy(dtype=np.int64) <= 0
        if zero_spec.any():
            for sc in GPS_SCORE_COLS:
                vals = m[sc].to_numpy(dtype=np.float64).copy()
                vals[zero_spec] = np.nan
                m[sc] = vals
            log(f"  [{cond}] Masked {int(zero_spec.sum()):,}/{len(m):,} rows with gps_n_spec == 0 to NaN")
        q_int = m["query_idx"].to_numpy(dtype=np.int64)
        for src, dst in (
            ("gps_exact_hyb", "z_gps_ex_hyb"),
            ("gps_exact_ent", "z_gps_ex_ent"),
            ("gps_rearr_hyb", "z_gps_re_hyb"),
            ("gps_rearr_ent", "z_gps_re_ent"),
            ("gps_joint", "z_gps_joint"),
            ("gps_joint_ent", "z_gps_joint_ent"),
        ):
            m[dst] = W19A_E._zscore_within_group(m[src].to_numpy(dtype=np.float64), q_int)
        m["gps_joint_f"] = np.clip(np.nan_to_num(m["gps_joint"].to_numpy(dtype=np.float64), nan=0.0), 0.0, 1.0)
        out[cond] = m
    return out


def build_gps_regime_blind_luts(
    name: str,
    sub_by: Mapping[str, pd.DataFrame],
    queries_df: pd.DataFrame,
    feat_cols: Sequence[str],
    uniq_folds: Sequence[str],
    *,
    l2: float = 1e-2,
) -> dict[str, Any]:
    """Strict regime-blind 5-fold OOF (`w >= 0`), carrying `ana_cond` AND `gps_joint` in LUT dicts."""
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
            assert bool(np.all(w_in >= -1e-12))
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
        gps_c = sub["gps_joint"].to_numpy(dtype=np.float64)

        for f_out in uniq_folds:
            te_r = np.flatnonzero(fc == f_out)
            if len(te_r):
                df_te = pd.DataFrame({
                    "ds": ds_c[te_r], "mid": mid_c[te_r], "ck": ck_c[te_r],
                    "sc": sc_o[te_r], "sn": sn_c[te_r], "ps": ps_c[te_r],
                    "bps": bps_c[te_r], "ana": ana_c[te_r], "gps": gps_c[te_r],
                }).sort_values(["ds", "mid", "sc"], ascending=[True, True, False], kind="mergesort")
                for (dk, mk), grp in df_te.groupby(["ds", "mid"], sort=False):
                    out_luts[f_out][(cond, str(dk), str(mk))] = [
                        {
                            "comp_key": str(r.ck), "score_p2_oof": float(r.sc),
                            "s_neural_virt": float(r.sn), "ps_modcos": float(r.ps),
                            "batch_ps_modcos": float(r.bps), "ana_cond": float(r.ana),
                            "gps_joint": float(r.gps),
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
                    "bps": bps_c[tr_r], "ana": ana_c[tr_r], "gps": gps_c[tr_r],
                }).sort_values(["ds", "mid", "sc"], ascending=[True, True, False], kind="mergesort")
                for (dk, mk), grp in df_tr.groupby(["ds", "mid"], sort=False):
                    in_luts[f_out][(cond, str(dk), str(mk))] = [
                        {
                            "comp_key": str(r.ck), "score_p2_oof": float(r.sc),
                            "s_neural_virt": float(r.sn), "ps_modcos": float(r.ps),
                            "batch_ps_modcos": float(r.bps), "ana_cond": float(r.ana),
                            "gps_joint": float(r.gps),
                        }
                        for r in grp.itertuples(index=False)
                    ]

    w_mat = np.stack([w_outer[f] for f in uniq_folds], axis=0)
    return {
        "name": name,
        "feat_cols": list(feat_cols),
        "outer_weights": fit_b["outer_weights"],
        "mean_weights": {c: round(float(v), 5) for c, v in zip(feat_cols, w_mat.mean(axis=0))},
        "std_weights": {c: round(float(v), 5) for c, v in zip(feat_cols, w_mat.std(axis=0))},
        "out_luts": out_luts,
        "in_luts": in_luts,
        "standalone": sa_rep,
        "sa_mrr": sa_mrr_vec,
    }


def eval_w24a_policy(
    *,
    name: str,
    mode: str,
    grid: Sequence[Mapping[str, Any]],
    obs: Sequence[Mapping[str, Any]],
    arm_rows: Sequence[Mapping[str, Any]],
    db_vec_obs: Sequence[Sequence[float]],
    db_gps_obs: Sequence[Sequence[float]],
    np3a_recs: Sequence[Mapping[str, Any]],
    np3b_recs: Sequence[Mapping[str, Any]],
    in_luts: Mapping[str, Mapping],
    out_luts: Mapping[str, Mapping],
    m7_weights: Mapping[str, float],
) -> dict[str, Any]:
    """Fast pre-filtered evaluator for fixed (`len(grid)==1`) or strict nested 5-fold OOF (`len(grid)>1`)."""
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
    obs_t25 = [ar["top25_keys"][:25] for ar in arm_rows]
    base_mrr = np.asarray([float(ar["base_mrr"]) for ar in arm_rows], dtype=np.float64)
    base_r1 = np.asarray([bool(ar["top25_keys"] and ar["top25_keys"][0] in ts) for ar, ts in zip(arm_rows, obs_ts)], dtype=bool)

    def _prefilter_elig(indices: np.ndarray, lut: Mapping) -> list[list[Mapping[str, Any]] | None]:
        out_el: list[list[Mapping[str, Any]] | None] = []
        for idx in indices.tolist():
            if obs_lm[idx] >= LIB_GATE:
                out_el.append(None)
                continue
            vc = lut.get(obs_lk[idx], ())
            if not vc:
                out_el.append(None)
                continue
            excl = set(obs_t25[idx]) | obs_sl[idx]
            el = []
            seen = set()
            for c in vc:
                ck = c["comp_key"]
                if ck in excl or ck in seen:
                    continue
                seen.add(ck)
                el.append(c)
            out_el.append(el if el else None)
        return out_el

    def _eval_obs(indices: np.ndarray, pre_el: Sequence[list[Mapping[str, Any]] | None], prm: Mapping[str, Any]):
        mrrs = np.zeros(len(indices), dtype=np.float64)
        r1s = np.zeros(len(indices), dtype=bool)
        d = {"n_obs_inserted": 0, "n_inserted_total": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0}
        for j, (idx, el) in enumerate(zip(indices.tolist(), pre_el)):
            if el is None:
                mrrs[j] = base_mrr[idx]
                r1s[j] = base_r1[idx]
                continue
            fk, info = place_w24a(
                obs_t25[idx], db_vec_obs[idx], db_gps_obs[idx], (),
                mode=mode, lib_max=obs_lm[idx], lib_gate=LIB_GATE,
                r1_lib_gate=float(prm.get("r1_lib_gate", 0.60)),
                tau1=float(prm.get("tau1", 9.0)), ps1_min=float(prm.get("ps1_min", 0.0)),
                k2=int(prm.get("k2", 2)), tau2=float(prm.get("tau2", 3.0)),
                k3=int(prm.get("k3", 1)), tau3=float(prm.get("tau3", 3.0)),
                alpha_ana=float(prm.get("alpha_ana", 0.0)), alpha_ana_r1=prm.get("alpha_ana_r1", None),
                ana_veto=float(prm.get("ana_veto", -1e9)), ana_veto_r1=prm.get("ana_veto_r1", None),
                alpha_gps=float(prm.get("alpha_gps", 0.0)), alpha_gps_r1=prm.get("alpha_gps_r1", None),
                gps_veto=float(prm.get("gps_veto", -1e9)),
                pre_filtered_elig=el,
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
            fk, info = place_w24a(
                rec["top25_keys"], rec["db_top25_n"], rec["db_top25_gps"], vc,
                mode=mode, lib_max=lm, lib_gate=LIB_GATE,
                r1_lib_gate=float(prm.get("r1_lib_gate", 0.60)),
                db_shortlist_keys=rec["shortlist_set"],
                tau1=float(prm.get("tau1", 9.0)), ps1_min=float(prm.get("ps1_min", 0.0)),
                k2=int(prm.get("k2", 2)), tau2=float(prm.get("tau2", 3.0)),
                k3=int(prm.get("k3", 1)), tau3=float(prm.get("tau3", 3.0)),
                alpha_ana=float(prm.get("alpha_ana", 0.0)), alpha_ana_r1=prm.get("alpha_ana_r1", None),
                ana_veto=float(prm.get("ana_veto", -1e9)), ana_veto_r1=prm.get("ana_veto_r1", None),
                alpha_gps=float(prm.get("alpha_gps", 0.0)), alpha_gps_r1=prm.get("alpha_gps_r1", None),
                gps_veto=float(prm.get("gps_veto", -1e9)),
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
            pre_tr = _prefilter_elig(tr_idx, in_luts[f])
            tr_st = strata[tr_idx]
            tr_ds = ds_arr[tr_idx]
            tr_base = base_mrr[tr_idx]
            tr_br1 = base_r1[tr_idx]
            ev_m = tr_ds == "enveda_natural_products"
            tb_m = tr_ds == "timsbench_plant_standards"
            c1_m = tr_st == "Class1_twins"
            ok_cands: list[tuple[float, float, float, float, dict[str, Any]]] = []
            for prm in grid:
                v_tr, r1_tr, d_tr = _eval_obs(tr_idx, pre_tr, prm)
                h1_cnt = int(np.sum(tr_br1 & (~r1_tr)))
                h1_rate = h1_cnt / float(len(tr_idx))
                if h1_rate > ARM_A.GUARD_MAX_H_TOP1 + 1e-12:
                    continue
                ev_d = _m7_ds_delta(v_tr, tr_base, tr_st, ev_m)
                tb_d = _m7_ds_delta(v_tr, tr_base, tr_st, tb_m)
                c1_d = float(v_tr[c1_m].mean() - tr_base[c1_m].mean()) if c1_m.any() else 0.0
                if ev_d < ARM_A.GUARD_MIN_ENVEDA_DELTA or tb_d < ARM_A.GUARD_MIN_TIMS_DELTA or c1_d < ARM_A.GUARD_MIN_C1_DELTA:
                    continue
                sc = W19A_E._m7_on_slice(v_tr, tr_st, m7_weights)
                ok_cands.append((
                    round(sc, 8), -h1_rate, -float(prm.get("r1_lib_gate", 0.60)),
                    float(prm.get("tau1", 9.0)) + float(prm.get("tau2", 3.0)),
                    {**dict(prm), "train_m7": round(float(sc), 6), "train_h1": h1_cnt, "train_ev_d": round(ev_d, 6), "train_tb_d": round(tb_d, 6)},
                ))
            if not ok_cands:
                best_prm = dict(grid[0])
                train_diag = {**best_prm, "fallback": True}
            else:
                ok_cands.sort(key=lambda t: (t[0], t[1], t[2], t[3]), reverse=True)
                train_diag = ok_cands[0][4]
                best_prm = {k: v for k, v in train_diag.items() if not k.startswith("train_")}
        picked[f] = train_diag

        pre_te = _prefilter_elig(te_idx, out_luts[f])
        m_te, r1_te, dt = _eval_obs(te_idx, pre_te, best_prm)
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
        assert int(np.sum(base_r1 & (~cr1))) == 0, f"[{name}] KEEP1 violated H_top1 == 0!"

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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gps-scores", type=Path, default=WORK_DIR / "w20c_5b_gps_fwdfrag_m204060.parquet")
    ap.add_argument("--dry-run-synthetic", action="store_true", help="0-CU end-to-end verification using deterministic synthetic GPS-FwdFrag scores.")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args(argv)

    t0 = time.time()
    BAD.assert_no_casmi([])
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    verified_shas = ARM_A.verify_pinned_inputs()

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

    if args.dry_run_synthetic:
        log("[DRY-RUN-SYNTHETIC] Generating deterministic synthetic GPS-FwdFrag virtual scores (0.0 CU)...")
        gps_df = _make_synthetic_gps_df(top25_5b)
        gps_source = "DRY_RUN_SYNTHETIC"
        gps_sha = "synthetic"
    else:
        if not args.gps_scores.is_file():
            raise FileNotFoundError(f"Missing real GPS-FwdFrag scores parquet: {args.gps_scores} (or pass --dry-run-synthetic)")
        gps_df = pd.read_parquet(args.gps_scores)
        gps_source = str(args.gps_scores)
        gps_sha = hashlib.sha256(args.gps_scores.read_bytes()).hexdigest()
        log(f"Loaded real GPS-FwdFrag virtual scores: {len(gps_df):,} rows (sha256={gps_sha[:16]}...)")

    db_anc = PU.build_db_neural_anchors()
    k2c = db_anc["key_to_cv2"]
    w20c_neural = W20C_E._attach_db_aligned_score(w20c_neural_raw, db_anc["anchors"], db_anc["cv2_cfg"])
    db_gps_lut = _load_db_gps_lut()

    db_vec_obs = [
        [float(k2c.get((str(o["dataset"]), str(o["molecule_id"])), {}).get(k, float("nan"))) for k in r["top25_keys"][:25]]
        for o, r in zip(obs, arows_w22b)
    ]
    db_gps_obs = [
        [float(db_gps_lut.get((str(o["dataset"]), str(o["molecule_id"])), {}).get(k, float("nan"))) for k in r["top25_keys"][:25]]
        for o, r in zip(obs, arows_w22b)
    ]

    np_c3_w22b = U0._build_np_recs(np_bs, "base_0501_w22b", k2c, db_anc["db_max_cv2"])
    for st_k in ("np_3a", "np_3b"):
        for rec in np_c3_w22b[st_k]:
            k2g = db_gps_lut.get((rec["dataset"], rec["molecule_id"]), {})
            rec["db_top25_gps"] = [float(k2g.get(k, float("nan"))) for k in rec["top25_keys"][:25]]
    np3a_recs, np3b_recs = np_c3_w22b["np_3a"], np_c3_w22b["np_3b"]
    c_3a = np.asarray([str(r["cohort"]) for r in np3a_recs], dtype=object)
    c_3b = np.asarray([str(r["cohort"]) for r in np3b_recs], dtype=object)

    base_w22b_ev = {
        "name": "base_w22b",
        "cmrr": np.asarray([float(r["base_mrr"]) for r in arows_w22b], dtype=np.float64),
        "cr1": np.asarray([bool(r["top25_keys"] and r["top25_keys"][0] in set(o["truth_keys"])) for o, r in zip(obs, arows_w22b)], dtype=bool),
        "np3a": np.asarray([float(r["base_mrr"]) for r in np3a_recs], dtype=np.float64),
        "np3b": np.asarray([float(r["base_mrr"]) for r in np3b_recs], dtype=np.float64),
        "diag": {},
        "np3_diag": {"3a": {}, "3b": {}},
    }

    log("Building Stage-2 subframes & fitting regime-blind 5-fold OOF rerankers (w >= 0)...")
    sub_by = prepare_gps_subframes(top25_5b, w20c_neural, gps_df)

    # Standalone single-channel GPS-FwdFrag diagnostic vs GLACIER v2 & FIORA v2 on zero-prior Class 3
    single_ch_diag: dict[str, Any] = {}
    for cond in ("3a", "3b"):
        single_ch_diag[cond] = {}
        for col in ("g2_hybrid", "fiora_hybrid", "gps_exact_hyb", "gps_rearr_hyb", "gps_joint", "gps_joint_ent"):
            sa_c, _ = W20C_E._standalone_metrics_w20c(sub_by[cond], col, queries_df)
            single_ch_diag[cond][col] = {
                "all_mrr25": sa_c["overall_dev_2_3"]["mrr_at_25"],
                "np637_mrr25": sa_c["np_637_pooled"]["mrr_at_25"],
                "enveda_mrr25": sa_c["enveda_natural_products"]["mrr_at_25"],
                "timsbench_mrr25": sa_c["timsbench_plant_standards"]["mrr_at_25"],
            }

    rerankers = {
        "R0_w20c_5b": build_gps_regime_blind_luts("R0_w20c_5b", sub_by, queries_df, FEAT_R0, uniq_folds),
        "R1a_armA": build_gps_regime_blind_luts("R1a_armA", sub_by, queries_df, FEAT_R1A, uniq_folds),
        "G1_w20c_gps_joint": build_gps_regime_blind_luts("G1_w20c_gps_joint", sub_by, queries_df, FEAT_G1_W20C_GPS_JOINT, uniq_folds),
        "G2_w20c_gps_dual": build_gps_regime_blind_luts("G2_w20c_gps_dual", sub_by, queries_df, FEAT_G2_W20C_GPS_DUAL, uniq_folds),
        "G3_armA_gps_dual": build_gps_regime_blind_luts("G3_armA_gps_dual", sub_by, queries_df, FEAT_G3_ARMA_GPS_DUAL, uniq_folds),
        "G4_armA_gps_dual_raw": build_gps_regime_blind_luts("G4_armA_gps_dual_raw", sub_by, queries_df, FEAT_G4_ARMA_GPS_DUAL_RAW, uniq_folds),
    }

    # Coarse principled nested-OOF grids (all weights >= 0)
    grid_k1_gps = [
        {"tau2": 3.0, "tau3": 3.0, "alpha_ana": 0.0, "ana_veto": -1e9, "alpha_gps": ag}
        for ag in (0.0, 5.0, 10.0)
    ] + [
        {"tau2": t23, "tau3": t23, "alpha_ana": aa, "ana_veto": 0.0, "alpha_gps": ag}
        for (aa, t23) in ((0.0, 3.0), (1.0, 3.5), (1.5, 4.0), (1.5, 4.5))
        for ag in (0.0, 5.0, 10.0)
    ]
    grid_calr1_gps = [
        {"tau1": t1, "r1_lib_gate": 0.60, "tau2": t23, "tau3": t23, "alpha_ana": aa, "alpha_ana_r1": aa, "ana_veto": av, "ana_veto_r1": av, "alpha_gps": ag, "alpha_gps_r1": ag}
        for (aa, t23, av) in ((0.0, 3.0, -1e9), (0.0, 3.0, 0.0), (1.5, 4.0, 0.0), (1.5, 4.5, 0.0))
        for ag in (0.0, 5.0, 10.0)
        for t1 in (8.0, 9.0, 10.0, 1e6)
    ]

    arm_specs: list[tuple[str, str, str, list[dict[str, Any]]]] = [
        # References & Arm A benchmarks
        ("REF_w22b_w20c_k1", "R0_w20c_5b", "k1", [{"tau2": 3.0, "tau3": 3.0}]),
        ("REF_w22b_w20c_calr1_fixed", "R0_w20c_5b", "cal_r1", [{"tau1": 9.0, "r1_lib_gate": 0.60, "tau2": 3.0, "tau3": 3.0}]),
        ("REF_armA_k1_a1.5_t4_v0", "R1a_armA", "k1", [{"tau2": 4.0, "tau3": 4.0, "alpha_ana": 1.5, "ana_veto": 0.0}]),
        ("REF_armA_calr1_a1.5_t9_t4_v0", "R1a_armA", "cal_r1", [{"tau1": 9.0, "r1_lib_gate": 0.60, "tau2": 4.0, "tau3": 4.0, "alpha_ana": 1.5, "alpha_ana_r1": 1.5, "ana_veto": 0.0, "ana_veto_r1": 0.0}]),

        # KEEP1 (`H_top1 == 0.0000`)
        ("K1_G1_gps_joint_std", "G1_w20c_gps_joint", "k1", [{"tau2": 3.0, "tau3": 3.0}]),
        ("K2_G2_gps_dual_std", "G2_w20c_gps_dual", "k1", [{"tau2": 3.0, "tau3": 3.0}]),
        ("K3_G3_armA_gps_std", "G3_armA_gps_dual", "k1", [{"tau2": 3.0, "tau3": 3.0}]),
        ("K4_G3_armA_gps_aAna1.5_t4_v0", "G3_armA_gps_dual", "k1", [{"tau2": 4.0, "tau3": 4.0, "alpha_ana": 1.5, "ana_veto": 0.0}]),
        ("K5_G3_armA_gps_sym5_std", "G3_armA_gps_dual", "k1", [{"tau2": 3.0, "tau3": 3.0, "alpha_gps": 5.0}]),
        ("K6_G3_armA_gps_sym10_std", "G3_armA_gps_dual", "k1", [{"tau2": 3.0, "tau3": 3.0, "alpha_gps": 10.0}]),
        ("K7_G3_armA_gps_aAna1.5_sym5_t4_v0", "G3_armA_gps_dual", "k1", [{"tau2": 4.0, "tau3": 4.0, "alpha_ana": 1.5, "ana_veto": 0.0, "alpha_gps": 5.0}]),
        ("K8_G3_armA_gps_aAna1.5_sym10_t4_v0", "G3_armA_gps_dual", "k1", [{"tau2": 4.0, "tau3": 4.0, "alpha_ana": 1.5, "ana_veto": 0.0, "alpha_gps": 10.0}]),
        ("K9_G3_k1_nested_oof", "G3_armA_gps_dual", "k1", grid_k1_gps),
        ("K10_G2_k1_nested_oof", "G2_w20c_gps_dual", "k1", grid_k1_gps),

        # cal_r1 (fixed & strict nested 5-fold OOF)
        ("R1_G2_gps_dual_std", "G2_w20c_gps_dual", "cal_r1", [{"tau1": 9.0, "r1_lib_gate": 0.60, "tau2": 3.0, "tau3": 3.0}]),
        ("R2_G3_armA_gps_std", "G3_armA_gps_dual", "cal_r1", [{"tau1": 9.0, "r1_lib_gate": 0.60, "tau2": 3.0, "tau3": 3.0}]),
        ("R3_G3_armA_gps_aAna1.5_t9_t4_v0", "G3_armA_gps_dual", "cal_r1", [{"tau1": 9.0, "r1_lib_gate": 0.60, "tau2": 4.0, "tau3": 4.0, "alpha_ana": 1.5, "alpha_ana_r1": 1.5, "ana_veto": 0.0, "ana_veto_r1": 0.0}]),
        ("R4_G3_armA_gps_sym5_t9_t3", "G3_armA_gps_dual", "cal_r1", [{"tau1": 9.0, "r1_lib_gate": 0.60, "tau2": 3.0, "tau3": 3.0, "alpha_gps": 5.0, "alpha_gps_r1": 5.0}]),
        ("R5_G3_armA_gps_sym10_t9_t3", "G3_armA_gps_dual", "cal_r1", [{"tau1": 9.0, "r1_lib_gate": 0.60, "tau2": 3.0, "tau3": 3.0, "alpha_gps": 10.0, "alpha_gps_r1": 10.0}]),
        ("R6_G3_armA_gps_aAna1.5_sym5_t9_t4_v0", "G3_armA_gps_dual", "cal_r1", [{"tau1": 9.0, "r1_lib_gate": 0.60, "tau2": 4.0, "tau3": 4.0, "alpha_ana": 1.5, "alpha_ana_r1": 1.5, "ana_veto": 0.0, "ana_veto_r1": 0.0, "alpha_gps": 5.0, "alpha_gps_r1": 5.0}]),
        ("R7_G3_armA_gps_aAna1.5_sym10_t9_t4_v0", "G3_armA_gps_dual", "cal_r1", [{"tau1": 9.0, "r1_lib_gate": 0.60, "tau2": 4.0, "tau3": 4.0, "alpha_ana": 1.5, "alpha_ana_r1": 1.5, "ana_veto": 0.0, "ana_veto_r1": 0.0, "alpha_gps": 10.0, "alpha_gps_r1": 10.0}]),
        ("R8_G3_calr1_nested_oof", "G3_armA_gps_dual", "cal_r1", grid_calr1_gps),
        ("R9_G4_calr1_nested_oof", "G4_armA_gps_dual_raw", "cal_r1", grid_calr1_gps),
        ("R10_G2_calr1_nested_oof", "G2_w20c_gps_dual", "cal_r1", grid_calr1_gps),
    ]

    evals: dict[str, dict[str, Any]] = {}
    for aname, rk_k, mode, grid in arm_specs:
        rk = rerankers[rk_k]
        evals[aname] = eval_w24a_policy(
            name=aname, mode=mode, grid=grid, obs=obs, arm_rows=arows_w22b,
            db_vec_obs=db_vec_obs, db_gps_obs=db_gps_obs,
            np3a_recs=np3a_recs, np3b_recs=np3b_recs,
            in_luts=rk["in_luts"], out_luts=rk["out_luts"], m7_weights=m7_w,
        )

    ref_k1 = evals["REF_w22b_w20c_k1"]
    ref_r1 = evals["REF_w22b_w20c_calr1_fixed"]
    assert abs(W19A_E._m7_on_slice(ref_k1["cmrr"], strata, m7_w) - 0.51194) < 2e-5
    assert abs(W19A_E._m7_on_slice(ref_r1["cmrr"], strata, m7_w) - 0.51350) < 2e-5
    log("[PARITY PASS] Exact w22b+w20c references verified (0.51194 / 0.51350).")

    base_by_st = {st: float(base_w22b_ev["cmrr"][strata == st].mean()) for st in BAC.STRATA}
    ref_k1_by_st = {st: float(ref_k1["cmrr"][strata == st].mean()) for st in BAC.STRATA}
    ref_r1_by_st = {st: float(ref_r1["cmrr"][strata == st].mean()) for st in BAC.STRATA}

    # Standalone paired CIs vs R0_w20c_5b across n=1,175 queries (molecule-cluster bootstrap)
    q_clusters = queries_df["cluster_id"].astype(str).tolist()
    standalone_vs_w20c: dict[str, Any] = {}
    ref_sa_mrr = rerankers["R0_w20c_5b"]["sa_mrr"]
    for rk_k, rk_v in rerankers.items():
        standalone_vs_w20c[rk_k] = {}
        for cond in ("3a", "3b"):
            boot = BAC.molecule_cluster_paired_bootstrap(
                rk_v["sa_mrr"][cond], ref_sa_mrr[cond], q_clusters, n_boot=args.n_boot, seed=BAC.BASE_SEED
            )
            standalone_vs_w20c[rk_k][cond] = {
                "all_mrr25": rk_v["standalone"][cond]["overall_dev_2_3"]["mrr_at_25"],
                "all_r1": rk_v["standalone"][cond]["overall_dev_2_3"]["recall_at_1"],
                "delta_mrr25_vs_w20c": round(float(boot["delta"]), 5),
                "ci95_vs_w20c": [round(float(boot["ci_lo"]), 5), round(float(boot["ci_hi"]), 5)],
                "np637_mrr25": rk_v["standalone"][cond]["np_637_pooled"]["mrr_at_25"],
                "enveda_mrr25": rk_v["standalone"][cond]["enveda_natural_products"]["mrr_at_25"],
                "timsbench_mrr25": rk_v["standalone"][cond]["timsbench_plant_standards"]["mrr_at_25"],
                "coco_mrr25": rk_v["standalone"][cond]["gnps_timstof_coconut"]["mrr_at_25"],
                "analog_mrr25": rk_v["standalone"][cond]["gnps_timstof_np_analog"]["mrr_at_25"],
            }

    vs_w22b: dict[str, Any] = {}
    vs_w20c: dict[str, Any] = {}
    gate_summary: dict[str, Any] = {}
    for aname, ev in evals.items():
        vs_w22b[aname] = ARM_A.summarize_vs_ref(ev, base_w22b_ev, obs, presets, np3a_recs, np3b_recs, c_3a, c_3b, base_by_st, n_boot=args.n_boot)
        ref_use, ref_st = (ref_k1, ref_k1_by_st) if ev["mode"] == "k1" else (ref_r1, ref_r1_by_st)
        vs_w20c[aname] = ARM_A.summarize_vs_ref(ev, ref_use, obs, presets, np3a_recs, np3b_recs, c_3a, c_3b, ref_st, n_boot=args.n_boot)
        rs, rb = vs_w20c[aname], vs_w22b[aname]
        passes_safety = (
            float(rb["enveda_delta"]) >= -0.0002 and float(rs["enveda_delta"]) >= -0.0002
            and float(rb["timsbench_delta"]) >= -0.0002 and float(rs["timsbench_delta"]) >= -0.0002
            and float(rb["by_stratum_delta"]["Class1_twins"]) >= -0.0002
            and float(rs["by_stratum_delta"]["Class1_twins"]) >= -0.0002
            and (ev["mode"] != "k1" or int(rb["h_top1_count"]) == 0)
        )
        gate_summary[aname] = {
            "passes_safety": passes_safety,
            "ci_pos_vs_w22b_w20c": bool(rs["ci_pos"]),
            "delta_vs_w22b_w20c": rs["canon_delta"],
            "ci95_vs_w22b_w20c": rs["canon_ci95"],
            "ev_delta_vs_w22b": rb["enveda_delta"],
            "tb_delta_vs_w22b": rb["timsbench_delta"],
            "c1_delta_vs_w22b": rb["by_stratum_delta"]["Class1_twins"],
            "h_top1_vs_w22b": rb["h_top1_count"],
        }

    out_json = args.out_json or (
        RES_DIR / ("w24a_coupled_dryrun_synthetic.json" if args.dry_run_synthetic else "w24a_coupled_boardsim_report.json")
    )
    report = {
        "schema_version": "w24a_coupled_boardsim/v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dry_run_synthetic": bool(args.dry_run_synthetic),
        "gps_scores_source": gps_source,
        "gps_scores_sha256": gps_sha,
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "t72_violations": 0,
        "n_boot": int(args.n_boot),
        "pinned_input_sha256": verified_shas,
        "single_channel_standalone": single_ch_diag,
        "standalone_vs_w20c": standalone_vs_w20c,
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
        "gate_summary": gate_summary,
        "systems_vs_w22b": vs_w22b,
        "systems_vs_w22b_w20c": vs_w20c,
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    tag = "[DRY-RUN SYNTHETIC]" if args.dry_run_synthetic else "[REAL GPU]"
    print(f"\n=== WAVE 24A {tag} STANDALONE STAGE-2 RERANKING (n=1,175, STRICT 5-FOLD REGIME-BLIND OOF) ===", flush=True)
    for rk_k in rerankers:
        s3a = standalone_vs_w20c[rk_k]["3a"]
        s3b = standalone_vs_w20c[rk_k]["3b"]
        print(
            f"  {rk_k:22s} | 3A={s3a['all_mrr25']:.5f} (Δ={s3a['delta_mrr25_vs_w20c']:+.5f} {s3a['ci95_vs_w20c']}, R1={s3a['all_r1']:.4f}, NP={s3a['np637_mrr25']:.4f}, Ev={s3a['enveda_mrr25']:.4f}, TB={s3a['timsbench_mrr25']:.4f}) | "
            f"3B={s3b['all_mrr25']:.5f} (Δ={s3b['delta_mrr25_vs_w20c']:+.5f} {s3b['ci95_vs_w20c']}, R1={s3b['all_r1']:.4f}, NP={s3b['np637_mrr25']:.4f}, Ev={s3b['enveda_mrr25']:.4f}, TB={s3b['timsbench_mrr25']:.4f})",
            flush=True,
        )
    print(f"\n=== WAVE 24A {tag} COUPLED boardsim_ac dev_2_3 vs w22b+w20c ===", flush=True)
    for aname in evals:
        rs = vs_w20c[aname]
        rb = vs_w22b[aname]
        gt = gate_summary[aname]
        sd = rs["by_stratum_delta"]
        ci = f"[{rs['canon_ci95'][0]:+.5f},{rs['canon_ci95'][1]:+.5f}]"
        n3a = rs["np637_vs_ref"]["3a"]["pooled_delta_vs_ref"]
        n3b = rs["np637_vs_ref"]["3b"]["pooled_delta_vs_ref"]
        gstr = "PASS" if (gt["passes_safety"] and gt["ci_pos_vs_w22b_w20c"]) else ("SAFE" if gt["passes_safety"] else "FAIL")
        print(
            f"  {aname:38s} | m7={rs['canon_m7']:.5f} | Δw20c={rs['canon_delta']:+.5f} {ci} | "
            f"C1={sd['Class1_twins']:+.4f} C2A={sd['Class2A_coconut']:+.4f} C2B={sd['Class2B_unannot']:+.4f} C3A={sd['Class3A_1hop']:+.4f} C3B={sd['Class3B_cluster']:+.4f} | "
            f"Ev={rb['enveda_delta']:+.4f} TB={rb['timsbench_delta']:+.4f} | NP3A={n3a:+.4f} NP3B={n3b:+.4f} | H1={rb['h_top1_count']} | {gstr}",
            flush=True,
        )
    print(f"Wrote {out_json} in {report['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
