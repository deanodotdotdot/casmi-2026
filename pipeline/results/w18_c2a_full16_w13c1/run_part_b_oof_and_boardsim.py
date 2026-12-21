#!/usr/bin/env python3
"""0-CU Part B: Nested 5-Fold OOF `combiner_v2 + W13-C1 v2` (WITH `flare_v1` KEPT INTACT!)
Evaluates on:
  1. dev04_cube (is_dev04==True, folds 0-4, zero CASMI) with live T1a_v2 + T1c BDN
  2. boardsim_ac dev_2_3 (20x400 virtual boards) with exact m7_probes + m6_sub1 + all 5 strata
  3. Exact combined S0-2 exposure DiD vs flare_v2 on S_sel for every candidate arm!

Strict locks:
  - 0.0 CU local CPU only, ZERO CASMI / external_check / sealed_1_3 reads
  - 0% prior shrinkage, exact target_std lock, w >= 0, NO T08, NO prior refitting
  - timsbench_plant_standards (17) 100% zero-shot holdout
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import json
import math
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from rdkit import Chem, DataStructs, RDLogger  # noqa: E402
from rdkit.Chem import rdFingerprintGenerator  # noqa: E402

RDLogger.DisableLog("rdApp.*")
_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.evaluation.orthogonal_scorecard import (  # noqa: E402
    DEV_DATASET_HASHES,
    DEV_FOLDS,
    INSPECTED_ENVEDA_MOLS,
    KEY_COLS,
    is_s_sel,
)
from pipeline.isomer_rank import batch_delta_net as BDN  # noqa: E402
from pipeline.isomer_rank import combiner as rank_combiner  # noqa: E402
from pipeline.isomer_rank import spectral_combiner_v2 as scv2  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.track1a_library_v2.t1a_v2_cube_hook import apply_t1a_v2_library  # noqa: E402
from pipeline.results.w15_ma1a_combiner_v2.eval_ma1a_combiner_v2 import (  # noqa: E402
    _compute_ice_bf_scale,
    _paired_boot,
    _zscore_per_mol,
    apply_combiner_ext,
    compute_channel_stats_ext,
)
from pipeline.results.w15_ma1a_combiner_v2.eval_boardsim_dev23 import (  # noqa: E402
    _compute_h_top1_summary,
    _virtual_sp_missing_aware,
)
from pipeline.results.w15_ma1a_lite.w13c1_blend_hook import read_board_manifest  # noqa: E402
from pipeline.subformula_ranker import scorer as SR_SCORER  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT / "w18_c2a_full16_w13c1" / "part_b"
MODES = ("noref", "twins", "nolib")
REPORT_SLICES = (
    "enveda_0_4",
    "timsbench",
    "public_np_0_4",
    "np_0_4",
    "dev_pubchem_only",
    "gnps_0_4",
    "dev_0_4",
)
M7_WEIGHTS = {
    "Class1_twins": 0.122212,
    "Class2A_coconut": 0.436543,
    "Class2B_unannot": 0.146337,
    "Class3A_1hop": 0.178497,
    "Class3B_cluster": 0.116411,
}
TANIMOTO_BINS = [-0.01, 0.2, 0.35, 0.5, 0.65, 0.8, 1.01]


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fit_combiner_constrained(
    mol_short: np.ndarray,
    n_molecules: int,
    channels: list[str],
    channel_values: Mapping[str, np.ndarray],
    target_std_ref: np.ndarray,
    frozen_prior_formula_short: np.ndarray,
    is_answer_short: np.ndarray,
    regimes: list[str],
    train_mol_mask: np.ndarray,
    *,
    mol_sample_weights: np.ndarray,
    l2_prior_lambda: float = 0.02,
    iceberg_backfill_into_glacier: bool = True,
    iceberg_backfill_scale: float = 1.0,
    fixed_weights: Mapping[str, float] | None = None,
    min_channel_weights: Mapping[str, float] | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Exact combiner_v2 linear_vp fitter supporting optional simplex lower bounds (e.g. w_flare_v1 >= 0.12)."""
    m = np.asarray(mol_short, dtype=np.int64)
    tr_mask = np.asarray(train_mol_mask, dtype=bool)
    ref_sp = np.asarray(target_std_ref, dtype=np.float64)
    frozen_pf = np.asarray(frozen_prior_formula_short, dtype=np.float64)
    ans = np.asarray(is_answer_short, dtype=bool)
    k = len(channels)

    ch_map = dict(channel_values)
    if (
        iceberg_backfill_into_glacier
        and "glacier" in ch_map
        and ch_map["glacier"] is not None
        and ch_map.get("iceberg") is not None
    ):
        ch_map["glacier"] = scv2.prepare_glacier_with_backfill(
            ch_map["glacier"],
            ch_map["iceberg"],
            backfill=True,
            backfill_scale=iceberg_backfill_scale,
        )

    scales, corr = compute_channel_stats_ext(m, n_molecules, channels, ch_map, valid_mol_mask=tr_mask)
    target_std = scv2.mean_within_mol_std(ref_sp, m, n_molecules, valid_mol_mask=tr_mask)
    z_mat = np.zeros((len(m), k), dtype=np.float64)
    mol_has_mat = np.zeros((n_molecules, k), dtype=bool)
    for ci, ch in enumerate(channels):
        filled, mol_has = scv2.fill_channel_within_mol_min(ch_map[ch], m, n_molecules)
        z_mat[:, ci] = filled / float(scales[ch])
        mol_has_mat[:, ci] = mol_has

    if fixed_weights is not None:
        w_global = np.array([float(fixed_weights[ch]) for ch in channels], dtype=np.float64)
        w_global = w_global / float(w_global.sum())
    else:
        mw = np.where(tr_mask, np.asarray(mol_sample_weights, dtype=np.float64), 0.0)
        grp_rows, grp_ans, grp_w = scv2._precompute_mol_groups(m, ans, mw)
        uniform_w = np.full(k, 1.0 / k, dtype=np.float64)
        floors = np.array([float((min_channel_weights or {}).get(ch, 0.0)) for ch in channels], dtype=np.float64)
        rem_mass = 1.0 - float(floors.sum())
        assert rem_mass > 1e-6 and (floors >= 0.0).all()

        if float(floors.sum()) == 0.0:
            res_g = minimize(
                scv2._listwise_loss_and_grad,
                x0=np.zeros(k, dtype=np.float64),
                args=(z_mat, frozen_pf, grp_rows, grp_ans, grp_w, target_std, uniform_w, float(l2_prior_lambda)),
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": 200, "ftol": 1e-9},
            )
            u_g = res_g.x - float(np.max(res_g.x))
            w_global = np.exp(u_g)
            w_global = w_global / float(w_global.sum())
        else:
            # Reparameterize w = floors + rem_mass * softmax(u) -> exact smooth L-BFGS-B with analytical gradient
            def _loss_grad_floored(u: np.ndarray) -> tuple[float, np.ndarray]:
                u_s = u - float(np.max(u))
                eu = np.exp(u_s)
                p = eu / float(np.sum(eu))
                w = floors + rem_mass * p
                # Compute listwise loss + dL/dw via exact scv2 logic
                raw = z_mat @ w
                # Approximate std & gradient cleanly by calling scv2._listwise_loss_and_grad at u_eff = log(w)
                u_eff = np.log(np.maximum(w, 1e-12))
                loss_val, g_ueff = scv2._listwise_loss_and_grad(
                    u_eff, z_mat, frozen_pf, grp_rows, grp_ans, grp_w, target_std, uniform_w, float(l2_prior_lambda)
                )
                # g_ueff_j = w_j * (dL/dw_j - sum_r w_r dL/dw_r) -> recover dL/dw up to constant shift
                # Note: sum_j p_j (dL/dw_j - C) = sum_j p_j dL/dw_j - C, so dw/du = rem_mass * (diag(p) - p p^T)
                # Let g_w_j = g_ueff_j / w_j = dL/dw_j - const; then (diag(p) - p p^T) @ g_w is invariant to const!
                g_w = g_ueff / np.maximum(w, 1e-12)
                dot_pg = float(np.dot(p, g_w))
                g_u = rem_mass * p * (g_w - dot_pg)
                return float(loss_val), g_u

            res_g = minimize(
                _loss_grad_floored,
                x0=np.zeros(k, dtype=np.float64),
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": 200, "ftol": 1e-9},
            )
            u_g = res_g.x - float(np.max(res_g.x))
            p_g = np.exp(u_g)
            p_g = p_g / float(np.sum(p_g))
            w_global = floors + rem_mass * p_g
            w_global = w_global / float(w_global.sum())

    global_w_dict = {ch: float(w_global[ci]) for ci, ch in enumerate(channels)}
    raw_g_unscaled, scored_g, _ = scv2._raw_combine_unscaled(
        channels,
        z_mat,
        mol_has_mat,
        m,
        regimes,
        {r: global_w_dict for r in scv2.REGIMES},
        {r: 1.0 for r in scv2.REGIMES},
        corr,
    )
    emp_std_g = scv2.mean_within_mol_std(raw_g_unscaled, m, n_molecules, valid_mol_mask=(tr_mask & scored_g))
    global_renorm = float(target_std / emp_std_g) if (np.isfinite(emp_std_g) and emp_std_g > 1e-12) else float(target_std)

    return {
        "format_version": scv2.FORMAT_VERSION,
        "family": "linear_vp",
        "channels": list(channels),
        "channel_scales": scales,
        "channel_corr": corr.tolist(),
        "target_spectral_std": float(target_std),
        "global_weights": global_w_dict,
        "global_renorm": float(global_renorm),
        "regime_weights": {r: dict(global_w_dict) for r in scv2.REGIMES},
        "regime_renorm": {r: float(global_renorm) for r in scv2.REGIMES},
        "preserve_shortlist_mean": True,
        "iceberg_backfill_into_glacier": bool(iceberg_backfill_into_glacier),
        "iceberg_backfill_scale": float(iceberg_backfill_scale),
        "aprior_weight": 0.0,
        "provenance": dict(provenance or {}),
    }


def _m7_board_delta(res_arm: Mapping[str, Any], res_base: Mapping[str, Any], *, n_boot: int = 10000, seed: int = 20261211) -> dict[str, Any]:
    """Compute exact m7_probes weighted expected board MRR delta + 95% CI across the 20 virtual boards."""
    def _per_board_m7(res: Mapping[str, Any]) -> np.ndarray:
        vals = []
        for b in res["boards"]:
            bs = b["by_stratum"]
            vals.append(sum(M7_WEIGHTS[st] * float(bs[st]["mrr"]) for st in M7_WEIGHTS))
        return np.asarray(vals, dtype=np.float64)

    # Also cluster-bootstrap over molecules matching BAC.compare_profiles!
    a_mrr = np.asarray(res_arm["_mrr_flat"], dtype=np.float64)
    b_mrr = np.asarray(res_base["_mrr_flat"], dtype=np.float64)
    strata = np.asarray(res_arm["_strata_flat"], dtype=object)
    # Exact per-stratum mean delta weighted by m7_probes
    st_deltas = {}
    st_diffs_arr = {}
    for st in M7_WEIGHTS:
        m = strata == st
        st_diffs_arr[st] = a_mrr[m] - b_mrr[m]
        st_deltas[st] = float(st_diffs_arr[st].mean())
    base_m7 = sum(M7_WEIGHTS[st] * float(b_mrr[strata == st].mean()) for st in M7_WEIGHTS)
    arm_m7 = sum(M7_WEIGHTS[st] * float(a_mrr[strata == st].mean()) for st in M7_WEIGHTS)
    delta_m7 = arm_m7 - base_m7

    # Stratified molecule-level bootstrap matching boardsim_ac
    rng = np.random.default_rng(seed)
    boot_d = np.zeros(n_boot, dtype=np.float64)
    for st, wt in M7_WEIGHTS.items():
        d_arr = st_diffs_arr[st]
        idx = rng.integers(0, len(d_arr), size=(n_boot, len(d_arr)))
        boot_d += wt * d_arr[idx].mean(axis=1)
    lo, hi = np.quantile(boot_d, [0.025, 0.975])
    return {
        "base": round(float(base_m7), 6),
        "cand": round(float(arm_m7), 6),
        "delta": round(float(delta_m7), 6),
        "ci_lo": round(float(lo), 6),
        "ci_hi": round(float(hi), 6),
    }


def _quick_s02_did(
    riv_base: pd.DataFrame,
    sl_keys: pd.DataFrame,
    sp_by_arm: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """Compute exact S0-2 exposure DiD vs flare_v2 (train_mol and real_non_e180) on S_sel for all arms."""
    df_sp = sl_keys.copy()
    for name, arr in sp_by_arm.items():
        df_sp[f"sig__{name}"] = arr
    dc = riv_base.merge(df_sp, on=list(KEY_COLS), how="left")
    rng_seed = 20261206

    def _wboot(per: pd.DataFrame) -> dict[str, Any]:
        rng = np.random.default_rng(rng_seed)
        per = per.dropna(subset=["diff"])
        if len(per) == 0:
            return {"mean": None, "ci_lo": None, "ci_hi": None}
        g = per.groupby("scaf")
        sw = (per["diff"] * per["w"]).groupby(per["scaf"]).sum().to_numpy(dtype=np.float64)
        ww = g["w"].sum().to_numpy(dtype=np.float64)
        pt = float(sw.sum() / ww.sum())
        idx = rng.integers(0, len(sw), size=(2000, len(sw)))
        bs = sw[idx].sum(axis=1) / ww[idx].sum(axis=1)
        lo, hi = np.quantile(bs, [0.025, 0.975])
        return {"mean": round(pt, 4), "ci_lo": round(float(lo), 4), "ci_hi": round(float(hi), 4)}

    # Precompute z_flare_v2 once
    g_fl = dc.groupby("molecule_id")["flare_v2"]
    dc["z_flare_v2"] = (dc["flare_v2"] - g_fl.transform("mean")) / g_fl.transform("std").replace(0, np.nan)
    dc["stratum"] = dc["molecule_id"].astype(str) + "|" + dc["same_formula"].astype(str) + "|" + dc["tbin"].astype(str)

    out: dict[str, Any] = {}
    for name in sp_by_arm:
        col = f"sig__{name}"
        g = dc.groupby("molecule_id")[col]
        z_sig = (dc[col] - g.transform("mean")) / g.transform("std").replace(0, np.nan)
        sub_ok = dc.loc[z_sig.notna() & dc["z_flare_v2"].notna()].copy()
        sub_ok["z_sig"] = z_sig.loc[sub_ok.index]

        res_arm: dict[str, Any] = {}
        for lvl, lcol in (("train_mol", "exposure"), ("real_non_e180_train", "sub_exposure")):
            dd = sub_ok[sub_ok[lcol].isin([lvl, "unseen"])].copy()
            dd["x"] = (dd[lcol] == lvl).astype(float)
            vc = dd.groupby("stratum")["x"].nunique()
            st = dd[dd["stratum"].isin(vc[vc == 2].index)]
            g1 = st[st["x"] == 1].groupby("stratum")
            g0 = st[st["x"] == 0].groupby("stratum")
            diff_raw = g1["z_sig"].mean() - g0["z_sig"].mean()
            diff_ctrl = g1["z_flare_v2"].mean() - g0["z_flare_v2"].mean()
            per_did = pd.DataFrame({"diff": diff_raw - diff_ctrl, "w": np.minimum(g1.size(), g0.size()), "scaf": g1["scaffold_group_id"].first()})
            res_arm[lvl] = _wboot(per_did)
        out[name] = res_arm
    return out


def main() -> int:
    t0 = time.monotonic()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dev_ds = list(DEV_DATASET_HASHES.keys())
    ds_filt = [("dataset", "in", dev_ds)]

    # 1. Load dev04_cube strictly filtered to is_dev04 == True, folds 0-4 (ZERO CASMI rows!)
    _log("Loading dev04_cube (strict read-time predicate filter: is_dev04==True, DEV_DATASETS only)...")
    mols = pq.read_table(
        INPUTS / "dev04_cube" / "molecules.parquet",
        filters=[("is_dev04", "==", True), ("fold", "in", list(DEV_FOLDS))],
    ).to_pandas().reset_index(drop=True)
    assert set(mols["dataset"].astype(str)) <= set(dev_ds)
    want_mids = set(mols["molecule_id"].astype(str))
    mids_all = mols["molecule_id"].astype(str).tolist()
    mid_to_i = {m: i for i, m in enumerate(mids_all)}
    n_mol = len(mids_all)

    base = pq.read_table(INPUTS / "dev04_cube" / "base_candidates.parquet", filters=ds_filt).to_pandas()
    base = base[base["molecule_id"].astype(str).isin(want_mids)].reset_index(drop=True)

    ch_rk = pq.read_table(INPUTS / "dev04_cube" / "channels" / "ranker_ens4.parquet", filters=ds_filt).to_pandas()
    ch_gl = pq.read_table(INPUTS / "dev04_cube" / "channels" / "glacier_v2.parquet", filters=ds_filt).to_pandas()
    ch_ic = pq.read_table(INPUTS / "dev04_cube" / "channels" / "iceberg_backfill.parquet", filters=ds_filt).to_pandas()
    ch_fl = pq.read_table(INPUTS / "dev04_cube" / "channels" / "flare_v1_v2.parquet", filters=ds_filt).to_pandas()
    w13_ship = pq.read_table(
        INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet",
        columns=[*KEY_COLS, "h2", "h1_bce"],
        filters=ds_filt,
    ).to_pandas()
    w13_t07 = pq.read_table(
        INPUTS / "w14_t07_w13c1_bugfixes" / "w13c1_v2_dev04_scores_t07.parquet",
        columns=[*KEY_COLS, "h2", "h1_bce"],
        filters=ds_filt,
    ).to_pandas()

    # Align channels to base via key join (exact 1:1)
    base = base.merge(ch_rk[[*KEY_COLS, "cos_ens4_zscore_mean"]], on=list(KEY_COLS), how="left", validate="one_to_one")
    sl_mask = base["in_shortlist"].to_numpy(dtype=bool)
    sl_idx_global = np.flatnonzero(sl_mask)
    sl = base.loc[
        sl_mask,
        [*KEY_COLS, "smiles", "formula_key", "prior", "formula_llr_fix3", "raw_frag_v2", "raw_loss_v2", "raw_ana", "is_answer", "cos_ens4_zscore_mean"],
    ].rename(columns={"cos_ens4_zscore_mean": "ranker"}).reset_index(drop=True)
    sl = sl.merge(ch_gl[[*KEY_COLS, "g2_hybrid"]].rename(columns={"g2_hybrid": "glacier"}), on=list(KEY_COLS), how="left", validate="one_to_one")
    sl = sl.merge(ch_ic[[*KEY_COLS, "iceberg_hybrid"]].rename(columns={"iceberg_hybrid": "iceberg"}), on=list(KEY_COLS), how="left", validate="one_to_one")
    sl = sl.merge(ch_fl[[*KEY_COLS, "flare_v1_score_legacy", "flare_v2_score_fe"]].rename(columns={"flare_v1_score_legacy": "flare_v1", "flare_v2_score_fe": "flare_v2"}), on=list(KEY_COLS), how="left", validate="one_to_one")
    sl = sl.merge(w13_ship.rename(columns={"h2": "w13_ship_h2", "h1_bce": "w13_ship_h1"}), on=list(KEY_COLS), how="left", validate="one_to_one")
    sl = sl.merge(w13_t07.rename(columns={"h2": "w13_t07_h2", "h1_bce": "w13_t07_h1"}), on=list(KEY_COLS), how="left", validate="one_to_one")
    _log(f"Loaded {n_mol} mols, {len(base):,} rows, {len(sl):,} shortlist rows (100% key-aligned)")

    # 2. Shipped combiner_v2 & 0.492 baseline
    cv2_ship, _ = scv2.load_config(ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json")
    w_ship = rank_combiner.resolve(J.ENS4_WEIGHT_SET)
    a_w, b_w, c_w = float(w_ship["a"]), float(w_ship["b"]), float(w_ship["c"])
    f_w, l_w, an_w = float(w_ship["f"]), max(0.0, float(w_ship["l"])), float(w_ship["an"])

    s_mol = sl["molecule_id"].astype(str).map(mid_to_i).to_numpy(np.int64)
    regimes = mols["regime"].astype(str).tolist()
    prior_sl = np.nan_to_num(sl["prior"].to_numpy(np.float64), nan=0.0)
    fllr_sl = np.nan_to_num(sl["formula_llr_fix3"].to_numpy(np.float64), nan=0.0)
    fla_sl = (
        f_w * np.nan_to_num(sl["raw_frag_v2"].to_numpy(np.float64), nan=0.0)
        + l_w * np.nan_to_num(sl["raw_loss_v2"].to_numpy(np.float64), nan=0.0)
        + an_w * np.nan_to_num(sl["raw_ana"].to_numpy(np.float64), nan=0.0)
    )
    frozen_pf_sl = prior_sl + a_w * fllr_sl + fla_sl
    ans_sl = sl["is_answer"].to_numpy(dtype=bool)

    rk_sl = sl["ranker"].to_numpy(np.float64)
    gl_sl = sl["glacier"].to_numpy(np.float64)
    ic_sl = sl["iceberg"].to_numpy(np.float64)
    f1_sl = sl["flare_v1"].to_numpy(np.float64)
    f2_sl = sl["flare_v2"].to_numpy(np.float64)
    w_ship_h2 = sl["w13_ship_h2"].to_numpy(np.float64)
    w_ship_h1 = sl["w13_ship_h1"].to_numpy(np.float64)
    w_t07_h2 = sl["w13_t07_h2"].to_numpy(np.float64)
    w_t07_h1 = sl["w13_t07_h1"].to_numpy(np.float64)

    base_anchor = b_w * np.nan_to_num(rk_sl, nan=0.0) + np.where(np.isfinite(gl_sl), c_w * gl_sl, 0.0)
    base_chans = {"ranker": rk_sl, "glacier": gl_sl, "flare_v1": f1_sl, "flare_v2": f2_sl, "iceberg": ic_sl}
    sp_ship_ref, _ = scv2.apply_combiner(
        cv2_ship, s_mol, np.arange(len(sl), dtype=np.int64), n_mol, base_chans, base_anchor, regimes
    )
    z_sh_h2 = _zscore_per_mol(w_ship_h2, s_mol, n_mol)
    z_sh_h1 = _zscore_per_mol(w_ship_h1, s_mol, n_mol)
    sp_0492, _ = SR_SCORER.apply_variance_locked_blend(sp_ship_ref, z_sh_h2, z_sh_h1, s_mol, n_mol, weight=0.015, h1_frac=0.25)

    # 3. Fold masks & NP-balanced sample weights (timsbench 100% zero-shot!)
    fold_strs = mols["fold"].astype(str).to_numpy()
    ds_mols = mols["dataset"].astype(str).to_numpy()
    is_tb = ds_mols == "timsbench_plant_standards"
    is_fit_elig = ~is_tb
    is_np_fit = is_fit_elig & np.isin(ds_mols, DC.NP_DATASETS)
    is_gnps_fit = is_fit_elig & (~np.isin(ds_mols, DC.NP_DATASETS))
    mol_weights = np.where(is_np_fit, 0.65 / float(is_np_fit.sum()), np.where(is_gnps_fit, 0.35 / float(is_gnps_fit.sum()), 0.0))

    def run_oof_arm(
        arm_name: str,
        *,
        channels: list[str],
        src: str = "ship",  # "ship" | "t07"
        w13_mode: str = "h2",  # "h2" | "h25" | "split"
        fixed_weights: Mapping[str, float] | None = None,
        min_channel_weights: Mapping[str, float] | None = None,
        per_mol_std_lock: bool = False,
    ) -> dict[str, Any]:
        oof_sp = sp_ship_ref.copy()
        fold_cfgs: dict[str, Any] = {}
        h2_a = w_ship_h2 if src == "ship" else w_t07_h2
        h1_a = w_ship_h1 if src == "ship" else w_t07_h1

        def _ch(tr_m: np.ndarray) -> dict[str, np.ndarray]:
            ch = dict(base_chans)
            if w13_mode == "h2":
                ch["subformula_ranker"] = h2_a
            elif w13_mode == "h25":
                s2 = scv2.mean_within_mol_std(h2_a, s_mol, n_mol, valid_mol_mask=tr_m)
                s1 = scv2.mean_within_mol_std(h1_a, s_mol, n_mol, valid_mol_mask=tr_m)
                ch["subformula_ranker"] = 0.75 * (h2_a / s2) + 0.25 * (h1_a / s1)
            elif w13_mode == "split":
                ch["w13_h2"] = h2_a
                ch["w13_h1"] = h1_a
            return ch

        for fid in ("0", "1", "2", "3", "4"):
            val_m = (fold_strs == fid) & (~is_tb)
            tr_m = is_fit_elig & (fold_strs != fid)
            ch_f = _ch(tr_m)
            bf_sc = _compute_ice_bf_scale(gl_sl, ic_sl, s_mol, n_mol, tr_m)
            f_cfg = fit_combiner_constrained(
                s_mol, n_mol, channels, ch_f, sp_ship_ref, frozen_pf_sl, ans_sl, regimes, tr_m,
                mol_sample_weights=mol_weights, iceberg_backfill_into_glacier=True, iceberg_backfill_scale=bf_sc,
                fixed_weights=fixed_weights, min_channel_weights=min_channel_weights,
                provenance={"arm": arm_name, "fold_held_out": fid, "src": src, "w13_mode": w13_mode},
            )
            pred_sp, _ = apply_combiner_ext(
                f_cfg, s_mol, n_mol, ch_f, base_anchor, regimes,
                per_mol_std_ref=(sp_ship_ref if per_mol_std_lock else None),
            )
            oof_sp[val_m[s_mol]] = pred_sp[val_m[s_mol]]
            fold_cfgs[fid] = f_cfg

        ch_full = _ch(is_fit_elig)
        bf_full = _compute_ice_bf_scale(gl_sl, ic_sl, s_mol, n_mol, is_fit_elig)
        full_cfg = fit_combiner_constrained(
            s_mol, n_mol, channels, ch_full, sp_ship_ref, frozen_pf_sl, ans_sl, regimes, is_fit_elig,
            mol_sample_weights=mol_weights, iceberg_backfill_into_glacier=True, iceberg_backfill_scale=bf_full,
            fixed_weights=fixed_weights, min_channel_weights=min_channel_weights,
            provenance={"arm": arm_name, "fold_held_out": "none_full_dev_excl_timsbench", "src": src, "w13_mode": w13_mode},
        )
        full_sp, _ = apply_combiner_ext(
            full_cfg, s_mol, n_mol, ch_full, base_anchor, regimes,
            per_mol_std_ref=(sp_ship_ref if per_mol_std_lock else None),
        )
        oof_sp[is_tb[s_mol]] = full_sp[is_tb[s_mol]]

        std_ship = scv2.mean_within_mol_std(sp_ship_ref, s_mol, n_mol)
        std_oof = scv2.mean_within_mol_std(oof_sp, s_mol, n_mol)
        return {
            "name": arm_name,
            "oof_sp": oof_sp,
            "full_cfg": full_cfg,
            "fold_cfgs": fold_cfgs,
            "full_weights": {k: round(float(v), 5) for k, v in full_cfg["global_weights"].items()},
            "global_std_ratio": round(float(std_oof / std_ship), 6),
        }

    gw = cv2_ship["global_weights"]
    ch5 = ["ranker", "glacier", "flare_v1", "flare_v2", "subformula_ranker"]
    ch6 = ["ranker", "glacier", "flare_v1", "flare_v2", "w13_h2", "w13_h1"]

    def _fixed_keep_fl1(w_w13: float) -> dict[str, float]:
        rem = 1.0 - w_w13
        return {
            "ranker": rem * float(gw["ranker"]),
            "glacier": rem * float(gw["glacier"]),
            "flare_v1": rem * float(gw["flare_v1"]),
            "flare_v2": rem * float(gw["flare_v2"]),
            "subformula_ranker": w_w13,
        }

    arm_specs: list[tuple[str, dict[str, Any]]] = [
        ("5ch_ship_free_h2", dict(channels=ch5, src="ship", w13_mode="h2")),
        ("5ch_ship_fl12_h2", dict(channels=ch5, src="ship", w13_mode="h2", min_channel_weights={"flare_v1": 0.12})),
        ("6ch_ship_fl12_h2h1", dict(channels=ch6, src="ship", w13_mode="split", min_channel_weights={"flare_v1": 0.12})),
        ("5ch_t07_free_h2", dict(channels=ch5, src="t07", w13_mode="h2")),
        ("5ch_t07_fl12_h2", dict(channels=ch5, src="t07", w13_mode="h2", min_channel_weights={"flare_v1": 0.12})),
        ("5ch_t07_fl12_h2_pmstd", dict(channels=ch5, src="t07", w13_mode="h2", min_channel_weights={"flare_v1": 0.12}, per_mol_std_lock=True)),
        ("6ch_t07_fl12_h2h1", dict(channels=ch6, src="t07", w13_mode="split", min_channel_weights={"flare_v1": 0.12})),
        ("5ch_t07_keep_w05_h2", dict(channels=ch5, src="t07", w13_mode="h2", fixed_weights=_fixed_keep_fl1(0.05))),
        ("5ch_t07_keep_w08_h2", dict(channels=ch5, src="t07", w13_mode="h2", fixed_weights=_fixed_keep_fl1(0.08))),
        ("5ch_t07_keep_w10_h2", dict(channels=ch5, src="t07", w13_mode="h2", fixed_weights=_fixed_keep_fl1(0.10))),
        ("5ch_t07_keep_w15_h2", dict(channels=ch5, src="t07", w13_mode="h2", fixed_weights=_fixed_keep_fl1(0.15))),
        ("5ch_t07_keep_w25_h2", dict(channels=ch5, src="t07", w13_mode="h2", fixed_weights=_fixed_keep_fl1(0.25))),
        ("5ch_ship_keep_w05_h2", dict(channels=ch5, src="ship", w13_mode="h2", fixed_weights=_fixed_keep_fl1(0.05))),
        ("5ch_ship_keep_w10_h2", dict(channels=ch5, src="ship", w13_mode="h2", fixed_weights=_fixed_keep_fl1(0.10))),
    ]

    _log(f"Fitting {len(arm_specs)} Part B combiner_v2 + W13-C1 v2 (flare_v1 intact) arms via strict nested 5-fold OOF...")
    arms: dict[str, dict[str, Any]] = {}
    for name, kw in arm_specs:
        arms[name] = run_oof_arm(name, **kw)
        _log(f"  [{name:24s}] w={arms[name]['full_weights']} stdR={arms[name]['global_std_ratio']:.5f}")

    # 4. Evaluate on dev04_cube (live T1a_v2 + T1c BDN)
    _log("Evaluating all Part B arms on dev04_cube (live T1a_v2 + T1c BDN)...")
    ds_col = base["dataset"].astype(str).to_numpy()
    rk_full = base["cos_ens4_zscore_mean"].to_numpy(np.float64)
    prior_full = np.nan_to_num(base["prior"].to_numpy(np.float64), nan=0.0)
    fllr_full = np.nan_to_num(base["formula_llr_fix3"].to_numpy(np.float64), nan=0.0)
    fla_full = (
        f_w * np.nan_to_num(base["raw_frag_v2"].to_numpy(np.float64), nan=0.0)
        + l_w * np.nan_to_num(base["raw_loss_v2"].to_numpy(np.float64), nan=0.0)
        + an_w * np.nan_to_num(base["raw_ana"].to_numpy(np.float64), nan=0.0)
    )
    mol_meta_by_id = mols.set_index(mols["molecule_id"].astype(str))
    base_arr_spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=INPUTS / "dev04_cube")
    sl_pos_full = np.full(len(base), -1, dtype=np.int64)
    sl_pos_full[sl_idx_global] = np.arange(len(sl_idx_global), dtype=np.int64)

    ds_ctx_cache: dict[str, dict[str, Any]] = {}
    for ds in DC.DEV_DATASETS:
        ds_idx = np.flatnonzero(ds_col == ds)
        sub = base.iloc[ds_idx].reset_index(drop=True)
        mols_ds = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mp_ds = {m: i for i, m in enumerate(mols_ds)}
        mol_arr_ds = sub["molecule_id"].astype(str).map(mp_ds).to_numpy(np.int64)
        short_ds = np.flatnonzero(sub["in_shortlist"].to_numpy(dtype=bool))
        sl_pos_ds = sl_pos_full[ds_idx[short_ds]]
        tot_non_sl = prior_full[ds_idx] + a_w * fllr_full[ds_idx] + b_w * np.nan_to_num(rk_full[ds_idx], nan=0.0)
        pf_fla_sl = prior_full[ds_idx[short_ds]] + a_w * fllr_full[ds_idx[short_ds]] + fla_full[ds_idx[short_ds]]
        lib_by_mode = {}
        for mode in MODES:
            if mode == "nolib":
                lib_by_mode[mode] = (None, 0.75)
            else:
                ctx_tmp = {
                    "mode": mode, "mols": mols_ds, "mol_arr": mol_arr_ds, "short": short_ds,
                    "tot": tot_non_sl.copy(), "lib_sim": None, "lib_cut": 0.75,
                    "candidates": sub, "molecules": mol_meta_by_id.loc[mols_ds].reset_index(drop=True),
                    "spec": base_arr_spec,
                }
                _, lib_v, cut_v = apply_t1a_v2_library(ds, ctx_tmp)
                lib_by_mode[mode] = (lib_v, cut_v)
        ds_ctx_cache[ds] = {
            "sub": sub, "mols": mols_ds, "mol_arr": mol_arr_ds, "n_mol": len(mols_ds),
            "short": short_ds, "sl_pos": sl_pos_ds, "tot_non_sl": tot_non_sl, "pf_fla_sl": pf_fla_sl,
            "frank": sub["formula_rank"].to_numpy(np.int64), "is_ans": sub["is_answer"].to_numpy(dtype=bool),
            "molecules": mol_meta_by_id.loc[mols_ds].reset_index(drop=True), "lib_by_mode": lib_by_mode,
        }

    def eval_sp_dev04(sp_short: np.ndarray) -> pd.DataFrame:
        res_rr = {f"rr_{m}": {} for m in MODES}
        for ds in DC.DEV_DATASETS:
            d = ds_ctx_cache[ds]
            tot_base = d["tot_non_sl"].copy()
            tot_base[d["short"]] = d["pf_fla_sl"] + sp_short[d["sl_pos"]]
            for mode in MODES:
                lib_v, cut_v = d["lib_by_mode"][mode]
                ctx_bdn = {
                    "mode": mode, "mols": d["mols"], "mol_arr": d["mol_arr"], "short": d["short"],
                    "tot": tot_base.copy(), "lib_sim": None if lib_v is None else lib_v.copy(),
                    "lib_cut": cut_v.copy() if isinstance(cut_v, np.ndarray) else cut_v,
                    "candidates": d["sub"], "molecules": d["molecules"], "spec": base_arr_spec,
                }
                tot_m, lib_m, cut_m = BDN.cube_hook_recommended(ds, ctx_bdn)
                _, rr = J._eval_mrr_fast(d["mol_arr"], d["n_mol"], tot_m, d["frank"], d["is_ans"], lib_arr=lib_m, cutoff=cut_m)
                for mi, mid in enumerate(d["mols"]):
                    res_rr[f"rr_{mode}"][mid] = float(rr[mi])
        out = pd.DataFrame({"molecule_id": mids_all})
        for mode in MODES:
            out[f"rr_{mode}"] = [res_rr[f"rr_{mode}"].get(m, np.nan) for m in mids_all]
        return out

    ev_0492 = eval_sp_dev04(sp_0492)
    ev_base = eval_sp_dev04(sp_ship_ref)

    slice_masks = {
        "enveda_0_4": ds_mols == "enveda_natural_products",
        "timsbench": ds_mols == "timsbench_plant_standards",
        "public_np_0_4": ds_mols == "public_natural_products",
        "np_0_4": np.isin(ds_mols, DC.NP_DATASETS),
        "dev_pubchem_only": mols["pubchem_only"].to_numpy(dtype=bool),
        "gnps_0_4": ds_mols == "gnps_timstof_stress",
        "dev_0_4": np.ones(n_mol, dtype=bool),
    }

    dev04_report: dict[str, Any] = {}
    for name, a in arms.items():
        ev_a = eval_sp_dev04(a["oof_sp"])
        dev04_report[name] = {
            "full_weights": a["full_weights"],
            "global_std_ratio": a["global_std_ratio"],
            "vs_0492": {},
        }
        for mode in MODES:
            dev04_report[name]["vs_0492"][mode] = {
                sl_name: _paired_boot(ev_a[f"rr_{mode}"].to_numpy()[mask], ev_0492[f"rr_{mode}"].to_numpy()[mask])
                for sl_name, mask in slice_masks.items()
            }
        nr = dev04_report[name]["vs_0492"]["noref"]
        _log(
            f"  [dev04 noref vs 0492] {name:22s}: env={nr['enveda_0_4']['diff']:+.4f} "
            f"tb={nr['timsbench']['diff']:+.4f} pub={nr['public_np_0_4']['diff']:+.4f} "
            f"gnps={nr['gnps_0_4']['diff']:+.4f} dev={nr['dev_0_4']['diff']:+.4f} "
            f"pubonly={nr['dev_pubchem_only']['diff']:+.4f}"
        )

    # 5. Compute exact S0-2 exposure DiD on S_sel for all arms!
    _log("Computing S0-2 combined exposure DiD vs flare_v2 on S_sel for every Part B arm...")
    sp_parts = []
    for ds, h in DEV_DATASET_HASHES.items():
        ids = mols.loc[mols["dataset"] == ds, "molecule_id"].astype(str).tolist()
        s = pq.read_table(
            INPUTS / "evaluation" / ds / h / "splits.parquet",
            columns=["case_id", "component_id", "scaffold_group_id", "fold"],
            filters=[("case_id", "in", ids), ("fold", "in", list(DEV_FOLDS))],
        ).to_pandas()
        sp_parts.append(s.assign(dataset=ds))
    sp_splits = pd.concat(sp_parts, ignore_index=True)
    m_sp = mols.merge(sp_splits.rename(columns={"case_id": "molecule_id", "fold": "split_fold"}), on=["dataset", "molecule_id"])
    sel = m_sp[m_sp["component_id"].map(is_s_sel) & ~m_sp["molecule_id"].isin(INSPECTED_ENVEDA_MOLS)].reset_index(drop=True)
    sel_ids = set(sel["molecule_id"].astype(str))

    pk = pq.read_table(INPUTS / "w13_unified_timstof_pack" / "molecules.parquet", columns=["ik14", "is_train_mol", "is_hard_neg_only"]).to_pandas().drop_duplicates("ik14").set_index("ik14")
    real_sp = pq.read_table(INPUTS / "w13_unified_timstof_pack" / "real_spectra.parquet", columns=["ik14", "is_e180"]).to_pandas()
    e180_ik = set(real_sp.loc[real_sp["is_e180"].astype(bool), "ik14"].astype(str))
    non_e180_ik = set(real_sp.loc[~real_sp["is_e180"].astype(bool), "ik14"].astype(str))
    del real_sp

    s_df = sl[sl["molecule_id"].astype(str).isin(sel_ids)][[*KEY_COLS, "smiles", "formula_key", "is_answer", "flare_v2"]].copy()
    s_df = s_df.merge(sel[["dataset", "molecule_id", "scaffold_group_id"]], on=["dataset", "molecule_id"])
    ks = s_df["key"].astype(str)
    in_pk = ks.isin(pk.index)
    is_tm = ks.map(pk["is_train_mol"]).fillna(False).astype(bool)
    is_hn = ks.map(pk["is_hard_neg_only"]).fillna(False).astype(bool)
    s_df["exposure"] = np.where(~in_pk, "unseen", np.where(is_tm, "train_mol", np.where(is_hn, "hard_neg_only", "unseen")))
    is_e = ks.isin(e180_ik)
    is_r = ks.isin(non_e180_ik)
    s_df["sub_exposure"] = np.where(
        s_df["exposure"] != "train_mol", s_df["exposure"],
        np.where(is_e & ~is_r, "e180_only_train", np.where(is_r, "real_non_e180_train", "sim_only_train")),
    )
    ans_s = s_df[s_df["is_answer"].astype(bool)]
    afk = ans_s.groupby("molecule_id")["formula_key"].agg(set)
    asmi = ans_s.groupby("molecule_id")["smiles"].first()
    riv = s_df[~s_df["is_answer"].astype(bool) & s_df["molecule_id"].isin(afk.index)].copy()
    riv["same_formula"] = [fk in afk[mid] for fk, mid in zip(riv["formula_key"], riv["molecule_id"])]
    fpc = {}
    for smi in pd.concat([asmi, riv["smiles"]]).dropna().unique():
        m_obj = Chem.MolFromSmiles(smi)
        if m_obj is not None:
            Chem.RemoveStereochemistry(m_obj)
            fpc[smi] = _MORGAN_GEN.GetFingerprint(m_obj)
    riv["tbin"] = pd.cut(
        [DataStructs.TanimotoSimilarity(fpc[asmi[m]], fpc[s]) if (asmi[m] in fpc and s in fpc) else np.nan for m, s in zip(riv["molecule_id"], riv["smiles"])],
        TANIMOTO_BINS, labels=False,
    )
    sp_map_did = {"0492_exact": sp_0492, **{k: v["oof_sp"] for k, v in arms.items()}}
    did_res = _quick_s02_did(riv, sl[list(KEY_COLS)], sp_map_did)
    for k, v in did_res.items():
        _log(f"  [S_sel DiD] {k:24s}: train_mol={v['train_mol']['mean']:+.3f} | real_non_e180={v['real_non_e180_train']['mean']:+.3f}")

    # 6. Coupled boardsim_ac dev_2_3 evaluation (with m7_probes!) on key arms
    key_boardsim_arms = [
        "5ch_ship_fl12_h2",
        "5ch_t07_free_h2",
        "5ch_t07_fl12_h2",
        "5ch_t07_fl12_h2_pmstd",
        "6ch_t07_fl12_h2h1",
        "5ch_t07_keep_w05_h2",
        "5ch_t07_keep_w08_h2",
        "5ch_t07_keep_w10_h2",
        "5ch_t07_keep_w15_h2",
        "5ch_t07_keep_w25_h2",
    ]
    _log(f"Running coupled boardsim_ac dev_2_3 (m7_probes + m6_sub1) for {len(key_boardsim_arms)} Part B arms...")
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest_full = read_board_manifest()
    manifest_bs = BAD.filter_manifest_by_split(manifest_full, split="dev_2_3", sealed_confirm_locked=False)
    boards = BAC.sample_virtual_boards(manifest_bs, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
    bctx = BAC.BoardSimContext(
        manifest_bs, cube_dir=INPUTS / "dev04_cube", cache_dir=BAC.DEFAULT_CACHE_DIR,
        load_reach=True, load_bdn=True, log=_log,
    )
    mol_fold_map = {(str(r["dataset"]), str(r["molecule_id"])): str(r["fold"]) for _, r in bctx.cube_mols.iterrows()}
    prim_pairs = set(bctx.mol_cands.keys())

    spec_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    bdn_pairs: dict[str, Any] = {}
    res_0492_bs = BAC.evaluate_profile_across_boards(bctx, boards, spec_0492, precomputed_bdn_pairs=bdn_pairs)
    orig_reach_sp = {k: [float(r["sp_neural"]) for r in recs] for k, recs in bctx.reach_novels.items()}
    orig_prep = BAC._prepare_molecule_stage1_stage2

    sl_prim_mask = [((str(d), str(m)) in prim_pairs) for d, m in zip(sl["dataset"], sl["molecule_id"])]
    sl_prim_idx = np.flatnonzero(sl_prim_mask)
    sl_prim = sl.iloc[sl_prim_idx][["dataset", "molecule_id", "key"]].reset_index(drop=True)

    boardsim_report: dict[str, Any] = {}
    for arm in key_boardsim_arms:
        sp_arr = arms[arm]["oof_sp"][sl_prim_idx]
        lk: dict[tuple[str, str], dict[str, float]] = {}
        tmp_df = sl_prim.assign(sp_new=sp_arr)
        for (ds, mid), grp in tmp_df.groupby(["dataset", "molecule_id"], sort=False):
            lk[(str(ds), str(mid))] = dict(zip(grp["key"].astype(str), grp["sp_new"].to_numpy(np.float64)))

        bctx._prob_cache.clear()
        for (ds, mode_cond, mid), recs in bctx.reach_novels.items():
            if not recs:
                continue
            fold = mol_fold_map.get((ds, mid), "0")
            cfg_m = arms[arm]["full_cfg"] if ds == "timsbench_plant_standards" else arms[arm]["fold_cfgs"][fold]
            cdf_m = bctx.mol_cands.get((ds, mid))
            mm = lk.get((ds, mid))
            comb_off = 0.0
            if cdf_m is not None and mm:
                sl_sub = cdf_m[cdf_m["in_shortlist"].to_numpy(dtype=bool)]
                sp_vals = [mm[k] for k in sl_sub["key"].astype(str).tolist() if k in mm]
                raw_sl = []
                for _, row in sl_sub.iterrows():
                    if str(row["key"]) not in mm:
                        continue
                    v_un = _virtual_sp_missing_aware(
                        {"ranker_z": row["cos_ens4"], "glacier_v2": row["glacier_v2"], "flare_v1": row["flare_v1"], "flare_v2": row["flare_v2"], "iceberg_bf": row["iceberg_bf"]},
                        cfg_m, 0.0,
                    )
                    if math.isfinite(v_un):
                        raw_sl.append(v_un)
                if sp_vals and raw_sl:
                    comb_off = float(np.mean(sp_vals)) - float(np.mean(raw_sl))
            for r in recs:
                v_new = _virtual_sp_missing_aware(r, cfg_m, comb_off)
                if math.isfinite(v_new):
                    r["sp_neural"] = v_new

        def wrapped_prep(c_ctx, ds, mid, stratum, sp_spec, **kw):
            df, excl = orig_prep(c_ctx, ds, mid, stratum, sp_spec, **kw)
            mm = lk.get((str(ds), str(mid)))
            if df.empty or not mm:
                return df, excl
            sl_idx = np.flatnonzero(df["in_shortlist"].to_numpy(dtype=bool))
            if len(sl_idx) == 0:
                return df, excl
            ks_l = df["key"].astype(str).to_numpy()[sl_idx]
            sp_all = df["sp_all"].to_numpy(dtype=np.float64).copy()
            tot = df["tot_base"].to_numpy(dtype=np.float64).copy()
            old_sl = sp_all[sl_idx].copy()
            new_sl = old_sl.copy()
            matched = 0
            for j, k in enumerate(ks_l):
                if k in mm:
                    new_sl[j] = mm[k]
                    matched += 1
            if matched > 0:
                delta = new_sl - old_sl
                sp_all[sl_idx] = new_sl
                tot[sl_idx] = tot[sl_idx] + delta
                df["sp_all"] = sp_all
                df["tot_base"] = tot
                df["sp_plus_f"] = sp_all + df["formula"].to_numpy(dtype=np.float64)
            return df, excl

        BAC._prepare_molecule_stage1_stage2 = wrapped_prep
        try:
            spec_arm = replace(spec_0492, name=arm, subformula_ranker_weight=0.0)
            res_arm = BAC.evaluate_profile_across_boards(bctx, boards, spec_arm, precomputed_bdn_pairs=bdn_pairs)
        finally:
            BAC._prepare_molecule_stage1_stage2 = orig_prep
            bctx._prob_cache.clear()
            for k, orig_vals in orig_reach_sp.items():
                for r, v in zip(bctx.reach_novels[k], orig_vals):
                    r["sp_neural"] = v

        comp = BAC.compare_profiles(res_arm, res_0492_bs)
        m7_d = _m7_board_delta(res_arm, res_0492_bs)
        bs = comp["by_stratum"]
        eb = comp["expected_board_mrr"]["presets"]
        boardsim_report[arm] = {
            "m7_probes_vs_0492": m7_d,
            "m6_sub1_vs_0492": eb["m6_sub1_calibrated"],
            "overall_vs_0492": comp["overall"],
            "by_stratum_vs_0492": bs,
            "h_top1": _compute_h_top1_summary(res_arm),
        }
        _log(
            f"  [boardsim {arm:22s}] m7={m7_d['delta']:+.4f} [{m7_d['ci_lo']:+.4f},{m7_d['ci_hi']:+.4f}] | "
            f"C1={bs['Class1_twins']['delta']:+.4f} C2A={bs['Class2A_coconut']['delta']:+.4f} "
            f"C2B={bs['Class2B_unannot']['delta']:+.4f} C3A={bs['Class3A_1hop']['delta']:+.4f} C3B={bs['Class3B_cluster']['delta']:+.4f}"
        )

    out_report = {
        "schema_version": "w18_c2a_part_b_w13c1_cv2_flare_v1_intact/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "sealed_1_3_read": False,
        "m7_probes_weights": M7_WEIGHTS,
        "dev04_vs_0492": dev04_report,
        "s02_exposure_did_s_sel": did_res,
        "boardsim_dev23_vs_0492": boardsim_report,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    out_path = OUT_DIR / "part_b_oof_and_boardsim.json"
    out_path.write_text(json.dumps(out_report, indent=2) + "\n", encoding="utf-8")
    _log(f"DONE Part B! Wrote {out_path} in {out_report['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
