"""Zero-Prior, Zero-Shrinkage OOF Regime Spectral Combiner Study (Wave 2 Exp 2).

Pure-NumPy/SciPy research module for testing low-DOF, online-computable regime-conditioned
spectral fusion, per-query calibration, per-checkpoint ranker weights, and GLACIER sub-channel
fusion strictly under 5-fold out-of-fold CV on natural-product molecules (`np_0_4`).

Hard invariants enforced:
  1. ZERO database priors / identity features: operates strictly on pure-spectral channels.
     All database priors (`prior`, `a * formula_llr_fix3`) and `frag/loss/ana` remain 100% frozen.
  2. Non-negative weights (`w >= 0`, simplex `sum(w) = 1`) on every positive spectral channel.
  3. Exact 0.0% spectral-to-prior variance shrinkage: `mean_within_mol_std(new_spectral) == target_std`
     per regime and globally on every training fold.
  4. Zero ground-truth leakage: every regime condition (polarity, adduct regime, mass <= 348 Da,
     predicted top-1 formula CHO vs non-CHO) is derived strictly from query spectra or the
     pipeline's own top-1 `formula_llr_fix3` candidate SMILES — never from ground truth.
  5. Strict 5-fold OOF isolation: fold `f` is scored strictly with parameters fitted on
     `np_0_4` molecules with `fold != f`. GNPS is NEVER used for fitting.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from scipy.optimize import minimize
from scipy.special import ndtri

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import combiner as base_combiner
from pipeline.isomer_rank import spectral_combiner_v2 as scv2

# Pure-spectral channels allowed in this study (all positive evidence)
STUDY_CHANNELS: tuple[str, ...] = (
    "ranker",
    "cos_A_ema",
    "cos_B_ema",
    "cos_sim67",
    "cos_final30B",
    "glacier",
    "g2_cos",
    "g2_ent",
    "g2_fwd_cov",
    "flare_v1",
    "flare_v2",
    "iceberg",
)
STUDY_CHANNEL_SET: frozenset[str] = frozenset(STUDY_CHANNELS)

NORMALIZATION_MODES: tuple[str, ...] = (
    "global_scale",
    "per_query_zscore",
    "per_query_zscore_damped",
    "per_query_rank_gauss",
)

REGIME_SCHEMES: tuple[str, ...] = (
    "global",
    "adduct5",
    "polarity",
    "pred_cho",
    "polarity_x_pred_cho",
    "light_heavy",
    "pred_cho_x_light",
)


def element_class_from_smiles(smiles: Any) -> str:
    """Compute element class (`CHO`, `CHNO`, `other`, `unknown`) strictly from a candidate SMILES."""
    if not isinstance(smiles, str) or not smiles.strip():
        return "unknown"
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "unknown"
    formula = rdMolDescriptors.CalcMolFormula(mol)
    return DC.element_class_of(formula)


def predict_top1_element_classes(
    candidates: pd.DataFrame,
    mols: Sequence[str],
    *,
    fllr_col: str = "formula_llr_fix3",
) -> list[str]:
    """Infer each molecule's element class strictly from its pipeline-predicted top-1 formula candidate.

    Selects the candidate with highest `fllr_col` (tie-break: lowest `formula_rank`, then row order).
    Never reads `is_answer` or any ground-truth catalog table.
    """
    if len(candidates) == 0:
        return ["unknown" for _ in mols]
    sub = candidates[["molecule_id", "smiles", "formula_rank", fllr_col]].copy()
    sub["molecule_id"] = sub["molecule_id"].astype(str)
    sub["_fllr"] = np.nan_to_num(sub[fllr_col].to_numpy(np.float64), nan=-1e9)
    sub["_frank"] = sub["formula_rank"].to_numpy(np.int64)
    sub = sub.sort_values(
        ["molecule_id", "_fllr", "_frank"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    top1 = sub.drop_duplicates("molecule_id", keep="first")
    smi_by_mol = dict(zip(top1["molecule_id"], top1["smiles"]))
    return [element_class_from_smiles(smi_by_mol.get(str(m))) for m in mols]


def build_regimes(
    molecules_df: pd.DataFrame,
    pred_elem_classes: Sequence[str],
    scheme: str,
) -> list[str]:
    """Return per-molecule regime labels using strictly online-computable features."""
    if scheme not in REGIME_SCHEMES:
        raise ValueError(f"unknown regime scheme {scheme!r}; expected one of {REGIME_SCHEMES}")
    n = len(molecules_df)
    if len(pred_elem_classes) != n:
        raise ValueError(f"pred_elem_classes length {len(pred_elem_classes)} != {n}")
    if scheme == "global":
        return ["global"] * n
    if scheme == "adduct5":
        return molecules_df["regime"].astype(str).tolist()
    if scheme == "polarity":
        pol = molecules_df["polarity"].astype(str).tolist()
        return [p if p in ("pos_only", "neg_only", "both") else "other" for p in pol]
    if scheme == "pred_cho":
        return ["CHO" if e == "CHO" else "non_CHO" for e in pred_elem_classes]
    if scheme == "polarity_x_pred_cho":
        pol = molecules_df["polarity"].astype(str).tolist()
        out = []
        for p, e in zip(pol, pred_elem_classes):
            p_clean = p if p in ("pos_only", "neg_only", "both") else "other"
            e_clean = "CHO" if e == "CHO" else "non_CHO"
            out.append(f"{p_clean}__{e_clean}")
        return out
    if scheme == "light_heavy":
        light = molecules_df["is_light_le348"].to_numpy(dtype=bool)
        return ["light" if is_l else "heavy" for is_l in light]
    if scheme == "pred_cho_x_light":
        light = molecules_df["is_light_le348"].to_numpy(dtype=bool)
        return [
            f"{'CHO' if e == 'CHO' else 'non_CHO'}__{'light' if is_l else 'heavy'}"
            for e, is_l in zip(pred_elem_classes, light)
        ]
    raise AssertionError(f"unreachable scheme {scheme!r}")


def normalize_channel(
    filled: np.ndarray,
    mol_short: np.ndarray,
    n_molecules: int,
    global_scale: float,
    mode: str,
    *,
    damping_alpha: float = 0.5,
) -> np.ndarray:
    """Standardize a filled shortlist channel vector using global scale or per-query calibration."""
    if mode not in NORMALIZATION_MODES:
        raise ValueError(f"unknown norm mode {mode!r}; expected one of {NORMALIZATION_MODES}")
    v = np.asarray(filled, dtype=np.float64)
    m = np.asarray(mol_short, dtype=np.int64)
    sc_g = max(float(global_scale), 1e-12)
    if mode == "global_scale":
        return v / sc_g

    cnt = np.bincount(m, minlength=n_molecules).astype(np.float64)
    denom = np.maximum(cnt, 1.0)
    mean = np.bincount(m, weights=v, minlength=n_molecules) / denom
    centered = v - mean[m]

    if mode in ("per_query_zscore", "per_query_zscore_damped"):
        stds = scv2.per_molecule_std(v, m, n_molecules)
        valid_std = np.isfinite(stds) & (stds > 1e-12)
        if mode == "per_query_zscore":
            mol_scale = np.where(valid_std, np.maximum(stds, 0.25 * sc_g), sc_g)
        else:
            a = float(damping_alpha)
            mol_scale = np.where(
                valid_std,
                np.sqrt(a * stds * stds + (1.0 - a) * sc_g * sc_g),
                sc_g,
            )
        return centered / mol_scale[m]

    if mode == "per_query_rank_gauss":
        # Within-molecule rank -> Blom normal score (purely monotonic within molecule)
        out = np.zeros(len(v), dtype=np.float64)
        order = np.argsort(m, kind="mergesort")
        ms = m[order]
        seg = np.flatnonzero(np.r_[True, ms[1:] != ms[:-1]])
        ends = np.r_[seg[1:], len(order)]
        for a_i, b_i in zip(seg.tolist(), ends.tolist()):
            rr = order[a_i:b_i]
            k = len(rr)
            if k < 2:
                continue
            vals = v[rr]
            if float(np.max(vals) - np.min(vals)) <= 1e-12:
                continue
            # Average rank for ties via rankdata-equivalent argsort
            o_asc = np.argsort(vals, kind="mergesort")
            ranks = np.empty(k, dtype=np.float64)
            sv = vals[o_asc]
            i = 0
            while i < k:
                j = i + 1
                while j < k and sv[j] == sv[i]:
                    j += 1
                avg_r = 0.5 * (i + j - 1) + 1.0
                ranks[o_asc[i:j]] = avg_r
                i = j
            probs = (ranks - 0.375) / (k + 0.25)
            out[rr] = ndtri(np.clip(probs, 1e-6, 1.0 - 1e-6))
        return out

    raise AssertionError(f"unreachable norm mode {mode!r}")


def _raw_combine_general(
    channels: Sequence[str],
    z_mat: np.ndarray,
    mol_has_mat: np.ndarray,
    mol_short: np.ndarray,
    regimes: Sequence[str],
    regime_weights: Mapping[str, Mapping[str, float]],
    regime_renorm: Mapping[str, float],
    global_weights: Mapping[str, float],
    global_renorm: float,
    corr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_short = len(mol_short)
    n_mol = len(regimes)
    k = len(channels)
    w_by_mol = np.zeros((n_mol, k), dtype=np.float64)
    renorm_by_mol = np.ones(n_mol, dtype=np.float64)
    for mi, r in enumerate(regimes):
        rw = regime_weights.get(r, global_weights)
        for ci, ch in enumerate(channels):
            w_by_mol[mi, ci] = float(rw[ch])
        renorm_by_mol[mi] = float(regime_renorm.get(r, global_renorm))

    active = mol_has_mat & (w_by_mol > 0.0)
    w_act = np.where(active, w_by_mol, 0.0)
    mol_scored = w_act.sum(axis=1) > 0.0
    missing_any = (w_by_mol > 0.0) & (~mol_has_mat)
    mol_missing_ch = mol_scored & missing_any.any(axis=1)

    eff_renorm = renorm_by_mol.copy()
    if mol_missing_ch.any():
        for mi in np.flatnonzero(mol_missing_ch):
            wf = w_by_mol[mi]
            wa = w_act[mi]
            v_full = float(wf @ corr @ wf)
            v_act = float(wa @ corr @ wa)
            if v_full > 1e-12 and v_act > 1e-12:
                mult = math.sqrt(v_full / v_act)
                mult = min(max(mult, 0.5), 3.0)
                eff_renorm[mi] = renorm_by_mol[mi] * mult

    eff_w = w_act * eff_renorm[:, None]
    if n_short == 0:
        return np.zeros(0, dtype=np.float64), mol_scored, mol_missing_ch
    raw = np.einsum("ij,ij->i", z_mat, eff_w[mol_short], optimize=True)
    return raw, mol_scored, mol_missing_ch


def _compute_general_stats(
    mol_short: np.ndarray,
    n_molecules: int,
    channels: Sequence[str],
    ch_map: Mapping[str, np.ndarray],
    norm_mode: str,
    valid_mol_mask: np.ndarray | None = None,
    damping_alpha: float = 0.5,
) -> tuple[dict[str, float], np.ndarray]:
    m = np.asarray(mol_short, dtype=np.int64)
    k = len(channels)
    scales: dict[str, float] = {}
    centered: list[np.ndarray] = []
    has_list: list[np.ndarray] = []
    row_valid = np.ones(len(m), dtype=bool) if valid_mol_mask is None else np.asarray(valid_mol_mask, dtype=bool)[m]

    for ch in channels:
        if ch not in STUDY_CHANNEL_SET:
            raise ValueError(f"forbidden channel {ch!r}")
        arr = np.asarray(ch_map[ch], dtype=np.float64)
        filled, mol_has = scv2.fill_channel_within_mol_min(arr, m, n_molecules)
        vm = mol_has if valid_mol_mask is None else (mol_has & valid_mol_mask)
        sc = scv2.mean_within_mol_std(filled, m, n_molecules, valid_mol_mask=vm)
        if not np.isfinite(sc) or sc <= 1e-12:
            sc = 1.0
        scales[ch] = float(sc)
        z = normalize_channel(filled, m, n_molecules, sc, norm_mode, damping_alpha=damping_alpha)
        cnt = np.bincount(m, minlength=n_molecules).astype(np.float64)
        mean = np.bincount(m, weights=z, minlength=n_molecules) / np.maximum(cnt, 1.0)
        centered.append(z - mean[m])
        has_list.append(mol_has[m] & row_valid)

    corr = np.eye(k, dtype=np.float64)
    for i in range(k):
        for j in range(i + 1, k):
            ok = has_list[i] & has_list[j]
            if int(ok.sum()) >= 10:
                xi = centered[i][ok]
                xj = centered[j][ok]
                ni = float(np.linalg.norm(xi))
                nj = float(np.linalg.norm(xj))
                if ni > 1e-12 and nj > 1e-12:
                    corr[i, j] = corr[j, i] = float(np.clip(np.dot(xi, xj) / (ni * nj), -0.99, 0.99))
    eigvals, eigvecs = np.linalg.eigh(corr)
    if float(eigvals.min()) < 1e-4:
        eigvals = np.maximum(eigvals, 1e-4)
        corr = (eigvecs * eigvals) @ eigvecs.T
        d = np.sqrt(np.maximum(np.diag(corr), 1e-12))
        corr = corr / np.outer(d, d)
        np.fill_diagonal(corr, 1.0)
    return scales, corr


def fit_regime_combiner(
    mol_short: np.ndarray,
    n_molecules: int,
    channels: Sequence[str],
    channel_values: Mapping[str, np.ndarray],
    base_spectral_short: np.ndarray,
    frozen_prior_formula_short: np.ndarray,
    is_answer_short: np.ndarray,
    regimes: Sequence[str],
    train_mol_mask: np.ndarray,
    *,
    regime_scheme: str = "global",
    norm_mode: str = "global_scale",
    damping_alpha: float = 0.5,
    l2_prior_lambda: float = 0.02,
    context_l2_lambda: float = 2.0,
    min_regime_mols: int = 25,
    iceberg_backfill_into_glacier: bool = True,
    iceberg_backfill_scale: float = 1.2002636594300216,
) -> dict[str, Any]:
    """Fit a zero-prior, zero-shrinkage, non-negative spectral combiner strictly on `train_mol_mask`."""
    ch_list = [str(c) for c in channels]
    bad = [c for c in ch_list if c not in STUDY_CHANNEL_SET]
    if bad:
        raise ValueError(f"forbidden channel(s): {bad}")
    if norm_mode not in NORMALIZATION_MODES:
        raise ValueError(f"unsupported norm_mode {norm_mode!r}")

    m = np.asarray(mol_short, dtype=np.int64)
    tr_mask = np.asarray(train_mol_mask, dtype=bool)
    base_sp = np.asarray(base_spectral_short, dtype=np.float64)
    frozen_pf = np.asarray(frozen_prior_formula_short, dtype=np.float64)
    ans = np.asarray(is_answer_short, dtype=bool)
    k = len(ch_list)

    ch_map = {c: np.asarray(channel_values[c], dtype=np.float64) for c in ch_list}
    if iceberg_backfill_into_glacier and channel_values.get("iceberg") is not None:
        ice_src = np.asarray(channel_values["iceberg"], dtype=np.float64)
        for gl_name in ("glacier", "g2_cos", "g2_ent"):
            if gl_name in ch_map:
                ch_map[gl_name] = scv2.prepare_glacier_with_backfill(
                    ch_map[gl_name],
                    ice_src,
                    backfill=True,
                    backfill_scale=iceberg_backfill_scale,
                )

    scales, corr = _compute_general_stats(
        m, n_molecules, ch_list, ch_map, norm_mode,
        valid_mol_mask=tr_mask, damping_alpha=damping_alpha,
    )
    target_std = scv2.mean_within_mol_std(base_sp, m, n_molecules, valid_mol_mask=tr_mask)
    if not np.isfinite(target_std) or target_std <= 1e-12:
        raise ValueError(f"non-finite or zero target_std ({target_std})")

    z_mat = np.zeros((len(m), k), dtype=np.float64)
    mol_has_mat = np.zeros((n_molecules, k), dtype=bool)
    for ci, ch in enumerate(ch_list):
        filled, mol_has = scv2.fill_channel_within_mol_min(ch_map[ch], m, n_molecules)
        z_mat[:, ci] = normalize_channel(filled, m, n_molecules, scales[ch], norm_mode, damping_alpha=damping_alpha)
        mol_has_mat[:, ci] = mol_has

    mw = tr_mask.astype(np.float64)
    grp_rows, grp_ans, grp_w = scv2._precompute_mol_groups(m, ans, mw)
    uniform_w = np.full(k, 1.0 / k, dtype=np.float64)
    if len(grp_rows) > 0:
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
        w_global = w_global / float(np.sum(w_global))
    else:
        w_global = uniform_w.copy()

    global_w_dict = {ch: float(w_global[ci]) for ci, ch in enumerate(ch_list)}
    unique_regimes = sorted(set(regimes))
    raw_g, scored_g, _ = _raw_combine_general(
        ch_list, z_mat, mol_has_mat, m, regimes,
        {r: global_w_dict for r in unique_regimes},
        {r: 1.0 for r in unique_regimes},
        global_w_dict, 1.0, corr,
    )
    emp_std_g = scv2.mean_within_mol_std(raw_g, m, n_molecules, valid_mol_mask=(tr_mask & scored_g))
    global_renorm = float(target_std / emp_std_g) if (np.isfinite(emp_std_g) and emp_std_g > 1e-12) else float(target_std)

    regime_weights: dict[str, dict[str, float]] = {r: dict(global_w_dict) for r in unique_regimes}
    regime_renorm: dict[str, float] = {r: float(global_renorm) for r in unique_regimes}

    if regime_scheme != "global":
        reg_arr = np.asarray(regimes, dtype=object)
        u_init = np.log(np.maximum(w_global, 1e-6))
        for r in unique_regimes:
            r_mask = tr_mask & (reg_arr == r)
            n_r = int(r_mask.sum())
            if n_r < int(min_regime_mols):
                continue
            r_mw = np.where(r_mask, mw, 0.0)
            r_rows, r_ans, r_w = scv2._precompute_mol_groups(m, ans, r_mw)
            if len(r_rows) < max(5, int(min_regime_mols) // 2):
                continue
            r_target = scv2.mean_within_mol_std(base_sp, m, n_molecules, valid_mol_mask=r_mask)
            if not np.isfinite(r_target) or r_target <= 1e-12:
                r_target = target_std
            eff_l2 = float(context_l2_lambda) * (200.0 / max(float(n_r), 20.0))
            res_r = minimize(
                scv2._listwise_loss_and_grad,
                x0=u_init.copy(),
                args=(z_mat, frozen_pf, r_rows, r_ans, r_w, r_target, w_global, eff_l2),
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": 200, "ftol": 1e-9},
            )
            ur = res_r.x - float(np.max(res_r.x))
            wr = np.exp(ur)
            wr = wr / float(np.sum(wr))
            rw_dict = {ch: float(wr[ci]) for ci, ch in enumerate(ch_list)}
            regime_weights[r] = rw_dict
            raw_r, scored_r, _ = _raw_combine_general(
                ch_list, z_mat, mol_has_mat, m, regimes,
                {rr: rw_dict for rr in unique_regimes},
                {rr: 1.0 for rr in unique_regimes},
                rw_dict, 1.0, corr,
            )
            emp_std_r = scv2.mean_within_mol_std(raw_r, m, n_molecules, valid_mol_mask=(r_mask & scored_r))
            regime_renorm[r] = float(r_target / emp_std_r) if (np.isfinite(emp_std_r) and emp_std_r > 1e-12) else float(global_renorm)

        # Global exact 0% shrinkage fine-lock across all training molecules
        raw_ctx, scored_ctx, _ = _raw_combine_general(
            ch_list, z_mat, mol_has_mat, m, regimes,
            regime_weights, regime_renorm, global_w_dict, global_renorm, corr,
        )
        emp_std_ctx = scv2.mean_within_mol_std(raw_ctx, m, n_molecules, valid_mol_mask=(tr_mask & scored_ctx))
        if np.isfinite(emp_std_ctx) and emp_std_ctx > 1e-12:
            fine_scale = float(target_std / emp_std_ctx)
            regime_renorm = {r: float(v * fine_scale) for r, v in regime_renorm.items()}

    # Verify exact 0% shrinkage on training molecules
    raw_chk, scored_chk, _ = _raw_combine_general(
        ch_list, z_mat, mol_has_mat, m, regimes,
        regime_weights, regime_renorm, global_w_dict, global_renorm, corr,
    )
    emp_std_chk = scv2.mean_within_mol_std(raw_chk, m, n_molecules, valid_mol_mask=(tr_mask & scored_chk))
    train_shrink_pct = 100.0 * (1.0 - emp_std_chk / target_std) if (np.isfinite(emp_std_chk) and target_std > 0) else 0.0

    return {
        "regime_scheme": regime_scheme,
        "norm_mode": norm_mode,
        "damping_alpha": float(damping_alpha),
        "channels": ch_list,
        "channel_scales": scales,
        "channel_corr": corr.tolist(),
        "target_spectral_std": float(target_std),
        "global_weights": global_w_dict,
        "global_renorm": float(global_renorm),
        "regime_weights": regime_weights,
        "regime_renorm": regime_renorm,
        "preserve_shortlist_mean": True,
        "iceberg_backfill_into_glacier": bool(iceberg_backfill_into_glacier),
        "iceberg_backfill_scale": float(iceberg_backfill_scale),
        "train_shrinkage_pct": float(train_shrink_pct),
    }


def apply_regime_combiner(
    cfg: Mapping[str, Any],
    mol: np.ndarray,
    short: np.ndarray,
    n_molecules: int,
    channel_values: Mapping[str, np.ndarray],
    base_spectral_short: np.ndarray,
    regimes: Sequence[str],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply a fitted regime combiner config to shortlisted rows."""
    mol_arr = np.asarray(mol, dtype=np.int64)
    short_arr = np.asarray(short, dtype=np.int64)
    n_short = int(len(short_arr))
    base_sp = np.asarray(base_spectral_short, dtype=np.float64)
    if n_short == 0:
        return np.zeros(0, dtype=np.float64), {"shrinkage_pct": 0.0, "mean_std_base": None, "mean_std_new": None}

    s_mol = mol_arr[short_arr]
    ch_list = list(cfg["channels"])
    scales = cfg["channel_scales"]
    corr = np.asarray(cfg["channel_corr"], dtype=np.float64)
    norm_mode = str(cfg["norm_mode"])
    damping_alpha = float(cfg.get("damping_alpha", 0.5))
    k = len(ch_list)

    ch_map = {c: np.asarray(channel_values[c], dtype=np.float64) for c in ch_list if channel_values.get(c) is not None}
    if cfg.get("iceberg_backfill_into_glacier", False) and channel_values.get("iceberg") is not None:
        ice_src = np.asarray(channel_values["iceberg"], dtype=np.float64)
        for gl_name in ("glacier", "g2_cos", "g2_ent"):
            if gl_name in ch_map:
                ch_map[gl_name] = scv2.prepare_glacier_with_backfill(
                    ch_map[gl_name],
                    ice_src,
                    backfill=True,
                    backfill_scale=float(cfg.get("iceberg_backfill_scale", 1.0)),
                )

    z_mat = np.zeros((n_short, k), dtype=np.float64)
    mol_has_mat = np.zeros((n_molecules, k), dtype=bool)
    for ci, ch in enumerate(ch_list):
        if ch not in ch_map:
            continue
        filled, mol_has = scv2.fill_channel_within_mol_min(ch_map[ch], s_mol, n_molecules)
        z_mat[:, ci] = normalize_channel(filled, s_mol, n_molecules, float(scales[ch]), norm_mode, damping_alpha=damping_alpha)
        mol_has_mat[:, ci] = mol_has

    raw_new, mol_scored, _ = _raw_combine_general(
        ch_list, z_mat, mol_has_mat, s_mol, regimes,
        cfg["regime_weights"], cfg["regime_renorm"],
        cfg["global_weights"], float(cfg["global_renorm"]),
        corr,
    )

    mol_has_sl = np.bincount(s_mol, minlength=n_molecules) > 0
    mol_apply = mol_has_sl & mol_scored
    apply_mask = mol_apply[s_mol]

    out = base_sp.copy()
    if apply_mask.any():
        am_mol = s_mol[apply_mask]
        am_raw = raw_new[apply_mask]
        am_base = base_sp[apply_mask]
        if cfg.get("preserve_shortlist_mean", True):
            cnt = np.bincount(am_mol, minlength=n_molecules)
            denom = np.maximum(cnt, 1).astype(np.float64)
            mean_base = np.bincount(am_mol, weights=np.nan_to_num(am_base, nan=0.0), minlength=n_molecules) / denom
            mean_raw = np.bincount(am_mol, weights=am_raw, minlength=n_molecules) / denom
            new_vals = am_raw + (mean_base - mean_raw)[am_mol]
        else:
            new_vals = am_raw
        out[apply_mask] = new_vals

    std_base = scv2.mean_within_mol_std(base_sp, s_mol, n_molecules, valid_mol_mask=mol_apply)
    std_new = scv2.mean_within_mol_std(out, s_mol, n_molecules, valid_mol_mask=mol_apply)
    shrink_pct = (
        round(100.0 * (1.0 - std_new / std_base), 4)
        if (np.isfinite(std_base) and std_base > 0.0 and np.isfinite(std_new))
        else 0.0
    )
    return out, {
        "mean_std_base": round(std_base, 6) if np.isfinite(std_base) else None,
        "mean_std_new": round(std_new, 6) if np.isfinite(std_new) else None,
        "shrinkage_pct": shrink_pct,
    }


def load_cube_bundle(cube_dir: Path | None = None) -> dict[str, Any]:
    """Load dev04_cube tables and compute online-only predicted top-1 formula element classes once."""
    cdir = DC.resolve_cube_dir(cube_dir)
    manifest, molecules, base, chans = DC.load_cube(
        cdir,
        channels=("ranker_ens4", "glacier_v2", "flare_v1_v2", "iceberg_backfill"),
    )
    w_ship = base_combiner.resolve(J.ENS4_WEIGHT_SET)
    a_w = float(w_ship["a"])
    b_w = float(w_ship["b"])
    c_w = float(w_ship["c"])
    f_w = float(w_ship["f"])
    l_w = max(0.0, float(w_ship["l"]))
    an_w = float(w_ship["an"])

    mids_all = molecules["molecule_id"].astype(str).tolist()
    pred_elem_all = predict_top1_element_classes(base, mids_all, fllr_col="formula_llr_fix3")
    molecules = molecules.copy()
    molecules["pred_elem"] = pred_elem_all
    return {
        "cube_dir": cdir,
        "manifest": manifest,
        "molecules": molecules,
        "base": base,
        "channels": chans,
        "weights": {"a": a_w, "b": b_w, "c": c_w, "f": f_w, "l": l_w, "an": an_w},
    }


def _extract_np_shortlist_data(bundle: Mapping[str, Any], regime_scheme: str) -> dict[str, Any]:
    """Extract NP04 shortlist arrays for strict 5-fold OOF fitting (NEVER includes GNPS or external_check)."""
    mols_df = bundle["molecules"]
    base = bundle["base"]
    chans = bundle["channels"]
    w = bundle["weights"]

    np_mask = mols_df["dataset"].isin(DC.NP_DATASETS) & (mols_df["fold"].astype(str) != "external_check")
    np_mols = mols_df.loc[np_mask].reset_index(drop=True)
    np_mids = np_mols["molecule_id"].astype(str).tolist()
    mp = {m: i for i, m in enumerate(np_mids)}
    n_mol = len(np_mids)

    row_mask = base["molecule_id"].astype(str).isin(mp).to_numpy() & base["in_shortlist"].to_numpy(dtype=bool)
    idx = np.flatnonzero(row_mask)
    sub = base.iloc[idx]
    mol_short = sub["molecule_id"].astype(str).map(mp).to_numpy(np.int64)

    prior = np.nan_to_num(sub["prior"].to_numpy(np.float64), nan=0.0)
    fllr = np.nan_to_num(sub["formula_llr_fix3"].to_numpy(np.float64), nan=0.0)
    frag = np.nan_to_num(sub["raw_frag_v2"].to_numpy(np.float64), nan=0.0)
    loss = np.nan_to_num(sub["raw_loss_v2"].to_numpy(np.float64), nan=0.0)
    ana = np.nan_to_num(sub["raw_ana"].to_numpy(np.float64), nan=0.0)
    fla = w["f"] * frag + w["l"] * loss + w["an"] * ana
    frozen_pf = prior + w["a"] * fllr + fla

    rk_df = chans["ranker_ens4"]
    gl_df = chans["glacier_v2"]
    fl_df = chans["flare_v1_v2"]
    ic_df = chans["iceberg_backfill"]

    rk_z = rk_df["cos_ens4_zscore_mean"].to_numpy(np.float64)[idx]
    g2_h = gl_df["g2_hybrid"].to_numpy(np.float64)[idx]
    # Baseline spectral anchor matching wave_d_s4 / judge.py exactly
    base_anchor = w["b"] * np.nan_to_num(rk_z, nan=0.0) + np.where(np.isfinite(g2_h), w["c"] * g2_h, 0.0)
    # Use the actual wave_d_s4 combiner_v2 output as target_std anchor so shrinkage is measured vs wave_d_s4!
    cv2_cfg, _ = scv2.load_config(J.DEFAULT_COMBINER_V2)
    adduct_regimes = np_mols["regime"].astype(str).tolist()
    wave_d_sp, _ = scv2.apply_combiner(
        cv2_cfg,
        mol_short,
        np.arange(len(idx), dtype=np.int64),
        n_mol,
        {
            "ranker": rk_z,
            "glacier": g2_h,
            "flare_v1": fl_df["flare_v1_score_legacy"].to_numpy(np.float64)[idx],
            "flare_v2": fl_df["flare_v2_score_fe"].to_numpy(np.float64)[idx],
            "iceberg": ic_df["iceberg_hybrid"].to_numpy(np.float64)[idx],
        },
        base_anchor,
        adduct_regimes,
    )

    ch_vals = {
        "ranker": rk_z,
        "cos_A_ema": rk_df["cos_A_ema"].to_numpy(np.float64)[idx],
        "cos_B_ema": rk_df["cos_B_ema"].to_numpy(np.float64)[idx],
        "cos_sim67": rk_df["cos_sim67"].to_numpy(np.float64)[idx],
        "cos_final30B": rk_df["cos_final30B"].to_numpy(np.float64)[idx],
        "glacier": g2_h,
        "g2_cos": gl_df["g2_cos"].to_numpy(np.float64)[idx],
        "g2_ent": gl_df["g2_ent"].to_numpy(np.float64)[idx],
        "g2_fwd_cov": gl_df["g2_fwd_cov"].to_numpy(np.float64)[idx],
        "flare_v1": fl_df["flare_v1_score_legacy"].to_numpy(np.float64)[idx],
        "flare_v2": fl_df["flare_v2_score_fe"].to_numpy(np.float64)[idx],
        "iceberg": ic_df["iceberg_hybrid"].to_numpy(np.float64)[idx],
    }

    regimes = build_regimes(np_mols, np_mols["pred_elem"].tolist(), regime_scheme)
    folds = np_mols["fold"].astype(str).to_numpy()
    return {
        "n_mol": n_mol,
        "mol_short": mol_short,
        "ch_vals": ch_vals,
        "base_anchor": base_anchor,
        "wave_d_sp": wave_d_sp,
        "frozen_pf": frozen_pf,
        "is_ans": sub["is_answer"].to_numpy(dtype=bool),
        "regimes": regimes,
        "folds": folds,
    }


def fit_oof_combiners(
    bundle: Mapping[str, Any],
    *,
    channels: Sequence[str],
    regime_scheme: str = "global",
    norm_mode: str = "global_scale",
    damping_alpha: float = 0.5,
    l2_prior_lambda: float = 0.02,
    context_l2_lambda: float = 2.0,
    min_regime_mols: int = 25,
) -> dict[str, dict[str, Any]]:
    """Fit 5 strict out-of-fold combiners on `np_0_4` (`fold != f` for each `f in '0'..'4'`)."""
    data = _extract_np_shortlist_data(bundle, regime_scheme)
    folds = data["folds"]
    out: dict[str, dict[str, Any]] = {}
    for f in ("0", "1", "2", "3", "4"):
        tr_mask = folds != f
        cfg = fit_regime_combiner(
            data["mol_short"],
            data["n_mol"],
            channels,
            data["ch_vals"],
            data["wave_d_sp"],
            data["frozen_pf"],
            data["is_ans"],
            data["regimes"],
            tr_mask,
            regime_scheme=regime_scheme,
            norm_mode=norm_mode,
            damping_alpha=damping_alpha,
            l2_prior_lambda=l2_prior_lambda,
            context_l2_lambda=context_l2_lambda,
            min_regime_mols=min_regime_mols,
            iceberg_backfill_into_glacier=True,
        )
        cfg["held_out_fold"] = f
        cfg["n_train_np_mols"] = int(tr_mask.sum())
        out[f] = cfg
    return out


# ---------------------------------------------------------------------------------------------------
# Official `judge.py cube --hook` adapter (evaluates OOF combiners through judge.py with zero leakage)
# ---------------------------------------------------------------------------------------------------

_HOOK_CACHE: dict[str, Any] = {}


def _get_hook_state(spec: Mapping[str, Any]) -> dict[str, Any]:
    cfg_path = spec.get("hook_oof_json")
    if not cfg_path:
        raise ValueError("regime_combiner:judge_hook requires --override hook_oof_json=<path>")
    key = str(Path(cfg_path).resolve())
    if key not in _HOOK_CACHE:
        oof_cfgs = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        bundle = load_cube_bundle()
        _HOOK_CACHE[key] = {"oof_cfgs": oof_cfgs, "bundle": bundle}
    return _HOOK_CACHE[key]


def judge_hook(ds: str, ctx: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray | None, Any]:
    """`judge.py cube --hook pipeline.results.track1_regime_combiner.regime_combiner:judge_hook`.

    Replaces ONLY the shortlisted spectral score (`new_sp`) with the strict OOF fold model for each
    molecule's fold (`fold` -> `oof_cfgs[fold]`). All database priors, `a * formula_llr_fix3`,
    `frag/loss/ana`, and library promotion rules remain 100% untouched!
    """
    state = _get_hook_state(ctx["spec"])
    oof_cfgs: Mapping[str, Any] = state["oof_cfgs"]
    bundle = state["bundle"]
    w = bundle["weights"]

    sub: pd.DataFrame = ctx["candidates"]
    mol_meta: pd.DataFrame = ctx["molecules"]
    mols: list[str] = ctx["mols"]
    mol_arr: np.ndarray = ctx["mol_arr"]
    short: np.ndarray = ctx["short"]
    n_mol = len(mols)

    # Align cube channels to `sub` via original DataFrame index (sub is base.iloc[ds_idx])
    row_idx = sub.index.to_numpy(dtype=np.int64)
    chans = bundle["channels"]
    rk_df = chans["ranker_ens4"]
    gl_df = chans["glacier_v2"]
    fl_df = chans["flare_v1_v2"]
    ic_df = chans["iceberg_backfill"]

    sl_idx = row_idx[short]
    rk_z_sl = rk_df["cos_ens4_zscore_mean"].to_numpy(np.float64)[sl_idx]
    g2_h_sl = gl_df["g2_hybrid"].to_numpy(np.float64)[sl_idx]
    base_anchor = w["b"] * np.nan_to_num(rk_z_sl, nan=0.0) + np.where(np.isfinite(g2_h_sl), w["c"] * g2_h_sl, 0.0)

    # Compute exact wave_d_s4 shortlist spectral baseline for shortlist-mean preservation
    cv2_cfg, _ = scv2.load_config(J.DEFAULT_COMBINER_V2)
    adduct_regimes = mol_meta["regime"].astype(str).tolist()
    wave_d_sp, _ = scv2.apply_combiner(
        cv2_cfg,
        mol_arr,
        short,
        n_mol,
        {
            "ranker": rk_z_sl,
            "glacier": g2_h_sl,
            "flare_v1": fl_df["flare_v1_score_legacy"].to_numpy(np.float64)[sl_idx],
            "flare_v2": fl_df["flare_v2_score_fe"].to_numpy(np.float64)[sl_idx],
            "iceberg": ic_df["iceberg_hybrid"].to_numpy(np.float64)[sl_idx],
        },
        base_anchor,
        adduct_regimes,
    )

    ch_vals_sl = {
        "ranker": rk_z_sl,
        "cos_A_ema": rk_df["cos_A_ema"].to_numpy(np.float64)[sl_idx],
        "cos_B_ema": rk_df["cos_B_ema"].to_numpy(np.float64)[sl_idx],
        "cos_sim67": rk_df["cos_sim67"].to_numpy(np.float64)[sl_idx],
        "cos_final30B": rk_df["cos_final30B"].to_numpy(np.float64)[sl_idx],
        "glacier": g2_h_sl,
        "g2_cos": gl_df["g2_cos"].to_numpy(np.float64)[sl_idx],
        "g2_ent": gl_df["g2_ent"].to_numpy(np.float64)[sl_idx],
        "g2_fwd_cov": gl_df["g2_fwd_cov"].to_numpy(np.float64)[sl_idx],
        "flare_v1": fl_df["flare_v1_score_legacy"].to_numpy(np.float64)[sl_idx],
        "flare_v2": fl_df["flare_v2_score_fe"].to_numpy(np.float64)[sl_idx],
        "iceberg": ic_df["iceberg_hybrid"].to_numpy(np.float64)[sl_idx],
    }

    # Build online-only regimes for this dataset's molecules
    sample_cfg = oof_cfgs["0"]
    scheme = str(sample_cfg["regime_scheme"])
    pred_map = dict(zip(bundle["molecules"]["molecule_id"].astype(str), bundle["molecules"]["pred_elem"].astype(str)))
    pred_elems = [pred_map.get(str(m), "unknown") for m in mols]
    regimes = build_regimes(mol_meta, pred_elems, scheme)

    # Apply strict OOF fold model per molecule fold
    folds = mol_meta["fold"].astype(str).to_numpy()
    s_mol = mol_arr[short]
    new_sp = wave_d_sp.copy()
    for f_val in sorted(set(folds.tolist())):
        cfg_f = oof_cfgs.get(f_val, oof_cfgs["0"])
        sp_f, _ = apply_regime_combiner(
            cfg_f,
            mol_arr,
            short,
            n_mol,
            ch_vals_sl,
            wave_d_sp,
            regimes,
        )
        m_mask = (folds == f_val)[s_mol]
        new_sp[m_mask] = sp_f[m_mask]

    tot = ctx["tot"].copy()
    # Replace ONLY the spectral combiner delta on shortlist rows (priors + formula_llr + frag/loss/ana untouched!)
    tot[short] = tot[short] - wave_d_sp + new_sp
    return tot, ctx["lib_sim"], ctx["lib_cut"]
