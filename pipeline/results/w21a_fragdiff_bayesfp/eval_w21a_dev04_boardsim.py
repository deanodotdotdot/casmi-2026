#!/usr/bin/env python3
"""0-CU Downstream Evaluation Suite for Wave 21A (`w21a-fragdiff-bayesfp`).

Strictly anchored on `0.501` (`w18_0500_lse_fiora_v2` = `LSE + FIORA v2`) via exact 1e-12
baseline reconstruction from `pipeline/results/w20b_keep1_rrf_massprior/data_loader.py` and
`boardsim_ac dev_2_3 (m7_probes)` replay matching `eval_lse_fiora_boardsim.py`.

Strict anti-leakage & scientific locks:
  - ZERO CASMI / `sealed_1_3` / `S_conf` reads (`DC.assert_no_casmi` enforced).
  - `np.load(..., allow_pickle=False)` only.
  - Exact variance lock `stdR == 1.0`, `0%` prior shrinkage, `weight >= 0`, NO prior refit.
  - `timsbench` is 100% zero-shot holdout (never used in OOF selection).

Evaluates:
  1. Solo MRR@25 on `Enveda (168)`, `TIMS Bench (17)`, `Public NP (844)`, `GNPS (2,341)`,
     `dev_0_4 (3,370)` across `bayes_llr`, `bayes_llr_g05`, `idf_tanimoto`, `bern_ll`, `prob_cos`
     (`mean` vs `lse_v1` / `bit_lse`).
  2. Pairwise candidate-score correlations (median per-mol Spearman & Pearson `r`, both
     all-shortlist and same-formula) vs `GLACIER v2`, `FIORA v2`, `ens4`, `FLARE v1`, `FLARE v2`,
     `W13-C1`, `AnaCross`.
  3. `S0-2` Exposure DiD audit (`train_pos` and `real_non_e180` from `pack/molecules.parquet`,
     checking `<= +0.05 z`).
  4. `P3 blind` (empty-peak `== 0.0` + peak-m/z-shuffled MRR collapse) & `P3 stereo == 0.0`.
  5. Strict nested 5-fold OOF fusion on top of `0.501` (`stdR == 1.0`, `0%` prior shrinkage,
     `weight >= 0`) testing BOTH:
       (A) Additive variance-locked spectral residual
       (B) `combiner_v2` ranker-slot blend (`rk_v` + `w21a`, exact per-mol mean/std preservation)
     on BOTH `dev04_cube` (`noref`, `twins`, `nolib`, paired bootstrap 95% CIs) AND
     `boardsim_ac dev_2_3` (`m7_probes`, cluster-bootstrap 95% CIs across C1/C2A/C2B/C3A/C3B).
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import multiprocessing as mp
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.evaluation import orthogonal_scorecard as OS  # noqa: E402
from pipeline.evaluation.orthogonal_scorecard import DEV_DATASET_HASHES, KEY_COLS  # noqa: E402
from pipeline.fiora_timstof.prod_scorer import blend_fiora_into_glacier_slot  # noqa: E402
from pipeline.isomer_rank import batch_delta_net as BDN  # noqa: E402
from pipeline.isomer_rank import spectral_combiner_v2 as scv2  # noqa: E402
from pipeline.orth_anacross import prod_scorer as PS  # noqa: E402
from pipeline.orth_anacross import score_s_sel as SS  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.results.track1a_library_v2.t1a_v2_cube_hook import apply_t1a_v2_library  # noqa: E402
from pipeline.results.w15_ma1a_combiner_v2.eval_ma1a_combiner_v2 import _zscore_per_mol  # noqa: E402
from pipeline.results.w15_ma1a_lite.w13c1_blend_hook import read_board_manifest  # noqa: E402
from pipeline.results.w18_c2a_full16_w13c1.run_part_b_oof_and_boardsim import _m7_board_delta  # noqa: E402
from pipeline.results.w20b_keep1_rrf_massprior.data_loader import (  # noqa: E402
    M7_PROBES_JSON,
    load_dev04_bundle,
    paired_ci,
)
from pipeline.subformula_ranker import scorer as SR_SCORER  # noqa: E402

DEFAULT_PACK_MOLS = Path("/home/dean/mass-spec/build/w18b_c2a_fiora_ik14_v2/pack/molecules.parquet")
OUT_DIR = Path(__file__).resolve().parent

SOLO_METRIC_COLS: tuple[str, ...] = (
    "u16_bayes_llr_mean",
    "u16_bayes_llr_lse",
    "u16_bayes_llr_bit_lse",
    "u16_bayes_llr_g05_mean",
    "u16_bayes_llr_g05_bit_lse",
    "u16_idf_tanimoto_mean",
    "u16_idf_tanimoto_lse",
    "u16_bern_ll_mean",
    "u16_bern_ll_lse",
    "u16_bern_ll_bit_lse",
    "u16_prob_cos_mean",
    "u16_prob_cos_lse",
)

FUSION_METRIC_CANDIDATES: tuple[str, ...] = (
    "u16_bayes_llr_mean",
    "u16_bayes_llr_bit_lse",
    "u16_bayes_llr_g05_mean",
    "u16_idf_tanimoto_mean",
    "u16_idf_tanimoto_lse",
    "u16_bern_ll_mean",
    "u16_prob_cos_mean",
)

ADDITIVE_WEIGHT_GRID: tuple[float, ...] = (0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20, 0.25)
RANKER_SLOT_ALPHA_GRID: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- core variance-locked helpers


def variance_locked_additive_blend(
    base_sp: np.ndarray,
    new_sig: np.ndarray,
    mol_idx: np.ndarray,
    n_mol: int,
    weight: float,
) -> tuple[np.ndarray, dict[str, float]]:
    """Variance-locked per-molecule additive residual (`stdR == 1.0`, `0%` prior shrinkage, `weight >= 0`).

    For each molecule `m` where both `base_sp` and `new_sig` have finite variance:
      comb = z(base_sp) + weight * z(new_sig)
      out  = mean(base_sp) + (comb - mean(comb)) * (std(base_sp) / std(comb))
    Guarantees exact per-molecule `std(out) == std(base_sp)` (`stdR == 1.0`) and `mean(out) == mean(base_sp)`.
    """
    w = float(weight)
    if w < 0.0:
        raise ValueError(f"weight must be >= 0.0 (positive-evidence rule), got {w}")
    out = np.asarray(base_sp, dtype=np.float64).copy()
    if w == 0.0 or len(out) == 0:
        return out, {"std_ratio_mean": 1.0, "std_ratio_max_err": 0.0, "n_blended_mols": 0}

    sig = np.asarray(new_sig, dtype=np.float64)
    m_arr = np.asarray(mol_idx, dtype=np.int64)
    order = np.argsort(m_arr, kind="mergesort")
    m_sorted = m_arr[order]
    starts = np.searchsorted(m_sorted, np.arange(n_mol))
    ends = np.r_[starts[1:], len(m_sorted)]

    ratios: list[float] = []
    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        if b - a < 2:
            continue
        rows = order[a:b]
        bv = base_sp[rows]
        sv = sig[rows]
        b_fin = np.isfinite(bv)
        s_fin = np.isfinite(sv)
        if b_fin.sum() < 2 or s_fin.sum() < 2:
            continue
        bv_fill = np.where(b_fin, bv, np.nanmin(bv[b_fin]))
        sv_fill = np.where(s_fin, sv, np.nanmin(sv[s_fin]))
        sd_b = float(np.std(bv_fill))
        sd_s = float(np.std(sv_fill))
        if sd_b <= 1e-12 or sd_s <= 1e-12:
            continue
        mu_b = float(np.mean(bv_fill))
        zb = (bv_fill - mu_b) / sd_b
        zs = (sv_fill - float(np.mean(sv_fill))) / sd_s
        comb = zb + w * zs
        sd_c = float(np.std(comb))
        if sd_c <= 1e-12:
            continue
        blended = mu_b + (comb - float(np.mean(comb))) * (sd_b / sd_c)
        out[rows] = blended
        ratios.append(float(np.std(blended)) / sd_b)

    max_err = max((abs(r - 1.0) for r in ratios), default=0.0)
    return out, {
        "std_ratio_mean": float(np.mean(ratios)) if ratios else 1.0,
        "std_ratio_max_err": float(max_err),
        "n_blended_mols": len(ratios),
    }


def blend_into_ranker_slot(
    rk_arr: np.ndarray,
    new_sig: np.ndarray,
    mol_idx: np.ndarray,
    n_mol: int,
    alpha: float,
) -> tuple[np.ndarray, dict[str, float]]:
    """Per-molecule calibrated blend `(1 - alpha) * z(ranker) + alpha * z(new_sig)` rescaled back
    to `ranker`'s exact per-molecule mean & std (`stdR == 1.0`, `0%` prior shrinkage, `alpha in [0, 1]`).
    """
    a = float(alpha)
    if not (0.0 <= a <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {a}")
    if a == 0.0:
        return np.asarray(rk_arr, dtype=np.float64).copy(), {"std_ratio_mean": 1.0, "std_ratio_max_err": 0.0, "n_blended_mols": 0}
    w_equiv = a / max(1.0 - a, 1e-12) if a < 1.0 else 1e6
    return variance_locked_additive_blend(rk_arr, new_sig, mol_idx, n_mol, weight=w_equiv)


def load_w21a_npz(npz_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load W21A `.npz` strictly with `allow_pickle=False` + companion `.json` if present."""
    s_low = str(npz_path).lower()
    if "casmi" in s_low or "sealed_1_3" in s_low:
        raise PermissionError(f"STRICT LOCK: refused path {npz_path}")
    z = np.load(npz_path, allow_pickle=False)
    data = {k: z[k] for k in z.files}
    z.close()
    df = pd.DataFrame(
        {
            "dataset": data["dataset"].astype(str),
            "molecule_id": data["molecule_id"].astype(str),
            "key": data["key"].astype(str),
            "orig_row": data["orig_row"].astype(np.int64),
        }
    )
    for k, arr in data.items():
        if k not in ("dataset", "molecule_id", "key", "orig_row"):
            df[k] = arr
    rep_path = npz_path.with_suffix(npz_path.suffix + ".json")
    rep = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.is_file() else {}
    return df, rep


# ----------------------------------------------------------------------------- solo MRR & correlations


def _rank_answer(vals: np.ndarray, is_ans: np.ndarray) -> float:
    if not is_ans.any():
        return 1e9
    v = np.nan_to_num(vals, nan=-1e12)
    a_val = float(v[is_ans].max())
    n_gt = int((v > a_val + 1e-12).sum())
    n_eq = int(((np.abs(v - a_val) <= 1e-12) & (~is_ans)).sum())
    return 1.0 + n_gt + 0.5 * n_eq


def compute_solo_mrr25(
    sl_df: pd.DataFrame,
    scores_by_col: dict[str, np.ndarray],
    mols_df: pd.DataFrame,
    masks: dict[str, np.ndarray],
) -> dict[str, dict[str, dict[str, float]]]:
    """Compute solo shortlist MRR@25 and Top-1 across all dev04 datasets for every W21A score column."""
    n_mol = len(mols_df)
    mol_idx = sl_df["mol_idx"].to_numpy(dtype=np.int64)
    is_ans = sl_df["is_answer"].to_numpy(dtype=bool)
    order = np.argsort(mol_idx, kind="mergesort")
    ms = mol_idx[order]
    starts = np.searchsorted(ms, np.arange(n_mol))
    ends = np.r_[starts[1:], len(ms)]

    out: dict[str, dict[str, dict[str, float]]] = {}
    for col, arr in scores_by_col.items():
        rr = np.zeros(n_mol, dtype=np.float64)
        top1 = np.zeros(n_mol, dtype=np.float64)
        for mi in range(n_mol):
            a, b = int(starts[mi]), int(ends[mi])
            if b <= a:
                continue
            rows = order[a:b]
            rk = _rank_answer(arr[rows], is_ans[rows])
            rr[mi] = (1.0 / rk) if rk <= 25.0 else 0.0
            top1[mi] = 1.0 if rk == 1.0 else 0.0
        out[col] = {
            ds_k: {
                "n": int(msk.sum()),
                "mrr25": round(float(rr[msk].mean()) if msk.any() else 0.0, 5),
                "top1": round(float(top1[msk].mean()) if msk.any() else 0.0, 5),
            }
            for ds_k, msk in masks.items()
        }
    return out


def compute_pairwise_correlations(
    w21a_sig: np.ndarray,
    signals_sl: dict[str, np.ndarray],
    mol_idx: np.ndarray,
    formula_key: np.ndarray,
    is_answer: np.ndarray,
    n_mol: int,
) -> dict[str, dict[str, float]]:
    """Compute median per-molecule Spearman & Pearson r vs existing spectral engines
    (both all-shortlist and same-formula candidates)."""
    targets = ("glacier_v2", "fiora_hyb", "fiora_ent", "ens4", "flare_v1", "flare_v2", "w13_comb", "w13_h2", "anacross")
    order = np.argsort(mol_idx, kind="mergesort")
    ms = mol_idx[order]
    starts = np.searchsorted(ms, np.arange(n_mol))
    ends = np.r_[starts[1:], len(ms)]

    res: dict[str, dict[str, float]] = {}
    for name in targets:
        if name not in signals_sl:
            continue
        other = signals_sl[name]
        sp_all, pe_all, sp_sf, pe_sf = [], [], [], []
        for mi in range(n_mol):
            a, b = int(starts[mi]), int(ends[mi])
            if b - a < 3:
                continue
            rows = order[a:b]
            x = w21a_sig[rows]
            y = other[rows]
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() >= 3 and np.std(x[ok]) > 1e-12 and np.std(y[ok]) > 1e-12:
                rs = spearmanr(x[ok], y[ok]).statistic
                rp = pearsonr(x[ok], y[ok]).statistic
                if np.isfinite(rs):
                    sp_all.append(float(rs))
                if np.isfinite(rp):
                    pe_all.append(float(rp))
            ans_r = rows[is_answer[rows]]
            if len(ans_r) > 0:
                fk0 = formula_key[ans_r[0]]
                sf = ok & (formula_key[rows] == fk0)
                if sf.sum() >= 3 and np.std(x[sf]) > 1e-12 and np.std(y[sf]) > 1e-12:
                    rs2 = spearmanr(x[sf], y[sf]).statistic
                    rp2 = pearsonr(x[sf], y[sf]).statistic
                    if np.isfinite(rs2):
                        sp_sf.append(float(rs2))
                    if np.isfinite(rp2):
                        pe_sf.append(float(rp2))
        res[name] = {
            "n_mols_all": len(sp_all),
            "median_spearman_all": round(float(np.median(sp_all)) if sp_all else float("nan"), 4),
            "median_pearson_all": round(float(np.median(pe_all)) if pe_all else float("nan"), 4),
            "n_mols_same_formula": len(sp_sf),
            "median_spearman_sf": round(float(np.median(sp_sf)) if sp_sf else float("nan"), 4),
            "median_pearson_sf": round(float(np.median(pe_sf)) if pe_sf else float("nan"), 4),
        }
    return res


# ----------------------------------------------------------------------------- S0-2 Exposure DiD audit


def parse_exposure_did_summary(exp: dict[str, Any]) -> dict[str, Any]:
    """Extract repo strict gate (`status_strict`, `ci_hi <= +0.10 z`) and point-estimate
    `<= +0.05 z` check from `SS.exposure_did(...)` return structure."""
    gate = exp.get("gate") or {}
    status_strict = str(gate.get("status_strict", "NOT_COMPUTED"))
    rule_strict = str(gate.get("rule_strict", ""))
    tp = (exp.get("train_pos") or {}).get("did_signal_minus_control") or {}
    raw_est = tp.get("mean_dz")
    ci95 = tp.get("ci95") or [None, None]
    ci_lo = float(ci95[0]) if (len(ci95) >= 2 and ci95[0] is not None and np.isfinite(float(ci95[0]))) else None
    ci_hi = float(ci95[1]) if (len(ci95) >= 2 and ci95[1] is not None and np.isfinite(float(ci95[1]))) else None
    est = float(raw_est) if (raw_est is not None and np.isfinite(float(raw_est))) else None
    return {
        "status_strict": status_strict,
        "rule_strict": rule_strict,
        "pass_strict_gate": status_strict == "PASS",
        "did_mean_dz": est,
        "did_ci95_lo": ci_lo,
        "did_ci95_hi": ci_hi,
        "n_strata": int(tp.get("n_strata", 0)),
        "clusters": int(tp.get("clusters", 0)),
        "pass_est_le_0p05": bool(est is not None and est <= 0.05),
    }


def compute_s02_exposure_did(
    w21a_df: pd.DataFrame,
    signal_col: str,
    pack_mols_path: Path,
) -> dict[str, Any]:
    """Exact `S0-2` Exposure DiD audit on `S_sel` (`population='sel'`, `S_conf` never loaded)
    against `flare_v2` for BOTH `train_pos` (all train IK14s) AND `real_non_e180`."""
    if not pack_mols_path.is_file():
        return {"status": "skipped_missing_pack_mols"}

    U = OS.load_dev04_universe(population="sel", exclude_inspected=True)
    sig_frame = w21a_df[["dataset", "molecule_id", "key", "orig_row", signal_col]].rename(columns={signal_col: "score"})
    aligned_sig = U.align(sig_frame, "score")

    pm = pq.read_table(pack_mols_path, columns=["ik14", "is_val", "has_non_e180"]).to_pandas()
    train_all_ik14 = set(pm.loc[~pm["is_val"].astype(bool), "ik14"].astype(str).str[:14])
    train_ne_ik14 = set(
        pm.loc[(~pm["is_val"].astype(bool)) & pm["has_non_e180"].astype(bool), "ik14"].astype(str).str[:14]
    )

    did_df = U.rows[["dataset", "molecule_id", "key", "is_answer"]].copy()
    mol_scaf = dict(zip(U.molecules["molecule_id"].astype(str), U.molecules["scaffold_group_id"].astype(str)))
    did_df["scaffold_group_id"] = did_df["molecule_id"].astype(str).map(mol_scaf)
    did_df["sig"] = aligned_sig
    did_df["flare_v2"] = U.rows["flare_v2"].to_numpy(dtype=np.float64)

    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp_cache: dict[str, Any] = {}

    def _fp(smi: str):
        f = fp_cache.get(smi)
        if f is None:
            m = Chem.MolFromSmiles(smi)
            f = gen.GetFingerprint(m) if m is not None else None
            fp_cache[smi] = f
        return f

    smis = U.rows["smiles"].astype(str).to_numpy()
    tani_to_ans = np.zeros(len(U.rows), dtype=np.float64)
    for m_i in range(U.n_molecules):
        r0, r1 = int(U.group_ptr[m_i]), int(U.group_ptr[m_i + 1])
        afp = _fp(smis[int(U.answer_idx[m_i])])
        if afp is None:
            continue
        for r in range(r0, r1):
            rfp = _fp(smis[r])
            if rfp is not None:
                tani_to_ans[r] = DataStructs.TanimotoSimilarity(afp, rfp)
    did_df["tbin"] = pd.cut(tani_to_ans, bins=[-0.01, 0.3, 0.5, 0.7, 1.01], labels=False).astype(int)
    r_keys = did_df["key"].astype(str).str[:14]

    did_all = did_df.copy()
    did_all["exposure"] = np.where(r_keys.isin(train_all_ik14), "train_pos", "unseen")
    exp_all = SS.exposure_did(did_all, "sig", "flare_v2", n_boot=2000)

    did_ne = did_df.copy()
    did_ne["exposure"] = np.where(r_keys.isin(train_ne_ik14), "train_pos", "unseen")
    exp_ne = SS.exposure_did(did_ne, "sig", "flare_v2", n_boot=2000)

    sum_all = parse_exposure_did_summary(exp_all)
    sum_ne = parse_exposure_did_summary(exp_ne)

    return {
        "signal_col": signal_col,
        "train_pos": exp_all,
        "real_non_e180": exp_ne,
        "train_pos_summary": sum_all,
        "real_non_e180_summary": sum_ne,
        "pass_strict_gate_train_pos": sum_all["pass_strict_gate"],
        "pass_strict_gate_real_non_e180": sum_ne["pass_strict_gate"],
        "pass_est_le_0p05_train_pos": sum_all["pass_est_le_0p05"],
        "pass_est_le_0p05_real_non_e180": sum_ne["pass_est_le_0p05"],
    }


# ----------------------------------------------------------------------------- nested 5-fold OOF on top of 0.501


def _pick_arm_on_mask(
    rr_by_arm: dict[tuple[str, float], dict[str, np.ndarray]],
    rr_base: dict[str, np.ndarray],
    train_mask: np.ndarray,
    ds_mols: np.ndarray,
) -> tuple[str, float]:
    """Select `(metric, param)` strictly on `train_mask` maximizing noref MRR subject to
    non-negative Enveda delta on `train_mask` (ties prefer smaller param / 0.0)."""
    env_tr = train_mask & (ds_mols == "enveda_natural_products")
    best_key: tuple[str, float] | None = None
    best_obj = -1e18
    for arm_k in sorted(rr_by_arm.keys(), key=lambda x: (x[1], x[0])):
        rr_nr = rr_by_arm[arm_k]["noref"]
        env_delta = float((rr_nr[env_tr] - rr_base["noref"][env_tr]).mean()) if env_tr.any() else 0.0
        if env_delta < -1e-9:
            continue
        obj = float(rr_nr[train_mask].mean()) if train_mask.any() else -1e18
        if obj > best_obj + 1e-12:
            best_obj = obj
            best_key = arm_k
    if best_key is None:
        for arm_k in rr_by_arm:
            if arm_k[1] == 0.0:
                return arm_k
        return sorted(rr_by_arm.keys())[0]
    return best_key


def pick_strict_non_dev23_arm(
    rr_by_arm: dict[tuple[str, float], dict[str, np.ndarray]],
    rr_base: dict[str, np.ndarray],
    folds: np.ndarray,
    ds_mols: np.ndarray,
    *,
    allowed_folds: tuple[str, ...] = ("0", "1", "4"),
) -> dict[str, Any]:
    """Strictly out-of-fold selection for `boardsim_ac dev_2_3`: uses ONLY non-`dev_2_3` folds
    `{0, 1, 4}` and excludes `timsbench` (ZERO `dev_2_3` folds `2, 3` or `timsbench` touched)."""
    not_tb = ds_mols != "timsbench_plant_standards"
    mask_014 = np.isin(folds, list(allowed_folds)) & not_tb
    pick = _pick_arm_on_mask(rr_by_arm, rr_base, mask_014, ds_mols)
    return {
        "metric": pick[0],
        "param": float(pick[1]),
        "selection_folds": list(allowed_folds),
        "n_selection_mols": int(mask_014.sum()),
    }


def build_nested_oof_sp(
    sp_by_arm: dict[tuple[str, float], np.ndarray],
    chosen_by_fold: dict[str, dict[str, Any]],
    folds: np.ndarray,
    ds_mols: np.ndarray,
    s_mol: np.ndarray,
    sp_base: np.ndarray,
) -> np.ndarray:
    """Assemble exact per-fold nested OOF shortlist spectral vector (each fold `f` uses only the
    arm selected on folds `!= f`, and `timsbench` uses the non-timsbench pick)."""
    out = np.asarray(sp_base, dtype=np.float64).copy()
    row_folds = folds[s_mol]
    row_ds = ds_mols[s_mol]
    not_tb_rows = row_ds != "timsbench_plant_standards"
    for f in ("0", "1", "2", "3", "4"):
        c = chosen_by_fold[f]
        arm_sp = sp_by_arm[(c["metric"], float(c["param"]))]
        m_r = (row_folds == f) & not_tb_rows
        out[m_r] = arm_sp[m_r]
    tb_c = chosen_by_fold["timsbench_zeroshot"]
    tb_sp = sp_by_arm[(tb_c["metric"], float(tb_c["param"]))]
    out[~not_tb_rows] = tb_sp[~not_tb_rows]
    return out


def select_oof_nested(
    rr_by_arm: dict[tuple[str, float], dict[str, np.ndarray]],
    rr_base: dict[str, np.ndarray],
    folds: np.ndarray,
    ds_mols: np.ndarray,
    masks: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Strict nested 5-fold OOF selection (ZERO in-sample tuning, `timsbench` 100% zero-shot holdout).

    For each held-out fold `f` in `{"0","1","2","3","4"}`:
      - Uses ONLY molecules with `fold != f` and `dataset != "timsbench_plant_standards"`.
      - Picks `(metric, param)` maximizing `dev04` noref MRR on the 4 train folds, subject to
        non-negative `enveda_0_4` delta on those 4 train folds (ties prefer smaller param / 0.0).
      - Applies that setting to held-out fold `f`.
    For `timsbench` (100% zero-shot): picks setting using ALL non-timsbench folds `0..4`.
    Also computes `non_dev23_pick_folds_014` strictly on folds `{0, 1, 4}` (excluding `dev_2_3`
    folds `2, 3` and `timsbench`) for leak-free `boardsim_ac dev_2_3` selection.
    """
    fold_list = ("0", "1", "2", "3", "4")
    not_tb = ds_mols != "timsbench_plant_standards"

    oof_rr = {m: rr_base[m].copy() for m in ("noref", "twins", "nolib")}
    chosen_by_fold: dict[str, dict[str, Any]] = {}
    for f in fold_list:
        val_m = (folds == f) & not_tb
        tr_m = (folds != f) & not_tb
        pick = _pick_arm_on_mask(rr_by_arm, rr_base, tr_m, ds_mols)
        chosen_by_fold[f] = {"metric": pick[0], "param": float(pick[1])}
        for mode in ("noref", "twins", "nolib"):
            oof_rr[mode][val_m] = rr_by_arm[pick][mode][val_m]

    tb_pick = _pick_arm_on_mask(rr_by_arm, rr_base, not_tb, ds_mols)
    chosen_by_fold["timsbench_zeroshot"] = {"metric": tb_pick[0], "param": float(tb_pick[1])}
    tb_mask = ds_mols == "timsbench_plant_standards"
    for mode in ("noref", "twins", "nolib"):
        oof_rr[mode][tb_mask] = rr_by_arm[tb_pick][mode][tb_mask]

    summary_modes: dict[str, dict[str, Any]] = {}
    for mode in ("noref", "twins", "nolib"):
        summary_modes[mode] = {k: paired_ci(oof_rr[mode], rr_base[mode], msk) for k, msk in masks.items()}

    pick_014 = pick_strict_non_dev23_arm(rr_by_arm, rr_base, folds, ds_mols)
    return {
        "chosen_by_fold": chosen_by_fold,
        "by_mode": summary_modes,
        "global_pick_non_tb": {"metric": tb_pick[0], "param": float(tb_pick[1])},
        "non_dev23_pick_folds_014": pick_014,
    }


def _build_pre_bdn_ctx_cache(bundle: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], Any]:
    """Build exact pre-BDN per-dataset contexts matching `eval_lse_fiora_oof.py` for live BDN replay."""
    dev_ds = sorted(DEV_DATASET_HASHES.keys())
    DC.assert_no_casmi(dev_ds)
    ds_filt = [("dataset", "in", dev_ds)]
    mols = bundle["mols"]
    sl_full = bundle["sl_full"]
    w_ship = bundle["w_ship"]
    a_w, b_w = float(w_ship["a"]), float(w_ship["b"])
    f_w, l_w, an_w = float(w_ship["f"]), max(0.0, float(w_ship["l"])), float(w_ship["an"])

    mids_all = mols["molecule_id"].astype(str).tolist()
    want_mids = set(mids_all)
    mid_to_idx = {mid: i for i, mid in enumerate(mids_all)}
    mol_meta_by_id = mols.set_index(mols["molecule_id"].astype(str))

    base = pq.read_table(INPUTS / "dev04_cube" / "base_candidates.parquet", filters=ds_filt).to_pandas()
    base = base[base["molecule_id"].astype(str).isin(want_mids)].reset_index(drop=True)
    ch_rk = pq.read_table(INPUTS / "dev04_cube" / "channels" / "ranker_ens4.parquet", filters=ds_filt).to_pandas()
    base = base.merge(ch_rk[[*KEY_COLS, "cos_ens4_zscore_mean"]], on=list(KEY_COLS), how="left", validate="one_to_one")

    ds_col = base["dataset"].astype(str).to_numpy()
    rk_full = base["cos_ens4_zscore_mean"].to_numpy(np.float64)
    prior_full = np.nan_to_num(base["prior"].to_numpy(np.float64), nan=0.0)
    fllr_full = np.nan_to_num(base["formula_llr_fix3"].to_numpy(np.float64), nan=0.0)
    fla_full = (
        f_w * np.nan_to_num(base["raw_frag_v2"].to_numpy(np.float64), nan=0.0)
        + l_w * np.nan_to_num(base["raw_loss_v2"].to_numpy(np.float64), nan=0.0)
        + an_w * np.nan_to_num(base["raw_ana"].to_numpy(np.float64), nan=0.0)
    )
    sl_key_to_pos = {
        (str(d), str(m), str(k), int(r)): int(i)
        for i, (d, m, k, r) in enumerate(zip(sl_full["dataset"], sl_full["molecule_id"], sl_full["key"], sl_full["orig_row"]))
    }
    sl_pos_full = np.array(
        [
            sl_key_to_pos.get((str(d), str(m), str(k), int(r)), -1)
            for d, m, k, r in zip(base["dataset"], base["molecule_id"], base["key"], base["orig_row"])
        ],
        dtype=np.int64,
    )
    base_arr_spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=INPUTS / "dev04_cube")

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
        molecules_ds = mol_meta_by_id.loc[mols_ds].reset_index(drop=True)
        lib_by_mode = {}
        for mode in ("noref", "twins", "nolib"):
            if mode == "nolib":
                lib_by_mode[mode] = (None, 0.75)
            else:
                ctx_tmp = {
                    "mode": mode, "mols": mols_ds, "mol_arr": mol_arr_ds, "short": short_ds,
                    "tot": tot_non_sl.copy(), "lib_sim": None, "lib_cut": 0.75,
                    "candidates": sub, "molecules": molecules_ds, "spec": base_arr_spec,
                }
                _, lib_v, cut_v = apply_t1a_v2_library(ds, ctx_tmp)
                lib_by_mode[mode] = (lib_v, cut_v)
        ds_ctx_cache[ds] = {
            "sub": sub,
            "mols": mols_ds,
            "mol_arr": mol_arr_ds,
            "n_mol": len(mols_ds),
            "mol_global_idx": np.array([mid_to_idx[m] for m in mols_ds], dtype=np.int64),
            "short": short_ds,
            "sl_pos": sl_pos_ds,
            "tot_non_sl": tot_non_sl,
            "pf_fla_sl": pf_fla_sl,
            "frank": sub["formula_rank"].to_numpy(np.int64),
            "is_ans": sub["is_answer"].to_numpy(dtype=bool),
            "molecules": molecules_ds,
            "lib_by_mode": lib_by_mode,
        }
    return ds_ctx_cache, base_arr_spec


def _eval_sp_on_dev04(
    ds_ctx_cache: dict[str, dict[str, Any]],
    base_arr_spec: Any,
    n_mol: int,
    sp_short_no_fla: np.ndarray,
) -> dict[str, np.ndarray]:
    """Evaluate shortlist spectral array `sp_short_no_fla` (without `fla_sl`, exact `sp_fiora_base` slot)
    through exact live `T1a_v2` + `BDN.cube_hook_recommended` across all 4 dev04 datasets and 3 modes."""
    out = {m: np.zeros(n_mol, dtype=np.float64) for m in ("noref", "twins", "nolib")}
    for ds in DC.DEV_DATASETS:
        d = ds_ctx_cache[ds]
        for mode in ("noref", "twins", "nolib"):
            tot = d["tot_non_sl"].copy()
            tot[d["short"]] = d["pf_fla_sl"] + sp_short_no_fla[d["sl_pos"]]
            lib_v, cut_v = d["lib_by_mode"][mode]
            ctx_bdn = {
                "mode": mode,
                "mols": d["mols"],
                "mol_arr": d["mol_arr"],
                "short": d["short"],
                "tot": tot.copy(),
                "lib_sim": None if lib_v is None else lib_v.copy(),
                "lib_cut": cut_v.copy() if isinstance(cut_v, np.ndarray) else cut_v,
                "candidates": d["sub"],
                "molecules": d["molecules"],
                "spec": base_arr_spec,
            }
            tot_m, lib_m, cut_m = BDN.cube_hook_recommended(ds, ctx_bdn)
            _, rr = J._eval_mrr_fast(d["mol_arr"], d["n_mol"], tot_m, d["frank"], d["is_ans"], lib_arr=lib_m, cutoff=cut_m)
            out[mode][d["mol_global_idx"]] = np.nan_to_num(rr, nan=0.0)
    return out


# ----------------------------------------------------------------------------- boardsim_ac dev_2_3 parallel replay

_BS_SHARED: dict[str, Any] = {}


def _bs_worker(arm_name: str):
    t_a = time.monotonic()
    sh = _BS_SHARED
    lut = sh["luts"][arm_name]
    bctx = sh["bctx"]
    boards = sh["boards"]
    spec_now13 = sh["spec_now13"]
    bdn_pairs = sh["bdn_pairs"]
    orig_prep = sh["orig_prep"]
    base_prep_cache = sh["base_prep_cache"]
    arm_cache: dict[tuple[str, str, str], Any] = {}

    def wrapped_prep(c_ctx, ds, mid, stratum, sp_spec, **kw):
        k = (str(ds), str(mid), str(stratum))
        hit = arm_cache.get(k)
        if hit is not None:
            return hit
        df0, excl = base_prep_cache[k]
        mm = lut.get((str(ds), str(mid)))
        if df0.empty or not mm:
            arm_cache[k] = (df0, excl)
            return df0, excl
        sl_idx = np.flatnonzero(df0["in_shortlist"].to_numpy(dtype=bool))
        if len(sl_idx) == 0:
            arm_cache[k] = (df0, excl)
            return df0, excl
        ks_l = df0["key"].astype(str).to_numpy()[sl_idx]
        sp_all = df0["sp_all"].to_numpy(dtype=np.float64).copy()
        tot = df0["tot_base"].to_numpy(dtype=np.float64).copy()
        old_sl = sp_all[sl_idx].copy()
        new_sl = old_sl.copy()
        matched = 0
        for j, kk in enumerate(ks_l):
            if kk in mm:
                new_sl[j] = mm[kk]
                matched += 1
        if matched > 0:
            df = df0.copy()
            delta = new_sl - old_sl
            sp_all[sl_idx] = new_sl
            tot[sl_idx] = tot[sl_idx] + delta
            df["sp_all"] = sp_all
            df["tot_base"] = tot
            df["sp_plus_f"] = sp_all + df["formula"].to_numpy(dtype=np.float64)
        else:
            df = df0
        arm_cache[k] = (df, excl)
        return df, excl

    bctx._prob_cache.clear()
    BAC._prepare_molecule_stage1_stage2 = wrapped_prep
    try:
        res = BAC.evaluate_profile_across_boards(
            bctx, boards, replace(spec_now13, name=arm_name), precomputed_bdn_pairs=bdn_pairs
        )
    finally:
        BAC._prepare_molecule_stage1_stage2 = orig_prep
        bctx._prob_cache.clear()
    return arm_name, res, time.monotonic() - t_a


def run_boardsim_eval(
    sl_full: pd.DataFrame,
    arm_sps: dict[str, np.ndarray],
    *,
    base_arm: str = "BASE_0501_lse_fiora",
    workers: int = 4,
) -> dict[str, Any]:
    """Exact 0-CU `boardsim_ac dev_2_3 (m7_probes)` replay anchored on `0.501` (`LSE + FIORA v2`)."""
    t0 = time.monotonic()
    m7_data = json.loads(M7_PROBES_JSON.read_text(encoding="utf-8"))
    weight_presets = {**BAC.BOARD_WEIGHT_PRESETS, "m7_probes": m7_data["weights"]}
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest_bs = BAD.filter_manifest_by_split(read_board_manifest(), split="dev_2_3", sealed_confirm_locked=False)
    boards = BAC.sample_virtual_boards(manifest_bs, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
    bctx = BAC.BoardSimContext(
        manifest_bs,
        cube_dir=INPUTS / "dev04_cube",
        cache_dir=BAC.DEFAULT_CACHE_DIR,
        load_reach=True,
        load_bdn=True,
        log=lambda *_: None,
    )
    prim_pairs = set(bctx.mol_cands.keys())
    sl_prim_idx = np.flatnonzero(
        [((str(d), str(m)) in prim_pairs) for d, m in zip(sl_full["dataset"], sl_full["molecule_id"])]
    )
    sl_prim = sl_full.iloc[sl_prim_idx][["dataset", "molecule_id", "key"]].reset_index(drop=True)

    def _build_lut(sp_arr: np.ndarray) -> dict[tuple[str, str], dict[str, float]]:
        lk: dict[tuple[str, str], dict[str, float]] = {}
        tmp_df = sl_prim.assign(v=sp_arr[sl_prim_idx])
        for (ds, mid), grp in tmp_df.groupby(["dataset", "molecule_id"], sort=False):
            lk[(str(ds), str(mid))] = dict(zip(grp["key"].astype(str), grp["v"].to_numpy(np.float64)))
        return lk

    luts = {k: _build_lut(v) for k, v in arm_sps.items()}
    spec_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    spec_now13 = replace(spec_0492, subformula_ranker_weight=0.0)
    bdn_pairs: dict = {}
    orig_prep = BAC._prepare_molecule_stage1_stage2
    base_prep_cache: dict = {}

    def _cached_raw_prep(c_ctx, ds, mid, stratum, sp_spec, **kw):
        k = (str(ds), str(mid), str(stratum))
        hit = base_prep_cache.get(k)
        if hit is not None:
            return hit
        val = orig_prep(
            c_ctx,
            ds,
            mid,
            stratum,
            spec_now13,
            tau_cluster=kw.get("tau_cluster"),
            same_murcko_dmw_da=kw.get("same_murcko_dmw_da"),
        )
        base_prep_cache[k] = val
        return val

    BAC._prepare_molecule_stage1_stage2 = _cached_raw_prep
    try:
        BAC.evaluate_profile_across_boards(bctx, boards, replace(spec_now13, name="_warmup"), precomputed_bdn_pairs=bdn_pairs)
    finally:
        BAC._prepare_molecule_stage1_stage2 = orig_prep
        bctx._prob_cache.clear()

    global _BS_SHARED
    _BS_SHARED = {
        "luts": luts,
        "bctx": bctx,
        "boards": boards,
        "spec_now13": spec_now13,
        "bdn_pairs": bdn_pairs,
        "orig_prep": orig_prep,
        "base_prep_cache": base_prep_cache,
    }
    n_proc = max(1, min(int(workers), len(luts), 8))
    log(f"[boardsim] Warmed {len(base_prep_cache)} entries; dispatching {len(luts)} arms (workers={n_proc})...")
    res_by_arm: dict[str, Any] = {}
    if n_proc == 1:
        for arm_name in luts:
            _, res_a, sec_a = _bs_worker(arm_name)
            res_by_arm[arm_name] = res_a
            log(f"[boardsim] Finished {arm_name} ({sec_a:.1f}s)")
    else:
        ctx_mp = mp.get_context("fork")
        with ctx_mp.Pool(processes=n_proc) as pool:
            for arm_name, res_a, sec_a in pool.imap_unordered(_bs_worker, list(luts.keys())):
                res_by_arm[arm_name] = res_a
                log(f"[boardsim] Finished {arm_name} ({sec_a:.1f}s)")

    base_res = res_by_arm[base_arm]
    out: dict[str, Any] = {}
    for arm_name in luts:
        if arm_name == base_arm:
            continue
        res = res_by_arm[arm_name]
        cmp = BAC.compare_profiles(res, base_res, n_boot=2000, seed=BAC.BASE_SEED)
        m7_cluster = BAC.compute_expected_board_mrr(
            res, base_res, weight_presets=weight_presets, n_boot=2000, seed=BAC.BASE_SEED
        )
        m7_mol = _m7_board_delta(res, base_res)
        out[arm_name] = {
            "m7_cluster": m7_cluster["presets"]["m7_probes"],
            "m7_molboot": m7_mol,
            "by_stratum": cmp["by_stratum"],
        }
    log(f"[boardsim] Completed boardsim_ac dev_2_3 in {time.monotonic() - t0:.1f}s")
    return out


# ----------------------------------------------------------------------------- full evaluation driver


def run_full_eval(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.monotonic()
    DC.assert_no_casmi(list(DC.DEV_DATASETS))

    w21a_df, w21a_rep = load_w21a_npz(args.scores_npz)
    bundle = load_dev04_bundle(verify_ref=True, log=log)

    sl_full = bundle["sl_full"]
    mols = bundle["mols"]
    masks = bundle["masks"]
    n_mol = bundle["n_mol"]
    s_mol = sl_full["mol_idx"].to_numpy(dtype=np.int64)
    signals_sl = bundle["signals_sl"]
    sp_0501 = bundle["sp_fiora_base"]
    rr_0501 = bundle["rr_0501"]

    # Align W21A scores onto exact shortlist order
    merged = sl_full[["dataset", "molecule_id", "key", "orig_row"]].merge(
        w21a_df, on=["dataset", "molecule_id", "key", "orig_row"], how="left", validate="one_to_one"
    )
    avail_solo = {c: merged[c].to_numpy(dtype=np.float64) for c in SOLO_METRIC_COLS if c in merged.columns}
    if not avail_solo:
        raise ValueError(f"No W21A metric columns found in {args.scores_npz}")

    # 1. Solo MRR@25 across all datasets & metrics
    solo_mrr = compute_solo_mrr25(sl_full, avail_solo, mols, masks)
    primary_col = max(
        avail_solo.keys(),
        key=lambda c: solo_mrr[c]["enveda_0_4"]["mrr25"] + solo_mrr[c]["dev_0_4"]["mrr25"],
    )
    log(
        f"[eval] Solo MRR@25 top metric={primary_col}: "
        f"Enveda={solo_mrr[primary_col]['enveda_0_4']['mrr25']:.4f}, "
        f"TIMS={solo_mrr[primary_col]['timsbench']['mrr25']:.4f}, "
        f"PublicNP={solo_mrr[primary_col]['public_np_0_4']['mrr25']:.4f}, "
        f"GNPS={solo_mrr[primary_col]['gnps_0_4']['mrr25']:.4f}, "
        f"dev04={solo_mrr[primary_col]['dev_0_4']['mrr25']:.4f}"
    )

    # 2. Pairwise candidate-score correlations vs existing engines
    corrs = compute_pairwise_correlations(
        avail_solo[primary_col],
        signals_sl,
        s_mol,
        sl_full["formula_key"].to_numpy(dtype=np.uint64),
        sl_full["is_answer"].to_numpy(dtype=bool),
        n_mol,
    )

    # 3. S0-2 Exposure DiD audit
    exp_did = compute_s02_exposure_did(w21a_df, primary_col, args.pack_mols)

    # 4. P3 blind & P3 stereo sanity checks
    p3_checks = dict(w21a_rep.get("p3_checks", {}))
    if "p3_blind_mz_shuffled_bayes_llr_mean" in merged.columns:
        shuf_arr = merged["p3_blind_mz_shuffled_bayes_llr_mean"].to_numpy(dtype=np.float64)
        p3_checks["p3_blind_mz_shuffled_finite_rows"] = int(np.isfinite(shuf_arr).sum())

    # 5. Strict nested 5-fold OOF fusion on top of 0.501 (Additive residual AND combiner_v2 ranker-slot)
    folds = mols["fold"].astype(str).to_numpy()
    ds_mols = mols["dataset"].astype(str).to_numpy()
    fusion_metrics = [c for c in FUSION_METRIC_CANDIDATES if c in avail_solo]

    ds_ctx_cache, base_arr_spec = _build_pre_bdn_ctx_cache(bundle)
    rr_0501_check = _eval_sp_on_dev04(ds_ctx_cache, base_arr_spec, n_mol, sp_0501)
    for mode in ("noref", "twins", "nolib"):
        err_m = float(np.max(np.abs(rr_0501_check[mode] - rr_0501[mode])))
        if err_m > 1e-12:
            raise AssertionError(f"Exact 0.501 live-BDN parity mismatch ({mode}): max_abs_diff={err_m:.3e}")

    # 5A. Additive variance-locked spectral residual on top of sp_0501 (`stdR == 1.0`, `0%` prior shrinkage)
    rr_add_arms: dict[tuple[str, float], dict[str, np.ndarray]] = {}
    sp_add_arms: dict[tuple[str, float], np.ndarray] = {}
    add_std_audit: dict[str, float] = {}
    for col in fusion_metrics:
        for w in ADDITIVE_WEIGHT_GRID:
            if w == 0.0:
                sp_w = sp_0501
                rr_add_arms[(col, 0.0)] = rr_0501
            else:
                sp_w, st_info = variance_locked_additive_blend(sp_0501, avail_solo[col], s_mol, n_mol, w)
                add_std_audit[f"{col}_w{w:.2f}"] = st_info["std_ratio_max_err"]
                if st_info["std_ratio_max_err"] > 1e-8:
                    raise AssertionError(f"stdR != 1.0 violation on {col} w={w}: err={st_info['std_ratio_max_err']}")
                rr_add_arms[(col, w)] = _eval_sp_on_dev04(ds_ctx_cache, base_arr_spec, n_mol, sp_w)
            sp_add_arms[(col, w)] = sp_w
    oof_additive = select_oof_nested(rr_add_arms, rr_0501, folds, ds_mols, masks)

    # 5B. combiner_v2 ranker-slot blend (`rk_v` blended with `w21a` -> exact per-mol mean/std of rk_v)
    cv2_ship, _ = scv2.load_config(ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json")
    w_ship = bundle["w_ship"]
    b_w, c_w = float(w_ship["b"]), float(w_ship["c"])
    f_w, l_w, an_w = float(w_ship["f"]), max(0.0, float(w_ship["l"])), float(w_ship["an"])
    regimes = mols["regime"].astype(str).tolist()
    n_cands = len(sl_full)
    fla_sl = (
        f_w * np.nan_to_num(sl_full["raw_frag_v2"].to_numpy(np.float64), nan=0.0)
        + l_w * np.nan_to_num(sl_full["raw_loss_v2"].to_numpy(np.float64), nan=0.0)
        + an_w * np.nan_to_num(sl_full["raw_ana"].to_numpy(np.float64), nan=0.0)
    )
    rk_v = signals_sl["ens4"]
    g2_fiora, _ = blend_fiora_into_glacier_slot(
        signals_sl["glacier_v2"], signals_sl["fiora_hyb"], s_mol, np.arange(n_cands, dtype=np.int64), n_mol, 0.14, fill_na_k=True
    )
    f1_v = signals_sl["flare_v1"]
    f2_v = signals_sl["flare_v2"]
    ic_sl = signals_sl["iceberg"]
    zh2 = _zscore_per_mol(signals_sl["w13_h2"], s_mol, n_mol)
    zh1 = _zscore_per_mol(signals_sl["w13_h1"], s_mol, n_mol)
    ana_v = signals_sl["anacross"]
    ana_cov = np.isfinite(ana_v)
    ana_pot = np.where(ana_cov, ana_v, 0.0)

    def _build_sp_with_rk(rk_use: np.ndarray) -> np.ndarray:
        base_anchor = b_w * np.nan_to_num(rk_use, nan=0.0) + np.where(np.isfinite(g2_fiora), c_w * g2_fiora, 0.0)
        sp_cv2, _ = scv2.apply_combiner(
            cv2_ship,
            s_mol,
            np.arange(n_cands, dtype=np.int64),
            n_mol,
            {"ranker": rk_use, "glacier": g2_fiora, "flare_v1": f1_v, "flare_v2": f2_v, "iceberg": ic_sl},
            base_anchor,
            regimes,
        )
        sp_w13, _ = SR_SCORER.apply_variance_locked_blend(sp_cv2, zh2, zh1, s_mol, n_mol, weight=0.015, h1_frac=0.25)
        sp_out, _ = PS.blend(sp_w13 + fla_sl, ana_pot, s_mol, 0.25, mode="raw", covered=ana_cov)
        return sp_out - fla_sl

    rr_rk_arms: dict[tuple[str, float], dict[str, np.ndarray]] = {}
    sp_rk_arms: dict[tuple[str, float], np.ndarray] = {}
    for col in fusion_metrics:
        for alpha in RANKER_SLOT_ALPHA_GRID:
            if alpha == 0.0:
                sp_a = sp_0501
                rr_rk_arms[(col, 0.0)] = rr_0501
            else:
                rk_b, st_rk = blend_into_ranker_slot(rk_v, avail_solo[col], s_mol, n_mol, alpha)
                if st_rk["std_ratio_max_err"] > 1e-8:
                    raise AssertionError(f"ranker-slot stdR != 1.0 violation on {col} a={alpha}")
                sp_a = _build_sp_with_rk(rk_b)
                rr_rk_arms[(col, alpha)] = _eval_sp_on_dev04(ds_ctx_cache, base_arr_spec, n_mol, sp_a)
            sp_rk_arms[(col, alpha)] = sp_a
    oof_ranker_slot = select_oof_nested(rr_rk_arms, rr_0501, folds, ds_mols, masks)

    # 6. Strictly out-of-fold boardsim_ac dev_2_3 (m7_probes) replay anchored on 0.501:
    #    ZERO in-sample selection on dev_2_3 folds {2, 3} or timsbench!
    #    Uses:
    #      - Fixed picks chosen strictly on non-dev_2_3 folds {0, 1, 4} (excluding timsbench)
    #      - Exact per-fold nested OOF shortlist vectors across folds
    #      - Pre-registered canonical reference arms (`u16_bayes_llr_mean` w=0.06 & ranker-slot a=0.15)
    boardsim_res: dict[str, Any] = {"status": "skipped"}
    if not args.skip_boardsim:
        bs_arms: dict[str, np.ndarray] = {"BASE_0501_lse_fiora": sp_0501}
        p_add_014 = oof_additive["non_dev23_pick_folds_014"]
        if p_add_014["param"] > 0.0:
            bs_arms[f"ADD_OOF014_{p_add_014['metric']}_w{p_add_014['param']:.2f}"] = sp_add_arms[
                (p_add_014["metric"], p_add_014["param"])
            ]
        p_rk_014 = oof_ranker_slot["non_dev23_pick_folds_014"]
        if p_rk_014["param"] > 0.0:
            bs_arms[f"RKSLOT_OOF014_{p_rk_014['metric']}_a{p_rk_014['param']:.2f}"] = sp_rk_arms[
                (p_rk_014["metric"], p_rk_014["param"])
            ]
        bs_arms["ADD_NESTED5F_OOF"] = build_nested_oof_sp(
            sp_add_arms, oof_additive["chosen_by_fold"], folds, ds_mols, s_mol, sp_0501
        )
        bs_arms["RKSLOT_NESTED5F_OOF"] = build_nested_oof_sp(
            sp_rk_arms, oof_ranker_slot["chosen_by_fold"], folds, ds_mols, s_mol, sp_0501
        )
        # Pre-registered fixed reference arms (never selected using dev_2_3)
        if ("u16_bayes_llr_mean", 0.06) in sp_add_arms:
            bs_arms.setdefault("ADD_FIXED_u16_bayes_llr_mean_w0.06", sp_add_arms[("u16_bayes_llr_mean", 0.06)])
        if ("u16_bayes_llr_mean", 0.15) in sp_rk_arms:
            bs_arms.setdefault("RKSLOT_FIXED_u16_bayes_llr_mean_a0.15", sp_rk_arms[("u16_bayes_llr_mean", 0.15)])
        if len(bs_arms) > 1:
            boardsim_res = run_boardsim_eval(sl_full, bs_arms, base_arm="BASE_0501_lse_fiora", workers=args.workers)

    report = {
        "scores_npz": str(args.scores_npz),
        "anchor_baseline": "0.501 (w18_0500_lse_fiora_v2)",
        "primary_metric": primary_col,
        "solo_mrr25": solo_mrr,
        "pairwise_correlations": corrs,
        "s02_exposure_did": exp_did,
        "p3_checks": p3_checks,
        "oof_additive_vs_0501": oof_additive,
        "oof_ranker_slot_vs_0501": oof_ranker_slot,
        "max_stdR_abs_err": max(add_std_audit.values(), default=0.0),
        "boardsim_dev23_vs_0501": boardsim_res,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "casmi_files_read": 0,
    }
    out_json = args.out_json or (OUT_DIR / "eval_w21a_dev04_boardsim.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    log(f"[eval] Saved full 0-CU report to {out_json} in {report['elapsed_seconds']}s")
    return report


# ----------------------------------------------------------------------------- self-test mode


def run_self_test(npz_path: Path | None = None) -> int:
    """Fast (< 3s), self-contained verification of all math & invariants in eval_w21a_dev04_boardsim.py."""
    rng = np.random.default_rng(20261212)
    if npz_path is not None:
        df, rep = load_w21a_npz(npz_path)
        assert len(df) > 0, "Empty npz in self-test"
        assert "u16_bayes_llr_mean" in df.columns
        if rep:
            assert rep.get("casmi_files_read", 0) == 0
            p3 = rep.get("p3_checks", {})
            assert p3.get("p3_blind_empty_max_abs", 0.0) == 0.0
            assert p3.get("p3_stereo_max_abs_diff", 0.0) == 0.0

    # Synthetic 30-mol × 20-cand shortlist across 4 datasets + 5 folds
    n_mol, k_c = 30, 20
    n_rows = n_mol * k_c
    datasets = (
        ["enveda_natural_products"] * 10
        + ["timsbench_plant_standards"] * 5
        + ["public_natural_products"] * 10
        + ["gnps_timstof_stress"] * 5
    )
    folds = np.array([str(i % 5) for i in range(n_mol)], dtype=str)
    ds_mols = np.array(datasets, dtype=str)
    mols_df = pd.DataFrame({"molecule_id": [f"m{i}" for i in range(n_mol)], "dataset": ds_mols, "fold": folds})
    masks = {
        "enveda_0_4": ds_mols == "enveda_natural_products",
        "timsbench": ds_mols == "timsbench_plant_standards",
        "public_np_0_4": ds_mols == "public_natural_products",
        "gnps_0_4": ds_mols == "gnps_timstof_stress",
        "dev_0_4": np.ones(n_mol, dtype=bool),
    }

    mol_idx = np.repeat(np.arange(n_mol, dtype=np.int64), k_c)
    is_ans = np.zeros(n_rows, dtype=bool)
    is_ans[::k_c] = True
    fkey = np.repeat(np.arange(1, n_mol + 1, dtype=np.uint64), k_c)
    sl_df = pd.DataFrame({"mol_idx": mol_idx, "is_answer": is_ans, "formula_key": fkey})

    base_sp = rng.normal(0.0, 1.5, size=n_rows) + np.where(is_ans, 1.0, 0.0)
    w21a_sig = rng.normal(0.0, 25.0, size=n_rows) + np.where(is_ans, 40.0, 0.0)
    solo = compute_solo_mrr25(sl_df, {"u16_bayes_llr_mean": w21a_sig}, mols_df, masks)
    assert solo["u16_bayes_llr_mean"]["dev_0_4"]["mrr25"] > 0.5

    # Exact stdR == 1.0 check on BOTH additive residual AND ranker-slot blend
    sp_add, st_add = variance_locked_additive_blend(base_sp, w21a_sig, mol_idx, n_mol, weight=0.15)
    assert st_add["std_ratio_max_err"] < 1e-12, st_add
    rk_bl, st_rk = blend_into_ranker_slot(base_sp, w21a_sig, mol_idx, n_mol, alpha=0.20)
    assert st_rk["std_ratio_max_err"] < 1e-12, st_rk

    # Negative weight rejection
    try:
        variance_locked_additive_blend(base_sp, w21a_sig, mol_idx, n_mol, weight=-0.05)
        raise AssertionError("Negative weight must fail")
    except ValueError:
        pass

    # Pairwise correlation check
    corrs = compute_pairwise_correlations(
        w21a_sig, {"glacier_v2": base_sp, "ens4": base_sp * 0.5 + w21a_sig * 0.01}, mol_idx, fkey, is_ans, n_mol
    )
    assert "glacier_v2" in corrs and np.isfinite(corrs["glacier_v2"]["median_spearman_all"])

    # Nested 5-fold OOF selection check (zero-shot timsbench)
    rr_base = {m: np.full(n_mol, 0.60, dtype=np.float64) for m in ("noref", "twins", "nolib")}
    rr_arm_good = {m: np.full(n_mol, 0.72, dtype=np.float64) for m in ("noref", "twins", "nolib")}
    rr_arms_clean = {
        ("u16_bayes_llr_mean", 0.0): rr_base,
        ("u16_bayes_llr_mean", 0.10): rr_arm_good,
    }
    oof = select_oof_nested(rr_arms_clean, rr_base, folds, ds_mols, masks)
    assert abs(oof["by_mode"]["noref"]["dev_0_4"]["delta"] - 0.12) < 1e-12
    assert abs(oof["by_mode"]["noref"]["timsbench"]["delta"] - 0.12) < 1e-12

    # Strict non-dev_2_3 fold {0,1,4} selection check: arm that cheats ONLY on dev_2_3 folds {2,3}
    # (beating rr_arm_good across all 5 folds!) MUST still be rejected by pick_strict_non_dev23_arm!
    is_f23 = np.isin(folds, ["2", "3"])
    rr_arm_f23_cheat = {m: np.where(is_f23, 0.99, 0.50).astype(np.float64) for m in ("noref", "twins", "nolib")}
    rr_arms_cheat = {**rr_arms_clean, ("u16_prob_cos_mean", 0.20): rr_arm_f23_cheat}
    pick_014 = pick_strict_non_dev23_arm(rr_arms_cheat, rr_base, folds, ds_mols)
    assert pick_014["metric"] == "u16_bayes_llr_mean" and pick_014["param"] == 0.10, f"dev_2_3 leak: {pick_014}"

    # Verify SS.exposure_did + parse_exposure_did_summary non-null exact schema parsing
    syn_rows = []
    for mi in range(12):
        scaf = f"scaf_{mi % 6}"
        for ci in range(10):
            syn_rows.append(
                {
                    "molecule_id": f"m_{mi}",
                    "scaffold_group_id": scaf,
                    "is_answer": ci == 0,
                    "tbin": ci % 2,
                    "exposure": "train_pos" if (ci % 4 < 2) else "unseen",
                    "sig": float(rng.normal(0.0, 1.0)),
                    "flare_v2": float(rng.normal(0.0, 1.0)),
                }
            )
    exp_raw = SS.exposure_did(pd.DataFrame(syn_rows), "sig", "flare_v2", n_boot=200)
    exp_sum = parse_exposure_did_summary(exp_raw)
    assert exp_sum["status_strict"] in ("PASS", "FAIL"), exp_sum
    assert exp_sum["did_mean_dz"] is not None and np.isfinite(exp_sum["did_mean_dz"]), exp_sum
    assert exp_sum["did_ci95_lo"] is not None and exp_sum["did_ci95_hi"] is not None, exp_sum
    assert exp_sum["did_ci95_lo"] <= exp_sum["did_ci95_hi"], exp_sum
    assert exp_sum["n_strata"] > 0 and exp_sum["clusters"] > 0, exp_sum

    print("SELF-TEST PASS")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="0-CU downstream evaluation for Wave 21A FragDiff-BayesFP.")
    ap.add_argument("--scores-npz", type=Path, default=None)
    ap.add_argument("--pack-mols", type=Path, default=DEFAULT_PACK_MOLS)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-boardsim", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--self-test-npz", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.self_test:
        return run_self_test(args.self_test_npz)
    if args.scores_npz is None:
        ap.error("--scores-npz is required unless --self-test is set")
    run_full_eval(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
