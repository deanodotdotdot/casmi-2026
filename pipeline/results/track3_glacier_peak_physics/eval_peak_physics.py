"""Standalone CHO discrimination, correlation analysis, strict 5-fold OOF stacking,
and `judge.py cube --hook` evaluation for Track 3 GLACIER v2 Peak Physics.

Hard invariants:
  - STRICT CASMI LOCK: dev04_cube only (never CASMI 2022 or CASMI 2017).
  - Strict 5-fold OOF CV on `np_0_4` ONLY (never fit on GNPS!).
  - Gate 5: `weight >= 0` on every positive spectral similarity feature.
  - Exact `0.0%` spectral-to-prior variance shrinkage on every training fold
    (global scalar variance lock; ZERO per-query z-scoring).
  - Frozen `combiner_v2`, frozen database priors (`prior`, `a * formula_llr_fix3`),
    frozen `frag/loss/ana`, and frozen `lib_t1a`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import combiner as base_combiner
from pipeline.isomer_rank import glacier_peak_physics as GPP
from pipeline.isomer_rank import score as rank_score
from pipeline.isomer_rank import scorers
from pipeline.isomer_rank import spectral_combiner_v2 as scv2
from pipeline.paths import OUT

FEAT_PATH = OUT / "track3_glacier_peak_physics" / "np04_top25_features.parquet"
OOF_SCORES_PATH = OUT / "track3_glacier_peak_physics" / "best_oof_scores.parquet"
RESULTS_DIR = ROOT / "pipeline" / "results" / "track3_glacier_peak_physics"

# Candidate peak-physics features to evaluate (excluding exact parity recomputations)
CANDIDATE_FEATURES: tuple[str, ...] = tuple(
    f for f in GPP.ALL_FEATURE_NAMES if f not in ("g2_cos_recomp", "g2_ent_recomp", "g2_hyb_recomp")
) + (
    "k10_idf_ent_invmean",
    "k10_duel_sf_net_margin",
    "k10_duel_sf_win_rate",
    "k10_ss_idf_ent_invmean",
)


def _compute_mrr25_subset(
    scores: np.ndarray,
    mol_arr: np.ndarray,
    frank: np.ndarray,
    is_ans: np.ndarray,
    n_mol: int,
    mol_mask: np.ndarray | None = None,
) -> float:
    perm, _ = rank_score.order(mol_arr, np.nan_to_num(scores, nan=-1e9), frank, None, rank_score.CUTOFF)
    pm = mol_arr[perm]
    starts = np.searchsorted(pm, np.arange(n_mol))
    ends = np.r_[starts[1:], len(perm)]
    rr = np.zeros(n_mol, dtype=np.float64)
    for mi in range(n_mol):
        if mol_mask is not None and not mol_mask[mi]:
            continue
        a, b = int(starts[mi]), int(ends[mi])
        for k_idx, r in enumerate(perm[a : min(b, a + 25)]):
            if is_ans[r]:
                rr[mi] = 1.0 / float(k_idx + 1)
                break
    if mol_mask is None:
        return float(np.mean(rr)) if n_mol > 0 else 0.0
    cnt = int(np.sum(mol_mask))
    return float(np.sum(rr[mol_mask]) / cnt) if cnt > 0 else 0.0


def _within_mol_corr(x: np.ndarray, y: np.ndarray, mol_arr: np.ndarray, n_mol: int, mol_mask: np.ndarray) -> float:
    """Mean within-molecule Pearson correlation across molecules in `mol_mask` with non-zero variance."""
    order = np.argsort(mol_arr, kind="mergesort")
    sm = mol_arr[order]
    starts = np.searchsorted(sm, np.arange(n_mol))
    ends = np.r_[starts[1:], len(order)]
    corrs = []
    for mi in range(n_mol):
        if not mol_mask[mi]:
            continue
        idx = order[starts[mi] : ends[mi]]
        xv = x[idx]
        yv = y[idx]
        ok = np.isfinite(xv) & np.isfinite(yv)
        if ok.sum() < 3:
            continue
        xv, yv = xv[ok], yv[ok]
        sx, sy = float(np.std(xv)), float(np.std(yv))
        if sx > 1e-12 and sy > 1e-12:
            corrs.append(float(np.corrcoef(xv, yv)[0, 1]))
    return float(np.mean(corrs)) if corrs else float("nan")


def _extract_wave_d_s4_components(
    mols_df: pd.DataFrame,
    base_df: pd.DataFrame,
    chans: dict[str, pd.DataFrame],
    datasets: tuple[str, ...] = DC.NP_DATASETS,
) -> dict[str, Any]:
    """Reproduce exact `wave_d_s4_t1a` frozen `base_non_spectral` (`prior + a*fllr + fla`)
    and `base_spectral` (`new_sp` from `combiner_v2`) on all rows of `datasets`."""
    spec = J.preset_arrangement("wave_d_s4_t1a")
    w_ship = base_combiner.resolve(spec["weight_set"])
    a_w, b_w, c_w = float(w_ship["a"]), float(w_ship["b"]), float(w_ship["c"])
    f_w = float(w_ship["f"])
    l_w = max(0.0, float(w_ship["l"]))
    an_w = float(w_ship["an"])
    cv2_cfg, _ = scv2.load_config(Path(spec["combiner_json"]))

    rk_parts = [J._resolve_col(chans, base_df, ref) for ref in spec["ranker_cols"]]
    gl_full = J._resolve_col(chans, base_df, spec["glacier_col"])
    f1_full = J._resolve_col(chans, base_df, spec["flare_v1_col"])
    f2_full = J._resolve_col(chans, base_df, spec["flare_v2_col"])
    ic_full = J._resolve_col(chans, base_df, spec["iceberg_col"])

    mol_meta_by_id = mols_df.set_index(mols_df["molecule_id"].astype(str))
    ds_col = base_df["dataset"].astype(str).to_numpy()

    base_sp_all = np.full(len(base_df), np.nan, dtype=np.float64)
    tot_base_all = np.full(len(base_df), np.nan, dtype=np.float64)

    for ds in datasets:
        ds_idx = np.flatnonzero(ds_col == ds)
        if len(ds_idx) == 0:
            continue
        sub = base_df.iloc[ds_idx]
        mols = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = sub["molecule_id"].astype(str).map(mp).to_numpy(np.int64)
        n_mol = len(mols)
        short = np.flatnonzero(sub["in_shortlist"].to_numpy(dtype=bool))

        prior = np.nan_to_num(sub["prior"].to_numpy(np.float64), nan=0.0)
        fllr = np.nan_to_num(sub["formula_llr_fix3"].to_numpy(np.float64), nan=0.0)
        frag = np.nan_to_num(sub["raw_frag_v2"].to_numpy(np.float64), nan=0.0)
        loss = np.nan_to_num(sub["raw_loss_v2"].to_numpy(np.float64), nan=0.0)
        ana = np.nan_to_num(sub["raw_ana"].to_numpy(np.float64), nan=0.0)
        ds_parts = [p[ds_idx] for p in rk_parts]
        rk = scorers.combine_checkpoint_cosines(ds_parts, mol_arr, mode="zscore_mean")
        gl = gl_full[ds_idx]
        f1 = f1_full[ds_idx]
        f2 = f2_full[ds_idx]
        ic = ic_full[ds_idx]
        regimes = [str(mol_meta_by_id.at[m, "regime"]) for m in mols]
        fla = f_w * frag + l_w * loss + an_w * ana
        base_anchor = b_w * np.nan_to_num(rk[short], nan=0.0) + np.where(np.isfinite(gl[short]), c_w * gl[short], 0.0)
        chan_dict = {
            "ranker": rk[short],
            "glacier": gl[short],
            "flare_v1": f1[short],
            "flare_v2": f2[short],
            "iceberg": ic[short],
        }
        new_sp, _ = scv2.apply_combiner(cv2_cfg, mol_arr, short, n_mol, chan_dict, base_anchor, regimes)
        tot_base = prior + a_w * fllr + b_w * np.nan_to_num(rk, nan=0.0)
        tot_base[short] = prior[short] + a_w * fllr[short] + fla[short] + new_sp

        sp_ds = b_w * np.nan_to_num(rk, nan=0.0)
        sp_ds[short] = new_sp
        base_sp_all[ds_idx] = sp_ds
        tot_base_all[ds_idx] = tot_base

    return {"base_sp_all": base_sp_all, "tot_base_all": tot_base_all}


def _apply_global_mean_std_matched(
    base_sp: np.ndarray,
    extra_feats: list[np.ndarray],
    weights: list[float],
    mol_arr: np.ndarray,
    n_mol: int,
    train_mol_mask: np.ndarray,
    apply_row_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Combine `base_sp` + non-negative `extra_feats` with exact 0.0% variance shrinkage
    AND exact global mean alignment on `train_mol_mask`, applied cleanly with frozen
    training-fold parameters to all rows (including held-out OOF fold)."""
    train_rows = train_mol_mask[mol_arr]
    target_std = scv2.mean_within_mol_std(base_sp, mol_arr, n_mol, valid_mol_mask=train_mol_mask)
    target_mean = float(np.mean(base_sp[train_rows]))

    feat_stds = []
    comb = base_sp.copy()
    for fa, w in zip(extra_feats, weights):
        wf = float(w)
        if wf < 0.0:
            raise ValueError(f"Gate 5 violation: weight={wf}")
        f_clean = np.nan_to_num(fa, nan=0.0)
        fs = scv2.mean_within_mol_std(f_clean, mol_arr, n_mol, valid_mol_mask=train_mol_mask)
        feat_stds.append(fs)
        if wf > 0.0 and np.isfinite(fs) and fs > 1e-12:
            comb = comb + wf * (target_std / fs) * f_clean

    comb_std = scv2.mean_within_mol_std(comb, mol_arr, n_mol, valid_mol_mask=train_mol_mask)
    scale = float(target_std / comb_std) if (np.isfinite(comb_std) and comb_std > 1e-12) else 1.0
    out = comb * scale
    # Global constant offset (does not affect within-molecule ordering or std; keeps Top-25 aligned with 26..100)
    out = out + (target_mean - float(np.mean(out[train_rows])))

    out_train_std = scv2.mean_within_mol_std(out, mol_arr, n_mol, valid_mol_mask=train_mol_mask)
    train_shrk = float((1.0 - out_train_std / target_std) * 100.0) if target_std > 1e-12 else 0.0
    return out, {"scale": scale, "train_shrinkage_pct": train_shrk, "target_std": float(target_std)}


def run_evaluation() -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not FEAT_PATH.is_file():
        raise FileNotFoundError(f"Missing extracted features parquet: {FEAT_PATH}")

    manifest, mols_df, base_df, chans = DC.load_cube(
        channels=["ranker_ens4", "glacier_v2", "flare_v1_v2", "iceberg_backfill", "lib_t1a"]
    )
    comps = _extract_wave_d_s4_components(mols_df, base_df, chans, datasets=DC.NP_DATASETS)
    feat_df = pq.read_table(FEAT_PATH).to_pandas()

    # Align features to exact base_df rows
    brows = feat_df["base_row"].to_numpy(np.int64)
    feat_df["is_answer"] = base_df["is_answer"].to_numpy(bool)[brows]
    feat_df["formula_rank"] = base_df["formula_rank"].to_numpy(np.int64)[brows]
    feat_df["base_sp"] = comps["base_sp_all"][brows]
    feat_df["tot_base"] = comps["tot_base_all"][brows]
    feat_df["non_sp"] = feat_df["tot_base"] - feat_df["base_sp"]

    # Molecule-level metadata on the 1,028 np_0_4 molecules
    elem_classes = DC.molecule_element_classes(mols_df)
    mol_meta = mols_df.copy()
    mol_meta["element_class"] = elem_classes
    mol_meta_idx = mol_meta.set_index(mol_meta["molecule_id"].astype(str))

    mols = sorted(feat_df["molecule_id"].astype(str).unique().tolist())
    mp = {m: i for i, m in enumerate(mols)}
    mol_arr = feat_df["molecule_id"].astype(str).map(mp).to_numpy(np.int64)
    n_mol = len(mols)

    folds = np.array([str(mol_meta_idx.at[m, "fold"]) for m in mols], dtype=object)
    ds_m = np.array([str(mol_meta_idx.at[m, "dataset"]) for m in mols], dtype=object)
    ec_m = np.array([str(mol_meta_idx.at[m, "element_class"]) for m in mols], dtype=object)
    pol_m = np.array([str(mol_meta_idx.at[m, "polarity"]) for m in mols], dtype=object)
    reg_m = np.array([str(mol_meta_idx.at[m, "regime"]) for m in mols], dtype=object)

    mask_all = np.ones(n_mol, dtype=bool)
    mask_cho = (ec_m == "CHO")
    mask_chno = (ec_m == "CHNO")
    mask_enveda = (ds_m == "enveda_natural_products")
    mask_neg = (pol_m == "neg_only")
    mask_pos_other = (reg_m == "pos_other")

    frank = feat_df["formula_rank"].to_numpy(np.int64)
    is_ans = feat_df["is_answer"].to_numpy(bool)
    base_sp = feat_df["base_sp"].to_numpy(np.float64)
    non_sp = feat_df["non_sp"].to_numpy(np.float64)
    tot_base = feat_df["tot_base"].to_numpy(np.float64)
    g2_hyb = feat_df["g2_hyb_recomp"].to_numpy(np.float64)

    # 1. Standalone discrimination & correlation with g2_hybrid
    # Sort by (molecule_id, base_row) for standalone MRR so ties NEVER leak wave_d_s4_t1a rank!
    rng_tie = np.random.default_rng(20261202)
    tie_perm = rng_tie.permutation(len(feat_df))
    mol_arr_t = mol_arr[tie_perm]
    frank_t = frank[tie_perm]
    is_ans_t = is_ans[tie_perm]

    print("\n=== 1. STANDALONE TOP-25 MRR@25 (nolib, tie-shuffled) & CORRELATION WITH g2_hybrid ===")
    base_mrr = {
        "np_0_4": _compute_mrr25_subset(tot_base, mol_arr, frank, is_ans, n_mol, mask_all),
        "np_cho": _compute_mrr25_subset(tot_base, mol_arr, frank, is_ans, n_mol, mask_cho),
        "np_chno": _compute_mrr25_subset(tot_base, mol_arr, frank, is_ans, n_mol, mask_chno),
        "enveda_0_4": _compute_mrr25_subset(tot_base, mol_arr, frank, is_ans, n_mol, mask_enveda),
        "neg_only": _compute_mrr25_subset(tot_base, mol_arr, frank, is_ans, n_mol, mask_neg),
        "pos_other": _compute_mrr25_subset(tot_base, mol_arr, frank, is_ans, n_mol, mask_pos_other),
    }
    g2_mrr = {
        "np_0_4": _compute_mrr25_subset(g2_hyb[tie_perm], mol_arr_t, frank_t, is_ans_t, n_mol, mask_all),
        "np_cho": _compute_mrr25_subset(g2_hyb[tie_perm], mol_arr_t, frank_t, is_ans_t, n_mol, mask_cho),
        "np_chno": _compute_mrr25_subset(g2_hyb[tie_perm], mol_arr_t, frank_t, is_ans_t, n_mol, mask_chno),
        "enveda_0_4": _compute_mrr25_subset(g2_hyb[tie_perm], mol_arr_t, frank_t, is_ans_t, n_mol, mask_enveda),
        "neg_only": _compute_mrr25_subset(g2_hyb[tie_perm], mol_arr_t, frank_t, is_ans_t, n_mol, mask_neg),
        "pos_other": _compute_mrr25_subset(g2_hyb[tie_perm], mol_arr_t, frank_t, is_ans_t, n_mol, mask_pos_other),
    }
    print(f"wave_d_s4_t1a (nolib Top-25): np_0_4={base_mrr['np_0_4']:.4f}, cho={base_mrr['np_cho']:.4f}, chno={base_mrr['np_chno']:.4f}, env={base_mrr['enveda_0_4']:.4f}, neg={base_mrr['neg_only']:.4f}, pos_oth={base_mrr['pos_other']:.4f}")
    print(f"g2_hybrid standalone:         np_0_4={g2_mrr['np_0_4']:.4f}, cho={g2_mrr['np_cho']:.4f}, chno={g2_mrr['np_chno']:.4f}, env={g2_mrr['enveda_0_4']:.4f}, neg={g2_mrr['neg_only']:.4f}, pos_oth={g2_mrr['pos_other']:.4f}")

    standalone_rows = []
    for fname in ("g2_hyb_recomp", "g2_cos_recomp", "g2_ent_recomp") + CANDIDATE_FEATURES:
        vals = feat_df[fname].to_numpy(np.float64)
        vals_rank = np.where(np.isfinite(vals), vals, -1e6)[tie_perm]
        row = {
            "feature": fname,
            "corr_g2_all": _within_mol_corr(vals, g2_hyb, mol_arr, n_mol, mask_all),
            "corr_g2_cho": _within_mol_corr(vals, g2_hyb, mol_arr, n_mol, mask_cho),
            "mrr_np_0_4": _compute_mrr25_subset(vals_rank, mol_arr_t, frank_t, is_ans_t, n_mol, mask_all),
            "mrr_np_cho": _compute_mrr25_subset(vals_rank, mol_arr_t, frank_t, is_ans_t, n_mol, mask_cho),
            "mrr_enveda": _compute_mrr25_subset(vals_rank, mol_arr_t, frank_t, is_ans_t, n_mol, mask_enveda),
            "mrr_neg_only": _compute_mrr25_subset(vals_rank, mol_arr_t, frank_t, is_ans_t, n_mol, mask_neg),
            "mrr_pos_other": _compute_mrr25_subset(vals_rank, mol_arr_t, frank_t, is_ans_t, n_mol, mask_pos_other),
        }
        row["d_cho_vs_g2"] = row["mrr_np_cho"] - g2_mrr["np_cho"]
        standalone_rows.append(row)

    standalone_rows.sort(key=lambda r: -r["mrr_np_cho"])
    for r in standalone_rows[:20]:
        print(
            f"  {r['feature']:24s} r_cho={r['corr_g2_cho']:+.3f} | "
            f"np={r['mrr_np_0_4']:.4f} cho={r['mrr_np_cho']:.4f} ({r['d_cho_vs_g2']:+.4f}) "
            f"env={r['mrr_enveda']:.4f} neg={r['mrr_neg_only']:.4f} pos_oth={r['mrr_pos_other']:.4f}"
        )

    # 2. Strict 5-fold OOF single-feature stacking onto wave_d_s4_t1a (nolib)
    print("\n=== 2. STRICT 5-FOLD OOF SINGLE-FEATURE STACKING ONTO wave_d_s4_t1a (w >= 0, 0% shrinkage) ===")
    w_grid = [0.0, 0.02, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50, 0.75, 1.0, 1.5]
    unique_folds = sorted(set(folds.tolist()))

    single_oof_results = []
    best_single_oof_tot = None
    best_single_d_cho = -1e9
    best_single_name = ""

    for fname in CANDIDATE_FEATURES:
        fvals = np.nan_to_num(feat_df[fname].to_numpy(np.float64), nan=0.0)
        oof_sp = np.zeros_like(base_sp)
        chosen_ws = []
        train_shrks = []
        for fk in unique_folds:
            tr_m = (folds != fk)
            va_m = (folds == fk)
            best_w, best_tr_mrr = 0.0, -1.0
            for w in w_grid:
                sp_cand, _ = _apply_global_mean_std_matched(base_sp, [fvals], [w], mol_arr, n_mol, tr_m)
                m_tr = _compute_mrr25_subset(non_sp + sp_cand, mol_arr, frank, is_ans, n_mol, tr_m)
                if m_tr > best_tr_mrr + 1e-12:
                    best_tr_mrr = m_tr
                    best_w = w
            sp_best, info_b = _apply_global_mean_std_matched(base_sp, [fvals], [best_w], mol_arr, n_mol, tr_m)
            va_rows = va_m[mol_arr]
            oof_sp[va_rows] = sp_best[va_rows]
            chosen_ws.append(best_w)
            train_shrks.append(info_b["train_shrinkage_pct"])

        oof_tot = non_sp + oof_sp
        oof_std = scv2.mean_within_mol_std(oof_sp, mol_arr, n_mol, valid_mol_mask=mask_all)
        base_std = scv2.mean_within_mol_std(base_sp, mol_arr, n_mol, valid_mol_mask=mask_all)
        oof_shrk = float((1.0 - oof_std / base_std) * 100.0)

        d_np = _compute_mrr25_subset(oof_tot, mol_arr, frank, is_ans, n_mol, mask_all) - base_mrr["np_0_4"]
        d_cho = _compute_mrr25_subset(oof_tot, mol_arr, frank, is_ans, n_mol, mask_cho) - base_mrr["np_cho"]
        d_chno = _compute_mrr25_subset(oof_tot, mol_arr, frank, is_ans, n_mol, mask_chno) - base_mrr["np_chno"]
        d_env = _compute_mrr25_subset(oof_tot, mol_arr, frank, is_ans, n_mol, mask_enveda) - base_mrr["enveda_0_4"]
        d_neg = _compute_mrr25_subset(oof_tot, mol_arr, frank, is_ans, n_mol, mask_neg) - base_mrr["neg_only"]
        d_po = _compute_mrr25_subset(oof_tot, mol_arr, frank, is_ans, n_mol, mask_pos_other) - base_mrr["pos_other"]

        # Also in-sample oracle over w_grid for np_cho
        best_ins_cho = -1e9
        best_ins_w = 0.0
        for w in w_grid:
            sp_c, _ = _apply_global_mean_std_matched(base_sp, [fvals], [w], mol_arr, n_mol, mask_all)
            dc = _compute_mrr25_subset(non_sp + sp_c, mol_arr, frank, is_ans, n_mol, mask_cho) - base_mrr["np_cho"]
            if dc > best_ins_cho:
                best_ins_cho = dc
                best_ins_w = w

        rec = {
            "feature": fname,
            "mean_w": float(np.mean(chosen_ws)),
            "fold_ws": chosen_ws,
            "d_np_0_4": d_np,
            "d_np_cho": d_cho,
            "d_np_chno": d_chno,
            "d_enveda": d_env,
            "d_neg_only": d_neg,
            "d_pos_other": d_po,
            "oof_shrinkage_pct": oof_shrk,
            "insample_oracle_d_cho": best_ins_cho,
            "insample_oracle_w": best_ins_w,
        }
        single_oof_results.append(rec)
        if d_cho > best_single_d_cho:
            best_single_d_cho = d_cho
            best_single_name = fname
            best_single_oof_tot = oof_tot.copy()

    single_oof_results.sort(key=lambda r: -r["d_np_cho"])
    for r in single_oof_results[:15]:
        print(
            f"  {r['feature']:24s} w={r['mean_w']:.3f} | "
            f"d_np={r['d_np_0_4']:+.4f} d_cho={r['d_np_cho']:+.4f} (oracle={r['insample_oracle_d_cho']:+.4f}@w={r['insample_oracle_w']}) "
            f"d_chno={r['d_np_chno']:+.4f} d_env={r['d_enveda']:+.4f} d_neg={r['d_neg_only']:+.4f} shrk={r['oof_shrinkage_pct']:+.2f}%"
        )

    # 3. Multi-feature non-negative greedy forward OOF stacking (up to 4 orthogonal features)
    print("\n=== 3. MULTI-FEATURE NON-NEGATIVE 5-FOLD OOF STACKING (w >= 0, 0% shrinkage) ===")
    # Pick top candidate from each of the 4 families by training-fold performance inside each fold
    family_reps = [
        "ss_hyb_p10",
        "ss_cos_p15_q05",
        "high_mz40_hyb",
        "mod_hyb_gain",
        "idf_ent_invmean",
        "ss_idf_ent_invmean",
        "duel_sf_net_margin",
        "duel_sf_win_rate",
        "matched_logratio_sim",
        "hyb_geom",
        "hyb_min",
        "ss_hyb_p10_geom",
    ]
    fam_arrays = [np.nan_to_num(feat_df[f].to_numpy(np.float64), nan=0.0) for f in family_reps]
    multi_oof_sp = np.zeros_like(base_sp)
    fold_multi_weights = {}
    for fk in unique_folds:
        tr_m = (folds != fk)
        va_m = (folds == fk)
        ws = [0.0] * len(family_reps)
        best_tr = _compute_mrr25_subset(tot_base, mol_arr, frank, is_ans, n_mol, tr_m)
        # 2 passes of non-negative coordinate ascent over the 12 representative features
        for _pass in range(2):
            for j in range(len(family_reps)):
                cur_best_w = ws[j]
                for cand_w in (0.0, 0.02, 0.05, 0.10, 0.15, 0.25):
                    ws_try = list(ws)
                    ws_try[j] = cand_w
                    sp_try, _ = _apply_global_mean_std_matched(base_sp, fam_arrays, ws_try, mol_arr, n_mol, tr_m)
                    m_tr = _compute_mrr25_subset(non_sp + sp_try, mol_arr, frank, is_ans, n_mol, tr_m)
                    if m_tr > best_tr + 1e-12:
                        best_tr = m_tr
                        cur_best_w = cand_w
                ws[j] = cur_best_w
        sp_f, _ = _apply_global_mean_std_matched(base_sp, fam_arrays, ws, mol_arr, n_mol, tr_m)
        va_rows = va_m[mol_arr]
        multi_oof_sp[va_rows] = sp_f[va_rows]
        fold_multi_weights[str(fk)] = {f: w for f, w in zip(family_reps, ws) if w > 0.0}

    multi_oof_tot = non_sp + multi_oof_sp
    multi_res = {
        "d_np_0_4": _compute_mrr25_subset(multi_oof_tot, mol_arr, frank, is_ans, n_mol, mask_all) - base_mrr["np_0_4"],
        "d_np_cho": _compute_mrr25_subset(multi_oof_tot, mol_arr, frank, is_ans, n_mol, mask_cho) - base_mrr["np_cho"],
        "d_np_chno": _compute_mrr25_subset(multi_oof_tot, mol_arr, frank, is_ans, n_mol, mask_chno) - base_mrr["np_chno"],
        "d_enveda": _compute_mrr25_subset(multi_oof_tot, mol_arr, frank, is_ans, n_mol, mask_enveda) - base_mrr["enveda_0_4"],
        "d_neg_only": _compute_mrr25_subset(multi_oof_tot, mol_arr, frank, is_ans, n_mol, mask_neg) - base_mrr["neg_only"],
        "d_pos_other": _compute_mrr25_subset(multi_oof_tot, mol_arr, frank, is_ans, n_mol, mask_pos_other) - base_mrr["pos_other"],
        "fold_weights": fold_multi_weights,
    }
    print(
        f"  Multi-family OOF: d_np={multi_res['d_np_0_4']:+.4f}, d_cho={multi_res['d_np_cho']:+.4f}, "
        f"d_chno={multi_res['d_np_chno']:+.4f}, d_env={multi_res['d_enveda']:+.4f}, d_neg={multi_res['d_neg_only']:+.4f}"
    )

    # Save best OOF variant scores for official `judge.py cube --tier dev04 --hook`
    use_multi = multi_res["d_np_cho"] > best_single_d_cho
    chosen_label = "multi_family_oof" if use_multi else f"single_oof_{best_single_name}"
    chosen_tot = multi_oof_tot if use_multi else best_single_oof_tot

    oof_out = pd.DataFrame({
        "dataset": feat_df["dataset"].astype(str).to_numpy(),
        "molecule_id": feat_df["molecule_id"].astype(str).to_numpy(),
        "base_row": brows,
        "new_tot": chosen_tot,
    })
    pq.write_table(pa.Table.from_pandas(oof_out, preserve_index=False), OOF_SCORES_PATH, compression="zstd")
    print(f"\nSaved best OOF candidate ({chosen_label}) to {OOF_SCORES_PATH}")

    report = {
        "baseline_nolib_top25": base_mrr,
        "g2_hybrid_standalone_top25": g2_mrr,
        "standalone_features": standalone_rows,
        "single_feature_oof": single_oof_results,
        "multi_feature_oof": multi_res,
        "chosen_for_judge": chosen_label,
    }
    (RESULTS_DIR / "ablation_sweep.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


_HOOK_CACHE: dict[str, dict[tuple[str, str], float]] | None = None


def judge_hook(ds: str, ctx: dict[str, Any]):
    """`judge.py cube --hook` adapter applying the strict 5-fold OOF peak-physics scores
    to `np_0_4` Top-25 candidates while leaving `lib_sim`, `lib_cut`, and non-NP rows untouched."""
    global _HOOK_CACHE
    if _HOOK_CACHE is None:
        df = pq.read_table(OOF_SCORES_PATH).to_pandas()
        # Map (dataset, base_row) -> new_tot; also load base_df keys for safe dataset-local alignment
        _, _, base_df, _ = DC.load_cube(channels=[])
        brows = df["base_row"].to_numpy(np.int64)
        keys = base_df["key"].astype(str).to_numpy()[brows]
        mids = base_df["molecule_id"].astype(str).to_numpy()[brows]
        dss = df["dataset"].astype(str).to_numpy()
        tots = df["new_tot"].to_numpy(np.float64)
        cache: dict[str, dict[tuple[str, str], float]] = {}
        for d, m, k, t in zip(dss, mids, keys, tots):
            cache.setdefault(d, {})[(m, k)] = float(t)
        _HOOK_CACHE = cache

    tot = ctx["tot"].copy()
    ds_map = _HOOK_CACHE.get(ds)
    if ds_map:
        sub = ctx["candidates"]
        m_col = sub["molecule_id"].astype(str).to_numpy()
        k_col = sub["key"].astype(str).to_numpy()
        for i, (m, k) in enumerate(zip(m_col, k_col)):
            v = ds_map.get((m, k))
            if v is not None:
                tot[i] = v
    return tot, ctx["lib_sim"], ctx["lib_cut"]


if __name__ == "__main__":
    run_evaluation()
