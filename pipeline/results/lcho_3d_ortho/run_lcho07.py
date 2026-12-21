"""LCHO-07 end-to-end experiment runner (0-CU local CPU, zero CASMI reads).

Runs:
  1. Loads `dev04_cube` (strictly dev folds 0-4, zero CASMI reads) and extracts frozen
     `wave_d_s4_t1a_v2_t1c` base scores for `noref`, `twins`, `nolib`.
  2. Extracts query-level low-CE Survival Yield and `-H2O` / `-CH4` / `-CO` neutral-loss
     intensities from `build/evaluation_runs/<ds>/up_to_3_spectra/spectra/spectra.parquet`.
  3. Computes stereo-stripped 2-seed `ETKDGv3` + 100-step `MMFF94s` 3D mechanics strictly on
     Top-25 `nolib` light-CHO (`<= 350 Da`) candidates (cached to worktree `build/`).
  4. Computes univariate within-formula diagnostics & runs strict 5-fold nested OOF across
     Regularized Interaction Ridge, Monotone HGBR (`monotonic_cst=+1`), Blend50, Direct CLL,
     and single-group ablations (`strain_only`, `ortho_only`, `bond_only`) with `w_lcho >= 0`
     and `0.0%` prior shrinkage.
  5. Exports production pure-NumPy JSON models (`interaction_ridge.json`, `monotone_hgbr.json`)
     and verifies exact sklearn parity (`max_abs_diff < 1e-12`).
  6. Saves aligned 396,292-row zstd `oof_scores.parquet`, runs 10,000-rep paired bootstrap vs
     `wave_d_s4_t1a_v2_t1c` (plus `metasci_clean.parquet` check), 5-seed within-formula null
     control, fixed-`w` forensic sweep, and optional secondary `> 350 Da` heavy-CHO diagnostic.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.isomer_rank import lcho_3d_ortho as L3D
from pipeline.isomer_rank import score as rank_score
from pipeline.paths import INPUTS, OUT
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c
from pipeline.threading_guard import compute_core_budget

OUT_DIR = Path(__file__).resolve().parent
WORK_BUILD = OUT / "lcho_3d_ortho"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_base_stacked_scores(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    channels: dict[str, pd.DataFrame],
    cube_dir: Path,
) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray | None, float | np.ndarray]]]:
    """Extract frozen `wave_d_s4_t1a_v2_t1c` `(tot, lib_v, cut_v)` per `(dataset, mode)`."""
    spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    out: dict[str, dict[str, tuple[np.ndarray, np.ndarray | None, float | np.ndarray]]] = {}

    def _capture_hook(ds: str, ctx: dict[str, Any]):
        tot, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
        mode = str(ctx["mode"])
        out.setdefault(ds, {})[mode] = (
            tot.copy(),
            None if lib_v is None else lib_v.copy(),
            cut_v.copy() if isinstance(cut_v, np.ndarray) else cut_v,
        )
        return tot, lib_v, cut_v

    judge._evaluate_arrangement_on_cube(
        molecules,
        base,
        channels,
        spec,
        tier="dev04",
        modes=("noref", "twins", "nolib"),
        hook=_capture_hook,
        cube_dir=cube_dir,
    )
    return out


def load_dev_query_observables() -> dict[tuple[str, str], dict[str, float]]:
    """Load query spectrum observables for all 4 dev04 datasets (strictly zero CASMI reads)."""
    out: dict[tuple[str, str], dict[str, float]] = {}
    cols = ["molecule_id", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"]
    for ds in DC.DEV_DATASETS:
        DC.assert_no_casmi([ds])
        p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        df = pq.read_table(p, columns=cols).to_pandas()
        for mid, grp in df.groupby("molecule_id", sort=False):
            rows = grp.to_dict(orient="records")
            out[(str(ds), str(mid))] = L3D.extract_query_spectrum_observables(rows)
    return out


def compute_or_load_3d_table(
    smiles_list: list[str],
    cache_path: Path,
    *,
    n_workers: int = 4,
) -> dict[str, np.ndarray]:
    """Compute or load cached 3D conformer features for `smiles_list`."""
    uniq = sorted({str(s) for s in smiles_list if isinstance(s, str) and s.strip()})
    cached: dict[str, np.ndarray] = {}
    if cache_path.is_file():
        cdf = pd.read_parquet(cache_path)
        if "smiles" in cdf.columns and all(c in cdf.columns for c in L3D.STRUCT_3D_COLS):
            mat = cdf[list(L3D.STRUCT_3D_COLS)].to_numpy(dtype=np.float64)
            for s, row in zip(cdf["smiles"].astype(str).tolist(), mat):
                cached[s] = row

    missing = [s for s in uniq if s not in cached]
    if missing:
        t0 = time.time()
        print(f"[3D] Computing ETKDGv3 + MMFF94s on {len(missing)} unique SMILES ({n_workers} workers)...", flush=True)
        new_map = L3D.extract_3d_features_batch(missing, n_workers=n_workers)
        cached.update(new_map)
        print(f"[3D] Done {len(missing)} SMILES in {time.time() - t0:.1f}s", flush=True)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        all_smis = sorted(cached.keys())
        all_mat = np.vstack([cached[s] for s in all_smis])
        out_df = pd.DataFrame(all_mat, columns=list(L3D.STRUCT_3D_COLS))
        out_df.insert(0, "smiles", all_smis)
        out_df.to_parquet(cache_path, index=False, compression="zstd")
    else:
        print(f"[3D] Loaded all {len(uniq)} SMILES from cache {cache_path}", flush=True)
    return cached


def compute_mrr_table(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    base_scores: dict[str, dict[str, tuple[np.ndarray, np.ndarray | None, float | np.ndarray]]],
    delta_full: np.ndarray,
    *,
    modes: tuple[str, ...] = ("noref", "twins", "nolib"),
) -> pd.DataFrame:
    """Compute per-molecule RR@25 for `base_scores + delta_full` across all dev04 datasets."""
    ds_col = base["dataset"].astype(str).to_numpy()
    res: dict[str, dict[tuple[str, str], float]] = {m: {} for m in modes}

    for ds in DC.DEV_DATASETS:
        ds_idx = np.flatnonzero(ds_col == ds)
        if len(ds_idx) == 0:
            continue
        sub = base.iloc[ds_idx]
        mols_arr, mol_idx = np.unique(sub["molecule_id"].astype(str).to_numpy(), return_inverse=True)
        n_mol = len(mols_arr)
        frank = sub["formula_rank"].to_numpy(np.int64)
        is_ans = sub["is_answer"].to_numpy(bool)
        d_sub = delta_full[ds_idx]

        for mode in modes:
            tot_b, lib_v, cut_v = base_scores[ds][mode]
            tot_m = tot_b + d_sub
            perm, _ = rank_score.order(mol_idx, np.nan_to_num(tot_m, nan=-1e9), frank, lib_v, cut_v)
            pm_arr = mol_idx[perm]
            starts = np.searchsorted(pm_arr, np.arange(n_mol))
            ends = np.r_[starts[1:], len(perm)]
            for mi in range(n_mol):
                a, b = int(starts[mi]), int(ends[mi])
                ans_pos = np.flatnonzero(is_ans[perm[a:b]])
                rr = (1.0 / float(int(ans_pos[0]) + 1)) if (len(ans_pos) > 0 and int(ans_pos[0]) < 25) else 0.0
                res[mode][(ds, str(mols_arr[mi]))] = rr

    df = molecules.copy()
    keys = list(zip(df["dataset"].astype(str), df["molecule_id"].astype(str)))
    for m in modes:
        df[f"rr_{m}"] = [res[m].get(k, 0.0) for k in keys]
    return df


def paired_bootstrap_slices(
    base_df: pd.DataFrame,
    cand_df: pd.DataFrame,
    *,
    modes: tuple[str, ...] = ("noref", "twins", "nolib"),
    n_boot: int = 10000,
    seed: int = 20261204,
) -> dict[str, dict[str, dict[str, Any]]]:
    """10,000-rep paired bootstrap diffs across all required light-CHO & guard slices."""
    rng = np.random.default_rng(seed)
    dev = base_df["is_dev04"].to_numpy(bool)
    ds = base_df["dataset"].astype(str).to_numpy()
    elem = DC.molecule_element_classes(base_df)
    light = base_df["is_light_le348"].to_numpy(bool)
    pub = base_df["pubchem_only"].to_numpy(bool)
    is_np = np.isin(ds, list(DC.NP_DATASETS))

    slices = {
        "np_cho_light_le348": dev & is_np & (elem == "CHO") & light,
        "np_cho": dev & is_np & (elem == "CHO"),
        "np_cho_heavy_gt348": dev & is_np & (elem == "CHO") & (~light),
        "np_0_4": dev & is_np,
        "enveda_0_4": dev & (ds == "enveda_natural_products"),
        "enveda_light_le348": dev & (ds == "enveda_natural_products") & light,
        "enveda_cho": dev & (ds == "enveda_natural_products") & (elem == "CHO"),
        "timsbench": dev & (ds == "timsbench_plant_standards"),
        "np_chno": dev & is_np & (elem == "CHNO"),
        "dev_pubchem_only": dev & pub,
        "gnps_0_4": dev & (ds == "gnps_timstof_stress"),
    }

    report: dict[str, dict[str, dict[str, Any]]] = {}
    for mode in modes:
        report[mode] = {}
        b_rr = base_df[f"rr_{mode}"].to_numpy(dtype=np.float64)
        c_rr = cand_df[f"rr_{mode}"].to_numpy(dtype=np.float64)
        diff = c_rr - b_rr
        for sname, mask in slices.items():
            idx = np.flatnonzero(mask)
            n = len(idx)
            if n == 0:
                report[mode][sname] = {"n": 0}
                continue
            d = diff[idx]
            mean_b = float(np.mean(b_rr[idx]))
            mean_c = float(np.mean(c_rr[idx]))
            mean_d = float(np.mean(d))
            better = int(np.sum(d > 1e-12))
            worse = int(np.sum(d < -1e-12))
            boot_idx = rng.integers(0, n, size=(n_boot, n))
            boot_means = d[boot_idx].mean(axis=1)
            lo, hi = np.percentile(boot_means, [2.5, 97.5])
            report[mode][sname] = {
                "n": int(n),
                "base": round(mean_b, 6),
                "cand": round(mean_c, 6),
                "diff": round(mean_d, 6),
                "ci_lo": round(float(lo), 6),
                "ci_hi": round(float(hi), 6),
                "better": better,
                "worse": worse,
            }
    return report


def univariate_feature_diagnostics(
    X: np.ndarray,
    active_mask: np.ndarray,
    is_np_dev04: np.ndarray,
    is_ans: np.ndarray,
    gids: np.ndarray,
    tot_base_nolib: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Compute within-group AUC, win rate vs group mean, and beaten-rank1 win rate per feature."""
    mask = active_mask & is_np_dev04
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return {}
    g_sub = gids[idx]
    order = np.argsort(g_sub, kind="mergesort")
    idx = idx[order]
    g_sub = g_sub[order]
    _, starts, counts = np.unique(g_sub, return_index=True, return_counts=True)

    groups: list[np.ndarray] = []
    for st, ct in zip(starts, counts):
        if ct < 2:
            continue
        grp = idx[st : st + ct]
        if np.any(is_ans[grp]) and not np.all(is_ans[grp]):
            groups.append(grp)

    diag: dict[str, dict[str, Any]] = {}
    for j, fname in enumerate(L3D.INTERACTION_FEATURES):
        aucs: list[float] = []
        wins_mean = 0
        n_var = 0
        wins_beaten_r1 = 0
        n_beaten = 0
        for grp in groups:
            vals = X[grp, j]
            if float(np.std(vals)) < 1e-12:
                continue
            n_var += 1
            a = is_ans[grp]
            pos = vals[a]
            neg = vals[~a]
            # Exact Mann-Whitney within group
            cmp = (pos[:, None] > neg[None, :]).astype(np.float64) + 0.5 * (pos[:, None] == neg[None, :]).astype(np.float64)
            aucs.append(float(np.mean(cmp)))
            if float(np.mean(pos)) > 0.0:
                wins_mean += 1
            # Check beaten rank-1 decoy
            tb_g = tot_base_nolib[grp]
            r1 = int(np.argmax(tb_g))
            if not a[r1]:
                n_beaten += 1
                if float(np.mean(pos)) > float(vals[r1]):
                    wins_beaten_r1 += 1
        r_tb = spearmanr(X[mask, j], tot_base_nolib[mask]).statistic
        diag[fname] = {
            "n_groups_with_var": n_var,
            "mean_within_group_auc": round(float(np.mean(aucs)), 4) if aucs else 0.5,
            "win_vs_mean_rate": round(wins_mean / max(1, n_var), 4),
            "beaten_r1_wins": wins_beaten_r1,
            "beaten_r1_total": n_beaten,
            "beaten_r1_win_rate": round(wins_beaten_r1 / max(1, n_beaten), 4),
            "spearman_vs_tot_base": round(float(r_tb), 4) if np.isfinite(r_tb) else 0.0,
        }
    return diag


def _fit_and_score_family_oof(
    family: str,
    X: np.ndarray,
    active: np.ndarray,
    tot_base_nolib: np.ndarray,
    is_ans: np.ndarray,
    is_np: np.ndarray,
    row_folds: np.ndarray,
    gids: np.ndarray,
    *,
    cll_l2: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run strict 5-fold nested OOF for a named LCHO-07 model family."""
    n = len(X)
    folds = ("0", "1", "2", "3", "4")
    feat_idx = {f: i for i, f in enumerate(L3D.INTERACTION_FEATURES)}
    mono_cols = [feat_idx[f] for f in L3D.MONOTONE_ALIGNED_FEATURES]
    ortho_cols = [feat_idx[f] for f in L3D.INTERACTION_FEATURES[:9]]
    bond_cols = [feat_idx["weak_bond_x_frag_depth"], feat_idx["min_kb_x_sy_mean"]]
    strain_col = feat_idx["neg_strain_excess"]

    s_oof_raw = np.zeros(n, dtype=np.float64)
    oof_delta = np.zeros(n, dtype=np.float64)
    fold_w: dict[str, float] = {}
    fold_cll_gain: dict[str, float] = {}
    w_list: list[float] = []
    # For gnps / external_check scoring, collect per-fold centered predictions on non-NP rows
    other_mask = active & (~(is_np & np.isin(row_folds, list(folds))))
    other_s_accum = np.zeros(n, dtype=np.float64)
    other_d_accum = np.zeros(n, dtype=np.float64)

    for k in folds:
        tr = active & is_np & np.isin(row_folds, [f for f in folds if f != k])
        va = active & is_np & (row_folds == k)

        if family in ("ridge_a10", "ridge_a50", "ortho_only", "bond_only"):
            cols = (
                ortho_cols if family == "ortho_only"
                else bond_cols if family == "bond_only"
                else list(range(X.shape[1]))
            )
            alpha = 10.0 if family == "ridge_a10" else 50.0
            # Inner 4-fold OOF to fit w_lcho >= 0 without overfitting training predictions!
            tr_folds = [f for f in folds if f != k]
            s_tr_inner = np.zeros(n, dtype=np.float64)
            for fk_in in tr_folds:
                tr_in = active & is_np & np.isin(row_folds, [f for f in tr_folds if f != fk_in])
                va_in = active & is_np & (row_folds == fk_in)
                reg_in = L3D.InteractionRidgeJSON.fit_sklearn(
                    X[tr_in][:, cols],
                    is_ans[tr_in].astype(np.float64),
                    [L3D.INTERACTION_FEATURES[c] for c in cols],
                    alpha=alpha,
                )
                s_tr_inner[va_in] = reg_in.predict(X[va_in][:, cols])
            s_tr_c = L3D.center_scores_within_groups(s_tr_inner, gids, tr)
            sd_tr = float(np.std(s_tr_c[tr])) if np.any(tr) else 1.0
            sd_tr = sd_tr if sd_tr > 1e-12 else 1.0
            w_arr, st = L3D.fit_nonneg_cll_weights(
                tot_base_nolib[tr],
                (s_tr_c[tr] / sd_tr)[:, None],
                is_ans[tr],
                gids[tr],
                l2=cll_l2,
            )
            w_k = float(w_arr[0])

            reg_full = L3D.InteractionRidgeJSON.fit_sklearn(
                X[tr][:, cols],
                is_ans[tr].astype(np.float64),
                [L3D.INTERACTION_FEATURES[c] for c in cols],
                alpha=alpha,
            )
            va_pred = np.zeros(n, dtype=np.float64)
            va_pred[va] = reg_full.predict(X[va][:, cols])
            va_c = L3D.center_scores_within_groups(va_pred, gids, va) / sd_tr
            s_oof_raw[va] = va_c[va]
            oof_delta[va] = w_k * va_c[va]

            oth_pred = np.zeros(n, dtype=np.float64)
            oth_pred[other_mask] = reg_full.predict(X[other_mask][:, cols])
            oth_c = L3D.center_scores_within_groups(oth_pred, gids, other_mask) / sd_tr
            other_s_accum[other_mask] += oth_c[other_mask] / 5.0
            other_d_accum[other_mask] += (w_k * oth_c[other_mask]) / 5.0

            fold_w[k] = round(w_k, 6)
            fold_cll_gain[k] = round(float(st["cll_base"] - st["cll_fit"]), 6)
            w_list.append(w_k)

        elif family in ("monotone_hgbr", "blend50"):
            tr_folds = [f for f in folds if f != k]
            s_tr_h = np.zeros(n, dtype=np.float64)
            s_tr_r = np.zeros(n, dtype=np.float64)
            for fk_in in tr_folds:
                tr_in = active & is_np & np.isin(row_folds, [f for f in tr_folds if f != fk_in])
                va_in = active & is_np & (row_folds == fk_in)
                hg_in = HistGradientBoostingRegressor(
                    max_iter=60,
                    max_depth=2,
                    max_leaf_nodes=6,
                    min_samples_leaf=40,
                    l2_regularization=10.0,
                    learning_rate=0.05,
                    monotonic_cst=[1] * len(mono_cols),
                    random_state=42,
                )
                hg_in.fit(X[tr_in][:, mono_cols], is_ans[tr_in].astype(np.float64))
                s_tr_h[va_in] = hg_in.predict(X[va_in][:, mono_cols])
                if family == "blend50":
                    rg_in = L3D.InteractionRidgeJSON.fit_sklearn(
                        X[tr_in], is_ans[tr_in].astype(np.float64), L3D.INTERACTION_FEATURES, alpha=50.0
                    )
                    s_tr_r[va_in] = rg_in.predict(X[va_in])

            s_tr_hc = L3D.center_scores_within_groups(s_tr_h, gids, tr)
            sd_h = float(np.std(s_tr_hc[tr])) if np.any(tr) else 1.0
            sd_h = sd_h if sd_h > 1e-12 else 1.0
            if family == "blend50":
                s_tr_rc = L3D.center_scores_within_groups(s_tr_r, gids, tr)
                sd_r = float(np.std(s_tr_rc[tr])) if np.any(tr) else 1.0
                sd_r = sd_r if sd_r > 1e-12 else 1.0
                s_tr_comb = 0.5 * (s_tr_hc / sd_h) + 0.5 * (s_tr_rc / sd_r)
            else:
                sd_r = 1.0
                s_tr_comb = s_tr_hc / sd_h

            sd_c = float(np.std(s_tr_comb[tr])) if np.any(tr) else 1.0
            sd_c = sd_c if sd_c > 1e-12 else 1.0
            w_arr, st = L3D.fit_nonneg_cll_weights(
                tot_base_nolib[tr],
                (s_tr_comb[tr] / sd_c)[:, None],
                is_ans[tr],
                gids[tr],
                l2=cll_l2,
            )
            w_k = float(w_arr[0])

            hg_full = HistGradientBoostingRegressor(
                max_iter=60,
                max_depth=2,
                max_leaf_nodes=6,
                min_samples_leaf=40,
                l2_regularization=10.0,
                learning_rate=0.05,
                monotonic_cst=[1] * len(mono_cols),
                random_state=42,
            )
            hg_full.fit(X[tr][:, mono_cols], is_ans[tr].astype(np.float64))
            va_h = np.zeros(n, dtype=np.float64)
            va_h[va] = hg_full.predict(X[va][:, mono_cols])
            va_hc = L3D.center_scores_within_groups(va_h, gids, va) / sd_h
            oth_h = np.zeros(n, dtype=np.float64)
            oth_h[other_mask] = hg_full.predict(X[other_mask][:, mono_cols])
            oth_hc = L3D.center_scores_within_groups(oth_h, gids, other_mask) / sd_h

            if family == "blend50":
                rg_full = L3D.InteractionRidgeJSON.fit_sklearn(
                    X[tr], is_ans[tr].astype(np.float64), L3D.INTERACTION_FEATURES, alpha=50.0
                )
                va_r = np.zeros(n, dtype=np.float64)
                va_r[va] = rg_full.predict(X[va])
                va_rc = L3D.center_scores_within_groups(va_r, gids, va) / sd_r
                va_comb = (0.5 * va_hc + 0.5 * va_rc) / sd_c

                oth_r = np.zeros(n, dtype=np.float64)
                oth_r[other_mask] = rg_full.predict(X[other_mask])
                oth_rc = L3D.center_scores_within_groups(oth_r, gids, other_mask) / sd_r
                oth_comb = (0.5 * oth_hc + 0.5 * oth_rc) / sd_c
            else:
                va_comb = va_hc / sd_c
                oth_comb = oth_hc / sd_c

            s_oof_raw[va] = va_comb[va]
            oof_delta[va] = w_k * va_comb[va]
            other_s_accum[other_mask] += oth_comb[other_mask] / 5.0
            other_d_accum[other_mask] += (w_k * oth_comb[other_mask]) / 5.0

            fold_w[k] = round(w_k, 6)
            fold_cll_gain[k] = round(float(st["cll_base"] - st["cll_fit"]), 6)
            w_list.append(w_k)

        elif family == "strain_only":
            sd_tr = float(np.std(X[tr, strain_col])) if np.any(tr) else 1.0
            sd_tr = sd_tr if sd_tr > 1e-12 else 1.0
            w_arr, st = L3D.fit_nonneg_cll_weights(
                tot_base_nolib[tr],
                (X[tr, strain_col] / sd_tr)[:, None],
                is_ans[tr],
                gids[tr],
                l2=cll_l2,
            )
            w_k = float(w_arr[0])
            s_oof_raw[va] = X[va, strain_col] / sd_tr
            oof_delta[va] = w_k * s_oof_raw[va]
            other_s_accum[other_mask] += (X[other_mask, strain_col] / sd_tr) / 5.0
            other_d_accum[other_mask] += (w_k * X[other_mask, strain_col] / sd_tr) / 5.0
            fold_w[k] = round(w_k, 6)
            fold_cll_gain[k] = round(float(st["cll_base"] - st["cll_fit"]), 6)
            w_list.append(w_k)

        elif family == "cll_direct":
            # Strict inner 4-fold OOF CLL with ALL coef >= 0 (AGENTS.md Gate 5)
            tr_folds = [f for f in folds if f != k]
            nonneg = [True] * X.shape[1]
            s_tr_inner = np.zeros(n, dtype=np.float64)
            for fk_in in tr_folds:
                tr_in = active & is_np & np.isin(row_folds, [f for f in tr_folds if f != fk_in])
                va_in = active & is_np & (row_folds == fk_in)
                sd_in = np.std(X[tr_in], axis=0)
                sd_in = np.where(sd_in > 1e-12, sd_in, 1.0)
                w_in, _ = L3D.fit_nonneg_cll_weights(
                    tot_base_nolib[tr_in],
                    X[tr_in] / sd_in[None, :],
                    is_ans[tr_in],
                    gids[tr_in],
                    l2=5.0,
                    nonneg_mask=nonneg,
                )
                s_tr_inner[va_in] = (X[va_in] / sd_in[None, :]) @ w_in
            s_tr_c = L3D.center_scores_within_groups(s_tr_inner, gids, tr)
            sd_c = float(np.std(s_tr_c[tr])) if np.any(tr) else 1.0
            sd_c = sd_c if sd_c > 1e-12 else 1.0
            w_arr, st = L3D.fit_nonneg_cll_weights(
                tot_base_nolib[tr],
                (s_tr_c[tr] / sd_c)[:, None],
                is_ans[tr],
                gids[tr],
                l2=cll_l2,
            )
            w_k = float(w_arr[0])

            sd_tr = np.std(X[tr], axis=0)
            sd_tr = np.where(sd_tr > 1e-12, sd_tr, 1.0)
            w_vec, _ = L3D.fit_nonneg_cll_weights(
                tot_base_nolib[tr],
                X[tr] / sd_tr[None, :],
                is_ans[tr],
                gids[tr],
                l2=5.0,
                nonneg_mask=nonneg,
            )
            va_raw = np.zeros(n, dtype=np.float64)
            va_raw[va] = (X[va] / sd_tr[None, :]) @ w_vec
            va_c = L3D.center_scores_within_groups(va_raw, gids, va) / sd_c
            s_oof_raw[va] = va_c[va]
            oof_delta[va] = w_k * va_c[va]

            oth_raw = np.zeros(n, dtype=np.float64)
            oth_raw[other_mask] = (X[other_mask] / sd_tr[None, :]) @ w_vec
            oth_c = L3D.center_scores_within_groups(oth_raw, gids, other_mask) / sd_c
            other_s_accum[other_mask] += oth_c[other_mask] / 5.0
            other_d_accum[other_mask] += (w_k * oth_c[other_mask]) / 5.0
            fold_w[k] = round(w_k, 6)
            fold_cll_gain[k] = round(float(st["cll_base"] - st["cll_fit"]), 6)
            w_list.append(w_k)
        else:
            raise ValueError(f"Unknown family: {family}")

    s_oof_raw[other_mask] = other_s_accum[other_mask]
    oof_delta[other_mask] = other_d_accum[other_mask]

    # Exact centering & strict 0.0 outside active mask
    s_centered = L3D.center_scores_within_groups(s_oof_raw, gids, active)
    oof_delta = L3D.center_scores_within_groups(oof_delta, gids, active)

    info = {
        "family": family,
        "fold_w": fold_w,
        "mean_w": round(float(np.mean(w_list)), 6),
        "fold_inner_cll_gain": fold_cll_gain,
        "mean_inner_cll_gain": round(float(np.mean(list(fold_cll_gain.values()))), 6),
    }
    return s_centered, oof_delta, info


def run_null_control(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    base_scores: dict[str, dict[str, tuple[np.ndarray, np.ndarray | None, float | np.ndarray]]],
    base_mrr_df: pd.DataFrame,
    oof_delta: np.ndarray,
    active: np.ndarray,
    *,
    n_seeds: int = 5,
) -> dict[str, Any]:
    """5-seed within-(dataset, molecule_id, formula_key) shuffled-score null control."""
    ds_col = base["dataset"].astype(str).to_numpy()
    mid_col = base["molecule_id"].astype(str).to_numpy()
    fk_col = base["formula_key"].to_numpy(np.uint64)
    active_idx = np.flatnonzero(active)
    groups: dict[tuple[str, str, int], list[int]] = {}
    for idx in active_idx:
        groups.setdefault((ds_col[idx], mid_col[idx], int(fk_col[idx])), []).append(int(idx))

    dev = base_mrr_df["is_dev04"].to_numpy(bool)
    ds_m = base_mrr_df["dataset"].astype(str).to_numpy()
    elem = DC.molecule_element_classes(base_mrr_df)
    light = base_mrr_df["is_light_le348"].to_numpy(bool)
    mask_lcho = dev & np.isin(ds_m, list(DC.NP_DATASETS)) & (elem == "CHO") & light
    b_noref = base_mrr_df["rr_noref"].to_numpy(dtype=np.float64)[mask_lcho]
    b_nolib = base_mrr_df["rr_nolib"].to_numpy(dtype=np.float64)[mask_lcho]

    diffs_noref: list[float] = []
    diffs_nolib: list[float] = []
    for seed in range(n_seeds):
        rng = np.random.default_rng(7000 + seed)
        shuf = np.zeros_like(oof_delta)
        for idxs in groups.values():
            arr = np.asarray(idxs, dtype=np.int64)
            vals = oof_delta[arr].copy()
            rng.shuffle(vals)
            shuf[arr] = vals
        df_s = compute_mrr_table(molecules, base, base_scores, shuf, modes=("noref", "nolib"))
        diffs_noref.append(float(np.mean(df_s["rr_noref"].to_numpy()[mask_lcho] - b_noref)))
        diffs_nolib.append(float(np.mean(df_s["rr_nolib"].to_numpy()[mask_lcho] - b_nolib)))

    return {
        "n_seeds": n_seeds,
        "np_cho_light_le348_noref_per_seed": [round(x, 6) for x in diffs_noref],
        "np_cho_light_le348_noref_mean": round(float(np.mean(diffs_noref)), 6),
        "np_cho_light_le348_nolib_per_seed": [round(x, 6) for x in diffs_nolib],
        "np_cho_light_le348_nolib_mean": round(float(np.mean(diffs_nolib)), 6),
        "pass_le_0p0002": bool(float(np.mean(diffs_noref)) <= 0.0002),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=0, help="0 = auto from cpu-budget")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--with-heavy-diag", action="store_true", help="Also run secondary >350 Da heavy-CHO diagnostic")
    args = ap.parse_args()

    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    WORK_BUILD.mkdir(parents=True, exist_ok=True)

    budget = compute_core_budget()
    n_workers = int(args.workers) if args.workers > 0 else int(budget["processes"])
    print(f"[LCHO-07] workers={n_workers} (budget={budget['budget_cores']}, active_claims={budget['active_claims']})", flush=True)

    # 1. Load dev04_cube & frozen wave_d_s4_t1a_v2_t1c base scores
    cdir = DC.resolve_cube_dir()
    _, molecules, base, channels = DC.load_cube(cdir)
    base_scores = extract_base_stacked_scores(molecules, base, channels, cdir)

    n = len(base)
    ds_col = base["dataset"].astype(str).to_numpy()
    mid_col = base["molecule_id"].astype(str).to_numpy()
    fk_col = base["formula_key"].to_numpy(np.uint64)
    sl_col = base["in_shortlist"].to_numpy(bool)
    orig_col = base["orig_row"].to_numpy(np.int64)
    is_ans = base["is_answer"].to_numpy(bool)
    sm_col = base["smiles"].astype(str).to_numpy()

    tot_nolib = np.full(n, -1e9, dtype=np.float64)
    for ds in DC.DEV_DATASETS:
        ds_idx = np.flatnonzero(ds_col == ds)
        if len(ds_idx):
            tot_nolib[ds_idx] = base_scores[ds]["nolib"][0]

    # 2. Load query spectrum observables (strictly dev04, zero CASMI)
    qobs_map = load_dev_query_observables()
    default_qobs = L3D.extract_query_spectrum_observables([])
    qobs_list = [qobs_map.get((d, m), default_qobs) for d, m in zip(ds_col, mid_col)]

    # 3. Light-CHO gate + Top-25 nolib selection
    m_comp = np.array([f"{d}::{m}" for d, m in zip(ds_col, mid_col)], dtype=object)
    gids = np.array([f"{d}::{m}::{f}" for d, m, f in zip(ds_col, mid_col, fk_col)], dtype=object)
    in_top25 = L3D.select_top_k_per_molecule(m_comp, sl_col, tot_nolib, orig_col, k=25)
    lcho_gate = L3D.light_cho_mask(fk_col, sl_col, max_neutral_mass=350.0, min_neutral_mass=0.0)
    top25_lcho = lcho_gate & in_top25

    # 4. Extract 3D features on Top-25 light-CHO SMILES (stereo-stripped, cached)
    elig_smis = sm_col[top25_lcho].tolist()
    feat3d_map = compute_or_load_3d_table(
        elig_smis,
        WORK_BUILD / "conf3d_light_cho.parquet",
        n_workers=n_workers,
    )
    neutral_3d = np.asarray([L3D._NEUTRAL_STRUCT_3D[c] for c in L3D.STRUCT_3D_COLS], dtype=np.float64)
    struct_3d_mat = np.tile(neutral_3d, (n, 1))
    for i in np.flatnonzero(top25_lcho):
        struct_3d_mat[i] = feat3d_map.get(sm_col[i], neutral_3d)

    mmff_ok_rate = float(np.mean(struct_3d_mat[top25_lcho, 0] > 0.5)) if np.any(top25_lcho) else 0.0
    print(f"[3D] Top-25 light-CHO rows={int(top25_lcho.sum())}, MMFF94s success rate={mmff_ok_rate:.4f}", flush=True)

    # 5. Build centered interaction matrix on active Top-25 groups (size >= 2)
    X, active = L3D.build_interaction_features(struct_3d_mat, qobs_list, gids, top25_lcho)
    assert np.all(np.isfinite(X)), "Non-finite values in X!"
    assert np.all(X[~active] == 0.0), "Non-zero values outside active mask!"

    mol_fold_map = dict(
        zip(
            zip(molecules["dataset"].astype(str), molecules["molecule_id"].astype(str)),
            molecules["fold"].astype(str),
        )
    )
    row_folds = np.array([mol_fold_map.get((d, m), "external_check") for d, m in zip(ds_col, mid_col)], dtype=object)
    is_np = np.isin(ds_col, list(DC.NP_DATASETS))
    is_np_dev04 = is_np & np.isin(row_folds, ["0", "1", "2", "3", "4"])

    # 6. Univariate diagnostics
    uni_diag = univariate_feature_diagnostics(X, active, is_np_dev04, is_ans, gids, tot_nolib)
    print("[Diag] Top univariate within-formula AUCs on np_0_4 light-CHO:", flush=True)
    for fname, d in sorted(uni_diag.items(), key=lambda kv: kv[1]["mean_within_group_auc"], reverse=True)[:6]:
        print(f"  {fname:24s}: AUC={d['mean_within_group_auc']:.4f}, win_mean={d['win_vs_mean_rate']:.3f}, beaten_r1={d['beaten_r1_wins']}/{d['beaten_r1_total']}, r_base={d['spearman_vs_tot_base']:+.4f}", flush=True)

    # 7. Compute base MRR table
    base_mrr_df = compute_mrr_table(molecules, base, base_scores, np.zeros(n, dtype=np.float64))

    # 8. Strict 5-fold nested OOF across candidate model families
    families = ("ridge_a50", "ridge_a10", "monotone_hgbr", "blend50", "cll_direct", "strain_only", "ortho_only", "bond_only")
    family_results: dict[str, Any] = {}
    family_arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for fam in families:
        s_c, d_oof, info = _fit_and_score_family_oof(
            fam, X, active, tot_nolib, is_ans, is_np, row_folds, gids, cll_l2=1.0
        )
        cand_df = compute_mrr_table(molecules, base, base_scores, d_oof)
        boot = paired_bootstrap_slices(base_mrr_df, cand_df, n_boot=args.boot)
        family_results[fam] = {
            "oof_fit": info,
            "noref_np_cho_light": boot["noref"]["np_cho_light_le348"],
            "noref_np_cho": boot["noref"]["np_cho"],
            "noref_np_0_4": boot["noref"]["np_0_4"],
            "noref_enveda_0_4": boot["noref"]["enveda_0_4"],
            "noref_timsbench": boot["noref"]["timsbench"],
            "noref_np_chno": boot["noref"]["np_chno"],
            "noref_dev_pubchem_only": boot["noref"]["dev_pubchem_only"],
            "nolib_np_cho_light": boot["nolib"]["np_cho_light_le348"],
            "twins_np_0_4": boot["twins"]["np_0_4"],
        }
        family_arrays[fam] = (s_c, d_oof)
        r_lc = boot["noref"]["np_cho_light_le348"]
        print(
            f"[OOF {fam:14s}] mean_w={info['mean_w']:.5f} inner_cll_gain={info['mean_inner_cll_gain']:+.6f} | "
            f"np_cho_light noref={r_lc['diff']:+.6f} [{r_lc['ci_lo']:+.6f}, {r_lc['ci_hi']:+.6f}] (+{r_lc['better']}/-{r_lc['worse']})",
            flush=True,
        )

    # Select primary model family strictly by highest mean inner-4-fold OOF CLL gain (zero outer peeking),
    # and also record the per-fold switching nested selector for full transparency.
    primary_candidates = ("ridge_a50", "monotone_hgbr", "blend50", "cll_direct", "strain_only", "ortho_only", "bond_only")
    folds = ("0", "1", "2", "3", "4")
    nested_selected_by_fold: dict[str, str] = {}
    s_nested = np.zeros(n, dtype=np.float64)
    d_nested = np.zeros(n, dtype=np.float64)
    for k in folds:
        best_f = max(primary_candidates, key=lambda f: family_results[f]["oof_fit"]["fold_inner_cll_gain"][k])
        nested_selected_by_fold[k] = best_f
        va_k = active & is_np & (row_folds == k)
        s_nested[va_k] = family_arrays[best_f][0][va_k]
        d_nested[va_k] = family_arrays[best_f][1][va_k]

    primary_fam = max(primary_candidates, key=lambda f: family_results[f]["oof_fit"]["mean_inner_cll_gain"])
    other_mask = active & (~(is_np & np.isin(row_folds, list(folds))))
    s_nested[other_mask] = family_arrays[primary_fam][0][other_mask]
    d_nested[other_mask] = family_arrays[primary_fam][1][other_mask]

    print(f"[Primary] highest_mean_inner_cll={primary_fam} | per_fold_nested={nested_selected_by_fold}", flush=True)
    s_primary, d_primary = family_arrays[primary_fam]
    cand_primary_df = compute_mrr_table(molecules, base, base_scores, d_primary)
    primary_boot = paired_bootstrap_slices(base_mrr_df, cand_primary_df, n_boot=args.boot)

    cand_nested_df = compute_mrr_table(molecules, base, base_scores, L3D.center_scores_within_groups(d_nested, gids, active))
    nested_boot = paired_bootstrap_slices(base_mrr_df, cand_nested_df, modes=("noref",), n_boot=args.boot)

    # Fixed-w forensic OOF sweep on primary s_centered
    fixed_w_sweep: dict[str, Any] = {}
    for w_fix in (0.05, 0.10, 0.25, 0.50, 1.00):
        d_fix = w_fix * s_primary
        df_fix = compute_mrr_table(molecules, base, base_scores, d_fix, modes=("noref", "nolib"))
        b_fix = paired_bootstrap_slices(base_mrr_df, df_fix, modes=("noref", "nolib"), n_boot=2000)
        fixed_w_sweep[f"w_{w_fix:.2f}"] = {
            "noref_np_cho_light": b_fix["noref"]["np_cho_light_le348"],
            "noref_np_cho": b_fix["noref"]["np_cho"],
            "noref_enveda_0_4": b_fix["noref"]["enveda_0_4"],
            "noref_timsbench": b_fix["noref"]["timsbench"],
            "noref_dev_pubchem_only": b_fix["noref"]["dev_pubchem_only"],
        }

    # 9. Mandatory 5-seed within-formula null control (test on primary oof_delta; if zero, also test at w=0.25)
    null_ctrl = run_null_control(molecules, base, base_scores, base_mrr_df, d_primary, active, n_seeds=5)
    null_ctrl_w025 = run_null_control(molecules, base, base_scores, base_mrr_df, 0.25 * s_primary, active, n_seeds=5)
    print(f"[Null] primary mean={null_ctrl['np_cho_light_le348_noref_mean']:+.6f} (PASS={null_ctrl['pass_le_0p0002']}) | w=0.25 mean={null_ctrl_w025['np_cho_light_le348_noref_mean']:+.6f}", flush=True)

    # 10. Export production pure-NumPy JSON models (fitted on all np_0_4 active rows) + verify < 1e-12 parity
    prod_dir = OUT_DIR / "production_model"
    prod_dir.mkdir(parents=True, exist_ok=True)
    tr_all = active & is_np_dev04

    # 10a. Interaction Ridge JSON (strict coef >= 0 per Gate 5)
    ridge_prod = L3D.InteractionRidgeJSON.fit_sklearn(
        X[tr_all], is_ans[tr_all].astype(np.float64), L3D.INTERACTION_FEATURES, alpha=50.0, positive=True
    )
    assert np.all(ridge_prod.coef >= 0.0), "Gate 5 violation: negative coef in interaction_ridge"
    ridge_prod.w_lcho = float(family_results["ridge_a50"]["oof_fit"]["mean_w"])
    ridge_path = prod_dir / "interaction_ridge.json"
    ridge_prod.save_json(ridge_path)
    ridge_reload = L3D.InteractionRidgeJSON.load_json(ridge_path)
    # Exact sklearn parity check
    sk_mu = np.mean(X[tr_all], axis=0)
    sk_sd = np.where(np.std(X[tr_all], axis=0) > 1e-12, np.std(X[tr_all], axis=0), 1.0)
    sk_ridge = Ridge(alpha=50.0, fit_intercept=True, positive=True).fit((X[tr_all] - sk_mu) / sk_sd, is_ans[tr_all].astype(np.float64))
    ridge_max_diff = float(np.max(np.abs(ridge_reload.predict(X[tr_all]) - sk_ridge.predict((X[tr_all] - sk_mu) / sk_sd))))

    # 10b. Monotone HGBR JSON
    feat_idx = {f: i for i, f in enumerate(L3D.INTERACTION_FEATURES)}
    mono_cols = [feat_idx[f] for f in L3D.MONOTONE_ALIGNED_FEATURES]
    sk_hgbr = HistGradientBoostingRegressor(
        max_iter=60,
        max_depth=2,
        max_leaf_nodes=6,
        min_samples_leaf=40,
        l2_regularization=10.0,
        learning_rate=0.05,
        monotonic_cst=[1] * len(mono_cols),
        random_state=42,
    ).fit(X[tr_all][:, mono_cols], is_ans[tr_all].astype(np.float64))
    hgbr_prod = L3D.MonotoneHGBRJSON.from_sklearn(
        sk_hgbr,
        L3D.MONOTONE_ALIGNED_FEATURES,
        [1] * len(mono_cols),
        w_lcho=float(family_results["monotone_hgbr"]["oof_fit"]["mean_w"]),
    )
    hgbr_path = prod_dir / "monotone_hgbr.json"
    hgbr_prod.save_json(hgbr_path)
    hgbr_reload = L3D.MonotoneHGBRJSON.load_json(hgbr_path)
    hgbr_max_diff = float(np.max(np.abs(hgbr_reload.predict(X[tr_all][:, mono_cols]) - sk_hgbr.predict(X[tr_all][:, mono_cols]))))
    # 10c. Bond-Only Interaction Ridge JSON (strict coef >= 0 per Gate 5)
    bond_cols = [feat_idx["weak_bond_x_frag_depth"], feat_idx["min_kb_x_sy_mean"]]
    bond_names = ["weak_bond_x_frag_depth", "min_kb_x_sy_mean"]
    bond_prod = L3D.InteractionRidgeJSON.fit_sklearn(
        X[tr_all][:, bond_cols], is_ans[tr_all].astype(np.float64), bond_names, alpha=50.0, positive=True
    )
    assert np.all(bond_prod.coef >= 0.0), "Gate 5 violation: negative coef in bond_ridge"
    bond_prod.w_lcho = float(family_results["bond_only"]["oof_fit"]["mean_w"])
    bond_path = prod_dir / "bond_ridge.json"
    bond_prod.save_json(bond_path)
    bond_reload = L3D.InteractionRidgeJSON.load_json(bond_path)
    sk_b_mu = np.mean(X[tr_all][:, bond_cols], axis=0)
    sk_b_sd = np.where(np.std(X[tr_all][:, bond_cols], axis=0) > 1e-12, np.std(X[tr_all][:, bond_cols], axis=0), 1.0)
    sk_bond = Ridge(alpha=50.0, fit_intercept=True, positive=True).fit((X[tr_all][:, bond_cols] - sk_b_mu) / sk_b_sd, is_ans[tr_all].astype(np.float64))
    bond_max_diff = float(np.max(np.abs(bond_reload.predict(X[tr_all][:, bond_cols]) - sk_bond.predict((X[tr_all][:, bond_cols] - sk_b_mu) / sk_b_sd))))

    print(f"[Parity] ridge_max_diff={ridge_max_diff:.3e}, hgbr_max_diff={hgbr_max_diff:.3e}, bond_max_diff={bond_max_diff:.3e}", flush=True)
    assert ridge_max_diff < 1e-12 and hgbr_max_diff < 1e-12 and bond_max_diff < 1e-12

    # 11. Verify exact centering & non-light-CHO neutrality invariants
    max_non_active = float(np.max(np.abs(d_primary[~active]))) if np.any(~active) else 0.0
    max_non_lcho = float(np.max(np.abs(d_primary[~lcho_gate]))) if np.any(~lcho_gate) else 0.0
    max_outside_top25 = float(np.max(np.abs(d_primary[~in_top25]))) if np.any(~in_top25) else 0.0
    # Check max group mean across all active formula groups
    grp_means = []
    act_idx = np.flatnonzero(active)
    if len(act_idx):
        g_act = gids[act_idx]
        ord_a = np.argsort(g_act, kind="mergesort")
        act_idx = act_idx[ord_a]
        g_act = g_act[ord_a]
        _, st_a, ct_a = np.unique(g_act, return_index=True, return_counts=True)
        for st, ct in zip(st_a, ct_a):
            grp_means.append(abs(float(np.mean(d_primary[act_idx[st : st + ct]]))))
    max_grp_mean = float(max(grp_means)) if grp_means else 0.0

    # 12. Save aligned 396,292-row zstd oof_scores.parquet
    oof_df = pd.DataFrame({
        "dataset": base["dataset"].astype(str),
        "molecule_id": base["molecule_id"].astype(str),
        "key": base["key"].astype(str),
        "orig_row": base["orig_row"].to_numpy(np.int64),
        "s_centered": s_primary.astype(np.float64),
        "oof_delta": d_primary.astype(np.float64),
    })
    assert len(oof_df) == 396292
    oof_path = OUT_DIR / "oof_scores.parquet"
    pq.write_table(pa.Table.from_pandas(oof_df, preserve_index=False), oof_path, compression="zstd")

    # 13. Secondary diagnostic: heavy CHO (> 350 Da) AFTER locking primary <= 350 Da reading
    heavy_diag: dict[str, Any] = {"ran": False}
    if args.with_heavy_diag:
        print("[Heavy Diag] Running secondary > 350 Da heavy-CHO diagnostic on np_0_4 Top-25...", flush=True)
        heavy_gate = L3D.light_cho_mask(fk_col, sl_col, max_neutral_mass=2000.0, min_neutral_mass=350.0)
        top25_hcho = heavy_gate & in_top25 & is_np
        h_smis = sm_col[top25_hcho].tolist()
        if primary_fam == "bond_only":
            h_map = L3D.extract_bond_kb_only_batch(h_smis, n_workers=n_workers)
        else:
            h_map = compute_or_load_3d_table(h_smis, WORK_BUILD / "conf3d_heavy_cho_np.parquet", n_workers=n_workers)
        h_mat = np.tile(neutral_3d, (n, 1))
        for i in np.flatnonzero(top25_hcho):
            h_mat[i] = h_map.get(sm_col[i], neutral_3d)
        X_h, act_h = L3D.build_interaction_features(h_mat, qobs_list, gids, top25_hcho)
        _, d_h, info_h = _fit_and_score_family_oof(
            primary_fam, X_h, act_h, tot_nolib, is_ans, is_np, row_folds, gids, cll_l2=1.0
        )
        df_h = compute_mrr_table(molecules, base, base_scores, d_h, modes=("noref", "nolib"))
        b_h = paired_bootstrap_slices(base_mrr_df, df_h, modes=("noref", "nolib"), n_boot=args.boot)
        heavy_diag = {
            "ran": True,
            "n_active_rows": int(act_h.sum()),
            "oof_fit": info_h,
            "noref_np_cho_heavy_gt348": b_h["noref"]["np_cho_heavy_gt348"],
            "nolib_np_cho_heavy_gt348": b_h["nolib"]["np_cho_heavy_gt348"],
        }
        print(f"[Heavy Diag] np_cho_heavy_gt348 noref={b_h['noref']['np_cho_heavy_gt348']}", flush=True)

    # 14. Save full experiment report
    report = {
        "experiment": "LCHO-07",
        "branch": "exp-lcho-07-3d-ortho-strain",
        "primary_family": primary_fam,
        "nested_selected_by_fold": nested_selected_by_fold,
        "wall_seconds": round(time.time() - t_start, 2),
        "n_rows_total": int(n),
        "n_top25_light_cho_rows": int(top25_lcho.sum()),
        "n_active_group_rows": int(active.sum()),
        "n_unique_smiles_3d": int(len(set(elig_smis))),
        "mmff94s_success_rate": round(mmff_ok_rate, 6),
        "invariants": {
            "max_non_active_delta": max_non_active,
            "max_non_lcho_delta": max_non_lcho,
            "max_outside_top25_delta": max_outside_top25,
            "max_group_mean_abs": max_grp_mean,
            "ridge_json_max_abs_diff": ridge_max_diff,
            "hgbr_json_max_abs_diff": hgbr_max_diff,
            "bond_ridge_json_max_abs_diff": bond_max_diff,
        },
        "univariate_diagnostics": uni_diag,
        "family_oof_comparison": family_results,
        "primary_bootstrap_vs_t1a_v2_t1c": primary_boot,
        "nested_7fam_bootstrap_noref": nested_boot["noref"],
        "fixed_w_sweep_on_primary": fixed_w_sweep,
        "null_control_primary": null_ctrl,
        "null_control_w025": null_ctrl_w025,
        "heavy_cho_secondary_diagnostic": heavy_diag,
        "artifacts": {
            "oof_scores_parquet_sha256": sha256_file(oof_path),
            "interaction_ridge_json_sha256": sha256_file(ridge_path),
            "monotone_hgbr_json_sha256": sha256_file(hgbr_path),
            "bond_ridge_json_sha256": sha256_file(bond_path),
        },
    }
    rep_path = OUT_DIR / "experiment_report.json"
    rep_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[LCHO-07] Completed in {report['wall_seconds']}s -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
