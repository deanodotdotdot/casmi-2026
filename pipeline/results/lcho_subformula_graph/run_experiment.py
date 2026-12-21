"""LCHO-08 end-to-end experiment runner (0-CU local CPU, zero CASMI reads).

Steps:
  1. Load `dev04_cube` (`molecules.parquet`, `base_candidates.parquet`, channels) and stage-cleaned
     query MS2 spectra for all 4 dev datasets (strictly zero CASMI reads).
  2. Extract frozen `wave_d_s4_t1a_v2_t1c` base scores via `apply_t1a_v2_t1c`.
  3. Extract stereo-stripped (`Chem.RemoveStereochemistry`) connected heavy-atom `(C, O, RDBE)`
     subgraph tables (`<= 3` bond cuts) for all shortlisted light-CHO (`<= 350.0 Da`, pure CHO)
     candidates, assign exact `<= 5 mDa / 10 ppm` `(C, H, O)` peak subformulas, and compute the
     3 physically positive features `(f_feasible_int, f_rdbe_match, f_oxy_cluster)`.
  4. Mean-center strictly within `(dataset, molecule_id, formula_key)` groups (size >= 2; exact
     0.0 outside active light-CHO groups).
  5. Fit non-negative `L-BFGS-B` (`w >= 0`) CLL weights via strict 5-fold nested OOF on `np_0_4`
     (`fold in {'0'..'4'}`) with 0.0% prior shrinkage; export pure-NumPy JSON model and verify
     `< 1e-12` parity.
  6. Save aligned 396,292-row zstd `oof_scores.parquet`, run 10,000-rep paired bootstrap vs
     `wave_d_s4_t1a_v2_t1c`, 5-seed within-formula null control, and secondary `> 350 Da` check.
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
from scipy.stats import pearsonr

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.formula.rules import INDEX as ELEM_INDEX
from pipeline.formula.rules import mass_of, unpack_keys
from pipeline.isomer_rank import lcho_subformula_graph as LSG
from pipeline.isomer_rank import score as rank_score
from pipeline.paths import INPUTS
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c
from pipeline.threading_guard import configure_worker_threads

OUT_DIR = Path(__file__).resolve().parent


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dev04_query_spectra() -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Load stage-cleaned query MS2 spectra for all 4 dev04 datasets (zero CASMI reads)."""
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for ds in DC.DEV_DATASETS:
        DC.assert_no_casmi([ds])
        sp_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        df = pd.read_parquet(
            sp_path,
            columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"],
        )
        for mid, ad, pmz, mzs, ints in zip(
            df["molecule_id"].astype(str),
            df["adduct"],
            df["precursor_mz"].to_numpy(np.float64),
            df["ms2_mzs"],
            df["ms2_normalized_intensities"],
        ):
            out.setdefault((ds, mid), []).append({
                "adduct": ad,
                "precursor_mz": float(pmz),
                "ms2_mzs": mzs,
                "ms2_intensities": ints,
            })
    return out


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


def compute_dev04_features(
    base: pd.DataFrame,
    query_spectra: dict[tuple[str, str], list[dict[str, Any]]],
    *,
    max_neutral_mass: float = 350.0,
    min_neutral_mass: float = 0.0,
    n_workers: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Compute raw and within-formula centered `(f_feasible_int, f_rdbe_match, f_oxy_cluster)`."""
    t0 = time.perf_counter()
    n = len(base)
    fk = base["formula_key"].to_numpy(np.uint64)
    sl = base["in_shortlist"].to_numpy(bool)
    gate = LSG.light_cho_formula_mask(
        fk, sl, max_neutral_mass=max_neutral_mass, min_neutral_mass=min_neutral_mass
    )
    elig_idx = np.flatnonzero(gate)
    raw_X = np.zeros((n, 3), dtype=np.float64)
    if len(elig_idx) == 0:
        return raw_X, np.zeros_like(raw_X), np.zeros(n, dtype=bool), {"n_elig": 0}

    # Extract subgraph tables for unique eligible SMILES in parallel
    uniq_sm = base["smiles"].iloc[elig_idx].astype(str).unique().tolist()
    t_sg0 = time.perf_counter()
    sg_map = LSG.extract_subgraph_tables_batch(uniq_sm, n_workers=n_workers)
    t_sg = time.perf_counter() - t_sg0
    n_sg_ok = sum(1 for v in sg_map.values() if v is not None)

    # Group eligible rows by (dataset, molecule_id, formula_key) so subformula assignment runs once per group
    ds_arr = base["dataset"].astype(str).to_numpy()
    mid_arr = base["molecule_id"].astype(str).to_numpy()
    sm_arr = base["smiles"].astype(str).to_numpy()

    by_grp: dict[tuple[str, str, int], list[int]] = {}
    for idx in elig_idx:
        by_grp.setdefault((ds_arr[idx], mid_arr[idx], int(fk[idx])), []).append(int(idx))

    counts_all = unpack_keys(fk)
    masses_all = mass_of(counts_all)
    c_col = counts_all[:, ELEM_INDEX["C"]]
    h_col = counts_all[:, ELEM_INDEX["H"]]
    o_col = counts_all[:, ELEM_INDEX["O"]]

    subf_cache = LSG.ParentSubformulaCache()
    t_sc0 = time.perf_counter()
    n_peaks_total = 0
    n_peaks_assigned = 0
    n_peaks_unambig = 0

    for (ds, mid, _fval), idxs in by_grp.items():
        if len(idxs) < 2:
            continue
        specs = query_spectra.get((ds, mid), [])
        if not specs:
            continue
        i0 = idxs[0]
        asgn_specs = LSG.prepare_assigned_spectra(
            specs,
            int(c_col[i0]),
            int(h_col[i0]),
            int(o_col[i0]),
            float(masses_all[i0]),
            cache=subf_cache,
        )
        if not asgn_specs:
            continue
        for sp in asgn_specs:
            n_peaks_total += int(sp["c"].size)
            n_peaks_assigned += int(np.sum(sp["c"] >= 1))
            n_peaks_unambig += int(np.sum(sp["n_co"] == 1))

        for idx in idxs:
            tab = sg_map.get(sm_arr[idx])
            f1, f2, f3 = LSG.score_candidate_against_spectra(tab, asgn_specs)
            raw_X[idx, 0] = f1
            raw_X[idx, 1] = f2
            raw_X[idx, 2] = f3

    t_sc = time.perf_counter() - t_sc0

    m_composite = np.array([f"{d}::{m}" for d, m in zip(ds_arr, mid_arr)], dtype=object)
    X_centered, active = LSG.center_within_formula_groups(
        raw_X, m_composite, fk, sl, max_neutral_mass=max_neutral_mass, min_neutral_mass=min_neutral_mass
    )
    stats = {
        "n_elig_rows": int(len(elig_idx)),
        "n_active_rows": int(np.sum(active)),
        "n_uniq_smiles": int(len(uniq_sm)),
        "n_sg_ok": int(n_sg_ok),
        "subgraph_sec": round(t_sg, 2),
        "ms_per_unique_smiles": round(1000.0 * t_sg / max(1, len(uniq_sm)), 3),
        "score_sec": round(t_sc, 2),
        "total_sec": round(time.perf_counter() - t0, 2),
        "n_peaks_total": n_peaks_total,
        "n_peaks_assigned": n_peaks_assigned,
        "peak_assigned_rate": round(n_peaks_assigned / max(1, n_peaks_total), 4),
        "peak_unambig_rate": round(n_peaks_unambig / max(1, n_peaks_assigned), 4),
    }
    return raw_X, X_centered, active, stats


def compute_univariate_diagnostics(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    base_scores: dict[str, dict[str, tuple[np.ndarray, np.ndarray | None, float | np.ndarray]]],
    X_centered: np.ndarray,
    active: np.ndarray,
) -> dict[str, Any]:
    """Compute within-formula AUC, win rates, and correlations on `np_0_4` light CHO."""
    n = len(base)
    ds_col = base["dataset"].astype(str).to_numpy()
    mid_col = base["molecule_id"].astype(str).to_numpy()
    fk_col = base["formula_key"].to_numpy(np.uint64)
    is_ans = base["is_answer"].to_numpy(bool)
    raw_frag_v2 = base["raw_frag_v2"].to_numpy(np.float64)

    tot_base = np.zeros(n, dtype=np.float64)
    for ds in DC.DEV_DATASETS:
        idx = np.flatnonzero(ds_col == ds)
        if len(idx):
            tot_base[idx] = base_scores[ds]["nolib"][0]

    mol_fold_map = dict(
        zip(
            zip(molecules["dataset"].astype(str), molecules["molecule_id"].astype(str)),
            molecules["fold"].astype(str),
        )
    )
    row_folds = np.array([mol_fold_map.get((d, m), "external_check") for d, m in zip(ds_col, mid_col)], dtype=object)
    mask_np = active & np.isin(ds_col, list(DC.NP_DATASETS)) & np.isin(row_folds, ["0", "1", "2", "3", "4"])

    # Group by (ds, mid, fk)
    by_g: dict[tuple[str, str, int], list[int]] = {}
    for i in np.flatnonzero(mask_np):
        by_g.setdefault((ds_col[i], mid_col[i], int(fk_col[i])), []).append(int(i))

    diag: dict[str, Any] = {}
    for j, fname in enumerate(LSG.FEATURE_NAMES):
        aucs: list[float] = []
        wins_vs_mean = 0
        n_var_groups = 0
        wins_vs_top1_beaten = 0
        n_beaten = 0

        for idxs in by_g.values():
            arr = np.asarray(idxs, dtype=np.int64)
            a_pos = np.flatnonzero(is_ans[arr])
            if len(a_pos) == 0:
                continue
            vals = X_centered[arr, j]
            if float(np.std(vals)) < 1e-12:
                continue
            n_var_groups += 1
            ans_val = float(np.max(vals[a_pos]))
            if ans_val > 0.0:
                wins_vs_mean += 1
            neg_vals = vals[~is_ans[arr]]
            if len(neg_vals) > 0:
                auc = float(np.mean(ans_val > neg_vals) + 0.5 * np.mean(ans_val == neg_vals))
                aucs.append(auc)
            # Check beaten molecules (answer != top1 of tot_base in group)
            tb = tot_base[arr]
            top1_local = int(np.argmax(tb))
            if not is_ans[arr[top1_local]]:
                n_beaten += 1
                if ans_val > float(vals[top1_local]):
                    wins_vs_top1_beaten += 1

        # Correlations on active np_0_4 rows
        v_all = X_centered[mask_np, j]
        r_tot = float(pearsonr(v_all, tot_base[mask_np]).statistic) if float(np.std(v_all)) > 1e-12 else 0.0
        fv2 = np.nan_to_num(raw_frag_v2[mask_np], nan=0.0)
        r_fv2 = float(pearsonr(v_all, fv2).statistic) if float(np.std(v_all)) > 1e-12 else 0.0

        diag[fname] = {
            "n_var_groups": n_var_groups,
            "mean_within_group_auc": round(float(np.mean(aucs)), 5) if aucs else 0.5,
            "win_rate_vs_group_mean": round(wins_vs_mean / max(1, n_var_groups), 4),
            "wins_vs_beaten_top1": f"{wins_vs_top1_beaten}/{n_beaten}",
            "win_rate_vs_beaten_top1": round(wins_vs_top1_beaten / max(1, n_beaten), 4),
            "r_vs_tot_base": round(r_tot, 4),
            "r_vs_raw_frag_v2": round(r_fv2, 4),
        }
    return diag


def run_oof_cll_fit(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    base_scores: dict[str, dict[str, tuple[np.ndarray, np.ndarray | None, float | np.ndarray]]],
    X_centered: np.ndarray,
    active: np.ndarray,
    *,
    l2: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, LSG.SubformulaGraphModel, dict[str, Any]]:
    """Strict 5-fold nested OOF non-negative CLL fit on `np_0_4` (`fold in {'0'..'4'}`)."""
    n, d = X_centered.shape
    ds_col = base["dataset"].astype(str).to_numpy()
    mid_col = base["molecule_id"].astype(str).to_numpy()
    tot_base_full = np.zeros(n, dtype=np.float64)
    for ds in DC.DEV_DATASETS:
        ds_idx = np.flatnonzero(ds_col == ds)
        if len(ds_idx):
            tot_base_full[ds_idx] = base_scores[ds]["nolib"][0]

    mol_fold_map = dict(
        zip(
            zip(molecules["dataset"].astype(str), molecules["molecule_id"].astype(str)),
            molecules["fold"].astype(str),
        )
    )
    row_folds = np.array([mol_fold_map.get((d, m), "external_check") for d, m in zip(ds_col, mid_col)], dtype=object)
    is_np = np.isin(ds_col, list(DC.NP_DATASETS))
    is_ans = base["is_answer"].to_numpy(bool)
    fk = base["formula_key"].to_numpy(np.uint64)
    gids = np.array([f"{d}::{m}::{f}" for d, m, f in zip(ds_col, mid_col, fk)], dtype=object)

    oof_delta = np.zeros(n, dtype=np.float64)
    fold_weights: dict[str, list[float]] = {}
    fold_scales: dict[str, list[float]] = {}
    fold_stats: dict[str, Any] = {}
    folds = ("0", "1", "2", "3", "4")

    for k in folds:
        tr_mask = active & is_np & np.isin(row_folds, [f for f in folds if f != k])
        sd_k = np.array(
            [float(np.std(X_centered[tr_mask, j])) if np.any(tr_mask) else 1.0 for j in range(d)],
            dtype=np.float64,
        )
        sd_k = np.where(sd_k > 1e-12, sd_k, 1.0)
        fold_scales[k] = [float(x) for x in sd_k]

        w_std_k, st_k = LSG.fit_nonneg_cll_weights(
            tot_base_full[tr_mask],
            X_centered[tr_mask] / sd_k[None, :],
            is_ans[tr_mask],
            gids[tr_mask],
            l2=l2,
        )
        w_raw_k = w_std_k / sd_k
        fold_weights[k] = [round(float(x), 6) for x in w_std_k]
        fold_stats[k] = {**st_k, "w_std": fold_weights[k], "sd": [round(float(x), 6) for x in sd_k]}

        va_mask = active & is_np & (row_folds == k)
        oof_delta[va_mask] = X_centered[va_mask] @ w_raw_k

    # Mean across 5 folds for gnps_timstof_stress / external_check & pure-NumPy JSON export
    w_std_mean = np.mean([np.array(fold_weights[k], dtype=np.float64) for k in folds], axis=0)
    sd_mean = np.mean([np.array(fold_scales[k], dtype=np.float64) for k in folds], axis=0)
    sd_mean = np.where(sd_mean > 1e-12, sd_mean, 1.0)

    model = LSG.SubformulaGraphModel(
        weights_std=w_std_mean,
        scales=sd_mean,
        metadata={"l2": l2, "fold_weights_std": fold_weights},
    )
    other_mask = active & (~(is_np & np.isin(row_folds, list(folds))))
    oof_delta[other_mask] = model.predict_delta(X_centered[other_mask])

    # Unit-scale combined s_centered for bundling
    X_std_all = X_centered / sd_mean[None, :]
    w_norm = float(np.linalg.norm(w_std_mean))
    if w_norm > 1e-12:
        s_centered = X_std_all @ (w_std_mean / w_norm)
    else:
        s_centered = np.mean(X_std_all, axis=1)

    s_centered = np.where(active, s_centered, 0.0)
    oof_delta = np.where(active, oof_delta, 0.0)

    info = {
        "l2": l2,
        "feature_names": list(LSG.FEATURE_NAMES),
        "fold_weights_std": fold_weights,
        "mean_weights_std": [round(float(x), 6) for x in w_std_mean],
        "mean_scales": [round(float(x), 6) for x in sd_mean],
        "mean_weights_raw": [round(float(x), 6) for x in model.weights_raw],
        "fold_stats": fold_stats,
        "n_active_rows": int(np.sum(active)),
    }
    return s_centered, oof_delta, model, info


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
        rng = np.random.default_rng(8000 + seed)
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
    configure_worker_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--l2", type=float, default=1.0)
    args = ap.parse_args()

    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load dev04_cube & query spectra
    cube_dir = DC.resolve_cube_dir()
    molecules = pd.read_parquet(cube_dir / "molecules.parquet")
    base = pd.read_parquet(cube_dir / "base_candidates.parquet")
    channels = {p.stem: pd.read_parquet(p) for p in sorted((cube_dir / "channels").glob("*.parquet"))}

    query_spectra = load_dev04_query_spectra()
    base_scores = extract_base_stacked_scores(molecules, base, channels, cube_dir)
    base_mrr_df = compute_mrr_table(molecules, base, base_scores, np.zeros(len(base), dtype=np.float64))

    # 2. Primary light-CHO (<= 350.0 Da) feature extraction & diagnostics
    _, X_c, active, feat_stats = compute_dev04_features(
        base, query_spectra, max_neutral_mass=350.0, min_neutral_mass=0.0, n_workers=args.workers
    )
    print(f"[features <=350Da] {json.dumps(feat_stats)}")
    univar = compute_univariate_diagnostics(molecules, base, base_scores, X_c, active)
    print(f"[univariate <=350Da] {json.dumps(univar, indent=2)}")

    # 3. Strict 5-fold nested OOF CLL fit on np_0_4
    s_centered, oof_delta, model, oof_info = run_oof_cll_fit(
        molecules, base, base_scores, X_c, active, l2=args.l2
    )
    print(f"[oof <=350Da] mean_w_std={oof_info['mean_weights_std']} | fold_w={oof_info['fold_weights_std']}")

    # Export pure-NumPy JSON model & verify < 1e-12 parity
    model_path = model.save_json(OUT_DIR / "subformula_graph_model.json")
    loaded = LSG.SubformulaGraphModel.load_json(model_path)
    parity_max_diff = float(np.max(np.abs(model.predict_delta(X_c, active) - loaded.predict_delta(X_c, active))))
    assert parity_max_diff < 1e-12, f"JSON parity failed: {parity_max_diff}"
    print(f"[json parity] max_abs_diff={parity_max_diff:.3e} | sha256={file_sha256(model_path)[:16]}...")

    # Save aligned 396,292-row zstd oof_scores.parquet
    oof_df = pd.DataFrame({
        "dataset": base["dataset"].astype(str),
        "molecule_id": base["molecule_id"].astype(str),
        "key": base["key"].astype(str),
        "orig_row": base["orig_row"].to_numpy(dtype=np.int64),
        "s_centered": s_centered.astype(np.float64),
        "oof_delta": oof_delta.astype(np.float64),
    })
    assert len(oof_df) == 396292, f"Expected 396292 rows, got {len(oof_df)}"
    oof_path = OUT_DIR / "oof_scores.parquet"
    pq.write_table(pa.Table.from_pandas(oof_df, preserve_index=False), oof_path, compression="zstd")

    # 4. Primary 10,000-rep paired bootstrap vs wave_d_s4_t1a_v2_t1c
    cand_mrr_df = compute_mrr_table(molecules, base, base_scores, oof_delta)
    primary_boot = paired_bootstrap_slices(base_mrr_df, cand_mrr_df, n_boot=args.boot)
    print("\n=== PRIMARY (<= 350 Da) vs wave_d_s4_t1a_v2_t1c (noref) ===")
    for sl_name, st in primary_boot["noref"].items():
        if st.get("n", 0) > 0:
            print(
                f"  {sl_name:20s} n={st['n']:4d} | base={st['base']:.4f} cand={st['cand']:.4f} "
                f"diff={st['diff']:+.5f} [{st['ci_lo']:+.5f}, {st['ci_hi']:+.5f}] (+{st['better']}/-{st['worse']})"
            )

    # 5. Mandatory 5-seed null control
    null_ctrl = run_null_control(molecules, base, base_scores, base_mrr_df, oof_delta, active, n_seeds=5)
    print(f"\n[null control] noref_mean={null_ctrl['np_cho_light_le348_noref_mean']:+.6f} (pass={null_ctrl['pass_le_0p0002']})")

    # 6. Secondary diagnostic: heavy CHO (> 350 Da) AFTER locking primary reading
    _, X_h, active_h, feat_stats_h = compute_dev04_features(
        base, query_spectra, max_neutral_mass=1200.0, min_neutral_mass=350.0, n_workers=args.workers
    )
    _, oof_delta_h, _, oof_info_h = run_oof_cll_fit(
        molecules, base, base_scores, X_h, active_h, l2=args.l2
    )
    cand_h_df = compute_mrr_table(molecules, base, base_scores, oof_delta_h)
    heavy_boot = paired_bootstrap_slices(base_mrr_df, cand_h_df, n_boot=args.boot)
    st_h = heavy_boot["noref"]["np_cho_heavy_gt348"]
    print(
        f"\n[secondary >350Da] active_rows={oof_info_h['n_active_rows']} | mean_w_std={oof_info_h['mean_weights_std']} | "
        f"np_cho_heavy_gt348 noref diff={st_h['diff']:+.5f} [{st_h['ci_lo']:+.5f}, {st_h['ci_hi']:+.5f}] (+{st_h['better']}/-{st_h['worse']})"
    )

    report = {
        "schema_version": LSG.SCHEMA_VERSION,
        "casmi_files_read": 0,
        "feature_stats_primary_le350": feat_stats,
        "univariate_diagnostics_np04_le350": univar,
        "oof_primary_le350": oof_info,
        "json_parity_max_abs_diff": parity_max_diff,
        "model_json_sha256": file_sha256(model_path),
        "oof_scores_parquet_sha256": file_sha256(oof_path),
        "primary_bootstrap_vs_t1a_v2_t1c": primary_boot,
        "null_control": null_ctrl,
        "secondary_heavy_gt350": {
            "feature_stats": feat_stats_h,
            "oof_info": oof_info_h,
            "np_cho_heavy_gt348_noref": heavy_boot["noref"]["np_cho_heavy_gt348"],
            "np_cho_heavy_gt348_nolib": heavy_boot["nolib"]["np_cho_heavy_gt348"],
            "np_cho_noref": heavy_boot["noref"]["np_cho"],
        },
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }
    (OUT_DIR / "experiment_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[done] Wrote experiment_report.json, subformula_graph_model.json, and oof_scores.parquet in {report['elapsed_sec']}s")


if __name__ == "__main__":
    main()
