"""End-to-end LCHO-02 (`exp-lcho-02-ref-double-diff`) CPU experiment runner.

Executes:
  1. Frozen `wave_d_s4_t1a_v2_t1c` `nolib` base score extraction on `dev04_cube`.
  2. Strict non-hidden (`hide_noref`), non-`e180` Top-5 `AnalogueIndex` relative retrieval
     for all shortlisted pure-CHO `<= 350.0 Da` `(dataset, molecule_id, formula_key)` groups (size >= 2).
  3. Read-only `GLACIER v2` cache lookup + one-shot CPU simulation of missing Top-25 candidate
     and relative SMILES (cached only to worktree `build/lcho_ref_shift/`).
  4. `parent_shift.py` (`#36`) double-differential `dd_*` feature extraction weighted by `s(q, P_k)^3`.
  5. Strict 5-fold nested OOF fitting on `np_0_4` (`fold in {'0'..'4'}`) for:
       - Primary: 50/50 `MonotoneLogisticDD` + `MonotoneHGBR` (`monotonic_cst = +1`) + `w_dd >= 0`
       - Inner ablations: centered `dd_*` 50/50 monotone blend; direct non-negative linear `L-BFGS-B` CLL
     plus mandatory 5-seed within-`(molecule_id, formula_key)` shuffled null control.
  6. Pure-NumPy JSON export (`lcho_ref_shift_model.json`) with `< 1e-12` parity verification,
     aligned 396,292-row zstd `oof_scores.parquet`, and 10,000-rep paired bootstrap evaluation
     vs `wave_d_s4_t1a_v2_t1c` across all required slices and modes.
"""
from __future__ import annotations

import argparse
import json
import os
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
from pipeline.isomer_rank import analogue as ANA
from pipeline.isomer_rank import lcho_ref_shift as LRS
from pipeline.isomer_rank import parent_shift as PS
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, OUT
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c

RESULTS_DIR = Path(__file__).resolve().parent
WORK_BUILD = OUT / "lcho_ref_shift"

EVAL_SLICES: tuple[str, ...] = (
    "np_cho_light_le348",
    "np_cho",
    "np_cho_heavy_gt348",
    "np_0_4",
    "enveda_0_4",
    "enveda_light_le348",
    "enveda_cho",
    "timsbench",
    "np_chno",
    "dev_pubchem_only",
    "gnps_0_4",
)


def load_cube_and_base_scores(cube_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame], np.ndarray, pd.DataFrame]:
    """Load dev04_cube and compute exact frozen `wave_d_s4_t1a_v2_t1c` base scores (`nolib` + per-mol baseline)."""
    spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    _, mols_df, base_df, channels = DC.load_cube(cube_dir, channels=J.needed_channels_for_spec(spec))

    captured_tot_nolib: dict[str, np.ndarray] = {}

    def _capture_hook(ds: str, ctx: dict[str, Any]):
        tot_b, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
        if ctx["mode"] == "nolib":
            captured_tot_nolib[str(ds)] = tot_b.copy()
        return tot_b, lib_v, cut_v

    base_per_mol, _ = J._evaluate_arrangement_on_cube(
        mols_df, base_df, channels, spec,
        tier="dev04", modes=J.LIB_MODES, hook=_capture_hook, cube_dir=cube_dir,
    )

    tot_nolib_full = np.zeros(len(base_df), dtype=np.float64)
    ds_col = base_df["dataset"].astype(str).to_numpy()
    for ds in DC.DEV_DATASETS:
        idx = np.flatnonzero(ds_col == ds)
        tot_nolib_full[idx] = captured_tot_nolib[ds]
    return mols_df, base_df, channels, tot_nolib_full, base_per_mol


def extract_dd_features(
    mols_df: pd.DataFrame,
    base_df: pd.DataFrame,
    tot_nolib: np.ndarray,
    *,
    processes: int = 4,
    force_recompute: bool = False,
) -> pd.DataFrame:
    """Extract Top-25 light-CHO `dd_*` features across all 4 dev datasets (caching to worktree `build/`)."""
    WORK_BUILD.mkdir(parents=True, exist_ok=True)
    feat_path = WORK_BUILD / "dd_features.parquet"
    if feat_path.is_file() and not force_recompute:
        print(f"[Phase A] Reusing cached dd_* features: {feat_path}")
        return pq.read_table(feat_path).to_pandas()

    t0 = time.monotonic()
    active_mask = LRS.active_light_cho_group_mask(
        base_df["molecule_id"].astype(str).to_numpy(),
        base_df["formula_key"].to_numpy(np.uint64),
        base_df["in_shortlist"].to_numpy(bool),
        max_mass_da=LRS.LIGHT_CHO_MAX_MASS_DA,
        datasets=base_df["dataset"].astype(str).to_numpy(),
    )
    print(f"[Phase A] Active light-CHO <=350 Da shortlisted rows (group size >= 2): {int(active_mask.sum()):,}")

    # Select Top-25 per (dataset, molecule_id, formula_key) by frozen nolib score
    act_idx = np.flatnonzero(active_mask)
    act_df = pd.DataFrame({
        "row_idx": act_idx,
        "dataset": base_df["dataset"].iloc[act_idx].astype(str).to_numpy(),
        "molecule_id": base_df["molecule_id"].iloc[act_idx].astype(str).to_numpy(),
        "formula_key": base_df["formula_key"].iloc[act_idx].to_numpy(np.uint64),
        "key": base_df["key"].iloc[act_idx].astype(str).to_numpy(),
        "smiles": base_df["smiles"].iloc[act_idx].astype(str).to_numpy(),
        "tot_nolib": tot_nolib[act_idx],
    })
    act_df["grp_rank"] = act_df.groupby(["dataset", "molecule_id", "formula_key"])["tot_nolib"].rank(
        ascending=False, method="first"
    )
    top25_df = act_df[act_df["grp_rank"] <= LRS.TOP_K_CANDIDATES].reset_index(drop=True)
    print(
        f"[Phase A] Top-25 rows: {len(top25_df):,} across "
        f"{top25_df[['dataset', 'molecule_id']].drop_duplicates().shape[0]} molecules"
    )

    # Build AnalogueIndex once
    ref = Reference(INPUTS / "isomer_rank" / "reference")
    ana_index = ANA.AnalogueIndex(ref, log=print)
    structures = ANA.Structures(INPUTS / "isomer_rank" / "analogue" / "structures.parquet")
    e180_keys = LRS.load_e180_key_set()
    print(f"[Phase A] Loaded e180_only_keys: {len(e180_keys):,}")

    # Retrieve Top-5 non-hidden, non-e180 relatives per (dataset, molecule_id, polarity)
    relatives_all: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = {}
    qspec_all: dict[tuple[str, str], list[dict[str, Any]]] = {}
    needed_sims: dict[tuple[str, str], str] = {}
    rel_keys_all: set[str] = set()
    ref_spec_ids_needed: set[int] = set()
    all_smis: set[str] = set()

    # Belt-and-suspenders: also collect answer keys per (dataset, molecule_id) to guarantee zero leakage
    ans_keys_by_dm: dict[tuple[str, str], set[str]] = {}
    ans_rows = base_df.loc[base_df["is_answer"].to_numpy(bool), ["dataset", "molecule_id", "key"]]
    for d, m, k in zip(ans_rows["dataset"].astype(str), ans_rows["molecule_id"].astype(str), ans_rows["key"].astype(str)):
        ans_keys_by_dm.setdefault((d, m), set()).add(k)

    for ds in DC.DEV_DATASETS:
        sub_t25 = top25_df[top25_df["dataset"] == ds]
        if len(sub_t25) == 0:
            continue
        target_mids = sorted(sub_t25["molecule_id"].unique().tolist())
        spec_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        hide_noref_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "hide_noref.parquet"

        # 1. Query spectra for AnalogueIndex
        sp_df = pq.read_table(
            spec_p, columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct"]
        ).to_pandas()
        sp_df = sp_df[sp_df["molecule_id"].astype(str).isin(set(target_mids))]
        ana_qspec = ANA.molecule_spectra(sp_df)
        # Ensure all target_mids present
        for mid in target_mids:
            ana_qspec.setdefault(mid, [])

        # 2. Query spectra for parent_shift dd_*
        ps_qspec = PS.load_query_spectra_from_parquet(spec_p, set(target_mids))
        for mid in target_mids:
            qspec_all[(ds, mid)] = ps_qspec.get(mid, [])

        # 3. Hide mask (hide_noref is a superset of hide_twins + belt-and-suspenders answer keys)
        hidden_spec, h_info = ANA.read_hide(hide_noref_p, ref, molecules=target_mids)
        hidden_keys = {mid: ans_keys_by_dm.get((ds, mid), set()) for mid in target_mids}

        rels_ds = LRS.retrieve_top_relatives(
            ana_index,
            ana_qspec,
            hidden_spectra_by_mol=hidden_spec,
            hidden_keys_by_mol=hidden_keys,
            e180_keys=e180_keys,
            top_k=LRS.TOP_K_RELATIVES,
            min_modcos=LRS.MIN_REL_MODCOS,
            max_shift_da=LRS.MAX_REL_SHIFT_DA,
            processes=processes,
        )
        n_with_rel = 0
        for mid, pol_dict in rels_ds.items():
            relatives_all[(ds, mid)] = pol_dict
            if pol_dict["pos"] or pol_dict["neg"]:
                n_with_rel += 1
            for pol_name, rlist in pol_dict.items():
                for r in rlist:
                    rel_keys_all.add(str(r["key"]))
                    ref_spec_ids_needed.add(int(r["spectrum"]))
        print(
            f"  [relatives] {ds}: {len(target_mids)} mols, {n_with_rel} with >=1 relative "
            f"(hide_noref hid {h_info['spectra_hidden']:,} specs)"
        )

    # Resolve relative SMILES
    sorted_rel_keys = sorted(rel_keys_all)
    rel_smiles_list = structures.smiles_of(sorted_rel_keys)
    rel_smiles_map = {k: str(s) for k, s in zip(sorted_rel_keys, rel_smiles_list) if s}
    all_smis.update(rel_smiles_map.values())

    # Collect needed (key, pol) GLACIER v2 simulations
    for (ds, mid), pol_dict in relatives_all.items():
        q_list = qspec_all.get((ds, mid), ())
        q_pols = {str(qs["polarity"]) for qs in q_list}
        for pol_name in ("pos", "neg"):
            if pol_name not in q_pols or not pol_dict.get(pol_name):
                continue
            for r in pol_dict[pol_name]:
                pk = str(r["key"])
                psmi = rel_smiles_map.get(pk, "")
                if psmi:
                    needed_sims[(pk, pol_name)] = psmi

    for r in top25_df.itertuples(index=False):
        pol_dict = relatives_all.get((r.dataset, r.molecule_id))
        if not pol_dict:
            continue
        q_pols = {str(qs["polarity"]) for qs in qspec_all.get((r.dataset, r.molecule_id), ())}
        for pol_name in ("pos", "neg"):
            if pol_name in q_pols and pol_dict.get(pol_name):
                if r.smiles:
                    needed_sims[(r.key, pol_name)] = r.smiles
                    all_smis.add(r.smiles)

    print(f"[Phase A] Total unique (key, pol) GLACIER v2 sims needed: {len(needed_sims):,}")
    sim_cache_p = WORK_BUILD / "glacier_v2_cache.parquet"
    sims = LRS.load_and_simulate_glacier_v2(
        needed_sims,
        worktree_cache_path=sim_cache_p,
        batch_size=64,
        processes=processes,
        device="cpu",
        log=print,
    )

    # Pre-prep reference spectra for all retrieved relatives
    ref_spec_lookup: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
    for sidx in sorted(ref_spec_ids_needed):
        st_p = int(ref.spectrum_peak_starts[sidx])
        en_p = int(ref.spectrum_peak_starts[sidx + 1])
        pmz = float(ref.spectrum_precursor_mz[sidx])
        mz_p, w_p = PS.prep_spectrum(ref.peak_mz[st_p:en_p], ref.peak_intensity[st_p:en_p], precursor_mz=pmz)
        ref_spec_lookup[sidx] = (mz_p, w_p, pmz)

    # Exact masses for candidates & relatives
    mass_by_smi = PS.exact_mass_map(sorted(all_smis))
    rel_mass_lookup = {k: mass_by_smi[s] for k, s in rel_smiles_map.items() if s in mass_by_smi}

    # Compute 5 dd_* features for every Top-25 row
    dd_mat = np.zeros((len(top25_df), len(LRS.DD_FEATURE_NAMES)), dtype=np.float64)
    n_pairs_arr = np.zeros(len(top25_df), dtype=np.int32)
    for i, r in enumerate(top25_df.itertuples(index=False)):
        q_list = qspec_all.get((r.dataset, r.molecule_id), ())
        pol_dict = relatives_all.get((r.dataset, r.molecule_id), {"pos": [], "neg": []})
        if not q_list or (not pol_dict["pos"] and not pol_dict["neg"]):
            continue
        vec, npairs = LRS.compute_candidate_dd_features(
            r.key,
            mass_by_smi.get(r.smiles),
            q_list,
            pol_dict,
            ref_spec_lookup,
            sims,
            rel_mass_lookup,
        )
        dd_mat[i] = vec
        n_pairs_arr[i] = npairs

    out_df = top25_df[["row_idx", "dataset", "molecule_id", "formula_key", "key", "grp_rank"]].copy()
    out_df["n_valid_pairs"] = n_pairs_arr
    for j, col in enumerate(LRS.DD_FEATURE_NAMES):
        out_df[col] = dd_mat[:, j]

    pq.write_table(pa.Table.from_pandas(out_df, preserve_index=False), feat_path, compression="zstd")
    n_nz = int((n_pairs_arr > 0).sum())
    print(f"[Phase A] Done in {time.monotonic() - t0:.1f}s: {n_nz:,}/{len(out_df):,} Top-25 rows with >=1 valid relative pair")
    return out_df


def _build_group_ids(df: pd.DataFrame) -> np.ndarray:
    gkeys = list(zip(df["dataset"].astype(str), df["molecule_id"].astype(str), df["formula_key"].to_numpy(np.uint64)))
    uniq = {k: i for i, k in enumerate(dict.fromkeys(gkeys))}
    return np.array([uniq[k] for k in gkeys], dtype=np.int64)


def run_oof_and_eval(
    mols_df: pd.DataFrame,
    base_df: pd.DataFrame,
    channels: dict[str, pd.DataFrame],
    tot_nolib: np.ndarray,
    base_per_mol: pd.DataFrame,
    feat_df: pd.DataFrame,
    cube_dir: Path,
) -> dict[str, Any]:
    """Fit strict 5-fold nested OOF on np_0_4, run null control, export pure-NumPy JSON, and evaluate."""
    n_total = len(base_df)
    active_mask = LRS.active_light_cho_group_mask(
        base_df["molecule_id"].astype(str).to_numpy(),
        base_df["formula_key"].to_numpy(np.uint64),
        base_df["in_shortlist"].to_numpy(bool),
        max_mass_da=LRS.LIGHT_CHO_MAX_MASS_DA,
        datasets=base_df["dataset"].astype(str).to_numpy(),
    )

    # Map feat_df onto full 396,292-row arrays
    X_full = np.zeros((n_total, len(LRS.DD_FEATURE_NAMES)), dtype=np.float64)
    has_dd_full = np.zeros(n_total, dtype=bool)
    ridx = feat_df["row_idx"].to_numpy(np.int64)
    for j, col in enumerate(LRS.DD_FEATURE_NAMES):
        X_full[ridx, j] = feat_df[col].to_numpy(np.float64)
    has_dd_full[ridx] = feat_df["n_valid_pairs"].to_numpy(np.int32) > 0

    # Also build within-group centered dd_* matrix (strictly monotone +1 in candidate dd_*)
    ds_arr = base_df["dataset"].astype(str).to_numpy()
    mid_arr = base_df["molecule_id"].astype(str).to_numpy()
    fk_arr = base_df["formula_key"].to_numpy(np.uint64)
    is_ans_arr = base_df["is_answer"].to_numpy(bool)
    X_cent_full = np.zeros_like(X_full)
    for j in range(X_full.shape[1]):
        X_cent_full[:, j] = LRS.center_within_formula_groups(
            X_full[:, j], mid_arr, fk_arr, active_mask, scored_mask=has_dd_full, datasets=ds_arr
        )

    # Map molecule fold & dataset onto candidate rows
    mol_fold_map = dict(zip(
        zip(mols_df["dataset"].astype(str), mols_df["molecule_id"].astype(str)),
        mols_df["fold"].astype(str),
    ))
    row_fold = np.array([mol_fold_map.get((d, m), "external_check") for d, m in zip(ds_arr, mid_arr)], dtype=object)
    is_np_row = np.isin(ds_arr, DC.NP_DATASETS)
    dev_folds = ("0", "1", "2", "3", "4")
    is_np04_row = is_np_row & np.isin(row_fold, dev_folds)
    gids_full = _build_group_ids(base_df)

    # Diagnostic: standalone pairwise separation & collinearity with GLACIER v2 on np_0_4 active Top-25
    from scipy.stats import spearmanr
    g2_hyb = channels["glacier_v2"]["g2_hybrid"].to_numpy(np.float64) if "glacier_v2" in channels and "g2_hybrid" in channels["glacier_v2"].columns else np.full(n_total, np.nan)
    print("\n[Diagnostic] Raw dd_* feature means & Spearman r vs glacier_v2 (np_0_4 active Top-25 with >=1 relative):")
    diag_mask = is_np04_row & active_mask & has_dd_full
    feat_diag: dict[str, dict[str, float]] = {}
    for j, col in enumerate(LRS.DD_FEATURE_NAMES):
        va = X_full[diag_mask & is_ans_arr, j]
        vd = X_full[diag_mask & (~is_ans_arr), j]
        vc_a = X_cent_full[diag_mask & is_ans_arr, j]
        fin = diag_mask & np.isfinite(g2_hyb)
        r_g2 = float(spearmanr(X_full[fin, j], g2_hyb[fin]).statistic) if int(fin.sum()) > 10 else 0.0
        r_tot = float(spearmanr(X_full[diag_mask, j], tot_nolib[diag_mask]).statistic) if int(diag_mask.sum()) > 10 else 0.0
        feat_diag[col] = {
            "ans_mean": round(float(np.mean(va)) if len(va) else 0.0, 5),
            "decoy_mean": round(float(np.mean(vd)) if len(vd) else 0.0, 5),
            "ans_centered_mean": round(float(np.mean(vc_a)) if len(vc_a) else 0.0, 5),
            "spearman_r_glacier_v2": round(r_g2, 4),
            "spearman_r_tot_nolib": round(r_tot, 4),
        }
        print(
            f"  {col:22s}: ans={feat_diag[col]['ans_mean']:+.5f}, "
            f"decoy={feat_diag[col]['decoy_mean']:+.5f}, "
            f"ans_cent={feat_diag[col]['ans_centered_mean']:+.5f}, "
            f"r_g2={r_g2:+.4f}, r_tot={r_tot:+.4f}"
        )

    # Helper to run 5-fold nested OOF for a given feature matrix & model variant
    def _fit_oof_variant(name: str, X_mat: np.ndarray, *, mode: str = "blend50") -> dict[str, Any]:
        s_raw_oof = np.zeros(n_total, dtype=np.float64)
        s_cent_oof = np.zeros(n_total, dtype=np.float64)
        delta_oof = np.zeros(n_total, dtype=np.float64)
        fold_ws: dict[str, float] = {}
        fold_lin_ws: dict[str, list[float]] = {}

        # Fit full np_0_4 model for non-np_0_4 (gnps_0_4) rows so gnps is also strictly out-of-sample
        train_all_mask = is_np04_row & active_mask & has_dd_full
        if mode == "blend50":
            full_model = LRS.LchoRefShiftModel(
                feature_names=LRS.DD_FEATURE_NAMES,
                logit_l2=5.0,
                hgbr_max_iter=120,
                hgbr_lr=0.05,
                hgbr_max_depth=3,
                hgbr_max_leaf_nodes=10,
                hgbr_min_samples_leaf=40,
                hgbr_l2=10.0,
                blend_logit_weight=0.5,
                random_state=42,
            ).fit(X_mat[train_all_mask], is_ans_arr[train_all_mask].astype(np.float64))
            s_full_raw = np.zeros(n_total, dtype=np.float64)
            s_full_raw[active_mask & has_dd_full] = full_model.predict_score(X_mat[active_mask & has_dd_full])
            s_full_cent = LRS.center_within_formula_groups(
                s_full_raw, mid_arr, fk_arr, active_mask, scored_mask=has_dd_full, datasets=ds_arr
            )
            w_full, _ = LRS.fit_nonneg_additive_scale_cll(
                tot_nolib[train_all_mask], s_full_cent[train_all_mask],
                is_ans_arr[train_all_mask], gids_full[train_all_mask],
            )
            full_model.w_dd = w_full
            # Assign to non-np_0_4 rows (e.g. gnps_0_4)
            other_mask = (~is_np04_row) & active_mask & has_dd_full
            s_raw_oof[other_mask] = s_full_raw[other_mask]
            s_cent_oof[other_mask] = s_full_cent[other_mask]
            delta_oof[other_mask] = w_full * s_full_cent[other_mask]
        else:
            w_lin_full = LRS.fit_nonneg_linear_cll(
                tot_nolib[train_all_mask], X_mat[train_all_mask],
                is_ans_arr[train_all_mask], gids_full[train_all_mask], l2=1.0,
            )
            s_full_raw = np.zeros(n_total, dtype=np.float64)
            s_full_raw[active_mask & has_dd_full] = X_mat[active_mask & has_dd_full] @ w_lin_full
            s_full_cent = LRS.center_within_formula_groups(
                s_full_raw, mid_arr, fk_arr, active_mask, scored_mask=has_dd_full, datasets=ds_arr
            )
            full_model = None
            w_full = 1.0 if float(np.sum(w_lin_full)) > 0 else 0.0
            other_mask = (~is_np04_row) & active_mask & has_dd_full
            s_raw_oof[other_mask] = s_full_raw[other_mask]
            s_cent_oof[other_mask] = s_full_cent[other_mask]
            delta_oof[other_mask] = s_full_cent[other_mask]

        # 5-fold nested OOF on np_0_4
        for f in dev_folds:
            tr_mask = is_np04_row & (row_fold != f) & active_mask & has_dd_full
            va_mask = is_np04_row & (row_fold == f) & active_mask & has_dd_full
            if not np.any(tr_mask) or not np.any(va_mask):
                fold_ws[f] = 0.0
                continue
            if mode == "blend50":
                m_f = LRS.LchoRefShiftModel(
                    feature_names=LRS.DD_FEATURE_NAMES,
                    logit_l2=5.0,
                    hgbr_max_iter=120,
                    hgbr_lr=0.05,
                    hgbr_max_depth=3,
                    hgbr_max_leaf_nodes=10,
                    hgbr_min_samples_leaf=40,
                    hgbr_l2=10.0,
                    blend_logit_weight=0.5,
                    random_state=42,
                ).fit(X_mat[tr_mask], is_ans_arr[tr_mask].astype(np.float64))
                # Inner OOF scale fit (nested 4-fold inside tr_mask to avoid in-sample HGBR over-scaling)
                inner_folds = [ff for ff in dev_folds if ff != f]
                s_tr_inner = np.zeros(n_total, dtype=np.float64)
                for inf in inner_folds:
                    itr = is_np04_row & (row_fold != f) & (row_fold != inf) & active_mask & has_dd_full
                    iva = is_np04_row & (row_fold == inf) & active_mask & has_dd_full
                    if not np.any(itr) or not np.any(iva):
                        continue
                    im = LRS.LchoRefShiftModel(
                        feature_names=LRS.DD_FEATURE_NAMES,
                        logit_l2=5.0,
                        hgbr_max_iter=120,
                        hgbr_lr=0.05,
                        hgbr_max_depth=3,
                        hgbr_max_leaf_nodes=10,
                        hgbr_min_samples_leaf=40,
                        hgbr_l2=10.0,
                        blend_logit_weight=0.5,
                        random_state=42,
                    ).fit(X_mat[itr], is_ans_arr[itr].astype(np.float64))
                    s_tr_inner[iva] = im.predict_score(X_mat[iva])
                s_tr_cent = LRS.center_within_formula_groups(
                    s_tr_inner, mid_arr, fk_arr, active_mask, scored_mask=has_dd_full, datasets=ds_arr
                )
                w_f, _ = LRS.fit_nonneg_additive_scale_cll(
                    tot_nolib[tr_mask], s_tr_cent[tr_mask],
                    is_ans_arr[tr_mask], gids_full[tr_mask],
                )
                fold_ws[f] = round(float(w_f), 6)
                s_va_raw = np.zeros(n_total, dtype=np.float64)
                s_va_raw[va_mask] = m_f.predict_score(X_mat[va_mask])
                s_va_cent = LRS.center_within_formula_groups(
                    s_va_raw, mid_arr, fk_arr, active_mask, scored_mask=has_dd_full, datasets=ds_arr
                )
                s_raw_oof[va_mask] = s_va_raw[va_mask]
                s_cent_oof[va_mask] = s_va_cent[va_mask]
                delta_oof[va_mask] = w_f * s_va_cent[va_mask]
            else:
                w_lin = LRS.fit_nonneg_linear_cll(
                    tot_nolib[tr_mask], X_mat[tr_mask],
                    is_ans_arr[tr_mask], gids_full[tr_mask], l2=1.0,
                )
                fold_lin_ws[f] = [round(float(x), 6) for x in w_lin]
                fold_ws[f] = round(float(np.sum(w_lin)), 6)
                s_va_raw = np.zeros(n_total, dtype=np.float64)
                s_va_raw[va_mask] = X_mat[va_mask] @ w_lin
                s_va_cent = LRS.center_within_formula_groups(
                    s_va_raw, mid_arr, fk_arr, active_mask, scored_mask=has_dd_full, datasets=ds_arr
                )
                s_raw_oof[va_mask] = s_va_raw[va_mask]
                s_cent_oof[va_mask] = s_va_cent[va_mask]
                delta_oof[va_mask] = s_va_cent[va_mask]

        return {
            "name": name,
            "s_raw_oof": s_raw_oof,
            "s_cent_oof": s_cent_oof,
            "delta_oof": delta_oof,
            "fold_ws": fold_ws,
            "fold_lin_ws": fold_lin_ws,
            "full_model": full_model,
            "w_full": round(float(w_full), 6),
        }

    print("\n[Phase B] Fitting 5-fold nested OOF variants on np_0_4...")
    v_primary = _fit_oof_variant("blend50_raw_dd", X_full, mode="blend50")
    v_cent = _fit_oof_variant("blend50_centered_dd", X_cent_full, mode="blend50")
    v_lin = _fit_oof_variant("linear_cll_dd", X_full, mode="linear_cll")

    for v in (v_primary, v_cent, v_lin):
        print(f"  {v['name']:22s}: fold_ws={v['fold_ws']}, w_full={v['w_full']}")
        if v["fold_lin_ws"]:
            print(f"    fold_lin_ws={v['fold_lin_ws']}")

    # Evaluate incremental paired bootstrap vs wave_d_s4_t1a_v2_t1c
    spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    slice_masks = J.build_slice_masks(mols_df, tier="dev04")

    def _eval_delta(delta_vec: np.ndarray, *, n_boot: int = 10000) -> dict[str, Any]:
        by_ds_d = {}
        for ds in DC.DEV_DATASETS:
            idx = np.flatnonzero(ds_arr == ds)
            by_ds_d[ds] = delta_vec[idx]

        def _hook(ds: str, ctx: dict[str, Any]):
            tot_b, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
            return tot_b + by_ds_d[str(ds)], lib_v, cut_v

        var_pm, _ = J._evaluate_arrangement_on_cube(
            mols_df, base_df, channels, spec,
            tier="dev04", modes=J.LIB_MODES, hook=_hook, cube_dir=cube_dir,
        )
        out_m: dict[str, dict[str, Any]] = {}
        for mode in J.LIB_MODES:
            out_m[mode] = {}
            ra = np.nan_to_num(base_per_mol[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
            rb = np.nan_to_num(var_pm[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
            pa_ = base_per_mol[f"place_{mode}"].to_numpy(np.float64)
            pb_ = var_pm[f"place_{mode}"].to_numpy(np.float64)
            for sname in EVAL_SLICES:
                m = slice_masks[sname]
                out_m[mode][sname] = J.paired_boot(ra[m], rb[m], pa_[m], pb_[m], n_boot=n_boot)
        return out_m

    print("\n[Phase C] Evaluating OOF variants vs wave_d_s4_t1a_v2_t1c (10,000-rep paired bootstrap)...")
    evals: dict[str, Any] = {}
    for v in (v_primary, v_cent, v_lin):
        ev = _eval_delta(v["delta_oof"], n_boot=10000)
        evals[v["name"]] = ev
        r_lc = ev["noref"]["np_cho_light_le348"]
        r_cho = ev["noref"]["np_cho"]
        r_np = ev["noref"]["np_0_4"]
        r_env = ev["noref"]["enveda_0_4"]
        r_elc = ev["noref"]["enveda_light_le348"]
        r_chno = ev["noref"]["np_chno"]
        r_tw = ev["twins"]["np_0_4"]
        print(
            f"  {v['name']:22s} | noref np_cho_light={r_lc['diff']:+.4f} {r_lc['ci95']} (+{r_lc['better']}/-{r_lc['worse']}) | "
            f"np_cho={r_cho['diff']:+.4f} {r_cho['ci95']} | np_0_4={r_np['diff']:+.4f} | "
            f"enveda={r_env['diff']:+.4f} (light={r_elc['diff']:+.4f}) | np_chno={r_chno['diff']:+.4f} | twins={r_tw['diff']:+.4f}"
        )

    # Pick best OOF variant (preferring primary blend50_centered_dd / blend50_raw_dd per np_cho_light_le348 noref)
    # Primary spec is 50/50 MonotoneLogistic + MonotoneHGBR; choose between raw vs centered dd_* by np_cho_light_le348 noref
    best_v = v_cent if (
        evals["blend50_centered_dd"]["noref"]["np_cho_light_le348"]["diff"]
        > evals["blend50_raw_dd"]["noref"]["np_cho_light_le348"]["diff"]
    ) else v_primary
    if (
        evals["linear_cll_dd"]["noref"]["np_cho_light_le348"]["diff"]
        > evals[best_v["name"]]["noref"]["np_cho_light_le348"]["diff"] + 0.0005
    ):
        print(f"  [note] linear_cll_dd beat blend50 on np_cho_light_le348; recording both, exporting primary blend50 JSON.")

    # Fixed-weight sensitivity ablation on best_v's s_cent_oof (especially important if OOF picks w=0)
    print(f"\n[Phase C] Fixed-weight sensitivity ablation on {best_v['name']} s_centered:")
    sens: dict[str, Any] = {}
    for w_fix in (0.1, 0.25, 0.5, 1.0, 2.0):
        ev_w = _eval_delta(w_fix * best_v["s_cent_oof"], n_boot=2000)
        sens[f"w={w_fix}"] = {
            mode: {
                sl: ev_w[mode][sl]
                for sl in ("np_cho_light_le348", "np_cho", "np_0_4", "enveda_0_4", "enveda_light_le348", "timsbench", "np_chno")
            }
            for mode in ("noref", "twins", "nolib")
        }
        r_lc = ev_w["noref"]["np_cho_light_le348"]
        r_env = ev_w["noref"]["enveda_0_4"]
        r_np = ev_w["noref"]["np_0_4"]
        print(
            f"  w={w_fix:<4.2f} | noref np_cho_light={r_lc['diff']:+.4f} {r_lc['ci95']} (+{r_lc['better']}/-{r_lc['worse']}) | "
            f"np_0_4={r_np['diff']:+.4f} | enveda={r_env['diff']:+.4f}"
        )

    # Mandatory 5-seed within-(molecule_id, formula_key) shuffled null control
    print("\n[Phase C] Running 5-seed within-(molecule_id, formula_key) shuffled null control...")
    null_w = max(float(best_v["w_full"]), 0.5) if float(np.max(np.abs(best_v["delta_oof"]))) < 1e-12 else 1.0
    base_null_vec = best_v["delta_oof"] if float(np.max(np.abs(best_v["delta_oof"]))) >= 1e-12 else (0.5 * best_v["s_cent_oof"])
    # Precompute active scored groups
    eff_mask = active_mask & has_dd_full
    grp_indices: list[np.ndarray] = []
    grp_map: dict[tuple[str, str, int], list[int]] = {}
    for idx in np.flatnonzero(eff_mask):
        grp_map.setdefault((ds_arr[idx], mid_arr[idx], int(fk_arr[idx])), []).append(int(idx))
    for idxs in grp_map.values():
        if len(idxs) >= 2:
            grp_indices.append(np.asarray(idxs, dtype=np.int64))

    null_diffs_lc = []
    null_diffs_np = []
    for seed in range(5):
        rng = np.random.default_rng(20261204 + seed)
        shuf = np.zeros(n_total, dtype=np.float64)
        for idxs in grp_indices:
            shuf[idxs] = rng.permutation(base_null_vec[idxs])
        ev_n = _eval_delta(shuf, n_boot=0)
        null_diffs_lc.append(ev_n["noref"]["np_cho_light_le348"]["diff"])
        null_diffs_np.append(ev_n["noref"]["np_0_4"]["diff"])
    mean_null_lc = float(np.mean(null_diffs_lc))
    mean_null_np = float(np.mean(null_diffs_np))
    print(f"  Null control (5 seeds): np_cho_light_le348 mean={mean_null_lc:+.5f} {null_diffs_lc}, np_0_4 mean={mean_null_np:+.5f}")

    # Export pure-NumPy JSON for full blend50 model and verify < 1e-12 parity
    model_json_path = RESULTS_DIR / "lcho_ref_shift_model.json"
    full_m: LRS.LchoRefShiftModel = best_v["full_model"]
    model_sha = full_m.save_json(model_json_path)
    loaded_m = LRS.LchoRefShiftModel.load_json(model_json_path)
    X_check = (X_cent_full if best_v["name"] == "blend50_centered_dd" else X_full)[active_mask & has_dd_full]
    p_sk = full_m.predict_score(X_check)
    p_np = loaded_m.predict_score(X_check)
    max_abs_diff = float(np.max(np.abs(p_sk - p_np))) if len(X_check) else 0.0
    print(f"\n[Export] Pure-NumPy JSON saved -> {model_json_path} (sha256={model_sha[:12]}..., max_abs_diff={max_abs_diff:.3e})")
    if max_abs_diff >= 1e-12:
        raise RuntimeError(f"Pure-NumPy JSON parity failure: max_abs_diff={max_abs_diff}")

    # Write aligned 396,292-row zstd oof_scores.parquet
    oof_path = RESULTS_DIR / "oof_scores.parquet"
    oof_df = pd.DataFrame({
        "dataset": base_df["dataset"].astype(str),
        "molecule_id": base_df["molecule_id"].astype(str),
        "key": base_df["key"].astype(str),
        "orig_row": base_df["orig_row"].to_numpy(np.int64),
        "s_centered": best_v["s_cent_oof"].astype(np.float64),
        "oof_delta": best_v["delta_oof"].astype(np.float64),
    })
    pq.write_table(pa.Table.from_pandas(oof_df, preserve_index=False), oof_path, compression="zstd")
    print(f"[Export] Aligned OOF scores saved -> {oof_path} ({len(oof_df):,} rows)")

    report = {
        "selected_variant": best_v["name"],
        "n_active_light_cho_rows": int(active_mask.sum()),
        "n_top25_rows": int(len(feat_df)),
        "n_top25_with_relatives": int((feat_df["n_valid_pairs"] > 0).sum()),
        "feature_diagnostics_np04": feat_diag,
        "variants": {
            v["name"]: {
                "fold_ws": v["fold_ws"],
                "fold_lin_ws": v["fold_lin_ws"],
                "w_full": v["w_full"],
                "eval_vs_t1a_v2_t1c": evals[v["name"]],
            }
            for v in (v_primary, v_cent, v_lin)
        },
        "sensitivity_ablation": sens,
        "null_control": {
            "seeds": 5,
            "np_cho_light_le348_diffs": null_diffs_lc,
            "np_cho_light_le348_mean": round(mean_null_lc, 6),
            "np_0_4_diffs": null_diffs_np,
            "np_0_4_mean": round(mean_null_np, 6),
            "passed": bool(mean_null_lc <= 0.0002 and mean_null_np <= 0.0002),
        },
        "model_json": {
            "path": str(model_json_path.relative_to(ROOT)),
            "sha256": model_sha,
            "max_abs_diff": max_abs_diff,
            "logistic_weights": {
                f: round(float(w), 6) for f, w in zip(LRS.DD_FEATURE_NAMES, full_m.logit_.w_)
            },
        },
    }
    (RESULTS_DIR / "lcho_02_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--force-recompute", action="store_true")
    args = ap.parse_args()

    cube_dir = DC.resolve_cube_dir()
    print(f"Running LCHO-02 on dev04_cube={cube_dir} (processes={args.processes})")
    mols_df, base_df, channels, tot_nolib, base_per_mol = load_cube_and_base_scores(cube_dir)
    feat_df = extract_dd_features(
        mols_df, base_df, tot_nolib, processes=args.processes, force_recompute=args.force_recompute
    )
    run_oof_and_eval(mols_df, base_df, channels, tot_nolib, base_per_mol, feat_df, cube_dir)


if __name__ == "__main__":
    main()
