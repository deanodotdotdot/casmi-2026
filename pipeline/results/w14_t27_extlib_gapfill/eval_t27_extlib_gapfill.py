"""Wave 14 Task T27 (v2): Unconfounded Gap-Fill Simulation (Exp A) & Extra-Spectra Twins Eval (Exp B).

Evaluates the full clean pool-matched GNPS Multiplex Synthesis Library overlay (including keys present in
`combined.parquet`, strictly excluding `final_slice_t1.txt`, NIST, `MSBNK-Metabolon-*`, and empty/ND records)
incrementally on top of `wave_d_s4_t1a_v2_t1c + metasci + w13c1_t07` (0 CU, 0 CASMI reads):

  - **Experiment A (Honest Gap-Fill Simulation — `noref` on `combined+metasci`, Multiplex UNMASKED):**
    `combined.parquet + metasci` masks each query molecule's ground-truth answer key (`hide_noref`),
    simulating a molecule missing from `combined.parquet`, while GNPS Multiplex's independent synthetic
    Orbitrap spectra are kept UNMASKED (after verifying 0 USI/SPECTRUMID/observation_key overlap with
    `dev04` query spectra). Measures true Rank-1 rescue TP, FP, precision, and paired MRR@25 deltas.
  - **Experiment B (Extra Reference Spectra — `twins` mode):**
    Adds Multiplex alongside `combined.parquet + metasci` in `twins` mode on `dev04` folds 0-4.
  - **Optional `boardsim_ac --split dev_2_3`** (when `--run-boardsim` is set): evaluates the exact
    gap-fill simulation on `Class 2A/2B` (masked in `combined.parquet`, unmasked in Multiplex) + `Class 1`
    extra spectra + `Class 3A/3B` false-promotion check.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from clean.extlib_gapfill import (
    apply_extlib_promotion_policy,
    compute_shortlist_zscores,
)
from pipeline.evaluation import boardsim_ac as BSA
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import library_match as LM
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, OUT
from pipeline.results.track1_w9d_analogue_prior.common import (
    Dev04T1Av2T1CHarness,
    format_diff,
    summarize_against_base,
)
from pipeline.subformula_ranker import scorer as SR_SCORER

RESULTS_DIR = Path(__file__).resolve().parent
EXTLIB_PARQUET = OUT / "w14_t27_extlib_gapfill" / "extlib_gapfill_clean.parquet"
METASCI_PARQUET = INPUTS / "track1_w9g_metasci_timstof" / "metasci_clean.parquet"
W13C1_T07_PATH = INPUTS / "w14_t07_w13c1_bugfixes" / "w13c1_v2_dev04_scores_t07.parquet"
FLARE_V2_PATH = INPUTS / "dev04_cube" / "channels" / "flare_v1_v2.parquet"
PROFILE_PATH = ROOT / "pipeline" / "profiles" / "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1.json"

HIGH_GATE_CUTOFFS: tuple[float, ...] = (0.80, 0.82, 0.85, 0.90)
NEURAL_TAUS: tuple[float, ...] = (0.5, 1.0, 1.5)
NEURAL_LIB_CUTOFF = 0.75

DEFAULT_WEIGHTS: dict[str, float] = {
    "Class1_twins": 0.2000,
    "Class2A_coconut": 0.2200,
    "Class2B_unannot": 0.2000,
    "Class3A_1hop": 0.2300,
    "Class3B_cluster": 0.1500,
}
M6_JOINT_WEIGHTS: dict[str, float] = {
    "Class1_twins": 0.3398,
    "Class2A_coconut": 0.1807,
    "Class2B_unannot": 0.1147,
    "Class3A_1hop": 0.2208,
    "Class3B_cluster": 0.1440,
}


def build_inmemory_reference_from_table(t: pa.Table, label: str = "overlay") -> Reference:
    """Build a pure in-memory `Reference` from a `clean.schema.SCHEMA` Arrow table (zero disk I/O)."""
    import pyarrow.compute as pc

    n = int(t.num_rows)
    order = pc.sort_indices(
        t.select(["molecule_key", "adduct", "observation_key"]),
        sort_keys=[("molecule_key", "ascending"), ("adduct", "ascending"), ("observation_key", "ascending")],
    )
    t = t.take(order)
    key = np.array(t.column("molecule_key").to_pylist(), dtype="S14")
    adduct_strings = t.column("adduct").to_pylist()
    adducts = sorted(set(adduct_strings))
    code = {a: i for i, a in enumerate(adducts)}
    spectrum_adduct = np.array([code[a] for a in adduct_strings], dtype=np.int16)
    keys, spectrum_key = np.unique(key, return_inverse=True)
    spectrum_key = spectrum_key.astype(np.int32).ravel()
    gcode = spectrum_key.astype(np.int64) * len(adducts) + spectrum_adduct
    first = np.r_[True, gcode[1:] != gcode[:-1]]
    group_codes = gcode[first]
    group_starts = np.r_[np.flatnonzero(first), n].astype(np.int64)

    mz_col = t.column("ms2_mzs").combine_chunks()
    it_col = t.column("ms2_normalized_intensities").combine_chunks()
    starts = mz_col.offsets.to_numpy().astype(np.int64)
    starts = starts - starts[0]
    peak_mz = np.ascontiguousarray(mz_col.flatten().to_numpy(zero_copy_only=False), np.float64)
    peak_it = np.ascontiguousarray(it_col.flatten().to_numpy(zero_copy_only=False), np.float64)

    ref = Reference.__new__(Reference)
    ref.path = Path(label)
    ref.adducts = adducts
    ref.adduct_code = code
    ref.keys = keys
    ref.group_codes = group_codes
    ref.group_starts = group_starts
    ref.spectrum_key = spectrum_key
    ref.spectrum_adduct = spectrum_adduct
    ref.spectrum_observation_key = np.array(t.column("observation_key").to_pylist(), dtype="S20")
    ref.spectrum_precursor_mz = t.column("precursor_mz").to_numpy().astype(np.float64)
    ref.spectrum_peak_starts = starts
    ref.peak_mz = peak_mz
    ref.peak_intensity = peak_it
    ref.n = n
    ref._key_array = pa.array(keys.astype("U14"), pa.string())
    ref._observation_order = None
    ref.extra_parquet_info = None
    ref.record = {"version": "1", "counts": {"spectra": n, "keys": int(len(keys))}, "adducts": adducts}
    ref.seconds_to_open = 0.0
    return ref


def verify_zero_spectral_overlap(
    ext_tbl: pa.Table,
    harness: Dev04T1Av2T1CHarness,
    overlay_ref: Reference,
) -> dict[str, Any]:
    """Verify zero metadata duplication AND zero peak-content duplication (`exact_peak_matches == 0`,
    `pairs_ge_0995 == 0`) between Multiplex overlay spectra and `dev04` answer query spectra of the same key."""
    from pipeline.isomer_rank.cosine import pair_cosines

    ext_obs = set(ext_tbl.column("observation_key").to_pylist())
    ext_src = set(ext_tbl.column("source_id").to_pylist())
    per_ds: dict[str, Any] = {}
    tot_pairs = 0
    tot_exact = 0
    tot_ge995 = 0
    global_max_cos = 0.0

    # Map overlay key_idx -> slice of spectrum indices in overlay_ref (across all adducts)
    key_starts = np.searchsorted(overlay_ref.spectrum_key, np.arange(len(overlay_ref.keys)), side="left")
    key_ends = np.searchsorted(overlay_ref.spectrum_key, np.arange(len(overlay_ref.keys)), side="right")

    for ds in DC.DEV_DATASETS:
        assert "casmi" not in ds.lower()
        sp_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        pf = pq.ParquetFile(sp_path)
        cols = [c for c in ("observation_key", "source_id", "spectrum_id") if c in pf.schema.names]
        t = pq.read_table(sp_path, columns=cols)
        obs_ov = len(ext_obs & set(t.column("observation_key").to_pylist())) if "observation_key" in cols else 0
        src_ov = len(ext_src & set(t.column("source_id").to_pylist())) if "source_id" in cols else 0
        sid_ov = len(ext_src & set(t.column("spectrum_id").to_pylist())) if "spectrum_id" in cols else 0
        assert obs_ov == 0 and src_ov == 0 and sid_ov == 0, f"ID overlap on {ds}"

        # Peak-content cosine check across every (dev04 answer query spectrum, same-key overlay spectrum) pair
        d_tw = harness.cache[(ds, "twins")]
        sp = d_tw["sp"]
        sub = d_tw["sub"]
        is_ans = d_tw["is_ans"]
        mol_arr = d_tw["mol_arr"]
        keys = sub["key"].astype(str).to_numpy()

        ans_rows = np.flatnonzero(is_ans)
        ans_kidx = overlay_ref.key_index(keys[ans_rows].tolist())
        smol = sp["mol"]
        # Build mol -> list of query spectrum indices
        mol_to_q: dict[int, list[int]] = {}
        for qi, mi in enumerate(smol.tolist()):
            mol_to_q.setdefault(mi, []).append(qi)

        q_idx_list: list[int] = []
        r_idx_list: list[int] = []
        seen_pairs: set[tuple[int, int]] = set()
        for ci, ki in zip(ans_rows.tolist(), ans_kidx.tolist()):
            if ki < 0:
                continue
            mi = int(mol_arr[ci])
            rs, re_ = int(key_starts[ki]), int(key_ends[ki])
            for qi in mol_to_q.get(mi, ()):
                for ri in range(rs, re_):
                    if (qi, ri) not in seen_pairs:
                        seen_pairs.add((qi, ri))
                        q_idx_list.append(qi)
                        r_idx_list.append(ri)

        ds_exact = 0
        ds_ge995 = 0
        ds_max_cos = 0.0
        if q_idx_list:
            q_arr = np.asarray(q_idx_list, dtype=np.int64)
            r_arr = np.asarray(r_idx_list, dtype=np.int64)
            cos = pair_cosines(
                q_arr, r_arr,
                sp["mz"], sp["it"], sp["off"],
                overlay_ref.peak_mz, overlay_ref.peak_intensity, overlay_ref.spectrum_peak_starts,
            )
            ds_max_cos = float(np.nanmax(cos)) if len(cos) else 0.0
            ds_ge995 = int((cos >= 0.995).sum())
            for qi, ri in zip(q_idx_list, r_idx_list):
                qm = sp["mz"][sp["off"][qi]:sp["off"][qi + 1]]
                rm = overlay_ref.peak_mz[overlay_ref.spectrum_peak_starts[ri]:overlay_ref.spectrum_peak_starts[ri + 1]]
                if len(qm) == len(rm) and len(qm) > 0 and np.allclose(qm, rm, rtol=0.0, atol=1e-4):
                    ds_exact += 1

        tot_pairs += len(q_idx_list)
        tot_exact += ds_exact
        tot_ge995 += ds_ge995
        global_max_cos = max(global_max_cos, ds_max_cos)
        per_ds[ds] = {
            "query_spectra": int(t.num_rows),
            "id_overlap": 0,
            "same_key_pairs_checked": len(q_idx_list),
            "exact_peak_matches": ds_exact,
            "pairs_cosine_ge_0995": ds_ge995,
            "max_cosine": round(ds_max_cos, 6),
        }
        assert ds_exact == 0 and ds_ge995 == 0, f"Peak-content duplication on {ds}: {per_ds[ds]}"

    return {
        "overlay_instruments": sorted(set(ext_tbl.column("instrument_type").to_pylist())),
        "total_same_key_pairs_checked": tot_pairs,
        "total_exact_peak_matches": tot_exact,
        "total_pairs_cosine_ge_0995": tot_ge995,
        "global_max_cosine": round(global_max_cos, 6),
        "per_dataset": per_ds,
    }


def _attach_w13c1_and_flare_v2_to_harness(harness: Dev04T1Av2T1CHarness) -> dict[str, dict[str, np.ndarray]]:
    """Attach bugfixed T07 W13-C1 (variance-locked into tot_pre_t1c) + shortlist-z-scored W13-C1 H2 & FLARE v2."""
    w13_df = pq.read_table(W13C1_T07_PATH, columns=["dataset", "molecule_id", "key", "h2", "h1_bce"]).to_pandas()
    fl2_df = pq.read_table(FLARE_V2_PATH, columns=["dataset", "molecule_id", "key", "flare_v2_score_fe"]).to_pandas()
    bc_sl = pq.read_table(
        INPUTS / "dev04_cube" / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "in_shortlist", "prior", "formula_llr_fix3"],
    ).to_pandas()

    w13_by_ds = {ds: grp for ds, grp in w13_df.groupby("dataset", sort=False)}
    fl2_by_ds = {ds: grp for ds, grp in fl2_df.groupby("dataset", sort=False)}
    bc_by_ds = {ds: grp for ds, grp in bc_sl.groupby("dataset", sort=False)}

    neural_by_ds: dict[str, dict[str, np.ndarray]] = {}
    for ds in DC.DEV_DATASETS:
        assert "casmi" not in ds.lower()
        d_nr = harness.cache[(ds, "noref")]
        sub = d_nr["sub"][["molecule_id", "key"]].copy()
        mol_arr = d_nr["mol_arr"]
        n_mol = len(d_nr["mols"])

        merged = sub.merge(bc_by_ds[ds][["molecule_id", "key", "in_shortlist", "prior", "formula_llr_fix3"]], on=["molecule_id", "key"], how="left")
        merged = merged.merge(w13_by_ds[ds][["molecule_id", "key", "h2", "h1_bce"]], on=["molecule_id", "key"], how="left")
        merged = merged.merge(fl2_by_ds[ds][["molecule_id", "key", "flare_v2_score_fe"]], on=["molecule_id", "key"], how="left")

        in_sl = merged["in_shortlist"].fillna(False).to_numpy(dtype=bool)
        h2 = merged["h2"].to_numpy(dtype=np.float64)
        h1 = merged["h1_bce"].to_numpy(dtype=np.float64)
        fl2 = merged["flare_v2_score_fe"].to_numpy(dtype=np.float64)
        prior = merged["prior"].fillna(0.0).to_numpy(dtype=np.float64)
        form = merged["formula_llr_fix3"].fillna(0.0).to_numpy(dtype=np.float64)

        z_h2 = compute_shortlist_zscores(mol_arr, n_mol, in_sl, h2)
        z_h1 = compute_shortlist_zscores(mol_arr, n_mol, in_sl, h1)
        z_fl2 = compute_shortlist_zscores(mol_arr, n_mol, in_sl, fl2)

        for mode in ("noref", "twins"):
            dm = harness.cache[(ds, mode)]
            tot = dm["tot_pre_t1c"].astype(np.float64).copy()
            sp_base = tot - prior - form
            sl_idx = np.flatnonzero(in_sl)
            if len(sl_idx):
                z_h2_sl = np.nan_to_num(z_h2[sl_idx], nan=0.0)
                z_h1_sl = np.nan_to_num(z_h1[sl_idx], nan=0.0)
                sp_sl_new, _ = SR_SCORER.apply_variance_locked_blend(
                    sp_base[sl_idx],
                    z_h2_sl,
                    z_h1_sl,
                    mol_arr[sl_idx],
                    n_mol,
                    weight=0.015,
                    h1_frac=0.25,
                )
                tot[sl_idx] = sp_sl_new + prior[sl_idx] + form[sl_idx]
            dm["tot_pre_t1c"] = tot

        neural_by_ds[ds] = {
            "in_shortlist": in_sl,
            "z_w13c1_h2": z_h2,
            "z_flare_v2": z_fl2,
        }
    return neural_by_ds


def _attach_metasci_baseline(harness: Dev04T1Av2T1CHarness, metasci_ref: Reference) -> None:
    """Apply shipped MetaSci overlay to the harness baseline lib scores (hiding answers in noref)."""
    cfg = harness.cfg
    min_m = int(cfg.library_min_matched)
    e180_mm = int(cfg.e180_high_gate_min_matched)

    for ds in DC.DEV_DATASETS:
        assert "casmi" not in ds.lower()
        d_tw = harness.cache[(ds, "twins")]
        mol_arr = d_tw["mol_arr"]
        keys = d_tw["sub"]["key"].astype(str).tolist()
        key_index = metasci_ref.key_index(keys)
        if not (key_index >= 0).any():
            continue
        e180_mask = d_tw["e180_mask"]
        per_cand_mm = np.where(e180_mask, max(e180_mm, min_m), min_m).astype(np.int64)
        sp = d_tw["sp"]
        lib_ms_twins, _, _, _ = LM.library_matches(
            metasci_ref, mol_arr, key_index, sp, None, log=lambda *a: None,
            metric=str(cfg.library_metric), cross_adduct=bool(cfg.library_cross_adduct),
            below_precursor=BELOW_PRECURSOR, min_matched_peaks=min_m,
            adduct_floor=float(cfg.lib_floor), per_candidate_min_matched=per_cand_mm,
            polarity_blend=float(cfg.library_polarity_blend),
            min_linear_cosine=float(cfg.library_min_linear_cosine),
        )
        lib_ms_noref = np.where(d_tw["is_ans"], np.nan, lib_ms_twins)
        for mode, lib_ms in (("twins", lib_ms_twins), ("noref", lib_ms_noref)):
            dm = harness.cache[(ds, mode)]
            dm["lib"] = np.fmax(dm["lib"], lib_ms)


def _compute_unmasked_overlay_lib_scores(
    harness: Dev04T1Av2T1CHarness,
    overlay_ref: Reference,
) -> dict[str, np.ndarray]:
    """Compute exact unmasked `LM.library_matches` scores from `overlay_ref` on every dev04 dataset."""
    cfg = harness.cfg
    min_m = int(cfg.library_min_matched)
    out: dict[str, np.ndarray] = {}

    for ds in DC.DEV_DATASETS:
        assert "casmi" not in ds.lower()
        d_tw = harness.cache[(ds, "twins")]
        mol_arr = d_tw["mol_arr"]
        keys = d_tw["sub"]["key"].astype(str).tolist()
        key_index = overlay_ref.key_index(keys)
        if not (key_index >= 0).any():
            out[ds] = np.full(len(mol_arr), np.nan, dtype=np.float64)
            continue
        sp = d_tw["sp"]
        lib_unmasked, _, _, _ = LM.library_matches(
            overlay_ref, mol_arr, key_index, sp, None, log=lambda *a: None,
            metric=str(cfg.library_metric), cross_adduct=bool(cfg.library_cross_adduct),
            below_precursor=BELOW_PRECURSOR, min_matched_peaks=min_m,
            adduct_floor=float(cfg.lib_floor), per_candidate_min_matched=None,
            polarity_blend=float(cfg.library_polarity_blend),
            min_linear_cosine=float(cfg.library_min_linear_cosine),
        )
        out[ds] = lib_unmasked
    return out


def _weighted_boardsim_delta(
    res_new: Mapping[str, Any],
    res_base: Mapping[str, Any],
    weights: Mapping[str, float],
    *,
    n_boot: int = 2000,
    seed: int = 20261205,
) -> dict[str, Any]:
    c_new = np.asarray(res_new["_clusters_flat"])
    s_new = np.asarray(res_new["_strata_flat"])
    m_new = np.asarray(res_new["_mrr_flat"], dtype=np.float64)
    m_base = np.asarray(res_base["_mrr_flat"], dtype=np.float64)

    strata = list(BSA.STRATA)
    stratum_counts = {st: int((s_new == st).sum()) for st in strata}
    obs_w = np.zeros(len(m_new), dtype=np.float64)
    for st in strata:
        mask = s_new == st
        if mask.any():
            obs_w[mask] = float(weights[st]) / float(stratum_counts[st])

    base_ov = float((obs_w * m_base).sum())
    new_ov = float((obs_w * m_new).sum())
    diff_ov = new_ov - base_ov

    uniq_c, inv = np.unique(c_new, return_inverse=True)
    n_c = len(uniq_c)
    c_diff = np.bincount(inv, weights=obs_w * (m_new - m_base), minlength=n_c)
    c_wt = np.bincount(inv, weights=obs_w, minlength=n_c)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    boot_diffs = c_diff[idx].sum(axis=1) / np.maximum(c_wt[idx].sum(axis=1), 1e-12)
    lo, hi = np.quantile(boot_diffs, [0.025, 0.975])
    return {
        "base": round(base_ov, 6),
        "new": round(new_ov, 6),
        "diff": round(diff_ov, 6),
        "ci_lo": round(float(lo), 6),
        "ci_hi": round(float(hi), 6),
        "n_clusters": int(n_c),
    }


def eval_boardsim_unconfounded(
    *,
    split: str,
    sealed_confirm_locked: bool,
    ext_lib_full: Mapping[str, np.ndarray],
    ext_lib_0iso: Mapping[str, np.ndarray],
    harness: Dev04T1Av2T1CHarness,
    policies: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate honest gap-fill (Class 2A/2B unmasked in Multiplex) + Class 1 extra spectra on boardsim_ac."""
    BAD.validate_split_lock(split, sealed_confirm_locked=sealed_confirm_locked)
    spec = BSA.profile_spec_from_json(PROFILE_PATH)
    manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
    manifest_df = BAD.filter_manifest_by_split(
        manifest_full, split=split, sealed_confirm_locked=sealed_confirm_locked
    )
    boards = BSA.sample_virtual_boards(manifest_df, n_boards=20, board_size=400, base_seed=BSA.BASE_SEED)
    ctx = BSA.BoardSimContext(manifest_df, log=lambda *a: None)
    bdn_pairs: dict[str, Any] = {}

    # Build lookup (ds, mid, key) -> unmasked ext_lib score
    ext_map: dict[str, dict[tuple[str, str, str], float]] = {"full": {}, "0iso": {}}
    for subset_name, lib_dict in (("full", ext_lib_full), ("0iso", ext_lib_0iso)):
        mp_out = ext_map[subset_name]
        for ds in DC.DEV_DATASETS:
            sub = harness.cache[(ds, "twins")]["sub"]
            mids = sub["molecule_id"].astype(str).to_numpy()
            keys = sub["key"].astype(str).to_numpy()
            arr = lib_dict[ds]
            for i in np.flatnonzero(np.isfinite(arr)):
                mp_out[(ds, mids[i], keys[i])] = float(arr[i])

    # Attach unmasked extlib columns once to ctx.mol_cands
    # Note: in Class 3A/3B, deleted answer keys are already removed from cdf by filter_candidates_by_exclusion,
    # so only non-answer decoys can match in Class 3A/3B; in Class 1/2A/2B, Multiplex is unmasked!
    for (ds, mid), cdf in ctx.mol_cands.items():
        keys = cdf["key"].astype(str).to_numpy()
        for subset_name in ("full", "0iso"):
            mp = ext_map[subset_name]
            arr = np.full(len(keys), np.nan, dtype=np.float64)
            for j, k in enumerate(keys):
                hit = mp.get((ds, mid, k))
                if hit is not None:
                    arr[j] = hit
            cdf[f"ext_{subset_name}"] = arr

    orig_fn = BSA._library_scores_and_cutoff
    t0 = time.time()
    base_res = BSA.evaluate_profile_across_boards(ctx, boards, spec, precomputed_bdn_pairs=bdn_pairs)
    print(f"[t27-boardsim:{split}] Baseline evaluated in {time.time() - t0:.1f}s (mean_mrr={base_res['mean_mrr']:.6f}, C1={base_res['per_stratum']['Class1_twins']:.6f})")

    out_policies: dict[str, Any] = {}
    for pol in policies:
        pname = pol["name"]
        subset = pol["subset"]
        pkind = pol["policy_kind"]
        pcut = float(pol["cutoff"])
        ptau = pol.get("tau")

        def _patched_lib_and_cut(
            cdf: pd.DataFrame,
            sp_arg: BSA.ProfileSpec,
            *,
            is_twins: bool,
            is_light_le348: bool,
            _subset=subset,
            _pkind=pkind,
            _pcut=pcut,
            _ptau=ptau,
        ) -> tuple[np.ndarray, np.ndarray]:
            lib0, cut0 = orig_fn(cdf, sp_arg, is_twins=is_twins, is_light_le348=is_light_le348)
            ext_col = f"ext_{_subset}"
            if ext_col not in cdf.columns:
                return lib0, cut0
            ext_arr = cdf[ext_col].to_numpy(dtype=np.float64)
            if not np.isfinite(ext_arr).any():
                return lib0, cut0
            if _pkind == "neural_corr":
                sl = cdf["in_shortlist"].to_numpy(dtype=bool)
                h2 = cdf["w13c1_h2"].to_numpy(dtype=np.float64) if "w13c1_h2" in cdf.columns else np.full(len(cdf), np.nan)
                fl2 = cdf["flare_v2"].to_numpy(dtype=np.float64) if "flare_v2" in cdf.columns else np.full(len(cdf), np.nan)
                mol0 = np.zeros(len(cdf), dtype=np.int64)
                z_w13 = compute_shortlist_zscores(mol0, 1, sl, h2)
                z_fl2 = compute_shortlist_zscores(mol0, 1, sl, fl2)
                lib_new, cut_new, _ = apply_extlib_promotion_policy(
                    lib0, cut0, ext_arr, policy_kind="neural_corr", cutoff=_pcut, z_w13=z_w13, z_fl2=z_fl2, tau=float(_ptau)
                )
            else:
                lib_new, cut_new, _ = apply_extlib_promotion_policy(
                    lib0, cut0, ext_arr, policy_kind="high_gate", cutoff=_pcut
                )
            return lib_new, cut_new

        BSA._library_scores_and_cutoff = _patched_lib_and_cut
        try:
            res = BSA.evaluate_profile_across_boards(ctx, boards, spec, precomputed_bdn_pairs=bdn_pairs)
        finally:
            BSA._library_scores_and_cutoff = orig_fn

        cmp = BSA.compare_profiles(res, base_res, n_boot=2000, seed=BSA.BASE_SEED)
        w_def = _weighted_boardsim_delta(res, base_res, DEFAULT_WEIGHTS, n_boot=2000, seed=BSA.BASE_SEED)
        w_m6 = _weighted_boardsim_delta(res, base_res, M6_JOINT_WEIGHTS, n_boot=2000, seed=BSA.BASE_SEED)
        out_policies[pname] = {
            "policy": pol,
            "overall_default_weights": w_def,
            "overall_m6_joint_weights": w_m6,
            "by_stratum_delta": cmp["by_stratum"],
            "false_promo_class3_base": int(base_res["false_promo_class3"]),
            "false_promo_class3_new": int(res["false_promo_class3"]),
            "false_promo_reach_kills_base": int(base_res["false_promo_reach_kills"]),
            "false_promo_reach_kills_new": int(res["false_promo_reach_kills"]),
        }
        c1d = cmp["by_stratum"]["Class1_twins"]
        c2a = cmp["by_stratum"]["Class2A_coconut"]
        c2b = cmp["by_stratum"]["Class2B_unannot"]
        print(
            f"  [{split}] {pname:28s} | def={w_def['diff']:+.6f} [{w_def['ci_lo']:+.6f},{w_def['ci_hi']:+.6f}] "
            f"| M6={w_m6['diff']:+.6f} [{w_m6['ci_lo']:+.6f},{w_m6['ci_hi']:+.6f}] "
            f"| C1={c1d['delta']:+.6f} C2A={c2a['delta']:+.6f} C2B={c2b['delta']:+.6f} "
            f"| fp_kills={res['false_promo_reach_kills']}"
        )

    return {
        "split": split,
        "baseline_profile": spec.name,
        "baseline_overall_default": round(float(base_res["mean_mrr"]), 6),
        "baseline_by_stratum": {k: round(float(v), 6) for k, v in base_res["per_stratum"].items()},
        "policies": out_policies,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Wave 14 T27 v2 unconfounded dev04 Exp A & Exp B evaluation.")
    ap.add_argument("--extlib", type=Path, default=EXTLIB_PARQUET)
    ap.add_argument("--out-json", type=Path, default=RESULTS_DIR / "t27_extlib_eval.json")
    ap.add_argument("--run-boardsim", action="store_true")
    ap.add_argument("--boardsim-policies", nargs="*", default=None)
    ap.add_argument("--run-sealed-only", type=str, default=None, help="Run ONE locked sealed_1_3 read for a single winner policy and attach to existing out-json.")
    args = ap.parse_args()

    t0 = time.time()
    print("[t27-v2] Loading full clean Multiplex overlay...")
    ext_tbl = pq.read_table(args.extlib)
    flags_col = ext_tbl.column("label_flags").to_pylist()
    is_0iso = np.array(["unambiguous_isomer" in (f or "") for f in flags_col], dtype=bool)
    ext_tbl_0iso = ext_tbl.filter(pa.array(is_0iso))

    ref_full = build_inmemory_reference_from_table(ext_tbl, "extlib_full")
    ref_0iso = build_inmemory_reference_from_table(ext_tbl_0iso, "extlib_0iso")
    ref_meta = build_inmemory_reference_from_table(pq.read_table(METASCI_PARQUET), "metasci")
    print(
        f"[t27-v2] Overlay loaded: full={ref_full.n:,} spectra ({len(ref_full.keys):,} keys), "
        f"0-isomer={ref_0iso.n:,} spectra ({len(ref_0iso.keys):,} keys)"
    )

    print("[t27-v2] Initializing dev04 harness (wave_d_s4_t1a_v2_t1c + metasci + w13c1_t07)...")
    harness = Dev04T1Av2T1CHarness()
    overlap_audit = verify_zero_spectral_overlap(ext_tbl, harness, ref_full)
    print(
        f"[t27-v2] Peak-content overlap check PASS: pairs={overlap_audit['total_same_key_pairs_checked']:,}, "
        f"exact={overlap_audit['total_exact_peak_matches']}, ge_0.995={overlap_audit['total_pairs_cosine_ge_0995']}, "
        f"max_cos={overlap_audit['global_max_cosine']:.4f}"
    )
    neural_by_ds = _attach_w13c1_and_flare_v2_to_harness(harness)
    _attach_metasci_baseline(harness, ref_meta)

    base_lib = {(ds, m): harness.cache[(ds, m)]["lib"] for ds in DC.DEV_DATASETS for m in ("noref", "twins")}
    base_cut = {(ds, m): harness.cache[(ds, m)]["eff_cut"] for ds in DC.DEV_DATASETS for m in ("noref", "twins")}
    base_rr, _ = harness.evaluate(
        lib_by_ds_mode=base_lib,
        cut_by_ds_mode=base_cut,
        modes=("noref", "twins"),
        recompute_t1c=True,
    )
    print(
        f"[t27-v2] Baseline dev04 (t1a_v2_t1c+metasci+w13c1_t07): "
        f"np_0_4 noref={base_rr['noref'][harness.masks['np_0_4']].mean():.6f}, "
        f"np_0_4 twins={base_rr['twins'][harness.masks['np_0_4']].mean():.6f}, "
        f"enveda_0_4 noref={base_rr['noref'][harness.masks['enveda_0_4']].mean():.6f}, "
        f"enveda_0_4 twins={base_rr['twins'][harness.masks['enveda_0_4']].mean():.6f}, "
        f"gnps_0_4 noref={base_rr['noref'][harness.masks['gnps_0_4']].mean():.6f}"
    )

    print("[t27-v2] Computing UNMASKED overlay library_matches on dev04 (full and 0-isomer)...")
    ext_lib_full = _compute_unmasked_overlay_lib_scores(harness, ref_full)
    ext_lib_0iso = _compute_unmasked_overlay_lib_scores(harness, ref_0iso)

    # Diagnostic hit counts (key presence + spectral match rates)
    cov_diag: dict[str, Any] = {}
    for sub_name, ref_obj, lib_dict in (("full", ref_full, ext_lib_full), ("0iso", ref_0iso, ext_lib_0iso)):
        ref_kset = set(ref_obj.keys.astype(str).tolist())
        per_ds = {}
        for ds in DC.DEV_DATASETS:
            d_tw = harness.cache[(ds, "twins")]
            is_ans = d_tw["is_ans"]
            keys_arr = d_tw["sub"]["key"].astype(str).to_numpy()
            in_ref = np.array([k in ref_kset for k in keys_arr], dtype=bool)
            arr = lib_dict[ds]
            per_ds[ds] = {
                "ans_keys_in_overlay": int((in_ref & is_ans).sum()),
                "cand_keys_in_overlay": int(in_ref.sum()),
                "ans_hits_mm4_any": int((np.isfinite(arr) & is_ans).sum()),
                "ans_hits_ge_075": int(((arr >= 0.75) & is_ans).sum()),
                "ans_hits_ge_080": int(((arr >= 0.80) & is_ans).sum()),
                "ans_hits_ge_082": int(((arr >= 0.82) & is_ans).sum()),
                "ans_hits_ge_085": int(((arr >= 0.85) & is_ans).sum()),
                "ans_hits_ge_090": int(((arr >= 0.90) & is_ans).sum()),
                "non_ans_hits_ge_075": int(((arr >= 0.75) & ~is_ans).sum()),
                "non_ans_hits_ge_080": int(((arr >= 0.80) & ~is_ans).sum()),
                "non_ans_hits_ge_082": int(((arr >= 0.82) & ~is_ans).sum()),
                "non_ans_hits_ge_085": int(((arr >= 0.85) & ~is_ans).sum()),
                "non_ans_hits_ge_090": int(((arr >= 0.90) & ~is_ans).sum()),
            }
        cov_diag[sub_name] = per_ds
    print("[t27-v2] UNMASKED dev04 overlay hit diagnostics:", json.dumps(cov_diag, indent=2))

    # Build 14-policy grid
    policies: list[dict[str, Any]] = []
    for subset in ("full", "0iso"):
        for cut in HIGH_GATE_CUTOFFS:
            policies.append({
                "name": f"{subset}_high_gate_{int(round(cut * 100))}",
                "subset": subset,
                "policy_kind": "high_gate",
                "cutoff": cut,
            })
        for tau in NEURAL_TAUS:
            policies.append({
                "name": f"{subset}_neural_75_tau{str(tau).replace('.', 'p')}",
                "subset": subset,
                "policy_kind": "neural_corr",
                "cutoff": NEURAL_LIB_CUTOFF,
                "tau": tau,
            })

    if args.run_sealed_only:
        existing = json.loads(args.out_json.read_text(encoding="utf-8"))
        winner_pol = next((p for p in policies if p["name"] == args.run_sealed_only), None)
        if winner_pol is None:
            raise ValueError(f"Unknown policy for --run-sealed-only: {args.run_sealed_only!r}")
        print(f"\n[t27-v2] Running ONE locked boardsim_ac --split sealed_1_3 read for winner={winner_pol['name']}...")
        bs_sealed = eval_boardsim_unconfounded(
            split="sealed_1_3",
            sealed_confirm_locked=True,
            ext_lib_full=ext_lib_full,
            ext_lib_0iso=ext_lib_0iso,
            harness=harness,
            policies=[winner_pol],
        )
        existing["sealed_1_3_reads"] = 1
        existing["boardsim_sealed_1_3"] = bs_sealed
        args.out_json.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
        print(f"[t27-v2] Attached locked sealed_1_3 result to {args.out_json}")
        return

    exp_a_results: dict[str, Any] = {}
    exp_b_results: dict[str, Any] = {}
    rr_exp_a: dict[str, np.ndarray] = {}
    rr_exp_b: dict[str, np.ndarray] = {}

    print("\n=== Experiment A (Honest Gap-Fill Simulation: combined=noref, Multiplex=UNMASKED) ===")
    for pol in policies:
        pname = pol["name"]
        lib_dict = ext_lib_full if pol["subset"] == "full" else ext_lib_0iso
        lib_a_map: dict[tuple[str, str], np.ndarray] = {}
        cut_a_map: dict[tuple[str, str], np.ndarray] = {}
        lib_b_map: dict[tuple[str, str], np.ndarray] = {}
        cut_b_map: dict[tuple[str, str], np.ndarray] = {}

        tp_a_by_ds: dict[str, int] = {}
        fp_a_by_ds: dict[str, int] = {}
        tp_b_by_ds: dict[str, int] = {}
        fp_b_by_ds: dict[str, int] = {}

        for ds in DC.DEV_DATASETS:
            nd = neural_by_ds[ds]
            # Experiment A: base is noref (combined masked), overlay is UNMASKED
            dm_nr = harness.cache[(ds, "noref")]
            la, ca, new_pa = apply_extlib_promotion_policy(
                dm_nr["lib"], dm_nr["eff_cut"], lib_dict[ds],
                policy_kind=pol["policy_kind"], cutoff=pol["cutoff"],
                z_w13=nd["z_w13c1_h2"], z_fl2=nd["z_flare_v2"], tau=pol.get("tau"),
            )
            lib_a_map[(ds, "noref")] = la
            cut_a_map[(ds, "noref")] = ca
            tp_a_by_ds[ds] = int((new_pa & dm_nr["is_ans"]).sum())
            fp_a_by_ds[ds] = int((new_pa & ~dm_nr["is_ans"]).sum())

            # Experiment B: base is twins (combined visible), overlay is UNMASKED
            dm_tw = harness.cache[(ds, "twins")]
            lb, cb, new_pb = apply_extlib_promotion_policy(
                dm_tw["lib"], dm_tw["eff_cut"], lib_dict[ds],
                policy_kind=pol["policy_kind"], cutoff=pol["cutoff"],
                z_w13=nd["z_w13c1_h2"], z_fl2=nd["z_flare_v2"], tau=pol.get("tau"),
            )
            lib_b_map[(ds, "twins")] = lb
            cut_b_map[(ds, "twins")] = cb
            tp_b_by_ds[ds] = int((new_pb & dm_tw["is_ans"]).sum())
            fp_b_by_ds[ds] = int((new_pb & ~dm_tw["is_ans"]).sum())

        rr_a, _ = harness.evaluate(lib_by_ds_mode=lib_a_map, cut_by_ds_mode=cut_a_map, modes=("noref",), recompute_t1c=True)
        rr_b, _ = harness.evaluate(lib_by_ds_mode=lib_b_map, cut_by_ds_mode=cut_b_map, modes=("twins",), recompute_t1c=True)
        rr_exp_a[pname] = rr_a["noref"]
        rr_exp_b[pname] = rr_b["twins"]

        summ_a = summarize_against_base(rr_a, base_rr, harness.masks, harness.has_ref_mask, modes=("noref",))["noref"]
        summ_b = summarize_against_base(rr_b, base_rr, harness.masks, harness.has_ref_mask, modes=("twins",))["twins"]

        tot_tp_a = sum(tp_a_by_ds.values())
        tot_fp_a = sum(fp_a_by_ds.values())
        prec_a = float(tot_tp_a / (tot_tp_a + tot_fp_a)) if (tot_tp_a + tot_fp_a) > 0 else float("nan")
        tot_tp_b = sum(tp_b_by_ds.values())
        tot_fp_b = sum(fp_b_by_ds.values())
        prec_b = float(tot_tp_b / (tot_tp_b + tot_fp_b)) if (tot_tp_b + tot_fp_b) > 0 else float("nan")

        exp_a_results[pname] = {
            "policy": pol,
            "tp_total": tot_tp_a,
            "fp_total": tot_fp_a,
            "precision": round(prec_a, 4) if np.isfinite(prec_a) else None,
            "tp_by_ds": tp_a_by_ds,
            "fp_by_ds": fp_a_by_ds,
            "summary": summ_a,
        }
        exp_b_results[pname] = {
            "policy": pol,
            "tp_total": tot_tp_b,
            "fp_total": tot_fp_b,
            "precision": round(prec_b, 4) if np.isfinite(prec_b) else None,
            "tp_by_ds": tp_b_by_ds,
            "fp_by_ds": fp_b_by_ds,
            "summary": summ_b,
        }
        p_str = f"{prec_a * 100:5.1f}%" if np.isfinite(prec_a) else "  N/A "
        print(
            f"  [ExpA] {pname:26s} | TP={tot_tp_a:3d} FP={tot_fp_a:3d} prec={p_str} "
            f"| env={format_diff(summ_a['enveda_0_4'])} | np={format_diff(summ_a['np_0_4'])} "
            f"| gnps={format_diff(summ_a['gnps_0_4'])} | dev={format_diff(summ_a['dev_0_4'])}"
        )

    print("\n=== Experiment B (Extra Reference Spectra: combined=twins, Multiplex=UNMASKED) ===")
    for pol in policies:
        pname = pol["name"]
        rb = exp_b_results[pname]
        sb = rb["summary"]
        p_str = f"{rb['precision'] * 100:5.1f}%" if rb["precision"] is not None else "  N/A "
        print(
            f"  [ExpB] {pname:26s} | TP={rb['tp_total']:3d} FP={rb['fp_total']:3d} prec={p_str} "
            f"| env={format_diff(sb['enveda_0_4'])} | np={format_diff(sb['np_0_4'])} "
            f"| gnps={format_diff(sb['gnps_0_4'])} | dev={format_diff(sb['dev_0_4'])}"
        )

    bs_dev23: dict[str, Any] | None = None
    if args.run_boardsim:
        sel_pols = [p for p in policies if (not args.boardsim_policies or p["name"] in args.boardsim_policies)]
        print(f"\n[t27-v2] Running boardsim_ac --split dev_2_3 on {len(sel_pols)} policies...")
        bs_dev23 = eval_boardsim_unconfounded(
            split="dev_2_3",
            sealed_confirm_locked=False,
            ext_lib_full=ext_lib_full,
            ext_lib_0iso=ext_lib_0iso,
            harness=harness,
            policies=sel_pols,
        )

    prev_sealed = None
    prev_sealed_reads = 0
    prev_dev23 = None
    if args.out_json.is_file():
        prev = json.loads(args.out_json.read_text(encoding="utf-8"))
        prev_sealed = prev.get("boardsim_sealed_1_3")
        prev_sealed_reads = int(prev.get("sealed_1_3_reads", 0))
        prev_dev23 = prev.get("boardsim_dev_2_3")

    out = {
        "schema_version": "w14_t27_extlib_eval/v3",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": round(time.time() - t0, 2),
        "casmi_reads": 0,
        "sealed_1_3_reads": prev_sealed_reads,
        "w13c1_scores_path": str(W13C1_T07_PATH),
        "overlay_parquet": str(args.extlib),
        "spectral_overlap_audit": overlap_audit,
        "overlay_counts": {
            "full_spectra": int(ref_full.n),
            "full_unique_keys": int(len(ref_full.keys)),
            "0iso_spectra": int(ref_0iso.n),
            "0iso_unique_keys": int(len(ref_0iso.keys)),
        },
        "dev04_unmasked_hit_diagnostics": cov_diag,
        "experiment_a_gapfill_noref": exp_a_results,
        "experiment_b_extra_twins": exp_b_results,
        "boardsim_dev_2_3": bs_dev23 if bs_dev23 is not None else prev_dev23,
        "boardsim_sealed_1_3": prev_sealed,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[t27-v2] Wrote {args.out_json} in {out['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
