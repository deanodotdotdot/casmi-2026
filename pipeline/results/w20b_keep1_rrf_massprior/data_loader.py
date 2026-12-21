#!/usr/bin/env python3
"""Shared 0-CU data loader and exact `0.501` (`w18_0500_lse_fiora_v2`) / `w18e` (`+ KEEP1 IDF w=0.35`)
reconstructor for Wave 20B (`w20b-keep1-rrf-massprior`).

Guarantees:
  - 0 CU (local cached scores only)
  - 0 CASMI / sealed_1_3 / final_slice_t1 reads (`DC.assert_no_casmi`)
  - Exact `1e-12` match against `pipeline/results/w18e_keep1_idf/eval_keep1_idf_oof.json`
"""
from __future__ import annotations

import json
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

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from clean.adducts import ADDUCTS, norm_adduct
from clean.instruments import instrument_class
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.evaluation.orthogonal_scorecard import DEV_DATASET_HASHES, DEV_FOLDS, KEY_COLS
from pipeline.fiora_timstof.prod_scorer import blend_fiora_into_glacier_slot
from pipeline.formula.rules import mass_of, unpack_keys
from pipeline.formula.stage import neutral_mass
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.isomer_rank import combiner as rank_combiner
from pipeline.isomer_rank import idf_modcos_ana as IMA
from pipeline.isomer_rank import score as rank_score
from pipeline.isomer_rank import scorers as rank_scorers
from pipeline.isomer_rank import setrank as SR
from pipeline.isomer_rank import spectral_combiner_v2 as scv2
from pipeline.orth_anacross import prod_scorer as PS
from pipeline.paths import INPUTS, OUT
from pipeline.results.track1a_library_v2.t1a_v2_cube_hook import apply_t1a_v2_library
from pipeline.results.w15_ma1a_combiner_v2.eval_ma1a_combiner_v2 import _zscore_per_mol
from pipeline.results.w18_c2a_full16_w13c1.eval_up16_pooling import (
    PoolPolicy,
    pool_per_scan_scores,
    reconstruct_anacross_per_scan,
)
from pipeline.subformula_ranker import scorer as SR_SCORER

UP16_PACK_DIR = Path("/home/dean/mass-spec-w18-c2a-full16-w13c1/build/w18_c2a_full16_w13c1/up16_pack")
UP16_SCORED_DIR = Path("/home/dean/mass-spec-w18-c2a-full16-w13c1/build/w18_c2a_full16_w13c1/up16_scored")
FIORA_SCORES_PQ = Path("/home/dean/mass-spec-w18b-c2a-fiora-ik14-v2/build/w18b_c2a_fiora_ik14_v2/colab_out/full/dev04_scores_full_best.parquet")
IDF_POOL01_NPZ = Path("/home/dean/mass-spec-w18b-c2a-idf-modcos-ana/build/w18b_c2a_idf_modcos_ana/pool01_pots.npz")
IDF_SIG = "idf_armC_pool01_u16"
M7_PROBES_JSON = ROOT / "pipeline" / "results" / "w16_probe_calibration" / "m7_probes.json"
W18E_REF_OOF_JSON = ROOT / "pipeline" / "results" / "w18e_keep1_idf" / "eval_keep1_idf_oof.json"
W18E_REF_BS_JSON = ROOT / "pipeline" / "results" / "w18e_keep1_idf" / "eval_keep1_idf_boardsim.json"
LOCAL_CACHE_DIR = OUT / "w20b_keep1_rrf_massprior"
SHARED_BS_CACHE_DIR = INPUTS / "eval_boardsim_ac"


def load_exact_annotated_keys(sl_keys: set[str], log=print) -> set[str]:
    """Return exact set of annotated keys (`any(ANNOTATION_FLAGS)`) covering `sl_keys`.

    Reads shared read-only `eval_boardsim_ac/candidate_index_flags.parquet`, looks up any missing
    dev04 shortlist keys once via `BAD._lookup_index_flags`, and caches only in our worktree's `build/`.
    """
    LOCAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    local_p = LOCAL_CACHE_DIR / "dev04_shortlist_annotated_flags.parquet"
    if local_p.is_file():
        df_loc = pd.read_parquet(local_p)
        have = set(df_loc["key"].astype(str))
        if sl_keys <= have:
            return set(df_loc.loc[df_loc["is_annotated"].to_numpy(dtype=bool), "key"].astype(str))

    flag_cols = list(rank_score.ANNOTATION_FLAGS)
    shared_p = SHARED_BS_CACHE_DIR / "candidate_index_flags.parquet"
    parts = []
    have: set[str] = set()
    if shared_p.is_file():
        df_s = pq.read_table(shared_p, columns=["key", *flag_cols]).to_pandas()
        df_s["key"] = df_s["key"].astype(str)
        df_s["is_annotated"] = df_s[flag_cols].any(axis=1)
        parts.append(df_s[["key", "is_annotated"]])
        have.update(df_s["key"].tolist())

    missing = sl_keys - have
    if missing:
        t0 = time.monotonic()
        log(f"[data_loader] Looking up exact annotation flags for {len(missing):,} missing dev04 shortlist keys...")
        extra = BAD._lookup_index_flags(missing)
        if not extra.empty:
            extra["key"] = extra["key"].astype(str)
            extra["is_annotated"] = extra[flag_cols].any(axis=1)
            parts.append(extra[["key", "is_annotated"]])
        log(f"[data_loader] Looked up {len(extra):,} keys in {time.monotonic() - t0:.1f}s")

    out_df = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["key"], keep="first")
    # Also record any keys genuinely absent from index.arrow as False so subsequent loads are instant
    still_missing = sl_keys - set(out_df["key"].tolist())
    if still_missing:
        out_df = pd.concat(
            [out_df, pd.DataFrame({"key": sorted(still_missing), "is_annotated": False})],
            ignore_index=True,
        )
    pq.write_table(pa.Table.from_pandas(out_df, preserve_index=False), local_p)
    return set(out_df.loc[out_df["is_annotated"].to_numpy(dtype=bool), "key"].astype(str))


def compute_ppm_features_from_scans(
    scans_df: pd.DataFrame,
    mol_indices: np.ndarray,
    formula_keys: np.ndarray,
    *,
    use_up_to_3_only: bool = False,
) -> dict[str, np.ndarray]:
    """Compute exact calibrated and uncalibrated precursor ppm residuals for candidates aligned to `(mol_indices, formula_keys)`.

    Uses ONLY instrument_type + adduct + precursor_mz from query spectra (0 identity leakage!).
    Returns per-candidate arrays:
      - `ppm_abs_raw`: mean |raw_ppm| across usable query scans
      - `ppm_abs_off145`: mean |raw_ppm - 1.45| (timsTOF) or |raw_ppm| (non-timsTOF)
      - `ppm_abs_cal`: mean |raw_ppm - mu(inst, adduct)| using SR._ppm_center_for
      - `ppm_signed_cal_med`: |median(raw_ppm - mu(inst, adduct))| (consensus residual)
      - `ppm_abs_cal_min`: min |raw_ppm - mu(inst, adduct)| across scans
      - `ppm_ll_s275`: mean Gaussian LL with sigma=2.75, clip=10.0 (exact SR.compute_calibrated_ppm_features formula!)
      - `ppm_ll_s200`: mean Gaussian LL with sigma=2.00, clip=10.0
      - `ppm_ll_s150`: mean Gaussian LL with sigma=1.50, clip=10.0
      - `ppm_dual_min_ll`: min(pos_ll, neg_ll) at sigma=2.75 when dual-polarity, else 0.0
      - `ppm_has_dual`: bool mask
      - `ppm_is_timstof`: bool mask (from query instrument_type)
    """
    mol = np.asarray(mol_indices, dtype=np.int64)
    fkey = np.asarray(formula_keys, dtype=np.uint64)
    n = len(mol)
    res = {
        "ppm_abs_raw": np.zeros(n, dtype=np.float64),
        "ppm_abs_off145": np.zeros(n, dtype=np.float64),
        "ppm_abs_cal": np.zeros(n, dtype=np.float64),
        "ppm_signed_cal_med": np.zeros(n, dtype=np.float64),
        "ppm_abs_cal_min": np.zeros(n, dtype=np.float64),
        "ppm_ll_s275": np.zeros(n, dtype=np.float64),
        "ppm_ll_s200": np.zeros(n, dtype=np.float64),
        "ppm_ll_s150": np.zeros(n, dtype=np.float64),
        "ppm_dual_min_ll": np.zeros(n, dtype=np.float64),
        "ppm_has_dual": np.zeros(n, dtype=bool),
        "ppm_is_timstof": np.zeros(n, dtype=bool),
    }
    if n == 0:
        return res

    sdf = scans_df[scans_df["in_up_to_3"].to_numpy(dtype=bool)] if use_up_to_3_only else scans_df
    # Group scans by mol_idx
    specs_by_mol: dict[int, list[tuple[float, float, float, int, bool]]] = {}
    for mi, raw_a, raw_p, raw_i in zip(
        sdf["mol_idx"].to_numpy(np.int64),
        sdf["adduct"].tolist(),
        sdf["precursor_mz"].to_numpy(np.float64),
        sdf["instrument_type"].tolist(),
    ):
        a = norm_adduct(raw_a)
        if a is None or a not in ADDUCTS:
            continue
        if not (np.isfinite(raw_p) and raw_p > 0.0):
            continue
        nm = neutral_mass(float(raw_p), a)
        if not (np.isfinite(nm) and nm > 0.0):
            continue
        z_sign = 1 if ADDUCTS[a][0] > 0 else -1
        ic = instrument_class(str(raw_i)) if (raw_i is not None and str(raw_i).strip() and str(raw_i) != "nan") else ""
        is_tt = (ic == "timsTOF")
        mu_cal = SR._ppm_center_for(ic, a, z_sign)
        mu_145 = 1.45 if is_tt else 0.0
        specs_by_mol.setdefault(int(mi), []).append((nm, mu_cal, mu_145, z_sign, is_tt))

    uniq_fk, inv_fk = np.unique(fkey, return_inverse=True)
    uniq_masses = mass_of(unpack_keys(uniq_fk))
    cand_mass = uniq_masses[inv_fk]

    order = np.argsort(mol, kind="mergesort")
    sm = mol[order]
    bounds = np.flatnonzero(np.r_[True, sm[1:] != sm[:-1], True])

    for b in range(len(bounds) - 1):
        idx = order[bounds[b] : bounds[b + 1]]
        m = int(mol[idx[0]])
        sp_list = specs_by_mol.get(m)
        if not sp_list:
            continue
        m_fk = fkey[idx]
        u_fk, u_first, u_inv = np.unique(m_fk, return_index=True, return_inverse=True)
        u_mass = cand_mass[idx[u_first]]  # (U,)
        obs_m = np.array([x[0] for x in sp_list], dtype=np.float64)[:, None]
        mu_cal = np.array([x[1] for x in sp_list], dtype=np.float64)[:, None]
        mu_145 = np.array([x[2] for x in sp_list], dtype=np.float64)[:, None]
        z_v = np.array([x[3] for x in sp_list], dtype=np.int8)
        is_tt_any = any(x[4] for x in sp_list)

        err = ((obs_m - u_mass[None, :]) / np.maximum(u_mass[None, :], 1e-6)) * 1e6  # (S, U)
        c_raw = np.abs(err)
        c_145 = np.abs(err - mu_145)
        e_cal = err - mu_cal
        c_cal = np.abs(e_cal)
        e_cal_clip = np.clip(e_cal, -10.0, 10.0)

        res["ppm_abs_raw"][idx] = c_raw.mean(axis=0)[u_inv]
        res["ppm_abs_off145"][idx] = c_145.mean(axis=0)[u_inv]
        res["ppm_abs_cal"][idx] = c_cal.mean(axis=0)[u_inv]
        res["ppm_signed_cal_med"][idx] = np.abs(np.median(e_cal, axis=0))[u_inv]
        res["ppm_abs_cal_min"][idx] = c_cal.min(axis=0)[u_inv]
        ll275 = -0.5 * ((e_cal_clip / 2.75) ** 2)
        res["ppm_ll_s275"][idx] = ll275.mean(axis=0)[u_inv]
        res["ppm_ll_s200"][idx] = (-0.5 * ((e_cal_clip / 2.00) ** 2)).mean(axis=0)[u_inv]
        res["ppm_ll_s150"][idx] = (-0.5 * ((e_cal_clip / 1.50) ** 2)).mean(axis=0)[u_inv]
        res["ppm_is_timstof"][idx] = is_tt_any

        pos_m = z_v > 0
        neg_m = z_v < 0
        if pos_m.any() and neg_m.any():
            dmin_u = np.minimum(ll275[pos_m].mean(axis=0), ll275[neg_m].mean(axis=0))
            res["ppm_dual_min_ll"][idx] = dmin_u[u_inv]
            res["ppm_has_dual"][idx] = True

    return res


def load_dev04_bundle(verify_ref: bool = True, log=print) -> dict[str, Any]:
    """Load all cached 0-CU signals, build exact `0.501` and `w18e` post-BDN score tables, and verify 1e-12 parity."""
    t0 = time.monotonic()
    dev_ds = sorted(DEV_DATASET_HASHES.keys())
    DC.assert_no_casmi(dev_ds)
    ds_filt = [("dataset", "in", dev_ds)]

    mols = pq.read_table(
        INPUTS / "dev04_cube" / "molecules.parquet",
        filters=[("is_dev04", "==", True), ("fold", "in", list(DEV_FOLDS)), ("dataset", "in", dev_ds)],
    ).to_pandas().reset_index(drop=True)
    mols["mol_idx"] = np.arange(len(mols), dtype=np.int32)
    n_mol = len(mols)
    mids_all = mols["molecule_id"].astype(str).tolist()
    want_mids = set(mids_all)
    mid_to_idx = {mid: i for i, mid in enumerate(mids_all)}

    sl_df = pd.read_parquet(UP16_PACK_DIR / "up16_shortlist.parquet")
    scans_df = pd.read_parquet(UP16_PACK_DIR / "up16_scans_meta.parquet").sort_values("scan_global_id").reset_index(drop=True)
    pidx = pd.read_parquet(UP16_SCORED_DIR / "pair_index.parquet")
    ps_e4 = pd.read_parquet(UP16_SCORED_DIR / "per_scan_ens4.parquet")
    ps_fl = pd.read_parquet(UP16_SCORED_DIR / "per_scan_flare.parquet")
    ps_w13 = pd.read_parquet(UP16_SCORED_DIR / "per_scan_w13c1.parquet")
    ps_g2 = pd.read_parquet(UP16_SCORED_DIR / "per_scan_glacier_v2.parquet")
    ana_arr, _ = reconstruct_anacross_per_scan(UP16_PACK_DIR, UP16_SCORED_DIR, pidx)
    ana_arr = ana_arr.astype(np.float64)

    sl_by_mol = {int(mi): g["cand_row_idx"].to_numpy(np.int32) for mi, g in sl_df.sort_values(["mol_idx", "cand_row_idx"]).groupby("mol_idx", sort=True)}
    sc_by_mol = {int(mi): g["scan_global_id"].to_numpy(np.int32) for mi, g in scans_df.sort_values(["mol_idx", "scan_idx"]).groupby("mol_idx", sort=True)}
    mol_slices, cur = [], 0
    for mi in sorted(set(sl_by_mol) & set(sc_by_mol)):
        c_rows, sgids = sl_by_mol[mi], sc_by_mol[mi]
        mol_slices.append((mi, cur, len(c_rows), c_rows, sgids))
        cur += len(sgids) * len(c_rows)
    n_cands = len(sl_df)

    fiora_df = pq.read_table(
        FIORA_SCORES_PQ,
        columns=["dataset", "molecule_id", "key", "orig_row", "fiora_u16_hybrid", "fiora_u16_entropy"],
    ).to_pandas()
    sl_fiora = sl_df[["dataset", "molecule_id", "key", "orig_row"]].merge(
        fiora_df, on=["dataset", "molecule_id", "key", "orig_row"], how="left", validate="one_to_one"
    )
    fiora_hyb = sl_fiora["fiora_u16_hybrid"].to_numpy(np.float64)
    fiora_ent = sl_fiora["fiora_u16_entropy"].to_numpy(np.float64)

    z_idf = np.load(IDF_POOL01_NPZ, allow_pickle=False)
    idf_pots = {
        "noref": (z_idf[f"{IDF_SIG}__nr_val"].astype(np.float64), z_idf[f"{IDF_SIG}__nr_cov"].astype(bool)),
        "twins": (z_idf[f"{IDF_SIG}__tw_val"].astype(np.float64), z_idf[f"{IDF_SIG}__tw_cov"].astype(bool)),
    }
    z_idf.close()

    base = pq.read_table(INPUTS / "dev04_cube" / "base_candidates.parquet", filters=ds_filt).to_pandas()
    base = base[base["molecule_id"].astype(str).isin(want_mids)].reset_index(drop=True)
    ch_rk = pq.read_table(INPUTS / "dev04_cube" / "channels" / "ranker_ens4.parquet", filters=ds_filt).to_pandas()
    ch_ic = pq.read_table(INPUTS / "dev04_cube" / "channels" / "iceberg_backfill.parquet", filters=ds_filt).to_pandas()
    base = base.merge(ch_rk[[*KEY_COLS, "cos_ens4_zscore_mean"]], on=list(KEY_COLS), how="left", validate="one_to_one")
    sl_full = sl_df.merge(
        base[[*KEY_COLS, "formula_rank", "prior", "formula_llr_fix3", "formula_llr_legacy", "raw_frag_v2", "raw_loss_v2", "raw_ana"]],
        on=list(KEY_COLS), how="left", validate="one_to_one",
    ).merge(ch_ic[[*KEY_COLS, "iceberg_hybrid"]], on=list(KEY_COLS), how="left", validate="one_to_one")

    s_mol = sl_full["mol_idx"].to_numpy(dtype=np.int64)
    ic_sl = sl_full["iceberg_hybrid"].to_numpy(dtype=np.float64)

    P = {
        "u": PoolPolicy("u", adduct_tier="uniform"),
        "fe": PoolPolicy("fe", adduct_tier="formate_equal"),
        "l10": PoolPolicy("l10", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.10),
        "l15": PoolPolicy("l15", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.15),
        "l100": PoolPolicy("l100", adduct_tier="formate_equal", agg_mode="lse", lse_tau=1.00),
    }
    rk_parts = {
        k: pool_per_scan_scores(ps_e4[k].to_numpy(np.float64), scans_df, mol_slices, n_cands, P["l10"])
        for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")
    }
    rk_v = rank_scorers.combine_checkpoint_cosines(
        [rk_parts[k] for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")],
        s_mol, mode="zscore_mean",
    )
    g2_v = pool_per_scan_scores(ps_g2["g2_hybrid"].to_numpy(np.float64), scans_df, mol_slices, n_cands, P["u"])
    f1_v = pool_per_scan_scores(ps_fl["flare_v1"].to_numpy(np.float64), scans_df, mol_slices, n_cands, P["l15"])
    f2_v = pool_per_scan_scores(ps_fl["flare_v2"].to_numpy(np.float64), scans_df, mol_slices, n_cands, P["l10"])
    wh2 = pool_per_scan_scores(ps_w13["w13_h2"].to_numpy(np.float64), scans_df, mol_slices, n_cands, P["fe"])
    wh1 = pool_per_scan_scores(ps_w13["w13_h1"].to_numpy(np.float64), scans_df, mol_slices, n_cands, P["fe"])
    ana_v = pool_per_scan_scores(ana_arr, scans_df, mol_slices, n_cands, P["l100"])
    zh2 = _zscore_per_mol(wh2, s_mol, n_mol)
    zh1 = _zscore_per_mol(wh1, s_mol, n_mol)
    ana_cov = np.isfinite(ana_v)
    ana_pot = np.where(ana_cov, ana_v, 0.0)

    cv2_ship, _ = scv2.load_config(ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json")
    w_ship = rank_combiner.resolve(J.ENS4_WEIGHT_SET)
    a_w, b_w, c_w = float(w_ship["a"]), float(w_ship["b"]), float(w_ship["c"])
    f_w, l_w, an_w = float(w_ship["f"]), max(0.0, float(w_ship["l"])), float(w_ship["an"])
    regimes = mols["regime"].astype(str).tolist()
    fla_sl = (
        f_w * np.nan_to_num(sl_full["raw_frag_v2"].to_numpy(np.float64), nan=0.0)
        + l_w * np.nan_to_num(sl_full["raw_loss_v2"].to_numpy(np.float64), nan=0.0)
        + an_w * np.nan_to_num(sl_full["raw_ana"].to_numpy(np.float64), nan=0.0)
    )

    def _build_sp(g2_use: np.ndarray) -> np.ndarray:
        base_anchor = b_w * np.nan_to_num(rk_v, nan=0.0) + np.where(np.isfinite(g2_use), c_w * g2_use, 0.0)
        sp_cv2, _ = scv2.apply_combiner(
            cv2_ship, s_mol, np.arange(n_cands, dtype=np.int64), n_mol,
            {"ranker": rk_v, "glacier": g2_use, "flare_v1": f1_v, "flare_v2": f2_v, "iceberg": ic_sl},
            base_anchor, regimes,
        )
        sp_w13, _ = SR_SCORER.apply_variance_locked_blend(sp_cv2, zh2, zh1, s_mol, n_mol, weight=0.015, h1_frac=0.25)
        sp_out, _ = PS.blend(sp_w13 + fla_sl, ana_pot, s_mol, 0.25, mode="raw", covered=ana_cov)
        return sp_out - fla_sl

    sp_0500_lse = _build_sp(g2_v)
    g2_fiora, _ = blend_fiora_into_glacier_slot(
        g2_v, fiora_hyb, s_mol, np.arange(n_cands, dtype=np.int64), n_mol, 0.14, fill_na_k=True
    )
    sp_fiora_base = _build_sp(g2_fiora)

    # Exact annotation flags for shortlist candidates
    sl_key_set = set(sl_full["key"].astype(str).tolist())
    annot_keys = load_exact_annotated_keys(sl_key_set, log=log)
    sl_is_annotated = sl_full["key"].astype(str).isin(annot_keys).to_numpy(dtype=bool)

    # Precursor ppm features on shortlist (all up16 scans + up_to_3 scans)
    ppm_u16 = compute_ppm_features_from_scans(
        scans_df, s_mol, sl_full["formula_key"].to_numpy(np.uint64), use_up_to_3_only=False
    )
    ppm_u3 = compute_ppm_features_from_scans(
        scans_df, s_mol, sl_full["formula_key"].to_numpy(np.uint64), use_up_to_3_only=True
    )

    # Collect orthogonal raw signals aligned to sl_full
    frag_loss_sl = (
        f_w * np.nan_to_num(sl_full["raw_frag_v2"].to_numpy(np.float64), nan=0.0)
        + l_w * np.nan_to_num(sl_full["raw_loss_v2"].to_numpy(np.float64), nan=0.0)
    )
    signals_sl: dict[str, np.ndarray] = {
        "glacier_v2": g2_v,
        "fiora_hyb": fiora_hyb,
        "fiora_ent": fiora_ent,
        "flare_v1": f1_v,
        "flare_v2": f2_v,
        "w13_h2": wh2,
        "w13_h1": wh1,
        "w13_comb": 0.75 * zh2 + 0.25 * zh1,
        "anacross": ana_v,
        "ens4": rk_v,
        "rk_A": rk_parts["rk_A"],
        "rk_B": rk_parts["rk_B"],
        "rk_sim67": rk_parts["rk_sim67"],
        "rk_f30B": rk_parts["rk_f30B"],
        "frag_v2": sl_full["raw_frag_v2"].to_numpy(np.float64),
        "loss_v2": sl_full["raw_loss_v2"].to_numpy(np.float64),
        "frag_loss": frag_loss_sl,
        "raw_ana": sl_full["raw_ana"].to_numpy(np.float64),
        "iceberg": ic_sl,
        "idf_noref": np.where(idf_pots["noref"][1], idf_pots["noref"][0], np.nan),
        "idf_twins": np.where(idf_pots["twins"][1], idf_pots["twins"][0], np.nan),
        "sp_fiora": sp_fiora_base + fla_sl,
    }

    # Build exact per-dataset post-BDN tables for BOTH `0.501` and `w18e` (`+ KEEP1 IDF w=0.35`)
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
    sl_key_to_pos = {
        (str(d), str(m), str(k), int(r)): int(i)
        for i, (d, m, k, r) in enumerate(zip(sl_full["dataset"], sl_full["molecule_id"], sl_full["key"], sl_full["orig_row"]))
    }
    sl_pos_full = np.array(
        [sl_key_to_pos.get((str(d), str(m), str(k), int(r)), -1) for d, m, k, r in zip(base["dataset"], base["molecule_id"], base["key"], base["orig_row"])],
        dtype=np.int64,
    )

    ds_tables: dict[str, dict[str, Any]] = {}
    rr_0501 = {m: np.zeros(n_mol, dtype=np.float64) for m in ("noref", "twins", "nolib")}
    rr_w18e = {m: np.zeros(n_mol, dtype=np.float64) for m in ("noref", "twins", "nolib")}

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
        frank = sub["formula_rank"].to_numpy(np.int64)
        fkey = sub["formula_key"].to_numpy(np.uint64)
        is_ans = sub["is_answer"].to_numpy(dtype=bool)
        molecules_ds = mol_meta_by_id.loc[mols_ds].reset_index(drop=True)
        gidx = np.array([mid_to_idx[m] for m in mols_ds], dtype=np.int64)
        mol_s = mol_arr_ds[short_ds]
        ord_s = np.argsort(mol_s, kind="stable")
        ms_ord = mol_s[ord_s]
        cuts = np.flatnonzero(np.r_[True, ms_ord[1:] != ms_ord[:-1], True]) if len(ms_ord) else np.zeros(1, np.int64)

        tot_b = tot_non_sl.copy()
        tot_b[short_ds] = pf_fla_sl + sp_fiora_base[sl_pos_ds]

        modes_data: dict[str, dict[str, Any]] = {}
        for mode in ("noref", "twins", "nolib"):
            ctx_tmp = {
                "mode": mode, "mols": mols_ds, "mol_arr": mol_arr_ds, "short": short_ds,
                "tot": tot_non_sl.copy(), "lib_sim": None, "lib_cut": 0.75,
                "candidates": sub, "molecules": molecules_ds, "spec": base_arr_spec,
            }
            if mode == "nolib":
                lib_v, cut_v = None, 0.75
            else:
                _, lib_v, cut_v = apply_t1a_v2_library(ds, ctx_tmp)
            ctx_bdn = dict(
                ctx_tmp,
                tot=tot_b.copy(),
                lib_sim=None if lib_v is None else lib_v.copy(),
                lib_cut=cut_v.copy() if isinstance(cut_v, np.ndarray) else cut_v,
            )
            tot_0501, lib_m, cut_m = BDN.cube_hook_recommended(ds, ctx_bdn)
            _, rr_b = J._eval_mrr_fast(mol_arr_ds, len(mols_ds), tot_0501, frank, is_ans, lib_arr=lib_m, cutoff=cut_m)
            rr_0501[mode][gidx] = np.nan_to_num(rr_b, nan=0.0)

            if mode == "nolib":
                tot_w18e = tot_0501.copy()
                rr_w18e[mode][gidx] = np.nan_to_num(rr_b, nan=0.0)
            else:
                pot_m, cov_m = idf_pots[mode]
                pot_ds = pot_m[sl_pos_ds]
                cov_ds = cov_m[sl_pos_ds]
                prior_ds_sl = np.nan_to_num(prior_full[ds_idx[short_ds]], nan=0.0)
                sp_base_post = np.nan_to_num(tot_0501[short_ds], nan=0.0) - prior_ds_sl
                sp_new_post, _ = PS.blend(sp_base_post, np.where(cov_ds, pot_ds, 0.0), mol_s, 0.35, mode="raw", covered=cov_ds)
                tot_cand = tot_0501.copy()
                tot_cand[short_ds] = tot_0501[short_ds] + (sp_new_post - sp_base_post)
                tot_w18e = tot_0501.copy()
                for a, b in zip(cuts[:-1], cuts[1:]):
                    loc = ord_s[a:b]
                    if len(loc) < 2 or not cov_ds[loc].any():
                        continue
                    g_rows = short_ds[loc]
                    proj, _ = IMA.apply_keep1_projection(tot_0501[g_rows], tot_cand[g_rows], frank[g_rows], row_order=g_rows)
                    tot_w18e[g_rows] = proj
                _, rr_e = J._eval_mrr_fast(mol_arr_ds, len(mols_ds), tot_w18e, frank, is_ans, lib_arr=lib_m, cutoff=cut_m)
                rr_w18e[mode][gidx] = np.nan_to_num(rr_e, nan=0.0)

            # Per-molecule lib_max & promoted flag (matching score.order promotion logic!)
            n_m = len(mols_ds)
            mol_lib_max = np.zeros(n_m, dtype=np.float64)
            mol_promoted = np.zeros(n_m, dtype=bool)
            if lib_m is not None:
                lv = np.nan_to_num(lib_m, nan=-1.0)
                cv = np.full(len(lv), float(cut_m), dtype=np.float64) if np.ndim(cut_m) == 0 else np.asarray(cut_m, dtype=np.float64)
                np.maximum.at(mol_lib_max, mol_arr_ds, np.where(lv >= 0.0, lv, 0.0))
                prom_rows = np.isfinite(lib_m) & (lib_m >= cv)
                np.logical_or.at(mol_promoted, mol_arr_ds, prom_rows)

            modes_data[mode] = {
                "tot_0501": tot_0501,
                "tot_w18e": tot_w18e,
                "lib_m": lib_m,
                "cut_m": cut_m,
                "mol_lib_max": mol_lib_max,
                "mol_promoted": mol_promoted,
            }

        # Precompute per-molecule row slices over ALL candidates AND over shortlist candidates
        ord_all = np.argsort(mol_arr_ds, kind="stable")
        ma_ord = mol_arr_ds[ord_all]
        cuts_all = np.flatnonzero(np.r_[True, ma_ord[1:] != ma_ord[:-1], True]) if len(ma_ord) else np.zeros(1, np.int64)

        ds_tables[ds] = {
            "mols": mols_ds,
            "n_mol": len(mols_ds),
            "gidx": gidx,
            "mol_arr": mol_arr_ds,
            "short": short_ds,
            "sl_pos": sl_pos_ds,
            "frank": frank,
            "fkey": fkey,
            "is_ans": is_ans,
            "prior": prior_full[ds_idx],
            "fllr": fllr_full[ds_idx],
            "ord_s": ord_s,
            "cuts_s": cuts,
            "ord_all": ord_all,
            "cuts_all": cuts_all,
            "modes": modes_data,
        }

    ds_mols = mols["dataset"].astype(str).to_numpy()
    masks = {
        "enveda_0_4": ds_mols == "enveda_natural_products",
        "timsbench": ds_mols == "timsbench_plant_standards",
        "public_np_0_4": ds_mols == "public_natural_products",
        "gnps_0_4": ds_mols == "gnps_timstof_stress",
        "dev_0_4": np.ones(n_mol, dtype=bool),
    }

    if verify_ref and W18E_REF_OOF_JSON.is_file():
        ref = json.loads(W18E_REF_OOF_JSON.read_text())
        max_err = 0.0
        for mode in ("noref", "twins", "nolib"):
            for k, msk in masks.items():
                r_b = ref["fixed_grid"]["w_0.35"][mode][k]["base"]
                r_c = ref["fixed_grid"]["w_0.35"][mode][k]["cand"]
                v_b = float(rr_0501[mode][msk].mean())
                v_c = float(rr_w18e[mode][msk].mean())
                max_err = max(max_err, abs(v_b - r_b), abs(v_c - r_c))
        log(f"[data_loader] Loaded dev04 bundle in {time.monotonic() - t0:.1f}s | Exact 1e-12 parity vs w18e_keep1_idf: max_abs_diff = {max_err:.3e}")
        if max_err > 1e-12:
            raise AssertionError(f"Baseline mismatch vs eval_keep1_idf_oof.json: max_abs_diff={max_err:.3e}")
    else:
        log(f"[data_loader] Loaded dev04 bundle in {time.monotonic() - t0:.1f}s")

    return {
        "mols": mols,
        "n_mol": n_mol,
        "masks": masks,
        "sl_full": sl_full,
        "scans_df": scans_df,
        "signals_sl": signals_sl,
        "sl_is_annotated": sl_is_annotated,
        "ppm_u16": ppm_u16,
        "ppm_u3": ppm_u3,
        "idf_pots": idf_pots,
        "sp_0500_lse": sp_0500_lse,
        "sp_fiora_base": sp_fiora_base,
        "ds_tables": ds_tables,
        "rr_0501": rr_0501,
        "rr_w18e": rr_w18e,
        "w_ship": w_ship,
    }


def paired_ci(cand: np.ndarray, base: np.ndarray, mask: np.ndarray, seed: int = 20261212) -> dict[str, Any]:
    d = cand[mask] - base[mask]
    n = len(d)
    if n == 0:
        return {"n": 0, "base": 0.0, "cand": 0.0, "delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "wins": 0, "losses": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(2000, n))
    boots = d[idx].mean(axis=1)
    return {
        "n": int(n),
        "base": float(base[mask].mean()),
        "cand": float(cand[mask].mean()),
        "delta": float(d.mean()),
        "ci_lo": float(np.quantile(boots, 0.025)),
        "ci_hi": float(np.quantile(boots, 0.975)),
        "wins": int((d > 1e-12).sum()),
        "losses": int((d < -1e-12).sum()),
    }
