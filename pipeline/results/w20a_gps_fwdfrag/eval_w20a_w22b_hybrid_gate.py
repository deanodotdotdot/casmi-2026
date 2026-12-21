#!/usr/bin/env python3
"""0-CU Strict Gate Check for Wave 20A (`w20a-gps-fwdfrag`):
  - Pure `merge204060` vs Option-3 Hybrid CE (`Head 1 merge204060` + `Head 2 native`)
  - Strictly on top of BOTH `0.501` (`w18_0500_lse_fiora_v2`) AND `0.501 + w22b_libguard` (`a4b_dem_b2_s25_t95`)
  - Strict nested 5-fold OOF `dev04_cube` (`timsbench` 100% zero-shot) + coupled `boardsim_ac dev_2_3 m7_probes`
  - Checks `Enveda noref/twins/nolib`, `TIMS Bench noref/twins/nolib`, `Public NP`, `GNPS`, `dev_0_4`, and
    all 5 `boardsim_ac` strata (`C1, C2A, C2B, C3A, C3B`) with 95% cluster-bootstrap CIs.
  - ZERO GPU compute. ZERO CASMI / `sealed_1_3` / `final_slice_t1.txt` reads.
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

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.evaluation.orthogonal_scorecard import DEV_DATASET_HASHES, DEV_FOLDS, KEY_COLS  # noqa: E402
from pipeline.fiora_timstof.prod_scorer import blend_fiora_into_glacier_slot  # noqa: E402
from pipeline.isomer_rank import batch_delta_net as BDN  # noqa: E402
from pipeline.isomer_rank import combiner as rank_combiner  # noqa: E402
from pipeline.isomer_rank import idf_modcos_ana as IMA  # noqa: E402
from pipeline.isomer_rank import score as rank_score  # noqa: E402
from pipeline.isomer_rank import scorers as rank_scorers  # noqa: E402
from pipeline.isomer_rank import spectral_combiner_v2 as scv2  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.track1a_library_v2.t1a_v2_cube_hook import apply_t1a_v2_library  # noqa: E402
from pipeline.results.w15_ma1a_combiner_v2.eval_ma1a_combiner_v2 import _zscore_per_mol  # noqa: E402
from pipeline.results.w15_ma1a_lite.w13c1_blend_hook import read_board_manifest  # noqa: E402
from pipeline.results.w18_c2a_full16_w13c1.eval_up16_pooling import (  # noqa: E402
    PoolPolicy,
    pool_per_scan_scores,
    reconstruct_anacross_per_scan,
)
from pipeline.results.w20a_gps_fwdfrag.eval_w20a_4way_fusion import (  # noqa: E402
    _apply_post_bdn_keep1_signal,
    _select_nested_oof_family,
    _z_weighted_combo,
)
from pipeline.results.w20a_gps_fwdfrag.eval_w20a_dev04_boardsim import (  # noqa: E402
    FIORA_SCORES_PQ,
    FIORA_V2_ALPHA_0501,
    FIORA_V2_COL_0501,
    FIORA_V2_FILL_NA_K_0501,
    M7_PROBES_JSON,
    UP16_PACK_DIR,
    UP16_SCORED_DIR,
    _guard,
    blend_glacier_fiora_gps_slot,
    build_lse_sp,
    paired_ci,
)

# Exact production Wave 22B `a4b_dem_b2_s25_t95` constants (verified vs main @ fd92df62)
W22B_BASE_BONUS = 2.0
W22B_SLOPE = 25.0
W22B_LOCK_CUTOFF = 0.95

_G: dict[str, Any] = {}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def apply_w22b_libguard(
    tot_post: np.ndarray,
    lib_m: np.ndarray | None,
    cut_m: float | np.ndarray,
    *,
    mode: str,
) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
    """Exact bit-for-bit replica of `library_match.py::order_with_promotion_guard(a4b_dem_b2_s25_t95)`."""
    if mode == "nolib" or lib_m is None or len(tot_post) == 0:
        return tot_post, lib_m, cut_m
    tot_arr = np.asarray(tot_post, dtype=np.float64)
    tot_clean = np.nan_to_num(tot_arr, nan=-1e9)
    lib_arr = np.asarray(lib_m, dtype=np.float64)
    cut_arr = (
        np.full(len(tot_arr), float(cut_m), dtype=np.float64)
        if np.ndim(cut_m) == 0
        else np.asarray(cut_m, dtype=np.float64)
    )
    raw_prom = np.isfinite(lib_arr) & (lib_arr >= cut_arr)
    if not raw_prom.any():
        return tot_arr, None, cut_m
    hard_mask = raw_prom & (lib_arr >= W22B_LOCK_CUTOFF)
    soft_mask = raw_prom & (~hard_mask)
    bonus = np.where(
        soft_mask,
        W22B_BASE_BONUS + W22B_SLOPE * np.maximum(0.0, np.nan_to_num(lib_arr, nan=0.0) - cut_arr),
        0.0,
    )
    eff_score = np.where(soft_mask, tot_clean + bonus, tot_arr)
    hard_lib = np.where(hard_mask, lib_arr, np.nan)
    return eff_score, hard_lib, cut_arr


def _boardsim_worker(arm_name: str):
    t_a = time.monotonic()
    sh = _G
    spec = sh["arm_specs"][arm_name]
    lut_base = spec["sp_lut"]
    use_w22b = bool(spec["use_w22b"])
    k1_sig_lut = spec.get("keep1_sig_lut")
    k1_w = float(spec.get("keep1_w", 0.0))

    prior_lut = sh["prior_lut"]
    bctx = sh["bctx"]
    boards = sh["boards"]
    spec_now13 = sh["spec_now13"]
    bdn_pairs = sh["bdn_pairs"]
    orig_prep = sh["orig_prep"]
    orig_bdn = BDN.apply_batch_delta_network
    orig_order = rank_score.order
    base_prep_cache = sh["base_prep_cache"]
    arm_cache: dict = {}
    order_active = [False]
    r1_flips_cnt = [0]

    def wrapped_prep(c_ctx, ds, mid, stratum, sp_spec, **kw):
        k = (str(ds), str(mid), str(stratum))
        hit = arm_cache.get(k)
        if hit is not None:
            return hit
        df0, excl = base_prep_cache[k]
        mb = lut_base.get((str(ds), str(mid)))
        if df0.empty or not mb:
            arm_cache[k] = (df0, excl)
            return df0, excl
        sl_idx = np.flatnonzero(df0["in_shortlist"].to_numpy(dtype=bool))
        if len(sl_idx) == 0:
            arm_cache[k] = (df0, excl)
            return df0, excl
        ks_l = df0["key"].astype(str).to_numpy()[sl_idx]
        sp_b = df0["sp_all"].to_numpy(dtype=np.float64).copy()
        tot_b = df0["tot_base"].to_numpy(dtype=np.float64).copy()
        for j, kk in enumerate(ks_l):
            if kk in mb:
                v = mb[kk]
                idx = sl_idx[j]
                tot_b[idx] += v - sp_b[idx]
                sp_b[idx] = v
        df = df0.copy()
        df["sp_all"] = sp_b
        df["tot_base"] = tot_b
        df["sp_plus_f"] = sp_b + df["formula"].to_numpy(dtype=np.float64)
        arm_cache[k] = (df, excl)
        return df, excl

    def wrapped_bdn(*, mol_arr, n_mol, mol_ids, tot, frank, keys, smiles, formula_key, spectra, lib_sim, lib_cut, batch_ids, config, precomputed_batch_pairs):
        order_active[0] = False
        tot_post, info = orig_bdn(
            mol_arr=mol_arr, n_mol=n_mol, mol_ids=mol_ids, tot=tot, frank=frank, keys=keys,
            smiles=smiles, formula_key=formula_key, spectra=spectra, lib_sim=lib_sim, lib_cut=lib_cut,
            batch_ids=batch_ids, config=config, precomputed_batch_pairs=precomputed_batch_pairs,
        )
        tot_out = tot_post
        if k1_sig_lut is not None and k1_w > 0.0:
            tot_out = tot_post.copy()
            order_m = np.argsort(mol_arr, kind="mergesort")
            bounds = np.searchsorted(mol_arr[order_m], np.arange(n_mol + 1))
            for mi in range(n_mol):
                rows = order_m[bounds[mi]:bounds[mi + 1]]
                if len(rows) < 2:
                    continue
                ds_s, mid_s = str(mol_ids[mi]).split(":", 1)
                pm = prior_lut.get((ds_s, mid_s))
                sm = k1_sig_lut.get((ds_s, mid_s))
                if not pm or not sm:
                    continue
                rk = keys[rows]
                sl_local = [j for j, kk in enumerate(rk) if str(kk) in pm]
                if len(sl_local) < 2:
                    continue
                sl_rows = rows[np.asarray(sl_local, dtype=np.int64)]
                pr_s = np.array([pm[str(keys[r])] for r in sl_rows], dtype=np.float64)
                sv = np.array([sm.get(str(keys[r]), np.nan) for r in sl_rows], dtype=np.float64)
                tb_sl = tot_out[sl_rows]
                if np.isfinite(tb_sl).all() and np.isfinite(sv).all():
                    sp_b = tb_sl - pr_s
                    sd_b = float(np.std(sp_b))
                    sd_s = float(np.std(sv))
                    if sd_b > 1e-12 and sd_s > 1e-12:
                        mu_b = float(np.mean(sp_b))
                        comb = (sp_b - mu_b) / sd_b + k1_w * ((sv - float(np.mean(sv))) / sd_s)
                        sd_c = float(np.std(comb))
                        if sd_c > 1e-12:
                            sp_new = mu_b + (comb - float(np.mean(comb))) * (sd_b / sd_c)
                            tc_sl = tb_sl + (sp_new - sp_b)
                            proj, _ = IMA.apply_keep1_projection(tb_sl, tc_sl, frank[sl_rows], row_order=sl_rows)
                            i0_b = int(np.lexsort((sl_rows, frank[sl_rows], -tb_sl))[0])
                            i0_e = int(np.lexsort((sl_rows, frank[sl_rows], -proj))[0])
                            if i0_b != i0_e:
                                r1_flips_cnt[0] += 1
                            tot_out[sl_rows] = proj
        order_active[0] = use_w22b
        return tot_out, info

    def wrapped_order(mol, score, formula_rank, library=None, cutoff=rank_score.CUTOFF, shortlisted=None, first=None, library_tie_band=0.0):
        if (not order_active[0]) or (library is None):
            return orig_order(mol, score, formula_rank, library=library, cutoff=cutoff, shortlisted=shortlisted, first=first, library_tie_band=library_tie_band)
        eff_score, hard_lib, cut_arr = apply_w22b_libguard(score, library, cutoff, mode="guarded")
        return orig_order(mol, eff_score, formula_rank, library=hard_lib, cutoff=cut_arr, shortlisted=shortlisted, first=first, library_tie_band=library_tie_band)

    bctx._prob_cache.clear()
    BAC._prepare_molecule_stage1_stage2 = wrapped_prep
    BDN.apply_batch_delta_network = wrapped_bdn
    rank_score.order = wrapped_order
    try:
        res = BAC.evaluate_profile_across_boards(
            bctx, boards, replace(spec_now13, name=arm_name), precomputed_bdn_pairs=bdn_pairs,
        )
    finally:
        BAC._prepare_molecule_stage1_stage2 = orig_prep
        BDN.apply_batch_delta_network = orig_bdn
        rank_score.order = orig_order
        bctx._prob_cache.clear()
    return arm_name, res, r1_flips_cnt[0], time.monotonic() - t_a


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="0-CU Wave 20A Hybrid CE + w22b_libguard gate check.")
    ap.add_argument("--m204060", type=Path, default=OUT / "w20a_gps_fwdfrag" / "colab_out" / "full" / "dev04_scores_full_best_m204060.parquet")
    ap.add_argument("--native", type=Path, default=OUT / "w20a_gps_fwdfrag" / "colab_out" / "full" / "dev04_scores_full_best.parquet")
    ap.add_argument("--out", type=Path, default=ROOT / "pipeline" / "results" / "w20a_gps_fwdfrag" / "eval_ep30_w22b_hybrid_gate.json")
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    _guard(args.m204060)
    _guard(args.native)
    dev_ds = sorted(DEV_DATASET_HASHES.keys())
    DC.assert_no_casmi(dev_ds)
    ds_filt = [("dataset", "in", dev_ds)]

    mols = pq.read_table(
        INPUTS / "dev04_cube" / "molecules.parquet",
        filters=[("is_dev04", "==", True), ("fold", "in", list(DEV_FOLDS)), ("dataset", "in", dev_ds)],
    ).to_pandas().reset_index(drop=True)
    mols["mol_idx"] = np.arange(len(mols), dtype=np.int32)
    n_mol = len(mols)
    ds_mols = mols["dataset"].astype(str).to_numpy()
    folds = mols["fold"].astype(str).to_numpy()
    mids_all = mols["molecule_id"].astype(str).tolist()
    want_mids = set(mids_all)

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

    cols_gps = ["u16_s_exact_hyb", "u16_s_exact_ent", "u16_s_rearr_hyb", "u16_s_rearr_ent", "u16_s_joint", "u16_s_joint_ent"]
    gps_m = pq.read_table(args.m204060, columns=[*KEY_COLS, *cols_gps]).to_pandas().rename(columns={c: f"m_{c}" for c in cols_gps})
    gps_n = pq.read_table(args.native, columns=[*KEY_COLS, *cols_gps]).to_pandas().rename(columns={c: f"n_{c}" for c in cols_gps})
    fio_df = pq.read_table(FIORA_SCORES_PQ, columns=[*KEY_COLS, FIORA_V2_COL_0501]).to_pandas()
    sl_m = (
        sl_df[[*KEY_COLS]]
        .merge(gps_m, on=list(KEY_COLS), how="left", validate="one_to_one")
        .merge(gps_n, on=list(KEY_COLS), how="left", validate="one_to_one")
        .merge(fio_df, on=list(KEY_COLS), how="left", validate="one_to_one")
    )

    base = pq.read_table(INPUTS / "dev04_cube" / "base_candidates.parquet", filters=ds_filt).to_pandas()
    base = base[base["molecule_id"].astype(str).isin(want_mids)].reset_index(drop=True)
    ch_rk = pq.read_table(INPUTS / "dev04_cube" / "channels" / "ranker_ens4.parquet", filters=ds_filt).to_pandas()
    ch_ic = pq.read_table(INPUTS / "dev04_cube" / "channels" / "iceberg_backfill.parquet", filters=ds_filt).to_pandas()
    base = base.merge(ch_rk[[*KEY_COLS, "cos_ens4_zscore_mean"]], on=list(KEY_COLS), how="left", validate="one_to_one")
    sl_full = sl_df.merge(
        base[[*KEY_COLS, "formula_rank", "prior", "formula_llr_fix3", "raw_frag_v2", "raw_loss_v2", "raw_ana"]],
        on=list(KEY_COLS), how="left", validate="one_to_one",
    ).merge(ch_ic[[*KEY_COLS, "iceberg_hybrid"]], on=list(KEY_COLS), how="left", validate="one_to_one")
    s_mol = sl_full["mol_idx"].to_numpy(dtype=np.int64)
    ic_sl = sl_full["iceberg_hybrid"].to_numpy(dtype=np.float64)

    POL = {
        "u": PoolPolicy("u", adduct_tier="uniform"),
        "fe": PoolPolicy("fe", adduct_tier="formate_equal"),
        "l10": PoolPolicy("l10", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.10),
        "l15": PoolPolicy("l15", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.15),
        "l100": PoolPolicy("l100", adduct_tier="formate_equal", agg_mode="lse", lse_tau=1.00),
    }
    rk_v = rank_scorers.combine_checkpoint_cosines(
        [pool_per_scan_scores(ps_e4[k].to_numpy(np.float64), scans_df, mol_slices, n_cands, POL["l10"]) for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")],
        s_mol, mode="zscore_mean",
    )
    g2_v = pool_per_scan_scores(ps_g2["g2_hybrid"].to_numpy(np.float64), scans_df, mol_slices, n_cands, POL["u"])
    f1_v = pool_per_scan_scores(ps_fl["flare_v1"].to_numpy(np.float64), scans_df, mol_slices, n_cands, POL["l15"])
    f2_v = pool_per_scan_scores(ps_fl["flare_v2"].to_numpy(np.float64), scans_df, mol_slices, n_cands, POL["l10"])
    wh2 = pool_per_scan_scores(ps_w13["w13_h2"].to_numpy(np.float64), scans_df, mol_slices, n_cands, POL["fe"])
    wh1 = pool_per_scan_scores(ps_w13["w13_h1"].to_numpy(np.float64), scans_df, mol_slices, n_cands, POL["fe"])
    ana_v = pool_per_scan_scores(ana_arr, scans_df, mol_slices, n_cands, POL["l100"])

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
    sp_kw = dict(
        rk_v=rk_v, f1_v=f1_v, f2_v=f2_v, ic_sl=ic_sl,
        zh2=_zscore_per_mol(wh2, s_mol, n_mol), zh1=_zscore_per_mol(wh1, s_mol, n_mol),
        fla_sl=fla_sl, ana_pot=np.where(np.isfinite(ana_v), ana_v, 0.0), ana_cov=np.isfinite(ana_v),
        s_mol=s_mol, n_mol=n_mol, cv2_ship=cv2_ship, b_w=b_w, c_w=c_w, regimes=regimes,
    )
    short_all = np.arange(n_cands, dtype=np.int64)

    fio_h = sl_m[FIORA_V2_COL_0501].to_numpy(np.float64)
    m_ex = sl_m["m_u16_s_exact_hyb"].to_numpy(np.float64)
    m_ee = sl_m["m_u16_s_exact_ent"].to_numpy(np.float64)
    m_re = sl_m["m_u16_s_rearr_hyb"].to_numpy(np.float64)
    m_r_e = sl_m["m_u16_s_rearr_ent"].to_numpy(np.float64)
    m_je = sl_m["m_u16_s_joint_ent"].to_numpy(np.float64)
    n_re = sl_m["n_u16_s_rearr_hyb"].to_numpy(np.float64)
    n_r_e = sl_m["n_u16_s_rearr_ent"].to_numpy(np.float64)
    h_je = 0.70 * m_ee + 0.30 * n_r_e

    m_z6040_e = _z_weighted_combo([(0.60, m_ee), (0.40, m_r_e)], s_mol, n_mol)
    h_z6040_e = _z_weighted_combo([(0.60, m_ee), (0.40, n_r_e)], s_mol, n_mol)

    g2_0501, _ = blend_fiora_into_glacier_slot(g2_v, fio_h, s_mol, short_all, n_mol, FIORA_V2_ALPHA_0501, fill_na_k=FIORA_V2_FILL_NA_K_0501)
    sp_0501 = build_lse_sp(g2_0501, **sp_kw)

    # Candidate definitions: (pre_sp, keep1_sig_or_None, keep1_w)
    families: dict[str, list[str]] = {}
    arm_defs: dict[str, tuple[np.ndarray, np.ndarray | None, float]] = {}

    def _add(fam: str, nm: str, sp_a: np.ndarray, k1_sig: np.ndarray | None = None, k1_w: float = 0.0) -> None:
        families.setdefault(fam, []).append(nm)
        arm_defs[nm] = (sp_a, k1_sig, k1_w)

    # Pure merge204060 & Hybrid CE (Head 1 m204060 + Head 2 native) balanced 4-way arms
    for mode_tag, ex_h, ex_e, re_h, re_e, je_s, z_k1 in (
        ("m", m_ex, m_ee, m_re, m_r_e, m_je, m_z6040_e),
        ("h", m_ex, m_ee, n_re, n_r_e, h_je, h_z6040_e),
    ):
        for stag, wf, wex, wre, aex, are in (
            ("50_30_20", 0.50, 0.30, 0.20, ex_h, re_h),
            ("60_25_15", 0.60, 0.25, 0.15, ex_h, re_h),
            ("50_30_20_ent", 0.50, 0.30, 0.20, ex_e, re_e),
            ("60_25_15_ent", 0.60, 0.25, 0.15, ex_e, re_e),
        ):
            comb = _z_weighted_combo([(wf, fio_h), (wex, aex), (wre, are)], s_mol, n_mol)
            for alpha in (0.14, 0.16, 0.18, 0.20):
                g_b, _ = blend_fiora_into_glacier_slot(g2_v, comb, s_mol, short_all, n_mol, alpha, fill_na_k=True)
                _add(f"{mode_tag}_bal4", f"{mode_tag}_bal4_{stag}_a{alpha:.2f}", build_lse_sp(g_b, **sp_kw))
        for b in (0.06, 0.10, 0.14):
            g3, _ = blend_glacier_fiora_gps_slot(g2_0501, je_s, s_mol, n_mol, b, fill_na_k=True)
            _add(f"{mode_tag}_gslot", f"{mode_tag}_gslot_jnt_ent_b{b:.2f}", build_lse_sp(g3, **sp_kw))
        for kw in (0.15, 0.20):
            _add(f"{mode_tag}_keep1", f"{mode_tag}_keep1_z6040_ent_w{kw:.2f}", sp_0501, z_k1, kw)
            # Stacked bal4_50_30_20_a0.18 + keep1 and bal4_60_25_15_a0.18 + keep1
            _add(f"{mode_tag}_stack", f"{mode_tag}_bal4_50_30_20_a0.18_k1w{kw:.2f}", arm_defs[f"{mode_tag}_bal4_50_30_20_a0.18"][0], z_k1, kw)
            _add(f"{mode_tag}_stack", f"{mode_tag}_bal4_60_25_15_a0.18_k1w{kw:.2f}", arm_defs[f"{mode_tag}_bal4_60_25_15_a0.18"][0], z_k1, kw)

    _log(f"Evaluating {len(arm_defs)} arms on BOTH 0.501 and 0.501+w22b_libguard across dev04_cube (noref/twins/nolib)...")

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
    mid_to_idx = {mid: i for i, mid in enumerate(mids_all)}

    rr_0501 = {m: np.zeros(n_mol) for m in ("noref", "twins", "nolib")}
    rr_w22b = {m: np.zeros(n_mol) for m in ("noref", "twins", "nolib")}
    rr_on0501 = {nm: {m: np.zeros(n_mol) for m in ("noref", "twins", "nolib")} for nm in arm_defs}
    rr_onw22b = {nm: {m: np.zeros(n_mol) for m in ("noref", "twins", "nolib")} for nm in arm_defs}
    keep1_flips = 0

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
        is_ans = sub["is_answer"].to_numpy(dtype=bool)
        molecules_ds = mol_meta_by_id.loc[mols_ds].reset_index(drop=True)
        gidx = np.array([mid_to_idx[m] for m in mols_ds], dtype=np.int64)
        mol_s = mol_arr_ds[short_ds]
        ord_s = np.argsort(mol_s, kind="stable")
        ms_ord = mol_s[ord_s]
        cuts = np.flatnonzero(np.r_[True, ms_ord[1:] != ms_ord[:-1], True]) if len(ms_ord) else np.zeros(1, np.int64)
        prior_ds_sl = np.nan_to_num(prior_full[ds_idx[short_ds]], nan=0.0)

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

            bdn_cache: dict[int, tuple[np.ndarray, Any, Any]] = {}

            def _get_bdn(sp_arr: np.ndarray):
                pid = id(sp_arr)
                hit = bdn_cache.get(pid)
                if hit is not None:
                    return hit
                tot = tot_non_sl.copy()
                tot[short_ds] = pf_fla_sl + sp_arr[sl_pos_ds]
                ctx_bdn = dict(
                    ctx_tmp, tot=tot,
                    lib_sim=(None if lib_v is None else lib_v.copy()),
                    lib_cut=(cut_v.copy() if isinstance(cut_v, np.ndarray) else cut_v),
                )
                out = BDN.cube_hook_recommended(ds, ctx_bdn)
                bdn_cache[pid] = out
                return out

            tp1, lm1, cm1 = _get_bdn(sp_0501)
            _, r0 = J._eval_mrr_fast(mol_arr_ds, len(mols_ds), tp1, frank, is_ans, lib_arr=lm1, cutoff=cm1)
            rr_0501[mode][gidx] = np.nan_to_num(r0, nan=0.0)
            tp1_g, lm1_g, cm1_g = apply_w22b_libguard(tp1, lm1, cm1, mode=mode)
            _, r0g = J._eval_mrr_fast(mol_arr_ds, len(mols_ds), tp1_g, frank, is_ans, lib_arr=lm1_g, cutoff=cm1_g)
            rr_w22b[mode][gidx] = np.nan_to_num(r0g, nan=0.0)

            for nm, (sp_arr, k1_sig, k1_w) in arm_defs.items():
                tp, lm, cm = _get_bdn(sp_arr)
                if k1_sig is not None and k1_w > 0.0:
                    tp, fl = _apply_post_bdn_keep1_signal(tp, short_ds, mol_s, ord_s, cuts, frank, prior_ds_sl, k1_sig[sl_pos_ds], k1_w)
                    keep1_flips += fl
                _, rv = J._eval_mrr_fast(mol_arr_ds, len(mols_ds), tp, frank, is_ans, lib_arr=lm, cutoff=cm)
                rr_on0501[nm][mode][gidx] = np.nan_to_num(rv, nan=0.0)
                tpg, lmg, cmg = apply_w22b_libguard(tp, lm, cm, mode=mode)
                _, rvg = J._eval_mrr_fast(mol_arr_ds, len(mols_ds), tpg, frank, is_ans, lib_arr=lmg, cutoff=cmg)
                rr_onw22b[nm][mode][gidx] = np.nan_to_num(rvg, nan=0.0)

    masks = {
        "enveda_0_4": ds_mols == "enveda_natural_products",
        "timsbench": ds_mols == "timsbench_plant_standards",
        "public_np_0_4": ds_mols == "public_natural_products",
        "gnps_0_4": ds_mols == "gnps_timstof_stress",
        "dev_0_4": np.ones(n_mol, dtype=bool),
    }

    ref_w22b_vs_0501 = {
        mode: {dn: paired_ci(rr_w22b[mode], rr_0501[mode], m) for dn, m in masks.items()}
        for mode in ("noref", "twins", "nolib")
    }
    _log(
        f"dev04_cube done ({time.monotonic() - t0:.1f}s, keep1_flips={keep1_flips}) | "
        f"Verify w22b vs 0.501 noref: env={ref_w22b_vs_0501['noref']['enveda_0_4']['delta']:+.5f} "
        f"tb={ref_w22b_vs_0501['noref']['timsbench']['delta']:+.5f} "
        f"pnp={ref_w22b_vs_0501['noref']['public_np_0_4']['delta']:+.5f} "
        f"gnps={ref_w22b_vs_0501['noref']['gnps_0_4']['delta']:+.5f} "
        f"DEV={ref_w22b_vs_0501['noref']['dev_0_4']['delta']:+.5f}"
    )

    sum_on0501 = {
        nm: {mode: {dn: paired_ci(r[mode], rr_0501[mode], m) for dn, m in masks.items()} for mode in ("noref", "twins", "nolib")}
        for nm, r in rr_on0501.items()
    }
    sum_onw22b = {
        nm: {mode: {dn: paired_ci(r[mode], rr_w22b[mode], m) for dn, m in masks.items()} for mode in ("noref", "twins", "nolib")}
        for nm, r in rr_onw22b.items()
    }

    oof_on0501 = {
        fam: {
            "enveda_nonharm": _select_nested_oof_family(rr_0501, {nm: rr_on0501[nm] for nm in nms}, folds, masks, enveda_nonharm=True),
            "max_dev_oof": _select_nested_oof_family(rr_0501, {nm: rr_on0501[nm] for nm in nms}, folds, masks, enveda_nonharm=False),
        }
        for fam, nms in families.items()
    }
    oof_onw22b = {
        fam: {
            "enveda_nonharm": _select_nested_oof_family(rr_w22b, {nm: rr_onw22b[nm] for nm in nms}, folds, masks, enveda_nonharm=True),
            "max_dev_oof": _select_nested_oof_family(rr_w22b, {nm: rr_onw22b[nm] for nm in nms}, folds, masks, enveda_nonharm=False),
        }
        for fam, nms in families.items()
    }

    # Print arms with Enveda >= 0 & TIMS Bench >= 0 on 0.501+w22b (and on 0.501)
    for label, smap in (("ON 0.501 + w22b_libguard", sum_onw22b), ("ON 0.501", sum_on0501)):
        _log(f"--- {label}: arms with Enveda noref >= 0 AND TIMS Bench noref >= 0 ---")
        ok_arms = [
            nm for nm, o in smap.items()
            if o["noref"]["enveda_0_4"]["delta"] >= -1e-9 and o["noref"]["timsbench"]["delta"] >= -1e-9
        ]
        _log(f"  Count passing Enveda>=0 & TIMS>=0: {len(ok_arms)}/{len(smap)}")
        for nm in sorted(ok_arms, key=lambda x: smap[x]["noref"]["dev_0_4"]["delta"], reverse=True)[:15]:
            nr, tw, nl = smap[nm]["noref"], smap[nm]["twins"], smap[nm]["nolib"]
            _log(
                f"  PASS {nm:32s} | NR: env={nr['enveda_0_4']['delta']:+.5f} tb={nr['timsbench']['delta']:+.5f} "
                f"pnp={nr['public_np_0_4']['delta']:+.5f} gnps={nr['gnps_0_4']['delta']:+.5f} DEV={nr['dev_0_4']['delta']:+.5f} "
                f"| TW: env={tw['enveda_0_4']['delta']:+.5f} tb={tw['timsbench']['delta']:+.5f} "
                f"| NL: env={nl['enveda_0_4']['delta']:+.5f} tb={nl['timsbench']['delta']:+.5f}"
            )

    # Coupled boardsim_ac dev_2_3 m7_probes on BOTH 0.501 and 0.501+w22b_libguard!
    def _best_pass_w22b(prefix: str) -> str:
        cands = [nm for nm in arm_defs if nm.startswith(prefix)]
        ok = [
            nm for nm in cands
            if sum_onw22b[nm]["noref"]["enveda_0_4"]["delta"] >= -1e-9
            and sum_onw22b[nm]["noref"]["timsbench"]["delta"] >= -1e-9
        ]
        pool = ok if ok else cands
        return max(pool, key=lambda nm: sum_onw22b[nm]["noref"]["dev_0_4"]["delta"])

    pick_arms = sorted({
        "m_bal4_50_30_20_a0.18",
        "m_bal4_60_25_15_a0.18",
        "m_bal4_50_30_20_ent_a0.18",
        "h_bal4_50_30_20_a0.18",
        "h_bal4_60_25_15_a0.18",
        "h_bal4_50_30_20_ent_a0.18",
        "h_bal4_60_25_15_ent_a0.18",
        "m_gslot_jnt_ent_b0.14",
        "h_gslot_jnt_ent_b0.14",
        "m_keep1_z6040_ent_w0.20",
        "h_keep1_z6040_ent_w0.20",
        "m_bal4_50_30_20_a0.18_k1w0.20",
        "h_bal4_50_30_20_a0.18_k1w0.20",
        "h_bal4_60_25_15_a0.18_k1w0.20",
        _best_pass_w22b("m_bal4_"),
        _best_pass_w22b("h_bal4_"),
        _best_pass_w22b("m_bal4_50_30_20_a"),
        _best_pass_w22b("h_bal4_50_30_20_a"),
        _best_pass_w22b("h_bal4_60_25_15_a"),
    })
    _log(f"Running coupled boardsim_ac dev_2_3 on {len(pick_arms)} arms across BOTH 0.501 and 0.501+w22b_libguard...")

    m7_data = json.loads(M7_PROBES_JSON.read_text())
    weight_presets = {**BAC.BOARD_WEIGHT_PRESETS, "m7_probes": m7_data["weights"]}
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest_bs = BAD.filter_manifest_by_split(read_board_manifest(), split="dev_2_3", sealed_confirm_locked=False)
    boards = BAC.sample_virtual_boards(manifest_bs, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
    bctx = BAC.BoardSimContext(
        manifest_bs, cube_dir=INPUTS / "dev04_cube", cache_dir=BAC.DEFAULT_CACHE_DIR,
        load_reach=True, load_bdn=True, log=lambda *_: None,
    )
    prim_pairs = set(bctx.mol_cands.keys())
    sl_prim_idx = np.flatnonzero([((str(d), str(m)) in prim_pairs) for d, m in zip(sl_full["dataset"], sl_full["molecule_id"])])
    sl_prim = sl_full.iloc[sl_prim_idx][["dataset", "molecule_id", "key"]].reset_index(drop=True)

    lut_cache: dict[int, dict[tuple[str, str], dict[str, float]]] = {}

    def _build_lut(arr: np.ndarray) -> dict[tuple[str, str], dict[str, float]]:
        pid = id(arr)
        if pid in lut_cache:
            return lut_cache[pid]
        lk: dict[tuple[str, str], dict[str, float]] = {}
        tmp_df = sl_prim.assign(v=arr[sl_prim_idx])
        for (ds_k, mid_k), grp in tmp_df.groupby(["dataset", "molecule_id"], sort=False):
            lk[(str(ds_k), str(mid_k))] = dict(zip(grp["key"].astype(str), grp["v"].to_numpy(np.float64)))
        lut_cache[pid] = lk
        return lk

    lut_0501 = _build_lut(sp_0501)
    prior_lut = _build_lut(np.nan_to_num(sl_full["prior"].to_numpy(np.float64), nan=0.0))

    arm_specs: dict[str, dict[str, Any]] = {
        "base_0501": {"sp_lut": lut_0501, "use_w22b": False},
        "base_0501_w22b": {"sp_lut": lut_0501, "use_w22b": True},
    }
    for nm in pick_arms:
        sp_arr, k1_sig, k1_w = arm_defs[nm]
        sp_l = _build_lut(sp_arr)
        k1_l = _build_lut(k1_sig) if (k1_sig is not None and k1_w > 0.0) else None
        arm_specs[f"{nm}__onw22b"] = {"sp_lut": sp_l, "use_w22b": True, "keep1_sig_lut": k1_l, "keep1_w": k1_w}
        if nm in ("h_bal4_50_30_20_a0.18", "h_bal4_60_25_15_a0.18", "h_bal4_50_30_20_ent_a0.18", "m_bal4_60_25_15_a0.18", "h_keep1_z6040_ent_w0.20", "h_bal4_50_30_20_a0.18_k1w0.20", _best_pass_w22b("h_bal4_")):
            arm_specs[f"{nm}__on0501"] = {"sp_lut": sp_l, "use_w22b": False, "keep1_sig_lut": k1_l, "keep1_w": k1_w}

    spec_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    spec_now13 = replace(spec_0492, subformula_ranker_weight=0.0)
    bdn_pairs: dict = {}
    orig_prep = BAC._prepare_molecule_stage1_stage2
    base_prep_cache: dict = {}

    def _cached_raw_prep(c_ctx, ds, mid, stratum, sp_spec, **kw):
        k = (str(ds), str(mid), str(stratum))
        if k not in base_prep_cache:
            base_prep_cache[k] = orig_prep(c_ctx, ds, mid, stratum, spec_now13, tau_cluster=kw.get("tau_cluster"), same_murcko_dmw_da=kw.get("same_murcko_dmw_da"))
        return base_prep_cache[k]

    BAC._prepare_molecule_stage1_stage2 = _cached_raw_prep
    try:
        BAC.evaluate_profile_across_boards(bctx, boards, replace(spec_now13, name="_warmup"), precomputed_bdn_pairs=bdn_pairs)
    finally:
        BAC._prepare_molecule_stage1_stage2 = orig_prep
        bctx._prob_cache.clear()

    global _G
    _G = {
        "arm_specs": arm_specs, "prior_lut": prior_lut,
        "bctx": bctx, "boards": boards, "spec_now13": spec_now13,
        "bdn_pairs": bdn_pairs, "orig_prep": orig_prep, "base_prep_cache": base_prep_cache,
    }
    res_by_arm: dict[str, Any] = {}
    r1_flips_bs: dict[str, int] = {}
    n_proc = min(len(arm_specs), 12)
    with mp.get_context("fork").Pool(processes=n_proc) as pool:
        for arm_name, res_a, r1f, sec_a in pool.imap_unordered(_boardsim_worker, list(arm_specs.keys())):
            res_by_arm[arm_name] = res_a
            r1_flips_bs[arm_name] = int(r1f)
            _log(f"  boardsim {arm_name:40s} done ({sec_a:.1f}s, k1_r1_flips={r1f})")

    def _pair(c, b):
        cmp = BAC.compare_profiles(c, b, n_boot=2000, seed=BAC.BASE_SEED)
        m7c = BAC.compute_expected_board_mrr(c, b, weight_presets=weight_presets, n_boot=2000, seed=BAC.BASE_SEED)
        return {"m7_probes": m7c["presets"]["m7_probes"], "default": m7c["presets"]["default"], "by_stratum": cmp["by_stratum"]}

    bs_ref_w22b_vs_0501 = _pair(res_by_arm["base_0501_w22b"], res_by_arm["base_0501"])
    bs_vs_w22b: dict[str, Any] = {}
    bs_vs_0501: dict[str, Any] = {}
    for nm, spc in arm_specs.items():
        if nm.startswith("base_"):
            continue
        if spc["use_w22b"]:
            bs_vs_w22b[nm] = _pair(res_by_arm[nm], res_by_arm["base_0501_w22b"])
        else:
            bs_vs_0501[nm] = _pair(res_by_arm[nm], res_by_arm["base_0501"])

    m7r = bs_ref_w22b_vs_0501["m7_probes"]
    _log(f"Verify boardsim w22b vs 0.501: m7={m7r['delta']:+.5f} [{m7r['ci_lo']:+.5f},{m7r['ci_hi']:+.5f}]")
    _log("=== BOARDSIM_AC DEV_2_3 m7_probes VS 0.501+w22b_libguard ===")
    for nm, o in sorted(bs_vs_w22b.items(), key=lambda kv: kv[1]["m7_probes"]["delta"], reverse=True):
        m7 = o["m7_probes"]; bs = o["by_stratum"]
        aname = nm.replace("__onw22b", "")
        nr = sum_onw22b[aname]["noref"]
        _log(
            f"  {aname:32s}: m7={m7['delta']:+.5f} [{m7['ci_lo']:+.5f},{m7['ci_hi']:+.5f}] | "
            f"C1={bs['Class1_twins']['delta']:+.5f} C2A={bs['Class2A_coconut']['delta']:+.5f} "
            f"C2B={bs['Class2B_unannot']['delta']:+.5f} C3A={bs['Class3A_1hop']['delta']:+.5f} C3B={bs['Class3B_cluster']['delta']:+.5f} | "
            f"dev04 NR env={nr['enveda_0_4']['delta']:+.5f} tb={nr['timsbench']['delta']:+.5f} DEV={nr['dev_0_4']['delta']:+.5f}"
        )
    _log("=== BOARDSIM_AC DEV_2_3 m7_probes VS 0.501 ===")
    for nm, o in sorted(bs_vs_0501.items(), key=lambda kv: kv[1]["m7_probes"]["delta"], reverse=True):
        m7 = o["m7_probes"]; bs = o["by_stratum"]
        aname = nm.replace("__on0501", "")
        nr = sum_on0501[aname]["noref"]
        _log(
            f"  {aname:32s}: m7={m7['delta']:+.5f} [{m7['ci_lo']:+.5f},{m7['ci_hi']:+.5f}] | "
            f"C1={bs['Class1_twins']['delta']:+.5f} C2A={bs['Class2A_coconut']['delta']:+.5f} "
            f"C2B={bs['Class2B_unannot']['delta']:+.5f} | "
            f"dev04 NR env={nr['enveda_0_4']['delta']:+.5f} tb={nr['timsbench']['delta']:+.5f} DEV={nr['dev_0_4']['delta']:+.5f}"
        )

    report = {
        "schema_version": "w20a_w22b_hybrid_gate/v1",
        "casmi_files_read": 0,
        "sealed_1_3_files_read": 0,
        "keep1_dev04_rank1_flips": keep1_flips,
        "keep1_boardsim_rank1_flips": r1_flips_bs,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "ref_w22b_vs_0501_dev04": ref_w22b_vs_0501,
        "ref_w22b_vs_0501_boardsim": bs_ref_w22b_vs_0501,
        "oof_on0501": oof_on0501,
        "oof_onw22b": oof_onw22b,
        "all_arms_on0501": sum_on0501,
        "all_arms_onw22b": sum_onw22b,
        "boardsim_vs_w22b": bs_vs_w22b,
        "boardsim_vs_0501": bs_vs_0501,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n")
    _log(f"Wrote {args.out} in {report['elapsed_seconds']}s!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
