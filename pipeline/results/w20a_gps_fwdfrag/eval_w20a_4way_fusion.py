#!/usr/bin/env python3
"""0-CU strict nested 5-fold OOF dev04_cube + coupled boardsim_ac dev_2_3 evaluation of
Wave 20A balanced 4-way forward-physics fusion (`G2 + FIORA + GPS_ex + GPS_re`),
`u16_s_joint_ent`, Head 2 `u16_s_rearr_hyb`, and `KEEP1` (`H_top1 == 0.0000`) projections.

Strict locks:
  - DEV_DATASETS folds 0..4 only (`is_dev04 == True`): ZERO CASMI, ZERO `sealed_1_3`, ZERO `final_slice_t1.txt`.
  - `timsbench` 100% zero-shot in all OOF selections.
  - All blends strictly variance-locked (`stdR == 1.0`, `0%` prior shrinkage, `weight >= 0`), evaluated
    strictly on top of `0.501` (`w18_0500_lse_fiora_v2`) and `w18e` (`0.501 + KEEP1 IDF`).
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
from pipeline.isomer_rank import scorers as rank_scorers  # noqa: E402
from pipeline.isomer_rank import spectral_combiner_v2 as scv2  # noqa: E402
from pipeline.orth_anacross import prod_scorer as PS  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.track1a_library_v2.t1a_v2_cube_hook import apply_t1a_v2_library  # noqa: E402
from pipeline.results.w15_ma1a_combiner_v2.eval_ma1a_combiner_v2 import _zscore_per_mol  # noqa: E402
from pipeline.results.w15_ma1a_lite.w13c1_blend_hook import read_board_manifest  # noqa: E402
from pipeline.results.w18_c2a_full16_w13c1.eval_up16_pooling import (  # noqa: E402
    PoolPolicy,
    pool_per_scan_scores,
    reconstruct_anacross_per_scan,
)
from pipeline.results.w20a_gps_fwdfrag.eval_w20a_dev04_boardsim import (  # noqa: E402
    FIORA_SCORES_PQ,
    FIORA_V2_ALPHA_0501,
    FIORA_V2_COL_0501,
    FIORA_V2_FILL_NA_K_0501,
    IDF_POOL01_NPZ,
    M7_PROBES_JSON,
    UP16_PACK_DIR,
    UP16_SCORED_DIR,
    W18E_IDF_SIG,
    W18E_IDF_WEIGHT,
    _apply_post_bdn_keep1_idf,
    _guard,
    blend_glacier_fiora_gps_slot,
    blend_variance_locked_additive,
    build_lse_sp,
    paired_ci,
)

_BS_G: dict[str, Any] = {}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _z_weighted_combo(
    parts: list[tuple[float, np.ndarray]],
    s_mol: np.ndarray,
    n_mol: int,
) -> np.ndarray:
    """Per-molecule z-scored positive linear combination (all weights >= 0, NaN-safe),
    rescaled back to the primary reference signal's per-molecule `(mean, std)` so `fill_na_k=True`
    backfills on GLACIER-absent `[M+Na]+`/`[M+K]+` molecules keep exact `[0, 1]` cosine scale!"""
    out = np.zeros(len(s_mol), dtype=np.float64)
    w_tot = np.zeros(len(s_mol), dtype=np.float64)
    ref_arr = parts[0][1]
    for w, arr in parts:
        if w <= 0.0:
            continue
        z = _zscore_per_mol(arr, s_mol, n_mol)
        fin = np.isfinite(z)
        out = np.where(fin, out + w * z, out)
        w_tot = np.where(fin, w_tot + w, w_tot)
    comb = np.where(w_tot > 0.0, out / np.maximum(w_tot, 1e-12), np.nan)
    # Match per-molecule (mean, std) of reference signal (e.g., FIORA v2) so backfill scale never explodes
    res = comb.copy()
    order = np.argsort(s_mol, kind="mergesort")
    m_sorted = s_mol[order]
    starts = np.searchsorted(m_sorted, np.arange(n_mol))
    ends = np.r_[starts[1:], len(m_sorted)]
    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        if b - a < 2:
            continue
        rows = order[a:b]
        cv = comb[rows]
        fin = np.isfinite(cv)
        if fin.sum() < 2:
            continue
        sd_c = float(np.std(cv[fin]))
        if sd_c <= 1e-12:
            continue
        rv = ref_arr[rows]
        rfin = np.isfinite(rv)
        if rfin.sum() >= 2 and float(np.std(rv[rfin])) > 1e-12:
            mu_r = float(np.mean(rv[rfin]))
            sd_r = float(np.std(rv[rfin]))
        else:
            mu_r, sd_r = 0.25, 0.15
        res[rows[fin]] = mu_r + (cv[fin] - float(np.mean(cv[fin]))) * (sd_r / sd_c)
    return res


def _apply_post_bdn_keep1_signal(
    tot_post: np.ndarray,
    short_ds: np.ndarray,
    mol_s: np.ndarray,
    ord_s: np.ndarray,
    cuts: np.ndarray,
    frank: np.ndarray,
    prior_ds_sl: np.ndarray,
    sig_ds: np.ndarray,
    weight: float,
) -> tuple[np.ndarray, int]:
    """Post-BDN variance-locked additive signal under strict KEEP1 (`H_top1 == 0.0000`, 0 Rank-1 flips)."""
    if weight <= 0.0:
        return tot_post.copy(), 0
    tot_eval = tot_post.copy()
    r1_flips = 0
    for a, b in zip(cuts[:-1], cuts[1:]):
        loc = ord_s[a:b]
        if len(loc) < 2:
            continue
        g_rows = short_ds[loc]
        tb = tot_post[g_rows]
        sv = sig_ds[loc]
        if not (np.isfinite(tb).all() and np.isfinite(sv).all()):
            continue
        sp_b = tb - prior_ds_sl[loc]
        sd_b = float(np.std(sp_b))
        sd_s = float(np.std(sv))
        if sd_b <= 1e-12 or sd_s <= 1e-12:
            continue
        mu_b = float(np.mean(sp_b))
        zb = (sp_b - mu_b) / sd_b
        zs = (sv - float(np.mean(sv))) / sd_s
        comb = zb + weight * zs
        sd_c = float(np.std(comb))
        if sd_c <= 1e-12:
            continue
        sp_new = mu_b + (comb - float(np.mean(comb))) * (sd_b / sd_c)
        tc = tb + (sp_new - sp_b)
        proj, _ = IMA.apply_keep1_projection(tb, tc, frank[g_rows], row_order=g_rows)
        tot_eval[g_rows] = proj
        i0_b = int(np.lexsort((g_rows, frank[g_rows], -tb))[0])
        i0_e = int(np.lexsort((g_rows, frank[g_rows], -proj))[0])
        if i0_b != i0_e:
            r1_flips += 1
    return tot_eval, r1_flips


def _select_nested_oof_family(
    rr_base: dict[str, np.ndarray],
    rr_arms: dict[str, dict[str, np.ndarray]],
    folds: np.ndarray,
    masks: dict[str, np.ndarray],
    *,
    enveda_nonharm: bool,
) -> dict[str, Any]:
    """Strict nested 5-fold OOF across an arm family (`timsbench` 100% zero-shot)."""
    all_cands = ["__base__", *sorted(rr_arms.keys())]
    rr_map = {"__base__": rr_base, **rr_arms}
    uniq_folds = sorted(
        f for f in set(folds.tolist())
        if (folds == f).any() and not masks["timsbench"][folds == f].all()
    )
    oof = {m: rr_base[m].copy() for m in ("noref", "twins", "nolib")}
    picked: dict[str, str] = {}
    for f in uniq_folds:
        tr = (folds != f) & (~masks["timsbench"])
        te = (folds == f) & (~masks["timsbench"])
        if enveda_nonharm:
            elig = [
                nm for nm in all_cands
                if (rr_map[nm]["noref"][tr & masks["enveda_0_4"]] - rr_base["noref"][tr & masks["enveda_0_4"]]).mean() >= -1e-9
            ] or ["__base__"]
        else:
            elig = all_cands
        best_nm = max(elig, key=lambda nm: float((rr_map[nm]["noref"][tr] - rr_base["noref"][tr]).mean()))
        picked[str(f)] = best_nm
        for m in ("noref", "twins", "nolib"):
            oof[m][te] = rr_map[best_nm][m][te]

    tr_all = ~masks["timsbench"]
    if enveda_nonharm:
        elig_all = [
            nm for nm in all_cands
            if (rr_map[nm]["noref"][tr_all & masks["enveda_0_4"]] - rr_base["noref"][tr_all & masks["enveda_0_4"]]).mean() >= -1e-9
        ] or ["__base__"]
    else:
        elig_all = all_cands
    best_all = max(elig_all, key=lambda nm: float((rr_map[nm]["noref"][tr_all] - rr_base["noref"][tr_all]).mean()))
    for m in ("noref", "twins", "nolib"):
        oof[m][masks["timsbench"]] = rr_map[best_all][m][masks["timsbench"]]
    return {
        "picked_by_fold": {**picked, "timsbench_zeroshot": best_all},
        "nested_oof": {
            mode: {dn: paired_ci(oof[mode], rr_base[mode], m) for dn, m in masks.items()}
            for mode in ("noref", "twins", "nolib")
        },
    }


def _boardsim_worker(arm_name: str):
    t_a = time.monotonic()
    sh = _BS_G
    spec = sh["arm_specs"][arm_name]
    lut_base = spec["sp_lut"]
    use_idf = spec["use_idf"]
    k1_sig_lut = spec.get("keep1_sig_lut")
    k1_w = float(spec.get("keep1_w", 0.0))

    idf_nr = sh["idf_nr_lut"]
    idf_tw = sh["idf_tw_lut"]
    prior_lut = sh["prior_lut"]
    bctx = sh["bctx"]
    boards = sh["boards"]
    spec_now13 = sh["spec_now13"]
    bdn_pairs = sh["bdn_pairs"]
    orig_prep = sh["orig_prep"]
    orig_bdn = BDN.apply_batch_delta_network
    base_prep_cache = sh["base_prep_cache"]
    arm_cache: dict = {}
    cur_stratum: dict[str, str] = {}
    r1_flips_cnt = [0]

    def wrapped_prep(c_ctx, ds, mid, stratum, sp_spec, **kw):
        cur_stratum[f"{ds}:{mid}"] = str(stratum)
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
        tot_post, info = orig_bdn(
            mol_arr=mol_arr, n_mol=n_mol, mol_ids=mol_ids, tot=tot, frank=frank, keys=keys,
            smiles=smiles, formula_key=formula_key, spectra=spectra, lib_sim=lib_sim, lib_cut=lib_cut,
            batch_ids=batch_ids, config=config, precomputed_batch_pairs=precomputed_batch_pairs,
        )
        if (not use_idf) and (k1_sig_lut is None or k1_w <= 0.0):
            return tot_post, info
        tot_out = tot_post.copy()
        order_m = np.argsort(mol_arr, kind="mergesort")
        bounds = np.searchsorted(mol_arr[order_m], np.arange(n_mol + 1))
        for mi in range(n_mol):
            rows = order_m[bounds[mi]:bounds[mi + 1]]
            if len(rows) < 2:
                continue
            mid_tag = str(mol_ids[mi])
            ds_s, mid_s = mid_tag.split(":", 1)
            pm = prior_lut.get((ds_s, mid_s))
            if not pm:
                continue
            rk = keys[rows]
            sl_local = [j for j, kk in enumerate(rk) if str(kk) in pm]
            if len(sl_local) < 2:
                continue
            sl_rows = rows[np.asarray(sl_local, dtype=np.int64)]
            pr_s = np.array([pm[str(keys[r])] for r in sl_rows], dtype=np.float64)

            # Optional w18e KEEP1 IDF first
            if use_idf and idf_nr is not None:
                st = cur_stratum.get(mid_tag, "")
                mm = (idf_tw if st == "Class1_twins" else idf_nr).get((ds_s, mid_s))
                if mm:
                    pot_s = np.zeros(len(sl_rows), dtype=np.float64)
                    cov_s = np.zeros(len(sl_rows), dtype=bool)
                    for j, r in enumerate(sl_rows):
                        pv = mm.get(str(keys[r]))
                        if pv is not None and np.isfinite(pv):
                            pot_s[j] = pv
                            cov_s[j] = True
                    if cov_s.any():
                        tb_sl = tot_out[sl_rows]
                        sp_base = np.nan_to_num(tb_sl, nan=0.0) - pr_s
                        sp_new, _ = PS.blend(sp_base, np.where(cov_s, pot_s, 0.0), np.zeros(len(sl_rows), dtype=np.int64), W18E_IDF_WEIGHT, mode="raw", covered=cov_s)
                        tc_sl = tb_sl + (sp_new - sp_base)
                        proj, _ = IMA.apply_keep1_projection(tb_sl, tc_sl, frank[sl_rows], row_order=sl_rows)
                        tot_out[sl_rows] = proj

            # Optional GPS KEEP1 (`H_top1 == 0.0000`, Ranks 2..25)
            if k1_sig_lut is not None and k1_w > 0.0:
                sm = k1_sig_lut.get((ds_s, mid_s))
                if sm:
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
        return tot_out, info

    bctx._prob_cache.clear()
    BAC._prepare_molecule_stage1_stage2 = wrapped_prep
    BDN.apply_batch_delta_network = wrapped_bdn
    try:
        res = BAC.evaluate_profile_across_boards(
            bctx, boards, replace(spec_now13, name=arm_name), precomputed_bdn_pairs=bdn_pairs,
        )
    finally:
        BAC._prepare_molecule_stage1_stage2 = orig_prep
        BDN.apply_batch_delta_network = orig_bdn
        bctx._prob_cache.clear()
    return arm_name, res, r1_flips_cnt[0], time.monotonic() - t_a


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="0-CU 4-way forward-physics + KEEP1 fusion eval for Wave 20A.")
    ap.add_argument("--scores", type=Path, default=OUT / "w20a_gps_fwdfrag" / "colab_out" / "full" / "dev04_scores_full_best.parquet")
    ap.add_argument("--out", type=Path, default=ROOT / "pipeline" / "results" / "w20a_gps_fwdfrag" / "eval_ep30_4way_fusion.json")
    ap.add_argument("--no-boardsim", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    _guard(args.scores)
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

    gps_df = pq.read_table(args.scores).to_pandas()
    fio_df = pq.read_table(FIORA_SCORES_PQ, columns=[*KEY_COLS, FIORA_V2_COL_0501]).to_pandas()
    sl_m = (
        sl_df[[*KEY_COLS]]
        .merge(gps_df[[*KEY_COLS, "u16_s_exact_hyb", "u16_s_exact_ent", "u16_s_rearr_hyb", "u16_s_rearr_ent", "u16_s_joint", "u16_s_joint_ent"]], on=list(KEY_COLS), how="left", validate="one_to_one")
        .merge(fio_df, on=list(KEY_COLS), how="left", validate="one_to_one")
    )

    has_w18e_idf = IDF_POOL01_NPZ.is_file()
    idf_pots = None
    if has_w18e_idf:
        z_idf = np.load(IDF_POOL01_NPZ, allow_pickle=False)
        idf_pots = {
            "noref": (z_idf[f"{W18E_IDF_SIG}__nr_val"].astype(np.float64), z_idf[f"{W18E_IDF_SIG}__nr_cov"].astype(bool)),
            "twins": (z_idf[f"{W18E_IDF_SIG}__tw_val"].astype(np.float64), z_idf[f"{W18E_IDF_SIG}__tw_cov"].astype(bool)),
        }
        z_idf.close()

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

    POLICIES = {
        "up16_unif": PoolPolicy("up16_unif", adduct_tier="uniform"),
        "up16_fe": PoolPolicy("up16_fe", adduct_tier="formate_equal"),
        "up16_fe_lse010": PoolPolicy("up16_fe_lse010", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.10),
        "up16_fe_lse015": PoolPolicy("up16_fe_lse015", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.15),
        "up16_fe_lse100": PoolPolicy("up16_fe_lse100", adduct_tier="formate_equal", agg_mode="lse", lse_tau=1.00),
    }
    rk_v = rank_scorers.combine_checkpoint_cosines(
        [pool_per_scan_scores(ps_e4[k].to_numpy(np.float64), scans_df, mol_slices, n_cands, POLICIES["up16_fe_lse010"]) for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")],
        s_mol, mode="zscore_mean",
    )
    g2_v = pool_per_scan_scores(ps_g2["g2_hybrid"].to_numpy(np.float64), scans_df, mol_slices, n_cands, POLICIES["up16_unif"])
    f1_v = pool_per_scan_scores(ps_fl["flare_v1"].to_numpy(np.float64), scans_df, mol_slices, n_cands, POLICIES["up16_fe_lse015"])
    f2_v = pool_per_scan_scores(ps_fl["flare_v2"].to_numpy(np.float64), scans_df, mol_slices, n_cands, POLICIES["up16_fe_lse010"])
    wh2 = pool_per_scan_scores(ps_w13["w13_h2"].to_numpy(np.float64), scans_df, mol_slices, n_cands, POLICIES["up16_fe"])
    wh1 = pool_per_scan_scores(ps_w13["w13_h1"].to_numpy(np.float64), scans_df, mol_slices, n_cands, POLICIES["up16_fe"])
    ana_v = pool_per_scan_scores(ana_arr, scans_df, mol_slices, n_cands, POLICIES["up16_fe_lse100"])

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
    zh2 = _zscore_per_mol(wh2, s_mol, n_mol)
    zh1 = _zscore_per_mol(wh1, s_mol, n_mol)
    ana_cov = np.isfinite(ana_v)
    ana_pot = np.where(ana_cov, ana_v, 0.0)
    sp_kw = dict(
        rk_v=rk_v, f1_v=f1_v, f2_v=f2_v, ic_sl=ic_sl,
        zh2=zh2, zh1=zh1, fla_sl=fla_sl, ana_pot=ana_pot, ana_cov=ana_cov,
        s_mol=s_mol, n_mol=n_mol, cv2_ship=cv2_ship, b_w=b_w, c_w=c_w, regimes=regimes,
    )
    short_all = np.arange(n_cands, dtype=np.int64)

    fio_h = sl_m[FIORA_V2_COL_0501].to_numpy(np.float64)
    gps_ex = sl_m["u16_s_exact_hyb"].to_numpy(np.float64)
    gps_ee = sl_m["u16_s_exact_ent"].to_numpy(np.float64)
    gps_re = sl_m["u16_s_rearr_hyb"].to_numpy(np.float64)
    gps_r_e = sl_m["u16_s_rearr_ent"].to_numpy(np.float64)
    gps_jnt = sl_m["u16_s_joint"].to_numpy(np.float64)
    gps_jnt_ent = sl_m["u16_s_joint_ent"].to_numpy(np.float64)
    gps_z6040 = _z_weighted_combo([(0.60, gps_ex), (0.40, gps_re)], s_mol, n_mol)
    gps_z6040_ent = _z_weighted_combo([(0.60, gps_ee), (0.40, gps_r_e)], s_mol, n_mol)

    sp_0500 = build_lse_sp(g2_v, **sp_kw)
    g2_0501, _ = blend_fiora_into_glacier_slot(g2_v, fio_h, s_mol, short_all, n_mol, FIORA_V2_ALPHA_0501, fill_na_k=FIORA_V2_FILL_NA_K_0501)
    sp_0501 = build_lse_sp(g2_0501, **sp_kw)

    # Assemble all candidate sp arrays grouped by family
    families: dict[str, list[str]] = {}
    sp_by_arm: dict[str, np.ndarray] = {}

    def _reg(fam: str, name: str, sp_arr: np.ndarray) -> None:
        families.setdefault(fam, []).append(name)
        sp_by_arm[name] = sp_arr

    # Family 1: Balanced 4-way forward-physics glacier slot preserving GLACIER v2 at 78..86%
    BAL_SPLITS = [
        ("50_30_20", 0.50, 0.30, 0.20, gps_ex, gps_re),
        ("40_35_25", 0.40, 0.35, 0.25, gps_ex, gps_re),
        ("35_35_30", 0.35, 0.35, 0.30, gps_ex, gps_re),
        ("50_25_25", 0.50, 0.25, 0.25, gps_ex, gps_re),
        ("50_30_20_ent", 0.50, 0.30, 0.20, gps_ee, gps_r_e),
    ]
    for stag, wf, wex, wre, aex, are in BAL_SPLITS:
        comb = _z_weighted_combo([(wf, fio_h), (wex, aex), (wre, are)], s_mol, n_mol)
        for alpha in (0.14, 0.16, 0.18, 0.20, 0.22):
            g_b, _ = blend_fiora_into_glacier_slot(g2_v, comb, s_mol, short_all, n_mol, alpha, fill_na_k=True)
            _reg("balanced_4way", f"bal4_{stag}_a{alpha:.2f}", build_lse_sp(g_b, **sp_kw))

    # Family 2: FIORA + GPS_rearr (Head 2) alone inside balanced glacier slot
    for stag, wf, wre in (("70_0_30", 0.70, 0.30), ("60_0_40", 0.60, 0.40)):
        comb = _z_weighted_combo([(wf, fio_h), (wre, gps_re)], s_mol, n_mol)
        for alpha in (0.14, 0.16, 0.18, 0.20, 0.22):
            g_b, _ = blend_fiora_into_glacier_slot(g2_v, comb, s_mol, short_all, n_mol, alpha, fill_na_k=True)
            _reg("fiora_plus_rearr", f"frearr_{stag}_a{alpha:.2f}", build_lse_sp(g_b, **sp_kw))

    # Family 3 & 4: u16_s_joint_ent & u16_s_rearr_hyb inside glacier_slot and low-w standalone
    for tag, arr in (("jnt_ent", gps_jnt_ent), ("rearr", gps_re)):
        for b in (0.04, 0.06, 0.08, 0.10, 0.14):
            g3, _ = blend_glacier_fiora_gps_slot(g2_0501, arr, s_mol, n_mol, b, fill_na_k=True)
            _reg(f"gslot_{tag}", f"gslot_{tag}_b{b:.2f}", build_lse_sp(g3, **sp_kw))
        for w in (0.04, 0.06, 0.08, 0.10):
            _reg(f"stand_{tag}", f"stand_{tag}_w{w:.2f}", blend_variance_locked_additive(sp_0501, arr, s_mol, n_mol, w))

    # Family 5: KEEP1 post-BDN projection (`H_top1 == 0.0000`, Ranks 2..25)
    keep1_sigs: dict[str, tuple[np.ndarray, float]] = {}
    for tag, arr in (("jnt_ent", gps_jnt_ent), ("rearr", gps_re), ("joint", gps_jnt), ("z6040", gps_z6040), ("z6040_ent", gps_z6040_ent)):
        for w in (0.06, 0.10, 0.15, 0.20):
            nm = f"keep1_{tag}_w{w:.2f}"
            families.setdefault(f"keep1_{tag}", []).append(nm)
            keep1_sigs[nm] = (arr, w)

    _log(f"Evaluating {len(sp_by_arm)} pre-BDN arms + {len(keep1_sigs)} KEEP1 arms across all 4 dev04 datasets (noref/twins/nolib)...")

    # Precompute dev04_cube arrays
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

    rr_0500 = {m: np.zeros(n_mol) for m in ("noref", "twins", "nolib")}
    rr_0501 = {m: np.zeros(n_mol) for m in ("noref", "twins", "nolib")}
    rr_w18e = {m: np.zeros(n_mol) for m in ("noref", "twins", "nolib")}
    rr_arms: dict[str, dict[str, np.ndarray]] = {
        nm: {m: np.zeros(n_mol) for m in ("noref", "twins", "nolib")}
        for nm in [*sp_by_arm.keys(), *keep1_sigs.keys()]
    }
    keep1_r1_flips = 0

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

            def _run_bdn(sp_arr: np.ndarray):
                tot = tot_non_sl.copy()
                tot[short_ds] = pf_fla_sl + sp_arr[sl_pos_ds]
                ctx_bdn = dict(
                    ctx_tmp, tot=tot,
                    lib_sim=(None if lib_v is None else lib_v.copy()),
                    lib_cut=(cut_v.copy() if isinstance(cut_v, np.ndarray) else cut_v),
                )
                return BDN.cube_hook_recommended(ds, ctx_bdn)

            tp0, lm0, cm0 = _run_bdn(sp_0500)
            _, r0 = J._eval_mrr_fast(mol_arr_ds, len(mols_ds), tp0, frank, is_ans, lib_arr=lm0, cutoff=cm0)
            rr_0500[mode][gidx] = np.nan_to_num(r0, nan=0.0)

            tp1, lm1, cm1 = _run_bdn(sp_0501)
            _, r1 = J._eval_mrr_fast(mol_arr_ds, len(mols_ds), tp1, frank, is_ans, lib_arr=lm1, cutoff=cm1)
            rr_0501[mode][gidx] = np.nan_to_num(r1, nan=0.0)

            if mode != "nolib" and idf_pots is not None:
                pot_m, cov_m = idf_pots[mode]
                tp_idf, _ = _apply_post_bdn_keep1_idf(tp1, short_ds, mol_s, ord_s, cuts, frank, prior_ds_sl, pot_m[sl_pos_ds], cov_m[sl_pos_ds])
                _, re = J._eval_mrr_fast(mol_arr_ds, len(mols_ds), tp_idf, frank, is_ans, lib_arr=lm1, cutoff=cm1)
                rr_w18e[mode][gidx] = np.nan_to_num(re, nan=0.0)
            else:
                rr_w18e[mode][gidx] = rr_0501[mode][gidx]

            # All pre-BDN arms
            for nm, sp_arr in sp_by_arm.items():
                tp, lm, cm = _run_bdn(sp_arr)
                _, r_v = J._eval_mrr_fast(mol_arr_ds, len(mols_ds), tp, frank, is_ans, lib_arr=lm, cutoff=cm)
                rr_arms[nm][mode][gidx] = np.nan_to_num(r_v, nan=0.0)

            # All KEEP1 post-BDN arms (starting from exact tp1 -> ZERO Rank-1 flips!)
            for nm, (sig_arr, kw) in keep1_sigs.items():
                tp_k1, flips = _apply_post_bdn_keep1_signal(tp1, short_ds, mol_s, ord_s, cuts, frank, prior_ds_sl, sig_arr[sl_pos_ds], kw)
                keep1_r1_flips += flips
                _, r_v = J._eval_mrr_fast(mol_arr_ds, len(mols_ds), tp_k1, frank, is_ans, lib_arr=lm1, cutoff=cm1)
                rr_arms[nm][mode][gidx] = np.nan_to_num(r_v, nan=0.0)

    masks = {
        "enveda_0_4": ds_mols == "enveda_natural_products",
        "timsbench": ds_mols == "timsbench_plant_standards",
        "public_np_0_4": ds_mols == "public_natural_products",
        "gnps_0_4": ds_mols == "gnps_timstof_stress",
        "dev_0_4": np.ones(n_mol, dtype=bool),
    }

    arm_summaries: dict[str, Any] = {}
    for nm, r_dict in rr_arms.items():
        arm_summaries[nm] = {
            mode: {dn: paired_ci(r_dict[mode], rr_0501[mode], m) for dn, m in masks.items()}
            for mode in ("noref", "twins", "nolib")
        }

    oof_by_family: dict[str, Any] = {}
    for fam, nms in families.items():
        sub_rr = {nm: rr_arms[nm] for nm in nms}
        oof_by_family[fam] = {
            "enveda_nonharm": _select_nested_oof_family(rr_0501, sub_rr, folds, masks, enveda_nonharm=True),
            "max_dev_oof": _select_nested_oof_family(rr_0501, sub_rr, folds, masks, enveda_nonharm=False),
        }

    _log(f"Finished dev04_cube sweep ({time.monotonic() - t0:.1f}s, keep1_r1_flips={keep1_r1_flips})")
    for fam, obj in oof_by_family.items():
        nh = obj["enveda_nonharm"]["nested_oof"]["noref"]
        un = obj["max_dev_oof"]["nested_oof"]["noref"]
        _log(
            f"  FAM {fam:16s} | nonharm_OOF: env={nh['enveda_0_4']['delta']:+.5f} tb={nh['timsbench']['delta']:+.5f} "
            f"pnp={nh['public_np_0_4']['delta']:+.5f} gnps={nh['gnps_0_4']['delta']:+.5f} DEV={nh['dev_0_4']['delta']:+.5f} "
            f"| maxdev_OOF({obj['max_dev_oof']['picked_by_fold']['timsbench_zeroshot']}): "
            f"env={un['enveda_0_4']['delta']:+.5f} tb={un['timsbench']['delta']:+.5f} DEV={un['dev_0_4']['delta']:+.5f}"
        )

    # Select top diverse arms for coupled boardsim_ac dev_2_3 m7_probes
    boardsim_vs_0501: dict[str, Any] = {}
    boardsim_vs_w18e: dict[str, Any] = {}
    boardsim_vs_0500: dict[str, Any] = {}
    boardsim_r1_flips: dict[str, int] = {}

    if (not args.no_boardsim) and M7_PROBES_JSON.is_file():
        def _best_in(fam: str, nonharm_first: bool = True) -> str:
            nms = families[fam]
            if nonharm_first:
                ok = [nm for nm in nms if arm_summaries[nm]["noref"]["enveda_0_4"]["delta"] >= -1e-9 and arm_summaries[nm]["noref"]["timsbench"]["delta"] >= -1e-9]
                if ok:
                    return max(ok, key=lambda nm: arm_summaries[nm]["noref"]["dev_0_4"]["delta"])
            return max(nms, key=lambda nm: arm_summaries[nm]["noref"]["dev_0_4"]["delta"])

        pick_pre = sorted({
            "bal4_50_30_20_a0.14",
            "bal4_50_30_20_a0.18",
            "bal4_50_30_20_ent_a0.18",
            "bal4_40_35_25_a0.18",
            "frearr_70_0_30_a0.14",
            "frearr_70_0_30_a0.18",
            _best_in("balanced_4way", True),
            _best_in("balanced_4way", False),
            _best_in("fiora_plus_rearr", True),
            _best_in("gslot_jnt_ent", True),
            _best_in("gslot_rearr", True),
            _best_in("stand_jnt_ent", True),
            _best_in("stand_rearr", True),
        })
        pick_k1 = sorted({
            _best_in("keep1_jnt_ent", False),
            _best_in("keep1_rearr", False),
            _best_in("keep1_z6040", False),
            _best_in("keep1_z6040_ent", False),
        })
        _log(f"Running coupled boardsim_ac dev_2_3 on {len(pick_pre)} pre-BDN + {len(pick_k1)} KEEP1 arms...")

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

        def _build_lut(arr: np.ndarray, mask: np.ndarray | None = None) -> dict[tuple[str, str], dict[str, float]]:
            lk: dict[tuple[str, str], dict[str, float]] = {}
            tmp_df = sl_prim.assign(v=arr[sl_prim_idx])
            if mask is not None:
                tmp_df = tmp_df[mask[sl_prim_idx]]
            for (ds_k, mid_k), grp in tmp_df.groupby(["dataset", "molecule_id"], sort=False):
                lk[(str(ds_k), str(mid_k))] = dict(zip(grp["key"].astype(str), grp["v"].to_numpy(np.float64)))
            return lk

        lut_0500 = _build_lut(sp_0500)
        lut_0501 = _build_lut(sp_0501)
        prior_lut = _build_lut(np.nan_to_num(sl_full["prior"].to_numpy(np.float64), nan=0.0))
        idf_nr_lut = _build_lut(idf_pots["noref"][0], idf_pots["noref"][1]) if idf_pots is not None else None
        idf_tw_lut = _build_lut(idf_pots["twins"][0], idf_pots["twins"][1]) if idf_pots is not None else None

        arm_specs: dict[str, dict[str, Any]] = {
            "base_0500_lse": {"sp_lut": lut_0500, "use_idf": False},
            "base_0501_fiora_v2": {"sp_lut": lut_0501, "use_idf": False},
        }
        if has_w18e_idf:
            arm_specs["base_w18e_k1idf"] = {"sp_lut": lut_0501, "use_idf": True}
        for nm in pick_pre:
            lut = _build_lut(sp_by_arm[nm])
            arm_specs[f"{nm}__on0501"] = {"sp_lut": lut, "use_idf": False}
            if has_w18e_idf and nm in ("bal4_50_30_20_a0.14", "bal4_50_30_20_a0.18", "frearr_70_0_30_a0.14", _best_in("balanced_4way", True)):
                arm_specs[f"{nm}__onw18e"] = {"sp_lut": lut, "use_idf": True}
        for nm in pick_k1:
            sig_arr, kw = keep1_sigs[nm]
            slut = _build_lut(sig_arr)
            arm_specs[f"{nm}__on0501"] = {"sp_lut": lut_0501, "use_idf": False, "keep1_sig_lut": slut, "keep1_w": kw}
            if has_w18e_idf:
                arm_specs[f"{nm}__onw18e"] = {"sp_lut": lut_0501, "use_idf": True, "keep1_sig_lut": slut, "keep1_w": kw}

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
            val = orig_prep(c_ctx, ds, mid, stratum, spec_now13, tau_cluster=kw.get("tau_cluster"), same_murcko_dmw_da=kw.get("same_murcko_dmw_da"))
            base_prep_cache[k] = val
            return val

        BAC._prepare_molecule_stage1_stage2 = _cached_raw_prep
        try:
            BAC.evaluate_profile_across_boards(bctx, boards, replace(spec_now13, name="_warmup"), precomputed_bdn_pairs=bdn_pairs)
        finally:
            BAC._prepare_molecule_stage1_stage2 = orig_prep
            bctx._prob_cache.clear()

        global _BS_G
        _BS_G = {
            "arm_specs": arm_specs,
            "idf_nr_lut": idf_nr_lut,
            "idf_tw_lut": idf_tw_lut,
            "prior_lut": prior_lut,
            "bctx": bctx, "boards": boards, "spec_now13": spec_now13,
            "bdn_pairs": bdn_pairs, "orig_prep": orig_prep, "base_prep_cache": base_prep_cache,
        }
        ctx_mp = mp.get_context("fork")
        res_by_arm: dict[str, Any] = {}
        n_proc = min(len(arm_specs), 10)
        with ctx_mp.Pool(processes=n_proc) as pool:
            for arm_name, res_a, r1f, sec_a in pool.imap_unordered(_boardsim_worker, list(arm_specs.keys())):
                res_by_arm[arm_name] = res_a
                boardsim_r1_flips[arm_name] = int(r1f)
                _log(f"  boardsim {arm_name:34s} done ({sec_a:.1f}s, k1_r1_flips={r1f})")

        def _pair(cand_res, base_res):
            cmp = BAC.compare_profiles(cand_res, base_res, n_boot=2000, seed=BAC.BASE_SEED)
            m7c = BAC.compute_expected_board_mrr(cand_res, base_res, weight_presets=weight_presets, n_boot=2000, seed=BAC.BASE_SEED)
            return {"m7_probes": m7c["presets"]["m7_probes"], "default": m7c["presets"]["default"], "by_stratum": cmp["by_stratum"]}

        boardsim_vs_0500["ref_0501_vs_0500"] = _pair(res_by_arm["base_0501_fiora_v2"], res_by_arm["base_0500_lse"])
        if has_w18e_idf:
            boardsim_vs_0501["ref_w18e_vs_0501"] = _pair(res_by_arm["base_w18e_k1idf"], res_by_arm["base_0501_fiora_v2"])
        for nm, spc in arm_specs.items():
            if nm.startswith("base_"):
                continue
            if spc["use_idf"] and has_w18e_idf:
                boardsim_vs_w18e[nm] = _pair(res_by_arm[nm], res_by_arm["base_w18e_k1idf"])
            else:
                boardsim_vs_0501[nm] = _pair(res_by_arm[nm], res_by_arm["base_0501_fiora_v2"])
            boardsim_vs_0500[nm] = _pair(res_by_arm[nm], res_by_arm["base_0500_lse"])

    report = {
        "schema_version": "w20a_4way_fusion_eval/v1",
        "scores_parquet": str(args.scores),
        "casmi_files_read": 0,
        "sealed_1_3_files_read": 0,
        "keep1_dev04_rank1_flips": keep1_r1_flips,
        "boardsim_keep1_rank1_flips": boardsim_r1_flips,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "ref_0501_vs_0500": {
            mode: {dn: paired_ci(rr_0501[mode], rr_0500[mode], m) for dn, m in masks.items()}
            for mode in ("noref", "twins", "nolib")
        },
        "ref_w18e_vs_0501": {
            mode: {dn: paired_ci(rr_w18e[mode], rr_0501[mode], m) for dn, m in masks.items()}
            for mode in ("noref", "twins", "nolib")
        },
        "oof_by_family": oof_by_family,
        "all_arms_vs_0501": arm_summaries,
        "boardsim_dev23_vs_0501": boardsim_vs_0501,
        "boardsim_dev23_vs_w18e": boardsim_vs_w18e,
        "boardsim_dev23_vs_0500": boardsim_vs_0500,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n")
    _log(f"Wrote {args.out} in {report['elapsed_seconds']}s!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
