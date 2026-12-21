#!/usr/bin/env python3
"""Reproducible 0-CU evaluation for `w18e_keep1_idf` (post-BDN KEEP1 IDF-ModCos on `w18_0500_lse_fiora_v2`).

Writes:
  - eval_keep1_idf_oof.json       (strict nested 5-fold OOF on dev04_cube, zero-shot TIMS Bench, 0 CASMI)
  - eval_keep1_idf_boardsim.json  (coupled post-BDN boardsim_ac dev_2_3 m7_probes vs BOTH 0.500 & 0.500+FIORA v2)
"""
from __future__ import annotations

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

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.evaluation.orthogonal_scorecard import DEV_DATASET_HASHES, DEV_FOLDS, KEY_COLS
from pipeline.fiora_timstof.prod_scorer import blend_fiora_into_glacier_slot
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.isomer_rank import combiner as rank_combiner
from pipeline.isomer_rank import idf_modcos_ana as IMA
from pipeline.isomer_rank import scorers as rank_scorers
from pipeline.isomer_rank import spectral_combiner_v2 as scv2
from pipeline.orth_anacross import prod_scorer as PS
from pipeline.paths import INPUTS
from pipeline.results.track1a_library_v2.t1a_v2_cube_hook import apply_t1a_v2_library
from pipeline.results.w15_ma1a_combiner_v2.eval_ma1a_combiner_v2 import _zscore_per_mol
from pipeline.results.w15_ma1a_lite.w13c1_blend_hook import read_board_manifest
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
OUT_DIR = Path(__file__).resolve().parent

_BS_GLOBAL: dict[str, Any] = {}


def paired_ci(cand: np.ndarray, base: np.ndarray, mask: np.ndarray, seed: int = 20261211) -> dict[str, Any]:
    d = cand[mask] - base[mask]
    n = len(d)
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


def _worker_eval(arm_name: str):
    t_a = time.monotonic()
    sh = _BS_GLOBAL
    lut_base = sh["lut_base_by_arm"][arm_name]
    delta_nr = sh["deltas_nr"][arm_name]
    delta_tw = sh["deltas_tw"][arm_name]
    bctx = sh["bctx"]
    boards = sh["boards"]
    spec_now13 = sh["spec_now13"]
    bdn_pairs = sh["bdn_pairs"]
    orig_prep = sh["orig_prep"]
    orig_bdn = BDN.apply_batch_delta_network
    base_prep_cache = sh["base_prep_cache"]
    arm_cache: dict = {}
    cur_stratum: dict[str, str] = {}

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
        if delta_nr is None:
            return tot_post, info
        tot_out = tot_post.copy()
        w_idf = sh["weight_by_arm"][arm_name]
        prior_lut = sh["prior_lut"]
        order_m = np.argsort(mol_arr, kind="mergesort")
        bounds = np.searchsorted(mol_arr[order_m], np.arange(n_mol + 1))
        for mi in range(n_mol):
            rows = order_m[bounds[mi]:bounds[mi + 1]]
            if len(rows) < 2:
                continue
            mid_tag = str(mol_ids[mi])
            ds_s, mid_s = mid_tag.split(":", 1)
            st = cur_stratum.get(mid_tag, "")
            mm = (delta_tw if st == "Class1_twins" else delta_nr).get((ds_s, mid_s))
            pm = prior_lut.get((ds_s, mid_s))
            if not mm or not pm:
                continue
            # Match production fusion.py: restrict to shortlisted rows and blend post-BDN sp_base = tot_post - prior
            rk = keys[rows]
            sl_local = [j for j, kk in enumerate(rk) if str(kk) in pm]
            if len(sl_local) < 2:
                continue
            sl_rows = rows[np.asarray(sl_local, dtype=np.int64)]
            pot_s = np.zeros(len(sl_rows), dtype=np.float64)
            cov_s = np.zeros(len(sl_rows), dtype=bool)
            pr_s = np.zeros(len(sl_rows), dtype=np.float64)
            for j, r in enumerate(sl_rows):
                ks = str(keys[r])
                pr_s[j] = pm[ks]
                pv = mm.get(ks)
                if pv is not None:
                    pot_s[j] = pv
                    cov_s[j] = True
            if not cov_s.any():
                continue
            tb_sl = tot_post[sl_rows]
            sp_base = np.nan_to_num(tb_sl, nan=0.0) - pr_s
            sp_new, _ = PS.blend(sp_base, np.where(cov_s, pot_s, 0.0), np.zeros(len(sl_rows), dtype=np.int64), w_idf, mode="raw", covered=cov_s)
            tc_sl = tb_sl + (sp_new - sp_base)
            proj, _ = IMA.apply_keep1_projection(tb_sl, tc_sl, frank[sl_rows], row_order=sl_rows)
            tot_out[sl_rows] = proj
        return tot_out, info

    bctx._prob_cache.clear()
    BAC._prepare_molecule_stage1_stage2 = wrapped_prep
    BDN.apply_batch_delta_network = wrapped_bdn
    try:
        res = BAC.evaluate_profile_across_boards(
            bctx, boards, replace(spec_now13, name=arm_name), precomputed_bdn_pairs=bdn_pairs
        )
    finally:
        BAC._prepare_molecule_stage1_stage2 = orig_prep
        BDN.apply_batch_delta_network = orig_bdn
        bctx._prob_cache.clear()
    return arm_name, res, time.monotonic() - t_a


def main() -> int:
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

    fiora_df = pq.read_table(FIORA_SCORES_PQ, columns=["dataset", "molecule_id", "key", "orig_row", "fiora_u16_hybrid"]).to_pandas()
    sl_fiora = sl_df[["dataset", "molecule_id", "key", "orig_row"]].merge(fiora_df, on=["dataset", "molecule_id", "key", "orig_row"], how="left", validate="one_to_one")
    fiora_hyb = sl_fiora["fiora_u16_hybrid"].to_numpy(np.float64)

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
        base[[*KEY_COLS, "formula_rank", "prior", "formula_llr_fix3", "raw_frag_v2", "raw_loss_v2", "raw_ana"]],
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
    rk_v = rank_scorers.combine_checkpoint_cosines(
        [pool_per_scan_scores(ps_e4[k].to_numpy(np.float64), scans_df, mol_slices, n_cands, P["l10"]) for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")],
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
    g2_fiora, _ = blend_fiora_into_glacier_slot(g2_v, fiora_hyb, s_mol, np.arange(n_cands, dtype=np.int64), n_mol, 0.14, fill_na_k=True)
    sp_fiora_base = _build_sp(g2_fiora)
    sp_out_fiora = sp_fiora_base + fla_sl

    ws = (0.0, 0.20, 0.35, 0.50, 0.65)
    # Part 1: Strict nested 5-fold OOF on dev04_cube (exact post-BDN variance-locked PS.blend matching fusion.py)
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

    rr_w = {w: {"noref": np.zeros(n_mol), "twins": np.zeros(n_mol), "nolib": np.zeros(n_mol)} for w in ws}
    r1_flips = {w: {"noref": 0, "twins": 0} for w in ws}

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

        tot_b = tot_non_sl.copy()
        tot_b[short_ds] = pf_fla_sl + sp_fiora_base[sl_pos_ds]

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
            ctx_bdn = dict(ctx_tmp, tot=tot_b.copy(), lib_sim=None if lib_v is None else lib_v.copy(), lib_cut=cut_v.copy() if isinstance(cut_v, np.ndarray) else cut_v)
            tot_post, lib_m, cut_m = BDN.cube_hook_recommended(ds, ctx_bdn)
            _, rr_b = J._eval_mrr_fast(mol_arr_ds, len(mols_ds), tot_post, frank, is_ans, lib_arr=lib_m, cutoff=cut_m)
            rr_w[0.0][mode][gidx] = np.nan_to_num(rr_b, nan=0.0)
            if mode == "nolib":
                for w in ws[1:]:
                    rr_w[w]["nolib"][gidx] = np.nan_to_num(rr_b, nan=0.0)
                continue
            for w in ws[1:]:
                pot_m, cov_m = idf_pots[mode]
                pot_ds = pot_m[sl_pos_ds]
                cov_ds = cov_m[sl_pos_ds]
                prior_ds_sl = np.nan_to_num(prior_full[ds_idx[short_ds]], nan=0.0)
                sp_base_post = np.nan_to_num(tot_post[short_ds], nan=0.0) - prior_ds_sl
                sp_new_post, _ = PS.blend(sp_base_post, np.where(cov_ds, pot_ds, 0.0), mol_s, w, mode="raw", covered=cov_ds)
                tot_cand = tot_post.copy()
                tot_cand[short_ds] = tot_post[short_ds] + (sp_new_post - sp_base_post)
                tot_eval = tot_post.copy()
                for a, b in zip(cuts[:-1], cuts[1:]):
                    loc = ord_s[a:b]
                    if len(loc) < 2 or not cov_ds[loc].any():
                        continue
                    g_rows = short_ds[loc]
                    proj, _ = IMA.apply_keep1_projection(tot_post[g_rows], tot_cand[g_rows], frank[g_rows], row_order=g_rows)
                    tot_eval[g_rows] = proj
                    # Verify exact Rank-1 lock on every molecule
                    i0_b = int(np.lexsort((g_rows, frank[g_rows], -tot_post[g_rows]))[0])
                    i0_e = int(np.lexsort((g_rows, frank[g_rows], -tot_eval[g_rows]))[0])
                    if i0_b != i0_e:
                        r1_flips[w][mode] += 1
                _, rr = J._eval_mrr_fast(mol_arr_ds, len(mols_ds), tot_eval, frank, is_ans, lib_arr=lib_m, cutoff=cut_m)
                rr_w[w][mode][gidx] = np.nan_to_num(rr, nan=0.0)

    masks = {
        "enveda_0_4": ds_mols == "enveda_natural_products",
        "timsbench": ds_mols == "timsbench_plant_standards",
        "public_np_0_4": ds_mols == "public_natural_products",
        "gnps_0_4": ds_mols == "gnps_timstof_stress",
        "dev_0_4": np.ones(n_mol, dtype=bool),
    }
    uniq_folds = sorted(f for f in set(folds.tolist()) if (folds == f).any() and not masks["timsbench"][folds == f].all())
    oof = {m: rr_w[0.0][m].copy() for m in ("noref", "twins", "nolib")}
    picked = {}
    for f in uniq_folds:
        tr = (folds != f) & (~masks["timsbench"])
        te = (folds == f) & (~masks["timsbench"])
        best_w = max(
            [w for w in ws if (rr_w[w]["noref"][tr & masks["enveda_0_4"]] - rr_w[0.0]["noref"][tr & masks["enveda_0_4"]]).mean() >= -1e-9],
            key=lambda w: (rr_w[w]["noref"][tr] - rr_w[0.0]["noref"][tr]).mean(),
        )
        picked[f] = best_w
        for m in ("noref", "twins", "nolib"):
            oof[m][te] = rr_w[best_w][m][te]
    tr_all = ~masks["timsbench"]
    best_all = max(
        [w for w in ws if (rr_w[w]["noref"][tr_all & masks["enveda_0_4"]] - rr_w[0.0]["noref"][tr_all & masks["enveda_0_4"]]).mean() >= -1e-9],
        key=lambda w: (rr_w[w]["noref"][tr_all] - rr_w[0.0]["noref"][tr_all]).mean(),
    )
    for m in ("noref", "twins", "nolib"):
        oof[m][masks["timsbench"]] = rr_w[best_all][m][masks["timsbench"]]

    oof_report = {
        "schema_version": "w18e_keep1_idf_oof/v1",
        "baseline": "w18_0500_lse_fiora_v2",
        "weights_grid": list(ws),
        "rank1_flips": {str(w): r1_flips[w] for w in ws},
        "oof_selected_per_fold": picked,
        "oof_timsbench_zero_shot_weight": best_all,
        "fixed_grid": {
            f"w_{w:.2f}": {
                mode: {k: paired_ci(rr_w[w][mode], rr_w[0.0][mode], m) for k, m in masks.items()}
                for mode in ("noref", "twins", "nolib")
            }
            for w in ws[1:]
        },
        "nested_oof": {
            mode: {k: paired_ci(oof[mode], rr_w[0.0][mode], m) for k, m in masks.items()}
            for mode in ("noref", "twins", "nolib")
        },
    }
    (OUT_DIR / "eval_keep1_idf_oof.json").write_text(json.dumps(oof_report, indent=2) + "\n")
    print(f"[{time.monotonic()-t0:.1f}s] Saved eval_keep1_idf_oof.json (r1_flips={r1_flips[0.35]})", flush=True)

    # Part 2: Coupled boardsim_ac dev_2_3 paired vs BOTH 0.500 and 0.500+FIORA v2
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
        for (ds, mid), grp in tmp_df.groupby(["dataset", "molecule_id"], sort=False):
            lk[(str(ds), str(mid))] = dict(zip(grp["key"].astype(str), grp["v"].to_numpy(np.float64)))
        return lk

    lut_0500 = _build_lut(sp_0500_lse)
    lut_fiora = _build_lut(sp_fiora_base)
    prior_lut = _build_lut(np.nan_to_num(sl_full["prior"].to_numpy(np.float64), nan=0.0))
    pot_nr_lut = _build_lut(idf_pots["noref"][0], idf_pots["noref"][1])
    pot_tw_lut = _build_lut(idf_pots["twins"][0], idf_pots["twins"][1])
    arms = [
        ("base_0500_lse", lut_0500, 0.0),
        ("base_0500_lse_fiora_v2", lut_fiora, 0.0),
        ("postBDN_k1_idf_w0.35", lut_fiora, 0.35),
    ]
    lut_base_by_arm = {name: lut for name, lut, _ in arms}
    weight_by_arm = {name: w for name, _, w in arms}
    deltas_nr = {name: (None if w == 0.0 else pot_nr_lut) for name, _, w in arms}
    deltas_tw = {name: (None if w == 0.0 else pot_tw_lut) for name, _, w in arms}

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

    global _BS_GLOBAL
    _BS_GLOBAL = {
        "lut_base_by_arm": lut_base_by_arm, "weight_by_arm": weight_by_arm, "prior_lut": prior_lut,
        "deltas_nr": deltas_nr, "deltas_tw": deltas_tw,
        "bctx": bctx, "boards": boards, "spec_now13": spec_now13, "bdn_pairs": bdn_pairs,
        "orig_prep": orig_prep, "base_prep_cache": base_prep_cache,
    }
    ctx_mp = mp.get_context("fork")
    res_by_arm = {}
    with ctx_mp.Pool(processes=len(arms)) as pool:
        for arm_name, res_a, sec_a in pool.imap_unordered(_worker_eval, [a[0] for a in arms]):
            res_by_arm[arm_name] = res_a
            print(f"[{time.monotonic()-t0:.1f}s] Finished boardsim arm {arm_name} ({sec_a:.1f}s)", flush=True)

    def _pair_summary(cand_res, base_res):
        cmp = BAC.compare_profiles(cand_res, base_res, n_boot=2000, seed=BAC.BASE_SEED)
        m7c = BAC.compute_expected_board_mrr(cand_res, base_res, weight_presets=weight_presets, n_boot=2000, seed=BAC.BASE_SEED)
        return {"m7_probes": m7c["presets"]["m7_probes"], "default": m7c["presets"]["default"], "by_stratum": cmp["by_stratum"]}

    bs_report = {
        "schema_version": "w18e_keep1_idf_boardsim/v1",
        "split": "dev_2_3",
        "n_boards": 20,
        "board_size": 400,
        "vs_0500_lse_fiora_v2": _pair_summary(res_by_arm["postBDN_k1_idf_w0.35"], res_by_arm["base_0500_lse_fiora_v2"]),
        "vs_0500_lse_champion": _pair_summary(res_by_arm["postBDN_k1_idf_w0.35"], res_by_arm["base_0500_lse"]),
        "fiora_v2_vs_0500_lse": _pair_summary(res_by_arm["base_0500_lse_fiora_v2"], res_by_arm["base_0500_lse"]),
    }
    (OUT_DIR / "eval_keep1_idf_boardsim.json").write_text(json.dumps(bs_report, indent=2, default=str) + "\n")
    m7_vs_f = bs_report["vs_0500_lse_fiora_v2"]["m7_probes"]
    m7_vs_0 = bs_report["vs_0500_lse_champion"]["m7_probes"]
    print(f"vs 0.500+FIORA: m7={m7_vs_f['delta']:+.5f} [{m7_vs_f['ci_lo']:+.5f},{m7_vs_f['ci_hi']:+.5f}] pos={m7_vs_f['ci_positive']}", flush=True)
    print(f"vs 0.500 base : m7={m7_vs_0['delta']:+.5f} [{m7_vs_0['ci_lo']:+.5f},{m7_vs_0['ci_hi']:+.5f}] pos={m7_vs_0['ci_positive']}", flush=True)
    print(f"[{time.monotonic()-t0:.1f}s] Saved eval_keep1_idf_boardsim.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
