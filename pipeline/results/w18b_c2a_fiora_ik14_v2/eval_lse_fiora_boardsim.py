#!/usr/bin/env python3
"""Exact 0-CU boardsim_ac dev_2_3 (m7_probes) evaluation of FIORA-timsTOF v2 on top of 0.500 (P1_lse_matchers_g2unif)."""
from __future__ import annotations

from dataclasses import replace
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path("/home/dean/mass-spec")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from eval_lse_fiora_v2 import FIORA_SCORES_PQ, UP16_PACK_DIR, UP16_SCORED_DIR, blend_fiora_into_glacier_slot
from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.evaluation.orthogonal_scorecard import DEV_DATASET_HASHES, DEV_FOLDS, KEY_COLS
from pipeline.isomer_rank import combiner as rank_combiner
from pipeline.isomer_rank import scorers as rank_scorers
from pipeline.isomer_rank import spectral_combiner_v2 as scv2
from pipeline.orth_anacross import prod_scorer as PS
from pipeline.paths import INPUTS
from pipeline.results.w15_ma1a_combiner_v2.eval_ma1a_combiner_v2 import _zscore_per_mol
from pipeline.results.w15_ma1a_lite.w13c1_blend_hook import read_board_manifest
from pipeline.results.w18_c2a_full16_w13c1.eval_up16_pooling import (
    PoolPolicy,
    pool_per_scan_scores,
    reconstruct_anacross_per_scan,
)
from pipeline.results.w18_c2a_full16_w13c1.run_part_b_oof_and_boardsim import _m7_board_delta
from pipeline.subformula_ranker import scorer as SR_SCORER

M7_PROBES_JSON = ROOT / "pipeline" / "results" / "w16_probe_calibration" / "m7_probes.json"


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
    want_mids = set(mols["molecule_id"].astype(str).tolist())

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
        columns=["dataset", "molecule_id", "key", "orig_row", "fiora_u16_entropy", "fiora_u16_hybrid"],
    ).to_pandas()
    sl_fiora = sl_df[["dataset", "molecule_id", "key", "orig_row"]].merge(
        fiora_df, on=["dataset", "molecule_id", "key", "orig_row"], how="left", validate="one_to_one"
    )
    fiora_cols = {
        "u16_entropy": sl_fiora["fiora_u16_entropy"].to_numpy(np.float64),
        "u16_hybrid": sl_fiora["fiora_u16_hybrid"].to_numpy(np.float64),
    }

    base = pq.read_table(INPUTS / "dev04_cube" / "base_candidates.parquet", filters=ds_filt).to_pandas()
    base = base[base["molecule_id"].astype(str).isin(want_mids)].reset_index(drop=True)
    ch_ic = pq.read_table(INPUTS / "dev04_cube" / "channels" / "iceberg_backfill.parquet", filters=ds_filt).to_pandas()
    sl_full = sl_df.merge(
        base[[*KEY_COLS, "raw_frag_v2", "raw_loss_v2", "raw_ana"]],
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
    rk_arrays = [ps_e4[k].to_numpy(np.float64) for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")]
    rk_v = rank_scorers.combine_checkpoint_cosines(
        [pool_per_scan_scores(a, scans_df, mol_slices, n_cands, POLICIES["up16_fe_lse010"]) for a in rk_arrays],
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
    b_w, c_w = float(w_ship["b"]), float(w_ship["c"])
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

    def build_lse_sp(g2_use: np.ndarray) -> np.ndarray:
        base_anchor = b_w * np.nan_to_num(rk_v, nan=0.0) + np.where(np.isfinite(g2_use), c_w * g2_use, 0.0)
        sp_cv2, _ = scv2.apply_combiner(
            cv2_ship, s_mol, np.arange(n_cands, dtype=np.int64), n_mol,
            {"ranker": rk_v, "glacier": g2_use, "flare_v1": f1_v, "flare_v2": f2_v, "iceberg": ic_sl},
            base_anchor, regimes,
        )
        sp_w13, _ = SR_SCORER.apply_variance_locked_blend(sp_cv2, zh2, zh1, s_mol, n_mol, weight=0.015, h1_frac=0.25)
        sp_out, _ = PS.blend(sp_w13 + fla_sl, ana_pot, s_mol, 0.25, mode="raw", covered=ana_cov)
        return sp_out - fla_sl

    arm_sps = {"P1_0500_lse": build_lse_sp(g2_v)}
    for label, sig, alpha, nak in [
        ("P1_fwd_hybrid_a0.10_nak1", "u16_hybrid", 0.10, True),
        ("P1_fwd_hybrid_a0.14_nak1", "u16_hybrid", 0.14, True),
        ("P1_fwd_hybrid_a0.15_nak1", "u16_hybrid", 0.15, True),
        ("P1_fwd_entropy_a0.14_nak1", "u16_entropy", 0.14, True),
        ("P1_fwd_entropy_a0.15_nak1", "u16_entropy", 0.15, True),
    ]:
        g2_b, _ = blend_fiora_into_glacier_slot(g2_v, fiora_cols[sig], s_mol, n_mol, alpha, fill_na_k=nak)
        arm_sps[label] = build_lse_sp(g2_b)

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
            c_ctx, ds, mid, stratum, spec_now13,
            tau_cluster=kw.get("tau_cluster"),
            same_murcko_dmw_da=kw.get("same_murcko_dmw_da"),
        )
        base_prep_cache[k] = val
        return val

    _SHARED: dict = {
        "luts": luts, "bctx": bctx, "boards": boards, "spec_now13": spec_now13,
        "bdn_pairs": bdn_pairs, "orig_prep": orig_prep,
    }

    # Pre-warm base_prep_cache once in parent before fork (shared read-only CoW!)
    BAC._prepare_molecule_stage1_stage2 = _cached_raw_prep
    try:
        BAC.evaluate_profile_across_boards(bctx, boards, replace(spec_now13, name="_warmup"), precomputed_bdn_pairs=bdn_pairs)
    finally:
        BAC._prepare_molecule_stage1_stage2 = orig_prep
        bctx._prob_cache.clear()
    _SHARED["base_prep_cache"] = base_prep_cache
    print(f"[{time.monotonic()-t0:.1f}s] Warmed base_prep_cache ({len(base_prep_cache)} entries); dispatching {len(luts)} arms in parallel...", flush=True)

    global _BS_GLOBAL
    _BS_GLOBAL = _SHARED

    ctx_mp = mp.get_context("fork")
    res_by_arm = {}
    with ctx_mp.Pool(processes=len(luts)) as pool:
        for arm_name, res_a, sec_a in pool.imap_unordered(_worker_eval, list(luts.keys())):
            res_by_arm[arm_name] = res_a
            print(f"[{time.monotonic()-t0:.1f}s] Finished {arm_name} ({sec_a:.1f}s)", flush=True)

    base_res = res_by_arm["P1_0500_lse"]
    summary = {}
    print("\n=== BOARDSIM_AC dev_2_3 PAIRED vs 0.500 CHAMPION (P1_0500_lse) ===", flush=True)
    for arm_name in luts:
        if arm_name == "P1_0500_lse":
            continue
        res = res_by_arm[arm_name]
        cmp = BAC.compare_profiles(res, base_res, n_boot=2000, seed=BAC.BASE_SEED)
        m7_cluster = BAC.compute_expected_board_mrr(
            res, base_res, weight_presets=weight_presets, n_boot=2000, seed=BAC.BASE_SEED
        )
        m7_mol = _m7_board_delta(res, base_res)
        m7_off = m7_cluster["presets"]["m7_probes"]
        by_s = cmp["by_stratum"]
        summary[arm_name] = {"m7_cluster": m7_off, "m7_molboot": m7_mol, "by_stratum": by_s}
        print(
            f"  {arm_name:28s} | m7_cluster={m7_off['delta']:+.5f} [{m7_off['ci_lo']:+.5f},{m7_off['ci_hi']:+.5f}] (pos={m7_off['ci_positive']}) | "
            f"C1={by_s['Class1_twins']['delta']:+.4f} C2A={by_s['Class2A_coconut']['delta']:+.4f} "
            f"C2B={by_s['Class2B_unannot']['delta']:+.4f} C3A={by_s['Class3A_1hop']['delta']:+.4f}",
            flush=True,
        )

    out_path = Path("/home/dean/.gemini/antigravity-cli/brain/a3a4ac4a-c164-473a-ad5d-e422709768b7/scratch/eval_lse_fiora_boardsim.json")
    out_path.write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(f"Saved {out_path} in {time.monotonic()-t0:.1f}s", flush=True)
    return 0


_BS_GLOBAL: dict = {}


def _worker_eval(arm_name: str):
    t_a = time.monotonic()
    sh = _BS_GLOBAL
    lut = sh["luts"][arm_name]
    bctx = sh["bctx"]
    boards = sh["boards"]
    spec_now13 = sh["spec_now13"]
    bdn_pairs = sh["bdn_pairs"]
    orig_prep = sh["orig_prep"]
    base_prep_cache = sh["base_prep_cache"]
    arm_cache: dict = {}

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


if __name__ == "__main__":
    raise SystemExit(main())
