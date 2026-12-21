#!/usr/bin/env python3
"""Strictly nested 5-fold OOF (`timsbench` 100% zero-shot holdout), Pool A+MetaSci vs
Pool A+MetaSci+ExtLib ablation, and additive stacking on `0.494 + DreaMS-Ana v2`
(`v2_ABC_sep20_um3cm3_u16` w=0.20) for `IDF-ModCos-Ana` (`w18b-c2a-idf-modcos-ana`).

Zero GPU / 0.0 CU / 0 CASMI / 0 sealed_1_3.
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import cube_hooks as CH  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.orth_anacross import prod_scorer as PS  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c  # noqa: E402
from pipeline.results.w15_ma1a_lite.w13c1_blend_hook import read_board_manifest  # noqa: E402
from pipeline.results.w18b_c2a_idf_modcos_ana import idf_modcos_engine as ENG  # noqa: E402
from pipeline.results.w18b_c2a_idf_modcos_ana import score_idf_ana as SC  # noqa: E402
from pipeline.results.w18b_c2a_idf_modcos_ana.run_full_replay import (  # noqa: E402
    ANACROSS_POTS,
    M7_PROBES_JSON,
    WORK_DIR,
    _paired_boot,
    build_luts_from_npz,
    load_dev04_sl_keys,
)
from pipeline.subformula_ranker.scorer import _zscore_1d, apply_variance_locked_blend  # noqa: E402

DREAMS_V2_POTS = Path("/home/dean/mass-spec-w18b-c2a-dreams-ana-v2/build/w18b_c2a_dreams_ana_v2/v2_candidate_pots.npz")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_pool01_potentials(ds_arr: np.ndarray, mid_arr: np.ndarray, key_arr: np.ndarray, row_arr: np.ndarray) -> tuple[dict, dict, dict]:
    """Re-score cached F4_p05_sqrt & F4_p05_mz05 with allow_pools=(0, 1) ONLY (Pool A + MetaSci, NO ExtLib)."""
    t0 = time.time()
    cache_dir = WORK_DIR / "full_dev04_cache"
    corpus = ENG.UnifiedRefCorpus(include_pool_b=True, log=lambda *_: None)
    q_meta, _, _ = ENG.load_dev04_queries(log=lambda *_: None)
    store = SC.IDFAnaStore(corpus.mol_keys, corpus.mol_ik14, corpus.mol_smiles, corpus.mol_is_e180, q_meta, log=lambda *_: None)

    nr_sq = dict(np.load(cache_dir / "dev04_all_F4_p05_sqrt_noref.npz", allow_pickle=False))
    tw_sq = dict(np.load(cache_dir / "dev04_all_F4_p05_sqrt_twins.npz", allow_pickle=False))
    nr_mz = dict(np.load(cache_dir / "dev04_all_F4_p05_mz05_noref.npz", allow_pickle=False))
    tw_mz = dict(np.load(cache_dir / "dev04_all_F4_p05_mz05_twins.npz", allow_pickle=False))

    fp_best = {"m3": 0.25, "cm3": 0.55, "ctt": 0.20}
    bdf = (0.0, 1.5, 0.4)
    br_w200 = (("win_cos", "cos_ent", 0.0), ("win_ent", "cos_ent", 0.0))

    kw = dict(
        branches=br_w200, fp_weights=fp_best, tier="up_to_16", k_max=12,
        kernel="soft", tau=0.08, min_matched=4, allow_pools=(0, 1),
        beta_df=bdf, check_obs_dm=True, scan_agg="lse_aff", scan_tau=0.05, scan_weight_mode="uniform",
    )
    r_sq_nr = store.score_packed(nr_sq, **kw)
    r_sq_tw = store.score_packed(tw_sq, **kw)
    s_sq_nr, s_sq_tw, g_sq = SC.global_unit_scale(r_sq_nr["val"], r_sq_nr["cov"], r_sq_tw["val"], r_sq_tw["cov"])

    r_mz_nr = store.score_packed(nr_mz, **kw)
    r_mz_tw = store.score_packed(tw_mz, **kw)
    s_mz_nr, s_mz_tw, g_mz = SC.global_unit_scale(r_mz_nr["val"], r_mz_nr["cov"], r_mz_tw["val"], r_mz_tw["cov"])

    nr_c = r_sq_nr["cov"] | r_mz_nr["cov"]
    tw_c = r_sq_tw["cov"] | r_mz_tw["cov"]
    nr_wf, nr_ok = SC.center_within_formula(0.5 * s_sq_nr + 0.5 * s_mz_nr, store.sl_df, nr_c)
    tw_wf, tw_ok = SC.center_within_formula(0.5 * s_sq_tw + 0.5 * s_mz_tw, store.sl_df, tw_c)
    s_hyb_nr, s_hyb_tw, g_hyb = SC.global_unit_scale(nr_wf, nr_ok, tw_wf, tw_ok)

    out_npz = WORK_DIR / "pool01_pots.npz"
    np.savez_compressed(
        out_npz,
        idf_armC_pool01_u16__nr_val=s_hyb_nr.astype(np.float32),
        idf_armC_pool01_u16__nr_cov=nr_ok,
        idf_armC_pool01_u16__tw_val=s_hyb_tw.astype(np.float32),
        idf_armC_pool01_u16__tw_cov=tw_ok,
    )
    cube_l, bs_l = build_luts_from_npz(out_npz, ["idf_armC_pool01_u16"], ds_arr, mid_arr, key_arr, row_arr)
    info = {
        "gstd_sqrt": round(g_sq, 6), "gstd_mz05": round(g_mz, 6), "gstd_hyb": round(g_hyb, 6),
        "nr_cov_mols_sq": r_sq_nr["stats"]["n_covered_mols"],
        "nr_pool_hits_sq": r_sq_nr["stats"]["pool_hits"],
        "seconds": round(time.time() - t0, 1),
    }
    log(f"Built Pool A+MetaSci (no ExtLib) potentials in {info['seconds']}s: gstd=({g_sq:.5f}, {g_mz:.5f}, {g_hyb:.5f}), pool_hits={info['nr_pool_hits_sq']}")
    return cube_l, bs_l, info


def main() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    t0 = time.time()
    ds_arr, mid_arr, key_arr, row_arr = load_dev04_sl_keys()

    # 1. Build Pool A + MetaSci (no ExtLib) potentials
    p01_cube, p01_bs, p01_info = build_pool01_potentials(ds_arr, mid_arr, key_arr, row_arr)

    # 2. Load champion IDF-ModCos-Ana + F7-AnaCross + DreaMS-Ana v2
    idf_cube, idf_bs = build_luts_from_npz(WORK_DIR / "candidate_pots.npz", ["idf_armC_sqrt_mz_u16"], ds_arr, mid_arr, key_arr, row_arr)
    idf_cube.update(p01_cube)
    idf_bs.update(p01_bs)

    dv2_cube, dv2_bs = {}, {}
    if DREAMS_V2_POTS.is_file():
        z_v2 = np.load(DREAMS_V2_POTS, allow_pickle=False)
        n_v2 = len(z_v2["v2_ABC_sep20_um3cm3_u16__nr_val"])
        z_v2.close()
        assert n_v2 == len(ds_arr), f"Row count mismatch: {n_v2} vs {len(ds_arr)}"
        dv2_cube, dv2_bs = build_luts_from_npz(DREAMS_V2_POTS, ["v2_ABC_sep20_um3cm3_u16"], ds_arr, mid_arr, key_arr, row_arr)
        log("Loaded read-only DreaMS-Ana v2 champion (v2_ABC_sep20_um3cm3_u16)")

    ac_df = pd.read_parquet(ANACROSS_POTS)
    DC.assert_no_casmi(ac_df["dataset"].astype(str).unique().tolist())
    pot_col = "pot" if "pot" in ac_df.columns else "real"
    cov_mask = ac_df["covered"].astype(bool) if "covered" in ac_df.columns else np.isfinite(ac_df[pot_col])
    ac_ok = ac_df[cov_mask]
    ac_lut_cube = {
        str(ds): {(m, k, int(r)): float(v) for m, k, r, v in zip(g["molecule_id"].astype(str), g["key"].astype(str), g["orig_row"].astype(np.int64), g[pot_col])}
        for ds, g in ac_ok.groupby("dataset", sort=False)
    }
    ac_lut_bs = {
        (str(ds), str(mid)): dict(zip(g["key"].astype(str), g[pot_col].to_numpy(np.float64)))
        for (ds, mid), g in ac_ok.groupby(["dataset", "molecule_id"], sort=False)
    }

    # 3. Load dev04_cube
    cube = INPUTS / "dev04_cube"
    _, mols, base_df, channels = DC.load_cube(cube)
    ds_set = set(DC.DEV_DATASETS)
    mols_dev = mols.loc[mols["is_dev04"].astype(bool) & mols["dataset"].isin(ds_set)].reset_index(drop=True)
    dev_pairs = set(zip(mols_dev["dataset"].astype(str), mols_dev["molecule_id"].astype(str)))
    base_dev = base_df.loc[[p in dev_pairs for p in zip(base_df["dataset"].astype(str), base_df["molecule_id"].astype(str))]].reset_index(drop=True)
    ch_dev = {k: (v.loc[[p in dev_pairs for p in zip(v["dataset"].astype(str), v["molecule_id"].astype(str))]].reset_index(drop=True) if ("dataset" in v.columns and "molecule_id" in v.columns) else v) for k, v in channels.items()}
    base_arr = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube)

    w13 = pq.read_table(INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet", columns=["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce"]).to_pandas()
    w13 = w13[w13["dataset"].isin(ds_set)]
    w13_lut = {str(ds): {(m, k, int(r)): (float(a), float(b)) for m, k, r, a, b in zip(g["molecule_id"].astype(str), g["key"].astype(str), g["orig_row"].astype(np.int64), g["h2"], g["h1_bce"])} for ds, g in w13.groupby("dataset", sort=False)}

    def _apply_lut(tot, ctx, sl_idx, mids, keys, rows, mol_sl, lut_ds: dict, w: float):
        if not lut_ds or w <= 0.0:
            return tot
        pot = np.zeros(len(sl_idx), dtype=np.float64)
        cov = np.zeros(len(sl_idx), dtype=bool)
        for j, r in enumerate(sl_idx):
            v = lut_ds.get((mids[r], keys[r], int(rows[r])))
            if v is not None and np.isfinite(v):
                pot[j] = v
                cov[j] = True
        sp_base = CH.extract_shortlist_spectral_base(tot, ctx, sl_idx)
        sp_new, bst = PS.blend(sp_base, pot, mol_sl, w, mode="raw", covered=cov)
        assert bst["max_abs_std_ratio_err"] < 1e-10, bst
        tot[sl_idx] = np.nan_to_num(tot[sl_idx], nan=0.0) + (sp_new - sp_base)
        return tot

    def _eval_cube(stages: list[tuple[dict, float]], modes=("noref", "twins", "nolib")):
        out_m = {}
        for m in modes:
            def _hook(ds: str, ctx: dict[str, Any], _m=m):
                tot, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
                cand = ctx["candidates"]
                sl_idx = np.flatnonzero(CH.shortlist_mask(len(tot), ctx))
                if len(sl_idx) == 0:
                    return tot, lib_v, cut_v
                mids = cand["molecule_id"].astype(str).to_numpy()
                keys = cand["key"].astype(str).to_numpy()
                rows = cand["orig_row"].to_numpy(dtype=np.int64)
                mol_sl = np.asarray(ctx["mol_arr"], dtype=np.int64)[sl_idx]
                n_mol = len(ctx["mols"])
                tot = np.asarray(tot, dtype=np.float64).copy()
                ds_w13 = w13_lut.get(str(ds), {})
                if ds_w13:
                    h2 = np.full(len(sl_idx), np.nan)
                    h1 = np.full(len(sl_idx), np.nan)
                    for j, r in enumerate(sl_idx):
                        p = ds_w13.get((mids[r], keys[r], int(rows[r])))
                        if p is not None:
                            h2[j], h1[j] = p
                    zh2, zh1 = np.zeros(len(sl_idx)), np.zeros(len(sl_idx))
                    for mi in range(n_mol):
                        s_m = mol_sl == mi
                        if s_m.any():
                            zh2[s_m] = _zscore_1d(h2[s_m])
                            zh1[s_m] = _zscore_1d(h1[s_m])
                    sp_base = CH.extract_shortlist_spectral_base(tot, ctx, sl_idx)
                    sp_new, _ = apply_variance_locked_blend(sp_base, zh2, zh1, mol_sl, n_mol, weight=0.015, h1_frac=0.25)
                    tot[sl_idx] = np.nan_to_num(tot[sl_idx], nan=0.0) + (sp_new - sp_base)
                if _m == "nolib":
                    return tot, lib_v, cut_v
                tot = _apply_lut(tot, ctx, sl_idx, mids, keys, rows, mol_sl, ac_lut_cube.get(str(ds), {}), 0.25)
                for lut_by_mode, w in stages:
                    if w > 0.0:
                        tot = _apply_lut(tot, ctx, sl_idx, mids, keys, rows, mol_sl, lut_by_mode[_m].get(str(ds), {}), w)
                return tot, lib_v, cut_v
            ev, _ = J._evaluate_arrangement_on_cube(mols_dev, base_dev, ch_dev, base_arr, tier="dev04", modes=(m,), hook=_hook, cube_dir=cube)
            out_m[m] = np.nan_to_num(ev[f"rr_{m}"].to_numpy(dtype=np.float64), nan=0.0)
        return out_m

    slices = J.build_slice_masks(mols_dev, tier="dev04")
    want_slices = ["enveda_0_4", "timsbench", "public_np_0_4", "np_0_4", "gnps_0_4", "dev_0_4", "dev_pubchem_only"]
    rr_0494 = _eval_cube([])

    # 4. Strictly nested 5-fold OOF on exact 0.494 (timsbench 100% zero-shot holdout!)
    log("=== Strictly Nested 5-Fold OOF on exact 0.494 ===")
    w_grid = [0.0, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
    grid_rr: dict[float, dict[str, np.ndarray]] = {}
    for w in w_grid:
        grid_rr[w] = rr_0494 if w == 0.0 else _eval_cube([(idf_cube["idf_armC_sqrt_mz_u16"], w)], modes=("noref", "twins"))

    folds_arr = mols_dev["fold"].to_numpy(dtype=np.int64)
    ds_mols = mols_dev["dataset"].astype(str).to_numpy()
    oof_rr = {"noref": rr_0494["noref"].copy(), "twins": rr_0494["twins"].copy()}
    chosen_ws: dict[int, float] = {}
    for f_hold in range(5):
        train_m = (folds_arr != f_hold) & (ds_mols != "timsbench_plant_standards")
        env_tr = train_m & (ds_mols == "enveda_natural_products")
        np_tr = train_m & np.isin(ds_mols, ["enveda_natural_products", "public_natural_products"])
        dev_tr = train_m
        best_w, best_obj = 0.0, -1e9
        for w in w_grid:
            d_env = float((grid_rr[w]["noref"][env_tr] - rr_0494["noref"][env_tr]).mean())
            if d_env < -1e-12:
                continue
            d_np = float((grid_rr[w]["noref"][np_tr] - rr_0494["noref"][np_tr]).mean())
            d_dev = float((grid_rr[w]["noref"][dev_tr] - rr_0494["noref"][dev_tr]).mean())
            obj = 0.5 * d_np + 0.5 * d_dev
            if obj > best_obj:
                best_obj, best_w = obj, w
        chosen_ws[f_hold] = best_w
        val_m = (folds_arr == f_hold) & (ds_mols != "timsbench_plant_standards")
        for md in ("noref", "twins"):
            oof_rr[md][val_m] = grid_rr[best_w][md][val_m]

    # Timsbench: 100% zero-shot holdout evaluated at median of fold-chosen weights
    tb_w = float(np.median(list(chosen_ws.values())))
    tb_m = ds_mols == "timsbench_plant_standards"
    for md in ("noref", "twins"):
        # nearest grid point to median
        tb_w_grid = min(w_grid, key=lambda x: abs(x - tb_w))
        oof_rr[md][tb_m] = grid_rr[tb_w_grid][md][tb_m]

    nested_oof_res = {
        "w_grid": w_grid,
        "chosen_w_by_fold": {str(k): v for k, v in chosen_ws.items()},
        "timsbench_zero_shot_w": tb_w_grid,
        "dev04": {
            md: {s: _paired_boot((oof_rr[md] - rr_0494[md])[slices[s]], n_boot=10000, seed=20261211 + i) for i, s in enumerate(want_slices)}
            for md in ("noref", "twins")
        },
    }
    log(
        f"  [Nested 5-fold OOF vs 0.494] chosen_w={chosen_ws} (tb_zs_w={tb_w_grid}) | "
        f"nr: env={nested_oof_res['dev04']['noref']['enveda_0_4']['delta']:+.6f} "
        f"tb={nested_oof_res['dev04']['noref']['timsbench']['delta']:+.6f} "
        f"pub={nested_oof_res['dev04']['noref']['public_np_0_4']['delta']:+.4f}[{nested_oof_res['dev04']['noref']['public_np_0_4']['ci_lo']:+.4f},{nested_oof_res['dev04']['noref']['public_np_0_4']['ci_hi']:+.4f}] "
        f"np={nested_oof_res['dev04']['noref']['np_0_4']['delta']:+.4f}[{nested_oof_res['dev04']['noref']['np_0_4']['ci_lo']:+.4f},{nested_oof_res['dev04']['noref']['np_0_4']['ci_hi']:+.4f}] "
        f"dev={nested_oof_res['dev04']['noref']['dev_0_4']['delta']:+.4f}[{nested_oof_res['dev04']['noref']['dev_0_4']['ci_lo']:+.4f},{nested_oof_res['dev04']['noref']['dev_0_4']['ci_hi']:+.4f}]"
    )

    # 5. BoardSim dev_2_3 + dev04_cube for Pool A+MetaSci ablation AND 0.494 + DreaMS-Ana v2 stacking!
    m7_data = json.loads(M7_PROBES_JSON.read_text())
    weight_presets = {**BAC.BOARD_WEIGHT_PRESETS, "m7_probes": m7_data["weights"]}
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest = BAD.filter_manifest_by_split(read_board_manifest(), split="dev_2_3", sealed_confirm_locked=False)
    boards = BAC.sample_virtual_boards(manifest, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
    bctx = BAC.BoardSimContext(manifest, cube_dir=cube, cache_dir=BAC.DEFAULT_CACHE_DIR, load_reach=True, load_bdn=True, log=lambda *a: None)
    spec_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    bdn_pairs: dict[Any, Any] = {}
    orig_prep = BAC._prepare_molecule_stage1_stage2
    base_0494_cache: dict[tuple[str, str, str], tuple[pd.DataFrame, set[str]]] = {}

    def _blend_bs_df(df: pd.DataFrame, mm: dict[str, float] | None, w: float) -> pd.DataFrame:
        if df.empty or not mm or w <= 0.0:
            return df
        sl_idx = np.flatnonzero(df["in_shortlist"].to_numpy(dtype=bool))
        if len(sl_idx) == 0:
            return df
        ks = df["key"].astype(str).to_numpy()[sl_idx]
        pot = np.zeros(len(sl_idx), dtype=np.float64)
        cov = np.zeros(len(sl_idx), dtype=bool)
        for j, kk in enumerate(ks):
            v = mm.get(kk)
            if v is not None and np.isfinite(v):
                pot[j] = v
                cov[j] = True
        if cov.sum() < 2:
            return df
        sp_all = df["sp_all"].to_numpy(dtype=np.float64).copy()
        tot = df["tot_base"].to_numpy(dtype=np.float64).copy()
        sp_sl = sp_all[sl_idx].copy()
        sp_new, bst = PS.blend(sp_sl, pot, np.zeros(len(sl_idx), dtype=np.int64), w, mode="raw", covered=cov)
        assert bst["max_abs_std_ratio_err"] < 1e-10
        sp_all[sl_idx] = sp_new
        tot[sl_idx] = tot[sl_idx] + (sp_new - sp_sl)
        df2 = df.copy()
        df2["sp_all"] = sp_all
        df2["tot_base"] = tot
        df2["sp_plus_f"] = sp_all + df["formula"].to_numpy(dtype=np.float64)
        return df2

    def _cached_0494_prep(c_ctx, ds, mid, stratum, sp_spec, **kw):
        k = (str(ds), str(mid), str(stratum))
        val = base_0494_cache.get(k)
        if val is not None:
            return val
        df, excl = orig_prep(c_ctx, ds, mid, stratum, spec_0492, tau_cluster=kw.get("tau_cluster"), same_murcko_dmw_da=kw.get("same_murcko_dmw_da"))
        df = _blend_bs_df(df, ac_lut_bs.get((str(ds), str(mid))), 0.25)
        base_0494_cache[k] = (df, excl)
        return df, excl

    def run_bs(label: str, stages: list[tuple[dict, float]]):
        arm_cache: dict[tuple[str, str, str], tuple[pd.DataFrame, set[str]]] = {}
        def wrapped(c_ctx, ds, mid, stratum, sp_spec, **kw):
            k = (str(ds), str(mid), str(stratum))
            hit = arm_cache.get(k)
            if hit is not None:
                return hit
            df, excl = _cached_0494_prep(c_ctx, ds, mid, stratum, sp_spec, **kw)
            mode_m = "twins" if stratum == "Class1_twins" else "noref"
            for bs_lut_by_mode, w in stages:
                df = _blend_bs_df(df, bs_lut_by_mode[mode_m].get((str(ds), str(mid))), w)
            arm_cache[k] = (df, excl)
            return df, excl
        BAC._prepare_molecule_stage1_stage2 = wrapped
        try:
            return BAC.evaluate_profile_across_boards(bctx, boards, replace(spec_0492, name=label), precomputed_bdn_pairs=bdn_pairs)
        finally:
            BAC._prepare_molecule_stage1_stage2 = orig_prep

    bs_0494 = run_bs("0494_base", [])

    # (a) Pool A + MetaSci ONLY (no ExtLib) vs 0.494 at w=0.35 and w=0.40
    log("=== Pool A + MetaSci ONLY (no ExtLib) Ablation vs 0.494 ===")
    pool_ablation: dict[str, Any] = {"pool01_info": p01_info, "arms": {}}
    for lbl, w in (("pool01_w35", 0.35), ("pool01_w40", 0.40)):
        rr = _eval_cube([(idf_cube["idf_armC_pool01_u16"], w)])
        assert float(np.max(np.abs(rr["nolib"] - rr_0494["nolib"]))) == 0.0
        dev_r = {m: {s: _paired_boot((rr[m] - rr_0494[m])[slices[s]], n_boot=10000, seed=20261211 + i) for i, s in enumerate(want_slices)} for m in ("noref", "twins", "nolib")}
        bs_r = run_bs(lbl, [(idf_bs["idf_armC_pool01_u16"], w)])
        comp = BAC.compare_profiles(bs_r, bs_0494, n_boot=2000, seed=BAC.BASE_SEED)
        comp["expected_board_mrr_m7"] = BAC.compute_expected_board_mrr(bs_r, bs_0494, weight_presets=weight_presets, n_boot=2000, seed=BAC.BASE_SEED)
        pool_ablation["arms"][lbl] = {"w": w, "dev04": dev_r, "boardsim": comp}
        m7 = comp["expected_board_mrr_m7"]["presets"]["m7_probes"]
        st = comp["by_stratum"]
        log(
            f"  [Pool01 vs 0494] {lbl:12s} | nr: env={dev_r['noref']['enveda_0_4']['delta']:+.6f} tb={dev_r['noref']['timsbench']['delta']:+.6f} "
            f"pub={dev_r['noref']['public_np_0_4']['delta']:+.4f} dev={dev_r['noref']['dev_0_4']['delta']:+.4f} | "
            f"m7={m7['delta']:+.4f}[{m7['ci_lo']:+.4f},{m7['ci_hi']:+.4f}] (pos={m7['ci_positive']}) "
            f"C2A={st['Class2A_coconut']['delta']:+.4f} C2B={st['Class2B_unannot']['delta']:+.4f} C1={st['Class1_twins']['delta']:+.4f}"
        )

    # (b) Stacking on top of exact 0.494 + DreaMS-Ana v2 (w=0.20)
    dreams_v2_stack: dict[str, Any] = {}
    if dv2_cube:
        log("=== Stacking on exact 0.494 + DreaMS-Ana v2 (w=0.20) ===")
        rr_dv2 = _eval_cube([(dv2_cube["v2_ABC_sep20_um3cm3_u16"], 0.20)])
        bs_dv2 = run_bs("0494_plus_dreams_v2", [(dv2_bs["v2_ABC_sep20_um3cm3_u16"], 0.20)])
        for lbl, sname, w in (
            ("plus_idf_all_w40", "idf_armC_sqrt_mz_u16", 0.40),
            ("plus_idf_all_w30", "idf_armC_sqrt_mz_u16", 0.30),
            ("plus_idf_pool01_w40", "idf_armC_pool01_u16", 0.40),
        ):
            rr = _eval_cube([(dv2_cube["v2_ABC_sep20_um3cm3_u16"], 0.20), (idf_cube[sname], w)])
            assert float(np.max(np.abs(rr["nolib"] - rr_dv2["nolib"]))) == 0.0
            dev_vs_dv2 = {m: {s: _paired_boot((rr[m] - rr_dv2[m])[slices[s]], n_boot=10000, seed=20261211 + i) for i, s in enumerate(want_slices)} for m in ("noref", "twins", "nolib")}
            dev_vs_0494 = {m: {s: _paired_boot((rr[m] - rr_0494[m])[slices[s]], n_boot=10000, seed=20261211 + i) for i, s in enumerate(want_slices)} for m in ("noref", "twins", "nolib")}
            bs_r = run_bs(lbl, [(dv2_bs["v2_ABC_sep20_um3cm3_u16"], 0.20), (idf_bs[sname], w)])
            c_dv2 = BAC.compare_profiles(bs_r, bs_dv2, n_boot=2000, seed=BAC.BASE_SEED)
            c_dv2["expected_board_mrr_m7"] = BAC.compute_expected_board_mrr(bs_r, bs_dv2, weight_presets=weight_presets, n_boot=2000, seed=BAC.BASE_SEED)
            c_0494 = BAC.compare_profiles(bs_r, bs_0494, n_boot=2000, seed=BAC.BASE_SEED)
            c_0494["expected_board_mrr_m7"] = BAC.compute_expected_board_mrr(bs_r, bs_0494, weight_presets=weight_presets, n_boot=2000, seed=BAC.BASE_SEED)
            dreams_v2_stack[lbl] = {
                "signal": sname, "w": w,
                "vs_0494_plus_dreams_v2": {"dev04": dev_vs_dv2, "boardsim": c_dv2},
                "vs_0494": {"dev04": dev_vs_0494, "boardsim": c_0494},
            }
            m7 = c_dv2["expected_board_mrr_m7"]["presets"]["m7_probes"]
            m7_0 = c_0494["expected_board_mrr_m7"]["presets"]["m7_probes"]
            log(
                f"  [vs 0494+Dv2] {lbl:20s} | nr: env={dev_vs_dv2['noref']['enveda_0_4']['delta']:+.6f} tb={dev_vs_dv2['noref']['timsbench']['delta']:+.6f} "
                f"pub={dev_vs_dv2['noref']['public_np_0_4']['delta']:+.4f} dev={dev_vs_dv2['noref']['dev_0_4']['delta']:+.4f} | "
                f"m7(vs Dv2)={m7['delta']:+.4f}[{m7['ci_lo']:+.4f},{m7['ci_hi']:+.4f}] (pos={m7['ci_positive']}) | "
                f"m7(vs 0494)={m7_0['delta']:+.4f}[{m7_0['ci_lo']:+.4f},{m7_0['ci_hi']:+.4f}] (pos={m7_0['ci_positive']})"
            )

    out_path = WORK_DIR / "nested_oof_and_ablations.json"
    out_path.write_text(json.dumps({
        "schema_version": "w18b_idf_nested_oof_ablations/v1",
        "casmi_files_read": 0,
        "sealed_1_3_reads": 0,
        "nested_5fold_oof": nested_oof_res,
        "pool_a_metasci_only_ablation": pool_ablation,
        "dreams_v2_additive_stacking": dreams_v2_stack,
        "seconds": round(time.time() - t0, 1),
    }, indent=2) + "\n")
    log(f"DONE nested OOF & ablations in {time.time()-t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
