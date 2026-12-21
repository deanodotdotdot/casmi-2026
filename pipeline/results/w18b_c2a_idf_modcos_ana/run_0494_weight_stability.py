#!/usr/bin/env python3
"""Weight-stability & component audit stacked strictly on exact 0.494 (`w15_0492_anacross`,
F7-AnaCross w=0.25) across `dev04_cube` (`noref`, `twins`, `nolib`) and `boardsim_ac dev_2_3`
(`m7_probes.json`) for:
  - `idf_armC_sqrt_mz_u16` at w in {0.15, 0.20, 0.25, 0.30, 0.35, 0.40}
  - `idf_p05mz_w200_k12_u16` standalone at w in {0.20, 0.30, 0.35}
  - `idf_p05_w200_k12_u16` at w = 0.12, 0.15

Fast (single baseline `0.494` only -> ~12 min total). Strict locks: 0 CASMI / 0 sealed_1_3.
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
from pipeline.results.w18b_c2a_idf_modcos_ana.run_full_replay import (  # noqa: E402
    ANACROSS_POTS,
    M7_PROBES_JSON,
    WORK_DIR,
    _paired_boot,
    build_luts_from_npz,
    load_dev04_sl_keys,
)
from pipeline.subformula_ranker.scorer import _zscore_1d, apply_variance_locked_blend  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    t0 = time.time()
    ds_arr, mid_arr, key_arr, row_arr = load_dev04_sl_keys()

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

    arms = [
        ("smz_u16_w15", "idf_armC_sqrt_mz_u16", 0.15),
        ("smz_u16_w20", "idf_armC_sqrt_mz_u16", 0.20),
        ("smz_u16_w25", "idf_armC_sqrt_mz_u16", 0.25),
        ("smz_u16_w30", "idf_armC_sqrt_mz_u16", 0.30),
        ("smz_u16_w35", "idf_armC_sqrt_mz_u16", 0.35),
        ("smz_u16_w40", "idf_armC_sqrt_mz_u16", 0.40),
        ("mz_u16_w20",  "idf_p05mz_w200_k12_u16", 0.20),
        ("mz_u16_w30",  "idf_p05mz_w200_k12_u16", 0.30),
        ("mz_u16_w35",  "idf_p05mz_w200_k12_u16", 0.35),
        ("sq_u16_w15",  "idf_p05_w200_k12_u16", 0.15),
    ]
    needed = sorted({s for _, s, _ in arms})
    idf_cube_luts, idf_bs_luts = build_luts_from_npz(WORK_DIR / "candidate_pots.npz", needed, ds_arr, mid_arr, key_arr, row_arr)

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

    def _eval_cube(sname: str | None, w: float):
        out_m = {}
        for m in ("noref", "twins", "nolib"):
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
                if sname is not None and w > 0.0:
                    tot = _apply_lut(tot, ctx, sl_idx, mids, keys, rows, mol_sl, idf_cube_luts[sname][_m].get(str(ds), {}), w)
                return tot, lib_v, cut_v
            ev, _ = J._evaluate_arrangement_on_cube(mols_dev, base_dev, ch_dev, base_arr, tier="dev04", modes=(m,), hook=_hook, cube_dir=cube)
            out_m[m] = np.nan_to_num(ev[f"rr_{m}"].to_numpy(dtype=np.float64), nan=0.0)
        return out_m

    slices = J.build_slice_masks(mols_dev, tier="dev04")
    want_slices = ["enveda_0_4", "timsbench", "public_np_0_4", "np_0_4", "gnps_0_4", "dev_0_4", "dev_pubchem_only"]
    rr_0494 = _eval_cube(None, 0.0)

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

    def _cached_0494_prep(c_ctx, ds, mid, stratum, sp_spec, **kw):
        k = (str(ds), str(mid), str(stratum))
        val = base_0494_cache.get(k)
        if val is not None:
            return val
        df, excl = orig_prep(c_ctx, ds, mid, stratum, spec_0492, tau_cluster=kw.get("tau_cluster"), same_murcko_dmw_da=kw.get("same_murcko_dmw_da"))
        if not df.empty:
            sl_idx = np.flatnonzero(df["in_shortlist"].to_numpy(dtype=bool))
            mm = ac_lut_bs.get((str(ds), str(mid)))
            if len(sl_idx) > 0 and mm:
                ks = df["key"].astype(str).to_numpy()[sl_idx]
                pot = np.zeros(len(sl_idx), dtype=np.float64)
                cov = np.zeros(len(sl_idx), dtype=bool)
                for j, kk in enumerate(ks):
                    v = mm.get(kk)
                    if v is not None and np.isfinite(v):
                        pot[j] = v
                        cov[j] = True
                if cov.sum() >= 2:
                    sp_all = df["sp_all"].to_numpy(dtype=np.float64).copy()
                    tot = df["tot_base"].to_numpy(dtype=np.float64).copy()
                    sp_sl = sp_all[sl_idx].copy()
                    sp_new, bst = PS.blend(sp_sl, pot, np.zeros(len(sl_idx), dtype=np.int64), 0.25, mode="raw", covered=cov)
                    assert bst["max_abs_std_ratio_err"] < 1e-10
                    sp_all[sl_idx] = sp_new
                    tot[sl_idx] = tot[sl_idx] + (sp_new - sp_sl)
                    df = df.copy()
                    df["sp_all"] = sp_all
                    df["tot_base"] = tot
                    df["sp_plus_f"] = sp_all + df["formula"].to_numpy(dtype=np.float64)
        base_0494_cache[k] = (df, excl)
        return df, excl

    def run_bs(label: str, sname: str | None, w: float):
        arm_cache: dict[tuple[str, str, str], tuple[pd.DataFrame, set[str]]] = {}
        def wrapped(c_ctx, ds, mid, stratum, sp_spec, **kw):
            k = (str(ds), str(mid), str(stratum))
            hit = arm_cache.get(k)
            if hit is not None:
                return hit
            df, excl = _cached_0494_prep(c_ctx, ds, mid, stratum, sp_spec, **kw)
            if df.empty or sname is None or w <= 0.0:
                arm_cache[k] = (df, excl)
                return df, excl
            sl_idx = np.flatnonzero(df["in_shortlist"].to_numpy(dtype=bool))
            mode_m = "twins" if stratum == "Class1_twins" else "noref"
            mm = idf_bs_luts[sname][mode_m].get((str(ds), str(mid)))
            if len(sl_idx) > 0 and mm:
                ks = df["key"].astype(str).to_numpy()[sl_idx]
                pot = np.zeros(len(sl_idx), dtype=np.float64)
                cov = np.zeros(len(sl_idx), dtype=bool)
                for j, kk in enumerate(ks):
                    v = mm.get(kk)
                    if v is not None and np.isfinite(v):
                        pot[j] = v
                        cov[j] = True
                if cov.sum() >= 2:
                    sp_all = df["sp_all"].to_numpy(dtype=np.float64).copy()
                    tot = df["tot_base"].to_numpy(dtype=np.float64).copy()
                    sp_sl = sp_all[sl_idx].copy()
                    sp_new, bst = PS.blend(sp_sl, pot, np.zeros(len(sl_idx), dtype=np.int64), w, mode="raw", covered=cov)
                    assert bst["max_abs_std_ratio_err"] < 1e-10
                    sp_all[sl_idx] = sp_new
                    tot[sl_idx] = tot[sl_idx] + (sp_new - sp_sl)
                    df = df.copy()
                    df["sp_all"] = sp_all
                    df["tot_base"] = tot
                    df["sp_plus_f"] = sp_all + df["formula"].to_numpy(dtype=np.float64)
            arm_cache[k] = (df, excl)
            return df, excl
        BAC._prepare_molecule_stage1_stage2 = wrapped
        try:
            return BAC.evaluate_profile_across_boards(bctx, boards, replace(spec_0492, name=label), precomputed_bdn_pairs=bdn_pairs)
        finally:
            BAC._prepare_molecule_stage1_stage2 = orig_prep

    bs_0494 = run_bs("0494_base", None, 0.0)
    log(f"0.494 baseline ready in {time.time()-t0:.1f}s")

    out_arms: dict[str, Any] = {}
    for label, sname, w in arms:
        rr = _eval_cube(sname, w)
        assert float(np.max(np.abs(rr["nolib"] - rr_0494["nolib"]))) == 0.0
        dev_r = {m: {s: _paired_boot((rr[m] - rr_0494[m])[slices[s]], n_boot=10000, seed=20261211 + i) for i, s in enumerate(want_slices)} for m in ("noref", "twins", "nolib")}
        bs_r = run_bs(label, sname, w)
        comp = BAC.compare_profiles(bs_r, bs_0494, n_boot=2000, seed=BAC.BASE_SEED)
        comp["expected_board_mrr_m7"] = BAC.compute_expected_board_mrr(bs_r, bs_0494, weight_presets=weight_presets, n_boot=2000, seed=BAC.BASE_SEED)
        out_arms[label] = {"signal": sname, "w": w, "dev04": dev_r, "boardsim": comp}
        m7 = comp["expected_board_mrr_m7"]["presets"]["m7_probes"]
        st = comp["by_stratum"]
        log(
            f"  [vs 0494] {label:14s} | nr: env={dev_r['noref']['enveda_0_4']['delta']:+.6f} tb={dev_r['noref']['timsbench']['delta']:+.6f} "
            f"pub={dev_r['noref']['public_np_0_4']['delta']:+.4f} dev={dev_r['noref']['dev_0_4']['delta']:+.4f} "
            f"| m7={m7['delta']:+.4f}[{m7['ci_lo']:+.4f},{m7['ci_hi']:+.4f}] (pos={m7['ci_positive']}) "
            f"C2A={st['Class2A_coconut']['delta']:+.4f}[{st['Class2A_coconut']['ci_lo']:+.4f},{st['Class2A_coconut']['ci_hi']:+.4f}] "
            f"C2B={st['Class2B_unannot']['delta']:+.4f} C1={st['Class1_twins']['delta']:+.4f}"
        )

    out_path = WORK_DIR / "replay_0494_weight_stability.json"
    out_path.write_text(json.dumps({"schema_version": "w18b_idf_0494_stability/v1", "casmi_files_read": 0, "arms": out_arms, "seconds": round(time.time() - t0, 1)}, indent=2) + "\n")
    log(f"WEIGHT STABILITY AUDIT COMPLETE in {time.time()-t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
