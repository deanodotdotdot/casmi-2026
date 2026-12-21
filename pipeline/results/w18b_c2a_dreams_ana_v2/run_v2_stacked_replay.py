#!/usr/bin/env python3
"""Audited paired replay for Wave 18B Class 2A Experiment 1 (DreaMS-Ana v2) on:
  1. `dev04_cube` (`noref`, `twins`, `nolib == 0.000000`, 10k bootstrap 95% CI + W/L/T)
  2. `boardsim_ac dev_2_3` (`m7_probes.json`, 2k cluster-bootstrap 95% CI)
  3. Strict nested 5-fold OOF weight selection (`timsbench` 100% zero-shot!)

Compares every V2 arm directly paired against THREE baselines:
  - Exact `0.494` (`w15_0492_anacross`, full-shortlist `F7-AnaCross` `w=0.25`, `sha256: 76087a33...`)
  - Exact `0.494 + Exp 1 DreaMS-Ana v1` (direct V2 vs V1 paired delta + CI!)
  - Clean `0.492` (`w13c1-p59v2`)

Strict locks:
  - DEV_DATASETS folds 0-4 only (0 CASMI files read).
  - `boardsim_ac` split `dev_2_3` only (`sealed_confirm_locked=False`).
  - `nolib` delta asserted exact 0.000000.
  - Exact per-molecule variance lock (`stdR == 1.0`, `max_abs_std_ratio_err < 1e-10`),
    `0%` prior shrinkage, `flare_v1` intact, `w >= 0`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
from pipeline.subformula_ranker.scorer import _zscore_1d, apply_variance_locked_blend  # noqa: E402

WORK_DIR = OUT / "w18b_c2a_dreams_ana_v2"
EXP1_ANACROSS_POTS = Path("/home/dean/mass-spec-w18-c2a-dreams-ana/build/w18_c2a_dreams_ana/anacross_bundle/full_all_potentials.parquet")
M7_PROBES_JSON = ROOT / "pipeline" / "results" / "w16_probe_calibration" / "m7_probes.json"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _paired_boot(diff: np.ndarray, *, n_boot: int = 10000, seed: int = 20261211) -> dict[str, Any]:
    diff = np.asarray(diff, dtype=np.float64)
    n = int(diff.size)
    if n == 0:
        return {"n": 0, "delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "wins": 0, "losses": 0, "ties": 0}
    mean = float(diff.mean())
    wins = int((diff > 1e-12).sum())
    losses = int((diff < -1e-12).sum())
    ties = n - wins - losses
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "n": n,
        "delta": round(mean, 6),
        "ci_lo": round(float(lo), 6),
        "ci_hi": round(float(hi), 6),
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }


def load_dev04_sl_keys() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mols = pq.read_table(INPUTS / "dev04_cube" / "molecules.parquet").to_pandas()
    DC.assert_no_casmi(mols["dataset"].unique().tolist())
    mols_dev = mols[mols["is_dev04"].astype(bool)].reset_index(drop=True)
    dev_pairs = set(zip(mols_dev["dataset"].astype(str), mols_dev["molecule_id"].astype(str)))
    base = pq.read_table(
        INPUTS / "dev04_cube" / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "orig_row", "in_shortlist"],
    ).to_pandas()
    sl = base[base["in_shortlist"].astype(bool)].copy()
    keep = np.array([(d, m) in dev_pairs for d, m in zip(sl["dataset"].astype(str), sl["molecule_id"].astype(str))], dtype=bool)
    sl = sl[keep].reset_index(drop=True)
    return (
        sl["dataset"].astype(str).to_numpy(),
        sl["molecule_id"].astype(str).to_numpy(),
        sl["key"].astype(str).to_numpy(),
        sl["orig_row"].to_numpy(dtype=np.int64),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pots-npz", type=Path, default=WORK_DIR / "v2_candidate_pots.npz")
    ap.add_argument("--anacross-pots", type=Path, default=EXP1_ANACROSS_POTS)
    ap.add_argument("--out-json", type=Path, default=WORK_DIR / "v2_stacked_replay.json")
    ap.add_argument("--skip-boardsim", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    ds_arr, mid_arr, key_arr, row_arr = load_dev04_sl_keys()
    pots_z = np.load(args.pots_npz, allow_pickle=False)
    all_sigs = sorted({k.rsplit("__", 1)[0] for k in pots_z.files})
    log(f"Loaded {len(all_sigs)} signals from {args.pots_npz}: {all_sigs}")

    cube_luts: dict[str, dict[str, dict[str, dict[tuple[str, str, int], float]]]] = {}
    bs_luts: dict[str, dict[str, dict[tuple[str, str], dict[str, float]]]] = {}
    for sname in all_sigs:
        cube_luts[sname] = {}
        bs_luts[sname] = {}
        for mode, pfx in (("noref", "nr"), ("twins", "tw")):
            arr = pots_z[f"{sname}__{pfx}_val"].astype(np.float64)
            cov = pots_z[f"{sname}__{pfx}_cov"].astype(bool)
            assert len(arr) == len(ds_arr)
            c_m: dict[str, dict[tuple[str, str, int], float]] = {}
            b_m: dict[tuple[str, str], dict[str, float]] = {}
            for ds in DC.DEV_DATASETS:
                sel = (ds_arr == ds) & cov
                ms, ks, rs, vs = mid_arr[sel], key_arr[sel], row_arr[sel], arr[sel]
                c_m[ds] = {(m, k, int(r)): float(v) for m, k, r, v in zip(ms, ks, rs, vs)}
                for m, k, v in zip(ms, ks, vs):
                    b_m.setdefault((ds, m), {})[k] = float(v)
            cube_luts[sname][mode] = c_m
            bs_luts[sname][mode] = b_m
    pots_z.close()

    # Load F7-AnaCross full_all potentials for exact 0.494 baseline
    assert args.anacross_pots.is_file(), f"Missing F7-AnaCross potentials: {args.anacross_pots}"
    ac_sha = hashlib.sha256(args.anacross_pots.read_bytes()).hexdigest()
    ac_df = pd.read_parquet(args.anacross_pots)
    DC.assert_no_casmi(ac_df["dataset"].astype(str).unique().tolist())
    ac_ok = ac_df[ac_df["covered"].astype(bool)]
    ac_lut_cube = {
        str(ds): {
            (m, k, int(r)): float(v)
            for m, k, r, v in zip(g["molecule_id"].astype(str), g["key"].astype(str), g["orig_row"].astype(np.int64), g["pot"])
        }
        for ds, g in ac_ok.groupby("dataset", sort=False)
    }
    ac_lut_bs = {
        (str(ds), str(mid)): dict(zip(g["key"].astype(str), g["pot"].to_numpy(np.float64)))
        for (ds, mid), g in ac_ok.groupby(["dataset", "molecule_id"], sort=False)
    }
    log(f"Loaded F7-AnaCross potentials ({len(ac_ok):,} covered rows, sha256={ac_sha[:16]})")

    # ---------------- 1. Load dev04_cube ----------------
    cube = INPUTS / "dev04_cube"
    _, mols, base_df, channels = DC.load_cube(cube)
    ds_set = set(DC.DEV_DATASETS)
    mols_dev = mols.loc[mols["is_dev04"].astype(bool) & mols["dataset"].isin(ds_set)].reset_index(drop=True)
    dev_pairs = set(zip(mols_dev["dataset"].astype(str), mols_dev["molecule_id"].astype(str)))
    base_dev = base_df.loc[[p in dev_pairs for p in zip(base_df["dataset"].astype(str), base_df["molecule_id"].astype(str))]].reset_index(drop=True)
    ch_dev = {
        k: (v.loc[[p in dev_pairs for p in zip(v["dataset"].astype(str), v["molecule_id"].astype(str))]].reset_index(drop=True)
            if ("dataset" in v.columns and "molecule_id" in v.columns) else v)
        for k, v in channels.items()
    }
    base_arr = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube)

    w13 = pq.read_table(INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet", columns=["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce"]).to_pandas()
    w13 = w13[w13["dataset"].isin(ds_set)]
    w13_lut = {
        str(ds): {(m, k, int(r)): (float(a), float(b)) for m, k, r, a, b in zip(g["molecule_id"].astype(str), g["key"].astype(str), g["orig_row"].astype(np.int64), g["h2"], g["h1_bce"])}
        for ds, g in w13.groupby("dataset", sort=False)
    }

    def make_cube_hook(sname: str | None, w: float, *, mode_for_lut: str, use_ac: bool):
        def _hook(ds: str, ctx: dict[str, Any]):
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
                zh2 = np.zeros(len(sl_idx))
                zh1 = np.zeros(len(sl_idx))
                for m in range(n_mol):
                    s_m = mol_sl == m
                    if s_m.any():
                        zh2[s_m] = _zscore_1d(h2[s_m])
                        zh1[s_m] = _zscore_1d(h1[s_m])
                sp_base = CH.extract_shortlist_spectral_base(tot, ctx, sl_idx)
                sp_new, _ = apply_variance_locked_blend(sp_base, zh2, zh1, mol_sl, n_mol, weight=0.015, h1_frac=0.25)
                tot[sl_idx] = np.nan_to_num(tot[sl_idx], nan=0.0) + (sp_new - sp_base)

            if use_ac and mode_for_lut != "nolib":
                ds_ac = ac_lut_cube.get(str(ds), {})
                pot = np.zeros(len(sl_idx), dtype=np.float64)
                cov = np.zeros(len(sl_idx), dtype=bool)
                for j, r in enumerate(sl_idx):
                    v = ds_ac.get((mids[r], keys[r], int(rows[r])))
                    if v is not None and np.isfinite(v):
                        pot[j] = v
                        cov[j] = True
                sp_base = CH.extract_shortlist_spectral_base(tot, ctx, sl_idx)
                sp_new, bst = PS.blend(sp_base, pot, mol_sl, 0.25, mode="raw", covered=cov)
                assert bst["max_abs_std_ratio_err"] < 1e-10, bst
                tot[sl_idx] = np.nan_to_num(tot[sl_idx], nan=0.0) + (sp_new - sp_base)

            if sname is not None and w > 0.0 and mode_for_lut != "nolib":
                ds_sig = cube_luts[sname][mode_for_lut].get(str(ds), {})
                pot = np.zeros(len(sl_idx), dtype=np.float64)
                cov = np.zeros(len(sl_idx), dtype=bool)
                for j, r in enumerate(sl_idx):
                    v = ds_sig.get((mids[r], keys[r], int(rows[r])))
                    if v is not None and np.isfinite(v):
                        pot[j] = v
                        cov[j] = True
                sp_base = CH.extract_shortlist_spectral_base(tot, ctx, sl_idx)
                sp_new, bst = PS.blend(sp_base, pot, mol_sl, w, mode="raw", covered=cov)
                assert bst["max_abs_std_ratio_err"] < 1e-10, bst
                tot[sl_idx] = np.nan_to_num(tot[sl_idx], nan=0.0) + (sp_new - sp_base)
            return tot, lib_v, cut_v
        return _hook

    slices = J.build_slice_masks(mols_dev, tier="dev04")
    want_slices = ["enveda_0_4", "timsbench", "public_np_0_4", "np_0_4", "gnps_0_4", "dev_0_4", "dev_pubchem_only"]
    folds_arr = mols_dev["fold"].astype(str).to_numpy()
    ds_mols = mols_dev["dataset"].astype(str).to_numpy()
    is_env = ds_mols == "enveda_natural_products"
    is_pub = ds_mols == "public_natural_products"
    is_tb = ds_mols == "timsbench_plant_standards"

    def _eval_cube(sname: str | None, w: float, use_ac: bool, modes=("noref", "twins", "nolib")) -> dict[str, np.ndarray]:
        out_m = {}
        for m in modes:
            ev, _ = J._evaluate_arrangement_on_cube(
                mols_dev, base_dev, ch_dev, base_arr, tier="dev04", modes=(m,),
                hook=make_cube_hook(sname, w, mode_for_lut=m, use_ac=use_ac), cube_dir=cube,
            )
            out_m[m] = np.nan_to_num(ev[f"rr_{m}"].to_numpy(dtype=np.float64), nan=0.0)
        return out_m

    log("=== Computing 0.492 and 0.494 exact baselines on dev04_cube ===")
    rr_0492 = _eval_cube(None, 0.0, False)
    rr_0494 = _eval_cube(None, 0.0, True)
    log(
        f"  [0.494 vs 0.492 cube nr] env={(rr_0494['noref']-rr_0492['noref'])[slices['enveda_0_4']].mean():+.5f} "
        f"tb={(rr_0494['noref']-rr_0492['noref'])[slices['timsbench']].mean():+.5f} "
        f"pub={(rr_0494['noref']-rr_0492['noref'])[slices['public_np_0_4']].mean():+.5f} "
        f"np={(rr_0494['noref']-rr_0492['noref'])[slices['np_0_4']].mean():+.5f} "
        f"gnps={(rr_0494['noref']-rr_0492['noref'])[slices['gnps_0_4']].mean():+.5f}"
    )

    # ---------------- 2. Fast weight sweep & Strict Nested 5-Fold OOF on 0.494 ----------------
    log("=== [dev04_cube] Weight sweep & Strict Nested 5-Fold OOF on 0.494 (timsbench 100% zero-shot!) ===")
    w_grid = [0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30]
    oof_summary: dict[str, Any] = {}
    grid_rr: dict[tuple[str, float], dict[str, np.ndarray]] = {}

    for sname in all_sigs:
        rr_by_w: dict[float, np.ndarray] = {0.0: rr_0494["noref"]}
        log(f"--- Signal: {sname} (on 0.494) ---")
        for w in w_grid:
            r_nr = _eval_cube(sname, w, True, modes=("noref",))["noref"]
            rr_by_w[w] = r_nr
            d = r_nr - rr_0494["noref"]
            env_d = float(d[slices["enveda_0_4"]].mean())
            tb_d = float(d[slices["timsbench"]].mean())
            pub_d = float(d[slices["public_np_0_4"]].mean())
            np_d = float(d[slices["np_0_4"]].mean())
            gn_d = float(d[slices["gnps_0_4"]].mean())
            tag = " [ET>=0]" if (env_d >= 0.0 and tb_d >= 0.0) else ""
            log(f"    w={w:.2f} | nr env={env_d:+.6f} tb={tb_d:+.6f} pub={pub_d:+.5f} np={np_d:+.5f} gnps={gn_d:+.5f}{tag}")

        # Strict nested 5-fold OOF selection: pick w in [0.0] + w_grid maximizing 0.5*env + 0.5*pub on training folds (non-tb!)
        oof_rr = np.zeros_like(rr_0494["noref"])
        fold_ws: dict[str, float] = {}
        for f in ("0", "1", "2", "3", "4"):
            tr = (folds_arr != f) & (~is_tb)
            te = (folds_arr == f) & (~is_tb)
            best_w = 0.0
            best_sc = -1e18
            for w_c in [0.0] + w_grid:
                r_c = rr_by_w[w_c]
                sc_env = float(r_c[tr & is_env].mean())
                sc_pub = float(r_c[tr & is_pub].mean())
                # Guard: never pick w that drops Enveda on training folds
                env_tr_base = float(rr_0494["noref"][tr & is_env].mean())
                if sc_env < env_tr_base - 1e-9:
                    continue
                obj = 0.5 * sc_env + 0.5 * sc_pub
                if obj > best_sc + 1e-12:
                    best_sc = obj
                    best_w = w_c
            fold_ws[f] = best_w
            oof_rr[te] = rr_by_w[best_w][te]
        # TimsBench 100% zero-shot: use median OOF fold weight
        w_med = float(np.median(list(fold_ws.values())))
        # snap to nearest grid point
        w_tb = min([0.0] + w_grid, key=lambda x: abs(x - w_med))
        oof_rr[is_tb] = rr_by_w[w_tb][is_tb]
        d_oof = oof_rr - rr_0494["noref"]
        oof_res = {s: _paired_boot(d_oof[slices[s]], n_boot=10000, seed=20261211 + i) for i, s in enumerate(want_slices)}
        oof_summary[sname] = {"fold_weights": fold_ws, "timsbench_zeroshot_w": w_tb, "dev04_noref_vs_0494": oof_res}
        log(
            f"  [NESTED OOF {sname:28s}] ws={list(fold_ws.values())} tb_w={w_tb:.2f} | "
            f"env={oof_res['enveda_0_4']['delta']:+.5f}[{oof_res['enveda_0_4']['ci_lo']:+.5f},{oof_res['enveda_0_4']['ci_hi']:+.5f}] "
            f"tb={oof_res['timsbench']['delta']:+.5f} pub={oof_res['public_np_0_4']['delta']:+.5f} "
            f"np={oof_res['np_0_4']['delta']:+.5f}[{oof_res['np_0_4']['ci_lo']:+.5f},{oof_res['np_0_4']['ci_hi']:+.5f}] "
            f"gnps={oof_res['gnps_0_4']['delta']:+.5f}"
        )

    # ---------------- 3. Full Audited boardsim_ac dev_2_3 (m7_probes) + dev04_cube (noref, twins, nolib) ----------------
    # Select clean representative arms across Exp1 V1, Real-only AB, and Full ABC (u3 & u16)
    selected_arms: list[tuple[str, str, float]] = [
        ("v1_exp1_u16_w020", "v1_exp1_routed_u16", 0.20),
        ("v2_AB_real_u3_w015", "v2_AB_real_u3", 0.15),
        ("v2_ABC_sep20_u3_w015", "v2_ABC_sep20_m3cm3_u3", 0.15),
        ("v2_ABC_sep20_u3_w020", "v2_ABC_sep20_m3cm3_u3", 0.20),
        ("v2_AB_real_u16_w015", "v2_AB_real_u16", 0.15),
        ("v2_ABC_sep20_u16_w015", "v2_ABC_sep20_m3cm3_u16", 0.15),
        ("v2_ABC_sep20_u16_w020", "v2_ABC_sep20_m3cm3_u16", 0.20),
        ("v2_ABC_sep20_u16_w025", "v2_ABC_sep20_m3cm3_u16", 0.25),
        ("v2_ABC_sep20_wneg00_u16_w020", "v2_ABC_sep20_m3cm3_wneg00_u16", 0.20),
        ("v2_ABC_merge05_u16_w020", "v2_ABC_merge05_m3cm3_u16", 0.20),
        ("v2_ABC_sep20_m23_u16_w020", "v2_ABC_sep20_m23_u16", 0.20),
        ("v2_ABC_sep20_um3cm3_u16_w020", "v2_ABC_sep20_um3cm3_u16", 0.20),
    ]

    m7_data = json.loads(M7_PROBES_JSON.read_text())
    out: dict[str, Any] = {
        "schema_version": "w18b_c2a_v2_stacked_replay/v1",
        "casmi_files_read": 0,
        "sealed_confirm_locked": False,
        "anacross_pots_sha256": ac_sha,
        "m7_probes_weights": m7_data["weights"],
        "baseline_0492_dev04_mrr": {m: {s: round(float(rr_0492[m][slices[s]].mean()), 6) for s in want_slices} for m in ("noref", "twins", "nolib")},
        "baseline_0494_dev04_mrr": {m: {s: round(float(rr_0494[m][slices[s]].mean()), 6) for s in want_slices} for m in ("noref", "twins", "nolib")},
        "nested_5fold_oof_on_0494": oof_summary,
        "arms_vs_0494": {},
        "arms_vs_0492": {},
        "arms_vs_v1_on_0494": {},
    }

    if not args.skip_boardsim:
        weight_presets = {
            **BAC.BOARD_WEIGHT_PRESETS,
            "m7_probes": m7_data["weights"],
            "m7_6class_active_renorm": m7_data["weights_6class_active_renorm"],
        }
        BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
        manifest = BAD.filter_manifest_by_split(read_board_manifest(), split="dev_2_3", sealed_confirm_locked=False)
        boards = BAC.sample_virtual_boards(manifest, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
        bctx = BAC.BoardSimContext(manifest, cube_dir=cube, cache_dir=BAC.DEFAULT_CACHE_DIR, load_reach=True, load_bdn=True, log=lambda *a: None)
        spec_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
        bdn_pairs: dict[Any, Any] = {}
        orig_prep = BAC._prepare_molecule_stage1_stage2
        base_prep_cache: dict[tuple[str, str, str], tuple[pd.DataFrame, set[str]]] = {}

        def _cached_base_prep(c_ctx, ds, mid, stratum, sp_spec, **kw):
            k = (str(ds), str(mid), str(stratum))
            val = base_prep_cache.get(k)
            if val is None:
                val = orig_prep(c_ctx, ds, mid, stratum, spec_0492, tau_cluster=kw.get("tau_cluster"), same_murcko_dmw_da=kw.get("same_murcko_dmw_da"))
                base_prep_cache[k] = val
            return val

        # Bit-exact parity check on board 0
        r0_raw = BAC.evaluate_board(bctx, boards[0], spec_0492, precomputed_bdn_pairs=bdn_pairs)
        BAC._prepare_molecule_stage1_stage2 = _cached_base_prep
        try:
            r0_mem = BAC.evaluate_board(bctx, boards[0], spec_0492, precomputed_bdn_pairs=bdn_pairs)
            assert np.array_equal(r0_raw["mrr"], r0_mem["mrr"]), "Memoized boardsim prep drifted!"
        finally:
            BAC._prepare_molecule_stage1_stage2 = orig_prep

        def run_bs_eval(label: str, sname: str | None, w: float, use_ac: bool):
            arm_cache: dict[tuple[str, str, str], tuple[pd.DataFrame, set[str]]] = {}

            def wrapped(c_ctx, ds, mid, stratum, sp_spec, **kw):
                k = (str(ds), str(mid), str(stratum))
                hit = arm_cache.get(k)
                if hit is not None:
                    return hit
                df, excl = _cached_base_prep(c_ctx, ds, mid, stratum, sp_spec, **kw)
                if df.empty or (not use_ac and (sname is None or w <= 0.0)):
                    arm_cache[k] = (df, excl)
                    return df, excl
                sl_idx = np.flatnonzero(df["in_shortlist"].to_numpy(dtype=bool))
                if len(sl_idx) == 0:
                    arm_cache[k] = (df, excl)
                    return df, excl
                ks = df["key"].astype(str).to_numpy()[sl_idx]
                sp_all = df["sp_all"].to_numpy(dtype=np.float64).copy()
                tot = df["tot_base"].to_numpy(dtype=np.float64).copy()
                changed = False

                if use_ac:
                    mm = ac_lut_bs.get((str(ds), str(mid)))
                    if mm:
                        pot = np.zeros(len(sl_idx), dtype=np.float64)
                        cov = np.zeros(len(sl_idx), dtype=bool)
                        for j, kk in enumerate(ks):
                            v = mm.get(kk)
                            if v is not None and np.isfinite(v):
                                pot[j] = v
                                cov[j] = True
                        if cov.sum() >= 2:
                            sp_sl = sp_all[sl_idx].copy()
                            sp_new, _ = PS.blend(sp_sl, pot, np.zeros(len(sl_idx), dtype=np.int64), 0.25, mode="raw", covered=cov)
                            sp_all[sl_idx] = sp_new
                            tot[sl_idx] = tot[sl_idx] + (sp_new - sp_sl)
                            changed = True

                if sname is not None and w > 0.0:
                    mode_m = "twins" if stratum == "Class1_twins" else "noref"
                    mm = bs_luts[sname][mode_m].get((str(ds), str(mid)))
                    if mm:
                        pot = np.zeros(len(sl_idx), dtype=np.float64)
                        cov = np.zeros(len(sl_idx), dtype=bool)
                        for j, kk in enumerate(ks):
                            v = mm.get(kk)
                            if v is not None and np.isfinite(v):
                                pot[j] = v
                                cov[j] = True
                        if cov.sum() >= 2:
                            sp_sl = sp_all[sl_idx].copy()
                            sp_new, _ = PS.blend(sp_sl, pot, np.zeros(len(sl_idx), dtype=np.int64), w, mode="raw", covered=cov)
                            sp_all[sl_idx] = sp_new
                            tot[sl_idx] = tot[sl_idx] + (sp_new - sp_sl)
                            changed = True

                if changed:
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

        def _compare(cand_r, base_r):
            comp = BAC.compare_profiles(cand_r, base_r, n_boot=2000, seed=BAC.BASE_SEED)
            comp["expected_board_mrr_m7"] = BAC.compute_expected_board_mrr(cand_r, base_r, weight_presets=weight_presets, n_boot=2000, seed=BAC.BASE_SEED)
            return comp

        log("=== Evaluating boardsim_ac dev_2_3 baselines (0.492 & 0.494) ===")
        bs_0492 = run_bs_eval("0492_base", None, 0.0, False)
        bs_0494 = run_bs_eval("0494_anacross_base", None, 0.0, True)
        c_ac = _compare(bs_0494, bs_0492)
        m7_ac = c_ac["expected_board_mrr_m7"]["presets"]["m7_probes"]
        out["sanity_0494_vs_0492_boardsim"] = c_ac
        log(f"  [SANITY 0494 vs 0492] m7={m7_ac['delta']:+.5f}[{m7_ac['ci_lo']:+.5f},{m7_ac['ci_hi']:+.5f}]")

        # Evaluate Exp 1 V1 on 0.494 FIRST so every V2 arm gets exact paired delta vs V1!
        rr_v1_on_0494 = _eval_cube("v1_exp1_routed_u16", 0.20, True)
        bs_v1_on_0494 = run_bs_eval("0494+v1_exp1_u16_w020", "v1_exp1_routed_u16", 0.20, True)

        log("=== Evaluating ALL selected arms on 0.494 (AND vs V1 AND vs 0.492) ===")
        for label, sname, w in selected_arms:
            rr4 = rr_v1_on_0494 if label == "v1_exp1_u16_w020" else _eval_cube(sname, w, True)
            assert float(np.max(np.abs(rr4["nolib"] - rr_0494["nolib"]))) == 0.0, f"nolib violated exact 0.0 on {label}!"
            dev_res4 = {
                m: {s: _paired_boot((rr4[m] - rr_0494[m])[slices[s]], n_boot=10000, seed=20261211 + i) for i, s in enumerate(want_slices)}
                for m in ("noref", "twins", "nolib")
            }
            bs_r4 = bs_v1_on_0494 if label == "v1_exp1_u16_w020" else run_bs_eval(f"0494+{label}", sname, w, True)
            bs_c4 = _compare(bs_r4, bs_0494)
            out["arms_vs_0494"][label] = {"signal": sname, "w": w, "dev04": dev_res4, "boardsim": bs_c4}

            nr4 = dev_res4["noref"]
            tw4 = dev_res4["twins"]
            m74 = bs_c4["expected_board_mrr_m7"]["presets"]["m7_probes"]
            st4 = bs_c4["by_stratum"]
            log(
                f"  [vs 0494] {label:30s} | nr: env={nr4['enveda_0_4']['delta']:+.5f} tb={nr4['timsbench']['delta']:+.5f} "
                f"pub={nr4['public_np_0_4']['delta']:+.5f} np={nr4['np_0_4']['delta']:+.5f} gnps={nr4['gnps_0_4']['delta']:+.5f} "
                f"| tw np={tw4['np_0_4']['delta']:+.5f} | m7={m74['delta']:+.5f}[{m74['ci_lo']:+.5f},{m74['ci_hi']:+.5f}] "
                f"C2A={st4['Class2A_coconut']['delta']:+.5f} C2B={st4['Class2B_unannot']['delta']:+.5f}"
            )

            # Paired V2 vs V1 on 0.494!
            if label != "v1_exp1_u16_w020":
                dev_v1 = {
                    m: {s: _paired_boot((rr4[m] - rr_v1_on_0494[m])[slices[s]], n_boot=10000, seed=20261211 + i) for i, s in enumerate(want_slices)}
                    for m in ("noref", "twins")
                }
                bs_v1 = _compare(bs_r4, bs_v1_on_0494)
                out["arms_vs_v1_on_0494"][label] = {"signal": sname, "w": w, "dev04": dev_v1, "boardsim": bs_v1}
                m7v1 = bs_v1["expected_board_mrr_m7"]["presets"]["m7_probes"]
                nrv1 = dev_v1["noref"]
                log(
                    f"    [vs V1] {label:28s} | nr: env={nrv1['enveda_0_4']['delta']:+.5f} tb={nrv1['timsbench']['delta']:+.5f} "
                    f"pub={nrv1['public_np_0_4']['delta']:+.5f} np={nrv1['np_0_4']['delta']:+.5f} "
                    f"| m7={m7v1['delta']:+.5f}[{m7v1['ci_lo']:+.5f},{m7v1['ci_hi']:+.5f}]"
                )

            # Also evaluate key champions directly vs 0.492 for full transparency!
            if label in ("v2_ABC_sep20_u16_w020", "v2_ABC_merge05_u16_w020", "v2_ABC_sep20_u3_w015", "v2_AB_real_u16_w015"):
                rr2 = _eval_cube(sname, w, False)
                assert float(np.max(np.abs(rr2["nolib"] - rr_0492["nolib"]))) == 0.0
                dev_res2 = {
                    m: {s: _paired_boot((rr2[m] - rr_0492[m])[slices[s]], n_boot=10000, seed=20261211 + i) for i, s in enumerate(want_slices)}
                    for m in ("noref", "twins", "nolib")
                }
                bs_r2 = run_bs_eval(f"0492+{label}", sname, w, False)
                bs_c2 = _compare(bs_r2, bs_0492)
                out["arms_vs_0492"][label] = {"signal": sname, "w": w, "dev04": dev_res2, "boardsim": bs_c2}
                m72 = bs_c2["expected_board_mrr_m7"]["presets"]["m7_probes"]
                nr2 = dev_res2["noref"]
                log(
                    f"    [vs 492]{label:28s} | nr: env={nr2['enveda_0_4']['delta']:+.5f} tb={nr2['timsbench']['delta']:+.5f} "
                    f"pub={nr2['public_np_0_4']['delta']:+.5f} np={nr2['np_0_4']['delta']:+.5f} "
                    f"| m7={m72['delta']:+.5f}[{m72['ci_lo']:+.5f},{m72['ci_hi']:+.5f}]"
                )

    out["seconds"] = round(time.time() - t0, 1)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n")
    log(f"DONE full audited stacked replay in {out['seconds']}s -> {args.out_json}")


if __name__ == "__main__":
    main()
