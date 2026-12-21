#!/usr/bin/env python3
"""Audited Paired Replay for Wave 18B Class 2A Experiment 3 (`IDF-ModCos-Ana`):
  - Full `dev04_cube` (`noref`, `twins`, `nolib`; 10k bootstrap CI + W/L/T, exact 6-decimal unrounded deltas)
  - Full `boardsim_ac dev_2_3` (`m7_probes.json` + 2k cluster-bootstrap 95% CI)
  - Strictly nested 5-fold OOF weight selection (`timsbench` 100% zero-shot holdout, `w >= 0`, `stdR == 1.0`)
  - Stacked on ALL THREE required baselines:
      1. Clean `0.492` (`wave_d_s4_t1a_v2_t1c + W13-C1 w=0.015`)
      2. Exact `0.494` (`w15_0492_anacross`, adding exact `F7-AnaCross w=0.25`)
      3. `0.494 + DreaMS-Ana` (exact `0.494` + Exp 1's `routed_all_soft_m4neg_u3 w=0.10` or
         `routed_w200_soft_m4neg_u16 w=0.20` — testing additive stacking on top of BOTH!)

Strict locks:
  - DEV_DATASETS folds 0-4 only (0 CASMI files read).
  - boardsim_ac split `dev_2_3` only (`sealed_confirm_locked=False`).
  - Analogue retrieval strictly OFF in `nolib` mode (exact 0.000000 delta asserted).
  - Exact per-molecule variance lock (`stdR == 1.0`, `0%` prior shrinkage, `flare_v1` intact, `w >= 0`).
"""
from __future__ import annotations

import argparse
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
from pipeline.subformula_ranker.scorer import _zscore_1d, apply_variance_locked_blend  # noqa: E402

WORK_DIR = OUT / "w18b_c2a_idf_modcos_ana"
EXP1_ROOT = Path("/home/dean/mass-spec-w18-c2a-dreams-ana/build/w18_c2a_dreams_ana")
ANACROSS_POTS = EXP1_ROOT / "anacross_bundle" / "full_all_potentials.parquet"
DREAMS_POTS = EXP1_ROOT / "candidate_pots.npz"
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
        "n": n, "delta": round(mean, 6), "ci_lo": round(float(lo), 6), "ci_hi": round(float(hi), 6),
        "wins": wins, "losses": losses, "ties": ties,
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


def build_luts_from_npz(
    npz_path: Path,
    sig_names: list[str],
    ds_arr: np.ndarray,
    mid_arr: np.ndarray,
    key_arr: np.ndarray,
    row_arr: np.ndarray,
):
    pz = np.load(npz_path, allow_pickle=False)
    cube_luts: dict[str, dict[str, dict[str, dict[tuple[str, str, int], float]]]] = {}
    bs_luts: dict[str, dict[str, dict[tuple[str, str], dict[str, float]]]] = {}
    for sname in sig_names:
        cube_luts[sname] = {}
        bs_luts[sname] = {}
        for mode, pfx in (("noref", "nr"), ("twins", "tw")):
            arr = pz[f"{sname}__{pfx}_val"].astype(np.float64)
            cov = pz[f"{sname}__{pfx}_cov"].astype(bool)
            assert len(arr) == len(ds_arr), f"Row mismatch: {len(arr)} vs {len(ds_arr)}"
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
    pz.close()
    return cube_luts, bs_luts


def main() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("screen", "full"), default="screen",
                    help="'screen': fast dev04_cube weight sweep + nested OOF; 'full': full dev04_cube + boardsim_ac on all 3 baselines")
    ap.add_argument("--arms", default="", help="Comma-separated label=signal:weight for 'full' mode (or 'nested_oof' weight)")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    ds_arr, mid_arr, key_arr, row_arr = load_dev04_sl_keys()

    # Load F7-AnaCross potentials (for exact 0.494)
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

    # Load Exp 1 DreaMS-Ana potentials (for 0.494 + DreaMS-Ana stacking!)
    dreams_sigs = ["routed_all_soft_m4neg_u3", "routed_w200_soft_m4neg_u16"]
    dr_cube_luts, dr_bs_luts = build_luts_from_npz(DREAMS_POTS, dreams_sigs, ds_arr, mid_arr, key_arr, row_arr)

    # Determine which IDF-ModCos-Ana signals to load
    idf_npz = WORK_DIR / "candidate_pots.npz"
    if args.mode == "screen":
        pz_keys = np.load(idf_npz, allow_pickle=False).files
        needed_sigs = sorted({k.rsplit("__", 1)[0] for k in pz_keys})
        arms_parsed = []
    else:
        arms_parsed = []
        for tok in args.arms.split(","):
            tok = tok.strip()
            if not tok:
                continue
            lbl, rest = tok.split("=", 1)
            sname, wstr = rest.rsplit(":", 1)
            arms_parsed.append((lbl.strip(), sname.strip(), float(wstr)))
        needed_sigs = sorted({s for _, s, _ in arms_parsed})

    idf_cube_luts, idf_bs_luts = build_luts_from_npz(idf_npz, needed_sigs, ds_arr, mid_arr, key_arr, row_arr)
    log(f"Loaded {len(needed_sigs)} IDF signals + F7-AnaCross + 2 DreaMS-Ana baselines in {time.time()-t0:.1f}s")

    # ---------------- Load dev04_cube ----------------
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

    def _apply_lut_blend(tot, ctx, sl_idx, mids, keys, rows, mol_sl, lut_ds: dict, w: float):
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

    def make_cube_hook(
        sname: str | None,
        w: float | dict[str, float],
        *,
        mode_for_lut: str,
        use_ac: bool,
        dreams_cfg: tuple[str, float] | None = None,
    ):
        # Support per-fold weight dict for strictly nested 5-fold OOF!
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

            # W13-C1 v2 (clean 0.492)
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

            if mode_for_lut == "nolib":
                return tot, lib_v, cut_v

            if use_ac:
                tot = _apply_lut_blend(tot, ctx, sl_idx, mids, keys, rows, mol_sl, ac_lut_cube.get(str(ds), {}), 0.25)

            if dreams_cfg is not None:
                d_sig, d_w = dreams_cfg
                tot = _apply_lut_blend(tot, ctx, sl_idx, mids, keys, rows, mol_sl, dr_cube_luts[d_sig][mode_for_lut].get(str(ds), {}), d_w)

            if sname is not None:
                if isinstance(w, dict):
                    # Per-molecule fold-specific weight (timsbench uses global mean of fold weights -> 100% zero-shot!)
                    mols_ctx = ctx["mols"]
                    folds_ctx = mols_ctx["fold"].astype(str).to_numpy()
                    ds_sig = idf_cube_luts[sname][mode_for_lut].get(str(ds), {})
                    for f_val in sorted(set(folds_ctx.tolist())):
                        wf = float(w.get(f_val, w.get("default", 0.0)))
                        if wf <= 0.0:
                            continue
                        f_mol_mask = folds_ctx == f_val
                        sel_sub = np.flatnonzero(f_mol_mask[mol_sl])
                        if len(sel_sub) == 0:
                            continue
                        sub_sl = sl_idx[sel_sub]
                        sub_ms = mol_sl[sel_sub]
                        tot = _apply_lut_blend(tot, ctx, sub_sl, mids, keys, rows, sub_ms, ds_sig, wf)
                elif w > 0.0:
                    tot = _apply_lut_blend(tot, ctx, sl_idx, mids, keys, rows, mol_sl, idf_cube_luts[sname][mode_for_lut].get(str(ds), {}), w)
            return tot, lib_v, cut_v
        return _hook

    slices = J.build_slice_masks(mols_dev, tier="dev04")
    want_slices = ["enveda_0_4", "timsbench", "public_np_0_4", "np_0_4", "gnps_0_4", "dev_0_4", "dev_pubchem_only"]

    def _eval_cube(sname, w, use_ac, dreams_cfg=None, modes=("noref", "twins", "nolib")):
        out_m = {}
        for m in modes:
            ev, _ = J._evaluate_arrangement_on_cube(
                mols_dev, base_dev, ch_dev, base_arr, tier="dev04", modes=(m,),
                hook=make_cube_hook(sname, w, mode_for_lut=m, use_ac=use_ac, dreams_cfg=dreams_cfg), cube_dir=cube,
            )
            out_m[m] = np.nan_to_num(ev[f"rr_{m}"].to_numpy(dtype=np.float64), nan=0.0)
        return out_m

    rr_0492 = _eval_cube(None, 0.0, False)
    rr_0494 = _eval_cube(None, 0.0, True)
    rr_0494_dr3 = _eval_cube(None, 0.0, True, dreams_cfg=("routed_all_soft_m4neg_u3", 0.10))
    rr_0494_dr16 = _eval_cube(None, 0.0, True, dreams_cfg=("routed_w200_soft_m4neg_u16", 0.20))

    # ---------------- SCREEN MODE: fast dev04_cube sweep + nested 5-fold OOF ----------------
    if args.mode == "screen":
        log("=== Fast dev04_cube Weight Sweep + Nested 5-Fold OOF (vs 0.492 & 0.494) ===")
        w_grid = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40]
        mol_folds = mols_dev["fold"].astype(str).to_numpy()
        mol_ds = mols_dev["dataset"].astype(str).to_numpy()
        non_tb = mol_ds != "timsbench_plant_standards"
        is_env = mol_ds == "enveda_natural_products"
        is_pub = mol_ds == "public_natural_products"
        is_gnps = mol_ds == "gnps_timstof_stress"

        screen_res: dict[str, Any] = {"vs_0492": {}, "vs_0494": {}, "nested_oof_vs_0494": {}}
        for sname in needed_sigs:
            log(f"--- Signal: {sname} ---")
            screen_res["vs_0492"][sname] = {}
            screen_res["vs_0494"][sname] = {}
            rr4_by_w: dict[float, np.ndarray] = {}
            for w in w_grid:
                r2 = _eval_cube(sname, w, False, modes=("noref",))["noref"]
                r4 = _eval_cube(sname, w, True, modes=("noref",))["noref"]
                rr4_by_w[w] = r4
                d2 = r2 - rr_0492["noref"]
                d4 = r4 - rr_0494["noref"]
                s2 = {s: round(float(d2[slices[s]].mean()), 6) for s in want_slices}
                s4 = {s: round(float(d4[slices[s]].mean()), 6) for s in want_slices}
                screen_res["vs_0492"][sname][str(w)] = s2
                screen_res["vs_0494"][sname][str(w)] = s4
                log(
                    f"  w={w:4.2f} | vs0492: env={s2['enveda_0_4']:+.6f} tb={s2['timsbench']:+.6f} pub={s2['public_np_0_4']:+.4f} gnps={s2['gnps_0_4']:+.4f} dev={s2['dev_0_4']:+.4f} "
                    f"| vs0494: env={s4['enveda_0_4']:+.6f} tb={s4['timsbench']:+.6f} pub={s4['public_np_0_4']:+.4f} gnps={s4['gnps_0_4']:+.4f} dev={s4['dev_0_4']:+.4f}"
                )

            # Strictly nested 5-fold OOF weight choice on non-timsbench (0.5*env + 0.35*pub + 0.15*gnps)
            # timsbench is 100% zero-shot (uses median of the 5 fold weights!)
            fold_ws: dict[str, float] = {}
            oof_rr4 = np.zeros_like(rr_0494["noref"])
            for f in ("0", "1", "2", "3", "4"):
                te = (mol_folds == f) & non_tb
                tr = (mol_folds != f) & non_tb
                best_w, best_sc = 0.0, -1e9
                for w in [0.0] + w_grid:
                    rr_c = rr_0494["noref"] if w == 0.0 else rr4_by_w[w]
                    d_tr = rr_c - rr_0494["noref"]
                    # Require train Enveda >= 0.0 to respect AGENTS.md non-regression
                    e_tr = float(d_tr[tr & is_env].mean())
                    p_tr = float(d_tr[tr & is_pub].mean())
                    g_tr = float(d_tr[tr & is_gnps].mean())
                    sc_tr = 0.5 * e_tr + 0.35 * p_tr + 0.15 * g_tr if e_tr >= -1e-6 else -1e6
                    if sc_tr > best_sc:
                        best_sc = sc_tr
                        best_w = w
                fold_ws[f] = best_w
                oof_rr4[te] = rr_0494["noref"][te] if best_w == 0.0 else rr4_by_w[best_w][te]
            tb_w = float(np.median(list(fold_ws.values())))
            tb_mask = ~non_tb
            oof_rr4[tb_mask] = rr_0494["noref"][tb_mask] if tb_w == 0.0 else rr4_by_w[tb_w][tb_mask]
            d_oof = oof_rr4 - rr_0494["noref"]
            oof_s = {s: round(float(d_oof[slices[s]].mean()), 6) for s in want_slices}
            screen_res["nested_oof_vs_0494"][sname] = {"fold_ws": fold_ws, "tb_zeroshot_w": tb_w, "deltas": oof_s}
            log(
                f"  [NESTED 5-FOLD OOF vs 0494] ws={list(fold_ws.values())} tb_w={tb_w:.2f} -> "
                f"env={oof_s['enveda_0_4']:+.6f} tb={oof_s['timsbench']:+.6f} pub={oof_s['public_np_0_4']:+.4f} "
                f"gnps={oof_s['gnps_0_4']:+.4f} dev={oof_s['dev_0_4']:+.4f}"
            )

        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps({"schema_version": "w18b_idf_screen/v1", "casmi_files_read": 0, **screen_res, "seconds": round(time.time() - t0, 1)}, indent=2) + "\n")
        log(f"SCREEN COMPLETE in {time.time()-t0:.1f}s -> {args.out_json}")
        return

    # ---------------- FULL MODE: dev04_cube + boardsim_ac dev_2_3 across ALL 3 baselines ----------------
    m7_data = json.loads(M7_PROBES_JSON.read_text())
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

    # Bit-exact parity verification of memoized prep
    r0_raw = BAC.evaluate_board(bctx, boards[0], spec_0492, precomputed_bdn_pairs=bdn_pairs)
    BAC._prepare_molecule_stage1_stage2 = _cached_base_prep
    try:
        r0_mem = BAC.evaluate_board(bctx, boards[0], spec_0492, precomputed_bdn_pairs=bdn_pairs)
        assert np.array_equal(r0_raw["mrr"], r0_mem["mrr"]), "Memoized boardsim prep drifted!"
    finally:
        BAC._prepare_molecule_stage1_stage2 = orig_prep

    def _blend_bs_lut(sp_all, tot, sl_idx, ks, mm: dict | None, w: float) -> bool:
        if not mm or w <= 0.0:
            return False
        pot = np.zeros(len(sl_idx), dtype=np.float64)
        cov = np.zeros(len(sl_idx), dtype=bool)
        for j, kk in enumerate(ks):
            v = mm.get(kk)
            if v is not None and np.isfinite(v):
                pot[j] = v
                cov[j] = True
        if cov.sum() >= 2:
            sp_sl = sp_all[sl_idx].copy()
            sp_new, bst = PS.blend(sp_sl, pot, np.zeros(len(sl_idx), dtype=np.int64), w, mode="raw", covered=cov)
            assert bst["max_abs_std_ratio_err"] < 1e-10, bst
            sp_all[sl_idx] = sp_new
            tot[sl_idx] = tot[sl_idx] + (sp_new - sp_sl)
            return True
        return False

    def run_bs_eval(label: str, sname: str | None, w: float, *, use_ac: bool, dreams_cfg: tuple[str, float] | None = None):
        arm_cache: dict[tuple[str, str, str], tuple[pd.DataFrame, set[str]]] = {}

        def wrapped(c_ctx, ds, mid, stratum, sp_spec, **kw):
            k = (str(ds), str(mid), str(stratum))
            hit = arm_cache.get(k)
            if hit is not None:
                return hit
            df, excl = _cached_base_prep(c_ctx, ds, mid, stratum, sp_spec, **kw)
            if df.empty or (not use_ac and dreams_cfg is None and (sname is None or w <= 0.0)):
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
            mode_m = "twins" if stratum == "Class1_twins" else "noref"

            if use_ac:
                changed |= _blend_bs_lut(sp_all, tot, sl_idx, ks, ac_lut_bs.get((str(ds), str(mid))), 0.25)
            if dreams_cfg is not None:
                d_sig, d_w = dreams_cfg
                changed |= _blend_bs_lut(sp_all, tot, sl_idx, ks, dr_bs_luts[d_sig][mode_m].get((str(ds), str(mid))), d_w)
            if sname is not None and w > 0.0:
                changed |= _blend_bs_lut(sp_all, tot, sl_idx, ks, idf_bs_luts[sname][mode_m].get((str(ds), str(mid))), w)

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

    bs_0492 = run_bs_eval("0492_base", None, 0.0, use_ac=False)
    bs_0494 = run_bs_eval("0494_anacross", None, 0.0, use_ac=True)
    bs_0494_dr3 = run_bs_eval("0494_dreams_u3", None, 0.0, use_ac=True, dreams_cfg=("routed_all_soft_m4neg_u3", 0.10))
    bs_0494_dr16 = run_bs_eval("0494_dreams_u16", None, 0.0, use_ac=True, dreams_cfg=("routed_w200_soft_m4neg_u16", 0.20))

    c_ac = _compare(bs_0494, bs_0492)
    m7_ac = c_ac["expected_board_mrr_m7"]["presets"]["m7_probes"]
    log(f"  [SANITY 0494 vs 0492] m7={m7_ac['delta']:+.4f}[{m7_ac['ci_lo']:+.4f},{m7_ac['ci_hi']:+.4f}] C2A={c_ac['by_stratum']['Class2A_coconut']['delta']:+.4f} C2B={c_ac['by_stratum']['Class2B_unannot']['delta']:+.4f}")

    out: dict[str, Any] = {
        "schema_version": "w18b_idf_full_replay/v1",
        "casmi_files_read": 0,
        "sealed_confirm_locked": False,
        "m7_probes_weights": m7_data["weights"],
        "sanity_0494_vs_0492": c_ac,
        "arms_vs_0492": {},
        "arms_vs_0494": {},
        "arms_vs_0494_plus_dreams": {},
    }

    for label, sname, w in arms_parsed:
        # 1. vs 0.492
        rr2 = _eval_cube(sname, w, False)
        assert float(np.max(np.abs(rr2["nolib"] - rr_0492["nolib"]))) == 0.0, "nolib violated exact 0.0!"
        dev2 = {m: {s: _paired_boot((rr2[m] - rr_0492[m])[slices[s]], n_boot=10000, seed=20261211 + i) for i, s in enumerate(want_slices)} for m in ("noref", "twins", "nolib")}
        bs2 = _compare(run_bs_eval(f"0492+{label}", sname, w, use_ac=False), bs_0492)
        out["arms_vs_0492"][label] = {"signal": sname, "w": w, "dev04": dev2, "boardsim": bs2}
        m7 = bs2["expected_board_mrr_m7"]["presets"]["m7_probes"]
        st = bs2["by_stratum"]
        log(
            f"  [vs 0492]    {label:24s} | nr: env={dev2['noref']['enveda_0_4']['delta']:+.6f} tb={dev2['noref']['timsbench']['delta']:+.6f} "
            f"pub={dev2['noref']['public_np_0_4']['delta']:+.4f} gnps={dev2['noref']['gnps_0_4']['delta']:+.4f} dev={dev2['noref']['dev_0_4']['delta']:+.4f} "
            f"| m7={m7['delta']:+.4f}[{m7['ci_lo']:+.4f},{m7['ci_hi']:+.4f}] C2A={st['Class2A_coconut']['delta']:+.4f}[{st['Class2A_coconut']['ci_lo']:+.4f},{st['Class2A_coconut']['ci_hi']:+.4f}] C2B={st['Class2B_unannot']['delta']:+.4f}"
        )

        # 2. vs exact 0.494
        rr4 = _eval_cube(sname, w, True)
        assert float(np.max(np.abs(rr4["nolib"] - rr_0494["nolib"]))) == 0.0, "nolib violated exact 0.0!"
        dev4 = {m: {s: _paired_boot((rr4[m] - rr_0494[m])[slices[s]], n_boot=10000, seed=20261211 + i) for i, s in enumerate(want_slices)} for m in ("noref", "twins", "nolib")}
        bs4 = _compare(run_bs_eval(f"0494+{label}", sname, w, use_ac=True), bs_0494)
        out["arms_vs_0494"][label] = {"signal": sname, "w": w, "dev04": dev4, "boardsim": bs4}
        m7 = bs4["expected_board_mrr_m7"]["presets"]["m7_probes"]
        st = bs4["by_stratum"]
        log(
            f"  [vs 0494]    {label:24s} | nr: env={dev4['noref']['enveda_0_4']['delta']:+.6f} tb={dev4['noref']['timsbench']['delta']:+.6f} "
            f"pub={dev4['noref']['public_np_0_4']['delta']:+.4f} gnps={dev4['noref']['gnps_0_4']['delta']:+.4f} dev={dev4['noref']['dev_0_4']['delta']:+.4f} "
            f"| m7={m7['delta']:+.4f}[{m7['ci_lo']:+.4f},{m7['ci_hi']:+.4f}] C2A={st['Class2A_coconut']['delta']:+.4f}[{st['Class2A_coconut']['ci_lo']:+.4f},{st['Class2A_coconut']['ci_hi']:+.4f}] C2B={st['Class2B_unannot']['delta']:+.4f}"
        )

        # 3. vs 0.494 + DreaMS-Ana (match tier: u3 -> routed_all_u3 w=0.10, u16 -> routed_w200_u16 w=0.20)
        is_u16 = "_u16" in sname
        d_cfg = ("routed_w200_soft_m4neg_u16", 0.20) if is_u16 else ("routed_all_soft_m4neg_u3", 0.10)
        rr_base_d = rr_0494_dr16 if is_u16 else rr_0494_dr3
        bs_base_d = bs_0494_dr16 if is_u16 else bs_0494_dr3

        rr4d = _eval_cube(sname, w, True, dreams_cfg=d_cfg)
        assert float(np.max(np.abs(rr4d["nolib"] - rr_base_d["nolib"]))) == 0.0, "nolib violated exact 0.0!"
        dev4d = {m: {s: _paired_boot((rr4d[m] - rr_base_d[m])[slices[s]], n_boot=10000, seed=20261211 + i) for i, s in enumerate(want_slices)} for m in ("noref", "twins", "nolib")}
        bs4d = _compare(run_bs_eval(f"0494+Dr+{label}", sname, w, use_ac=True, dreams_cfg=d_cfg), bs_base_d)
        out["arms_vs_0494_plus_dreams"][label] = {"signal": sname, "w": w, "dreams_baseline": d_cfg, "dev04": dev4d, "boardsim": bs4d}
        m7 = bs4d["expected_board_mrr_m7"]["presets"]["m7_probes"]
        st = bs4d["by_stratum"]
        log(
            f"  [vs 0494+Dr] {label:24s} | nr: env={dev4d['noref']['enveda_0_4']['delta']:+.6f} tb={dev4d['noref']['timsbench']['delta']:+.6f} "
            f"pub={dev4d['noref']['public_np_0_4']['delta']:+.4f} gnps={dev4d['noref']['gnps_0_4']['delta']:+.4f} dev={dev4d['noref']['dev_0_4']['delta']:+.4f} "
            f"| m7={m7['delta']:+.4f}[{m7['ci_lo']:+.4f},{m7['ci_hi']:+.4f}] C2A={st['Class2A_coconut']['delta']:+.4f}[{st['Class2A_coconut']['ci_lo']:+.4f},{st['Class2A_coconut']['ci_hi']:+.4f}] C2B={st['Class2B_unannot']['delta']:+.4f}"
        )

    out["seconds"] = round(time.time() - t0, 1)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n")
    log(f"FULL REPLAY COMPLETE in {out['seconds']}s -> {args.out_json}")


if __name__ == "__main__":
    main()
