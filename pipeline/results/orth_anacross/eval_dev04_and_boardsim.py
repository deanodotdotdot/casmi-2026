#!/usr/bin/env python3
"""Reproducible 0-CU paired dev04_cube and boardsim_ac dev_2_3 evaluation for F7-AnaCross.

Evaluates F7-AnaCross (2-seed ensemble, variance-locked raw blend, stdR == 1.0, 0% prior
shrinkage) strictly paired vs the clean non-T08 0.492 base (`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`),
both standalone and stacked on top of `w15-ma1a-combiner-v2` (`MA-1A-Joint-Rxn` inside combiner_v2).

Strict locks:
  - Dev folds 0-4 only (`DEV_DATASETS`, 0 CASMI reads).
  - `boardsim_ac` split `dev_2_3` only (`sealed_confirm_locked=False`, 0 locked confirmation reads).
  - Zero `candidate_index_flags.parquet` reads outside `boardsim_ac`.
"""
from __future__ import annotations

import argparse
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

from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.evaluation import cube_hooks as CH
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.orth_anacross import prod_scorer as PS
from pipeline.paths import INPUTS, OUT
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c
from pipeline.results.w15_ma1a_lite.w13c1_blend_hook import read_board_manifest
from pipeline.subformula_ranker.scorer import _zscore_1d, apply_variance_locked_blend

OUT_DIR = Path(__file__).resolve().parent
DEFAULT_AC_SEL = OUT / "orth_anacross" / "s_sel_2seed_scorecard" / "s_sel_scores.parquet"
DEFAULT_AC_CONF = OUT / "orth_anacross" / "s_conf_2seed" / "s_conf_scores.parquet"
DEFAULT_CV2_OOF = (
    ROOT.parent
    / "mass-spec-w15-ma1a-combiner-v2"
    / "build"
    / "w15_ma1a_combiner_v2"
    / "oof_neural_scores.parquet"
)


def _paired_boot(diff: np.ndarray, *, n_boot: int = 10000, seed: int = 20261207) -> dict[str, Any]:
    diff = np.asarray(diff, dtype=np.float64)
    n = int(diff.size)
    if n == 0:
        return {"n": 0, "delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "wins": 0, "losses": 0}
    mean = float(diff.mean())
    wins = int((diff > 1e-12).sum())
    losses = int((diff < -1e-12).sum())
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
    }


def _load_anacross_scores(sel_path: Path, conf_path: Path) -> pd.DataFrame:
    ac_sel = pd.read_parquet(sel_path)
    ac_conf = pd.read_parquet(conf_path)
    df = pd.concat([ac_sel, ac_conf], ignore_index=True)
    # Verify strict dev-only universe (0 CASMI datasets)
    bad = set(df["dataset"].astype(str).unique()) - set(DC.DEV_DATASETS)
    if bad:
        raise PermissionError(f"STRICT CASMI LOCK: refused non-dev dataset(s) {sorted(bad)}")
    return df


def run_dev04_eval(ac_df: pd.DataFrame, cv2_path: Path | None) -> dict[str, Any]:
    t0 = time.time()
    cube = INPUTS / "dev04_cube"
    _, mols, base_df, channels = DC.load_cube(cube)
    ds_set = set(DC.DEV_DATASETS)
    mols_dev = mols.loc[mols["dataset"].isin(ds_set)].reset_index(drop=True)
    base_dev = base_df.loc[base_df["dataset"].isin(ds_set)].reset_index(drop=True)
    ch_dev = {
        k: v.loc[v["dataset"].isin(ds_set)].reset_index(drop=True) if "dataset" in v.columns else v
        for k, v in channels.items()
    }
    base_arr = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube)

    w13 = pq.read_table(
        INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet",
        columns=["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce"],
    ).to_pandas()
    w13 = w13[w13["dataset"].isin(ds_set)]
    w13_lut = {
        str(ds): {
            (m, k, int(r)): (float(a), float(b))
            for m, k, r, a, b in zip(
                g["molecule_id"].astype(str),
                g["key"].astype(str),
                g["orig_row"].astype(np.int64),
                g["h2"],
                g["h1_bce"],
            )
        }
        for ds, g in w13.groupby("dataset", sort=False)
    }

    ac_lut = {
        str(ds): {
            (m, k, int(r)): float(v)
            for m, k, r, v in zip(
                g["molecule_id"].astype(str),
                g["key"].astype(str),
                g["orig_row"].astype(np.int64),
                g["real"],
            )
        }
        for ds, g in ac_df.groupby("dataset", sort=False)
    }

    sp_luts: dict[str, dict[str, dict[tuple[str, str], tuple[float, float]]]] = {}
    if cv2_path is not None and cv2_path.is_file():
        sp_df = pq.read_table(cv2_path).to_pandas()
        sp_df = sp_df[sp_df["dataset"].isin(ds_set)]
        for col in ("sp_swap_fl1_oof_h0", "sp_sweep_4ch_w30_h0"):
            if col in sp_df.columns:
                sp_luts[col] = {
                    str(ds): {
                        (m, k): (float(s0), float(s1))
                        for m, k, s0, s1 in zip(
                            g["molecule_id"].astype(str),
                            g["key"].astype(str),
                            g["sp_shipped_cv2"],
                            g[col],
                        )
                    }
                    for ds, g in sp_df.groupby("dataset", sort=False)
                }

    def make_hook(cv2_col: str | None, ac_w: float):
        def _hook(ds: str, ctx: dict[str, Any]):
            tot, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
            cand = ctx["candidates"]
            sl_idx = np.flatnonzero(cand["in_shortlist"].to_numpy(dtype=bool))
            if len(sl_idx) == 0:
                return tot, lib_v, cut_v
            mids = cand["molecule_id"].astype(str).to_numpy()
            keys = cand["key"].astype(str).to_numpy()
            rows = cand["orig_row"].to_numpy(dtype=np.int64)
            mol_sl = np.asarray(ctx["mol_arr"], dtype=np.int64)[sl_idx]
            n_mol = len(ctx["mols"])
            tot = np.asarray(tot, dtype=np.float64).copy()
            if cv2_col is None:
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
                        sel = mol_sl == m
                        if sel.any():
                            zh2[sel] = _zscore_1d(h2[sel])
                            zh1[sel] = _zscore_1d(h1[sel])
                    sp_base = CH.extract_shortlist_spectral_base(tot, ctx, sl_idx)
                    sp_new, _ = apply_variance_locked_blend(
                        sp_base, zh2, zh1, mol_sl, n_mol, weight=0.015, h1_frac=0.25
                    )
                    tot[sl_idx] = np.nan_to_num(tot[sl_idx], nan=0.0) + (sp_new - sp_base)
            else:
                ds_cv = sp_luts[cv2_col].get(str(ds), {})
                if ds_cv:
                    delta = np.zeros(len(sl_idx), dtype=np.float64)
                    for j, r in enumerate(sl_idx):
                        p = ds_cv.get((mids[r], keys[r]))
                        if p is not None and np.isfinite(p[0]) and np.isfinite(p[1]):
                            delta[j] = p[1] - p[0]
                    tot[sl_idx] = np.nan_to_num(tot[sl_idx], nan=0.0) + delta
            if ac_w > 0.0:
                ds_ac = ac_lut.get(str(ds), {})
                pot = np.zeros(len(sl_idx), dtype=np.float64)
                cov = np.zeros(len(sl_idx), dtype=bool)
                for j, r in enumerate(sl_idx):
                    v = ds_ac.get((mids[r], keys[r], int(rows[r])))
                    if v is not None and np.isfinite(v):
                        pot[j] = v
                        cov[j] = True
                sp_base = CH.extract_shortlist_spectral_base(tot, ctx, sl_idx)
                sp_new, _ = PS.blend(sp_base, pot, mol_sl, ac_w, mode="raw", covered=cov)
                tot[sl_idx] = np.nan_to_num(tot[sl_idx], nan=0.0) + (sp_new - sp_base)
            return tot, lib_v, cut_v

        return _hook

    slices = J.build_slice_masks(mols_dev, tier="dev04")
    want_slices = [
        "enveda_0_4",
        "timsbench",
        "public_np_0_4",
        "np_0_4",
        "gnps_0_4",
        "dev_0_4",
        "dev_pubchem_only",
    ]
    modes = ("noref", "twins")
    ev0, _ = J._evaluate_arrangement_on_cube(
        mols_dev, base_dev, ch_dev, base_arr, tier="dev04", modes=modes, hook=make_hook(None, 0.0), cube_dir=cube
    )

    baseline_abs: dict[str, dict[str, float]] = {}
    for mode in modes:
        r0 = np.nan_to_num(ev0[f"rr_{mode}"].to_numpy(dtype=np.float64), nan=0.0)
        baseline_abs[mode] = {s: round(float(r0[slices[s]].mean()), 6) for s in want_slices if s in slices}

    arms_spec = [
        ("0492+anacross_w0.15", None, 0.15),
        ("0492+anacross_w0.25", None, 0.25),
        ("cv2_oof_h0_only", "sp_swap_fl1_oof_h0", 0.0),
        ("cv2_oof_h0+anacross_w0.25", "sp_swap_fl1_oof_h0", 0.25),
        ("cv2_w30_h0_only", "sp_sweep_4ch_w30_h0", 0.0),
        ("cv2_w30_h0+anacross_w0.25", "sp_sweep_4ch_w30_h0", 0.25),
    ]
    arms_out: dict[str, Any] = {}
    for label, ccol, aw in arms_spec:
        if ccol is not None and ccol not in sp_luts:
            continue
        ev, _ = J._evaluate_arrangement_on_cube(
            mols_dev, base_dev, ch_dev, base_arr, tier="dev04", modes=modes, hook=make_hook(ccol, aw), cube_dir=cube
        )
        arm_modes: dict[str, Any] = {}
        for mode in modes:
            r0 = np.nan_to_num(ev0[f"rr_{mode}"].to_numpy(dtype=np.float64), nan=0.0)
            r1 = np.nan_to_num(ev[f"rr_{mode}"].to_numpy(dtype=np.float64), nan=0.0)
            diff = r1 - r0
            arm_modes[mode] = {
                s: _paired_boot(diff[slices[s]], n_boot=10000, seed=20261207 + idx)
                for idx, s in enumerate(want_slices)
                if s in slices
            }
        arms_out[label] = {"cv2_col": ccol, "anacross_weight": aw, "vs_0492": arm_modes}
        print(
            f"[dev04] {label:26s} noref: env={arm_modes['noref']['enveda_0_4']['delta']:+.4f} "
            f"tims={arm_modes['noref']['timsbench']['delta']:+.4f} "
            f"pubnp={arm_modes['noref']['public_np_0_4']['delta']:+.4f} "
            f"gnps={arm_modes['noref']['gnps_0_4']['delta']:+.4f} "
            f"dev04={arm_modes['noref']['dev_0_4']['delta']:+.4f}",
            flush=True,
        )

    return {
        "schema_version": "orth_anacross_dev04_eval/v1",
        "replay_scope": "partial_answer_formula_offline_replay",
        "evaluation_caveat": (
            "Partial offline replay of saved S_sel + S_conf answer-formula-only (K_sameF >= 2) noref scorecard "
            "potentials onto the dev04 base cube (wave_d_s4_t1a + t1a_v2_t1c + uniform W13-C1 v2). Does NOT replay "
            "full-shortlist production scoring across non-answer formula groups or Reach/#59/#22. Only noref and "
            "twins are evaluated because production disables AnaCross when mode_reference is None (nolib)."
        ),
        "baseline": "wave_d_s4_t1a_v2_t1c + W13-C1 v2 uniform w=0.015 h1=0.25 (dev04 base cube, no T08, no T35)",
        "tier": "dev04",
        "modes": list(modes),
        "datasets": sorted(ds_set),
        "casmi_files_read": 0,
        "seconds": round(time.time() - t0, 2),
        "baseline_mrr": baseline_abs,
        "arms": arms_out,
    }


def run_boardsim_eval(ac_df: pd.DataFrame, cv2_path: Path | None) -> dict[str, Any]:
    t0 = time.time()
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest_full = read_board_manifest()
    manifest = BAD.filter_manifest_by_split(manifest_full, split="dev_2_3", sealed_confirm_locked=False)
    boards = BAC.sample_virtual_boards(manifest, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
    cube_dir = INPUTS / "dev04_cube"
    bctx = BAC.BoardSimContext(
        manifest,
        cube_dir=cube_dir,
        cache_dir=BAC.DEFAULT_CACHE_DIR,
        load_reach=True,
        load_bdn=True,
        log=lambda *a: None,
    )

    ac_lut = {
        (str(ds), str(mid)): dict(zip(g["key"].astype(str), g["real"].to_numpy(np.float64)))
        for (ds, mid), g in ac_df.groupby(["dataset", "molecule_id"], sort=False)
    }

    sp_arms: dict[str, dict[tuple[str, str], dict[str, float]]] = {}
    if cv2_path is not None and cv2_path.is_file():
        sp_df = pq.read_table(cv2_path).to_pandas()
        prim_pairs = set(bctx.mol_cands.keys())
        sp_df = sp_df[sp_df.apply(lambda r: (str(r["dataset"]), str(r["molecule_id"])) in prim_pairs, axis=1)]
        for col_arm in ("swap_fl1_oof_h0", "sweep_4ch_w30_h0"):
            col = f"sp_{col_arm}"
            if col in sp_df.columns:
                sp_arms[col_arm] = {
                    (str(ds), str(mid)): dict(zip(g["key"].astype(str), g[col].to_numpy(np.float64)))
                    for (ds, mid), g in sp_df.groupby(["dataset", "molecule_id"], sort=False)
                }

    spec_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    bdn_pairs: dict[Any, Any] = {}
    res_0492 = BAC.evaluate_profile_across_boards(bctx, boards, spec_0492, precomputed_bdn_pairs=bdn_pairs)
    print(f"[boardsim] 0492 baseline ready in {time.time() - t0:.1f}s", flush=True)

    orig_prep = BAC._prepare_molecule_stage1_stage2
    runs = [
        ("0492+anacross_w0.25", None, 0.25),
        ("cv2_oof_h0+anacross_w0.25", "swap_fl1_oof_h0", 0.25),
        ("cv2_w30_h0+anacross_w0.25", "sweep_4ch_w30_h0", 0.25),
    ]
    arms_out: dict[str, Any] = {}
    for label, cv2_arm, w in runs:
        if cv2_arm is not None and cv2_arm not in sp_arms:
            continue
        cv2_lk = sp_arms.get(cv2_arm) if cv2_arm else None

        def wrapped(c_ctx, ds, mid, stratum, sp_spec, **kw):
            df, excl = orig_prep(c_ctx, ds, mid, stratum, sp_spec, **kw)
            if df.empty:
                return df, excl
            sl_idx = np.flatnonzero(df["in_shortlist"].to_numpy(dtype=bool))
            if len(sl_idx) == 0:
                return df, excl
            ks = df["key"].astype(str).to_numpy()[sl_idx]
            sp_all = df["sp_all"].to_numpy(dtype=np.float64).copy()
            tot = df["tot_base"].to_numpy(dtype=np.float64).copy()
            if cv2_lk is not None:
                cm = cv2_lk.get((str(ds), str(mid)))
                if cm:
                    old_sl = sp_all[sl_idx].copy()
                    new_sl = old_sl.copy()
                    for j, k in enumerate(ks):
                        if k in cm:
                            new_sl[j] = cm[k]
                    delta = new_sl - old_sl
                    sp_all[sl_idx] = new_sl
                    tot[sl_idx] = tot[sl_idx] + delta
            if w > 0.0:
                mm = ac_lut.get((str(ds), str(mid)))
                if mm:
                    pot = np.zeros(len(sl_idx), dtype=np.float64)
                    cov = np.zeros(len(sl_idx), dtype=bool)
                    for j, k in enumerate(ks):
                        v = mm.get(k)
                        if v is not None and np.isfinite(v):
                            pot[j] = v
                            cov[j] = True
                    if cov.sum() >= 2:
                        sp_sl = sp_all[sl_idx].copy()
                        sp_new, _ = PS.blend(
                            sp_sl, pot, np.zeros(len(sl_idx), dtype=np.int64), w, mode="raw", covered=cov
                        )
                        delta = sp_new - sp_sl
                        sp_all[sl_idx] = sp_new
                        tot[sl_idx] = tot[sl_idx] + delta
            df["sp_all"] = sp_all
            df["tot_base"] = tot
            df["sp_plus_f"] = sp_all + df["formula"].to_numpy(dtype=np.float64)
            return df, excl

        BAC._prepare_molecule_stage1_stage2 = wrapped
        try:
            arm_spec = (
                replace(spec_0492, name=label, subformula_ranker_weight=0.0)
                if cv2_arm is not None
                else replace(spec_0492, name=label)
            )
            res = BAC.evaluate_profile_across_boards(bctx, boards, arm_spec, precomputed_bdn_pairs=bdn_pairs)
        finally:
            BAC._prepare_molecule_stage1_stage2 = orig_prep

        comp = BAC.compare_profiles(res, res_0492)
        eb = comp["expected_board_mrr"]["presets"]
        bs = comp["by_stratum"]
        ov = comp["overall"]
        arms_out[label] = {
            "cv2_arm": cv2_arm,
            "anacross_weight": w,
            "m6_sub1_calibrated": eb["m6_sub1_calibrated"],
            "m6_joint": eb["m6_joint"],
            "overall": ov,
            "by_stratum": bs,
        }
        print(
            f"[boardsim] {label:26s} m6_sub1={eb['m6_sub1_calibrated']['delta']:+.4f} "
            f"[{eb['m6_sub1_calibrated']['ci_lo']:+.4f},{eb['m6_sub1_calibrated']['ci_hi']:+.4f}] "
            f"| ov={ov['delta']:+.4f} | C1={bs['Class1_twins']['delta']:+.4f} "
            f"C2A={bs['Class2A_coconut']['delta']:+.4f} C2B={bs['Class2B_unannot']['delta']:+.4f}",
            flush=True,
        )

    return {
        "schema_version": "orth_anacross_boardsim_eval/v1",
        "replay_scope": "partial_answer_formula_offline_replay",
        "evaluation_caveat": (
            "Partial offline replay of saved S_sel + S_conf answer-formula-only (K_sameF >= 2) noref scorecard "
            "potentials inside boardsim_ac dev_2_3 (reference library active). Non-answer formula groups are not "
            "rescored offline; full-shortlist production semantics are verified by live pipeline smokes."
        ),
        "split": "dev_2_3",
        "sealed_confirm_locked": False,
        "casmi_files_read": 0,
        "n_boards": 20,
        "board_size": 400,
        "baseline": "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1",
        "seconds": round(time.time() - t0, 2),
        "arms": arms_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ac-sel", type=Path, default=DEFAULT_AC_SEL)
    ap.add_argument("--ac-conf", type=Path, default=DEFAULT_AC_CONF)
    ap.add_argument("--cv2-oof", type=Path, default=DEFAULT_CV2_OOF)
    ap.add_argument("--skip-boardsim", action="store_true")
    args = ap.parse_args()

    ac_df = _load_anacross_scores(args.ac_sel, args.ac_conf)
    cv2_path = args.cv2_oof if args.cv2_oof.is_file() else None

    dev04_res = run_dev04_eval(ac_df, cv2_path)
    (OUT_DIR / "dev04_cube_eval.json").write_text(json.dumps(dev04_res, indent=2) + "\n")
    print(f"Wrote {OUT_DIR / 'dev04_cube_eval.json'}", flush=True)

    if not args.skip_boardsim:
        bs_res = run_boardsim_eval(ac_df, cv2_path)
        (OUT_DIR / "boardsim_dev23_eval.json").write_text(json.dumps(bs_res, indent=2) + "\n")
        print(f"Wrote {OUT_DIR / 'boardsim_dev23_eval.json'}", flush=True)


if __name__ == "__main__":
    main()
