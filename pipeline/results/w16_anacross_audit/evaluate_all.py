#!/usr/bin/env python3
"""Full offline evaluation for Wave 16 Experiment 4A (0 CU local CPU).

Runs after GPU scoring of the 5 packed bundles (full_all, full_real, full_fallback,
sconf_real, sconf_fallback) completes:
  1. Part A.2: Frozen S_conf (881 mols) orth_scorecard/v1 + exposure_did_vs_flare_v2
     comparing shipped baseline all-relatives vs real-only vs e180-fallback (+ gates).
  2. Part A.3 & Part B: True full-shortlist replay (prod_scorer.py exact semantics,
     CH.shortlist_mask, stdR==1.0, 0% prior shrinkage, nolib skipped) vs partial
     answer-formula-only replay on dev04_cube (is_dev04==True) and boardsim_ac dev_2_3:
       - Relative modes: all_relatives, real_only, e180_fallback
       - Quality gates: max_rel_tanimoto >= {0.45, 0.50, 0.60}, min_real_relatives >= {1, 2}
       - Weight sweep: {0.05, 0.10, 0.15, 0.25}
       - Bases: clean 0.492, w15_ma1a_cv2_0492 (w30), cv2_oof_h0
  3. Detailed TIMS Bench slip molecule ev-054ce0e8ddfa13d8 diagnostic across all variants.

Strict locks:
  - is_dev04 == True (folds 0-4) and DEV_DATASETS only; boardsim_ac split dev_2_3 only.
  - ZERO CASMI, ZERO sealed_1_3, ZERO external_check reads.
  - Uses pipeline.evaluation.cube_hooks.shortlist_mask (never np.asarray(ctx["short"], dtype=bool)).
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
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
from pipeline.evaluation import cube_hooks as CH
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.evaluation import orthogonal_scorecard as OS
from pipeline.orth_anacross import prod_scorer as PS
from pipeline.orth_anacross import score_s_sel as SS
from pipeline.orth_anacross import scoring as SC
from pipeline.orth_anacross import slates as SL
from pipeline.paths import INPUTS, OUT
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c
from pipeline.results.w15_ma1a_lite.w13c1_blend_hook import read_board_manifest
from pipeline.results.w16_anacross_audit.pack_bundles import compute_recon_digest
from pipeline.subformula_ranker.scorer import _zscore_1d, apply_variance_locked_blend

OUT_DIR = Path(__file__).resolve().parent
BUNDLES_DIR = OUT / "w16_anacross_audit" / "bundles"
SCORED_DIR = OUT / "w16_anacross_audit" / "scored"

BASELINE_SCONF_SCORES = Path(
    "/home/dean/mass-spec-2-544246-s2-anacross-prod/build/orth_anacross/s_conf_2seed/s_conf_scores.parquet"
)
BASELINE_SSEL_SCORES = Path(
    "/home/dean/mass-spec-2-544246-s2-anacross-prod/build/orth_anacross/s_sel_2seed_scorecard/s_sel_scores.parquet"
)
PACK_DIR = Path("/home/dean/mass-spec-2-544246-s1b-anacross/build/orth_anacross/pack_anacross")
CV2_OOF_PATH = Path("/home/dean/mass-spec-w15-ma1a-combiner-v2/build/w15_ma1a_combiner_v2/oof_neural_scores.parquet")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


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


def reconstruct_bundle_df(name: str) -> pd.DataFrame:
    """Fail-closed reconstruction of exact per-row least-squares potentials verifying bundle & recon digests."""
    bpath = BUNDLES_DIR / f"{name}.npz"
    zpath = SCORED_DIR / f"{name}_z.npz"
    lpath = BUNDLES_DIR / f"{name}_layout.json"
    mpath = BUNDLES_DIR / f"{name}_meta.parquet"
    layout_str = lpath.read_text()
    meta_df = pd.read_parquet(mpath)
    got_recon = compute_recon_digest(meta_df, layout_str)
    ident = SC.bundle_identity(bpath)
    if ident["recon_digest"] != got_recon:
        raise ValueError(f"{name}: recon_digest mismatch ({ident['recon_digest'][:12]} != {got_recon[:12]})")
    with open(zpath, "rb") as fh:
        zf = np.load(fh, allow_pickle=False)
        z_ens = zf["z_ens"]
        if str(zf["bundle_digest"][0]) != ident["bundle_digest"]:
            raise ValueError(f"{name}: z bundle_digest mismatch")
        if str(zf["recon_digest"][0]) != got_recon:
            raise ValueError(f"{name}: z recon_digest mismatch")
    layout = json.loads(layout_str)

    refs = layout["refs"]
    contexts = layout["contexts"]
    zs: dict[tuple[int, int], dict[int, np.ndarray]] = {}
    for j, (ci, qi, si, m) in enumerate(refs):
        k = len(contexts[ci]["slates"][m])
        zs.setdefault((ci, si), {})[m] = z_ens[j, :k].astype(np.float64)

    ctx_pots: dict[int, np.ndarray] = {}
    ctx_valid: dict[int, bool] = {}
    for cx in contexts:
        ci = cx["ci"]
        n = len(cx["nodes"])
        n_specs = cx["n_specs"]
        slates = [np.asarray(sl, np.int64) for sl in cx["slates"]]
        if n < 2 or n_specs == 0:
            ctx_pots[ci] = np.zeros(n, np.float64)
            ctx_valid[ci] = False
            continue
        phis = [SL.ls_potential(n, slates, [zs[(ci, si)][m] for m in range(len(slates))]) for si in range(n_specs)]
        ph = np.mean(phis, axis=0)
        ok = bool(np.all(np.isfinite(ph)) and float(np.std(ph)) > PS.STD_EPS)
        ctx_pots[ci] = ph if ok else np.zeros(n, np.float64)
        ctx_valid[ci] = ok

    pots = np.zeros(len(meta_df), np.float64)
    cov = np.zeros(len(meta_df), bool)
    for i, (ci, pos) in enumerate(zip(meta_df["ctx_id"].to_numpy(), meta_df["node_pos"].to_numpy())):
        ci_i = int(ci)
        if ctx_valid[ci_i]:
            pots[i] = float(ctx_pots[ci_i][int(pos)])
            cov[i] = True
    meta_df["pot"] = pots
    meta_df["covered"] = cov
    return meta_df


def run_sconf_eval(sconf_dfs: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Evaluate frozen S_conf (881 mols): orth_scorecard/v1 + exposure_did_vs_flare_v2."""
    log("Evaluating frozen S_conf (881 mols) scorecard + exposure_did...")
    U = OS.load_dev04_universe(population="all", exclude_inspected=True).restrict("conf")
    assert U.provenance["n_external_check_rows_loaded"] == 0
    rows = U.rows

    # Exposure categories from pack_anacross
    exp_cat = SS.exposure_categories(PACK_DIR, rows["key"].astype(str).tolist())
    # Tanimoto-to-answer bins for exposure_did (same as score_s_sel.py)
    tbin = pd.cut(
        rows["tanimoto_to_answer"].to_numpy(dtype=np.float64) if "tanimoto_to_answer" in rows.columns else np.zeros(len(rows)),
        bins=[-0.01, 0.2, 0.35, 0.5, 0.7, 1.01],
        labels=["0-0.2", "0.2-0.35", "0.35-0.5", "0.5-0.7", "0.7-1.0"],
    ).astype(str)
    # Build helper frame for exposure_did (using flare_v2 as control, same as score_s_sel.py)
    base_did = pd.DataFrame({
        "dataset": rows["dataset"].astype(str),
        "molecule_id": rows["molecule_id"].astype(str),
        "key": rows["key"].astype(str),
        "orig_row": rows["orig_row"].to_numpy(dtype=np.int64),
        "is_answer": rows["is_answer"].to_numpy(dtype=bool),
        "scaffold_group_id": rows["scaffold_group_id"].astype(str) if "scaffold_group_id" in rows.columns else rows["molecule_id"].astype(str),
        "exposure": exp_cat,
        "tbin": tbin,
        "flare_v2": rows["flare_v2"].to_numpy(dtype=np.float64) if "flare_v2" in rows.columns else np.nan,
    })

    # Load baseline S_conf scores
    base_sc = pd.read_parquet(BASELINE_SCONF_SCORES)
    base_lut = {
        (str(d), str(m), str(k), int(r)): float(v)
        for d, m, k, r, v in zip(base_sc["dataset"], base_sc["molecule_id"], base_sc["key"], base_sc["orig_row"], base_sc["real"])
    }

    def align_to_U(df: pd.DataFrame | None, lut: dict | None = None, *, min_t: float = 0.0, min_real: int = 0) -> np.ndarray:
        if lut is None:
            assert df is not None
            mask = df["covered"].to_numpy(dtype=bool)
            if min_t > 0.0:
                mask = mask & (df["max_rel_tanimoto"].to_numpy(dtype=np.float64) >= min_t)
            if min_real > 0:
                mask = mask & (df["n_rel_real"].to_numpy(dtype=np.int64) >= min_real)
            lut = {
                (str(d), str(m), str(k), int(r)): (float(p) if ok else 0.0)
                for d, m, k, r, p, ok in zip(
                    df["dataset"], df["molecule_id"], df["key"], df["orig_row"], df["pot"], mask
                )
            }
        arr = np.full(len(rows), np.nan, np.float64)
        for i, (d, m, k, r) in enumerate(
            zip(rows["dataset"].astype(str), rows["molecule_id"].astype(str), rows["key"].astype(str), rows["orig_row"].to_numpy(np.int64))
        ):
            v = lut.get((d, m, k, int(r)))
            if v is not None:
                arr[i] = v
        return arr

    # Align S_conf rows from full_all / full_real (matching answer-formula contexts inside full_shortlist)
    arms: list[tuple[str, np.ndarray]] = [
        ("baseline_shipped_all", align_to_U(None, base_lut)),
        ("full_all_xset", align_to_U(sconf_dfs["full_all"])),
        ("real_only", align_to_U(sconf_dfs["full_real"])),
        ("real_fallback_hybrid", align_to_U(sconf_dfs["full_fallback_hybrid"])),
        ("real_only_t045", align_to_U(sconf_dfs["full_real"], min_t=0.45)),
        ("real_only_t050", align_to_U(sconf_dfs["full_real"], min_t=0.50)),
        ("real_only_t060", align_to_U(sconf_dfs["full_real"], min_t=0.60)),
        ("real_only_min2", align_to_U(sconf_dfs["full_real"], min_real=2)),
        ("real_only_t045_min2", align_to_U(sconf_dfs["full_real"], min_t=0.45, min_real=2)),
    ]

    out: dict[str, Any] = {}
    for label, s_arr in arms:
        sig_df = pd.DataFrame({c: rows[c] for c in OS.KEY_COLS})
        sig_df["score"] = s_arr
        sc = OS.evaluate_signal(
            U, sig_df, name=f"anacross_{label}",
            n_knockoffs=20, n_boot=2000, seed=20261207,
        )
        bf_nat = sc["axis_c"]["B_full|native|S"]
        bf_rn = sc["axis_c"]["B_full|rank_normal|S"]
        did_df = base_did.copy()
        did_df["sig"] = s_arr
        did = SS.exposure_did(did_df, "sig", "flare_v2", n_boot=2000)

        rec = {
            "frac_nonzero": round(float((np.isfinite(s_arr) & (np.abs(s_arr) > 1e-12)).mean()), 4),
            "B_full_native_np_eq_union": bf_nat["union"]["population"]["np_eq"],
            "B_full_native_np_eq_linear": bf_nat["linear"]["population"]["np_eq"],
            "B_full_native_np_eq_nonlinear": bf_nat["nonlinear"]["population"]["np_eq"],
            "B_full_rank_normal_np_eq_union": bf_rn["union"]["population"]["np_eq"],
            "per_dataset_native_union": {
                ds_k: bf_nat["union"]["population"][ds_k]
                for ds_k in ("enveda_0_4", "public_np_0_4", "gnps_0_4", "timsbench")
                if ds_k in bf_nat["union"]["population"]
            },
            "exposure_did_vs_flare_v2": did,
        }
        out[label] = rec
        env_u = rec["per_dataset_native_union"].get("enveda_0_4", {}).get("point", 0.0)
        tims_u = rec["per_dataset_native_union"].get("timsbench", {}).get("point", 0.0)
        np_u = rec["B_full_native_np_eq_union"]["point"]
        did_tp = did.get("train_pos", {}).get("did_signal_minus_control", {}).get("mean_dz")
        did_hi = (did.get("train_pos", {}).get("did_signal_minus_control", {}).get("ci95") or [None, None])[1]
        log(
            f"[S_conf] {label:24s} np_eq_union={np_u:+.5f} | env={env_u:+.5f} tims={tims_u:+.5f} | "
            f"exp_DiD={did_tp:+.4f} (ci_hi={did_hi:+.4f}, {did['gate']['status_strict']})"
        )
    return out


def build_pot_lut(
    df: pd.DataFrame,
    *,
    answer_formula_only: bool = False,
    min_t: float = 0.0,
    min_real: int = 0,
    gate_mode: str = "row",
) -> dict[str, dict[tuple[str, str, int], float]]:
    """Build {dataset: {(molecule_id, key, orig_row): potential}} with optional gating."""
    d = df[df["covered"].to_numpy(dtype=bool)].copy()
    if answer_formula_only:
        ans_fks = d.loc[d["is_answer"].astype(bool), ["dataset", "molecule_id", "formula_key"]].drop_duplicates()
        d = d.merge(ans_fks, on=["dataset", "molecule_id", "formula_key"], how="inner")
    if min_t > 0.0 or min_real > 0:
        if gate_mode == "row":
            ok = np.ones(len(d), bool)
            if min_t > 0.0:
                ok &= d["max_rel_tanimoto"].to_numpy(dtype=np.float64) >= min_t
            if min_real > 0:
                ok &= d["n_rel_real"].to_numpy(dtype=np.int64) >= min_real
            d = d.loc[ok]
        elif gate_mode == "context":
            # Gate whole formula context if its mean max_rel_tanimoto < min_t or mean n_rel_real < min_real
            grp = d.groupby("ctx_id")
            keep_ctx = pd.Series(True, index=grp.groups.keys())
            if min_t > 0.0:
                keep_ctx &= grp["max_rel_tanimoto"].mean() >= min_t
            if min_real > 0:
                keep_ctx &= grp["n_rel_real"].mean() >= min_real
            valid_ci = set(keep_ctx[keep_ctx].index.tolist())
            d = d[d["ctx_id"].isin(valid_ci)]
    return {
        str(ds): {
            (m, k, int(r)): float(v)
            for m, k, r, v in zip(
                g["molecule_id"].astype(str),
                g["key"].astype(str),
                g["orig_row"].to_numpy(dtype=np.int64),
                g["pot"].to_numpy(dtype=np.float64),
            )
        }
        for ds, g in d.groupby("dataset", sort=False)
    }


def run_dev04_replay(full_dfs: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """True full-shortlist vs partial answer-formula-only replay on dev04_cube (is_dev04 == True)."""
    t0 = time.time()
    log("Running dev04_cube true full-shortlist + gating + weight sweep...")
    cube = INPUTS / "dev04_cube"
    _, mols, base_df, channels = DC.load_cube(cube)
    ds_set = set(DC.DEV_DATASETS)
    # Strictly filter is_dev04 == True AND DEV_DATASETS
    mols_dev = mols.loc[mols["is_dev04"].astype(bool) & mols["dataset"].isin(ds_set)].reset_index(drop=True)
    dev_pairs = set(zip(mols_dev["dataset"].astype(str), mols_dev["molecule_id"].astype(str)))
    base_dev = base_df.loc[
        [p in dev_pairs for p in zip(base_df["dataset"].astype(str), base_df["molecule_id"].astype(str))]
    ].reset_index(drop=True)
    ch_dev = {}
    for k, v in channels.items():
        if "dataset" in v.columns and "molecule_id" in v.columns:
            ch_dev[k] = v.loc[
                [p in dev_pairs for p in zip(v["dataset"].astype(str), v["molecule_id"].astype(str))]
            ].reset_index(drop=True)
        else:
            ch_dev[k] = v
    base_arr = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube)

    # Load W13-C1 v2 scores for clean 0.492 base
    w13 = pq.read_table(
        INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet",
        columns=["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce"],
    ).to_pandas()
    w13 = w13[w13["dataset"].isin(ds_set)]
    w13_lut = {
        str(ds): {
            (m, k, int(r)): (float(a), float(b))
            for m, k, r, a, b in zip(
                g["molecule_id"].astype(str), g["key"].astype(str),
                g["orig_row"].astype(np.int64), g["h2"], g["h1_bce"],
            )
        }
        for ds, g in w13.groupby("dataset", sort=False)
    }

    # Load combiner_v2 OOF scores (w30 and oof_h0)
    sp_luts: dict[str, dict[str, dict[tuple[str, str], tuple[float, float]]]] = {}
    if CV2_OOF_PATH.is_file():
        sp_df = pq.read_table(CV2_OOF_PATH).to_pandas()
        sp_df = sp_df[sp_df["dataset"].isin(ds_set)]
        for col in ("sp_swap_fl1_oof_h0", "sp_sweep_4ch_w30_h0"):
            if col in sp_df.columns:
                sp_luts[col] = {
                    str(ds): {
                        (m, k): (float(s0), float(s1))
                        for m, k, s0, s1 in zip(
                            g["molecule_id"].astype(str), g["key"].astype(str),
                            g["sp_shipped_cv2"], g[col],
                        )
                    }
                    for ds, g in sp_df.groupby("dataset", sort=False)
                }

    # Also build shipped partial replay LUT (s_sel + s_conf) for exact comparison
    shipped_partial_df = pd.concat([pd.read_parquet(BASELINE_SSEL_SCORES), pd.read_parquet(BASELINE_SCONF_SCORES)], ignore_index=True)
    shipped_partial_lut = {
        str(ds): {
            (m, k, int(r)): float(v)
            for m, k, r, v in zip(
                g["molecule_id"].astype(str), g["key"].astype(str),
                g["orig_row"].astype(np.int64), g["real"],
            )
            if np.isfinite(v)
        }
        for ds, g in shipped_partial_df.groupby("dataset", sort=False)
    }

    # Build all potential LUTs
    pot_luts: dict[str, dict[str, dict[tuple[str, str, int], float]]] = {
        "partial_shipped": shipped_partial_lut,
        "partial_full_all_af": build_pot_lut(full_dfs["full_all"], answer_formula_only=True),
        "partial_full_real_af": build_pot_lut(full_dfs["full_real"], answer_formula_only=True),
        "full_all": build_pot_lut(full_dfs["full_all"]),
        "full_real": build_pot_lut(full_dfs["full_real"]),
        "full_fallback": build_pot_lut(full_dfs["full_fallback"]),
        "full_real_t045": build_pot_lut(full_dfs["full_real"], min_t=0.45, gate_mode="row"),
        "full_real_t050": build_pot_lut(full_dfs["full_real"], min_t=0.50, gate_mode="row"),
        "full_real_t060": build_pot_lut(full_dfs["full_real"], min_t=0.60, gate_mode="row"),
        "full_real_min1": build_pot_lut(full_dfs["full_real"], min_real=1, gate_mode="row"),
        "full_real_min2": build_pot_lut(full_dfs["full_real"], min_real=2, gate_mode="row"),
        "full_real_t050_min2": build_pot_lut(full_dfs["full_real"], min_t=0.50, min_real=2, gate_mode="row"),
        "full_real_ctx_t050": build_pot_lut(full_dfs["full_real"], min_t=0.50, gate_mode="context"),
        "full_all_t050_min2": build_pot_lut(full_dfs["full_all"], min_t=0.50, min_real=2, gate_mode="row"),
    }

    def make_hook(cv2_col: str | None, lut_name: str | None, ac_w: float):
        ac_lut = pot_luts[lut_name] if lut_name is not None else None

        def _hook(ds: str, ctx: dict[str, Any]):
            tot, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
            cand = ctx["candidates"]
            # Strictly use CH.shortlist_mask (never np.asarray(ctx["short"], dtype=bool))
            sl_mask = CH.shortlist_mask(len(tot), ctx)
            sl_idx = np.flatnonzero(sl_mask)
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
            if ac_lut is not None and ac_w > 0.0:
                ds_ac = ac_lut.get(str(ds), {})
                pot = np.zeros(len(sl_idx), dtype=np.float64)
                cov = np.zeros(len(sl_idx), dtype=bool)
                for j, r in enumerate(sl_idx):
                    v = ds_ac.get((mids[r], keys[r], int(rows[r])))
                    if v is not None and np.isfinite(v):
                        pot[j] = v
                        cov[j] = True
                sp_base = CH.extract_shortlist_spectral_base(tot, ctx, sl_idx)
                sp_new, bst = PS.blend(sp_base, pot, mol_sl, ac_w, mode="raw", covered=cov)
                assert bst["max_abs_std_ratio_err"] < 1e-10, f"stdR violated: {bst}"
                tot[sl_idx] = np.nan_to_num(tot[sl_idx], nan=0.0) + (sp_new - sp_base)
            return tot, lib_v, cut_v

        return _hook

    slices = J.build_slice_masks(mols_dev, tier="dev04")
    want_slices = [
        "enveda_0_4", "timsbench", "public_np_0_4", "np_0_4",
        "gnps_0_4", "dev_0_4", "dev_pubchem_only",
    ]
    modes = ("noref", "twins")

    # Evaluate the 3 baselines first
    bases = {
        "0492": None,
        "w30": "sp_sweep_4ch_w30_h0",
        "oof_h0": "sp_swap_fl1_oof_h0",
    }
    base_evs: dict[str, pd.DataFrame] = {}
    base_abs: dict[str, dict[str, dict[str, float]]] = {}
    for bkey, ccol in bases.items():
        if ccol is not None and ccol not in sp_luts:
            continue
        ev, _ = J._evaluate_arrangement_on_cube(
            mols_dev, base_dev, ch_dev, base_arr, tier="dev04", modes=modes,
            hook=make_hook(ccol, None, 0.0), cube_dir=cube,
        )
        base_evs[bkey] = ev
        base_abs[bkey] = {
            mode: {
                s: round(float(np.nan_to_num(ev[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)[slices[s]].mean()), 6)
                for s in want_slices if s in slices
            }
            for mode in modes
        }

    # Build arm list:
    # 1. Partial vs Full-Shortlist comparison at w=0.25 on all 3 bases
    # 2. Weight sweep {0.05, 0.10, 0.15, 0.25} for full_all, full_real, full_fallback on all 3 bases
    # 3. Gating sweep on 0492 and w30 at w=0.15 and w=0.25
    arms_spec: list[tuple[str, str, str, float]] = []
    for bkey in base_evs:
        for lname in ("partial_shipped", "partial_full_all_af", "partial_full_real_af"):
            arms_spec.append((f"{bkey}+{lname}_w0.25", bkey, lname, 0.25))
        for lname in ("full_all", "full_real", "full_fallback"):
            ws = (0.05, 0.10, 0.15, 0.25, 0.30, 0.35) if bkey == "0492" else (0.05, 0.10, 0.15, 0.25)
            for w in ws:
                arms_spec.append((f"{bkey}+{lname}_w{w:.2f}", bkey, lname, w))
    for bkey in ("0492", "w30"):
        if bkey not in base_evs:
            continue
        for lname in (
            "full_real_t045", "full_real_t050", "full_real_t060",
            "full_real_min1", "full_real_min2", "full_real_t050_min2",
            "full_real_ctx_t050", "full_all_t050_min2",
        ):
            for w in (0.15, 0.25):
                arms_spec.append((f"{bkey}+{lname}_w{w:.2f}", bkey, lname, w))

    # Find index of TIMS Bench slip molecule ev-054ce0e8ddfa13d8
    slip_idx = np.flatnonzero(mols_dev["molecule_id"].astype(str).to_numpy() == "ev-054ce0e8ddfa13d8")
    slip_i = int(slip_idx[0]) if len(slip_idx) else -1

    arms_out: dict[str, Any] = {}
    for label, bkey, lname, aw in arms_spec:
        ccol = bases[bkey]
        ev, _ = J._evaluate_arrangement_on_cube(
            mols_dev, base_dev, ch_dev, base_arr, tier="dev04", modes=modes,
            hook=make_hook(ccol, lname, aw), cube_dir=cube,
        )
        ev_base = base_evs[bkey]
        vs_own: dict[str, Any] = {}
        vs_0492: dict[str, Any] = {}
        slip_rr: dict[str, Any] = {}
        for mode in modes:
            r_own = np.nan_to_num(ev_base[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
            r_0492 = np.nan_to_num(base_evs["0492"][f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
            r1 = np.nan_to_num(ev[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
            vs_own[mode] = {
                s: _paired_boot((r1 - r_own)[slices[s]], n_boot=5000, seed=20261207 + idx)
                for idx, s in enumerate(want_slices) if s in slices
            }
            vs_0492[mode] = {
                s: _paired_boot((r1 - r_0492)[slices[s]], n_boot=5000, seed=20261207 + idx)
                for idx, s in enumerate(want_slices) if s in slices
            }
            if slip_i >= 0:
                slip_rr[mode] = {
                    "base_rr": round(float(r_own[slip_i]), 6),
                    "arm_rr": round(float(r1[slip_i]), 6),
                    "diff_vs_own": round(float(r1[slip_i] - r_own[slip_i]), 6),
                }
        arms_out[label] = {
            "base": bkey,
            "lut": lname,
            "weight": aw,
            "vs_own_base": vs_own,
            "vs_0492": vs_0492,
            "tims_slip_ev_054ce0e8ddfa13d8": slip_rr,
        }
        nr = vs_own["noref"]
        log(
            f"[dev04] {label:38s} vs_{bkey:6s} noref: env={nr['enveda_0_4']['delta']:+.4f} "
            f"tims={nr['timsbench']['delta']:+.4f} pubnp={nr['public_np_0_4']['delta']:+.4f} "
            f"gnps={nr['gnps_0_4']['delta']:+.4f} dev04={nr['dev_0_4']['delta']:+.4f} "
            f"(slip={slip_rr.get('noref',{}).get('diff_vs_own',0):+.4f})"
        )

    return {
        "schema": "w16_anacross_dev04_replay/v1",
        "casmi_files_read": 0,
        "sealed_1_3_read": 0,
        "is_dev04_only": True,
        "n_molecules": int(len(mols_dev)),
        "seconds": round(time.time() - t0, 1),
        "baseline_mrr": base_abs,
        "arms": arms_out,
    }


def run_boardsim_replay(full_dfs: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """True full-shortlist vs partial answer-formula-only replay on boardsim_ac dev_2_3."""
    t0 = time.time()
    log("Running boardsim_ac dev_2_3 true full-shortlist vs partial replay...")
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest_full = read_board_manifest()
    manifest = BAD.filter_manifest_by_split(manifest_full, split="dev_2_3", sealed_confirm_locked=False)
    boards = BAC.sample_virtual_boards(manifest, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
    cube_dir = INPUTS / "dev04_cube"
    bctx = BAC.BoardSimContext(
        manifest, cube_dir=cube_dir, cache_dir=BAC.DEFAULT_CACHE_DIR,
        load_reach=True, load_bdn=True, log=lambda *a: None,
    )

    # Load combiner_v2 OOF scores
    sp_arms: dict[str, dict[tuple[str, str], dict[str, float]]] = {}
    if CV2_OOF_PATH.is_file():
        sp_df = pq.read_table(CV2_OOF_PATH).to_pandas()
        prim_pairs = set(bctx.mol_cands.keys())
        sp_df = sp_df[sp_df.apply(lambda r: (str(r["dataset"]), str(r["molecule_id"])) in prim_pairs, axis=1)]
        for col_arm in ("swap_fl1_oof_h0", "sweep_4ch_w30_h0"):
            col = f"sp_{col_arm}"
            if col in sp_df.columns:
                sp_arms[col_arm] = {
                    (str(ds), str(mid)): dict(zip(g["key"].astype(str), g[col].to_numpy(np.float64)))
                    for (ds, mid), g in sp_df.groupby(["dataset", "molecule_id"], sort=False)
                }

    def make_bs_lut(df: pd.DataFrame, *, af_only: bool = False, min_t: float = 0.0, min_real: int = 0):
        d = df[df["covered"].to_numpy(dtype=bool)].copy()
        if af_only:
            ans_fks = d.loc[d["is_answer"].astype(bool), ["dataset", "molecule_id", "formula_key"]].drop_duplicates()
            d = d.merge(ans_fks, on=["dataset", "molecule_id", "formula_key"], how="inner")
        if min_t > 0.0:
            d = d[d["max_rel_tanimoto"].to_numpy(dtype=np.float64) >= min_t]
        if min_real > 0:
            d = d[d["n_rel_real"].to_numpy(dtype=np.int64) >= min_real]
        return {
            (str(ds), str(mid)): dict(zip(g["key"].astype(str), g["pot"].to_numpy(np.float64)))
            for (ds, mid), g in d.groupby(["dataset", "molecule_id"], sort=False)
        }

    shipped_partial_df = pd.concat([pd.read_parquet(BASELINE_SSEL_SCORES), pd.read_parquet(BASELINE_SCONF_SCORES)], ignore_index=True)
    bs_luts = {
        "partial_shipped": {
            (str(ds), str(mid)): dict(zip(g["key"].astype(str), g["real"].to_numpy(np.float64)))
            for (ds, mid), g in shipped_partial_df.groupby(["dataset", "molecule_id"], sort=False)
        },
        "full_all": make_bs_lut(full_dfs["full_all"]),
        "full_real": make_bs_lut(full_dfs["full_real"]),
        "full_fallback": make_bs_lut(full_dfs["full_fallback"]),
        "full_real_t050": make_bs_lut(full_dfs["full_real"], min_t=0.50),
        "full_real_min2": make_bs_lut(full_dfs["full_real"], min_real=2),
        "full_real_t050_min2": make_bs_lut(full_dfs["full_real"], min_t=0.50, min_real=2),
    }

    spec_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    bdn_pairs: dict[Any, Any] = {}
    res_0492 = BAC.evaluate_profile_across_boards(bctx, boards, spec_0492, precomputed_bdn_pairs=bdn_pairs)
    orig_prep = BAC._prepare_molecule_stage1_stage2

    def eval_bs_arm(label: str, cv2_arm: str | None, lut_name: str | None, w: float):
        cv2_lk = sp_arms.get(cv2_arm) if cv2_arm else None
        ac_lk = bs_luts.get(lut_name) if lut_name else None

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
            if ac_lk is not None and w > 0.0:
                mm = ac_lk.get((str(ds), str(mid)))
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
            return BAC.evaluate_profile_across_boards(bctx, boards, arm_spec, precomputed_bdn_pairs=bdn_pairs)
        finally:
            BAC._prepare_molecule_stage1_stage2 = orig_prep

    # Base results for w30 and oof_h0 so we can compute strictly incremental deltas vs each base AND vs 0492
    base_res = {"0492": res_0492}
    for bkey, carm in (("w30", "sweep_4ch_w30_h0"), ("oof_h0", "swap_fl1_oof_h0")):
        if carm in sp_arms:
            base_res[bkey] = eval_bs_arm(f"{bkey}_base", carm, None, 0.0)

    bs_runs: list[tuple[str, str, str | None, str, float]] = [
        ("0492+partial_shipped_w0.25", "0492", None, "partial_shipped", 0.25),
        ("0492+full_all_w0.15", "0492", None, "full_all", 0.15),
        ("0492+full_all_w0.25", "0492", None, "full_all", 0.25),
        ("0492+full_real_w0.15", "0492", None, "full_real", 0.15),
        ("0492+full_real_w0.25", "0492", None, "full_real", 0.25),
        ("0492+full_fallback_w0.25", "0492", None, "full_fallback", 0.25),
        ("0492+full_real_t050_w0.25", "0492", None, "full_real_t050", 0.25),
        ("0492+full_real_t050_min2_w0.25", "0492", None, "full_real_t050_min2", 0.25),
    ]
    for bkey, carm in (("w30", "sweep_4ch_w30_h0"), ("oof_h0", "swap_fl1_oof_h0")):
        if carm not in sp_arms:
            continue
        for lname in ("partial_shipped", "full_all", "full_real", "full_fallback", "full_real_t050"):
            for w in ((0.15, 0.25) if lname in ("full_all", "full_real") else (0.25,)):
                bs_runs.append((f"{bkey}+{lname}_w{w:.2f}", bkey, carm, lname, w))

    arms_out: dict[str, Any] = {}
    for label, bkey, carm, lname, w in bs_runs:
        res = eval_bs_arm(label, carm, lname, w)
        comp_0492 = BAC.compare_profiles(res, res_0492)
        comp_own = BAC.compare_profiles(res, base_res[bkey])
        eb = comp_own["expected_board_mrr"]["presets"]
        eb0 = comp_0492["expected_board_mrr"]["presets"]
        arms_out[label] = {
            "base": bkey,
            "lut": lname,
            "weight": w,
            "vs_own_base": {
                "m6_sub1_calibrated": eb["m6_sub1_calibrated"],
                "m6_joint": eb["m6_joint"],
                "overall": comp_own["overall"],
                "by_stratum": comp_own["by_stratum"],
            },
            "vs_0492": {
                "m6_sub1_calibrated": eb0["m6_sub1_calibrated"],
                "m6_joint": eb0["m6_joint"],
                "overall": comp_0492["overall"],
                "by_stratum": comp_0492["by_stratum"],
            },
        }
        log(
            f"[boardsim] {label:32s} vs_{bkey:6s} m6_sub1={eb['m6_sub1_calibrated']['delta']:+.4f} "
            f"[{eb['m6_sub1_calibrated']['ci_lo']:+.4f},{eb['m6_sub1_calibrated']['ci_hi']:+.4f}] | "
            f"vs_0492={eb0['m6_sub1_calibrated']['delta']:+.4f} | "
            f"C1={comp_own['by_stratum']['Class1_twins']['delta']:+.4f} "
            f"C2A={comp_own['by_stratum']['Class2A_coconut']['delta']:+.4f} "
            f"C2B={comp_own['by_stratum']['Class2B_unannot']['delta']:+.4f}"
        )

    return {
        "schema": "w16_anacross_boardsim_replay/v1",
        "split": "dev_2_3",
        "sealed_confirm_locked": False,
        "casmi_files_read": 0,
        "n_boards": 20,
        "board_size": 400,
        "seconds": round(time.time() - t0, 1),
        "arms": arms_out,
    }


def make_fallback_hybrid(df_real: pd.DataFrame, df_all: pd.DataFrame) -> pd.DataFrame:
    """0-CU real-first + e180-fallback hybrid: uses full_real potential whenever a context has
    >= 1 real relative (n_rel_real > 0), falling back to full_all only when n_rel_real == 0."""
    out = df_real.copy()
    no_real = out["n_rel_real"].to_numpy(dtype=np.int64) == 0
    # Align rows (same exact row order in full_real and full_all)
    assert len(df_real) == len(df_all) and (df_real["orig_row"].to_numpy() == df_all["orig_row"].to_numpy()).all()
    out.loc[no_real, "pot"] = df_all.loc[no_real, "pot"].to_numpy(dtype=np.float64)
    out.loc[no_real, "covered"] = df_all.loc[no_real, "covered"].to_numpy(dtype=bool)
    return out


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-sconf", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    log("Reconstructing fail-closed verified potentials for full_all and full_real...")
    df_all = reconstruct_bundle_df("full_all")
    df_real = reconstruct_bundle_df("full_real")
    df_fb = make_fallback_hybrid(df_real, df_all)
    full_dfs = {
        "full_all": df_all,
        "full_real": df_real,
        "full_fallback": df_fb,
    }
    sconf_dfs = {
        "full_all": df_all,
        "full_real": df_real,
        "full_fallback_hybrid": df_fb,
    }

    # Save reconstructed potentials for reproducibility
    for b, df in full_dfs.items():
        df.to_parquet(SCORED_DIR / f"{b}_potentials.parquet", index=False)

    if not args.skip_sconf:
        sconf_res = run_sconf_eval(sconf_dfs)
        (OUT_DIR / "sconf_e180_audit.json").write_text(json.dumps(sconf_res, indent=2, default=float) + "\n")
        log(f"Wrote {OUT_DIR / 'sconf_e180_audit.json'}")

    dev04_res = run_dev04_replay(full_dfs)
    (OUT_DIR / "dev04_full_shortlist_replay.json").write_text(json.dumps(dev04_res, indent=2) + "\n")
    log(f"Wrote {OUT_DIR / 'dev04_full_shortlist_replay.json'}")

    bs_res = run_boardsim_replay(full_dfs)
    (OUT_DIR / "boardsim_full_shortlist_replay.json").write_text(json.dumps(bs_res, indent=2) + "\n")
    log(f"Wrote {OUT_DIR / 'boardsim_full_shortlist_replay.json'} (total {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
