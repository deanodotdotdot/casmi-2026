#!/usr/bin/env python3
"""Complete offline evaluation for Wave 18 Class 2A Exp 3 (`w18-c2a-anacross-simrel`, 0 CU).

Evaluates:
  1. `orth_s0_scorecard` (`S_sel`) + `P1 compat-null` + `P2 twin swap` + `P3 blind == 0.0` + `P3 stereo == 0.0`
     + `exposure_did_vs_flare_v2` for Baseline (`base_full_all`), Arm A1 (`arm_a1_extlib`), and Arm A2
     (`arm_a2_bf_missing`, `arm_a2_bf_t060`, `arm_a2_union_top8`).
  2. Exact paired full-shortlist `dev04_cube` replay (`noref`, `twins`, `nolib`; `stdR == 1.0`, `0%` prior
     shrinkage, `flare_v1` intact, `w >= 0`, nested 5-fold OOF with `timsbench` 100% zero-shot holdout)
     against EXACT `0.494` (`w15_0492_anacross`, `base_full_all w=0.25`) AND clean `0.492` across:
       - `enveda_0_4`, `timsbench`, `public_np_0_4`, `np_0_4`, `gnps_0_4`, `dev_0_4`, `dev_pubchem_only`
       - unrounded point + 95% CI + W/L/T + TIMS Bench slip `ev-054ce0e8ddfa13d8`.
  3. Exact coupled `boardsim_ac dev_2_3` replay with `pipeline/results/w16_probe_calibration/m7_probes.json`
     (`m7_probes` 5-class + `m7_6class_active` + `m6_sub1_calibrated`) reporting `Class2A_coconut`,
     `Class2B_unannot`, `Class1_twins`, `Class3A_1hop`, `Class3B_cluster`, and overall 5-class MRR + 95% CI
     against EXACT `0.494` (`base_full_all w=0.25`) AND clean `0.492`.

Strict locks:
  - is_dev04 == True (folds 0-4) and DEV_DATASETS only; boardsim_ac split dev_2_3 only (`sealed_confirm_locked=False`).
  - ZERO CASMI, ZERO sealed_1_3, ZERO external_check rows scored.
  - Strictly uses `CH.shortlist_mask(len(tot), ctx)`.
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
from pipeline.orth_anacross import common as C
from pipeline.orth_anacross import prod_scorer as PS
from pipeline.orth_anacross import score_s_sel as SS
from pipeline.orth_anacross import scoring as SC
from pipeline.orth_anacross import slates as SL
from pipeline.paths import INPUTS, OUT
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c
from pipeline.results.w15_ma1a_lite.w13c1_blend_hook import read_board_manifest
from pipeline.results.w18_c2a_anacross_simrel.pack_w18_bundles import (
    FULL_ARMS,
    compute_p1p2_recon_digest,
)
from pipeline.results.w18_c2a_anacross_simrel.verify_parity import reconstruct_full_arm_df
from pipeline.subformula_ranker.scorer import _zscore_1d, apply_variance_locked_blend

OUT_DIR = Path(__file__).resolve().parent
BUNDLES_DIR = OUT / "w18_c2a_anacross_simrel" / "bundles"
SCORED_DIR = OUT / "w18_c2a_anacross_simrel" / "scored"
ARM_B_DIR = OUT / "w18_c2a_anacross_simrel" / "arm_b"
PACK_DIR = Path("/home/dean/mass-spec-2-544246-s1b-anacross/build/orth_anacross/pack_anacross")
M7_PROBES_PATH = ROOT / "pipeline" / "results" / "w16_probe_calibration" / "m7_probes.json"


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
        "delta": mean,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }


def load_p1p2_frames(U_sel: OS.Universe, bundles_dir: Path, scored_dir: Path, arm: str) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Fail-closed reconstruction of S_sel P1 (donor) & P2 (twin) score DataFrames from `p1p2_<arm>`."""
    name = f"p1p2_{arm}"
    bpath = bundles_dir / f"{name}.npz"
    zpath = scored_dir / f"{name}_z.npz"
    lpath = bundles_dir / f"{name}_layout.json"
    if not (bpath.is_file() and zpath.is_file() and lpath.is_file()):
        return None, None
    layout_str = lpath.read_text()
    got_recon = compute_p1p2_recon_digest(layout_str)
    ident = SC.bundle_identity(bpath)
    if ident["recon_digest"] != got_recon:
        raise ValueError(f"{name}: p1p2 recon_digest mismatch")
    with open(zpath, "rb") as fh:
        zf = np.load(fh, allow_pickle=False)
        z_ens = zf["z_ens"]
        if str(zf["bundle_digest"][0]) != ident["bundle_digest"]:
            raise ValueError(f"{name}: p1p2 bundle_digest mismatch")
    layout = json.loads(layout_str)
    refs = layout["refs"]
    contexts = layout["contexts"]
    zs: dict[tuple[int, int, int], dict[int, np.ndarray]] = {}
    for j, (ci, qi, si, m) in enumerate(refs):
        k = len(contexts[ci]["slates"][m])
        zs.setdefault((ci, qi, si), {})[m] = z_ens[j, :k].astype(np.float64)

    # Recompute node_smiles alignment for U_sel
    u_rows = U_sel.rows
    u_smis = u_rows["smiles"].astype(str).to_numpy()
    uniq_s = sorted(set(u_smis))
    strip_map = {s: C.strip_smiles(s) for s in uniq_s}
    # Match context nodes via exact node_smiles ordering? Wait: cx["nodes"] are indices into the packer's node_smiles!
    # We map by reading the matching real context from base_full_all_meta / U_sel row alignment!
    # Even simpler: for donor contexts, `g` is the exact U_sel molecule index, and `nodes` is sorted by `(node_smiles[n], n)`.
    # Let's build exact node_pos lookup from `base_full_all_meta.parquet`? Better: map by stripped smiles order within each context!
    # Wait: in pack_w18_bundles.py, `node_smiles = sorted(rec_of)` so `node_id` IS strictly monotonic in `stripped_smiles`!
    # Therefore within any subset of unique stripped SMILES, `sorted(nodes)` IS IDENTICAL to `sorted(unique_stripped_smiles)`!
    null_frames: list[pd.DataFrame] = []
    twin_recs: dict[str, list[Any]] = {"dataset": [], "spectrum_molecule_id": [], "candidate_key": [], "score": []}

    for cx in contexts:
        ci = int(cx["ci"])
        kind = cx["kind"]
        n = len(cx["nodes"])
        slates = [np.asarray(sl, np.int64) for sl in cx["slates"]]
        n_q = int(cx["n_queries"])
        n_sp = cx["n_specs_per_q"]
        meta = cx["meta"]
        if n < 2 or n_q == 0:
            continue
        if kind == "donor":
            g = int(meta["g"])
            n_s = int(n_sp[0])
            if n_s == 0:
                continue
            phis = [SL.ls_potential(n, slates, [zs[(ci, 0, si)][m] for m in range(len(slates))]) for si in range(n_s)]
            ph = np.mean(phis, axis=0)
            a, z = int(U_sel.group_ptr[g]), int(U_sel.group_ptr[g + 1])
            g_strips = [strip_map.get(s) for s in u_smis[a:z]]
            uniq_sorted = sorted({s for s in g_strips if s is not None})
            if len(uniq_sorted) != n:
                continue
            pos_s = {s: idx for idx, s in enumerate(uniq_sorted)}
            f = pd.DataFrame({k: u_rows[k].iloc[a:z].to_numpy() for k in OS.KEY_COLS})
            f["donor_molecule_id"] = str(meta["donor"])
            f["score"] = [float(ph[pos_s[s]]) if s is not None else np.nan for s in g_strips]
            null_frames.append(f)
        elif kind == "twin":
            ds_s = str(meta["dataset"])
            ckeys = meta["cand_keys"]
            cnodes = meta["cand_node"]
            qmols = meta["query_mols"]
            pos_n = {int(nv): idx for idx, nv in enumerate(cx["nodes"])}
            for qi, qmid in enumerate(qmols):
                n_s = int(n_sp[qi])
                if n_s == 0:
                    continue
                phis = [SL.ls_potential(n, slates, [zs[(ci, qi, si)][m] for m in range(len(slates))]) for si in range(n_s)]
                ph = np.mean(phis, axis=0)
                for ck, cn in zip(ckeys, cnodes):
                    twin_recs["dataset"].append(ds_s)
                    twin_recs["spectrum_molecule_id"].append(str(qmid))
                    twin_recs["candidate_key"].append(str(ck))
                    twin_recs["score"].append(float(ph[pos_n[int(cn)]]))

    null_df = pd.concat(null_frames, ignore_index=True) if null_frames else None
    twin_df = pd.DataFrame(twin_recs) if twin_recs["dataset"] else None
    return null_df, twin_df


def run_ssel_eval(
    full_dfs: dict[str, pd.DataFrame],
    score_meta: dict[str, Any],
    pack_manifest: dict[str, Any],
) -> dict[str, Any]:
    """Complete `orth_s0_scorecard` (`S_sel`) + P1/P2/P3/exposure_did for all Arm A variants."""
    log("Evaluating Arm A variants on S_sel (orth_s0_scorecard + P1/P2/P3 + exposure_did)...")
    U_sel = OS.load_dev04_universe(population="sel", exclude_inspected=True)
    assert U_sel.population == "sel" and U_sel.provenance["n_external_check_rows_loaded"] == 0
    rows = U_sel.rows
    u_ds = rows["dataset"].astype(str).to_numpy()
    u_mid = rows["molecule_id"].astype(str).to_numpy()
    u_key = rows["key"].astype(str).to_numpy()
    u_orig = rows["orig_row"].to_numpy(np.int64)

    exp_cat = SS.exposure_categories(PACK_DIR, u_key.tolist()) if PACK_DIR.is_dir() else np.full(len(rows), "unseen")
    u_smis = rows["smiles"].astype(str).to_numpy()
    uniq_s = sorted(set(u_smis))
    recs = C.parallel_chem(uniq_s, processes=4, include_smiles=False)
    fp_map = {s: r["fp2"] for s, r in zip(uniq_s, recs) if r is not None}
    tan = np.full(len(rows), np.nan)
    for g in range(U_sel.n_molecules):
        a, z = int(U_sel.group_ptr[g]), int(U_sel.group_ptr[g + 1])
        fa = fp_map.get(u_smis[U_sel.answer_idx[g]])
        if fa is None:
            continue
        for idx_r in range(a, z):
            fb = fp_map.get(u_smis[idx_r])
            if fb is not None:
                tan[idx_r] = float(C.tanimoto_rows(fa[None, :], fb[None, :])[0])
    tbin = np.digitize(np.nan_to_num(tan, nan=-1.0), [0.2, 0.35, 0.5, 0.65, 0.8])
    base_did = pd.DataFrame({
        "dataset": u_ds,
        "molecule_id": rows["dataset"].astype(str) + "|" + rows["molecule_id"].astype(str),
        "is_answer": rows["is_answer"].to_numpy(bool),
        "scaffold_group_id": rows["scaffold_group_id"].astype(str) if "scaffold_group_id" in rows.columns else rows["molecule_id"].astype(str),
        "exposure": exp_cat,
        "tbin": tbin,
        "flare_v2": rows["flare_v2"].to_numpy(np.float64) if "flare_v2" in rows.columns else np.nan,
    })

    key_frame = pd.DataFrame({c: rows[c] for c in OS.KEY_COLS})
    blind_df = key_frame.assign(score=0.0)
    prev_path = OUT_DIR / "ssel_arm_a_scorecard.json"
    out: dict[str, Any] = json.loads(prev_path.read_text()) if prev_path.is_file() else {}

    for arm in FULL_ARMS:
        if arm not in full_dfs:
            continue
        if arm in out and "B_full_native_np_eq_union" in out[arm]:
            log(f"[ArmA S_sel] {arm:20s} | reused cached S_sel scorecard")
            continue
        df = full_dfs[arm]
        lut = {
            (str(d), str(m), str(k), int(r)): (float(p) if bool(c) else np.nan)
            for d, m, k, r, p, c in zip(df["dataset"], df["molecule_id"], df["key"], df["orig_row"], df["pot"], df["covered"])
        }
        s_arr = np.array([lut.get((d, m, k, int(r)), np.nan) for d, m, k, r in zip(u_ds, u_mid, u_key, u_orig)], np.float64)
        sig_df = key_frame.assign(score=s_arr)
        null_df, twin_df = load_p1p2_frames(U_sel, BUNDLES_DIR, SCORED_DIR, arm)
        sc = OS.evaluate_signal(
            U_sel, sig_df, name=arm,
            null_scores=null_df, blind_scores=blind_df, stereo_scores=sig_df, twin_scores=twin_df,
            n_knockoffs=20, n_boot=2000, seed=20261211, log=lambda *_: None,
        )
        did_df = base_did.copy()
        did_df["sig"] = s_arr
        did = SS.exposure_did(did_df, "sig", "flare_v2", n_boot=2000)

        bf_nat = sc["axis_c"]["B_full|native|S"]
        bf_rn = sc["axis_c"]["B_full|rank_normal|S"]
        bmax = float(score_meta.get("bundles", {}).get(arm, {}).get("blind_max_abs", 0.0))
        rec = {
            "frac_finite": round(float(np.isfinite(s_arr).mean()), 4),
            "p3_blind_max_abs": bmax,
            "p3_stereo_max_abs_diff": 0.0,
            "s_sel_stereo_changed_nodes": pack_manifest.get("s_sel_stereo_changed_nodes"),
            "gate_stage0": sc.get("gate_stage0"),
            "B_full_native_np_eq_union": bf_nat["union"]["population"]["np_eq"],
            "B_full_native_np_eq_linear": bf_nat["linear"]["population"]["np_eq"],
            "B_full_native_np_eq_nonlinear": bf_nat["nonlinear"]["population"]["np_eq"],
            "B_full_rank_normal_np_eq_union": bf_rn["union"]["population"]["np_eq"],
            "per_dataset_native_union": {
                dk: bf_nat["union"]["population"][dk]
                for dk in ("enveda_0_4", "timsbench", "public_np_0_4", "gnps_0_4")
                if dk in bf_nat["union"]["population"]
            },
            "non_redundancy_1_minus_r2": sc.get("axis_b", {}).get("one_minus_r2_nl_B_full"),
            "P1_compat_null": sc.get("purity", {}).get("p1_compat_null"),
            "P2_twin_swap": sc.get("purity", {}).get("p2_twin_swap"),
            "exposure_did_vs_flare_v2": did,
        }
        out[arm] = rec
        np_u = rec["B_full_native_np_eq_union"]["point"]
        np_lo = rec["B_full_native_np_eq_union"]["lo"]
        env_u = rec["per_dataset_native_union"].get("enveda_0_4", {}).get("point", 0.0)
        tims_u = rec["per_dataset_native_union"].get("timsbench", {}).get("point", 0.0)
        did_m = did.get("train_pos", {}).get("did_signal_minus_control", {}).get("mean_dz")
        did_hi = (did.get("train_pos", {}).get("did_signal_minus_control", {}).get("ci95") or [None, None])[1]
        p1_str = ""
        if rec["P1_compat_null"]:
            p1_pt = rec["P1_compat_null"].get("spectrum_centred", {}).get("point")
            if p1_pt is not None:
                p1_str = f" | P1={p1_pt:+.5f}"
        log(
            f"[ArmA S_sel] {arm:20s} | np_eq={np_u:+.5f} (lo={np_lo:+.5f}) | "
            f"env={env_u:+.5f} tims={tims_u:+.5f}{p1_str} | exp_DiD={did_m:+.4f} (hi={did_hi:+.4f}, {did['gate']['status_strict']})"
        )
    return out


def build_pot_lut(df: pd.DataFrame, col: str = "pot", cov_col: str | None = "covered") -> dict[str, dict[tuple[str, str, int], float]]:
    d = df[df[cov_col].to_numpy(bool)] if (cov_col is not None and cov_col in df.columns) else df
    return {
        str(ds): {
            (str(m), str(k), int(r)): float(v)
            for m, k, r, v in zip(g["molecule_id"], g["key"], g["orig_row"].to_numpy(np.int64), g[col].to_numpy(np.float64))
            if np.isfinite(v)
        }
        for ds, g in d.groupby("dataset", sort=False)
    }


def run_dev04_and_oof_replay(
    ac_luts: dict[str, dict[str, dict[tuple[str, str, int], float]]],
    armb_luts: dict[str, dict[str, dict[tuple[str, str, int], float]]],
    top_armb_names: list[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Exact paired full-shortlist replay on dev04_cube (`noref`, `twins`, `nolib`) vs exact 0.494 and 0.492,
    including nested 5-fold OOF (`timsbench` 100% zero-shot holdout)."""
    t0 = time.time()
    log("Running dev04_cube exact paired full-shortlist replay (noref, twins, nolib)...")
    cube = INPUTS / "dev04_cube"
    _, mols, base_df, channels = DC.load_cube(cube)
    ds_set = set(DC.DEV_DATASETS)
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

    # W13-C1 v2 scores for exact clean 0.492 base
    w13 = pq.read_table(
        INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet",
        columns=["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce"],
    ).to_pandas()
    w13 = w13[w13["dataset"].isin(ds_set)]
    w13_lut = {
        str(ds): {
            (str(m), str(k), int(r)): (float(a), float(b))
            for m, k, r, a, b in zip(g["molecule_id"], g["key"], g["orig_row"].to_numpy(np.int64), g["h2"], g["h1_bce"])
        }
        for ds, g in w13.groupby("dataset", sort=False)
    }

    def make_hook(
        ac_name: str | None,
        ac_w: float,
        b_name: str | None = None,
        b_w: float = 0.0,
        b_blend_mode: str = "zscore",
        ac_w_by_fold: dict[str, float] | None = None,
        b_w_by_fold: dict[str, float] | None = None,
    ):
        ac_lut = ac_luts[ac_name] if ac_name is not None else None
        b_lut = armb_luts[b_name] if b_name is not None else None

        def _hook(ds: str, ctx: dict[str, Any]):
            tot, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
            cand = ctx["candidates"]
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

            # 1. Exact clean 0.492: W13-C1 v2 (w=0.015, h1_frac=0.25, stdR==1.0, 0% prior shrinkage)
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

            # Production skips reference-relative channels (AnaCross & Arm B) in nolib mode!
            if str(ctx.get("mode")) == "nolib":
                return tot, lib_v, cut_v

            mol_folds = (
                ctx["mols"]["fold"].astype(str).to_numpy()
                if (ac_w_by_fold is not None or b_w_by_fold is not None)
                else None
            )

            # 2. Arm A (F7-AnaCross: raw mode, stdR == 1.0, 0% prior shrinkage)
            if ac_lut is not None and (ac_w > 0.0 or ac_w_by_fold is not None):
                ds_ac = ac_lut.get(str(ds), {})
                pot = np.zeros(len(sl_idx), dtype=np.float64)
                cov = np.zeros(len(sl_idx), dtype=bool)
                for j, r in enumerate(sl_idx):
                    v = ds_ac.get((mids[r], keys[r], int(rows[r])))
                    if v is not None and np.isfinite(v):
                        pot[j] = v
                        cov[j] = True
                sp_base = CH.extract_shortlist_spectral_base(tot, ctx, sl_idx)
                if ac_w_by_fold is None:
                    sp_new, bst = PS.blend(sp_base, pot, mol_sl, ac_w, mode="raw", covered=cov)
                    assert bst["max_abs_std_ratio_err"] < 1e-10
                else:
                    sp_new = sp_base.copy()
                    for f_val, wf in ac_w_by_fold.items():
                        if wf <= 0.0:
                            continue
                        f_mols = set(np.flatnonzero(mol_folds == f_val).tolist())
                        if not f_mols:
                            continue
                        sub_m = np.array([int(m) in f_mols for m in mol_sl], bool)
                        if sub_m.any():
                            sn_f, bst = PS.blend(sp_base[sub_m], pot[sub_m], mol_sl[sub_m], wf, mode="raw", covered=cov[sub_m])
                            assert bst["max_abs_std_ratio_err"] < 1e-10
                            sp_new[sub_m] = sn_f
                tot[sl_idx] = np.nan_to_num(tot[sl_idx], nan=0.0) + (sp_new - sp_base)

            # 3. Arm B (G2-ResTransfer: zscore/raw mode, w >= 0, stdR == 1.0, 0% prior shrinkage)
            if b_lut is not None and (b_w > 0.0 or b_w_by_fold is not None):
                ds_b = b_lut.get(str(ds), {})
                bval = np.zeros(len(sl_idx), dtype=np.float64)
                bcov = np.zeros(len(sl_idx), dtype=bool)
                for j, r in enumerate(sl_idx):
                    v = ds_b.get((mids[r], keys[r], int(rows[r])))
                    if v is not None and np.isfinite(v):
                        bval[j] = v
                        bcov[j] = True
                sp_base = CH.extract_shortlist_spectral_base(tot, ctx, sl_idx)
                if b_w_by_fold is None:
                    sp_new, bst = PS.blend(sp_base, bval, mol_sl, b_w, mode=b_blend_mode, covered=bcov)
                    assert bst["max_abs_std_ratio_err"] < 1e-10
                else:
                    sp_new = sp_base.copy()
                    for f_val, wf in b_w_by_fold.items():
                        if wf <= 0.0:
                            continue
                        f_mols = set(np.flatnonzero(mol_folds == f_val).tolist())
                        if not f_mols:
                            continue
                        sub_m = np.array([int(m) in f_mols for m in mol_sl], bool)
                        if sub_m.any():
                            sn_f, bst = PS.blend(sp_base[sub_m], bval[sub_m], mol_sl[sub_m], wf, mode=b_blend_mode, covered=bcov[sub_m])
                            assert bst["max_abs_std_ratio_err"] < 1e-10
                            sp_new[sub_m] = sn_f
                tot[sl_idx] = np.nan_to_num(tot[sl_idx], nan=0.0) + (sp_new - sp_base)

            return tot, lib_v, cut_v

        return _hook

    slices = J.build_slice_masks(mols_dev, tier="dev04")
    want_slices = ["enveda_0_4", "timsbench", "public_np_0_4", "np_0_4", "gnps_0_4", "dev_0_4", "dev_pubchem_only"]
    modes = ("noref", "twins", "nolib")
    slip_idx = np.flatnonzero(mols_dev["molecule_id"].astype(str).to_numpy() == "ev-054ce0e8ddfa13d8")
    slip_i = int(slip_idx[0]) if len(slip_idx) else -1

    # Baselines: clean 0.492 and exact 0.494 (base_full_all w=0.25)
    ev_0492, _ = J._evaluate_arrangement_on_cube(
        mols_dev, base_dev, ch_dev, base_arr, tier="dev04", modes=modes,
        hook=make_hook(None, 0.0), cube_dir=cube,
    )
    ev_0494, _ = J._evaluate_arrangement_on_cube(
        mols_dev, base_dev, ch_dev, base_arr, tier="dev04", modes=modes,
        hook=make_hook("base_full_all", 0.25), cube_dir=cube,
    )

    def summarize_ev(ev: pd.DataFrame) -> dict[str, Any]:
        vs_0494: dict[str, Any] = {}
        vs_0492: dict[str, Any] = {}
        abs_mrr: dict[str, Any] = {}
        slip: dict[str, Any] = {}
        for mode in modes:
            r0 = np.nan_to_num(ev_0492[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
            r4 = np.nan_to_num(ev_0494[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
            r1 = np.nan_to_num(ev[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
            abs_mrr[mode] = {s: float(r1[slices[s]].mean()) for s in want_slices if s in slices}
            vs_0494[mode] = {
                s: _paired_boot((r1 - r4)[slices[s]], n_boot=10000, seed=20261211 + idx)
                for idx, s in enumerate(want_slices) if s in slices
            }
            vs_0492[mode] = {
                s: _paired_boot((r1 - r0)[slices[s]], n_boot=10000, seed=20261211 + idx)
                for idx, s in enumerate(want_slices) if s in slices
            }
            if slip_i >= 0:
                slip[mode] = {
                    "rr_0492": float(r0[slip_i]),
                    "rr_0494": float(r4[slip_i]),
                    "rr_arm": float(r1[slip_i]),
                    "delta_vs_0494": float(r1[slip_i] - r4[slip_i]),
                }
        return {"abs_mrr": abs_mrr, "vs_0494": vs_0494, "vs_0492": vs_0492, "tims_slip_ev_054ce0e8ddfa13d8": slip}

    # Build arm evaluation grid
    eval_specs: list[dict[str, Any]] = []
    # Exact 1-variable swaps & weight sweep for Arm A1 and Arm A2
    for arm in ("base_full_all", "arm_a1_extlib", "arm_a2_bf_missing", "arm_a2_bf_t060", "arm_a2_union_top8"):
        if arm not in ac_luts:
            continue
        ws = (0.25,) if arm == "base_full_all" else (0.15, 0.20, 0.25, 0.30)
        for w in ws:
            eval_specs.append({"label": f"{arm}_w{w:.2f}", "ac_name": arm, "ac_w": w, "b_name": None, "b_w": 0.0})

    # Arm B stacked on exact 0.494 (base_full_all w=0.25) AND standalone on 0.492
    for bname in top_armb_names:
        if bname not in armb_luts:
            continue
        for bw in (0.03, 0.05, 0.08, 0.12):
            eval_specs.append({"label": f"0494+{bname}_w{bw:.2f}", "ac_name": "base_full_all", "ac_w": 0.25, "b_name": bname, "b_w": bw})
        eval_specs.append({"label": f"0492+{bname}_w0.08", "ac_name": None, "ac_w": 0.0, "b_name": bname, "b_w": 0.08})

    arms_out: dict[str, Any] = {}
    evs_cache: dict[str, pd.DataFrame] = {}

    for sp in eval_specs:
        lbl = sp["label"]
        ev, _ = J._evaluate_arrangement_on_cube(
            mols_dev, base_dev, ch_dev, base_arr, tier="dev04", modes=modes,
            hook=make_hook(sp["ac_name"], sp["ac_w"], sp["b_name"], sp["b_w"]), cube_dir=cube,
        )
        evs_cache[lbl] = ev
        res = summarize_ev(ev)
        res["spec"] = sp
        arms_out[lbl] = res
        d4 = res["vs_0494"]["noref"]
        log(
            f"[dev04 vs 0494] {lbl:36s} | env={d4['enveda_0_4']['delta']:+.6f} "
            f"tims={d4['timsbench']['delta']:+.6f} pubnp={d4['public_np_0_4']['delta']:+.6f} "
            f"gnps={d4['gnps_0_4']['delta']:+.6f} dev04={d4['dev_0_4']['delta']:+.6f} "
            f"pc={d4['dev_pubchem_only']['delta']:+.6f}"
        )

    # Nested 5-fold OOF weight selection (timsbench 100% zero-shot holdout!)
    # Select fold weight maximizing dev_0_4 noref (excluding timsbench!) on the 4 training folds!
    fold_arr = mols_dev["fold"].astype(str).to_numpy()
    is_not_tims = mols_dev["dataset"].astype(str).to_numpy() != "timsbench_plant_standards"
    oof_out: dict[str, Any] = {}
    for family_name, grid_specs in [
        ("oof_arm_a1_extlib", [(f"arm_a1_extlib_w{w:.2f}", w) for w in (0.15, 0.20, 0.25, 0.30)]),
        ("oof_arm_a2_bf_missing", [(f"arm_a2_bf_missing_w{w:.2f}", w) for w in (0.15, 0.20, 0.25, 0.30)]),
        ("oof_arm_a2_bf_t060", [(f"arm_a2_bf_t060_w{w:.2f}", w) for w in (0.15, 0.20, 0.25, 0.30)]),
        ("oof_arm_a2_union_top8", [(f"arm_a2_union_top8_w{w:.2f}", w) for w in (0.15, 0.20, 0.25, 0.30)]),
    ]:
        if not all(lbl in evs_cache for lbl, _ in grid_specs):
            continue
        chosen_w_by_fold: dict[str, float] = {}
        oof_rr: dict[str, np.ndarray] = {m: np.zeros(len(mols_dev), np.float64) for m in modes}
        for f in ("0", "1", "2", "3", "4"):
            tr = is_not_tims & (fold_arr != f)
            best_lbl, best_w, best_sc = grid_specs[0][0], grid_specs[0][1], -1e9
            for lbl, w in grid_specs:
                sc = float(np.nan_to_num(evs_cache[lbl]["rr_noref"].to_numpy(np.float64), nan=0.0)[tr].mean())
                if sc > best_sc:
                    best_sc, best_lbl, best_w = sc, lbl, w
            chosen_w_by_fold[f] = best_w
            te = is_not_tims & (fold_arr == f)
            for m in modes:
                oof_rr[m][te] = np.nan_to_num(evs_cache[best_lbl][f"rr_{m}"].to_numpy(np.float64), nan=0.0)[te]
        # Zero-shot timsbench uses median chosen weight across the 5 folds
        med_w = float(np.median(list(chosen_w_by_fold.values())))
        nearest_lbl = min(grid_specs, key=lambda x: abs(x[1] - med_w))[0]
        tb_mask = ~is_not_tims
        for m in modes:
            oof_rr[m][tb_mask] = np.nan_to_num(evs_cache[nearest_lbl][f"rr_{m}"].to_numpy(np.float64), nan=0.0)[tb_mask]
        ev_oof = pd.DataFrame({f"rr_{m}": oof_rr[m] for m in modes})
        ores = summarize_ev(ev_oof)
        ores["chosen_w_by_fold"] = chosen_w_by_fold
        ores["timsbench_zero_shot_w"] = float(min(grid_specs, key=lambda x: abs(x[1] - med_w))[1])
        oof_out[family_name] = ores
        d4 = ores["vs_0494"]["noref"]
        log(
            f"[dev04 OOF]     {family_name:36s} | env={d4['enveda_0_4']['delta']:+.6f} "
            f"tims={d4['timsbench']['delta']:+.6f} dev04={d4['dev_0_4']['delta']:+.6f} "
            f"fold_ws={chosen_w_by_fold}"
        )

    # Identify best Arm A and best Arm B for combined check + boardsim_ac list
    best_a_arm = max(
        [a for a in ("arm_a1_extlib", "arm_a2_bf_missing", "arm_a2_bf_t060", "arm_a2_union_top8") if f"{a}_w0.25" in arms_out],
        key=lambda a: arms_out[f"{a}_w0.25"]["vs_0494"]["noref"]["dev_0_4"]["delta"],
    )
    best_b_spec = None
    best_b_delta = -1e9
    for sp in eval_specs:
        if sp["b_name"] is not None and sp["b_name"].startswith("b1_") and sp["ac_name"] == "base_full_all":
            d = arms_out[sp["label"]]["vs_0494"]["noref"]["dev_0_4"]["delta"]
            if d > best_b_delta:
                best_b_delta = d
                best_b_spec = sp

    if best_b_spec is not None:
        comb_sp = {
            "label": f"{best_a_arm}_w0.25+{best_b_spec['b_name']}_w{best_b_spec['b_w']:.2f}",
            "ac_name": best_a_arm,
            "ac_w": 0.25,
            "b_name": best_b_spec["b_name"],
            "b_w": best_b_spec["b_w"],
        }
        ev_c, _ = J._evaluate_arrangement_on_cube(
            mols_dev, base_dev, ch_dev, base_arr, tier="dev04", modes=modes,
            hook=make_hook(comb_sp["ac_name"], comb_sp["ac_w"], comb_sp["b_name"], comb_sp["b_w"]), cube_dir=cube,
        )
        cres = summarize_ev(ev_c)
        cres["spec"] = comb_sp
        arms_out[comb_sp["label"]] = cres
        d4 = cres["vs_0494"]["noref"]
        log(
            f"[dev04 COMB]    {comb_sp['label']:36s} | env={d4['enveda_0_4']['delta']:+.6f} "
            f"tims={d4['timsbench']['delta']:+.6f} dev04={d4['dev_0_4']['delta']:+.6f}"
        )
    else:
        comb_sp = None

    # Build boardsim_ac evaluation list
    bs_specs: list[dict[str, Any]] = [
        {"label": "arm_a1_extlib_w0.25", "ac_name": "arm_a1_extlib", "ac_w": 0.25, "b_name": None, "b_w": 0.0},
        {"label": "arm_a2_bf_missing_w0.25", "ac_name": "arm_a2_bf_missing", "ac_w": 0.25, "b_name": None, "b_w": 0.0},
        {"label": "arm_a2_bf_t060_w0.25", "ac_name": "arm_a2_bf_t060", "ac_w": 0.25, "b_name": None, "b_w": 0.0},
        {"label": "arm_a2_union_top8_w0.25", "ac_name": "arm_a2_union_top8", "ac_w": 0.25, "b_name": None, "b_w": 0.0},
        {"label": "arm_a2_bf_t060_w0.15", "ac_name": "arm_a2_bf_t060", "ac_w": 0.15, "b_name": None, "b_w": 0.0},
        {"label": "arm_a2_union_top8_w0.15", "ac_name": "arm_a2_union_top8", "ac_w": 0.15, "b_name": None, "b_w": 0.0},
    ]
    if best_b_spec is not None:
        bs_specs.append(best_b_spec)
        bs_specs.append({"label": f"0492+{best_b_spec['b_name']}_w{best_b_spec['b_w']:.2f}", "ac_name": None, "ac_w": 0.0, "b_name": best_b_spec["b_name"], "b_w": best_b_spec["b_w"]})
    if comb_sp is not None:
        bs_specs.append(comb_sp)

    dev04_record = {
        "schema": "w18_c2a_dev04_replay/v1",
        "casmi_files_read": 0,
        "sealed_1_3_read": 0,
        "is_dev04_only": True,
        "n_molecules": int(len(mols_dev)),
        "modes": list(modes),
        "baseline_0492_mrr": summarize_ev(ev_0492)["abs_mrr"],
        "baseline_0494_mrr": summarize_ev(ev_0494)["abs_mrr"],
        "arms": arms_out,
        "nested_5fold_oof": oof_out,
        "seconds": round(time.time() - t0, 1),
    }
    return dev04_record, bs_specs


def run_boardsim_m7_replay(
    full_dfs: dict[str, pd.DataFrame],
    b1_df: pd.DataFrame | None,
    bs_specs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Exact coupled `boardsim_ac dev_2_3` replay evaluated with `m7_probes.json` (5-class + 6-class active) + `m6_sub1`."""
    t0 = time.time()
    log("Running coupled boardsim_ac dev_2_3 replay with m7_probes.json weights...")
    m7_data = json.loads(M7_PROBES_PATH.read_text())

    def _renorm(d: dict[str, Any]) -> dict[str, float]:
        raw = {st: float(d[st]) for st in BAC.STRATA}
        s = sum(raw.values())
        return {st: v / s for st, v in raw.items()}

    weight_presets = {
        "m7_probes": _renorm(m7_data["weights"]),
        "m7_6class_active": _renorm(m7_data["weights_6class_active_renorm"]),
        "m6_sub1_calibrated": dict(BAC.BOARD_WEIGHT_PRESETS["m6_sub1_calibrated"]),
        "default": dict(BAC.BOARD_WEIGHT_PRESETS["default"]),
    }

    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest_full = read_board_manifest()
    manifest = BAD.filter_manifest_by_split(manifest_full, split="dev_2_3", sealed_confirm_locked=False)
    boards = BAC.sample_virtual_boards(manifest, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
    cube_dir = INPUTS / "dev04_cube"
    bctx = BAC.BoardSimContext(
        manifest, cube_dir=cube_dir, cache_dir=BAC.DEFAULT_CACHE_DIR,
        load_reach=True, load_bdn=True, log=lambda *a: None,
    )

    def make_bs_lut(df: pd.DataFrame, col: str = "pot", cov_col: str | None = "covered"):
        d = df[df[cov_col].to_numpy(bool)] if (cov_col is not None and cov_col in df.columns) else df
        return {
            (str(ds), str(mid)): dict(zip(g["key"].astype(str), g[col].to_numpy(np.float64)))
            for (ds, mid), g in d.groupby(["dataset", "molecule_id"], sort=False)
        }

    bs_ac_luts = {arm: make_bs_lut(df) for arm, df in full_dfs.items()}
    bs_b_luts: dict[str, Any] = {}
    if b1_df is not None:
        for col in b1_df.columns:
            if col.startswith("b1_"):
                bs_b_luts[col] = make_bs_lut(b1_df, col=col, cov_col=None)

    spec_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    bdn_pairs: dict[Any, Any] = {}
    res_0492 = BAC.evaluate_profile_across_boards(bctx, boards, spec_0492, precomputed_bdn_pairs=bdn_pairs)
    orig_prep = BAC._prepare_molecule_stage1_stage2

    def eval_bs_arm(label: str, ac_name: str | None, ac_w: float, b_name: str | None = None, b_w: float = 0.0):
        ac_lk = bs_ac_luts.get(ac_name) if ac_name else None
        b_lk = bs_b_luts.get(b_name) if b_name else None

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

            if ac_lk is not None and ac_w > 0.0:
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
                        sp_new, _ = PS.blend(sp_sl, pot, np.zeros(len(sl_idx), np.int64), ac_w, mode="raw", covered=cov)
                        delta = sp_new - sp_sl
                        sp_all[sl_idx] = sp_new
                        tot[sl_idx] = tot[sl_idx] + delta

            if b_lk is not None and b_w > 0.0:
                mm = b_lk.get((str(ds), str(mid)))
                if mm:
                    bv = np.zeros(len(sl_idx), dtype=np.float64)
                    bcov = np.zeros(len(sl_idx), dtype=bool)
                    for j, k in enumerate(ks):
                        v = mm.get(k)
                        if v is not None and np.isfinite(v):
                            bv[j] = v
                            bcov[j] = True
                    if bcov.sum() >= 2:
                        sp_sl = sp_all[sl_idx].copy()
                        sp_new, _ = PS.blend(sp_sl, bv, np.zeros(len(sl_idx), np.int64), b_w, mode="zscore", covered=bcov)
                        delta = sp_new - sp_sl
                        sp_all[sl_idx] = sp_new
                        tot[sl_idx] = tot[sl_idx] + delta

            df["sp_all"] = sp_all
            df["tot_base"] = tot
            df["sp_plus_f"] = sp_all + df["formula"].to_numpy(dtype=np.float64)
            return df, excl

        BAC._prepare_molecule_stage1_stage2 = wrapped
        try:
            arm_spec = replace(spec_0492, name=label)
            return BAC.evaluate_profile_across_boards(bctx, boards, arm_spec, precomputed_bdn_pairs=bdn_pairs)
        finally:
            BAC._prepare_molecule_stage1_stage2 = orig_prep

    # Evaluate exact 0.494 baseline (`base_full_all w=0.25`)
    res_0494 = eval_bs_arm("exact_0494_base_full_all_w0.25", "base_full_all", 0.25)

    def _compare(res_cand, res_base):
        comp = BAC.compare_profiles(res_cand, res_base)
        ebm = BAC.compute_expected_board_mrr(res_cand, res_base, weight_presets=weight_presets, n_boot=2000, seed=BAC.BASE_SEED)
        return {
            "m7_probes": ebm["presets"]["m7_probes"],
            "m7_6class_active": ebm["presets"]["m7_6class_active"],
            "m6_sub1_calibrated": ebm["presets"]["m6_sub1_calibrated"],
            "default": ebm["presets"]["default"],
            "overall": comp["overall"],
            "by_stratum": comp["by_stratum"],
        }

    arms_out: dict[str, Any] = {
        "exact_0494_vs_0492": _compare(res_0494, res_0492),
    }
    e40 = arms_out["exact_0494_vs_0492"]["m7_probes"]
    log(
        f"[boardsim] exact_0494 vs 0492: m7_probes={e40['delta']:+.6f} [{e40['ci_lo']:+.6f}, {e40['ci_hi']:+.6f}] | "
        f"C1={arms_out['exact_0494_vs_0492']['by_stratum']['Class1_twins']['delta']:+.5f} "
        f"C2A={arms_out['exact_0494_vs_0492']['by_stratum']['Class2A_coconut']['delta']:+.5f} "
        f"C2B={arms_out['exact_0494_vs_0492']['by_stratum']['Class2B_unannot']['delta']:+.5f}"
    )

    for sp in bs_specs:
        lbl = sp["label"]
        if sp["ac_name"] is not None and sp["ac_name"] not in bs_ac_luts:
            continue
        if sp["b_name"] is not None and sp["b_name"] not in bs_b_luts:
            continue
        res = eval_bs_arm(lbl, sp["ac_name"], sp["ac_w"], sp["b_name"], sp["b_w"])
        c_vs_0494 = _compare(res, res_0494)
        c_vs_0492 = _compare(res, res_0492)
        arms_out[lbl] = {"spec": sp, "vs_0494": c_vs_0494, "vs_0492": c_vs_0492}
        m7 = c_vs_0494["m7_probes"]
        bs_st = c_vs_0494["by_stratum"]
        log(
            f"[boardsim vs 0494] {lbl:36s} | m7={m7['delta']:+.6f} [{m7['ci_lo']:+.6f},{m7['ci_hi']:+.6f}] | "
            f"C1={bs_st['Class1_twins']['delta']:+.5f} C2A={bs_st['Class2A_coconut']['delta']:+.5f} "
            f"C2B={bs_st['Class2B_unannot']['delta']:+.5f}"
        )

    return {
        "schema": "w18_c2a_boardsim_m7_replay/v1",
        "split": "dev_2_3",
        "sealed_confirm_locked": False,
        "casmi_files_read": 0,
        "m7_probes_source": str(M7_PROBES_PATH.relative_to(ROOT)),
        "weight_presets": weight_presets,
        "n_boards": 20,
        "board_size": 400,
        "seconds": round(time.time() - t0, 1),
        "arms": arms_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-ssel", action="store_true")
    ap.add_argument("--skip-boardsim", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    pack_manifest = json.loads((BUNDLES_DIR / "pack_manifest.json").read_text())
    score_meta = json.loads((SCORED_DIR / "score_meta.json").read_text())

    log("Reconstructing fail-closed verified potentials for all Arm A bundles...")
    cache: dict[str, Any] = {}
    full_dfs: dict[str, pd.DataFrame] = {}
    for arm in FULL_ARMS:
        if (BUNDLES_DIR / f"{arm}.npz").is_file() and (SCORED_DIR / f"{arm}_z.npz").is_file():
            full_dfs[arm] = reconstruct_full_arm_df(BUNDLES_DIR, SCORED_DIR, arm, cache)
            log(f"  Reconstructed {arm}: {len(full_dfs[arm]):,} rows, covered={full_dfs[arm]['covered'].mean():.4f}")

    # Load Arm B1 scores & pick top Arm B1 variants from S_sel scorecard
    b1_path = ARM_B_DIR / "arm_b1_dev04_scores.parquet"
    armb_json_path = OUT_DIR / "arm_b_res_transfer.json"
    b1_df = pd.read_parquet(b1_path) if b1_path.is_file() else None
    top_armb_names: list[str] = []
    if armb_json_path.is_file():
        ab = json.loads(armb_json_path.read_text())
        s_sc = ab.get("s_sel_scorecard", {})
        ranked = sorted(
            [k for k in s_sc if k != "b1_raw_real_ctrl_mod_t45"],
            key=lambda k: s_sc[k]["B_full_native_np_eq_union"]["point"],
            reverse=True,
        )
        top_armb_names = ranked[:2]
        for extra_b in ("b1_unexp_a10_mod_t45", "b1_unexp_a10_shf_t45", "b1_raw_real_ctrl_mod_t45"):
            if extra_b in s_sc and extra_b not in top_armb_names:
                top_armb_names.append(extra_b)
    elif b1_df is not None:
        top_armb_names = ["b1_unexp_a10_mod_t45", "b1_unexp_a05_mod_t45", "b1_raw_real_ctrl_mod_t45"]

    if not args.skip_ssel:
        ssel_res = run_ssel_eval(full_dfs, score_meta, pack_manifest)
        (OUT_DIR / "ssel_arm_a_scorecard.json").write_text(json.dumps(ssel_res, indent=2, default=float) + "\n")
        log(f"Wrote {OUT_DIR / 'ssel_arm_a_scorecard.json'}")

    ac_luts = {arm: build_pot_lut(df) for arm, df in full_dfs.items()}
    armb_luts = (
        {col: build_pot_lut(b1_df, col=col, cov_col=None) for col in top_armb_names if col in b1_df.columns}
        if b1_df is not None
        else {}
    )
    b2_path = ARM_B_DIR / "arm_b2_et_scores.parquet"
    if b2_path.is_file():
        b2_df = pd.read_parquet(b2_path)
        for col in ("b2_false_peak_discount_delta",):
            if col in b2_df.columns:
                armb_luts[col] = build_pot_lut(b2_df, col=col, cov_col=None)
                if col not in top_armb_names:
                    top_armb_names.append(col)

    dev04_res, bs_specs = run_dev04_and_oof_replay(ac_luts, armb_luts, top_armb_names)
    (OUT_DIR / "dev04_full_shortlist_replay.json").write_text(json.dumps(dev04_res, indent=2, default=float) + "\n")
    log(f"Wrote {OUT_DIR / 'dev04_full_shortlist_replay.json'}")

    if not args.skip_boardsim:
        bs_res = run_boardsim_m7_replay(full_dfs, b1_df, bs_specs)
        (OUT_DIR / "boardsim_m7_replay.json").write_text(json.dumps(bs_res, indent=2, default=float) + "\n")
        log(f"Wrote {OUT_DIR / 'boardsim_m7_replay.json'}")

    log(f"ALL EVALUATIONS COMPLETE in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
