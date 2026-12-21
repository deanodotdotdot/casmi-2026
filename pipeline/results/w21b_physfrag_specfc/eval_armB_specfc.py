#!/usr/bin/env python3
"""Formal 0-CU Evaluation of Wave 21B Arm B (`Spectral-FC`: Zero-Prior Formula-Level Spectral Consensus)
on top of exact `0.501` (`w18_0500_lse_fiora_v2`).

Evaluates on BOTH:
  1. `dev04_cube` (`Enveda 168`, `TIMS Bench 17`, `Public NP 844`, `GNPS 2,341`, `dev_0_4 3,370`;
     `noref`, `twins`, `nolib`):
     - Full grid over spectral sources (`sp_pure`, `fwd_phys`, `fwd_z_avg`, `spec_post_pure`),
       aggregations (`max`, `max_evd10`, `max_evd05`, `max_blom`, `top3_mean`, `top20pct_mean`,
       `lse_mean_t05`, `lse_mean_t10`, `lse_raw_t10`), weights `w >= 0`, BOTH `FULL` (unconstrained,
       `stdR == 1.0`, `0%` prior shrinkage) and `KEEP1` (`Ranks 2..25`, `H_top1 == 0.0000`),
       multi-formula-only gated (`n_formulas >= 2`, exact `0.0` delta on single-formula queries!).
     - Strict 5-fold nested OOF (`TIMS Bench` 100% zero-shot holdout).
     - 5-seed shuffled-spectrum null control (proves zero isomer-count or prior artifact!).
  2. Coupled `boardsim_ac dev_2_3` (`20 x 400` virtual boards, `m7_probes` + `C1`, `C2A`, `C2B`, `C3A`, `C3B`):
     - Both post-BDN and pre-BDN variants, both `FULL` and `KEEP1`, exact `stdR == 1.0`.
     - Strict 5-fold cluster-disjoint nested OOF maximizing `m7_probes` (with `C2A >= -0.0010` guard).
     - 5-seed shuffled-spectrum null control.

0.0 CU, 0 CASMI reads, `nice -n 10`, `OMP_NUM_THREADS=1`, `<= 10` workers.
Writes: `pipeline/results/w21b_physfrag_specfc/armB_specfc_report.json`
"""
from __future__ import annotations

from dataclasses import replace
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.evaluation import dev04_cube as DC
from pipeline.fiora_timstof.prod_scorer import blend_fiora_into_glacier_slot
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.isomer_rank import idf_modcos_ana as IMA
from pipeline.orth_anacross import prod_scorer as PS
from pipeline.paths import INPUTS
from pipeline.results.w15_ma1a_lite.w13c1_blend_hook import read_board_manifest
from pipeline.results.w20b_keep1_rrf_massprior.data_loader import (
    M7_PROBES_JSON,
    W18E_REF_BS_JSON,
    load_dev04_bundle,
    paired_ci,
)
from pipeline.results.w20b_keep1_rrf_massprior.eval_boardsim_ac import (
    _run_boardsim_nested_oof,
    _top1_metrics,
    _weighted_cluster_bootstrap,
)
from pipeline.results.w20b_keep1_rrf_massprior.eval_dev04_oof_and_null import _eval_modes_tot, _nested_oof_select
from pipeline.results.w21b_physfrag_specfc import spectral_fc as SFC

OUT_DIR = Path(__file__).resolve().parent
N_WORKERS = 10
_BS_GLOBAL: dict[str, Any] = {}


def _zscore_per_mol_1d(x: np.ndarray, mol_idx: np.ndarray) -> np.ndarray:
    out = np.full(len(x), np.nan, dtype=np.float64)
    order = np.argsort(mol_idx, kind="stable")
    ms = mol_idx[order]
    bounds = np.flatnonzero(np.r_[True, ms[1:] != ms[:-1], True]) if len(ms) else np.zeros(1, np.int64)
    for a, b in zip(bounds[:-1], bounds[1:]):
        loc = order[a:b]
        v = x[loc]
        fin = np.isfinite(v)
        if int(fin.sum()) >= 2:
            sd = float(v[fin].std())
            if sd > 1e-12:
                out[loc[fin]] = (v[fin] - float(v[fin].mean())) / sd
            else:
                out[loc[fin]] = 0.0
    return out


def _precompute_fc_ds(
    d: dict[str, Any],
    src_ds: np.ndarray,
    agg_mode: str,
    *,
    min_formulas: int = 2,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute `(fc_sl, cov_sl, single_f_touched)` aligned to `d['short']` once for a dataset."""
    n_sl = len(d["short"])
    fc_sl = np.zeros(n_sl, dtype=np.float64)
    cov_sl = np.zeros(n_sl, dtype=bool)
    fkey_sl = d["fkey"][d["short"]]
    single_f_touched = 0
    for a, b in zip(d["cuts_s"][:-1], d["cuts_s"][1:]):
        loc = d["ord_s"][a:b]
        if len(loc) < 2:
            continue
        s_loc = src_ds[loc]
        if rng is not None:
            s_loc = s_loc[rng.permutation(len(s_loc))]
        fk_loc = fkey_sl[loc]
        fc_loc, active = SFC.compute_formula_consensus_one_mol(
            s_loc, fk_loc, agg_mode=agg_mode, min_formulas=min_formulas
        )
        if active:
            if int(len(np.unique(fk_loc))) < 2:
                single_f_touched += 1
            fc_sl[loc] = fc_loc
            cov_sl[loc] = True
    return fc_sl, cov_sl, single_f_touched


def _apply_dev04_from_precomp(
    B: dict[str, Any],
    fc_by_mode_ds: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
    weight: float,
    *,
    keep1: bool = False,
) -> tuple[dict[str, dict[str, np.ndarray]], float]:
    """Fast vectorized application of precomputed Spectral-FC across dev04 with exact stdR == 1.0 check."""
    ds_tables = B["ds_tables"]
    out: dict[str, dict[str, np.ndarray]] = {}
    max_stdr_err = 0.0
    for mode in ("noref", "twins", "nolib"):
        out[mode] = {}
        for ds in DC.DEV_DATASETS:
            d = ds_tables[ds]
            md = d["modes"][mode]
            tot_b = md["tot_0501"]
            short_ds = d["short"]
            prior_sl = d["prior"][short_ds]
            mol_s = d["mol_arr"][short_ds]
            frank = d["frank"]
            fc_sl, cov_sl = fc_by_mode_ds[mode][ds]

            sp_base = np.nan_to_num(tot_b[short_ds], nan=0.0) - prior_sl
            sp_new, _ = PS.blend(sp_base, fc_sl, mol_s, float(weight), mode="zscore", covered=cov_sl)

            # Fast exact variance-lock check on active molecules
            if mode == "noref":
                for a, b in zip(d["cuts_s"][:-1], d["cuts_s"][1:]):
                    loc = d["ord_s"][a:b]
                    if len(loc) < 2 or not cov_sl[loc[0]]:
                        continue
                    s0 = float(np.std(sp_base[loc]))
                    s1 = float(np.std(sp_new[loc]))
                    if s0 > 1e-12:
                        max_stdr_err = max(max_stdr_err, abs(s1 / s0 - 1.0))

            tot_c = tot_b.copy()
            tot_c[short_ds] = tot_b[short_ds] + (sp_new - sp_base)
            if keep1:
                tot_k1 = tot_b.copy()
                for a, b in zip(d["cuts_s"][:-1], d["cuts_s"][1:]):
                    loc = d["ord_s"][a:b]
                    if len(loc) < 2 or not cov_sl[loc[0]]:
                        continue
                    g_rows = short_ds[loc]
                    proj, _ = IMA.apply_keep1_projection(tot_b[g_rows], tot_c[g_rows], frank[g_rows], row_order=g_rows)
                    tot_k1[g_rows] = proj
                tot_c = tot_k1
            out[mode][ds] = tot_c
    return out, max_stdr_err


def _eval_modes_mrr_fast(
    B: dict[str, Any],
    tot_by_mode_ds: dict[str, dict[str, np.ndarray]],
    tot_base_key: str,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]]]:
    """Fast vectorized MRR + H_top1/G_top1 evaluation across noref/twins/nolib."""
    from pipeline.evaluation import judge as J
    n_mol = B["n_mol"]
    ds_tables = B["ds_tables"]
    rr_out = {m: np.zeros(n_mol, dtype=np.float64) for m in ("noref", "twins", "nolib")}
    top1_stats = {}
    for mode in ("noref", "twins", "nolib"):
        h_cnt, g_cnt = 0, 0
        for ds in DC.DEV_DATASETS:
            d = ds_tables[ds]
            md = d["modes"][mode]
            tot_b = md[tot_base_key]
            tot_c = tot_by_mode_ds[mode][ds]
            _, rr_b = J._eval_mrr_fast(d["mol_arr"], d["n_mol"], tot_b, d["frank"], d["is_ans"], lib_arr=md["lib_m"], cutoff=md["cut_m"])
            _, rr_c = J._eval_mrr_fast(d["mol_arr"], d["n_mol"], tot_c, d["frank"], d["is_ans"], lib_arr=md["lib_m"], cutoff=md["cut_m"])
            rr_b = np.nan_to_num(rr_b, nan=0.0)
            rr_c = np.nan_to_num(rr_c, nan=0.0)
            rr_out[mode][d["gidx"]] = rr_c
            b1 = rr_b >= 0.999999
            c1 = rr_c >= 0.999999
            h_cnt += int((b1 & (~c1)).sum())
            g_cnt += int(((~b1) & c1).sum())
        top1_stats[mode] = {
            "H_top1": float(h_cnt / n_mol),
            "G_top1": float(g_cnt / n_mol),
            "H_top1_count": int(h_cnt),
            "G_top1_count": int(g_cnt),
        }
    return rr_out, top1_stats


def _fast_paired_point(cand: np.ndarray, base: np.ndarray, masks: Mapping[str, np.ndarray]) -> dict[str, dict[str, Any]]:
    out = {}
    for k, msk in masks.items():
        d = cand[msk] - base[msk]
        out[k] = {
            "n": int(len(d)),
            "base": float(base[msk].mean()),
            "cand": float(cand[msk].mean()),
            "delta": float(d.mean()),
            "wins": int((d > 1e-12).sum()),
            "losses": int((d < -1e-12).sum()),
        }
    return out


def _worker_bs_eval(arm_spec: dict[str, Any]):
    t_a = time.monotonic()
    sh = _BS_GLOBAL
    name = arm_spec["name"]
    is_base = bool(arm_spec.get("is_base", False))
    placement = str(arm_spec.get("placement", "post_bdn"))
    src_name = arm_spec.get("src_name", "sp_pure")
    agg_mode = arm_spec.get("agg_mode", "top20pct_mean")
    weight = float(arm_spec.get("weight", 0.0))
    keep1 = bool(arm_spec.get("keep1", False))
    min_formulas = int(arm_spec.get("min_formulas", 2))
    null_seed = arm_spec.get("null_seed")

    bctx = sh["bctx"]
    boards = sh["boards"]
    spec_now13 = sh["spec_now13"]
    bdn_pairs = sh["bdn_pairs"]
    orig_prep = sh["orig_prep"]
    orig_bdn = BDN.apply_batch_delta_network
    base_prep_cache = sh["base_prep_cache"]
    lut_fiora = sh["lut_fiora"]
    src_luts = sh["src_luts"]

    arm_cache: dict = {}
    live_slot_meta: dict[str, tuple[dict[str, float], dict[str, float], set[str]]] = {}
    rng = np.random.default_rng(int(null_seed)) if null_seed is not None else None
    max_stdr_err = 0.0

    def wrapped_prep(c_ctx, ds, mid, stratum, sp_spec, **kw):
        nonlocal max_stdr_err
        tag = f"{ds}:{mid}"
        k = (str(ds), str(mid), str(stratum))
        hit = arm_cache.get(k)
        if hit is not None:
            df_h, excl_h, pmap, fmap, slset = hit
            live_slot_meta[tag] = (pmap, fmap, slset)
            return df_h, excl_h
        df0, excl = base_prep_cache[k]
        mb = lut_fiora.get((str(ds), str(mid)))
        if df0.empty or not mb:
            pmap = dict(zip(df0["key"].astype(str), df0["prior"].to_numpy(np.float64))) if not df0.empty else {}
            fmap = dict(zip(df0["key"].astype(str), df0["formula"].to_numpy(np.float64))) if not df0.empty else {}
            slset = set(df0.loc[df0["in_shortlist"].to_numpy(bool), "key"].astype(str)) if not df0.empty else set()
            arm_cache[k] = (df0, excl, pmap, fmap, slset)
            live_slot_meta[tag] = (pmap, fmap, slset)
            return df0, excl
        sl_idx = np.flatnonzero(df0["in_shortlist"].to_numpy(dtype=bool))
        if len(sl_idx) == 0:
            pmap = dict(zip(df0["key"].astype(str), df0["prior"].to_numpy(np.float64)))
            fmap = dict(zip(df0["key"].astype(str), df0["formula"].to_numpy(np.float64)))
            arm_cache[k] = (df0, excl, pmap, fmap, set())
            live_slot_meta[tag] = (pmap, fmap, set())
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

        if (not is_base) and placement == "pre_bdn" and weight > 0.0:
            s_lut = src_luts[src_name].get((str(ds), str(mid)))
            if s_lut:
                s_loc = np.array([s_lut.get(str(kk), np.nan) for kk in ks_l], dtype=np.float64)
                if rng is not None:
                    s_loc = s_loc[rng.permutation(len(s_loc))]
                pr_sl = df0["prior"].to_numpy(dtype=np.float64)[sl_idx]
                fk_sl = df0["formula_key"].to_numpy(dtype=np.uint64)[sl_idx]
                fr_sl = df0["formula_rank"].to_numpy(dtype=np.int64)[sl_idx]
                new_sl, active, serr = SFC.blend_spectral_fc_one_mol(
                    tot_b[sl_idx],
                    pr_sl,
                    s_loc,
                    fk_sl,
                    agg_mode=agg_mode,
                    weight=weight,
                    min_formulas=min_formulas,
                    keep1=keep1,
                    frank_sl=fr_sl,
                    row_order=sl_idx,
                )
                if active:
                    max_stdr_err = max(max_stdr_err, serr)
                    delta = new_sl - tot_b[sl_idx]
                    tot_b[sl_idx] = new_sl
                    sp_b[sl_idx] = sp_b[sl_idx] + delta

        df = df0.copy()
        df["sp_all"] = sp_b
        df["tot_base"] = tot_b
        df["sp_plus_f"] = sp_b + df["formula"].to_numpy(dtype=np.float64)
        pmap = dict(zip(df["key"].astype(str), df["prior"].to_numpy(np.float64)))
        fmap = dict(zip(df["key"].astype(str), df["formula"].to_numpy(np.float64)))
        slset = set(str(kk) for kk in ks_l)
        arm_cache[k] = (df, excl, pmap, fmap, slset)
        live_slot_meta[tag] = (pmap, fmap, slset)
        return df, excl

    def wrapped_bdn(mol_arr, n_mol, mol_ids, tot, frank, keys, smiles, formula_key, *args, **kwargs):
        nonlocal max_stdr_err
        tot_post, info_bdn = orig_bdn(mol_arr, n_mol, mol_ids, tot, frank, keys, smiles, formula_key, *args, **kwargs)
        if is_base or placement != "post_bdn" or weight <= 0.0:
            return tot_post, info_bdn

        order_m = np.argsort(mol_arr, kind="stable")
        ms = mol_arr[order_m]
        bounds = np.flatnonzero(np.r_[True, ms[1:] != ms[:-1], True]) if len(ms) else np.zeros(1, np.int64)
        tot_out = tot_post.copy()

        for mi in range(n_mol):
            rows = order_m[bounds[mi]:bounds[mi + 1]]
            if len(rows) < 2:
                continue
            mid_tag = str(mol_ids[mi])
            ds_s, mid_s = mid_tag.split(":", 1)
            meta = live_slot_meta.get(mid_tag)
            if meta is None:
                continue
            pmap, fmap, slset = meta
            if not slset:
                continue
            rk = keys[rows]
            sl_loc = [j for j, kk in enumerate(rk) if str(kk) in slset]
            if len(sl_loc) < 2:
                continue
            sl_rows = rows[np.asarray(sl_loc, dtype=np.int64)]
            pr_sl = np.array([pmap.get(str(keys[r]), 0.0) for r in sl_rows], dtype=np.float64)
            fk_sl = formula_key[sl_rows]
            if src_name == "spec_post_pure":
                fm_sl = np.array([fmap.get(str(keys[r]), 0.0) for r in sl_rows], dtype=np.float64)
                s_loc = np.nan_to_num(tot_post[sl_rows], nan=0.0) - pr_sl - fm_sl
            else:
                s_lut = src_luts[src_name].get((ds_s, mid_s))
                if not s_lut:
                    continue
                s_loc = np.array([s_lut.get(str(keys[r]), np.nan) for r in sl_rows], dtype=np.float64)
            if rng is not None:
                s_loc = s_loc[rng.permutation(len(s_loc))]
            new_sl, active, serr = SFC.blend_spectral_fc_one_mol(
                tot_post[sl_rows],
                pr_sl,
                s_loc,
                fk_sl,
                agg_mode=agg_mode,
                weight=weight,
                min_formulas=min_formulas,
                keep1=keep1,
                frank_sl=frank[sl_rows],
                row_order=sl_rows,
            )
            if active:
                max_stdr_err = max(max_stdr_err, serr)
                tot_out[sl_rows] = new_sl
        return tot_out, info_bdn

    bctx._prob_cache.clear()
    BAC._prepare_molecule_stage1_stage2 = wrapped_prep
    BDN.apply_batch_delta_network = wrapped_bdn
    try:
        res = BAC.evaluate_profile_across_boards(
            bctx, boards, replace(spec_now13, name=name), precomputed_bdn_pairs=bdn_pairs
        )
    finally:
        BAC._prepare_molecule_stage1_stage2 = orig_prep
        BDN.apply_batch_delta_network = orig_bdn
        bctx._prob_cache.clear()

    res["_max_stdr_err"] = float(max_stdr_err)
    return name, res, time.monotonic() - t_a


def main() -> int:
    t0 = time.monotonic()
    B = load_dev04_bundle(verify_ref=True)
    sl_full = B["sl_full"]
    signals = B["signals_sl"]
    rr_0501 = B["rr_0501"]
    ds_tables = B["ds_tables"]
    a_w = float(B["w_ship"]["a"])
    s_mol = sl_full["mol_idx"].to_numpy(dtype=np.int64)
    n_mol = B["n_mol"]

    # Pure spectral sources (ZERO DB prior, ZERO MS1 formula_llr!)
    g2_fiora, _ = blend_fiora_into_glacier_slot(
        signals["glacier_v2"], signals["fiora_hyb"], s_mol, np.arange(len(sl_full), dtype=np.int64), n_mol, 0.14, fill_na_k=True
    )
    z_g2 = _zscore_per_mol_1d(signals["glacier_v2"], s_mol)
    z_fi = _zscore_per_mol_1d(signals["fiora_hyb"], s_mol)
    fwd_z_avg = np.where(
        np.isfinite(z_g2) & np.isfinite(z_fi),
        0.5 * (z_g2 + z_fi),
        np.where(np.isfinite(z_g2), z_g2, z_fi),
    )
    spec_sources_sl = {
        "sp_pure": signals["sp_fiora"],
        "fwd_phys": g2_fiora,
        "fwd_z_avg": fwd_z_avg,
    }

    # =========================================================================
    # PART 1: dev04_cube FULL GRID (FAST VECTORIZED) + STRICT 5-FOLD OOF + NULL
    # =========================================================================
    t_p1 = time.monotonic()
    agg_list = ("max", "max_evd10", "max_evd05", "max_blom", "top3_mean", "top20pct_mean", "lse_mean_t05", "lse_mean_t10", "lse_raw_t10")
    src_aggs = {
        "sp_pure": agg_list,
        "fwd_phys": agg_list,
        "fwd_z_avg": ("max", "max_blom", "top3_mean", "top20pct_mean", "lse_mean_t05"),
        "spec_post_pure": ("max", "max_blom", "top3_mean", "top20pct_mean", "lse_mean_t05"),
    }
    w_grid = (0.05, 0.10, 0.20, 0.35)

    dev04_grid_rr: dict[str, dict[str, np.ndarray]] = {}
    dev04_grid_summary: dict[str, Any] = {}
    max_stdr_all = 0.0

    for src, aggs in src_aggs.items():
        for agg in aggs:
            # Precompute fc once per (src, agg)!
            fc_by_mode_ds: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
            if src == "spec_post_pure":
                for mode in ("noref", "twins", "nolib"):
                    fc_by_mode_ds[mode] = {}
                    for ds in DC.DEV_DATASETS:
                        d = ds_tables[ds]
                        short_ds = d["short"]
                        src_ds = np.nan_to_num(d["modes"][mode]["tot_0501"][short_ds], nan=0.0) - d["prior"][short_ds] - a_w * d["fllr"][short_ds]
                        fc_sl, cov_sl, sft = _precompute_fc_ds(d, src_ds, agg)
                        assert sft == 0
                        fc_by_mode_ds[mode][ds] = (fc_sl, cov_sl)
            else:
                fc_ds_shared: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                for ds in DC.DEV_DATASETS:
                    d = ds_tables[ds]
                    src_ds = spec_sources_sl[src][d["sl_pos"]]
                    fc_sl, cov_sl, sft = _precompute_fc_ds(d, src_ds, agg)
                    assert sft == 0
                    fc_ds_shared[ds] = (fc_sl, cov_sl)
                for mode in ("noref", "twins", "nolib"):
                    fc_by_mode_ds[mode] = fc_ds_shared

            for keep1 in (False, True):
                k_tag = "KEEP1" if keep1 else "FULL"
                for w in w_grid:
                    cname = f"{k_tag}__{src}__{agg}__w{w:.2f}"
                    tot_md, serr = _apply_dev04_from_precomp(B, fc_by_mode_ds, w, keep1=keep1)
                    assert serr < 1e-9, f"stdR violation on {cname}: {serr}"
                    max_stdr_all = max(max_stdr_all, serr)
                    rr_c, top1_c = _eval_modes_mrr_fast(B, tot_md, "tot_0501")
                    if keep1:
                        assert top1_c["noref"]["H_top1_count"] == 0, f"KEEP1 violated on {cname}"
                    dev04_grid_rr[cname] = rr_c
                    dev04_grid_summary[cname] = {
                        "noref": _fast_paired_point(rr_c["noref"], rr_0501["noref"], B["masks"]),
                        "nolib": _fast_paired_point(rr_c["nolib"], rr_0501["nolib"], B["masks"]),
                        "top1": top1_c["noref"],
                    }

    print(f"[{time.monotonic() - t0:.1f}s] Finished dev04_cube 224-config grid in {time.monotonic() - t_p1:.1f}s (max_stdr_err={max_stdr_all:.2e})", flush=True)

    # Print top configs per mode with exact bootstrap CIs
    for k_tag in ("FULL", "KEEP1"):
        keys_k = [k for k in dev04_grid_summary if k.startswith(f"{k_tag}__")]
        keys_k.sort(key=lambda k: dev04_grid_summary[k]["noref"]["dev_0_4"]["delta"], reverse=True)
        print(f"\n--- Top 12 dev04_cube ({k_tag}) by dev_0_4 noref delta ---", flush=True)
        for k in keys_k[:12]:
            ci_dev = paired_ci(dev04_grid_rr[k]["noref"], rr_0501["noref"], B["masks"]["dev_0_4"])
            dev04_grid_summary[k]["noref"]["dev_0_4"] = ci_dev
            p = dev04_grid_summary[k]["noref"]
            t1 = dev04_grid_summary[k]["top1"]
            print(
                f"  {k:44s} | Env={p['enveda_0_4']['delta']:+.5f} TIMS={p['timsbench']['delta']:+.5f} "
                f"PubNP={p['public_np_0_4']['delta']:+.5f} GNPS={p['gnps_0_4']['delta']:+.5f} "
                f"dev04={ci_dev['delta']:+.5f} [{ci_dev['ci_lo']:+.5f},{ci_dev['ci_hi']:+.5f}] "
                f"| H1={t1['H_top1']:.4f} G1={t1['G_top1']:.4f}",
                flush=True,
            )

    inv_aggs = ("max_evd10", "max_evd05", "max_blom", "top20pct_mean", "lse_mean_t05", "lse_mean_t10")
    oof_groups = {
        "FULL_all": [k for k in dev04_grid_rr if k.startswith("FULL__")],
        "FULL_count_inv": [k for k in dev04_grid_rr if k.startswith("FULL__") and any(f"__{a}__" in k for a in inv_aggs)],
        "KEEP1_all": [k for k in dev04_grid_rr if k.startswith("KEEP1__")],
        "KEEP1_count_inv": [k for k in dev04_grid_rr if k.startswith("KEEP1__") and any(f"__{a}__" in k for a in inv_aggs)],
    }
    dev04_oof_out: dict[str, Any] = {}
    print("\n=== dev04_cube STRICT 5-FOLD NESTED OOF (TIMS Bench 100% Zero-Shot) ===", flush=True)
    for gname, gkeys in oof_groups.items():
        ores = _nested_oof_select(B, dev04_grid_rr, rr_0501, gkeys, require_env_nonneg=True)
        dev04_oof_out[gname] = {k: v for k, v in ores.items() if k != "oof_rr"}
        p = ores["paired"]["noref"]
        print(
            f"  {gname:18s} | folds={ores['chosen_by_fold']} | "
            f"Env={p['enveda_0_4']['delta']:+.5f} TIMS={p['timsbench']['delta']:+.5f} "
            f"PubNP={p['public_np_0_4']['delta']:+.5f} GNPS={p['gnps_0_4']['delta']:+.5f} "
            f"dev04={p['dev_0_4']['delta']:+.5f} [{p['dev_0_4']['ci_lo']:+.5f},{p['dev_0_4']['ci_hi']:+.5f}]",
            flush=True,
        )

    # 5-seed Shuffled-Spectrum Null Control on dev04_cube
    null_targets = [
        ("FULL__sp_pure__max__w0.20", "sp_pure", "max", 0.20, False),
        ("FULL__sp_pure__lse_raw_t10__w0.20", "sp_pure", "lse_raw_t10", 0.20, False),
        ("FULL__sp_pure__top3_mean__w0.20", "sp_pure", "top3_mean", 0.20, False),
        ("FULL__sp_pure__top20pct_mean__w0.20", "sp_pure", "top20pct_mean", 0.20, False),
        ("FULL__sp_pure__lse_mean_t05__w0.20", "sp_pure", "lse_mean_t05", 0.20, False),
        ("FULL__sp_pure__max_blom__w0.20", "sp_pure", "max_blom", 0.20, False),
        ("FULL__fwd_phys__top20pct_mean__w0.20", "fwd_phys", "top20pct_mean", 0.20, False),
        ("KEEP1__sp_pure__top20pct_mean__w0.20", "sp_pure", "top20pct_mean", 0.20, True),
    ]
    dev04_null_out: dict[str, Any] = {}
    print("\n=== dev04_cube 5-SEED SHUFFLED-SPECTRUM NULL CONTROL (Detecting Order-Statistic Bias!) ===", flush=True)
    for label, src, agg, w, k1 in null_targets:
        d_dev, d_gnps = [], []
        for s_i in range(5):
            rng = np.random.default_rng(20261200 + s_i)
            fc_ds_s = {}
            for ds in DC.DEV_DATASETS:
                d = ds_tables[ds]
                fc_sl, cov_sl, _ = _precompute_fc_ds(d, spec_sources_sl[src][d["sl_pos"]], agg, rng=rng)
                fc_ds_s[ds] = (fc_sl, cov_sl)
            fc_md = {m: fc_ds_s for m in ("noref", "twins", "nolib")}
            tot_n, _ = _apply_dev04_from_precomp(B, fc_md, w, keep1=k1)
            rr_n, _ = _eval_modes_mrr_fast(B, tot_n, "tot_0501")
            d_dev.append(float((rr_n["noref"] - rr_0501["noref"]).mean()))
            d_gnps.append(float((rr_n["noref"][B["masks"]["gnps_0_4"]] - rr_0501["noref"][B["masks"]["gnps_0_4"]]).mean()))
        dev04_null_out[label] = {
            "dev04_mean": float(np.mean(d_dev)),
            "dev04_sd": float(np.std(d_dev)),
            "gnps_mean": float(np.mean(d_gnps)),
            "pass_le_0002": bool(float(np.mean(d_dev)) <= 0.0002),
            "seeds": d_dev,
        }
        print(
            f"  {label:40s} | null dev04={np.mean(d_dev):+.5f} (sd={np.std(d_dev):.5f}) "
            f"| null GNPS={np.mean(d_gnps):+.5f} | pass={float(np.mean(d_dev)) <= 0.0002}",
            flush=True,
        )

    # =========================================================================
    # PART 2: COUPLED boardsim_ac dev_2_3 (20x400, m7_probes, strict 5-fold OOF)
    # =========================================================================
    print(f"\n[{time.monotonic() - t0:.1f}s] Loading boardsim_ac dev_2_3 context...", flush=True)
    m7_data = json.loads(M7_PROBES_JSON.read_text())
    m7_w = m7_data["weights"]
    def_w = BAC.BOARD_WEIGHT_PRESETS["default"]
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

    def _build_lut(arr: np.ndarray) -> dict[tuple[str, str], dict[str, float]]:
        lk: dict[tuple[str, str], dict[str, float]] = {}
        tmp = sl_prim.assign(v=arr[sl_prim_idx])
        for (ds, mid), grp in tmp.groupby(["dataset", "molecule_id"], sort=False):
            lk[(str(ds), str(mid))] = dict(zip(grp["key"].astype(str), grp["v"].to_numpy(np.float64)))
        return lk

    lut_fiora = _build_lut(B["sp_fiora_base"])
    src_luts = {k: _build_lut(v) for k, v in spec_sources_sl.items()}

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

    BAC._prepare_molecule_stage1_stage2 = _cached_raw_prep
    try:
        BAC.evaluate_profile_across_boards(bctx, boards, replace(spec_now13, name="_warmup"), precomputed_bdn_pairs=bdn_pairs)
    finally:
        BAC._prepare_molecule_stage1_stage2 = orig_prep
        bctx._prob_cache.clear()

    global _BS_GLOBAL
    _BS_GLOBAL = {
        "bctx": bctx,
        "boards": boards,
        "spec_now13": spec_now13,
        "bdn_pairs": bdn_pairs,
        "orig_prep": orig_prep,
        "base_prep_cache": base_prep_cache,
        "lut_fiora": lut_fiora,
        "src_luts": src_luts,
    }

    # Build clean, focused boardsim_ac evaluation grid (~80 arms -> ~40s on 10 workers!)
    bs_arms: list[dict[str, Any]] = [{"name": "BASE_0501", "is_base": True}]

    for src in ("sp_pure", "fwd_phys"):
        for agg in ("max", "max_evd05", "max_blom", "top3_mean", "top20pct_mean", "lse_mean_t05", "lse_mean_t10"):
            for w in (0.05, 0.10, 0.20, 0.35):
                bs_arms.append({
                    "name": f"POST_FULL__{src}__{agg}__w{w:.2f}",
                    "placement": "post_bdn",
                    "src_name": src,
                    "agg_mode": agg,
                    "weight": w,
                    "keep1": False,
                })

    for src in ("sp_pure", "fwd_phys"):
        for agg in ("top3_mean", "top20pct_mean", "lse_mean_t05", "max_blom"):
            for w in (0.10, 0.20, 0.35):
                bs_arms.append({
                    "name": f"PRE_FULL__{src}__{agg}__w{w:.2f}",
                    "placement": "pre_bdn",
                    "src_name": src,
                    "agg_mode": agg,
                    "weight": w,
                    "keep1": False,
                })

    for src in ("sp_pure", "fwd_phys"):
        for agg in ("top3_mean", "top20pct_mean", "lse_mean_t05", "max_blom"):
            for w in (0.10, 0.20, 0.35):
                bs_arms.append({
                    "name": f"POST_KEEP1__{src}__{agg}__w{w:.2f}",
                    "placement": "post_bdn",
                    "src_name": src,
                    "agg_mode": agg,
                    "weight": w,
                    "keep1": True,
                })

    for tag, plc, src, agg, w, k1 in [
        ("NULL_POST_FULL_sp_max", "post_bdn", "sp_pure", "max", 0.20, False),
        ("NULL_POST_FULL_sp_top20", "post_bdn", "sp_pure", "top20pct_mean", 0.20, False),
        ("NULL_POST_FULL_sp_lse05", "post_bdn", "sp_pure", "lse_mean_t05", 0.20, False),
        ("NULL_POST_FULL_fwd_top20", "post_bdn", "fwd_phys", "top20pct_mean", 0.20, False),
        ("NULL_POST_KEEP1_sp_top20", "post_bdn", "sp_pure", "top20pct_mean", 0.20, True),
    ]:
        for s_i in range(5):
            bs_arms.append({
                "name": f"{tag}__s{s_i}",
                "placement": plc,
                "src_name": src,
                "agg_mode": agg,
                "weight": w,
                "keep1": k1,
                "null_seed": 20261200 + s_i,
            })

    print(f"[{time.monotonic() - t0:.1f}s] Dispatching {len(bs_arms)} boardsim_ac arms across {N_WORKERS} workers...", flush=True)
    bs_res: dict[str, Any] = {}
    done_cnt = 0
    with mp.get_context("fork").Pool(processes=N_WORKERS) as pool:
        for arm_name, res_a, sec_a in pool.imap_unordered(_worker_bs_eval, bs_arms):
            bs_res[arm_name] = res_a
            done_cnt += 1
            if done_cnt % 25 == 0 or done_cnt == len(bs_arms):
                print(f"[{time.monotonic() - t0:.1f}s] boardsim_ac progress: {done_cnt}/{len(bs_arms)} arms", flush=True)

    base_bs = bs_res["BASE_0501"]
    m_base = base_bs["_mrr_flat"]
    strata = base_bs["_strata_flat"]
    clusters = base_bs["_clusters_flat"]

    base_m7 = _weighted_cluster_bootstrap(m_base, m_base, clusters, strata, m7_w)["mean_base"]
    if W18E_REF_BS_JSON.is_file():
        ref_bs = json.loads(W18E_REF_BS_JSON.read_text())
        ref_0501_m7 = float(ref_bs["vs_0500_lse_fiora_v2"]["m7_probes"]["mean_base"])
        bs_parity_diff = abs(base_m7 - ref_0501_m7)
        print(f"[Parity] boardsim_ac 0.501 m7_probes = {base_m7:.6f} vs ref {ref_0501_m7:.6f} (diff={bs_parity_diff:.3e})", flush=True)
        assert bs_parity_diff < 1e-12, f"boardsim_ac parity mismatch: {bs_parity_diff}"

    bs_arm_summary: dict[str, Any] = {}
    for arm in bs_arms:
        an = arm["name"]
        if an == "BASE_0501" or an.startswith("NULL_"):
            continue
        r = bs_res[an]
        assert r["_max_stdr_err"] < 1e-9, f"stdR violation on {an}: {r['_max_stdr_err']}"
        m_c = r["_mrr_flat"]
        m7_c = _weighted_cluster_bootstrap(m_c, m_base, clusters, strata, m7_w)
        by_st = {}
        for idx_s, st in enumerate(BAC.STRATA):
            ms_st = strata == st
            sub_c = [clusters[i] for i in np.flatnonzero(ms_st)]
            by_st[st] = BAC.molecule_cluster_paired_bootstrap(m_c[ms_st], m_base[ms_st], sub_c, n_boot=2000, seed=BAC.BASE_SEED + 100 + idx_s)
        bs_arm_summary[an] = {
            "m7_probes": m7_c,
            "by_stratum": by_st,
            "top1": _top1_metrics(m_c, m_base, strata),
            "max_stdr_err": r["_max_stdr_err"],
        }

    print("\n=== PART 2: TOP boardsim_ac dev_2_3 ARMS (m7_probes vs exact 0.501) ===", flush=True)
    for prefix in ("POST_FULL__", "PRE_FULL__", "POST_KEEP1__"):
        sub_k = sorted(
            [k for k in bs_arm_summary if k.startswith(prefix)],
            key=lambda k: bs_arm_summary[k]["m7_probes"]["delta"],
            reverse=True,
        )
        print(f"\n--- Top 8 {prefix} ---", flush=True)
        for k in sub_k[:8]:
            m7 = bs_arm_summary[k]["m7_probes"]
            st = bs_arm_summary[k]["by_stratum"]
            t1 = bs_arm_summary[k]["top1"]["all"]
            print(
                f"  {k:46s} | m7={m7['delta']:+.5f} [{m7['ci_lo']:+.5f},{m7['ci_hi']:+.5f}] pos={m7['ci_positive']} | "
                f"C1={st['Class1_twins']['delta']:+.4f} C2A={st['Class2A_coconut']['delta']:+.4f} "
                f"C2B={st['Class2B_unannot']['delta']:+.4f} C3A={st['Class3A_1hop']['delta']:+.4f} C3B={st['Class3B_cluster']['delta']:+.4f} "
                f"| H1={t1['H_top1']:.4f}",
                flush=True,
            )

    bs_oof_groups = {
        "POST_FULL_all": [k for k in bs_arm_summary if k.startswith("POST_FULL__")],
        "POST_FULL_count_inv": [k for k in bs_arm_summary if k.startswith("POST_FULL__") and any(f"__{a}__" in k for a in inv_aggs)],
        "PRE_FULL_all": [k for k in bs_arm_summary if k.startswith("PRE_FULL__")],
        "POST_KEEP1_all": [k for k in bs_arm_summary if k.startswith("POST_KEEP1__")],
        "ALL_FULL": [k for k in bs_arm_summary if k.startswith(("POST_FULL__", "PRE_FULL__"))],
        "ALL_COUNT_INV": [k for k in bs_arm_summary if any(f"__{a}__" in k for a in inv_aggs)],
    }
    bs_oof_out: dict[str, Any] = {}
    print("\n=== boardsim_ac dev_2_3 STRICT 5-FOLD CLUSTER-DISJOINT NESTED OOF (m7_probes) ===", flush=True)
    for gname, gkeys in bs_oof_groups.items():
        cand_map = {k: bs_res[k] for k in gkeys}
        ores = _run_boardsim_nested_oof(base_bs, cand_map, m7_weights=m7_w, def_weights=def_w, c2a_floor=-0.0010)
        bs_oof_out[gname] = ores
        m7 = ores["m7_probes"]
        st = ores["by_stratum"]
        t1 = ores["top1"]["all"]
        print(
            f"  {gname:22s} | cons={ores['consensus']} ({ores['consensus_count']}/5) | "
            f"m7={m7['delta']:+.5f} [{m7['ci_lo']:+.5f},{m7['ci_hi']:+.5f}] pos={m7['ci_positive']} | "
            f"C1={st['Class1_twins']['delta']:+.4f} C2A={st['Class2A_coconut']['delta']:+.4f} "
            f"C2B={st['Class2B_unannot']['delta']:+.4f} C3A={st['Class3A_1hop']['delta']:+.4f} C3B={st['Class3B_cluster']['delta']:+.4f} | H1={t1['H_top1']:.4f}",
            flush=True,
        )

    bs_null_out: dict[str, Any] = {}
    print("\n=== boardsim_ac dev_2_3 5-SEED SHUFFLED-SPECTRUM NULL CONTROLS ===", flush=True)
    for tag in ("NULL_POST_FULL_sp_max", "NULL_POST_FULL_sp_top20", "NULL_POST_FULL_sp_lse05", "NULL_POST_FULL_fwd_top20", "NULL_POST_KEEP1_sp_top20"):
        vals = []
        c2b_vals = []
        for s_i in range(5):
            r = bs_res[f"{tag}__s{s_i}"]
            m_c = r["_mrr_flat"]
            m7_c = _weighted_cluster_bootstrap(m_c, m_base, clusters, strata, m7_w)
            vals.append(m7_c["delta"])
            ms_2b = strata == "Class2B_unannot"
            c2b_vals.append(float(np.mean(m_c[ms_2b] - m_base[ms_2b])))
        bs_null_out[tag] = {
            "m7_mean": float(np.mean(vals)),
            "m7_sd": float(np.std(vals)),
            "c2b_mean": float(np.mean(c2b_vals)),
            "pass_le_0002": bool(float(np.mean(vals)) <= 0.0002),
            "seeds": vals,
        }
        print(
            f"  {tag:28s} | null m7={np.mean(vals):+.5f} (sd={np.std(vals):.5f}) "
            f"| null C2B={np.mean(c2b_vals):+.5f} | pass={float(np.mean(vals)) <= 0.0002}",
            flush=True,
        )

    report = {
        "anchor": "0.501 (w18_0500_lse_fiora_v2)",
        "base_boardsim_m7_probes": float(base_m7),
        "max_stdr_err": float(max_stdr_all),
        "dev04_cube": {
            "grid": dev04_grid_summary,
            "nested_oof": dev04_oof_out,
            "null_controls_5seed": dev04_null_out,
        },
        "boardsim_ac_dev_2_3": {
            "arms": bs_arm_summary,
            "nested_oof": bs_oof_out,
            "null_controls_5seed": bs_null_out,
        },
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    out_p = OUT_DIR / "armB_specfc_report.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved {out_p} in {report['elapsed_s']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
