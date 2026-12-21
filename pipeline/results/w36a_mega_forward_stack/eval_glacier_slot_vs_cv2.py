#!/usr/bin/env python3
"""Wave 36A (`0.0 CU`): Head-to-Head `glacier_slot` vs outer `combiner_v2` Multi-Forward Evaluation.

Directly tests the critical Kaggle Day-3 live forensic hypothesis (`59833178 = 0.501` vs `59778188 = 0.508`,
`59833652 = 0.499` retiring `sufmax2`):
  - `FIORA v2` (`0.500 -> 0.501` LIVE WIN!) blended INSIDE the `glacier` forward-physics slot (`37.41%`
    weight), preserving **100.00%** of `FLARE v1 + FLARE v2` (`42.43%`, stereo-sensitive `-0.215 z` decoy
    suppression on Enveda) and `ens4` (`20.15%`)!
  - Blending `FIORA-G3` at `w=0.18` OUTSIDE `combiner_v2` shrank `FLARE v1 + FLARE v2 + ens4` by `-18%`
    (`62.6% -> 51.3%`) and caused `Class 3A = -0.00253 [CI < 0]` on `boardsim_ac`.

This script compares **Forward-Slot-Only (`glacier_slot`)** blending vs **outer `combiner_v2`** blending
across:
  1. Exact `Enveda 168` decoy stereo-suppression audit (`mean_z(stereo_decoys) - mean_z(nonstereo_decoys)`),
  2. Pure-spectral (`no prior`, `no lib`, `no formula`, raw `cv2_new`) MRR@25 (`10k` bootstrap),
  3. Full `dev04_cube` (`Enveda 168`, `TIMS Bench 17` incl. `ev-70f7877841ae4d90`, `Public NP 844`, `GNPS 2,341`,
     `pubchem_only`, `dev04_all`, `noref`/`twins`/`nolib`, strict nested 5-fold OOF) + official `judge.py`,
  4. Fast, exact coupled `boardsim_ac dev_2_3` (`in-DB` + stacked `w30a U3_B2_bio + C1 + KEEP1 r2r3_t30_k25`
     ONLY — `sufmax2` retired!), reporting ALL 5 strata (`Class1`, `Class2A`, `Class2B`, `Class3A`, `Class3B`)
     with exact 95% CIs vs `base_0501` and vs `cv2_w29a_s15_nn_018` (`59833178`)!

Auto-detects `w31a RingExo-416 S1.5` (or `ep16`), `w35a SubDAG-512` (when ready), and `w31a/w35a mass_vnp`
parquets (Part 2 `C1` OOF refit). ZERO CASMI reads, ZERO `sealed_1_3` reads, ZERO production edits.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.results.w15_ma1a_lite.w13c1_blend_hook import read_board_manifest  # noqa: E402
from pipeline.fiora_timstof.prod_scorer import blend_fiora_into_glacier_slot  # noqa: E402
from pipeline.isomer_rank import batch_delta_net as BDN  # noqa: E402
from pipeline.isomer_rank import combiner as rank_combiner  # noqa: E402
from pipeline.isomer_rank import local_isomer_reranker as LIR  # noqa: E402
from pipeline.isomer_rank import score as rank_score  # noqa: E402
from pipeline.isomer_rank import scorers as rank_scorers  # noqa: E402
from pipeline.isomer_rank import spectral_combiner_v2 as scv2  # noqa: E402
from pipeline.orth_anacross import prod_scorer as PS  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.results.w15_ma1a_combiner_v2.eval_ma1a_combiner_v2 import _zscore_per_mol  # noqa: E402
from pipeline.results.w18_c2a_full16_w13c1.eval_up16_pooling import (  # noqa: E402
    PoolPolicy,
    pool_per_scan_scores,
    reconstruct_anacross_per_scan,
)
from pipeline.subformula_ranker import scorer as SR_SCORER  # noqa: E402
from pipeline.results.w19a_mass_vnp import placement_utils as PU  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import phase2_eval_coupled_boardsim as W20C_E  # noqa: E402
from pipeline.results.w22b_lib_promotion_guard.eval_boardsim_oof import make_c1_sensitivity_presets  # noqa: E402
from pipeline.results.w26b_c3_2step_mitm_reach import phase2_eval_w27a_coupling as W27C  # noqa: E402
from pipeline.results.w29a_fiora_g3_graphormer import eval_w29a_mass_vnp_s15 as MV_S15  # noqa: E402
from pipeline.results.w29a_fiora_g3_graphormer import eval_w29a_s15_ship_gate as SG  # noqa: E402
from pipeline.results.w29a_fiora_g3_graphormer import eval_w29a_stage1 as S1  # noqa: E402
from pipeline.results.w36a_mega_forward_stack import eval_mega_forward_stack as MFS  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = RES_DIR / "eval_glacier_slot_vs_cv2_report.json"
DEV_FOLDS = (0, 1, 2, 3, 4)


def _mrr_at_k(keys: Sequence[str], truth_set: set[str], k: int = 25) -> float:
    return next((1.0 / float(rk) for rk, kk in enumerate(keys[:k], 1) if kk in truth_set), 0.0)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _zscore_1d(arr: np.ndarray) -> np.ndarray:
    fin = np.isfinite(arr)
    if int(fin.sum()) < 2:
        return np.zeros(len(arr), dtype=np.float64)
    mu = float(np.mean(arr[fin]))
    sd = float(np.std(arr[fin]))
    if not np.isfinite(sd) or sd <= 1e-12:
        return np.zeros(len(arr), dtype=np.float64)
    out = np.zeros(len(arr), dtype=np.float64)
    out[fin] = (arr[fin] - mu) / sd
    return out


def _build_glacier_slot_blender(ctx: Mapping[str, Any]):
    """Construct exact production-parity `glacier_slot` forward-physics blender.

    Blends extra forward simulators STRICTLY INSIDE `ch_vals['glacier']` (preserving exact per-molecule
    `(mean, std)` of `g2_fiora`, keeping `FLARE v1 (18.17%)`, `FLARE v2 (24.26%)`, and `ranker/ens4 (20.15%)`
    at **100.00%** of their original weight!), runs `scv2.apply_combiner(...)`, then passes `cv2_new`
    through the EXACT production `W13-C1` + `F7-AnaCross` chain!
    """
    mols = ctx["mols"]
    sl_full = ctx["sl_full"]
    s_mol = np.asarray(ctx["s_mol"], dtype=np.int64)
    n_mol = int(ctx["n_mol"])
    n_cands = len(sl_full)
    cv2_0 = np.asarray(ctx["cv2_0501"], dtype=np.float64)

    sl_df = pd.read_parquet(PU.UP16_PACK_DIR / "up16_shortlist.parquet")
    scans_df = pd.read_parquet(PU.UP16_PACK_DIR / "up16_scans_meta.parquet").sort_values("scan_global_id").reset_index(drop=True)
    ps_e4 = pd.read_parquet(PU.UP16_SCORED_DIR / "per_scan_ens4.parquet")
    ps_fl = pd.read_parquet(PU.UP16_SCORED_DIR / "per_scan_flare.parquet")
    ps_g2 = pd.read_parquet(PU.UP16_SCORED_DIR / "per_scan_glacier_v2.parquet")
    ps_w13 = pd.read_parquet(PU.UP16_SCORED_DIR / "per_scan_w13c1.parquet")
    pidx = pd.read_parquet(PU.UP16_SCORED_DIR / "pair_index.parquet")
    ana_arr, _ = reconstruct_anacross_per_scan(PU.UP16_PACK_DIR, PU.UP16_SCORED_DIR, pidx)
    ana_arr = ana_arr.astype(np.float64)

    sl_by_mol = {int(mi): g["cand_row_idx"].to_numpy(np.int32) for mi, g in sl_df.sort_values(["mol_idx", "cand_row_idx"]).groupby("mol_idx", sort=True)}
    sc_by_mol = {int(mi): g["scan_global_id"].to_numpy(np.int32) for mi, g in scans_df.sort_values(["mol_idx", "scan_idx"]).groupby("mol_idx", sort=True)}
    mol_slices, cur = [], 0
    for mi in sorted(set(sl_by_mol) & set(sc_by_mol)):
        c_rows, sgids = sl_by_mol[mi], sc_by_mol[mi]
        mol_slices.append((mi, cur, len(c_rows), c_rows, sgids))
        cur += len(sgids) * len(c_rows)

    POL = {
        "unif": PoolPolicy("unif", adduct_tier="uniform"),
        "fe": PoolPolicy("fe", adduct_tier="formate_equal"),
        "l10": PoolPolicy("l10", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.10),
        "l15": PoolPolicy("l15", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.15),
        "l100": PoolPolicy("l100", adduct_tier="formate_equal", agg_mode="lse", lse_tau=1.00),
    }
    rk_v = rank_scorers.combine_checkpoint_cosines(
        [pool_per_scan_scores(ps_e4[k].to_numpy(np.float64), scans_df, mol_slices, n_cands, POL["l10"]) for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")],
        s_mol, mode="zscore_mean",
    )
    g2_v = pool_per_scan_scores(ps_g2["g2_hybrid"].to_numpy(np.float64), scans_df, mol_slices, n_cands, POL["unif"])
    f1_v = pool_per_scan_scores(ps_fl["flare_v1"].to_numpy(np.float64), scans_df, mol_slices, n_cands, POL["l15"])
    f2_v = pool_per_scan_scores(ps_fl["flare_v2"].to_numpy(np.float64), scans_df, mol_slices, n_cands, POL["l10"])
    wh2 = pool_per_scan_scores(ps_w13["w13_h2"].to_numpy(np.float64), scans_df, mol_slices, n_cands, POL["fe"])
    wh1 = pool_per_scan_scores(ps_w13["w13_h1"].to_numpy(np.float64), scans_df, mol_slices, n_cands, POL["fe"])
    ana_v = pool_per_scan_scores(ana_arr, scans_df, mol_slices, n_cands, POL["l100"])
    ic_sl = sl_full["iceberg_hybrid"].to_numpy(dtype=np.float64)

    fiora_df = pq.read_table(PU.FIORA_SCORES_PQ, columns=["dataset", "molecule_id", "key", "orig_row", "fiora_u16_hybrid"]).to_pandas()
    fiora_u16 = sl_full[["dataset", "molecule_id", "key", "orig_row"]].merge(
        fiora_df, on=["dataset", "molecule_id", "key", "orig_row"], how="left", validate="one_to_one"
    )["fiora_u16_hybrid"].to_numpy(np.float64)

    cv2_ship, _ = scv2.load_config(ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json")
    w_ship = rank_combiner.resolve(J.ENS4_WEIGHT_SET)
    b_w, c_w = float(w_ship["b"]), float(w_ship["c"])
    f_w, l_w, an_w = float(w_ship["f"]), max(0.0, float(w_ship["l"])), float(w_ship["an"])
    fla_sl = (
        f_w * np.nan_to_num(sl_full["raw_frag_v2"].to_numpy(np.float64), nan=0.0)
        + l_w * np.nan_to_num(sl_full["raw_loss_v2"].to_numpy(np.float64), nan=0.0)
        + an_w * np.nan_to_num(sl_full["raw_ana"].to_numpy(np.float64), nan=0.0)
    )
    zh2 = _zscore_per_mol(wh2, s_mol, n_mol)
    zh1 = _zscore_per_mol(wh1, s_mol, n_mol)
    ana_cov = np.isfinite(ana_v)
    ana_pot = np.where(ana_cov, ana_v, 0.0)
    regimes = mols["regime"].astype(str).tolist()
    idx_all = np.arange(n_cands, dtype=np.int64)

    g2_fiora, _ = blend_fiora_into_glacier_slot(g2_v, fiora_u16, s_mol, idx_all, n_mol, 0.14, fill_na_k=True)
    base_anchor = b_w * np.nan_to_num(rk_v, nan=0.0) + np.where(np.isfinite(g2_fiora), c_w * g2_fiora, 0.0)
    cv2_chk, _ = scv2.apply_combiner(
        cv2_ship, s_mol, idx_all, n_mol,
        {"ranker": rk_v, "glacier": g2_fiora, "flare_v1": f1_v, "flare_v2": f2_v, "iceberg": ic_sl},
        base_anchor, regimes,
    )
    max_diff = float(np.max(np.abs(cv2_chk - cv2_0)))
    assert max_diff < 1e-12, f"glacier_slot base_0501 parity mismatch: {max_diff}"
    sp_w13_0, _ = SR_SCORER.apply_variance_locked_blend(cv2_chk, zh2, zh1, s_mol, n_mol, weight=0.015, h1_frac=0.25)
    sp_tot_0, _ = PS.blend(sp_w13_0 + fla_sl, ana_pot, s_mol, 0.25, mode="raw", covered=ana_cov)
    sp_ref_0, _, _ = ctx["build_opt_a_sp"](cv2_0, 0.0, np.ones(n_mol, dtype=bool))
    max_sp_diff = float(np.max(np.abs((sp_tot_0 - fla_sl) - sp_ref_0)))
    assert max_sp_diff < 1e-12, f"glacier_slot sp_base parity mismatch: {max_sp_diff}"
    _log(f"  [GLACIER_SLOT PARITY] base_0501 exact match: cv2_diff={max_diff:.2e} sp_diff={max_sp_diff:.2e} (FLARE v1+v2=42.43%, ens4=20.15%, glacier=37.41%)")

    order = np.argsort(s_mol, kind="mergesort")
    ms = s_mol[order]
    starts = np.searchsorted(ms, np.arange(n_mol))
    ends = np.r_[starts[1:], len(ms)]

    def blend_gslot(
        channel_specs: Sequence[tuple[np.ndarray, np.ndarray]],
        *,
        strict_cv2_std_lock: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Blend `(score_arr[n_sl], weight_per_mol[n_mol])` strictly INSIDE the `glacier` slot."""
        g2_new = g2_fiora.copy()
        active_mask = np.zeros(n_mol, dtype=bool)
        n_blended = 0
        n_backfilled = 0
        max_gslot_std_ratio_err = 0.0

        for mi in range(n_mol):
            active = []
            w_sum = 0.0
            for arr, w_vec in channel_specs:
                wi = float(w_vec[mi])
                if wi < 0.0:
                    raise ValueError(f"Negative weight {wi} forbidden!")
                if wi > 0.0:
                    active.append((arr, wi))
                    w_sum += wi
            if not active or w_sum <= 0.0:
                continue
            if w_sum > 1.0 + 1e-9:
                raise ValueError(f"Sum of glacier_slot weights {w_sum} > 1.0 on mol {mi}")
            a, b = int(starts[mi]), int(ends[mi])
            if b - a < 2:
                continue
            rows = order[a:b]

            valid_ch = []
            w_valid = 0.0
            for arr, wi in active:
                av = arr[rows]
                af = np.isfinite(av)
                if int(af.sum()) < 2:
                    continue
                if float(np.nanstd(av)) <= 1e-12:
                    continue
                a_fill = np.where(af, av, float(np.nanmin(av[af])))
                valid_ch.append((_zscore_1d(a_fill), wi, av, af))
                w_valid += wi
            if not valid_ch or w_valid <= 0.0:
                continue

            bv = g2_fiora[rows]
            bf = np.isfinite(bv)
            has_b = (int(bf.sum()) >= 2) and (float(np.nanstd(bv)) > 1e-12)
            if has_b:
                mu_b = float(np.nanmean(bv))
                sd_b = float(np.nanstd(bv))
                b_fill = np.where(bf, bv, float(np.nanmin(bv[bf])))
                zb = _zscore_1d(b_fill)
                comb = max(0.0, 1.0 - w_valid) * zb
                for za, wi, _, _ in valid_ch:
                    comb = comb + wi * za
                sd_c = float(np.std(comb))
                if sd_c <= 1e-12:
                    continue
                nv = mu_b + (comb - float(np.mean(comb))) * (sd_b / sd_c)
                g2_new[rows] = nv
                active_mask[mi] = True
                n_blended += 1
                max_gslot_std_ratio_err = max(max_gslot_std_ratio_err, abs((float(np.std(nv)) / sd_b) - 1.0))
            else:
                # Edge case: both GLACIER v2 & FIORA v2 absent on this molecule -> backfill on first valid scale
                ref_av = valid_ch[0][2]
                mu_r = float(np.nanmean(ref_av))
                sd_r = float(np.nanstd(ref_av))
                comb = np.zeros(len(rows), dtype=np.float64)
                for za, wi, _, _ in valid_ch:
                    comb = comb + (wi / w_valid) * za
                sd_c = float(np.std(comb))
                if sd_c <= 1e-12:
                    continue
                g2_new[rows] = mu_r + (comb - float(np.mean(comb))) * (sd_r / sd_c)
                active_mask[mi] = True
                n_backfilled += 1

        assert max_gslot_std_ratio_err < 1e-10, f"glacier_slot variance lock broken: {max_gslot_std_ratio_err}"

        cv2_new, _ = scv2.apply_combiner(
            cv2_ship, s_mol, idx_all, n_mol,
            {"ranker": rk_v, "glacier": g2_new, "flare_v1": f1_v, "flare_v2": f2_v, "iceberg": ic_sl},
            base_anchor, regimes,
        )
        # Measure per-molecule `cv2_new / cv2_0` std ratio across blended molecules
        std_ratios: list[float] = []
        for mi in np.flatnonzero(active_mask):
            a, b = int(starts[mi]), int(ends[mi])
            if b - a < 2:
                continue
            rows = order[a:b]
            sd0 = float(np.std(cv2_0[rows]))
            sd1 = float(np.std(cv2_new[rows]))
            if sd0 > 1e-12 and sd1 > 1e-12:
                std_ratios.append(sd1 / sd0)
                if strict_cv2_std_lock:
                    mu0 = float(np.mean(cv2_0[rows]))
                    mu1 = float(np.mean(cv2_new[rows]))
                    cv2_new[rows] = mu0 + (cv2_new[rows] - mu1) * (sd0 / sd1)

        # Preserve untouched molecules bit-exact to `cv2_0`
        untouched = ~active_mask[s_mol]
        cv2_new[untouched] = cv2_0[untouched]

        sp_w13, _ = SR_SCORER.apply_variance_locked_blend(cv2_new, zh2, zh1, s_mol, n_mol, weight=0.015, h1_frac=0.25)
        sp_tot, _ = PS.blend(sp_w13 + fla_sl, ana_pot, s_mol, 0.25, mode="raw", covered=ana_cov)
        new_sp = sp_tot - fla_sl

        mean_cv2_sr = float(np.mean(std_ratios)) if std_ratios else 1.0
        min_cv2_sr = float(np.min(std_ratios)) if std_ratios else 1.0
        max_cv2_sr = float(np.max(std_ratios)) if std_ratios else 1.0
        return new_sp, cv2_new, {
            "target": "glacier_slot",
            "strict_cv2_std_lock": bool(strict_cv2_std_lock),
            "n_blended": n_blended,
            "n_backfilled": n_backfilled,
            "max_abs_gslot_std_ratio_err": round(max_gslot_std_ratio_err, 16),
            "raw_cv2_std_ratio_mean": round(mean_cv2_sr, 6),
            "raw_cv2_std_ratio_min": round(min_cv2_sr, 6),
            "raw_cv2_std_ratio_max": round(max_cv2_sr, 6),
            "flare_v1v2_weight_preserved_pct": 100.0,
            "ens4_weight_preserved_pct": 100.0,
            "prior_shrinkage_pct": 0.0,
        }

    return blend_gslot, g2_fiora


def _compute_enveda_stereo_suppression(
    sl_full: pd.DataFrame,
    scores: np.ndarray,
    enveda_mask: np.ndarray,
) -> dict[str, Any]:
    """Measure Enveda decoy stereo suppression: `mean_mol(mean_z(stereo_decoys) - mean_z(nonstereo_decoys))`.

    On `dev04_cube`, Enveda answers have 0.0% stereo markers while ~36% of decoys carry `@`/`/`/`\\`.
    `FLARE v1+v2` induces ~`-0.215 z` decoy stereo suppression; shrinking `FLARE` outside `combiner_v2`
    dilutes this signal, whereas blending inside `glacier_slot` preserves 100% of `FLARE v1+v2`!
    """
    s_mol = sl_full["mol_idx"].to_numpy(dtype=np.int64)
    is_ans = sl_full["is_answer"].to_numpy(dtype=bool)
    smis = sl_full["smiles"].astype(str).tolist()
    has_stereo = np.array([("@" in s or "/" in s or "\\" in s) for s in smis], dtype=bool)

    env_mols = set(np.flatnonzero(enveda_mask).tolist())
    order = np.argsort(s_mol, kind="mergesort")
    ms = s_mol[order]
    n_mol = int(len(enveda_mask))
    starts = np.searchsorted(ms, np.arange(n_mol))
    ends = np.r_[starts[1:], len(ms)]

    diffs: list[float] = []
    ans_zs: list[float] = []
    for mi in sorted(env_mols):
        a, b = int(starts[mi]), int(ends[mi])
        if b - a < 3:
            continue
        rows = order[a:b]
        sv = scores[rows]
        if not np.isfinite(sv).all():
            continue
        zv = _zscore_1d(sv)
        dec = ~is_ans[rows]
        st_dec = dec & has_stereo[rows]
        ns_dec = dec & (~has_stereo[rows])
        if int(st_dec.sum()) >= 1 and int(ns_dec.sum()) >= 1:
            diffs.append(float(zv[st_dec].mean() - zv[ns_dec].mean()))
        if is_ans[rows].any():
            ans_zs.append(float(zv[is_ans[rows]].max()))
    return {
        "n_enveda_mols_with_mixed_decoys": len(diffs),
        "decoy_stereo_minus_nonstereo_z": round(float(np.mean(diffs)), 5) if diffs else 0.0,
        "answer_mean_z": round(float(np.mean(ans_zs)), 5) if ans_zs else 0.0,
    }


def _compute_pure_spectral_mrr(
    sl_full: pd.DataFrame,
    cv2_arr: np.ndarray,
    cv2_base_rr: np.ndarray | None,
    slices: Mapping[str, np.ndarray],
    n_mol: int,
    n_boot: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Pure-spectral (`no prior`, `no lib`, `no formula`) MRR@25 on raw `cv2_arr`."""
    rr, _ = S1.compute_standalone_mrr(sl_full, cv2_arr, n_mol)
    summary: dict[str, Any] = {}
    for sn in ("enveda_168", "timsbench_17", "public_np", "gnps_timstof", "dev04_all"):
        if sn not in slices:
            continue
        if cv2_base_rr is None:
            summary[sn] = {"mrr25": round(float(rr[slices[sn]].mean()), 5)}
        else:
            summary[sn] = SG._paired_ci_10k(rr, cv2_base_rr, slices[sn], n_boot=n_boot)
    return rr, summary


def _run_fast_boardsim_eval(
    ctx: Mapping[str, Any],
    arm_sps: Mapping[str, tuple[np.ndarray, np.ndarray]],
    *,
    n_boot: int = 10_000,
    ref_names: Sequence[str] = ("cv2_w29a_s15_nn_018", "cv2_w33a_ens50_s2a_nn_018", "cv2_split_s2a_018__rx_nl_018"),
) -> dict[str, Any]:
    """Fast (~20s/arm!), bit-exact (`<1e-12` parity vs `BAC.evaluate_profile_across_boards`) coupled
    `boardsim_ac dev_2_3` evaluation for In-DB + Stacked `w30a U3_B2_bio + C1 + KEEP1 r2r3_t30_k25` ONLY!
    (`sufmax2` retired per live Kaggle `59833652 = 0.499` vs `59833178 = 0.501`!)
    """
    m7_data = json.loads(SG.M7_PROBES_JSON.read_text(encoding="utf-8"))
    m7_weights = m7_data["weights"]
    presets = make_c1_sensitivity_presets(m7_weights)
    weight_presets = {**BAC.BOARD_WEIGHT_PRESETS, "m7_probes": m7_weights, "m6_sub1_calibrated": presets["m6_sub1_calibrated"]}

    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest_bs = BAD.filter_manifest_by_split(read_board_manifest(), split="dev_2_3", sealed_confirm_locked=False)
    boards = BAC.sample_virtual_boards(manifest_bs, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
    bctx = BAC.BoardSimContext(
        manifest_bs, cube_dir=INPUTS / "dev04_cube", cache_dir=BAC.DEFAULT_CACHE_DIR,
        load_reach=True, load_bdn=True, log=lambda *_: None,
    )
    sl_full = ctx["sl_full"]
    prim_pairs = set(bctx.mol_cands.keys())
    sl_prim_idx = np.flatnonzero([((str(d), str(m)) in prim_pairs) for d, m in zip(sl_full["dataset"], sl_full["molecule_id"])])
    sl_prim = sl_full.iloc[sl_prim_idx][["dataset", "molecule_id", "key"]].reset_index(drop=True)

    def _build_lut(arr: np.ndarray) -> dict[tuple[str, str], dict[str, float]]:
        lk: dict[tuple[str, str], dict[str, float]] = {}
        tmp_df = sl_prim.assign(v=arr[sl_prim_idx])
        for (ds, mid), grp in tmp_df.groupby(["dataset", "molecule_id"], sort=False):
            lk[(str(ds), str(mid))] = dict(zip(grp["key"].astype(str), grp["v"].to_numpy(np.float64)))
        return lk

    spec_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    spec_now13 = replace(spec_0492, subformula_ranker_weight=0.0)
    bdn_pairs: dict[str, Any] = {}
    orig_prep = BAC._prepare_molecule_stage1_stage2
    base_prep_cache: dict[tuple[str, str, str], tuple[pd.DataFrame, set[str]]] = {}

    def _cached_raw_prep(c_ctx, ds, mid, stratum, sp_spec, **kw):
        k = (str(ds), str(mid), str(stratum))
        hit = base_prep_cache.get(k)
        if hit is not None:
            return hit
        val = orig_prep(c_ctx, ds, mid, stratum, spec_now13, tau_cluster=kw.get("tau_cluster"), same_murcko_dmw_da=kw.get("same_murcko_dmw_da"))
        base_prep_cache[k] = val
        return val

    _log("  Warming boardsim_ac base_prep_cache + bdn_pairs once...")
    t_w = time.monotonic()
    BAC._prepare_molecule_stage1_stage2 = _cached_raw_prep
    try:
        BAC.evaluate_profile_across_boards(bctx, boards, replace(spec_now13, name="_warmup"), precomputed_bdn_pairs=bdn_pairs)
    finally:
        BAC._prepare_molecule_stage1_stage2 = orig_prep
        bctx._prob_cache.clear()
    _log(f"  Warmup done in {time.monotonic() - t_w:.1f}s ({len(base_prep_cache)} mol-stratum pairs cached)")

    # Load `w30a U3_B2_bio + C1` lookup tables once
    w30a_man = json.loads(MV_S15.W30A_MANIFEST.read_text(encoding="utf-8"))
    queries_df = pd.read_parquet(MV_S15._resolve_manifest_path(w30a_man, "queries_dev23")).sort_values(
        ["dataset", "molecule_id"], kind="mergesort"
    ).reset_index(drop=True)
    uniq_folds = sorted(queries_df["fold"].astype(str).unique().tolist())
    b2_top25 = pd.read_parquet(MV_S15._resolve_manifest_path(w30a_man, "w30a_top25_b2"))
    b2_neural_raw = pd.read_parquet(MV_S15.W30A_BUILD / "top25_U3_B2_bio_neural_scores_dev23.parquet")
    db_anc = PU.build_db_neural_anchors()
    b2_neural = W20C_E._attach_db_aligned_score(b2_neural_raw, db_anc["anchors"], db_anc["cv2_cfg"])
    sub_b2 = W27C.build_c1_feature_tables(b2_top25, b2_neural, anacross_3a_col="anacross_3a", anacross_3b_col="anacross_3b")
    fit_b2 = W27C.fit_c1_oof_weights(sub_b2, uniq_folds)
    luts_b2 = W27C.build_c1_luts(sub_b2, uniq_folds, weights_by_fold=fit_b2["outer_weights"])
    db_ch = W27C.build_db_g2_fiora_luts()
    db_ch["fg3_ent"] = {}

    bs_ref_cache = json.loads(MV_S15._resolve_manifest_path(w30a_man, "boardsim_0501_w22b_cache").read_text(encoding="utf-8"))
    obs_ref = bs_ref_cache["obs"]
    arm_ref_0501 = bs_ref_cache["arms"]["base_0501"]
    base_0501_mrr = np.array([float(r["base_mrr"]) for r in arm_ref_0501], dtype=np.float64)
    base_0501_r1 = np.array([bool(r["top25_keys"] and r["top25_keys"][0] in set(o["truth_keys"])) for o, r in zip(obs_ref, arm_ref_0501)], dtype=bool)
    prm_r2r3 = {"placer": "r2r3_t30", "allow_r1": False, "k2": 2, "tau2": 3.0, "k3": 1, "tau3": 3.0, "mg2": 0.0, "mfi": 0.0, "mfg3": 0.0}

    spec_v1 = bctx.get_specialist(spec_now13.deep_reach_specialist_dir)
    spec_sh = bctx.get_specialist(spec_now13.deep_reach_shift_specialist_dir)
    policy = spec_now13.build_admission_policy()

    def _eval_arm_fast_with_capture(aname: str, sp_a: np.ndarray) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        t_a = time.monotonic()
        sp_lut = _build_lut(sp_a)
        arm_cache: dict[tuple[str, str, str], tuple[pd.DataFrame, set[str]]] = {}

        def _prep_a(c_ctx, ds, mid, stratum, sp_spec, **kw):
            k = (str(ds), str(mid), str(stratum))
            hit = arm_cache.get(k)
            if hit is not None:
                return hit
            df0, excl = base_prep_cache[k]
            mm = sp_lut.get((str(ds), str(mid)))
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
        BAC._prepare_molecule_stage1_stage2 = _prep_a
        try:
            res_official = BAC.evaluate_profile_across_boards(
                bctx, boards, replace(spec_now13, name=aname), precomputed_bdn_pairs=bdn_pairs
            )
        finally:
            BAC._prepare_molecule_stage1_stage2 = orig_prep
            bctx._prob_cache.clear()

        if aname == "base_0501":
            _log(f"    [bs] {aname:38s} done in {time.monotonic() - t_a:.1f}s (using cached ref top25)")
            return res_official, arm_ref_0501

        # Fast cached top-25 capture reusing `arm_cache` + `bdn_pairs` (bit-exact vs `res_official`!)
        captured_rows: list[dict[str, Any]] = []
        cap_mrr: list[float] = []
        for b_idx, bdf in enumerate(boards):
            n_mol_b = len(bdf)
            mol_pairs = [(str(d), str(m)) for d, m in zip(bdf["dataset"], bdf["molecule_id"])]
            strata_arr = bdf["stratum"].astype(str).tolist()
            dfs, excls, lib_list, cut_list = [], [], [], []
            for (ds, mid), stratum in zip(mol_pairs, strata_arr):
                df_m, excl = arm_cache[(ds, mid, stratum)]
                dfs.append(df_m)
                excls.append(excl)
                is_twins = stratum == "Class1_twins"
                is_light = bctx.mol_info[(ds, mid)]["is_light_le348"]
                lib_m, cut_m = BAC._library_scores_and_cutoff(df_m, spec_now13, is_twins=is_twins, is_light_le348=is_light)
                lib_list.append(lib_m)
                cut_list.append(cut_m)

            lens = [len(d) for d in dfs]
            offsets = np.cumsum([0] + lens)
            mol_arr = np.repeat(np.arange(n_mol_b, dtype=np.int64), lens)
            tot_arr = np.concatenate([d["tot_base"].to_numpy(dtype=np.float64) for d in dfs if len(d)])
            frank_arr = np.concatenate([d["formula_rank"].to_numpy(dtype=np.int32) for d in dfs if len(d)])
            keys_arr = np.concatenate([d["key"].to_numpy(dtype=object) for d in dfs if len(d)])
            smiles_arr = np.concatenate([d["smiles"].to_numpy(dtype=object) for d in dfs if len(d)])
            fkeys_arr = np.concatenate([d["formula_key"].to_numpy(dtype=np.uint64) for d in dfs if len(d)])
            lib_arr = np.concatenate([x for x in lib_list if len(x)])
            cut_arr = np.concatenate([x for x in cut_list if len(x)])

            board_id = int(bdf["board_id"].iat[0]) if "board_id" in bdf.columns else b_idx
            tot_arr, _ = BDN.apply_batch_delta_network(
                mol_arr=mol_arr, n_mol=n_mol_b, mol_ids=[f"{d}:{m}" for d, m in mol_pairs],
                tot=tot_arr, frank=frank_arr, keys=keys_arr, smiles=smiles_arr,
                formula_key=fkeys_arr, spectra=[bctx.spectra_by_mol.get(mp, []) for mp in mol_pairs],
                lib_sim=lib_arr, lib_cut=cut_arr, batch_ids=None,
                config=BDN.RECOMMENDED_CONFIG, precomputed_batch_pairs={"__all__": bdn_pairs[f"board_{board_id}"]},
            )

            for i, ((ds, mid), stratum) in enumerate(zip(mol_pairs, strata_arr)):
                st, en = int(offsets[i]), int(offsets[i + 1])
                df_m = dfs[i]
                info = bctx.mol_info[(ds, mid)]
                tkeys_set = set(info["truth_keys"])
                if en <= st:
                    captured_rows.append({"top25_keys": [], "shortlist_keys": [], "lib_max": 0.0, "base_mrr": 0.0})
                    cap_mrr.append(0.0)
                    continue

                tot_m = tot_arr[st:en]
                frank_m = frank_arr[st:en]
                lib_m = lib_arr[st:en]
                cut_m = cut_arr[st:en]
                lib_max = float(np.nanmax(lib_m)) if np.isfinite(lib_m).any() else 0.0
                mol0 = np.zeros(en - st, dtype=np.int64)
                perm, prom = rank_score.order(mol0, np.nan_to_num(tot_m, nan=-1e9), frank_m, lib_m, cut_m)
                top_perm = perm[:BAC.CUT]

                sp_f_m = df_m["sp_plus_f"].to_numpy(dtype=np.float64)
                f_m = df_m["formula"].to_numpy(dtype=np.float64)
                fk_m = df_m["formula_key"].to_numpy(dtype=np.uint64)
                prior_m = df_m["prior"].to_numpy(dtype=np.float64)
                known_rows = []
                fk_to_f = {}
                for rnk, idx in enumerate(top_perm, start=1):
                    ii = int(idx)
                    fki = int(fk_m[ii])
                    if fki not in fk_to_f:
                        fk_to_f[fki] = (float(f_m[ii]), int(frank_m[ii]))
                    known_rows.append({
                        "molecule_id": mid, "key": str(df_m["key"].iat[ii]), "rank": rnk,
                        "score": float(tot_m[ii]), "sp_plus_f": float(sp_f_m[ii]),
                        "prior": float(prior_m[ii]), "formula_key": fki,
                        "formula_rank": int(frank_m[ii]), "promoted": bool(prom[ii]),
                        "is_generated": False, "source": "index",
                    })
                default_f = fk_to_f[int(fk_m[int(top_perm[0])])] if len(top_perm) else (0.0, 1)
                k_sp_vals = [float(r["sp_plus_f"]) for r in known_rows if math.isfinite(float(r["sp_plus_f"]))]
                k_f2_vals = [float(df_m["flare_v2"].iat[int(idx)]) for idx in top_perm if math.isfinite(float(df_m["flare_v2"].iat[int(idx)]))]
                k_g2_vals = [float(df_m["glacier_v2"].iat[int(idx)]) for idx in top_perm if math.isfinite(float(df_m["glacier_v2"].iat[int(idx)]))]
                known_ctx = {
                    "max_known_sp": max(k_sp_vals) if k_sp_vals else 0.0,
                    "top1_known_sp": float(known_rows[0]["sp_plus_f"]) if known_rows else 0.0,
                    "max_known_flare_v2": max(k_f2_vals) if k_f2_vals else 0.0,
                    "max_known_glacier_v2": max(k_g2_vals) if k_g2_vals else 0.0,
                    **LIR.known_rank_context(k_sp_vals),
                }
                mode_tag = "twins" if stratum == "Class1_twins" else "noref"
                is_c3 = stratum in BAC.CLASS3_STRATA
                cond_tag = "B" if is_c3 else "A"
                excl = excls[i]
                parent_excl = set(excl) | bctx.e180_keys
                del_ranks: set[int] = set()
                surv_smis: list[str] = []
                if stratum == "Class3B_cluster":
                    orig_df = bctx.mol_cands[(ds, mid)]
                    orig_b = orig_df[~orig_df["key"].astype(str).isin(tkeys_set)]
                    if not orig_b.empty:
                        o_idx = np.argsort(-np.nan_to_num(orig_b["tot_base"].to_numpy(dtype=np.float64), nan=-1e9), kind="mergesort")
                        o_keys = orig_b["key"].astype(str).to_numpy()[o_idx]
                        for rnk_1, ok in enumerate(o_keys[:15], start=1):
                            if ok in excl:
                                del_ranks.add(rnk_1)
                    surv_smis = [str(df_m["smiles"].iat[int(idx)]) for idx in top_perm[:10]]
                raw_novs = bctx.reach_novels.get((ds, f"{mode_tag}_{cond_tag}", mid), ())
                if raw_novs:
                    if stratum == "Class3B_cluster":
                        filt_novs = BAD.filter_generated_by_parent_exclusion(
                            raw_novs, parent_excl, strict_tier3b=True, deleted_seed_ranks=del_ranks,
                            surviving_top_seed_smiles=surv_smis, fp_cache=bctx._fp_cache,
                        )
                    else:
                        filt_novs = BAD.filter_generated_by_parent_exclusion(raw_novs, parent_excl)
                else:
                    filt_novs = []
                novels = []
                for g in filt_novs:
                    f_val, f_rnk = fk_to_f.get(int(g.get("formula_key", 0)), default_f)
                    gc = dict(g)
                    gc["formula"] = f_val
                    gc["formula_rank"] = f_rnk
                    gc["sp_plus_f"] = float(g["sp_neural"]) + f_val
                    novels.append(gc)
                if novels:
                    X1 = LIR.extract_pool_features(novels, known_ctx, schema=spec_v1.feature_schema)
                    pr = spec_v1.predict_proba(X1)
                    if spec_sh is not None:
                        Xsh = LIR.extract_pool_features(novels, known_ctx, schema=spec_sh.feature_schema)
                        w_sh = float(spec_now13.deep_reach_shift_blend_weight)
                        pr = (1.0 - w_sh) * pr + w_sh * spec_sh.predict_proba(Xsh)
                    merged = LIR.admit_specialist_candidates(known_rows, novels, pr, policy, top_k=BAC.CUT)
                else:
                    merged = list(known_rows)

                final_keys = [str(r["key"]) for r in merged]
                mv = _mrr_at_k(final_keys, tkeys_set, k=BAC.CUT)
                cap_mrr.append(mv)
                sl_keys = sorted(set(df_m.loc[df_m["in_shortlist"].to_numpy(dtype=bool), "key"].astype(str).tolist()))
                captured_rows.append({"top25_keys": final_keys, "shortlist_keys": sl_keys, "lib_max": round(lib_max, 6), "base_mrr": mv})

        off_mrr = np.asarray(res_official["_mrr_flat"], dtype=np.float64)
        max_d = float(np.max(np.abs(np.asarray(cap_mrr, dtype=np.float64) - off_mrr)))
        assert max_d < 1e-12, f"Fast boardsim capture parity mismatch on {aname}: {max_d}"
        _log(f"    [bs] {aname:38s} done in {time.monotonic() - t_a:.1f}s (capture parity max_diff={max_d:.1e})")
        return res_official, captured_rows

    bs_res: dict[str, dict[str, Any]] = {}
    cap_res: dict[str, list[dict[str, Any]]] = {}
    for aname, (sp_a, _cv2_a) in arm_sps.items():
        bs_res[aname], cap_res[aname] = _eval_arm_fast_with_capture(aname, sp_a)

    base_bs = bs_res["base_0501"]
    res_in_db: dict[str, Any] = {}
    for aname in arm_sps:
        res_a = bs_res[aname]
        nb = n_boot if aname != "base_0501" else 200
        cmp = BAC.compare_profiles(res_a, base_bs, n_boot=nb, seed=BAC.BASE_SEED)
        m7_all = BAC.compute_expected_board_mrr(res_a, base_bs, weight_presets=weight_presets, n_boot=nb, seed=BAC.BASE_SEED)
        m7_p = m7_all["presets"]["m7_probes"]
        m6_p = m7_all["presets"]["m6_sub1_calibrated"]
        by_s = cmp["by_stratum"]
        entry: dict[str, Any] = {
            "m7_canon": round(float(m7_p["mean_cand"]), 5),
            "m7_delta_vs_base0501": round(float(m7_p["delta"]), 5),
            "m7_ci95_vs_base0501": [round(float(m7_p["ci_lo"]), 5), round(float(m7_p["ci_hi"]), 5)],
            "m6_sub1_delta_vs_base0501": round(float(m6_p["delta"]), 5),
            "by_stratum": {k: round(float(v["mean_cand"]), 5) for k, v in by_s.items()},
            "by_stratum_delta": {k: round(float(v["delta"]), 5) for k, v in by_s.items()},
            "by_stratum_ci95": {k: [round(float(v["ci_lo"]), 5), round(float(v["ci_hi"]), 5)] for k, v in by_s.items()},
        }
        for ref_name in ref_names:
            if ref_name in bs_res and aname not in ("base_0501", ref_name):
                mr = BAC.compute_expected_board_mrr(res_a, bs_res[ref_name], weight_presets=weight_presets, n_boot=n_boot, seed=BAC.BASE_SEED)["presets"]["m7_probes"]
                entry[f"m7_vs_{ref_name}"] = {
                    "delta": round(float(mr["delta"]), 5),
                    "ci95": [round(float(mr["ci_lo"]), 5), round(float(mr["ci_hi"]), 5)],
                    "ci_positive": bool(mr["ci_positive"]),
                }
        res_in_db[aname] = entry

    # Stacked `w30a U3_B2_bio + C1 + KEEP1 r2r3_t30_k25` ONLY (`sufmax2` retired!)
    res_stacked_r2r3: dict[str, Any] = {}
    r2_vecs: dict[str, np.ndarray] = {}
    r2_r1s: dict[str, np.ndarray] = {}
    for aname in arm_sps:
        arm_rows_c = cap_res[aname]
        n_obs = len(obs_ref)
        base_mrr_c = np.array([float(r["base_mrr"]) for r in arm_rows_c], dtype=np.float64)
        base_r1_c = np.array([bool(r["top25_keys"] and r["top25_keys"][0] in set(o["truth_keys"])) for o, r in zip(obs_ref, arm_rows_c)], dtype=bool)
        cmrr = np.zeros(n_obs, dtype=np.float64)
        cr1 = np.zeros(n_obs, dtype=bool)
        diag = {"n_obs_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0, "n_tail": 0}
        for i, (om, ar) in enumerate(zip(obs_ref, arm_rows_c)):
            f = str(om["fold"])
            ds, mid = str(om["dataset"]), str(om["molecule_id"])
            dm = (ds, mid)
            vcond = PU.STRATUM_TO_VIRT_COND[str(om["stratum"])]
            db_keys = [str(k) for k in ar["top25_keys"][:25]]
            vcands = luts_b2[f].get((vcond, ds, mid), ())
            if float(ar["lib_max"]) >= 0.80 or not vcands or not db_keys:
                cmrr[i] = float(base_mrr_c[i])
                cr1[i] = bool(base_r1_c[i])
                continue
            k2c = db_anc["key_to_cv2"].get(dm, {})
            db_n_raw = [float(k2c.get(k, float("nan"))) for k in db_keys]
            mp_g2, mp_fi = db_ch["g2"].get(dm, {}), db_ch["fiora"].get(dm, {})
            db_g2 = [float(mp_g2.get(k, float("nan"))) for k in db_keys]
            db_fi = [float(mp_fi.get(k, float("nan"))) for k in db_keys]
            db_fg3 = [float("nan")] * len(db_keys)
            fk, ni, nr1, nr2, nr3, ntail = MV_S15._place_r2r3_t30_keep1(
                db_keys, db_n_raw, db_g2, db_fi, db_fg3, vcands,
                float(ar["lib_max"]), frozenset(ar["shortlist_keys"]), prm_r2r3,
            )
            tset = frozenset(om["truth_keys"])
            cmrr[i] = next((1.0 / float(rk) for rk, k in enumerate(fk, 1) if k in tset), 0.0)
            cr1[i] = bool(fk and fk[0] in tset)
            if ni > 0:
                diag["n_obs_inserted"] += 1
                diag["n_r1"] += nr1
                diag["n_r2"] += nr2
                diag["n_r3"] += nr3
                diag["n_tail"] += ntail
        c2_dec = MV_S15._decompose_class2_shortlist_vs_preshortlist(cmrr, base_mrr_c, obs_ref, arm_rows_c, m7_weights)
        su_0501 = PU.summarize_coupled_vs_baseline(cmrr, base_0501_mrr, cr1, base_0501_r1, obs_ref, m7_weights, n_boot=n_boot)
        su_m6 = PU.summarize_coupled_vs_baseline(cmrr, base_0501_mrr, cr1, base_0501_r1, obs_ref, presets["m6_sub1_calibrated"], n_boot=n_boot)
        entry_r2: dict[str, Any] = {
            "m7_canon": round(float(su_0501["m7_probes"]["mean_cand"]), 5),
            "m7_delta_vs_base0501": round(float(su_0501["m7_probes"]["delta"]), 5),
            "m7_ci95_vs_base0501": [round(float(su_0501["m7_probes"]["ci_lo"]), 5), round(float(su_0501["m7_probes"]["ci_hi"]), 5)],
            "m6_sub1_delta_vs_base0501": round(float(su_m6["m7_probes"]["delta"]), 5),
            "probe2_honest_m7": c2_dec["probe2_honest_canon_m7"],
            "by_stratum": {k: round(float(v["mean_cand"]), 5) for k, v in su_0501["by_stratum"].items()},
            "by_stratum_delta": {k: round(float(v["delta"]), 5) for k, v in su_0501["by_stratum"].items()},
            "by_stratum_ci95": {k: [round(float(v["ci_lo"]), 5), round(float(v["ci_hi"]), 5)] for k, v in su_0501["by_stratum"].items()},
            "diag": diag,
        }
        if aname == "base_0501":
            assert abs(entry_r2["m7_canon"] - 0.50962) <= 1e-5, f"base_0501+r2r3 parity mismatch: {entry_r2['m7_canon']}"
        r2_vecs[aname], r2_r1s[aname], res_stacked_r2r3[aname] = cmrr, cr1, entry_r2

    for ref_name in ref_names:
        if ref_name not in r2_vecs:
            continue
        for aname in arm_sps:
            if aname in ("base_0501", ref_name):
                continue
            su_r2 = PU.summarize_coupled_vs_baseline(r2_vecs[aname], r2_vecs[ref_name], r2_r1s[aname], r2_r1s[ref_name], obs_ref, m7_weights, n_boot=n_boot)["m7_probes"]
            res_stacked_r2r3[aname][f"m7_vs_{ref_name}"] = {
                "delta": round(float(su_r2["delta"]), 5),
                "ci95": [round(float(su_r2["ci_lo"]), 5), round(float(su_r2["ci_hi"]), 5)],
                "ci_positive": bool(su_r2["ci_lo"] > 0.0),
            }

    return {
        "in_db": res_in_db,
        "stacked_u3b2_keep1_r2r3_t30": res_stacked_r2r3,
        "retired_note": "sufmax2 retired per live Kaggle 59833652 (0.499) vs 59833178 (0.501); KEEP1 r2r3_t30_k25 only.",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fg3-s15", type=Path, default=MFS.DEFAULT_FG3_S15)
    ap.add_argument("--fg3-s2a", type=Path, default=MFS.DEFAULT_FG3_S2A)
    ap.add_argument("--fg3-s2b", type=Path, default=MFS.DEFAULT_FG3_S2B)
    ap.add_argument("--ringexo-dev04", type=Path, default=None)
    ap.add_argument("--subdag-dev04", type=Path, default=MFS.DEFAULT_SUBDAG_DEV04)
    ap.add_argument("--fg3-vnp", type=Path, default=MFS.DEFAULT_FG3_VNP)
    ap.add_argument("--ringexo-vnp", type=Path, default=MFS.DEFAULT_RX_VNP)
    ap.add_argument("--subdag-vnp", type=Path, default=MFS.DEFAULT_SUBDAG_VNP)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--skip-boardsim", action="store_true")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    rx_dev04 = args.ringexo_dev04 or (MFS.DEFAULT_RX_S15 if MFS.DEFAULT_RX_S15.is_file() else MFS.DEFAULT_RX_EP16)
    rx_tag = "s15" if "s15" in str(rx_dev04) else "ep16"
    subdag_active = bool(args.subdag_dev04 is not None and args.subdag_dev04.is_file())
    _log(f"=== Wave 36A Head-to-Head `glacier_slot` vs Outer `combiner_v2` (RingExo={rx_tag}, SubDAG={'ON' if subdag_active else 'OFF'}) ===")

    ctx = SG._build_full_ctx_with_places(args.fg3_s15)
    mols = ctx["mols"]
    folds = ctx["folds"]
    n_mol = ctx["n_mol"]
    sl_full = ctx["sl_full"]
    ans_col = "is_answer" if "is_answer" in sl_full.columns else ("is_answer_x" if "is_answer_x" in sl_full.columns else "is_answer_y")
    smi_col = "smiles" if "smiles" in sl_full.columns else ("smiles_x" if "smiles_x" in sl_full.columns else "smiles_y")
    sl_eval = sl_full.assign(is_answer=sl_full[ans_col].to_numpy(dtype=bool), smiles=sl_full[smi_col].astype(str))
    amasks = MFS._build_blind_adduct_masks(mols, ctx["non_nak_scans"])
    slices = dict(ctx["slices"])
    slices["enveda_non_nak"] = slices["enveda_168"] & amasks["non_nak"]
    slices["enveda_has_na_k"] = slices["enveda_168"] & amasks["has_na_k"]
    slices["enveda_formate"] = slices["enveda_168"] & amasks["has_formate"]
    slices["dev04_has_na_k"] = amasks["has_na_k"]
    slices["dev04_non_nak"] = amasks["non_nak"]

    blend_cv2, sp_base, cv2_base = MFS._build_multichannel_blender(ctx)
    blend_gslot, _g2_fiora = _build_glacier_slot_blender(ctx)
    rr_base, pm_base = SG._eval_sp_with_places(ctx["ds_ctx_cache"], ctx["base_arr_spec"], mols, sp_base)
    pure_rr_base, pure_sum_base = _compute_pure_spectral_mrr(sl_eval, cv2_base, None, slices, n_mol, args.n_boot)
    stereo_base_cv2 = _compute_enveda_stereo_suppression(sl_eval, cv2_base, slices["enveda_168"])
    stereo_base_sp = _compute_enveda_stereo_suppression(sl_eval, sp_base, slices["enveda_168"])
    _log(
        f"  [BASE] pure_cv2 Env={pure_sum_base['enveda_168']['mrr25']:.5f} TB={pure_sum_base['timsbench_17']['mrr25']:.5f} "
        f"All={pure_sum_base['dev04_all']['mrr25']:.5f} | Enveda decoy stereo_z: cv2={stereo_base_cv2['decoy_stereo_minus_nonstereo_z']:+.5f}, "
        f"sp={stereo_base_sp['decoy_stereo_minus_nonstereo_z']:+.5f}"
    )

    # Load all forward signals aligned 1-to-1 with `sl_full`
    signals: dict[str, np.ndarray] = {
        "fg3_s15_hyb": ctx["fg3_cols"]["fg3_u16_hybrid"],
        "fg3_s15_ent": ctx["fg3_cols"]["fg3_u16_entropy"],
    }
    if args.fg3_s2a.is_file():
        s2a_cols = MFS._merge_score_cols(sl_full, pq.read_table(args.fg3_s2a).to_pandas(), ["ens50_hybrid", "ens50_entropy"])
        signals["fg3_ens50_s2a_hyb"] = s2a_cols["ens50_hybrid"]
        signals["fg3_ens50_s2a_ent"] = s2a_cols["ens50_entropy"]

    unseen_s2b_mask = None
    if args.fg3_s2b.is_file():
        s2b_df = pq.read_table(args.fg3_s2b).to_pandas()
        s2b_cols = MFS._merge_score_cols(sl_full, s2b_df, ["ens50_hybrid", "ens50_entropy"])
        signals["fg3_ens50_s2b_hyb"] = s2b_cols["ens50_hybrid"]
        signals["fg3_ens50_s2b_ent"] = s2b_cols["ens50_entropy"]
        upairs = set(zip(s2b_df["dataset"].astype(str), s2b_df["molecule_id"].astype(str)))
        unseen_s2b_mask = np.array([(str(d), str(m)) in upairs for d, m in zip(mols["dataset"], mols["molecule_id"])], dtype=bool)

    rx_df = pq.read_table(rx_dev04).to_pandas()
    rx_cols = MFS._merge_score_cols(sl_full, rx_df, ["ringexo_u16_nl_hybrid", "ringexo_u16_entropy", "ringexo_u16_hybrid"])
    signals["rx_nl_hyb"] = rx_cols["ringexo_u16_nl_hybrid"]
    signals["rx_ent"] = rx_cols["ringexo_u16_entropy"]
    signals["rx_hyb"] = rx_cols["ringexo_u16_hybrid"]

    if subdag_active:
        sd_df = pq.read_table(args.subdag_dev04).to_pandas()
        sd_cols = MFS._merge_score_cols(sl_full, sd_df, ["subdag_u16_hybrid", "subdag_u16_entropy", "subdag_u16_nl_hybrid"])
        for k_src, k_dst in (("subdag_u16_entropy", "sd_ent"), ("subdag_u16_hybrid", "sd_hyb"), ("subdag_u16_nl_hybrid", "sd_nl_hyb")):
            if k_src in sd_cols:
                signals[k_dst] = sd_cols[k_src]

    def _wvec(mask: np.ndarray, val: float) -> np.ndarray:
        return np.where(mask, float(val), 0.0)

    arm_reports: dict[str, Any] = {}
    arm_sps_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {"base_0501": (sp_base, cv2_base)}
    arm_pms_cache: dict[str, pd.DataFrame] = {"base_0501": pm_base}
    arm_rr_cache: dict[str, dict[str, np.ndarray]] = {"base_0501": rr_base}

    def _eval_arm(
        name: str,
        target: str,
        ch_specs: Sequence[tuple[np.ndarray, np.ndarray]],
        desc: str,
        *,
        full_ci: bool = False,
        strict_cv2_std_lock: bool = False,
    ) -> dict[str, Any]:
        if target == "glacier_slot":
            sp_c, cv2_c, bst = blend_gslot(ch_specs, strict_cv2_std_lock=strict_cv2_std_lock)
        elif target == "combiner_v2":
            sp_c, cv2_c, bst = blend_cv2(ch_specs)
            bst = {**bst, "target": "combiner_v2"}
        else:
            raise ValueError(f"Unknown target {target!r}")

        rr_c, pm_c = SG._eval_sp_with_places(ctx["ds_ctx_cache"], ctx["base_arr_spec"], mols, sp_c)
        ev_place = MFS._target_mol_place(pm_c)
        _, pure_sum = _compute_pure_spectral_mrr(sl_eval, cv2_c, pure_rr_base, slices, n_mol, args.n_boot if full_ci else 1000)
        st_cv2 = _compute_enveda_stereo_suppression(sl_eval, cv2_c, slices["enveda_168"])
        st_sp = _compute_enveda_stereo_suppression(sl_eval, sp_c, slices["enveda_168"])

        d_env = float(rr_c["noref"][slices["enveda_168"]].mean() - rr_base["noref"][slices["enveda_168"]].mean())
        d_nak_env = float(rr_c["noref"][slices["enveda_has_na_k"]].mean() - rr_base["noref"][slices["enveda_has_na_k"]].mean())
        d_tb = float(rr_c["noref"][slices["timsbench_17"]].mean() - rr_base["noref"][slices["timsbench_17"]].mean())
        d_tb_tw = float(rr_c["twins"][slices["timsbench_17"]].mean() - rr_base["twins"][slices["timsbench_17"]].mean())
        d_pnp = float(rr_c["noref"][slices["public_np"]].mean() - rr_base["noref"][slices["public_np"]].mean())
        d_gnps = float(rr_c["noref"][slices["gnps_timstof"]].mean() - rr_base["noref"][slices["gnps_timstof"]].mean())
        d_pco = float(rr_c["noref"][slices["pubchem_only"]].mean() - rr_base["noref"][slices["pubchem_only"]].mean())
        d_all = float(rr_c["noref"].mean() - rr_base["noref"].mean())
        passes_hard = bool(d_env >= 0.0 and d_tb >= 0.0 and d_tb_tw >= 0.0)
        passes_ge_s15 = bool(d_env >= 0.00075 and d_tb >= 0.0 and d_tb_tw >= 0.0)

        rec: dict[str, Any] = {
            "target": target,
            "description": desc,
            "blend_stats": bst,
            "passes_env_tb_nonneg": passes_hard,
            "passes_env_ge_s15_and_tb_ge_0": passes_ge_s15,
            "ev_70f7877841ae4d90_places": ev_place,
            "enveda_stereo_suppression": {"cv2": st_cv2, "sp": st_sp},
            "pure_spectral_cv2_vs_base": pure_sum,
            "quick_noref_vs_base": {
                "enveda_168": round(d_env, 5),
                "enveda_has_na_k": round(d_nak_env, 5),
                "timsbench_17": round(d_tb, 5),
                "timsbench_twins": round(d_tb_tw, 5),
                "public_np": round(d_pnp, 5),
                "gnps_timstof": round(d_gnps, 5),
                "pubchem_only": round(d_pco, 5),
                "dev04_all": round(d_all, 5),
            },
        }
        if full_ci:
            rec["vs_base_0501"] = MFS._summarize_vs_ref(rr_c, rr_base, slices, args.n_boot)
            if "cv2_w29a_s15_nn_018" in arm_rr_cache:
                rec["vs_cv2_w29a_s15"] = MFS._summarize_vs_ref(rr_c, arm_rr_cache["cv2_w29a_s15_nn_018"], slices, args.n_boot)
            if "cv2_w33a_ens50_s2a_nn_018" in arm_rr_cache:
                rec["vs_cv2_w33a_ens50"] = MFS._summarize_vs_ref(rr_c, arm_rr_cache["cv2_w33a_ens50_s2a_nn_018"], slices, args.n_boot)

        arm_reports[name] = rec
        arm_sps_cache[name] = (sp_c, cv2_c)
        arm_pms_cache[name] = pm_c
        arm_rr_cache[name] = rr_c
        tag = "PASS>=s15" if passes_ge_s15 else ("PASS>=0  " if passes_hard else "miss     ")
        ps_env = pure_sum["enveda_168"]["delta"]
        ps_tb = pure_sum["timsbench_17"]["delta"]
        ps_all = pure_sum["dev04_all"]["delta"]
        sr_s = f" sr={bst['raw_cv2_std_ratio_mean']:.4f}" if "raw_cv2_std_ratio_mean" in bst else ""
        _log(
            f"  [{tag}] {name:42s} | Env={d_env:+.5f} (NaK={d_nak_env:+.5f}) TB={d_tb:+.5f} (tw={d_tb_tw:+.5f}, pl={ev_place.get('noref')}) | "
            f"PubNP={d_pnp:+.5f} GNPS={d_gnps:+.5f} All={d_all:+.5f} | pure(E={ps_env:+.4f},T={ps_tb:+.4f},A={ps_all:+.4f}) | "
            f"stZ={st_cv2['decoy_stereo_minus_nonstereo_z']:+.4f}{sr_s}"
        )
        return rec

    # 1. Outer `combiner_v2` Reference Arms (including exact `59833178 = 0.501` LB in-DB anchor!)
    _log("\n=== SECTION 1: Outer `combiner_v2` Reference Arms (`-18%` FLARE/ens4 dilution!) ===")
    _eval_arm("cv2_w29a_s15_nn_018", "combiner_v2", [(signals["fg3_s15_hyb"], _wvec(amasks["non_nak"], 0.18))], "Outer combiner_v2: w29a s15 non_nak @ 0.18 (59833178 LB=0.501 anchor)", full_ci=True)
    _eval_arm("cv2_w33a_ens50_s2a_nn_018", "combiner_v2", [(signals["fg3_ens50_s2a_ent"], _wvec(amasks["non_nak"], 0.18))], "Outer combiner_v2: w33a ens50_s2a non_nak @ 0.18", full_ci=True)
    _eval_arm(
        "cv2_split_s2a_018__rx_nl_018", "combiner_v2",
        [(signals["fg3_ens50_s2a_ent"], _wvec(amasks["non_nak"], 0.18)), (signals["rx_nl_hyb"], _wvec(amasks["has_na_k"], 0.18))],
        "Outer combiner_v2 complementary split: non_nak=FG3_s2a@0.18, has_na_k=RingExo_nl@0.18", full_ci=True,
    )

    # 2. `glacier_slot` Single-Model Sweeps (100.00% FLARE v1+v2 & ens4 preserved!)
    _log("\n=== SECTION 2: `glacier_slot` Single-Model Sweeps (`100%` FLARE v1+v2 & ens4 preserved!) ===")
    for a in (0.15, 0.25, 0.35, 0.45):
        _eval_arm(f"gslot_fg3_s15_hyb_nn_{a:.2f}", "glacier_slot", [(signals["fg3_s15_hyb"], _wvec(amasks["non_nak"], a))], f"glacier_slot: FG3 s15 hyb non_nak @ {a:.2f}")
    for a in (0.15, 0.25, 0.35, 0.45, 0.55):
        _eval_arm(f"gslot_fg3_s2a_ent_nn_{a:.2f}", "glacier_slot", [(signals["fg3_ens50_s2a_ent"], _wvec(amasks["non_nak"], a))], f"glacier_slot: FG3 ens50_s2a ent non_nak @ {a:.2f}")
    for a in (0.25, 0.35):
        _eval_arm(f"gslot_fg3_s2a_ent_all_{a:.2f}", "glacier_slot", [(signals["fg3_ens50_s2a_ent"], _wvec(amasks["all"], a))], f"glacier_slot: FG3 ens50_s2a ent ALL adducts @ {a:.2f}")
    for a in (0.25, 0.40, 0.50, 0.65, 0.80):
        _eval_arm(f"gslot_rx_nl_nak_{a:.2f}", "glacier_slot", [(signals["rx_nl_hyb"], _wvec(amasks["has_na_k"], a))], f"glacier_slot: RingExo nl_hyb has_na_k @ {a:.2f}")
    for a in (0.35, 0.50, 0.65):
        _eval_arm(f"gslot_rx_ent_nak_{a:.2f}", "glacier_slot", [(signals["rx_ent"], _wvec(amasks["has_na_k"], a))], f"glacier_slot: RingExo entropy has_na_k @ {a:.2f}")
    for a in (0.25, 0.35):
        _eval_arm(f"gslot_rx_nl_all_{a:.2f}", "glacier_slot", [(signals["rx_nl_hyb"], _wvec(amasks["all"], a))], f"glacier_slot: RingExo nl_hyb ALL adducts @ {a:.2f}")

    # 3. `glacier_slot` Pure Complementary Split (`non_nak = FG3`, `has_na_k = RingExo`, ZERO duplicate scoring!)
    _log("\n=== SECTION 3: `glacier_slot` Pure Complementary Split (`non_nak=FG3`, `has_na_k=RingExo`) ===")
    split_pairs = (
        (0.06, 0.35), (0.10, 0.35), (0.14, 0.35), (0.20, 0.35), (0.20, 0.40),
        (0.25, 0.35), (0.25, 0.50), (0.30, 0.50), (0.35, 0.35), (0.35, 0.50), (0.35, 0.65), (0.40, 0.50),
    )
    for fg_tag, fg_key in (("s2a_ent", "fg3_ens50_s2a_ent"), ("s15_hyb", "fg3_s15_hyb")):
        for rx_tag_s, rx_key in (("rx_nl", "rx_nl_hyb"), ("rx_ent", "rx_ent")):
            if fg_tag == "s15_hyb" and rx_tag_s == "rx_ent":
                continue
            for a_fg, a_rx in split_pairs:
                _eval_arm(
                    f"gslot_split_{fg_tag}_{a_fg:.2f}__{rx_tag_s}_{a_rx:.2f}",
                    "glacier_slot",
                    [(signals[fg_key], _wvec(amasks["non_nak"], a_fg)), (signals[rx_key], _wvec(amasks["has_na_k"], a_rx))],
                    f"glacier_slot complementary split: non_nak={fg_tag}@{a_fg:.2f}, has_na_k={rx_tag_s}@{a_rx:.2f}",
                )

    # Diagnostic: inspect the exact Enveda molecule(s) flipping on `gslot_fg3_s2a_ent_nn_0.35` vs `base_0501`!
    env_flips: list[dict[str, Any]] = []
    rr_g35 = arm_rr_cache["gslot_fg3_s2a_ent_nn_0.35"]["noref"]
    pm_g35 = arm_pms_cache["gslot_fg3_s2a_ent_nn_0.35"]
    for mi in np.flatnonzero(slices["enveda_168"]):
        d_m = float(rr_g35[mi] - rr_base["noref"][mi])
        if abs(d_m) > 1e-9:
            env_flips.append({
                "molecule_id": str(mols["molecule_id"].iat[mi]),
                "has_na_k": bool(amasks["has_na_k"][mi]),
                "base_place": float(pm_base["place_noref"].iat[mi]),
                "gslot35_place": float(pm_g35["place_noref"].iat[mi]),
                "delta_rr": round(d_m, 5),
            })
    _log(f"  [ENVEDA FLIPS gslot_fg3_s2a_ent_nn_0.35 vs base_0501]: {env_flips}")

    # Check strict outer cv2 std lock on a representative split to quantify whether tiny std drift matters
    _eval_arm(
        "gslot_split_s2a_0.35__rx_nl_0.50__stdlock",
        "glacier_slot",
        [(signals["fg3_ens50_s2a_ent"], _wvec(amasks["non_nak"], 0.35)), (signals["rx_nl_hyb"], _wvec(amasks["has_na_k"], 0.50))],
        "glacier_slot split with strict cv2 stdR==1.0 lock",
        strict_cv2_std_lock=True,
    )

    # 4. `glacier_slot` 2-Way Joint & Formate-Protected 3-Way
    _log("\n=== SECTION 4: `glacier_slot` 2-Way Joint & Formate-Protected (`non_nak=FG3+RingExo`, `has_na_k=RingExo`) ===")
    for a_fg, a_rx_nn, a_rx_nak in ((0.20, 0.15, 0.50), (0.25, 0.15, 0.50), (0.25, 0.20, 0.50), (0.30, 0.15, 0.50), (0.30, 0.20, 0.65)):
        _eval_arm(
            f"gslot_joint_s2a_{a_fg:.2f}__rx_nl_nn{a_rx_nn:.2f}_nak{a_rx_nak:.2f}",
            "glacier_slot",
            [
                (signals["fg3_ens50_s2a_ent"], _wvec(amasks["non_nak"], a_fg)),
                (signals["rx_nl_hyb"], _wvec(amasks["non_nak"], a_rx_nn) + _wvec(amasks["has_na_k"], a_rx_nak)),
            ],
            f"glacier_slot 2-way joint: non_nak=s2a@{a_fg:.2f}+rx_nl@{a_rx_nn:.2f}, has_na_k=rx_nl@{a_rx_nak:.2f}",
        )
    for a_fg, a_rx_nn, a_rx_nak in ((0.25, 0.15, 0.50), (0.30, 0.15, 0.50), (0.30, 0.20, 0.65)):
        _eval_arm(
            f"gslot_nofa_s2a_{a_fg:.2f}__rx_nl_nf{a_rx_nn:.2f}_nak{a_rx_nak:.2f}",
            "glacier_slot",
            [
                (signals["fg3_ens50_s2a_ent"], _wvec(amasks["non_nak"], a_fg)),
                (signals["rx_nl_hyb"], _wvec(amasks["non_nak_no_fa"], a_rx_nn) + _wvec(amasks["has_na_k"], a_rx_nak)),
            ],
            f"glacier_slot formate-protected: formate=s2a@{a_fg:.2f}, other_nn=s2a@{a_fg:.2f}+rx_nl@{a_rx_nn:.2f}, nak=rx_nl@{a_rx_nak:.2f}",
        )

    # Optional automatic SubDAG-512 3-way inside `glacier_slot` AND `combiner_v2` when ready!
    if subdag_active and ("sd_ent" in signals or "sd_hyb" in signals):
        _log("\n=== SECTION 4B: `SubDAG-512` Solo & 3-Way Mega-Forward (`FG3 + RingExo + SubDAG`) ===")
        for sd_k in [k for k in ("sd_ent", "sd_hyb") if k in signals]:
            rr_sd_solo, _ = S1.compute_standalone_mrr(sl_eval, signals[sd_k], n_mol)
            _log(
                f"  [SubDAG SOLO {sd_k:6s}] Env={rr_sd_solo[slices['enveda_168']].mean():.5f} "
                f"(nn={rr_sd_solo[slices['enveda_non_nak']].mean():.5f}, nak={rr_sd_solo[slices['enveda_has_na_k']].mean():.5f}) "
                f"TB={rr_sd_solo[slices['timsbench_17']].mean():.5f} PubNP={rr_sd_solo[slices['public_np']].mean():.5f} "
                f"GNPS={rr_sd_solo[slices['gnps_timstof']].mean():.5f} All={rr_sd_solo.mean():.5f}"
            )
            for a_sd in (0.15, 0.25, 0.35, 0.45):
                _eval_arm(f"gslot_{sd_k}_all_{a_sd:.2f}", "glacier_slot", [(signals[sd_k], _wvec(amasks["all"], a_sd))], f"glacier_slot: SubDAG-512 {sd_k} all @ {a_sd:.2f}")
            for a_sd in (0.25, 0.35):
                _eval_arm(f"gslot_{sd_k}_nn_{a_sd:.2f}", "glacier_slot", [(signals[sd_k], _wvec(amasks["non_nak"], a_sd))], f"glacier_slot: SubDAG-512 {sd_k} non_nak @ {a_sd:.2f}")
                _eval_arm(f"gslot_{sd_k}_nak_{a_sd:.2f}", "glacier_slot", [(signals[sd_k], _wvec(amasks["has_na_k"], a_sd))], f"glacier_slot: SubDAG-512 {sd_k} has_na_k @ {a_sd:.2f}")
            _eval_arm(f"cv2_{sd_k}_all_0.18", "combiner_v2", [(signals[sd_k], _wvec(amasks["all"], 0.18))], f"combiner_v2: SubDAG-512 {sd_k} all @ 0.18")
            # 3-way inside `glacier_slot` (preserving 100% FLARE/ens4!):
            for a_fg, a_rx_nak, a_sd in (
                (0.25, 0.35, 0.15),
                (0.25, 0.35, 0.20),
                (0.30, 0.35, 0.15),
                (0.20, 0.25, 0.20),
                (0.20, 0.30, 0.25),
            ):
                _eval_arm(
                    f"gslot_3way_s2a{a_fg:.2f}_rxent{a_rx_nak:.2f}_{sd_k}{a_sd:.2f}",
                    "glacier_slot",
                    [
                        (signals["fg3_ens50_s2a_ent"], _wvec(amasks["non_nak"], a_fg)),
                        (signals["rx_ent"], _wvec(amasks["has_na_k"], a_rx_nak)),
                        (signals[sd_k], _wvec(amasks["all"], a_sd)),
                    ],
                    f"glacier_slot 3-way: non_nak=s2a@{a_fg}+sd@{a_sd}, has_na_k=rx_ent@{a_rx_nak}+sd@{a_sd}",
                )
            # 3-way with SubDAG on non_nak ONLY vs has_na_k ONLY:
            for a_fg, a_rx_nak, a_sd in ((0.25, 0.35, 0.15), (0.20, 0.35, 0.20)):
                _eval_arm(
                    f"gslot_3way_nn_s2a{a_fg:.2f}_{sd_k}{a_sd:.2f}__nak_rx{a_rx_nak:.2f}",
                    "glacier_slot",
                    [
                        (signals["fg3_ens50_s2a_ent"], _wvec(amasks["non_nak"], a_fg)),
                        (signals["rx_ent"], _wvec(amasks["has_na_k"], a_rx_nak)),
                        (signals[sd_k], _wvec(amasks["non_nak"], a_sd)),
                    ],
                    f"glacier_slot 3-way: non_nak=s2a@{a_fg}+{sd_k}@{a_sd}, has_na_k=rx_ent@{a_rx_nak}",
                )
            # Outer `combiner_v2` 3-way reference for head-to-head comparison:
            _eval_arm(
                f"cv2_3way_s2a0.12_rx0.12_{sd_k}0.10",
                "combiner_v2",
                [
                    (signals["fg3_ens50_s2a_ent"], _wvec(amasks["non_nak"], 0.12)),
                    (signals["rx_nl_hyb"], _wvec(amasks["has_na_k"], 0.12)),
                    (signals[sd_k], _wvec(amasks["all"], 0.10)),
                ],
                f"combiner_v2 3-way reference: s2a@0.12, rx@0.12, {sd_k}@0.10",
            )

    # 5. Strict Nested 5-Fold OOF Selection inside `glacier_slot`!
    _log("\n=== SECTION 5: Strict Nested 5-Fold OOF Inside `glacier_slot` (`100%` FLARE/ens4 Preserved!) ===")
    gslot_split_grid = (
        (0.00, 0.00),
        (0.20, 0.35), (0.25, 0.40), (0.25, 0.50), (0.30, 0.50),
        (0.35, 0.50), (0.35, 0.65), (0.40, 0.50), (0.45, 0.65),
    )
    for fam_name, fg_key, rx_key in (
        ("oof_gslot_split_s2a_plus_rx_nl", "fg3_ens50_s2a_ent", "rx_nl_hyb"),
        ("oof_gslot_split_s2a_plus_rx_ent", "fg3_ens50_s2a_ent", "rx_ent"),
        ("oof_gslot_split_s15_plus_rx_nl", "fg3_s15_hyb", "rx_nl_hyb"),
    ):
        pre_rr = {}
        for pt in gslot_split_grid:
            a_fg, a_rx = pt
            specs = []
            if a_fg > 0.0:
                specs.append((signals[fg_key], _wvec(amasks["non_nak"], a_fg)))
            if a_rx > 0.0:
                specs.append((signals[rx_key], _wvec(amasks["has_na_k"], a_rx)))
            sp_g, _, _ = blend_gslot(specs) if specs else (sp_base, cv2_base, {})
            rr_g, _ = SG._eval_sp_with_places(ctx["ds_ctx_cache"], ctx["base_arr_spec"], mols, sp_g)
            pre_rr[pt] = rr_g["noref"]
        w_fg_oof = np.zeros(n_mol, dtype=np.float64)
        w_rx_oof = np.zeros(n_mol, dtype=np.float64)
        fpicks: dict[str, list[float]] = {}
        for f in DEV_FOLDS:
            fs = str(f)
            tr, te = folds != fs, folds == fs
            best_pt = max(gslot_split_grid, key=lambda p: float(pre_rr[p][tr].mean()))
            fpicks[f"fold_{fs}"] = list(best_pt)
            w_fg_oof[te] = np.where(amasks["non_nak"][te], best_pt[0], 0.0)
            w_rx_oof[te] = np.where(amasks["has_na_k"][te], best_pt[1], 0.0)
        rec = _eval_arm(
            fam_name, "glacier_slot",
            [(signals[fg_key], w_fg_oof), (signals[rx_key], w_rx_oof)],
            f"Strict nested 5-fold OOF glacier_slot split: folds={fpicks}",
            full_ci=True,
        )
        rec["fold_picks"] = fpicks

    # Also OOF for 2-way joint inside `glacier_slot`
    gslot_joint_grid = (
        (0.25, 0.00, 0.50), (0.35, 0.00, 0.50), (0.35, 0.00, 0.65),
        (0.20, 0.15, 0.50), (0.25, 0.15, 0.50), (0.25, 0.20, 0.50),
        (0.30, 0.15, 0.50), (0.30, 0.20, 0.65),
    )
    pre_rr_j = {}
    for pt in gslot_joint_grid:
        a_fg, a_rx_nn, a_rx_nak = pt
        specs = [
            (signals["fg3_ens50_s2a_ent"], _wvec(amasks["non_nak"], a_fg)),
            (signals["rx_nl_hyb"], _wvec(amasks["non_nak"], a_rx_nn) + _wvec(amasks["has_na_k"], a_rx_nak)),
        ]
        sp_g, _, _ = blend_gslot(specs)
        rr_g, _ = SG._eval_sp_with_places(ctx["ds_ctx_cache"], ctx["base_arr_spec"], mols, sp_g)
        pre_rr_j[pt] = rr_g["noref"]
    w_fg_j = np.zeros(n_mol, dtype=np.float64)
    w_rx_j = np.zeros(n_mol, dtype=np.float64)
    fpicks_j: dict[str, list[float]] = {}
    for f in DEV_FOLDS:
        fs = str(f)
        tr, te = folds != fs, folds == fs
        best_pt = max(gslot_joint_grid, key=lambda p: float(pre_rr_j[p][tr].mean()))
        fpicks_j[f"fold_{fs}"] = list(best_pt)
        w_fg_j[te] = np.where(amasks["non_nak"][te], best_pt[0], 0.0)
        w_rx_j[te] = np.where(amasks["non_nak"][te], best_pt[1], 0.0) + np.where(amasks["has_na_k"][te], best_pt[2], 0.0)
    rec_j = _eval_arm(
        "oof_gslot_2way_s2a_plus_rx_nl", "glacier_slot",
        [(signals["fg3_ens50_s2a_ent"], w_fg_j), (signals["rx_nl_hyb"], w_rx_j)],
        f"Strict nested 5-fold OOF glacier_slot 2-way: folds={fpicks_j}",
        full_ci=True,
    )
    rec_j["fold_picks"] = fpicks_j

    # 6. Step B Strictly Unseen `3,050` Mols Check (`glacier_slot`, Enveda excluded!)
    step_b_unseen: dict[str, Any] = {}
    if unseen_s2b_mask is not None:
        _log("\n=== SECTION 6: Step B Strictly Unseen `3,050` Mols inside `glacier_slot` (Enveda Excluded!) ===")
        unseen_slices = {
            "timsbench_17": slices["timsbench_17"],
            "public_np_unseen": slices["public_np"] & unseen_s2b_mask,
            "gnps_unseen": slices["gnps_timstof"] & unseen_s2b_mask,
            "unseen_all": unseen_s2b_mask,
        }
        for label, a_fg, a_rx_nn, a_rx_nak in (
            ("gslot_s2b_nn035_only", 0.35, 0.0, 0.0),
            ("gslot_s2b_nn035__rx_nak050", 0.35, 0.0, 0.50),
            ("gslot_s2b_nn035__rx_nak065", 0.35, 0.0, 0.65),
            ("gslot_s2b_nn025_rxnn015_rxnak050", 0.25, 0.15, 0.50),
        ):
            specs = [(signals["fg3_ens50_s2b_ent"], _wvec(amasks["non_nak"] & unseen_s2b_mask, a_fg))]
            if a_rx_nn > 0.0 or a_rx_nak > 0.0:
                specs.append((signals["rx_nl_hyb"], _wvec(amasks["non_nak"] & unseen_s2b_mask, a_rx_nn) + _wvec(amasks["has_na_k"] & unseen_s2b_mask, a_rx_nak)))
            sp_u, _, bst_u = blend_gslot(specs)
            rr_u, pm_u = SG._eval_sp_with_places(ctx["ds_ctx_cache"], ctx["base_arr_spec"], mols, sp_u)
            step_b_unseen[label] = {
                "blend_stats": bst_u,
                "ev_70f7877841ae4d90_places": MFS._target_mol_place(pm_u),
                "vs_base_0501": MFS._summarize_vs_ref(rr_u, rr_base, unseen_slices, args.n_boot),
            }
            nr = step_b_unseen[label]["vs_base_0501"]["noref"]
            _log(
                f"  [UNSEEN {label:34s}] TB={nr['timsbench_17']['delta']:+.5f} (pl={MFS._target_mol_place(pm_u).get('noref')}) | "
                f"PubNP_u={nr['public_np_unseen']['delta']:+.5f} GNPS_u={nr['gnps_unseen']['delta']:+.5f} "
                f"UnseenAll={nr['unseen_all']['delta']:+.5f} [{nr['unseen_all']['ci_lo']:+.5f}, {nr['unseen_all']['ci_hi']:+.5f}]"
            )

    # 6B. Quick `0-CU` check of `w25a` FIORA v2 Stage-1 v2 (leak-free Enveda 168 + TIMS Bench 17) & Stage-2 (zero-shot TIMS Bench 17) inside `glacier_slot`!
    w25a_report: dict[str, Any] = {}
    w25a_v2_pq = Path("/home/dean/mass-spec-w25a-timstof-np-fwd-finetune/build/w25a_timstof_np_fwd_finetune/colab_out_v2/holdout_scores_best.parquet")
    w25a_s2_pq = Path("/home/dean/mass-spec-w25a-timstof-np-fwd-finetune/build/w25a_timstof_np_fwd_finetune/colab_out_stage2/holdout_scores_best.parquet")
    if w25a_v2_pq.is_file():
        _log("\n=== SECTION 6B: `w25a` FIORA v2 Stage-1 v2 (Enveda 168 + TIMS 17) & Stage-2 (TIMS 17) inside `glacier_slot` ===")
        w25a_v2_df = pq.read_table(w25a_v2_pq).to_pandas()
        w25a_v2_cols = MFS._merge_score_cols(sl_full, w25a_v2_df, ["fiora_u16_hybrid", "fiora_u16_entropy"])
        env_tb_mask = slices["enveda_168"] | slices["timsbench_17"]
        for tag, col_k, a_w, add_split in (
            ("w25a_v2_hyb_all_0.25", "fiora_u16_hybrid", 0.25, False),
            ("w25a_v2_ent_all_0.25", "fiora_u16_entropy", 0.25, False),
            ("w25a_v2_ent_all_0.35", "fiora_u16_entropy", 0.35, False),
            ("w25a_v2_ent_0.20__plus_s2a_0.30__rx_ent_0.35", "fiora_u16_entropy", 0.20, True),
            ("w25a_v2_hyb_0.20__plus_s2a_0.30__rx_ent_0.35", "fiora_u16_hybrid", 0.20, True),
        ):
            specs = [(w25a_v2_cols[col_k], _wvec(env_tb_mask, a_w))]
            if add_split:
                specs.append((signals["fg3_ens50_s2a_ent"], _wvec(amasks["non_nak"] & env_tb_mask, 0.30)))
                specs.append((signals["rx_ent"], _wvec(amasks["has_na_k"] & env_tb_mask, 0.35)))
            sp_w, cv2_w, bst_w = blend_gslot(specs)
            rr_w, pm_w = SG._eval_sp_with_places(ctx["ds_ctx_cache"], ctx["base_arr_spec"], mols, sp_w)
            _, pure_w = _compute_pure_spectral_mrr(sl_eval, cv2_w, pure_rr_base, slices, n_mol, 1000)
            st_w = _compute_enveda_stereo_suppression(sl_eval, cv2_w, slices["enveda_168"])
            d_e = float(rr_w["noref"][slices["enveda_168"]].mean() - rr_base["noref"][slices["enveda_168"]].mean())
            d_t = float(rr_w["noref"][slices["timsbench_17"]].mean() - rr_base["noref"][slices["timsbench_17"]].mean())
            w25a_report[tag] = {
                "enveda_168_delta": round(d_e, 5),
                "timsbench_17_delta": round(d_t, 5),
                "ev_70f7877841ae4d90_places": MFS._target_mol_place(pm_w),
                "pure_enveda_delta": pure_w["enveda_168"]["delta"],
                "pure_timsbench_delta": pure_w["timsbench_17"]["delta"],
                "enveda_stereo_z": st_w["decoy_stereo_minus_nonstereo_z"],
                "blend_stats": bst_w,
            }
            _log(
                f"  [W25A {tag:44s}] Env={d_e:+.5f} TB={d_t:+.5f} (pl={MFS._target_mol_place(pm_w).get('noref')}) | "
                f"pure(E={pure_w['enveda_168']['delta']:+.4f},T={pure_w['timsbench_17']['delta']:+.4f}) | stZ={st_w['decoy_stereo_minus_nonstereo_z']:+.4f}"
            )
    if w25a_s2_pq.is_file():
        w25a_s2_df = pq.read_table(w25a_s2_pq).to_pandas()
        w25a_s2_cols = MFS._merge_score_cols(sl_full, w25a_s2_df, ["fiora_u16_hybrid", "fiora_u16_entropy"])
        tb_mask = slices["timsbench_17"]
        for tag, col_k, a_w, add_split in (
            ("w25a_s2_ent_tb_0.25", "fiora_u16_entropy", 0.25, False),
            ("w25a_s2_ent_0.20__plus_s2b_0.30__rx_ent_0.35", "fiora_u16_entropy", 0.20, True),
        ):
            specs = [(w25a_s2_cols[col_k], _wvec(tb_mask, a_w))]
            if add_split and "fg3_ens50_s2b_ent" in signals:
                specs.append((signals["fg3_ens50_s2b_ent"], _wvec(amasks["non_nak"] & tb_mask, 0.30)))
                specs.append((signals["rx_ent"], _wvec(amasks["has_na_k"] & tb_mask, 0.35)))
            sp_w, cv2_w, bst_w = blend_gslot(specs)
            rr_w, pm_w = SG._eval_sp_with_places(ctx["ds_ctx_cache"], ctx["base_arr_spec"], mols, sp_w)
            _, pure_w = _compute_pure_spectral_mrr(sl_eval, cv2_w, pure_rr_base, slices, n_mol, 1000)
            d_t = float(rr_w["noref"][tb_mask].mean() - rr_base["noref"][tb_mask].mean())
            w25a_report[tag] = {
                "timsbench_17_delta": round(d_t, 5),
                "ev_70f7877841ae4d90_places": MFS._target_mol_place(pm_w),
                "pure_timsbench_delta": pure_w["timsbench_17"]["delta"],
            }
            _log(f"  [W25A-S2 {tag:41s}] TB={d_t:+.5f} (pl={MFS._target_mol_place(pm_w).get('noref')}) | pure_TB={pure_w['timsbench_17']['delta']:+.4f}")

    # Select best gate-passing `glacier_slot` arm(s) for official `judge.py` and `boardsim_ac`
    gslot_passing = [
        k for k, v in arm_reports.items()
        if v["target"] == "glacier_slot" and v["passes_env_tb_nonneg"]
    ]
    best_gslot_arm = max(gslot_passing, key=lambda k: arm_reports[k]["quick_noref_vs_base"]["dev04_all"]) if gslot_passing else None
    gslot_split_passing = [k for k in gslot_passing if "split" in k and not k.startswith("oof_")]
    best_gslot_split = max(gslot_split_passing, key=lambda k: arm_reports[k]["quick_noref_vs_base"]["dev04_all"]) if gslot_split_passing else None
    gslot_single_fg3 = max(
        [k for k in arm_reports if k.startswith("gslot_fg3_s2a_ent_nn_")],
        key=lambda k: arm_reports[k]["quick_noref_vs_base"]["dev04_all"],
    )

    # 7. Official `judge.py` on finalists
    _log("\n=== SECTION 7: Official `judge.py cube --tier dev04` (`n_boot=10,000`, `require_twins=True`) ===")
    cube_dir = INPUTS / "dev04_cube"
    cube_manifest = json.loads((cube_dir / "manifest.json").read_text(encoding="utf-8"))
    pm_wave_d = J._load_frozen_baseline(cube_dir, cube_manifest, "wave_d_s4_t1a")
    if pm_wave_d is None:
        _, mols_c, base_c, chans_c = DC.load_cube(cube_dir)
        pm_wave_d = J.score_arrangement_on_cube(
            mols_c, base_c, chans_c, J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir),
            tier="dev04", cube_dir=cube_dir,
        )
    judge_targets = [
        "cv2_w29a_s15_nn_018",
        "cv2_split_s2a_018__rx_nl_018",
        "gslot_rx_ent_nak_0.35",
        gslot_single_fg3,
        "gslot_split_s2a_ent_0.35__rx_ent_0.35",
        "gslot_split_s2a_ent_0.35__rx_ent_0.50",
        "oof_gslot_split_s2a_plus_rx_nl",
        "oof_gslot_split_s15_plus_rx_nl",
        "oof_gslot_2way_s2a_plus_rx_nl",
    ]
    for extra_k in (best_gslot_split, best_gslot_arm):
        if extra_k and extra_k not in judge_targets:
            judge_targets.append(extra_k)

    judge_reports: dict[str, Any] = {}
    for aname in judge_targets:
        if aname not in arm_pms_cache:
            continue
        pm_c = arm_pms_cache[aname]
        j_entry = {}
        for ref_tag, pm_ref in (
            ("vs_wave_d_s4_t1a", pm_wave_d),
            ("vs_base_0501", pm_base),
            ("vs_cv2_w29a_s15", arm_pms_cache["cv2_w29a_s15_nn_018"]),
        ):
            rep = J.compare_per_molecule(mols, pm_ref, pm_c, tier="dev04", modes=("noref", "twins", "nolib"), n_boot=args.n_boot)
            verd, reas = J.decide_verdict(rep, tier="dev04", require_twins=True)
            nr = rep["noref"]
            j_entry[ref_tag] = {
                "verdict": verd,
                "reasons": reas,
                "dev04_all": nr.get("dev04_all"),
                "enveda_0_4": nr.get("enveda_0_4"),
                "timsbench": nr.get("timsbench"),
                "np_0_4": nr.get("np_0_4"),
                "gnps_0_4": nr.get("gnps_0_4"),
            }
        judge_reports[aname] = j_entry
        _log(
            f"  [JUDGE] {aname:42s} | vs_wave_d={j_entry['vs_wave_d_s4_t1a']['verdict']:12s} | "
            f"vs_base={j_entry['vs_base_0501']['verdict']:12s} | vs_cv2_s15={j_entry['vs_cv2_w29a_s15']['verdict']:12s}"
        )

    # Part 2: Auto-run `mass_vnp U3_B2_bio` multi-forward `C1` evaluator
    part2_res = MFS._run_mass_vnp_c1_multiforward(
        fg3_vnp_pq=args.fg3_vnp, rx_vnp_pq=args.ringexo_vnp, subdag_vnp_pq=args.subdag_vnp,
    )

    def _save(bs_obj: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "schema_version": "w36a_glacier_slot_vs_cv2/v1",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_seconds": round(time.monotonic() - t0, 1),
            "casmi_files_read": 0,
            "inputs": {
                "fg3_s15": str(args.fg3_s15),
                "fg3_s2a": str(args.fg3_s2a) if args.fg3_s2a.is_file() else None,
                "fg3_s2b": str(args.fg3_s2b) if args.fg3_s2b.is_file() else None,
                "ringexo_dev04": str(rx_dev04),
                "ringexo_tag": rx_tag,
                "subdag_dev04": str(args.subdag_dev04) if subdag_active else None,
            },
            "base_diagnostics": {
                "pure_spectral_cv2": pure_sum_base,
                "enveda_stereo_suppression": {"cv2": stereo_base_cv2, "sp": stereo_base_sp},
            },
            "best_gslot_arm": best_gslot_arm,
            "best_gslot_split": best_gslot_split,
            "enveda_flips_gslot35": env_flips,
            "arms": arm_reports,
            "step_b_unseen": step_b_unseen,
            "w25a_glacier_slot": w25a_report,
            "official_judge": judge_reports,
            "part2_mass_vnp_c1": part2_res,
            "boardsim_ac": bs_obj,
        }
        tmp = args.out_json.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(args.out_json)
        return payload

    _save({})
    _log(f"Saved pre-boardsim checkpoint JSON to {args.out_json}")

    # 8. Fast Exact Coupled `boardsim_ac dev_2_3` (`KEEP1 r2r3_t30_k25` ONLY!)
    bs_res: dict[str, Any] = {}
    if not args.skip_boardsim:
        _log("\n=== SECTION 8: Fast Coupled `boardsim_ac dev_2_3` (`In-DB` + Stacked `KEEP1 r2r3_t30_k25`, `sufmax2` RETIRED!) ===")
        bs_names = [
            "base_0501",
            "cv2_w29a_s15_nn_018",
            "cv2_split_s2a_018__rx_nl_018",
            "gslot_rx_ent_nak_0.35",
            "gslot_split_s2a_ent_0.35__rx_ent_0.35",
            "oof_gslot_2way_s2a_plus_rx_nl",
        ]
        # Auto-add best SubDAG-512 `glacier_slot` arm if active!
        sd_gslot_cands = [k for k in arm_reports if ("sd_" in k) and arm_reports[k]["target"] == "glacier_slot" and arm_reports[k]["passes_env_tb_nonneg"]]
        if sd_gslot_cands:
            best_sd_gslot = max(sd_gslot_cands, key=lambda k: arm_reports[k]["quick_noref_vs_base"]["dev04_all"])
            if best_sd_gslot not in bs_names:
                bs_names.append(best_sd_gslot)
        for extra_k in (best_gslot_split, best_gslot_arm):
            if extra_k and extra_k not in bs_names:
                bs_names.append(extra_k)
        bs_arms = {k: arm_sps_cache[k] for k in bs_names if k in arm_sps_cache}
        bs_res = _run_fast_boardsim_eval(ctx, bs_arms, n_boot=args.n_boot)
        for sec in ("in_db", "stacked_u3b2_keep1_r2r3_t30"):
            _log(f"  --- boardsim_ac {sec} ---")
            for k, v in bs_res[sec].items():
                p2_s = f" p2={v['probe2_honest_m7']:.5f}" if "probe2_honest_m7" in v else ""
                d_c1 = v["by_stratum_delta"].get("Class1_twins", 0.0)
                d_c2a = v["by_stratum_delta"].get("Class2A_coconut", 0.0)
                d_c2b = v["by_stratum_delta"].get("Class2B_unannot", 0.0)
                d_c3a = v["by_stratum_delta"].get("Class3A_isomer", v["by_stratum_delta"].get("Class3A_reach_iso", 0.0))
                c3a_ci = v["by_stratum_ci95"].get("Class3A_isomer", v["by_stratum_ci95"].get("Class3A_reach_iso", [0.0, 0.0]))
                _log(
                    f"    {k:42s} | m7={v['m7_canon']:.5f} ({v['m7_delta_vs_base0501']:+.5f}){p2_s} | "
                    f"C1={d_c1:+.5f} C2A={d_c2a:+.5f} C2B={d_c2b:+.5f} C3A={d_c3a:+.5f} [{c3a_ci[0]:+.5f},{c3a_ci[1]:+.5f}]"
                )

    final_payload = _save(bs_res)
    _log(f"\nSaved {args.out_json} in {final_payload['elapsed_seconds']:.1f}s (best_gslot_arm={best_gslot_arm}, best_gslot_split={best_gslot_split})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
