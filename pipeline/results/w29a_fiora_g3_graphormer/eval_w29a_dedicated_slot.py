#!/usr/bin/env python3
"""Task 1 (0.0 CU): Dedicated combiner_v2 / post-AnaCross slot OOF & 2-mol Enveda diagnostic on ep16.

Uses already-scored `ep16` `dev04_scores_full_best.parquet` on `base_0501` (PRIMARY) and `w22b`:
  1. Diagnoses the exact Enveda molecules that flipped in Stage-1 (`ev-21f19b59fd495382`,
     `ev-680e20d354e0c5c1`, `ev-2c63aaa449f552c1`): adducts, exact mass, library status,
     GLACIER / FIORA v2 / FIORA-G3 ranks, raw scores, z-scores, and rival margins.
  2. Tests dedicated `FIORA-G3` channel integration at strict `stdR == 1.0`, `0%` prior
     shrinkage, `weight >= 0`, with nested 5-fold OOF on `base_0501` (PRIMARY) & `w22b`:
       - Option (a): Dedicated 5th channel inside `combiner_v2` (`(1 - w) * z(cv2_0501) + w * z(fg3)`,
         rescaled to exact `(mean, std)` of `cv2_0501`, keeping `GLACIER v2` and `FIORA v2` intact).
       - Option (b): Post-`combiner_v2` / post-`F7-AnaCross` (pre-BDN) additive `FIORA-G3` (`stdR == 1.0`).
       - Option (c): Adduct-aware routing (`[M+Na]+`/`[M+K]+` routed to `FIORA v2`, all other adducts
         to `FIORA-G3`) across forward-slot, Option (a), and Option (b) to quantify exact `[M+Na]+/[M+K]+` impact.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.evaluation.orthogonal_scorecard import DEV_FOLDS  # noqa: E402
from pipeline.isomer_rank import combiner as rank_combiner  # noqa: E402
from pipeline.isomer_rank import spectral_combiner_v2 as scv2  # noqa: E402
from pipeline.orth_anacross import prod_scorer as PS  # noqa: E402
from pipeline.paths import OUT  # noqa: E402
from pipeline.results.w29a_fiora_g3_graphormer import eval_w29a_stage1 as S1  # noqa: E402
from pipeline.subformula_ranker import scorer as SR_SCORER  # noqa: E402

OPT_A_WEIGHTS: tuple[float, ...] = (0.0, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.22, 0.25)
OPT_B_WEIGHTS: tuple[float, ...] = (0.0, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35)
DIAG_MIDS: tuple[str, ...] = ("ev-21f19b59fd495382", "ev-680e20d354e0c5c1", "ev-2c63aaa449f552c1")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def blend_variance_locked_channel(
    base_vec: np.ndarray,
    add_vec: np.ndarray,
    s_mol: np.ndarray,
    n_mol: int,
    *,
    w_add: float,
    mol_active_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Per-molecule variance-locked (`stdR == 1.0`, `0%` prior shrinkage, `w >= 0`) channel blend.

    For every active molecule with finite `base_vec` (`sd_b > 1e-12`) and finite `add_vec` (`sd_a > 1e-12`):
      `comb = (1 - w_add) * z(base_vec) + w_add * z(add_vec)`
      rescaled to exact `(mean(base_vec), std(base_vec))`.
    """
    w = float(w_add)
    if w < 0.0 or w > 1.0:
        raise ValueError(f"w_add must be in [0, 1], got {w}")
    out = np.asarray(base_vec, dtype=np.float64).copy()
    stats = {"n_blended": 0, "n_skipped": 0, "max_std_err": 0.0, "max_mean_err": 0.0}
    if w <= 0.0:
        return out, stats

    add = np.asarray(add_vec, dtype=np.float64)
    order = np.argsort(s_mol, kind="mergesort")
    m_sorted = s_mol[order]
    starts = np.searchsorted(m_sorted, np.arange(n_mol))
    ends = np.r_[starts[1:], len(m_sorted)]

    for mi in range(n_mol):
        if mol_active_mask is not None and not bool(mol_active_mask[mi]):
            stats["n_skipped"] += 1
            continue
        a, b = int(starts[mi]), int(ends[mi])
        if b - a < 2:
            stats["n_skipped"] += 1
            continue
        rows = order[a:b]
        bv = out[rows]
        av = add[rows]
        bf = np.isfinite(bv)
        af = np.isfinite(av)
        if bf.sum() < 2 or af.sum() < 2:
            stats["n_skipped"] += 1
            continue
        mu_b = float(np.nanmean(bv))
        sd_b = float(np.nanstd(bv))
        sd_a = float(np.nanstd(av))
        if sd_b <= 1e-12 or sd_a <= 1e-12:
            stats["n_skipped"] += 1
            continue
        b_fill = np.where(bf, bv, float(np.nanmin(bv[bf])))
        a_fill = np.where(af, av, float(np.nanmin(av[af])))
        comb = (1.0 - w) * S1._zscore_1d(b_fill) + w * S1._zscore_1d(a_fill)
        sd_c = float(np.std(comb))
        if sd_c <= 1e-12:
            stats["n_skipped"] += 1
            continue
        new_v = mu_b + (comb - float(np.mean(comb))) * (sd_b / sd_c)
        out[rows] = new_v
        stats["n_blended"] += 1
        stats["max_std_err"] = max(stats["max_std_err"], abs(float(np.std(new_v)) - sd_b))
        stats["max_mean_err"] = max(stats["max_mean_err"], abs(float(np.mean(new_v)) - mu_b))
    return out, stats


def diagnose_enveda_flips(
    ctx: dict[str, Any],
    fg3_cols: dict[str, np.ndarray],
    sp_base: np.ndarray,
    sp_3way: np.ndarray,
) -> dict[str, Any]:
    """Full molecule-level forensic trace of the Enveda flips."""
    mols = ctx["mols"]
    sl_full = ctx["sl_full"]
    fiora_u16 = ctx["w18b_cols"]["fiora_u16_hybrid"]
    g2_bf = ctx["g2_bf"]

    out: dict[str, Any] = {}
    for mid in DIAG_MIDS:
        m_rows = mols[mols["molecule_id"].astype(str) == mid]
        if m_rows.empty:
            continue
        mr = m_rows.iloc[0]
        mi = int(mr["mol_idx"])
        g_idx = np.flatnonzero(ctx["s_mol"] == mi)
        g = sl_full.iloc[g_idx].copy()
        g["g2_bf"] = g2_bf[g_idx]
        g["fiora_v2"] = fiora_u16[g_idx]
        g["fg3_hyb"] = fg3_cols["fg3_u16_hybrid"][g_idx]
        g["fg3_ent"] = fg3_cols["fg3_u16_entropy"][g_idx]
        g["sp_base"] = sp_base[g_idx]
        g["sp_3way"] = sp_3way[g_idx]
        g["tot_base_nolib"] = (
            np.nan_to_num(g["prior"].to_numpy(float), nan=0.0)
            + float(rank_combiner.resolve(J.ENS4_WEIGHT_SET)["a"]) * np.nan_to_num(g["formula_llr_fix3"].to_numpy(float), nan=0.0)
            + ctx["fla_sl"][g_idx]
            + g["sp_base"].to_numpy(float)
        )
        g["tot_3way_nolib"] = g["tot_base_nolib"] - g["sp_base"] + g["sp_3way"]

        ans_mask = g["is_answer"].to_numpy(dtype=bool)
        if not ans_mask.any():
            continue
        ans_pos = int(np.flatnonzero(ans_mask)[0])

        def _col_stats(col: str) -> dict[str, Any]:
            vals = np.nan_to_num(g[col].to_numpy(float), nan=-1e9)
            rk = float(S1._rank_of(vals, ans_mask))
            z = S1._zscore_1d(np.nan_to_num(g[col].to_numpy(float), nan=0.0))
            top_i = int(np.argmax(vals))
            return {
                "ans_rank": rk,
                "ans_val": round(float(vals[ans_pos]), 5),
                "ans_z": round(float(z[ans_pos]), 4),
                "top1_val": round(float(vals[top_i]), 5),
                "top1_is_ans": bool(top_i == ans_pos),
                "top1_key": str(g["key"].iloc[top_i]),
                "margin_ans_minus_top1": round(float(vals[ans_pos] - vals[top_i]), 5),
            }

        # Top 5 candidates under tot_3way_nolib
        top5_idx = np.argsort(-g["tot_3way_nolib"].to_numpy(float))[:5]
        top5 = []
        for idx_i in top5_idx:
            top5.append({
                "key": str(g["key"].iloc[idx_i]),
                "is_answer": bool(g["is_answer"].iloc[idx_i]),
                "formula_rank": int(g["formula_rank"].iloc[idx_i]),
                "prior": round(float(g["prior"].iloc[idx_i]), 4),
                "g2_bf": round(float(g["g2_bf"].iloc[idx_i]), 4),
                "fiora_v2": round(float(g["fiora_v2"].iloc[idx_i]), 4),
                "fg3_hyb": round(float(g["fg3_hyb"].iloc[idx_i]), 4),
                "fg3_ent": round(float(g["fg3_ent"].iloc[idx_i]), 4),
                "tot_base_nolib": round(float(g["tot_base_nolib"].iloc[idx_i]), 4),
                "tot_3way_nolib": round(float(g["tot_3way_nolib"].iloc[idx_i]), 4),
            })

        out[mid] = {
            "dataset": str(mr["dataset"]),
            "fold": str(mr["fold"]),
            "adducts_csv": str(mr["adducts_csv"]),
            "polarity": str(mr["polarity"]),
            "has_na_k": bool(mr["has_na_k"]),
            "has_formate_cl": bool(mr["has_formate_cl"]),
            "pubchem_only": bool(mr["pubchem_only"]),
            "neutral_mass": round(float(mr["neutral_mass"]), 3),
            "n_spectra": int(mr["n_spectra"]),
            "n_shortlist": int(len(g)),
            "signals": {
                c: _col_stats(c)
                for c in ("prior", "g2_bf", "fiora_v2", "fg3_hyb", "fg3_ent", "sp_base", "sp_3way", "tot_base_nolib", "tot_3way_nolib")
            },
            "top5_under_3way_nolib": top5,
        }
    return out


def _eval_grid_with_oof(
    runs: dict[str, dict[str, dict[str, np.ndarray]]],
    spec_runs: dict[str, np.ndarray],
    bstats_map: dict[str, dict[str, Any]],
    base_res: dict[str, dict[str, np.ndarray]],
    base_spec_rr: np.ndarray,
    folds: np.ndarray,
    slices: dict[str, np.ndarray],
    n_mol: int,
) -> dict[str, Any]:
    grid_out: dict[str, Any] = {}
    for tag, res_w in runs.items():
        grid_out[tag] = {
            "stdR_max_std_err": bstats_map[tag]["max_std_err"],
            "stdR_max_mean_err": bstats_map[tag]["max_mean_err"],
            "pure_spectral_no_prior": {
                sl: S1.paired_ci(spec_runs[tag], base_spec_rr, m) for sl, m in slices.items()
            },
            "stack_0501": {
                mode: {sl: S1.paired_ci(res_w["stack_0501"][mode], base_res["stack_0501"][mode], m) for sl, m in slices.items()}
                for mode in ("noref", "twins", "nolib")
            },
            "stack_w22b": {
                mode: {sl: S1.paired_ci(res_w["stack_w22b"][mode], base_res["stack_w22b"][mode], m) for sl, m in slices.items()}
                for mode in ("noref", "twins", "nolib")
            },
        }
    oof_out = S1._nested_oof_select(runs, base_res, folds, slices, n_mol)
    return {"grid": grid_out, "nested_5fold_oof": oof_out}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Task 1: Dedicated combiner_v2 / post-AnaCross slot OOF & Enveda flip diagnostic.")
    ap.add_argument("--w29a-scores", type=Path, default=OUT / "w29a_fiora_g3_graphormer" / "colab_out" / "full" / "dev04_scores_full_best.parquet")
    ap.add_argument("--out-json", type=Path, default=Path(__file__).resolve().parent / "eval_dedicated_slot_report.json")
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    ctx = S1.load_stack_context(
        up16_pack_dir=S1.DEFAULT_UP16_PACK,
        up16_scored_dir=S1.DEFAULT_UP16_SCORED,
        w18b_scores_pq=S1.DEFAULT_W18B_SCORES,
    )
    slices = ctx["slices"]
    folds = ctx["folds"]
    n_mol = ctx["n_mol"]
    s_mol = ctx["s_mol"]
    sl_full = ctx["sl_full"]
    n_cands = len(sl_full)

    fiora_u16 = ctx["w18b_cols"]["fiora_u16_hybrid"]
    fg3_cols = ctx["align_parquet"](args.w29a_scores, "fg3_")
    fg3_cols["fg3_u16_hyb_ent_mix"] = 0.5 * fg3_cols["fg3_u16_hybrid"] + 0.5 * fg3_cols["fg3_u16_entropy"]

    # Reconstruct exact intermediate stages of `base_0501` so Option (a) & Option (b) stay 100% exact!
    cv2_ship, _ = scv2.load_config(ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json")
    w_ship = rank_combiner.resolve(J.ENS4_WEIGHT_SET)
    b_w, c_w = float(w_ship["b"]), float(w_ship["c"])
    regimes = ctx["mols"]["regime"].astype(str).tolist()
    fla_sl = ctx["fla_sl"]

    # Load per-scan cached signals once via S1 helper's exact `build_sp_forward` vs intermediate `cv2_0501`:
    # We compute `sp_base` directly, and reconstruct `cv2_0501`, `zh2`, `zh1`, `ana_pot`, `ana_cov` identically.
    up16_pack_dir = S1.DEFAULT_UP16_PACK
    up16_scored_dir = S1.DEFAULT_UP16_SCORED
    from pipeline.isomer_rank import scorers as rank_scorers
    from pipeline.results.w15_ma1a_combiner_v2.eval_ma1a_combiner_v2 import _zscore_per_mol
    from pipeline.results.w18_c2a_full16_w13c1.eval_up16_pooling import (
        PoolPolicy,
        pool_per_scan_scores,
        reconstruct_anacross_per_scan,
    )
    scans_df = pd.read_parquet(up16_pack_dir / "up16_scans_meta.parquet").sort_values("scan_global_id").reset_index(drop=True)
    pidx = pd.read_parquet(up16_scored_dir / "pair_index.parquet")
    ps_e4 = pd.read_parquet(up16_scored_dir / "per_scan_ens4.parquet")
    ps_fl = pd.read_parquet(up16_scored_dir / "per_scan_flare.parquet")
    ps_w13 = pd.read_parquet(up16_scored_dir / "per_scan_w13c1.parquet")
    ana_arr, _ = reconstruct_anacross_per_scan(up16_pack_dir, up16_scored_dir, pidx)
    ana_arr = ana_arr.astype(np.float64)

    sl_by_mol = {
        int(mi): g["cand_row_idx"].to_numpy(np.int32)
        for mi, g in sl_full.sort_values(["mol_idx", "cand_row_idx"]).groupby("mol_idx", sort=True)
    }
    sc_by_mol = {
        int(mi): g["scan_global_id"].to_numpy(np.int32)
        for mi, g in scans_df.sort_values(["mol_idx", "scan_idx"]).groupby("mol_idx", sort=True)
    }
    mol_slices, cur = [], 0
    for mi in sorted(set(sl_by_mol) & set(sc_by_mol)):
        c_rows, sgids = sl_by_mol[mi], sc_by_mol[mi]
        mol_slices.append((mi, cur, len(c_rows), c_rows, sgids))
        cur += len(sgids) * len(c_rows)

    P = {
        "fe": PoolPolicy("fe", adduct_tier="formate_equal"),
        "l10": PoolPolicy("l10", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.10),
        "l15": PoolPolicy("l15", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.15),
        "l100": PoolPolicy("l100", adduct_tier="formate_equal", agg_mode="lse", lse_tau=1.00),
    }
    rk_v = rank_scorers.combine_checkpoint_cosines(
        [pool_per_scan_scores(ps_e4[k].to_numpy(np.float64), scans_df, mol_slices, n_cands, P["l10"]) for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")],
        s_mol, mode="zscore_mean",
    )
    f1_v = pool_per_scan_scores(ps_fl["flare_v1"].to_numpy(np.float64), scans_df, mol_slices, n_cands, P["l15"])
    f2_v = pool_per_scan_scores(ps_fl["flare_v2"].to_numpy(np.float64), scans_df, mol_slices, n_cands, P["l10"])
    wh2 = pool_per_scan_scores(ps_w13["w13_h2"].to_numpy(np.float64), scans_df, mol_slices, n_cands, P["fe"])
    wh1 = pool_per_scan_scores(ps_w13["w13_h1"].to_numpy(np.float64), scans_df, mol_slices, n_cands, P["fe"])
    ana_v = pool_per_scan_scores(ana_arr, scans_df, mol_slices, n_cands, P["l100"])
    zh2 = _zscore_per_mol(wh2, s_mol, n_mol)
    zh1 = _zscore_per_mol(wh1, s_mol, n_mol)
    ana_cov = np.isfinite(ana_v)
    ana_pot = np.where(ana_cov, ana_v, 0.0)
    ic_sl = sl_full["iceberg_hybrid"].to_numpy(dtype=np.float64)

    g2_0501, _ = S1.blend_three_forward_into_glacier_slot(
        ctx["g2_v"], fiora_u16, None, s_mol, n_mol, w_fiora=0.14, w_fg3=0.0, fill_na_k=True
    )
    base_anchor = b_w * np.nan_to_num(rk_v, nan=0.0) + np.where(np.isfinite(g2_0501), c_w * g2_0501, 0.0)
    cv2_0501, _ = scv2.apply_combiner(
        cv2_ship, s_mol, np.arange(n_cands, dtype=np.int64), n_mol,
        {"ranker": rk_v, "glacier": g2_0501, "flare_v1": f1_v, "flare_v2": f2_v, "iceberg": ic_sl},
        base_anchor, regimes,
    )
    sp_w13_base, _ = SR_SCORER.apply_variance_locked_blend(cv2_0501, zh2, zh1, s_mol, n_mol, weight=0.015, h1_frac=0.25)
    sp_tot_base, _ = PS.blend(sp_w13_base + fla_sl, ana_pot, s_mol, 0.25, mode="raw", covered=ana_cov)
    sp_base = sp_tot_base - fla_sl

    # Sanity check exact parity vs S1.build_sp_forward
    sp_base_ref, _ = ctx["build_sp_forward"](fiora_u16, None, w_fiora=0.14, w_fg3=0.0)
    max_parity_err = float(np.max(np.abs(sp_base - sp_base_ref)))
    assert max_parity_err < 1e-12, f"Baseline parity mismatch: {max_parity_err}"
    _log(f"Verified exact intermediate base_0501 reconstruction (max_err={max_parity_err:.2e})")

    base_res = ctx["eval_sp_stacks"](sp_base)
    base_spec_rr, _ = S1.compute_standalone_mrr(sl_full, sp_tot_base, n_mol)
    _log(
        f"Baseline 0.501 noref: Enveda={base_res['stack_0501']['noref'][slices['enveda_168']].mean():.5f} "
        f"TIMS={base_res['stack_0501']['noref'][slices['timsbench_17']].mean():.5f} "
        f"PubNP={base_res['stack_0501']['noref'][slices['public_np']].mean():.5f} "
        f"GNPS={base_res['stack_0501']['noref'][slices['gnps_timstof']].mean():.5f}"
    )

    # ---- 1. Forensic Diagnosis of the Enveda Flips ----
    sp_3way_ref, _ = ctx["build_sp_forward"](fiora_u16, fg3_cols["fg3_u16_entropy"], w_fiora=0.07, w_fg3=0.21)
    flip_diag = diagnose_enveda_flips(ctx, fg3_cols, sp_base, sp_3way_ref)
    _log(f"Diagnosed {len(flip_diag)} Enveda flip molecules")

    # ---- 2. Option (a): Dedicated 5th channel inside combiner_v2 (stdR == 1.0, 0% shrinkage) ----
    opt_a: dict[str, Any] = {}
    for sig in ("fg3_u16_entropy", "fg3_u16_hybrid", "fg3_u16_hyb_ent_mix"):
        fg3_arr = fg3_cols[sig]
        runs, spec_runs, bstats_map = {}, {}, {}
        for w in OPT_A_WEIGHTS:
            tag = f"w_{w:.2f}"
            cv2_w, bst = blend_variance_locked_channel(cv2_0501, fg3_arr, s_mol, n_mol, w_add=w)
            sp_w13_w, _ = SR_SCORER.apply_variance_locked_blend(cv2_w, zh2, zh1, s_mol, n_mol, weight=0.015, h1_frac=0.25)
            sp_tot_w, _ = PS.blend(sp_w13_w + fla_sl, ana_pot, s_mol, 0.25, mode="raw", covered=ana_cov)
            sp_w = sp_tot_w - fla_sl
            runs[tag] = ctx["eval_sp_stacks"](sp_w)
            spec_runs[tag], _ = S1.compute_standalone_mrr(sl_full, sp_tot_w, n_mol)
            bstats_map[tag] = bst
        opt_a[sig] = _eval_grid_with_oof(runs, spec_runs, bstats_map, base_res, base_spec_rr, folds, slices, n_mol)
        _log(f"Finished Option (a) dedicated combiner_v2 sweep for {sig}")

    # ---- 3. Option (b): Post-combiner_v2 / Post-AnaCross (pre-BDN) additive FIORA-G3 (stdR == 1.0) ----
    opt_b: dict[str, Any] = {}
    for sig in ("fg3_u16_entropy", "fg3_u16_hybrid", "fg3_u16_hyb_ent_mix"):
        fg3_arr = fg3_cols[sig]
        runs, spec_runs, bstats_map = {}, {}, {}
        for w in OPT_B_WEIGHTS:
            tag = f"w_{w:.2f}"
            sp_tot_w, bst = blend_variance_locked_channel(sp_tot_base, fg3_arr, s_mol, n_mol, w_add=w)
            sp_w = sp_tot_w - fla_sl
            runs[tag] = ctx["eval_sp_stacks"](sp_w)
            spec_runs[tag], _ = S1.compute_standalone_mrr(sl_full, sp_tot_w, n_mol)
            bstats_map[tag] = bst
        opt_b[sig] = _eval_grid_with_oof(runs, spec_runs, bstats_map, base_res, base_spec_rr, folds, slices, n_mol)
        _log(f"Finished Option (b) post-AnaCross additive sweep for {sig}")

    # ---- 4. Option (c): Adduct-aware routing check ([M+Na]+/[M+K]+ -> FIORA v2, others -> FIORA-G3) ----
    has_na_k_mol = ctx["mols"]["has_na_k"].fillna(False).to_numpy(dtype=bool)
    non_nak_mol = ~has_na_k_mol
    row_has_na_k = has_na_k_mol[s_mol]

    opt_c: dict[str, Any] = {
        "n_has_na_k_mols": int(has_na_k_mol.sum()),
        "n_enveda_has_na_k_mols": int((has_na_k_mol & slices["enveda_168"]).sum()),
        "configs": {},
    }
    for sig in ("fg3_u16_entropy", "fg3_u16_hybrid"):
        fg3_arr = fg3_cols[sig]
        routed_sig = np.where(row_has_na_k, fiora_u16, fg3_arr)
        # c1: Standalone routed vs unrouted
        rr_raw, _ = S1.compute_standalone_mrr(sl_full, fg3_arr, n_mol)
        rr_rtd, _ = S1.compute_standalone_mrr(sl_full, routed_sig, n_mol)
        opt_c["configs"][f"standalone_{sig}_routed_vs_raw"] = {
            sl: S1.paired_ci(rr_rtd, rr_raw, m) for sl, m in slices.items()
        }
        # c2: Replace FIORA in GLACIER slot (`w3=0.20`, `0.32`) with Na/K routed to FIORA v2
        for w3 in (0.14, 0.20, 0.32):
            sp_r, bst_r = ctx["build_sp_forward"](None, routed_sig, w_fiora=0.0, w_fg3=w3)
            res_r = ctx["eval_sp_stacks"](sp_r)
            spec_r, _ = S1.compute_standalone_mrr(sl_full, sp_r + fla_sl, n_mol)
            opt_c["configs"][f"replace_routed_{sig}_w{w3:.2f}"] = {
                "stdR_max_std_err": bst_r["max_std_err"],
                "pure_spectral_no_prior": {sl: S1.paired_ci(spec_r, base_spec_rr, m) for sl, m in slices.items()},
                "stack_0501_noref": {sl: S1.paired_ci(res_r["stack_0501"]["noref"], base_res["stack_0501"]["noref"], m) for sl, m in slices.items()},
                "stack_0501_nolib": {sl: S1.paired_ci(res_r["stack_0501"]["nolib"], base_res["stack_0501"]["nolib"], m) for sl, m in slices.items()},
            }
        # c3: Option (a) dedicated 5th channel (`w=0.10`, `0.15`, `0.20`) active ONLY on non-Na/K mols
        for w in (0.08, 0.12, 0.18):
            cv2_r, bst_r = blend_variance_locked_channel(
                cv2_0501, fg3_arr, s_mol, n_mol, w_add=w, mol_active_mask=non_nak_mol
            )
            sp_w13_r, _ = SR_SCORER.apply_variance_locked_blend(cv2_r, zh2, zh1, s_mol, n_mol, weight=0.015, h1_frac=0.25)
            sp_tot_r, _ = PS.blend(sp_w13_r + fla_sl, ana_pot, s_mol, 0.25, mode="raw", covered=ana_cov)
            res_r = ctx["eval_sp_stacks"](sp_tot_r - fla_sl)
            spec_r, _ = S1.compute_standalone_mrr(sl_full, sp_tot_r, n_mol)
            opt_c["configs"][f"opt_a_non_nak_{sig}_w{w:.2f}"] = {
                "stdR_max_std_err": bst_r["max_std_err"],
                "pure_spectral_no_prior": {sl: S1.paired_ci(spec_r, base_spec_rr, m) for sl, m in slices.items()},
                "stack_0501_noref": {sl: S1.paired_ci(res_r["stack_0501"]["noref"], base_res["stack_0501"]["noref"], m) for sl, m in slices.items()},
                "stack_0501_nolib": {sl: S1.paired_ci(res_r["stack_0501"]["nolib"], base_res["stack_0501"]["nolib"], m) for sl, m in slices.items()},
            }
        # c4: Option (b) post-AnaCross (`w=0.10`, `0.15`, `0.20`) active ONLY on non-Na/K mols
        for w in (0.10, 0.15, 0.20):
            sp_tot_r, bst_r = blend_variance_locked_channel(
                sp_tot_base, fg3_arr, s_mol, n_mol, w_add=w, mol_active_mask=non_nak_mol
            )
            res_r = ctx["eval_sp_stacks"](sp_tot_r - fla_sl)
            spec_r, _ = S1.compute_standalone_mrr(sl_full, sp_tot_r, n_mol)
            opt_c["configs"][f"opt_b_non_nak_{sig}_w{w:.2f}"] = {
                "stdR_max_std_err": bst_r["max_std_err"],
                "pure_spectral_no_prior": {sl: S1.paired_ci(spec_r, base_spec_rr, m) for sl, m in slices.items()},
                "stack_0501_noref": {sl: S1.paired_ci(res_r["stack_0501"]["noref"], base_res["stack_0501"]["noref"], m) for sl, m in slices.items()},
                "stack_0501_nolib": {sl: S1.paired_ci(res_r["stack_0501"]["nolib"], base_res["stack_0501"]["nolib"], m) for sl, m in slices.items()},
            }

    report = {
        "schema_version": "w29a_dedicated_slot_eval/v1",
        "w29a_scores": str(args.w29a_scores),
        "base_parity_max_err": max_parity_err,
        "enveda_flip_diagnostics": flip_diag,
        "option_a_dedicated_combiner_v2": opt_a,
        "option_b_post_anacross_additive": opt_b,
        "option_c_adduct_routed_na_k": opt_c,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    _log(f"Wrote dedicated-slot evaluation report to {args.out_json} in {report['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
