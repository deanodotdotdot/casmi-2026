#!/usr/bin/env python3
"""Wave 35A (`SubDAG-512` Ep 16) — Fast 0-CU Forward-Slot (`glacier`-slot) &
Pooled-Dedicated-Slot 5-Way `combiner_v2` Integration Audit.

Tests TWO cleaner variance-locked (`stdR == 1.0`, `0%` prior shrinkage, `w >= 0`)
integration mechanisms that avoid triple sequential post-`cv2` dilution:
  A. Inside the `glacier` forward slot BEFORE `combiner_v2` (`0%` dilution of
     `ranker`, `FLARE v1/v2`, `ICEBERG`, `AnaCross`, `W13-C1`), including
     `has_na_k` (`[M+Na]+`/`[M+K]+`) backfill where `GLACIER v2` is NaN!
  B. Single pooled post-`cv2` multi-forward channel (`cv2_0501 + w * z(multi-fwd)`)
     comparing 3-way (`FG3`), 4-way (`FG3+RX`), and 5-way (`FG3+RX+SubDAG`),
     plus nested 5-fold OOF selection over `SubDAG` share `alpha in [0, 0.5]`.

Zero GPU compute (`0.0 CU`), zero CASMI reads, zero `sealed_1_3` reads, zero production edits.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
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
from pipeline.isomer_rank import scorers as rank_scorers  # noqa: E402
from pipeline.isomer_rank import spectral_combiner_v2 as scv2  # noqa: E402
from pipeline.orth_anacross import prod_scorer as PS  # noqa: E402
from pipeline.paths import OUT  # noqa: E402
from pipeline.results.w15_ma1a_combiner_v2.eval_ma1a_combiner_v2 import _zscore_per_mol  # noqa: E402
from pipeline.results.w18_c2a_full16_w13c1.eval_up16_pooling import (  # noqa: E402
    PoolPolicy,
    pool_per_scan_scores,
    reconstruct_anacross_per_scan,
)
from pipeline.results.w29a_fiora_g3_graphormer import eval_w29a_stage1 as W29  # noqa: E402
from pipeline.subformula_ranker import scorer as SR_SCORER  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
FULL_DIR = OUT / "w35a_subdag_fwd_v5" / "colab_out" / "full"
DEFAULT_SUBDAG_SCORES = FULL_DIR / "dev04_scores_full.parquet"
DEFAULT_FG3_S15 = Path(
    "/home/dean/mass-spec-w29a-fiora-g3-graphormer/build/w29a_fiora_g3_graphormer/colab_out_s15_s2/stage15/dev04_scores_full_s15.parquet"
)
DEFAULT_RX_S15 = Path(
    "/home/dean/mass-spec-w31a-ringexo-fwd-v4/build/w31a_ringexo_fwd_v4/colab_out_s15/stage15/dev04_scores_full_s15.parquet"
)
DEFAULT_OUT = RES_DIR / "eval_w35a_fwd_slot_report.json"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _z1d(x: np.ndarray) -> np.ndarray:
    s = float(np.std(x))
    return (x - float(np.mean(x))) / s if s > 1e-12 else np.zeros_like(x)


def _paired_ci(a: np.ndarray, b: np.ndarray, mask: np.ndarray, n_boot: int = 10000, seed: int = 20261214) -> dict[str, Any]:
    diff = np.asarray(a[mask] - b[mask], dtype=np.float64)
    n = int(diff.size)
    if n == 0:
        return {"n": 0, "delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "ci_pos": False}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": n,
        "cand": round(float(a[mask].mean()), 5),
        "ref": round(float(b[mask].mean()), 5),
        "delta": round(float(diff.mean()), 5),
        "ci_lo": round(float(lo), 5),
        "ci_hi": round(float(hi), 5),
        "ci_pos": bool(lo > 0.0),
    }


def blend_multi_forward_into_glacier_slot(
    glacier_scores: np.ndarray,
    extra_models: list[tuple[np.ndarray, float, float]],  # (scores, w_non_nak, w_nak_backfill)
    s_mol: np.ndarray,
    n_mol: int,
    *,
    fiora_ref_for_nak_scale: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Variance-locked (`stdR == 1.0`, `0%` prior shrinkage, `w >= 0`) N-way forward-slot blend.

    - When GLACIER v2 is finite (`sd_g > 1e-12`): combines `w_g * z(GLACIER) + sum_i w_i * z(M_i)`
      with `w_g = 1 - sum_i w_i >= 0` and rescales to exact original `(mean_g, sd_g)` of GLACIER v2.
    - When GLACIER v2 is absent (`[M+Na]+`/`[M+K]+`): combines `sum_i w_nak_i * z(M_i)` normalized
      over available models and rescales to exact `(mean_fiora, sd_fiora)` of FIORA v2.
    """
    w_sum = sum(float(w) for _, w, _ in extra_models)
    assert all(w >= 0.0 and wnk >= 0.0 for _, w, wnk in extra_models)
    assert w_sum <= 1.0 + 1e-9

    out = np.asarray(glacier_scores, dtype=np.float64).copy()
    fi_ref = np.asarray(fiora_ref_for_nak_scale, dtype=np.float64)
    arrs = [np.asarray(a, dtype=np.float64) for a, _, _ in extra_models]
    ws_main = [float(w) for _, w, _ in extra_models]
    ws_nak = [float(wnk) for _, _, wnk in extra_models]

    order = np.argsort(s_mol, kind="mergesort")
    m_sorted = s_mol[order]
    starts = np.searchsorted(m_sorted, np.arange(n_mol))
    ends = np.r_[starts[1:], len(m_sorted)]

    stats = {"n_blended": 0, "n_backfilled": 0, "max_std_err": 0.0, "max_mean_err": 0.0}
    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        if b - a < 2:
            continue
        rows = order[a:b]
        gv = out[rows]
        g_fin = np.isfinite(gv)
        has_g = (g_fin.sum() >= 2) and (float(np.nanstd(gv)) > 1e-12)

        if has_g:
            mu_g = float(np.nanmean(gv))
            sd_g = float(np.nanstd(gv))
            g_fill = np.where(g_fin, gv, float(np.nanmin(gv[g_fin])))
            zg = _z1d(g_fill)

            w_used = 0.0
            extra_sum = np.zeros_like(zg)
            for arr, w in zip(arrs, ws_main):
                if w <= 0.0:
                    continue
                v = arr[rows]
                fin = np.isfinite(v)
                if fin.sum() >= 2 and float(np.nanstd(v)) > 1e-12:
                    v_fill = np.where(fin, v, float(np.nanmin(v[fin])))
                    extra_sum += w * _z1d(v_fill)
                    w_used += w
            if w_used <= 0.0:
                continue
            wg = max(0.0, 1.0 - w_used)
            comb = wg * zg + extra_sum
            sd_c = float(np.std(comb))
            if sd_c > 1e-12:
                new_v = mu_g + (comb - float(np.mean(comb))) * (sd_g / sd_c)
                out[rows] = new_v
                stats["n_blended"] += 1
                stats["max_std_err"] = max(stats["max_std_err"], abs(float(np.std(new_v)) - sd_g))
                stats["max_mean_err"] = max(stats["max_mean_err"], abs(float(np.mean(new_v)) - mu_g))
        else:
            # Backfill GLACIER-absent Na/K scans
            fv = fi_ref[rows]
            f_fin = np.isfinite(fv)
            has_f = (f_fin.sum() >= 2) and (float(np.nanstd(fv)) > 1e-12)
            comb = np.zeros(b - a, dtype=np.float64)
            w_tot = 0.0
            for arr, wnk in zip(arrs, ws_nak):
                if wnk <= 0.0:
                    continue
                v = arr[rows]
                fin = np.isfinite(v)
                if fin.sum() >= 2 and float(np.nanstd(v)) > 1e-12:
                    v_fill = np.where(fin, v, float(np.nanmin(v[fin])))
                    comb += wnk * _z1d(v_fill)
                    w_tot += wnk
            if w_tot > 0.0:
                sd_c = float(np.std(comb))
                if sd_c > 1e-12 and has_f:
                    mu_f = float(np.nanmean(fv))
                    sd_f = float(np.nanstd(fv))
                    out[rows] = mu_f + (comb - float(np.mean(comb))) * (sd_f / sd_c)
                    stats["n_backfilled"] += 1
                elif has_f:
                    out[rows] = np.where(f_fin, fv, np.nan)
                    stats["n_backfilled"] += 1
    return out, stats


def _blend_per_mol(
    base_vec: np.ndarray,
    add_vec: np.ndarray,
    s_mol: np.ndarray,
    n_mol: int,
    w_by_mol: float | np.ndarray,
    mol_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    out = np.asarray(base_vec, dtype=np.float64).copy()
    w_arr = np.full(n_mol, float(w_by_mol), dtype=np.float64) if np.ndim(w_by_mol) == 0 else np.asarray(w_by_mol, dtype=np.float64)
    assert np.all(w_arr >= 0.0)
    order = np.argsort(s_mol, kind="mergesort")
    m_sorted = s_mol[order]
    starts = np.searchsorted(m_sorted, np.arange(n_mol))
    ends = np.r_[starts[1:], len(m_sorted)]
    max_std_err = 0.0
    for mi in range(n_mol):
        w = float(w_arr[mi])
        if w <= 0.0 or (mol_mask is not None and not bool(mol_mask[mi])):
            continue
        a, b = int(starts[mi]), int(ends[mi])
        if b - a < 2:
            continue
        rows = order[a:b]
        bv = out[rows]
        av = add_vec[rows]
        bf, af = np.isfinite(bv), np.isfinite(av)
        if bf.sum() < 2 or af.sum() < 2:
            continue
        sd_b, sd_a = float(np.nanstd(bv)), float(np.nanstd(av))
        if sd_b <= 1e-12 or sd_a <= 1e-12:
            continue
        mu_b = float(np.nanmean(bv))
        b_fill = np.where(bf, bv, float(np.nanmin(bv[bf])))
        a_fill = np.where(af, av, float(np.nanmin(av[af])))
        comb = (1.0 - w) * _z1d(b_fill) + w * _z1d(a_fill)
        sd_c = float(np.std(comb))
        if sd_c > 1e-12:
            nv = mu_b + (comb - float(np.mean(comb))) * (sd_b / sd_c)
            out[rows] = nv
            max_std_err = max(max_std_err, abs(float(np.std(nv)) - sd_b))
    return out, max_std_err


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    t0 = time.monotonic()

    _log("Loading dev04_cube & all 5 forward models...")
    ctx = W29.load_stack_context(
        up16_pack_dir=W29.DEFAULT_UP16_PACK,
        up16_scored_dir=W29.DEFAULT_UP16_SCORED,
        w18b_scores_pq=W29.DEFAULT_W18B_SCORES,
    )
    sl_full = ctx["sl_full"]
    mols = ctx["mols"]
    s_mol = ctx["s_mol"]
    n_mol = ctx["n_mol"]
    n_cands = len(sl_full)
    folds = mols["fold"].astype(str).to_numpy()
    slices = dict(ctx["slices"])

    fiora_u16 = ctx["w18b_cols"]["fiora_u16_hybrid"]
    fg3_d = ctx["align_parquet"](DEFAULT_FG3_S15, "fg3_")
    rx_d = ctx["align_parquet"](DEFAULT_RX_S15, "ringexo_")
    sd_d = ctx["align_parquet"](DEFAULT_SUBDAG_SCORES, "subdag_")
    fg3_hyb = fg3_d["fg3_u16_hybrid"]
    rx_hyb = rx_d["ringexo_u16_nl_hybrid"]
    rx_ent = rx_d["ringexo_u16_entropy"]
    sd_hyb = sd_d["subdag_u16_hybrid"]
    sd_ent = sd_d["subdag_u16_entropy"]

    cv2_ship, _ = scv2.load_config(ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json")
    w_ship = rank_combiner.resolve(J.ENS4_WEIGHT_SET)
    b_w, c_w = float(w_ship["b"]), float(w_ship["c"])
    regimes = mols["regime"].astype(str).tolist()
    fla_sl = ctx["fla_sl"]

    scans_df = pd.read_parquet(W29.DEFAULT_UP16_PACK / "up16_scans_meta.parquet").sort_values("scan_global_id").reset_index(drop=True)
    nak_scan_mols = set(scans_df[scans_df["adduct"].isin(["[M+Na]+", "[M+K]+"])]["mol_idx"].astype(int).unique().tolist())
    non_nak = np.array([mi not in nak_scan_mols for mi in range(n_mol)], dtype=bool)
    has_nak = ~non_nak
    slices["has_na_k_scans"] = has_nak
    slices["enveda_has_na_k"] = slices["enveda_168"] & has_nak
    slices["enveda_gt500"] = slices["enveda_168"] & (mols["neutral_mass"].to_numpy(np.float64) > 500.0)

    pidx = pd.read_parquet(W29.DEFAULT_UP16_SCORED / "pair_index.parquet")
    ps_e4 = pd.read_parquet(W29.DEFAULT_UP16_SCORED / "per_scan_ens4.parquet")
    ps_fl = pd.read_parquet(W29.DEFAULT_UP16_SCORED / "per_scan_flare.parquet")
    ps_w13 = pd.read_parquet(W29.DEFAULT_UP16_SCORED / "per_scan_w13c1.parquet")
    ana_arr, _ = reconstruct_anacross_per_scan(W29.DEFAULT_UP16_PACK, W29.DEFAULT_UP16_SCORED, pidx)
    ana_arr = ana_arr.astype(np.float64)

    sl_by_mol = {int(mi): g["cand_row_idx"].to_numpy(np.int32) for mi, g in sl_full.sort_values(["mol_idx", "cand_row_idx"]).groupby("mol_idx", sort=True)}
    sc_by_mol = {int(mi): g["scan_global_id"].to_numpy(np.int32) for mi, g in scans_df.sort_values(["mol_idx", "scan_idx"]).groupby("mol_idx", sort=True)}
    mol_slices, cur = [], 0
    for mi in sorted(set(sl_by_mol) & set(sc_by_mol)):
        mol_slices.append((mi, cur, len(sl_by_mol[mi]), sl_by_mol[mi], sc_by_mol[mi]))
        cur += len(sc_by_mol[mi]) * len(sl_by_mol[mi])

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

    def _run_glacier_slot(g_slot: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        anchor = b_w * np.nan_to_num(rk_v, nan=0.0) + np.where(np.isfinite(g_slot), c_w * g_slot, 0.0)
        cv2_v, _ = scv2.apply_combiner(
            cv2_ship, s_mol, np.arange(n_cands, dtype=np.int64), n_mol,
            {"ranker": rk_v, "glacier": g_slot, "flare_v1": f1_v, "flare_v2": f2_v, "iceberg": ic_sl},
            anchor, regimes,
        )
        sp_w13, _ = SR_SCORER.apply_variance_locked_blend(cv2_v, zh2, zh1, s_mol, n_mol, weight=0.015, h1_frac=0.25)
        sp_tot, _ = PS.blend(sp_w13 + fla_sl, ana_pot, s_mol, 0.25, mode="raw", covered=ana_cov)
        sp = sp_tot - fla_sl
        return cv2_v, ctx["eval_sp_stacks"](sp)

    def _eval_cv2(cv2_v: np.ndarray) -> dict[str, Any]:
        sp_w13, _ = SR_SCORER.apply_variance_locked_blend(cv2_v, zh2, zh1, s_mol, n_mol, weight=0.015, h1_frac=0.25)
        sp_tot, _ = PS.blend(sp_w13 + fla_sl, ana_pot, s_mol, 0.25, mode="raw", covered=ana_cov)
        return ctx["eval_sp_stacks"](sp_tot - fla_sl)

    # Exact baseline parity check
    g2_0501, _ = blend_multi_forward_into_glacier_slot(ctx["g2_v"], [(fiora_u16, 0.14, 1.0)], s_mol, n_mol, fiora_ref_for_nak_scale=fiora_u16)
    g2_ref, _ = W29.blend_three_forward_into_glacier_slot(ctx["g2_v"], fiora_u16, None, s_mol, n_mol, w_fiora=0.14, w_fg3=0.0, fill_na_k=True)
    max_g2_diff = float(np.nanmax(np.abs(np.nan_to_num(g2_0501, nan=-999.0) - np.nan_to_num(g2_ref, nan=-999.0))))
    assert max_g2_diff < 1e-12, f"g2 parity failed: {max_g2_diff}"
    cv2_0501, res_0501 = _run_glacier_slot(g2_0501)
    _log(f"[PARITY] base_0501 max_g2_diff={max_g2_diff:.2e} Env={res_0501['stack_0501']['noref'][slices['enveda_168']].mean():.5f} TIMS={res_0501['stack_0501']['noref'][slices['timsbench_17']].mean():.5f} All={res_0501['stack_0501']['noref'].mean():.5f}")

    # Part A: Forward-Slot (`glacier`-slot) configs (0% dilution of ranker/FLARE/ICEBERG/AnaCross!)
    _log("\n=== PART A: Forward-Slot (`glacier`-slot) 2-way -> 3-way -> 4-way -> 5-way ===")
    fwd_slot_configs: list[tuple[str, list[tuple[np.ndarray, float, float]]]] = [
        ("slot_base_0501_2way", [(fiora_u16, 0.14, 1.0)]),
        ("slot_2way_plus_subdag_nak_only", [(fiora_u16, 0.14, 0.50), (sd_ent, 0.0, 0.50)]),
        ("slot_3way_g2_fi2_sd_ent_16", [(fiora_u16, 0.14, 0.50), (sd_ent, 0.16, 0.50)]),
        ("slot_3way_g2_fi2_sd_hyb_16", [(fiora_u16, 0.14, 0.50), (sd_hyb, 0.16, 0.50)]),
        ("slot_3way_g2_fi2_fg3_20", [(fiora_u16, 0.14, 0.70), (fg3_hyb, 0.20, 0.30)]),
        ("slot_4way_g2_fi2_fg3_rx", [(fiora_u16, 0.12, 0.40), (fg3_hyb, 0.18, 0.30), (rx_hyb, 0.12, 0.30)]),
        ("slot_4way_g2_fi2_fg3_sd_ent", [(fiora_u16, 0.12, 0.35), (fg3_hyb, 0.18, 0.25), (sd_ent, 0.14, 0.40)]),
        ("slot_5way_ent_38_12_18_12_20", [(fiora_u16, 0.12, 0.25), (fg3_hyb, 0.18, 0.20), (rx_hyb, 0.12, 0.15), (sd_ent, 0.20, 0.40)]),
        ("slot_5way_ent_46_12_16_12_14", [(fiora_u16, 0.12, 0.25), (fg3_hyb, 0.16, 0.20), (rx_hyb, 0.12, 0.15), (sd_ent, 0.14, 0.40)]),
        ("slot_5way_hyb_46_12_16_12_14", [(fiora_u16, 0.12, 0.25), (fg3_hyb, 0.16, 0.20), (rx_hyb, 0.12, 0.15), (sd_hyb, 0.14, 0.40)]),
        ("slot_5way_ent_54_10_14_10_12", [(fiora_u16, 0.10, 0.25), (fg3_hyb, 0.14, 0.20), (rx_hyb, 0.10, 0.15), (sd_ent, 0.12, 0.40)]),
        ("slot_5way_rxent_sdent_46_12_16_12_14", [(fiora_u16, 0.12, 0.25), (fg3_hyb, 0.16, 0.20), (rx_ent, 0.12, 0.15), (sd_ent, 0.14, 0.40)]),
    ]
    slot_res_map: dict[str, dict[str, Any]] = {}
    slot_report: dict[str, Any] = {}
    for name, spec in fwd_slot_configs:
        gs, st = blend_multi_forward_into_glacier_slot(ctx["g2_v"], spec, s_mol, n_mol, fiora_ref_for_nak_scale=fiora_u16)
        _, rr = _run_glacier_slot(gs)
        slot_res_map[name] = rr
        nr = rr["stack_0501"]["noref"]
        vs0 = {sl: _paired_ci(nr, res_0501["stack_0501"]["noref"], m, n_boot=args.n_boot) for sl, m in slices.items()}
        entry: dict[str, Any] = {"stats": st, "vs_base_0501": vs0}
        if "slot_4way_g2_fi2_fg3_rx" in slot_res_map and name != "slot_4way_g2_fi2_fg3_rx":
            nr4 = slot_res_map["slot_4way_g2_fi2_fg3_rx"]["stack_0501"]["noref"]
            entry["vs_slot_4way"] = {sl: _paired_ci(nr, nr4, m, n_boot=args.n_boot) for sl, m in slices.items()}
        slot_report[name] = entry
        v4s = ""
        if "vs_slot_4way" in entry:
            e4 = entry["vs_slot_4way"]
            v4s = f" | vs4w Env={e4['enveda_168']['delta']:+.5f} TB={e4['timsbench_17']['delta']:+.5f} All={e4['dev04_all']['delta']:+.5f}"
        _log(
            f"  [{name:36s}] Env={vs0['enveda_168']['cand']:.5f}({vs0['enveda_168']['delta']:+.5f}) "
            f"TB={vs0['timsbench_17']['cand']:.5f}({vs0['timsbench_17']['delta']:+.5f}) "
            f"PubNP={vs0['public_np']['delta']:+.5f} GNPS={vs0['gnps_timstof']['delta']:+.5f} "
            f"All={vs0['dev04_all']['cand']:.5f}({vs0['dev04_all']['delta']:+.5f} [{vs0['dev04_all']['ci_lo']:+.5f},{vs0['dev04_all']['ci_hi']:+.5f}])"
            f" | EnvNaK={vs0['enveda_has_na_k']['delta']:+.5f} Env>500={vs0['enveda_gt500']['delta']:+.5f}{v4s}"
        )

    # Part B: Single Pooled Post-`cv2` Multi-Forward Channel (compare 3-way vs 4-way vs 5-way at equal total post-cv2 budget!)
    _log("\n=== PART B: Single Pooled Post-`cv2` Multi-Forward Channel (equal total dilution budget!) ===")
    z_fg3 = _zscore_per_mol(fg3_hyb, s_mol, n_mol)
    z_rx = _zscore_per_mol(rx_hyb, s_mol, n_mol)
    z_sd_e = _zscore_per_mol(sd_ent, s_mol, n_mol)
    z_sd_h = _zscore_per_mol(sd_hyb, s_mol, n_mol)

    # Also test: Forward-Slot 5-way + Single Post-`cv2` FG3/RX/SubDAG
    pooled_signals = {
        "post_fg3_only_non_nak": (z_fg3, non_nak),
        "post_fg3_rx_60_40_all": (0.60 * z_fg3 + 0.40 * z_rx, None),
        "post_fg3_rx_60_40_non_nak": (0.60 * z_fg3 + 0.40 * z_rx, non_nak),
        "post_fg3_sd_ent_60_40_all": (0.60 * z_fg3 + 0.40 * z_sd_e, None),
        "post_fg3_sd_ent_60_40_non_nak": (0.60 * z_fg3 + 0.40 * z_sd_e, non_nak),
        "post_fg3_rx_sd_ent_45_25_30_all": (0.45 * z_fg3 + 0.25 * z_rx + 0.30 * z_sd_e, None),
        "post_fg3_rx_sd_ent_45_25_30_non_nak": (0.45 * z_fg3 + 0.25 * z_rx + 0.30 * z_sd_e, non_nak),
        "post_fg3_rx_sd_hyb_45_25_30_all": (0.45 * z_fg3 + 0.25 * z_rx + 0.30 * z_sd_h, None),
        "post_fg3_rx_sd_hyb_45_25_30_non_nak": (0.45 * z_fg3 + 0.25 * z_rx + 0.30 * z_sd_h, non_nak),
        "post_equal3_fg3_rx_sd_ent_all": ((z_fg3 + z_rx + z_sd_e) / 3.0, None),
    }
    w_grid = (0.0, 0.08, 0.12, 0.16, 0.20, 0.24)
    pooled_report: dict[str, Any] = {}
    pooled_rr_map: dict[str, np.ndarray] = {}
    for pname, (psig, pmask) in pooled_signals.items():
        grid_rr = {}
        for w in w_grid:
            if w == 0.0:
                grid_rr[w] = res_0501["stack_0501"]["noref"]
            else:
                cv_w, _ = _blend_per_mol(cv2_0501, psig, s_mol, n_mol, w, mol_mask=pmask)
                grid_rr[w] = _eval_cv2(cv_w)["stack_0501"]["noref"]
        oof_w = np.zeros(n_mol, dtype=np.float64)
        chosen = {}
        for f in DEV_FOLDS:
            fs = str(f)
            tr, te = (folds != fs), (folds == fs)
            bw = max(w_grid, key=lambda ww: float(grid_rr[ww][tr].mean()))
            chosen[f"fold_{fs}"] = float(bw)
            oof_w[te] = float(bw)
        cv_oof, mse = _blend_per_mol(cv2_0501, psig, s_mol, n_mol, oof_w, mol_mask=pmask)
        rr_oof = _eval_cv2(cv_oof)["stack_0501"]["noref"]
        pooled_rr_map[pname] = rr_oof
        vs0 = {sl: _paired_ci(rr_oof, res_0501["stack_0501"]["noref"], m, n_boot=args.n_boot) for sl, m in slices.items()}
        ent: dict[str, Any] = {"chosen_w": chosen, "max_std_err": mse, "vs_base_0501": vs0}
        if "post_fg3_rx_60_40_all" in pooled_rr_map and pname != "post_fg3_rx_60_40_all":
            ent["vs_post_4way_all"] = {sl: _paired_ci(rr_oof, pooled_rr_map["post_fg3_rx_60_40_all"], m, n_boot=args.n_boot) for sl, m in slices.items()}
        if "post_fg3_only_non_nak" in pooled_rr_map and pname != "post_fg3_only_non_nak":
            ent["vs_post_fg3"] = {sl: _paired_ci(rr_oof, pooled_rr_map["post_fg3_only_non_nak"], m, n_boot=args.n_boot) for sl, m in slices.items()}
        pooled_report[pname] = ent
        v4s = ""
        if "vs_post_4way_all" in ent:
            e4 = ent["vs_post_4way_all"]
            v4s = f" | vs4w Env={e4['enveda_168']['delta']:+.5f} TB={e4['timsbench_17']['delta']:+.5f} All={e4['dev04_all']['delta']:+.5f}"
        _log(
            f"  [OOF {pname:36s}] w={list(chosen.values())} | "
            f"Env={vs0['enveda_168']['cand']:.5f}({vs0['enveda_168']['delta']:+.5f}) "
            f"TB={vs0['timsbench_17']['cand']:.5f}({vs0['timsbench_17']['delta']:+.5f}) "
            f"PubNP={vs0['public_np']['delta']:+.5f} GNPS={vs0['gnps_timstof']['delta']:+.5f} "
            f"All={vs0['dev04_all']['cand']:.5f}({vs0['dev04_all']['delta']:+.5f} [{vs0['dev04_all']['ci_lo']:+.5f},{vs0['dev04_all']['ci_hi']:+.5f}]){v4s}"
        )

    # Part C: Best Forward-Slot (`glacier`-slot 5-way) + `has_na_k` SubDAG backfill + Post-cv2 Pooled OOF!
    _log("\n=== PART C: Hybrid (`glacier`-slot 5-way + single post-`cv2` OOF) ===")
    g_5w, _ = blend_multi_forward_into_glacier_slot(
        ctx["g2_v"],
        [(fiora_u16, 0.12, 0.25), (fg3_hyb, 0.16, 0.20), (rx_hyb, 0.12, 0.15), (sd_ent, 0.14, 0.40)],
        s_mol, n_mol, fiora_ref_for_nak_scale=fiora_u16,
    )
    cv2_g5w, res_g5w = _run_glacier_slot(g_5w)
    g_4w, _ = blend_multi_forward_into_glacier_slot(
        ctx["g2_v"],
        [(fiora_u16, 0.12, 0.40), (fg3_hyb, 0.18, 0.30), (rx_hyb, 0.12, 0.30)],
        s_mol, n_mol, fiora_ref_for_nak_scale=fiora_u16,
    )
    cv2_g4w, res_g4w = _run_glacier_slot(g_4w)
    hybrid_report: dict[str, Any] = {}
    for hname, base_cv, base_res, psig in [
        ("hybrid_4way_slot_plus_post_fg3_rx", cv2_g4w, res_g4w, 0.60 * z_fg3 + 0.40 * z_rx),
        ("hybrid_5way_slot_plus_post_fg3_rx_sd", cv2_g5w, res_g5w, 0.45 * z_fg3 + 0.25 * z_rx + 0.30 * z_sd_e),
    ]:
        grid_rr = {}
        for w in (0.0, 0.06, 0.10, 0.14, 0.18):
            if w == 0.0:
                grid_rr[w] = base_res["stack_0501"]["noref"]
            else:
                cv_w, _ = _blend_per_mol(base_cv, psig, s_mol, n_mol, w, mol_mask=None)
                grid_rr[w] = _eval_cv2(cv_w)["stack_0501"]["noref"]
        oof_w = np.zeros(n_mol, dtype=np.float64)
        chosen = {}
        for f in DEV_FOLDS:
            fs = str(f)
            tr, te = (folds != fs), (folds == fs)
            bw = max((0.0, 0.06, 0.10, 0.14, 0.18), key=lambda ww: float(grid_rr[ww][tr].mean()))
            chosen[f"fold_{fs}"] = float(bw)
            oof_w[te] = float(bw)
        cv_oof, mse = _blend_per_mol(base_cv, psig, s_mol, n_mol, oof_w, mol_mask=None)
        rr_oof = _eval_cv2(cv_oof)["stack_0501"]["noref"]
        vs0 = {sl: _paired_ci(rr_oof, res_0501["stack_0501"]["noref"], m, n_boot=args.n_boot) for sl, m in slices.items()}
        hybrid_report[hname] = {"chosen_w": chosen, "max_std_err": mse, "vs_base_0501": vs0, "_rr": rr_oof}
        _log(
            f"  [{hname:40s}] w={list(chosen.values())} | "
            f"Env={vs0['enveda_168']['cand']:.5f}({vs0['enveda_168']['delta']:+.5f}) "
            f"TB={vs0['timsbench_17']['cand']:.5f}({vs0['timsbench_17']['delta']:+.5f}) "
            f"PubNP={vs0['public_np']['delta']:+.5f} GNPS={vs0['gnps_timstof']['delta']:+.5f} "
            f"All={vs0['dev04_all']['cand']:.5f}({vs0['dev04_all']['delta']:+.5f} [{vs0['dev04_all']['ci_lo']:+.5f},{vs0['dev04_all']['ci_hi']:+.5f}])"
        )
    rr_h4 = hybrid_report["hybrid_4way_slot_plus_post_fg3_rx"].pop("_rr")
    rr_h5 = hybrid_report["hybrid_5way_slot_plus_post_fg3_rx_sd"].pop("_rr")
    h5_vs_h4 = {sl: _paired_ci(rr_h5, rr_h4, m, n_boot=args.n_boot) for sl, m in slices.items()}
    hybrid_report["hybrid_5way_vs_4way"] = h5_vs_h4
    _log(
        f"  [Hybrid 5-way vs 4-way] Env={h5_vs_h4['enveda_168']['delta']:+.5f} "
        f"TB={h5_vs_h4['timsbench_17']['delta']:+.5f} PubNP={h5_vs_h4['public_np']['delta']:+.5f} "
        f"GNPS={h5_vs_h4['gnps_timstof']['delta']:+.5f} All={h5_vs_h4['dev04_all']['delta']:+.5f} "
        f"[{h5_vs_h4['dev04_all']['ci_lo']:+.5f},{h5_vs_h4['dev04_all']['ci_hi']:+.5f}]"
    )

    rep = {
        "schema_version": "w35a_fwd_slot_report/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "glacier_slot_parity_max_diff": max_g2_diff,
        "part_a_glacier_slot": slot_report,
        "part_b_pooled_post_cv2_oof": pooled_report,
        "part_c_hybrid_slot_plus_post_oof": hybrid_report,
    }
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {args.out_json} in {rep['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
