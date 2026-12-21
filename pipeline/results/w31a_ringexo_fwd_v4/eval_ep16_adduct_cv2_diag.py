#!/usr/bin/env python3
"""Step 1 (0.0 CU): Ep-16 RingExo-416 combiner_v2 dedicated-slot (all & non_nak)
+ per-adduct diagnostic on Enveda 168, TIMS Bench 17, and Public NP 844.

Checks:
  1. Dedicated 5th channel inside `combiner_v2` (`opt_a_all` and `opt_a_non_nak`,
     `stdR == 1.0`, `0%` prior shrinkage, `w >= 0`) on top of:
       (a) `base_0501` (`GLACIER v2 + 0.14 FIORA v2`)
       (b) `base_0501 + FIORA-G3 S1.5 (w=0.18 non_nak inside combiner_v2)`
  2. Per-adduct & `>500 Da` standalone MRR@25 breakdown comparing `RingExo-416 Ep 16`
     against `GLACIER v2`, `FIORA v2`, and `FIORA-G3 S1.5` to target exact Stage-1.5
     sample upweighting.
"""
from __future__ import annotations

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
from pipeline.isomer_rank import combiner as rank_combiner  # noqa: E402
from pipeline.isomer_rank import scorers as rank_scorers  # noqa: E402
from pipeline.isomer_rank import spectral_combiner_v2 as scv2  # noqa: E402
from pipeline.orth_anacross import prod_scorer as PS  # noqa: E402
from pipeline.results.w15_ma1a_combiner_v2.eval_ma1a_combiner_v2 import _zscore_per_mol  # noqa: E402
from pipeline.results.w18_c2a_full16_w13c1.eval_up16_pooling import (  # noqa: E402
    PoolPolicy,
    pool_per_scan_scores,
    reconstruct_anacross_per_scan,
)
from pipeline.results.w31a_ringexo_fwd_v4 import eval_w31a_stage1 as S1  # noqa: E402
from pipeline.subformula_ranker import scorer as SR_SCORER  # noqa: E402

W31A_EP16_SCORES = ROOT / "build/w31a_ringexo_fwd_v4/colab_out/full/dev04_scores_full_best.parquet"
W29A_S15_SCORES = Path(
    "/home/dean/mass-spec-w29a-fiora-g3-graphormer/build/w29a_fiora_g3_graphormer/colab_out_s15_s2/stage15/dev04_scores_full_s15.parquet"
)
OUT_JSON = Path(__file__).resolve().parent / "ep16_adduct_cv2_diag.json"


def _blend_masked_channel(
    base_vec: np.ndarray,
    add_vec: np.ndarray,
    s_mol: np.ndarray,
    n_mol: int,
    *,
    w_add: float,
    mol_active_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    w = float(w_add)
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


def main() -> int:
    t0 = time.monotonic()
    ctx = S1.load_stack_context(
        up16_pack_dir=S1.DEFAULT_UP16_PACK,
        up16_scored_dir=S1.DEFAULT_UP16_SCORED,
        w18b_scores_pq=S1.DEFAULT_W18B_SCORES,
    )
    mols = ctx["mols"]
    slices = ctx["slices"]
    n_mol = ctx["n_mol"]
    s_mol = ctx["s_mol"]
    sl_full = ctx["sl_full"]
    n_cands = len(sl_full)
    fiora_u16 = ctx["w18b_cols"]["fiora_u16_hybrid"]
    rx_cols = ctx["align_parquet"](W31A_EP16_SCORES, "ringexo_")
    fg3_cols = ctx["align_parquet"](W29A_S15_SCORES, "fg3_")

    # ---- 1. Per-adduct & >500 Da standalone breakdown on Enveda 168, TIMS Bench 17, Public NP 844 ----
    rr_map: dict[str, np.ndarray] = {}
    for name, arr in [
        ("glacier_v2", ctx["g2_bf"]),
        ("fiora_v2", fiora_u16),
        ("fg3_s15_hybrid", fg3_cols["fg3_u16_hybrid"]),
        ("fg3_s15_entropy", fg3_cols["fg3_u16_entropy"]),
        ("ringexo_ep16_hybrid", rx_cols["ringexo_u16_hybrid"]),
        ("ringexo_ep16_nl_hybrid", rx_cols["ringexo_u16_nl_hybrid"]),
        ("ringexo_ep16_entropy", rx_cols["ringexo_u16_entropy"]),
    ]:
        rr_map[name], _ = S1.compute_standalone_mrr(sl_full, arr, n_mol)

    adduct_csv = mols["adducts_csv"].fillna("").astype(str).tolist()
    masses = mols["neutral_mass"].to_numpy(dtype=np.float64)
    ds_arr = mols["dataset"].astype(str).to_numpy()

    def _has_add(tok: str) -> np.ndarray:
        return np.array([tok in s.split(",") for s in adduct_csv], dtype=bool)

    adduct_masks = {
        "all": np.ones(n_mol, dtype=bool),
        "M+H": _has_add("[M+H]+"),
        "M-H": _has_add("[M-H]-"),
        "M+FA-H": _has_add("[M+CH2O2-H]-") | _has_add("[M+FA-H]-") | _has_add("[M+HCOO]-"),
        "M+Cl": _has_add("[M+Cl]-"),
        "M+Na": _has_add("[M+Na]+"),
        "M+K": _has_add("[M+K]+"),
        "has_na_k": mols["has_na_k"].fillna(False).to_numpy(dtype=bool),
        "non_nak": ~mols["has_na_k"].fillna(False).to_numpy(dtype=bool),
        "gt500Da": masses > 500.0,
        "le300Da": masses <= 300.0,
    }
    adduct_breakdown: dict[str, Any] = {}
    for ds_name in ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products"):
        dm = ds_arr == ds_name
        ds_tbl: dict[str, Any] = {}
        for aname, am in adduct_masks.items():
            m = dm & am
            n_sub = int(m.sum())
            if n_sub == 0:
                continue
            ds_tbl[aname] = {
                "n": n_sub,
                **{k: round(float(v[m].mean()), 5) for k, v in rr_map.items()},
                "rx_nl_minus_fg3": round(float(rr_map["ringexo_ep16_nl_hybrid"][m].mean() - rr_map["fg3_s15_hybrid"][m].mean()), 5),
                "rx_nl_minus_fi2": round(float(rr_map["ringexo_ep16_nl_hybrid"][m].mean() - rr_map["fiora_v2"][m].mean()), 5),
            }
        adduct_breakdown[ds_name] = ds_tbl

    # ---- 2. Reconstruct exact intermediate cv2_0501 ----
    cv2_ship, _ = scv2.load_config(ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json")
    w_ship = rank_combiner.resolve(J.ENS4_WEIGHT_SET)
    b_w, c_w = float(w_ship["b"]), float(w_ship["c"])
    regimes = mols["regime"].astype(str).tolist()
    fla_sl = ctx["fla_sl"]

    scans_df = pd.read_parquet(S1.DEFAULT_UP16_PACK / "up16_scans_meta.parquet").sort_values("scan_global_id").reset_index(drop=True)
    pidx = pd.read_parquet(S1.DEFAULT_UP16_SCORED / "pair_index.parquet")
    ps_e4 = pd.read_parquet(S1.DEFAULT_UP16_SCORED / "per_scan_ens4.parquet")
    ps_fl = pd.read_parquet(S1.DEFAULT_UP16_SCORED / "per_scan_flare.parquet")
    ps_w13 = pd.read_parquet(S1.DEFAULT_UP16_SCORED / "per_scan_w13c1.parquet")
    ana_arr, _ = reconstruct_anacross_per_scan(S1.DEFAULT_UP16_PACK, S1.DEFAULT_UP16_SCORED, pidx)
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

    g2_0501, _ = S1.blend_multi_forward_into_glacier_slot(ctx["g2_v"], [(fiora_u16, 0.14)], s_mol, n_mol, fill_na_k=True)
    base_anchor = b_w * np.nan_to_num(rk_v, nan=0.0) + np.where(np.isfinite(g2_0501), c_w * g2_0501, 0.0)
    cv2_0501, _ = scv2.apply_combiner(
        cv2_ship, s_mol, np.arange(n_cands, dtype=np.int64), n_mol,
        {"ranker": rk_v, "glacier": g2_0501, "flare_v1": f1_v, "flare_v2": f2_v, "iceberg": ic_sl},
        base_anchor, regimes,
    )

    def _eval_cv2(cv2_vec: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
        sp_w13, _ = SR_SCORER.apply_variance_locked_blend(cv2_vec, zh2, zh1, s_mol, n_mol, weight=0.015, h1_frac=0.25)
        sp_tot, _ = PS.blend(sp_w13 + fla_sl, ana_pot, s_mol, 0.25, mode="raw", covered=ana_cov)
        return ctx["eval_sp_stacks"](sp_tot - fla_sl)

    non_nak_mol = ~mols["has_na_k"].fillna(False).to_numpy(dtype=bool)
    res_0501 = _eval_cv2(cv2_0501)

    # Merged w29a Stage-1.5 champion anchor: cv2_0501 + FG3_S15_entropy w=0.18 non_nak
    cv2_fg3_s15_nn, _ = _blend_masked_channel(
        cv2_0501, fg3_cols["fg3_u16_entropy"], s_mol, n_mol, w_add=0.18, mol_active_mask=non_nak_mol
    )
    res_fg3_s15_nn = _eval_cv2(cv2_fg3_s15_nn)

    def _summ(res_c: dict, res_b: dict) -> dict[str, Any]:
        return {
            sl: S1.paired_ci(res_c["stack_0501"]["noref"], res_b["stack_0501"]["noref"], m)
            for sl, m in slices.items()
        }

    cv2_results: dict[str, Any] = {
        "anchor_fg3_s15_non_nak_w0.18_vs_0501": _summ(res_fg3_s15_nn, res_0501),
        "on_base_0501": {},
        "on_base_0501_plus_fg3_s15_w018_non_nak": {},
    }
    for sig in ("ringexo_u16_entropy", "ringexo_u16_nl_hybrid", "ringexo_u16_hybrid"):
        arr = rx_cols[sig]
        for mode_name, mask_use in (("all", None), ("non_nak", non_nak_mol)):
            for w in (0.04, 0.06, 0.08, 0.10, 0.12, 0.15):
                c1, st1 = _blend_masked_channel(cv2_0501, arr, s_mol, n_mol, w_add=w, mol_active_mask=mask_use)
                r1 = _eval_cv2(c1)
                cv2_results["on_base_0501"][f"{sig}_{mode_name}_w{w:.2f}"] = {
                    "max_std_err": st1["max_std_err"],
                    "vs_0501": _summ(r1, res_0501),
                }
                c2, st2 = _blend_masked_channel(cv2_fg3_s15_nn, arr, s_mol, n_mol, w_add=w, mol_active_mask=mask_use)
                r2 = _eval_cv2(c2)
                cv2_results["on_base_0501_plus_fg3_s15_w018_non_nak"][f"{sig}_{mode_name}_w{w:.2f}"] = {
                    "max_std_err": st2["max_std_err"],
                    "vs_fg3_s15_anchor": _summ(r2, res_fg3_s15_nn),
                    "vs_0501": _summ(r2, res_0501),
                }

    out = {
        "schema_version": "w31a_ep16_adduct_cv2_diag/v1",
        "elapsed_s": round(time.monotonic() - t0, 1),
        "adduct_breakdown": adduct_breakdown,
        "combiner_v2_dedicated_slot": cv2_results,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {OUT_JSON} in {out['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
