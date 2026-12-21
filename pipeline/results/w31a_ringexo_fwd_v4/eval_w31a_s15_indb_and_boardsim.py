#!/usr/bin/env python3
"""Wave 31A Stage-1.5 — 0-CU Full Standalone, Adduct, S0-2, model_health, In-DB `combiner_v2` (OOF),
and Coupled `boardsim_ac dev_2_3` Evaluation (`RingExo-416` S1.5 alone & stacked with `FIORA-G3 S1.5`).

Zero GPU compute (`0.0 CU`), zero CASMI reads, zero `sealed_1_3` reads, zero edits to production files.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.evaluation.orthogonal_scorecard import DEV_FOLDS  # noqa: E402
from pipeline.isomer_rank import combiner as rank_combiner  # noqa: E402
from pipeline.isomer_rank import scorers as rank_scorers  # noqa: E402
from pipeline.isomer_rank import spectral_combiner_v2 as scv2  # noqa: E402
from pipeline.orth_anacross import prod_scorer as PS  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.w15_ma1a_combiner_v2.eval_ma1a_combiner_v2 import _zscore_per_mol  # noqa: E402
from pipeline.results.w15_ma1a_lite.w13c1_blend_hook import read_board_manifest  # noqa: E402
from pipeline.results.w18_c2a_full16_w13c1.eval_up16_pooling import (  # noqa: E402
    PoolPolicy,
    pool_per_scan_scores,
    reconstruct_anacross_per_scan,
)
from pipeline.results.w22b_lib_promotion_guard.eval_boardsim_oof import (  # noqa: E402
    make_c1_sensitivity_presets,
)
from pipeline.results.w31a_ringexo_fwd_v4 import eval_w31a_stage1 as S1  # noqa: E402
from pipeline.subformula_ranker import scorer as SR_SCORER  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
S15_DIR = OUT / "w31a_ringexo_fwd_v4" / "colab_out_s15" / "stage15"
DEFAULT_S15_SCORES = S15_DIR / "dev04_scores_full_s15.parquet"
DEFAULT_EP16_SCORES = OUT / "w31a_ringexo_fwd_v4" / "colab_out" / "full" / "dev04_scores_full_best.parquet"
DEFAULT_FG3_S15_SCORES = Path(
    "/home/dean/mass-spec-w29a-fiora-g3-graphormer/build/w29a_fiora_g3_graphormer/colab_out_s15_s2/stage15/dev04_scores_full_s15.parquet"
)
M7_PROBES_JSON = ROOT / "pipeline" / "results" / "w16_probe_calibration" / "m7_probes.json"
DEFAULT_OUT = RES_DIR / "eval_stage15_indb_boardsim_report.json"

WEIGHT_GRID: tuple[float, ...] = (0.0, 0.06, 0.10, 0.14, 0.18, 0.22)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _run_mh_cli(rec_path: Path) -> dict[str, Any]:
    if not rec_path.is_file():
        return {"exists": False, "rc": 1, "output": f"missing: {rec_path}"}
    p = subprocess.run(
        [sys.executable, "-I", str(ROOT / "pipeline" / "model_health.py"), str(rec_path)],
        capture_output=True, text=True, check=False,
    )
    j = json.loads(rec_path.read_text(encoding="utf-8"))
    rel = j.get("rel_l2", {})
    min_k = min(rel, key=rel.get) if rel else None
    max_k = max(rel, key=rel.get) if rel else None
    return {
        "exists": True,
        "rc": int(p.returncode),
        "output": (p.stdout + p.stderr).strip(),
        "n_tracked_modules": len(rel),
        "min_rel_l2_module": min_k,
        "min_rel_l2": round(float(rel[min_k]), 6) if min_k else None,
        "max_rel_l2_module": max_k,
        "max_rel_l2": round(float(rel[max_k]), 6) if max_k else None,
    }


def _blend_channel_per_mol(
    base_vec: np.ndarray,
    add_vec: np.ndarray,
    s_mol: np.ndarray,
    n_mol: int,
    *,
    w_by_mol: float | np.ndarray,
    mol_active_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Variance-locked (`stdR == 1.0`, `0%` prior shrinkage, `w >= 0`) dedicated channel blend."""
    out = np.asarray(base_vec, dtype=np.float64).copy()
    w_arr = (
        np.full(n_mol, float(w_by_mol), dtype=np.float64)
        if np.ndim(w_by_mol) == 0
        else np.asarray(w_by_mol, dtype=np.float64)
    )
    assert np.all(w_arr >= 0.0), "Negative weight prohibited!"
    stats = {"n_blended": 0, "n_skipped": 0, "max_std_err": 0.0, "max_mean_err": 0.0}
    if float(np.max(w_arr)) <= 0.0:
        return out, stats

    add = np.asarray(add_vec, dtype=np.float64)
    order = np.argsort(s_mol, kind="mergesort")
    m_sorted = s_mol[order]
    starts = np.searchsorted(m_sorted, np.arange(n_mol))
    ends = np.r_[starts[1:], len(m_sorted)]
    for mi in range(n_mol):
        w = float(w_arr[mi])
        if w <= 0.0 or (mol_active_mask is not None and not bool(mol_active_mask[mi])):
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


def _paired_ci_10k(a: np.ndarray, b: np.ndarray, mask: np.ndarray, n_boot: int = 10000, seed: int = 20261214) -> dict[str, Any]:
    va = np.asarray(a[mask], dtype=np.float64)
    vb = np.asarray(b[mask], dtype=np.float64)
    diff = va - vb
    n = int(len(diff))
    if n == 0:
        return {"n": 0, "base": 0.0, "cand": 0.0, "delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "wins": 0, "losses": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": n,
        "base": round(float(vb.mean()), 5),
        "cand": round(float(va.mean()), 5),
        "delta": round(float(diff.mean()), 5),
        "ci_lo": round(float(lo), 5),
        "ci_hi": round(float(hi), 5),
        "ci_positive": bool(float(lo) > 0.0),
        "wins": int((diff > 1e-12).sum()),
        "losses": int((diff < -1e-12).sum()),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--s15-scores", type=Path, default=DEFAULT_S15_SCORES)
    ap.add_argument("--ep16-scores", type=Path, default=DEFAULT_EP16_SCORES)
    ap.add_argument("--fg3-s15-scores", type=Path, default=DEFAULT_FG3_S15_SCORES)
    ap.add_argument("--s15-dir", type=Path, default=S15_DIR)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--skip-boardsim", action="store_true", default=False)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    _log("=== 1. Official pipeline/model_health.py CLI checks ===")
    mh_checks = {
        "best_incremental_ep16_to_s15": _run_mh_cli(args.s15_dir / "ringexo_v4_s15_best.record.json"),
        "best_full_ep0_to_s15": _run_mh_cli(args.s15_dir / "ringexo_v4_s15_best_ep0_to_ep24.record.json"),
        "last_incremental_ep16_to_ep24": _run_mh_cli(args.s15_dir / "ringexo_v4_s15_last.record.json"),
        "last_full_ep0_to_ep24": _run_mh_cli(args.s15_dir / "ringexo_v4_s15_last_ep0_to_ep24.record.json"),
    }
    for k, v in mh_checks.items():
        _log(f"  model_health[{k}]: rc={v['rc']} min_rel_l2={v.get('min_rel_l2')} ({v.get('min_rel_l2_module')})")

    eval_rep_p = args.s15_dir / "eval_full_report_s15.json"
    eval_rep = json.loads(eval_rep_p.read_text(encoding="utf-8")) if eval_rep_p.is_file() else {}
    train_sum_p = args.s15_dir / "train_summary_s15.json"
    train_sum = json.loads(train_sum_p.read_text(encoding="utf-8")) if train_sum_p.is_file() else {}

    _log("\n=== 2. Loading dev04_cube + up16 stack context ===")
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
    folds = mols["fold"].astype(str).to_numpy()
    fiora_u16 = ctx["w18b_cols"]["fiora_u16_hybrid"]

    rx_s15 = ctx["align_parquet"](args.s15_scores, "ringexo_")
    rx_ep16 = ctx["align_parquet"](args.ep16_scores, "ringexo_") if args.ep16_scores.is_file() else None
    fg3_s15 = ctx["align_parquet"](args.fg3_s15_scores, "fg3_") if args.fg3_s15_scores.is_file() else None

    # ---- 3. Standalone + Adduct Breakdown + Ep 16 -> S1.5 Lift + Pure-Forward Ensembles ----
    _log("\n=== 3. Standalone MRR@25, Per-Adduct Breakdown, Orthogonality, and 4-Way Forward Ensembles ===")
    rr_map: dict[str, np.ndarray] = {}
    score_vecs: dict[str, np.ndarray] = {
        "glacier_v2": ctx["g2_bf"],
        "fiora_v2": fiora_u16,
        "rx_s15_nl_hybrid": rx_s15["ringexo_u16_nl_hybrid"],
        "rx_s15_hybrid": rx_s15["ringexo_u16_hybrid"],
        "rx_s15_entropy": rx_s15["ringexo_u16_entropy"],
        "rx_s15_cosine": rx_s15["ringexo_u16_cosine"],
    }
    if "ringexo_u3_nl_hybrid" in rx_s15:
        score_vecs["rx_s15_u3_nl_hybrid"] = rx_s15["ringexo_u3_nl_hybrid"]
    if rx_ep16 is not None:
        score_vecs["rx_ep16_nl_hybrid"] = rx_ep16["ringexo_u16_nl_hybrid"]
        score_vecs["rx_ep16_entropy"] = rx_ep16["ringexo_u16_entropy"]
    if fg3_s15 is not None:
        score_vecs["fg3_s15_hybrid"] = fg3_s15["fg3_u16_hybrid"]
        score_vecs["fg3_s15_entropy"] = fg3_s15["fg3_u16_entropy"]

    standalone_tbl: dict[str, Any] = {}
    for name, arr in score_vecs.items():
        rr, _ = S1.compute_standalone_mrr(sl_full, arr, n_mol)
        rr_map[name] = rr
        standalone_tbl[name] = {sl: round(float(rr[m].mean()), 5) for sl, m in slices.items()}
        _log(
            f"  [Standalone {name:22s}] Env={standalone_tbl[name]['enveda_168']:.5f} "
            f"TIMS={standalone_tbl[name]['timsbench_17']:.5f} PubNP={standalone_tbl[name]['public_np']:.5f} "
            f"GNPS={standalone_tbl[name]['gnps_timstof']:.5f} All={standalone_tbl[name]['dev04_all']:.5f}"
        )

    s15_vs_ep16: dict[str, Any] = {}
    if rx_ep16 is not None:
        for k_s15, k_ep16 in [("rx_s15_nl_hybrid", "rx_ep16_nl_hybrid"), ("rx_s15_entropy", "rx_ep16_entropy")]:
            s15_vs_ep16[k_s15] = {
                sl: _paired_ci_10k(rr_map[k_s15], rr_map[k_ep16], m, n_boot=args.n_boot)
                for sl, m in slices.items()
            }
            _log(
                f"  [S1.5 vs Ep16 {k_s15:16s}] Env={s15_vs_ep16[k_s15]['enveda_168']['delta']:+.5f} "
                f"TIMS={s15_vs_ep16[k_s15]['timsbench_17']['delta']:+.5f} "
                f"PubNP={s15_vs_ep16[k_s15]['public_np']['delta']:+.5f} "
                f"GNPS={s15_vs_ep16[k_s15]['gnps_timstof']['delta']:+.5f} "
                f"All={s15_vs_ep16[k_s15]['dev04_all']['delta']:+.5f} "
                f"[{s15_vs_ep16[k_s15]['dev04_all']['ci_lo']:+.5f},{s15_vs_ep16[k_s15]['dev04_all']['ci_hi']:+.5f}]"
            )

    # Per-adduct breakdown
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
        tbl = {}
        for aname, am in adduct_masks.items():
            m = dm & am
            if not m.any():
                continue
            row = {"n": int(m.sum())}
            for k in ("glacier_v2", "fiora_v2", "fg3_s15_hybrid", "rx_ep16_nl_hybrid", "rx_s15_nl_hybrid", "rx_s15_hybrid", "rx_s15_entropy"):
                if k in rr_map:
                    row[k] = round(float(rr_map[k][m].mean()), 5)
            if "rx_ep16_nl_hybrid" in rr_map:
                row["s15_minus_ep16"] = round(float(rr_map["rx_s15_nl_hybrid"][m].mean() - rr_map["rx_ep16_nl_hybrid"][m].mean()), 5)
            if "fg3_s15_hybrid" in rr_map:
                row["s15_minus_fg3"] = round(float(rr_map["rx_s15_nl_hybrid"][m].mean() - rr_map["fg3_s15_hybrid"][m].mean()), 5)
            tbl[aname] = row
        adduct_breakdown[ds_name] = tbl

    # Orthogonality & Pure-Forward Ensembles
    ortho = {
        "vs_glacier_v2": S1.compute_spearman_orthogonality(sl_full, rx_s15["ringexo_u16_nl_hybrid"], ctx["g2_bf"], slices),
        "vs_fiora_v2": S1.compute_spearman_orthogonality(sl_full, rx_s15["ringexo_u16_nl_hybrid"], fiora_u16, slices),
    }
    if fg3_s15 is not None:
        ortho["vs_fg3_s15"] = S1.compute_spearman_orthogonality(sl_full, rx_s15["ringexo_u16_nl_hybrid"], fg3_s15["fg3_u16_hybrid"], slices)

    def _z(v: np.ndarray) -> np.ndarray:
        return _zscore_per_mol(v, s_mol, n_mol)

    z_g2 = _z(ctx["g2_bf"])
    z_fi2 = _z(fiora_u16)
    z_rx_nl = _z(rx_s15["ringexo_u16_nl_hybrid"])
    z_rx_ent = _z(rx_s15["ringexo_u16_entropy"])
    rr_2way, _ = S1.compute_standalone_mrr(sl_full, 0.70 * z_g2 + 0.30 * z_fi2, n_mol)
    fwd_ens: dict[str, Any] = {
        "2way_g2_fi2_70_30": {sl: round(float(rr_2way[m].mean()), 5) for sl, m in slices.items()},
    }
    if fg3_s15 is not None:
        z_fg3 = _z(fg3_s15["fg3_u16_hybrid"])
        rr_3way, _ = S1.compute_standalone_mrr(sl_full, 0.50 * z_g2 + 0.25 * z_fi2 + 0.25 * z_fg3, n_mol)
        fwd_ens["3way_g2_fi2_fg3s15_50_25_25"] = {sl: round(float(rr_3way[m].mean()), 5) for sl, m in slices.items()}
        for lbl, vec, ref_rr in [
            ("pair_fg3s15_rxnl_65_35_vs_fg3", 0.65 * z_fg3 + 0.35 * z_rx_nl, rr_map["fg3_s15_hybrid"]),
            ("4way_45_20_20_15_rxnl_vs_3way", 0.45 * z_g2 + 0.20 * z_fi2 + 0.20 * z_fg3 + 0.15 * z_rx_nl, rr_3way),
            ("4way_40_20_20_20_rxnl_vs_3way", 0.40 * z_g2 + 0.20 * z_fi2 + 0.20 * z_fg3 + 0.20 * z_rx_nl, rr_3way),
            ("4way_45_20_20_15_rxent_vs_3way", 0.45 * z_g2 + 0.20 * z_fi2 + 0.20 * z_fg3 + 0.15 * z_rx_ent, rr_3way),
        ]:
            rr_c, _ = S1.compute_standalone_mrr(sl_full, vec, n_mol)
            fwd_ens[lbl] = {sl: _paired_ci_10k(rr_c, ref_rr, m, n_boot=args.n_boot) for sl, m in slices.items()}
            _log(
                f"  [FwdEns {lbl:32s}] Env={fwd_ens[lbl]['enveda_168']['cand']:.5f}({fwd_ens[lbl]['enveda_168']['delta']:+.5f}) "
                f"TIMS={fwd_ens[lbl]['timsbench_17']['cand']:.5f}({fwd_ens[lbl]['timsbench_17']['delta']:+.5f}) "
                f"PubNP={fwd_ens[lbl]['public_np']['cand']:.5f}({fwd_ens[lbl]['public_np']['delta']:+.5f}) "
                f"All={fwd_ens[lbl]['dev04_all']['cand']:.5f}({fwd_ens[lbl]['dev04_all']['delta']:+.5f} "
                f"[{fwd_ens[lbl]['dev04_all']['ci_lo']:+.5f},{fwd_ens[lbl]['dev04_all']['ci_hi']:+.5f}])"
            )

    # ---- 4. S0-2 Exposure DiD ----
    _log("\n=== 4. S0-2 Exposure DiD ===")
    s02 = S1.compute_exposure_did(
        sl_full, mols, rx_s15["ringexo_u16_nl_hybrid"], ctx["f2_v"], S1.DEFAULT_PACK_DIR / "molecules.parquet"
    )
    ta = s02.get("train_all", {})
    _log(
        f"  S0-2: overlap={s02.get('dev04_answer_train_overlap')} "
        f"train_all_dz={ta.get('mean_dz')} CI={ta.get('ci95')} verdict={ta.get('verdict')}"
    )

    # ---- 5. Reconstruct exact intermediate cv2_0501 + blind query-scan routing ----
    _log("\n=== 5. Dedicated-Slot `combiner_v2` Nested 5-Fold OOF (`all`, `non_nak`, `has_na_k`) ===")
    cv2_ship, _ = scv2.load_config(ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json")
    w_ship = rank_combiner.resolve(J.ENS4_WEIGHT_SET)
    b_w, c_w = float(w_ship["b"]), float(w_ship["c"])
    regimes = mols["regime"].astype(str).tolist()
    fla_sl = ctx["fla_sl"]

    scans_df = pd.read_parquet(S1.DEFAULT_UP16_PACK / "up16_scans_meta.parquet").sort_values("scan_global_id").reset_index(drop=True)
    # STRICTLY BLIND query-scan adduct masks (zero truth leakage!)
    nak_scan_mols = set(scans_df[scans_df["adduct"].isin(["[M+Na]+", "[M+K]+"])]["mol_idx"].astype(int).unique().tolist())
    non_nak_scans = np.array([mi not in nak_scan_mols for mi in range(n_mol)], dtype=bool)
    has_nak_scans = ~non_nak_scans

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

    def _cv2_to_sp(cv2_vec: np.ndarray) -> np.ndarray:
        sp_w13, _ = SR_SCORER.apply_variance_locked_blend(cv2_vec, zh2, zh1, s_mol, n_mol, weight=0.015, h1_frac=0.25)
        sp_tot, _ = PS.blend(sp_w13 + fla_sl, ana_pot, s_mol, 0.25, mode="raw", covered=ana_cov)
        return sp_tot - fla_sl

    sp_base_0501 = _cv2_to_sp(cv2_0501)
    res_base_0501 = ctx["eval_sp_stacks"](sp_base_0501)
    _log(
        f"  [PARITY base_0501] Env={res_base_0501['stack_0501']['noref'][slices['enveda_168']].mean():.5f} "
        f"TIMS={res_base_0501['stack_0501']['noref'][slices['timsbench_17']].mean():.5f} "
        f"All={res_base_0501['stack_0501']['noref'].mean():.5f}"
    )

    anchors_cv2: dict[str, tuple[np.ndarray, np.ndarray, dict[str, Any]]] = {
        "base_0501": (cv2_0501, sp_base_0501, res_base_0501),
    }
    if fg3_s15 is not None:
        # w29a shipped winner anchor: fg3_u16_hybrid w=0.18 non_nak (blind query-scan routing!)
        cv2_fg3_hyb, _ = _blend_channel_per_mol(
            cv2_0501, fg3_s15["fg3_u16_hybrid"], s_mol, n_mol, w_by_mol=0.18, mol_active_mask=non_nak_scans
        )
        sp_fg3_hyb = _cv2_to_sp(cv2_fg3_hyb)
        res_fg3_hyb = ctx["eval_sp_stacks"](sp_fg3_hyb)
        anchors_cv2["base_0501_plus_fg3_s15_hyb_w018_non_nak"] = (cv2_fg3_hyb, sp_fg3_hyb, res_fg3_hyb)
        _log(
            f"  [Anchor +FG3_S15 hyb w0.18 non_nak] "
            f"Env={res_fg3_hyb['stack_0501']['noref'][slices['enveda_168']].mean():.5f} "
            f"({res_fg3_hyb['stack_0501']['noref'][slices['enveda_168']].mean() - res_base_0501['stack_0501']['noref'][slices['enveda_168']].mean():+.5f}) "
            f"TIMS={res_fg3_hyb['stack_0501']['noref'][slices['timsbench_17']].mean():.5f} "
            f"All={res_fg3_hyb['stack_0501']['noref'].mean():.5f} "
            f"({res_fg3_hyb['stack_0501']['noref'].mean() - res_base_0501['stack_0501']['noref'].mean():+.5f})"
        )

    routing_masks = {
        "all": None,
        "non_nak": non_nak_scans,
        "has_na_k": has_nak_scans,
    }
    rx_signals = {
        "rx_s15_nl_hybrid": rx_s15["ringexo_u16_nl_hybrid"],
        "rx_s15_hybrid": rx_s15["ringexo_u16_hybrid"],
        "rx_s15_entropy": rx_s15["ringexo_u16_entropy"],
    }

    oof_cv2_report: dict[str, Any] = {}
    candidate_sps_for_boardsim: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "base_0501": (sp_base_0501, cv2_0501),
    }
    if "base_0501_plus_fg3_s15_hyb_w018_non_nak" in anchors_cv2:
        cv2_a, sp_a, _ = anchors_cv2["base_0501_plus_fg3_s15_hyb_w018_non_nak"]
        candidate_sps_for_boardsim["anchor_fg3_s15_hyb_w018_non_nak"] = (sp_a, cv2_a)

    for anc_name, (anc_cv2, _anc_sp, anc_res) in anchors_cv2.items():
        oof_cv2_report[anc_name] = {}
        best_arm_key = None
        best_arm_score = (-1, -1e9)
        best_arm_sp_cv2 = None

        for sig_name, sig_arr in rx_signals.items():
            for r_name, r_mask in routing_masks.items():
                arm_id = f"{sig_name}_{r_name}"
                grid_rr: dict[float, dict[str, Any]] = {}
                for w in WEIGHT_GRID:
                    if w == 0.0:
                        grid_rr[w] = anc_res
                    else:
                        c_w_vec, _ = _blend_channel_per_mol(anc_cv2, sig_arr, s_mol, n_mol, w_by_mol=w, mol_active_mask=r_mask)
                        grid_rr[w] = ctx["eval_sp_stacks"](_cv2_to_sp(c_w_vec))

                # Nested 5-fold OOF selection maximizing dev04 noref MRR@25 on training folds
                oof_w = np.zeros(n_mol, dtype=np.float64)
                chosen: dict[str, float] = {}
                for f in DEV_FOLDS:
                    fs = str(f)
                    tr = folds != fs
                    te = folds == fs
                    bw = max(WEIGHT_GRID, key=lambda ww: float(grid_rr[ww]["stack_0501"]["noref"][tr].mean()))
                    chosen[f"fold_{fs}"] = float(bw)
                    oof_w[te] = float(bw)

                cv2_oof, st_oof = _blend_channel_per_mol(anc_cv2, sig_arr, s_mol, n_mol, w_by_mol=oof_w, mol_active_mask=r_mask)
                sp_oof = _cv2_to_sp(cv2_oof)
                res_oof = ctx["eval_sp_stacks"](sp_oof)

                vs_anc = {
                    md: {sl: _paired_ci_10k(res_oof["stack_0501"][md], anc_res["stack_0501"][md], m, n_boot=args.n_boot) for sl, m in slices.items()}
                    for md in ("noref", "twins", "nolib")
                }
                vs_0501 = {
                    md: {sl: _paired_ci_10k(res_oof["stack_0501"][md], res_base_0501["stack_0501"][md], m, n_boot=args.n_boot) for sl, m in slices.items()}
                    for md in ("noref", "twins", "nolib")
                }
                oof_cv2_report[anc_name][arm_id] = {
                    "chosen_w_by_fold": chosen,
                    "stdR_max_std_err": st_oof["max_std_err"],
                    "vs_anchor": vs_anc,
                    "vs_base_0501": vs_0501,
                }
                nr = vs_anc["noref"]
                nr0 = vs_0501["noref"]
                _log(
                    f"  [OOF {anc_name[:18]:18s} | {arm_id:24s}] w={list(chosen.values())} | "
                    f"vsAnc Env={nr['enveda_168']['delta']:+.5f} TB={nr['timsbench_17']['delta']:+.5f} "
                    f"PubNP={nr['public_np']['delta']:+.5f} GNPS={nr['gnps_timstof']['delta']:+.5f} "
                    f"All={nr['dev04_all']['delta']:+.5f}[{nr['dev04_all']['ci_lo']:+.4f},{nr['dev04_all']['ci_hi']:+.4f}] | "
                    f"vs0501 All={nr0['dev04_all']['delta']:+.5f}"
                )
                safe = int(nr0["enveda_168"]["delta"] >= 0.0 and nr0["timsbench_17"]["delta"] >= 0.0)
                sc_key = (safe, float(nr["dev04_all"]["delta"]))
                if sc_key > best_arm_score:
                    best_arm_score = sc_key
                    best_arm_key = arm_id
                    best_arm_sp_cv2 = (sp_oof, cv2_oof)
                # Always also send `rx_s15_nl_hybrid_all`, `non_nak`, and `has_na_k` to boardsim if nonzero OOF
                if sig_name == "rx_s15_nl_hybrid" and float(np.max(oof_w)) > 0.0:
                    tag = f"{'on0501' if anc_name == 'base_0501' else 'onFG3'}_{arm_id}"
                    candidate_sps_for_boardsim[tag] = (sp_oof, cv2_oof)

        if best_arm_key is not None and best_arm_sp_cv2 is not None:
            tag = f"best_{'on0501' if anc_name == 'base_0501' else 'onFG3'}_{best_arm_key}"
            candidate_sps_for_boardsim.setdefault(tag, best_arm_sp_cv2)

    # ---- 6. Coupled `boardsim_ac dev_2_3` In-DB Replay (`Class 2A`, `Class 2B`, `m7_probes`, `m6_sub1`) ----
    boardsim_indb: dict[str, Any] = {}
    if not args.skip_boardsim:
        _log("\n=== 6. Coupled `boardsim_ac dev_2_3` In-DB Replay (n_boot=10,000) ===")
        m7_data = json.loads(M7_PROBES_JSON.read_text(encoding="utf-8"))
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

        BAC._prepare_molecule_stage1_stage2 = _cached_raw_prep
        try:
            BAC.evaluate_profile_across_boards(bctx, boards, replace(spec_now13, name="_warmup"), precomputed_bdn_pairs=bdn_pairs)
        finally:
            BAC._prepare_molecule_stage1_stage2 = orig_prep
            bctx._prob_cache.clear()

        bs_res: dict[str, dict[str, Any]] = {}
        for aname, (sp_a, _cv2_a) in candidate_sps_for_boardsim.items():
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
                bs_res[aname] = BAC.evaluate_profile_across_boards(
                    bctx, boards, replace(spec_now13, name=aname), precomputed_bdn_pairs=bdn_pairs
                )
            finally:
                BAC._prepare_molecule_stage1_stage2 = orig_prep
                bctx._prob_cache.clear()

        base_bs = bs_res["base_0501"]
        base_m7_self = BAC.compute_expected_board_mrr(base_bs, base_bs, weight_presets=weight_presets, n_boot=200, seed=BAC.BASE_SEED)["presets"]["m7_probes"]
        boardsim_indb["base_0501_m7_probes"] = round(float(base_m7_self["mean_cand"]), 5)
        _log(f"  [PARITY] base_0501 boardsim_ac m7_probes = {boardsim_indb['base_0501_m7_probes']:.5f} (shipped ref = 0.50290)")

        fg3_bs = bs_res.get("anchor_fg3_s15_hyb_w018_non_nak")
        for aname, res_a in bs_res.items():
            if aname == "base_0501":
                continue
            cmp = BAC.compare_profiles(res_a, base_bs, n_boot=args.n_boot, seed=BAC.BASE_SEED)
            m7_all = BAC.compute_expected_board_mrr(res_a, base_bs, weight_presets=weight_presets, n_boot=args.n_boot, seed=BAC.BASE_SEED)
            m7_p = m7_all["presets"]["m7_probes"]
            m6_p = m7_all["presets"]["m6_sub1_calibrated"]
            by_s = cmp["by_stratum"]
            ent = {
                "vs_base_0501": {
                    "m7_probes": m7_p,
                    "m6_sub1_calibrated": m6_p,
                    "by_stratum": by_s,
                    "by_dataset": cmp.get("by_dataset", {}),
                }
            }
            if fg3_bs is not None and aname != "anchor_fg3_s15_hyb_w018_non_nak":
                cmp_f = BAC.compare_profiles(res_a, fg3_bs, n_boot=args.n_boot, seed=BAC.BASE_SEED)
                m7_f = BAC.compute_expected_board_mrr(res_a, fg3_bs, weight_presets=weight_presets, n_boot=args.n_boot, seed=BAC.BASE_SEED)["presets"]["m7_probes"]
                ent["vs_anchor_fg3_s15"] = {"m7_probes": m7_f, "by_stratum": cmp_f["by_stratum"]}
            boardsim_indb[aname] = ent
            _log(
                f"  [BOARDSIM {aname:36s}] m7={m7_p['mean_cand']:.5f} "
                f"({m7_p['delta']:+.5f} [{m7_p['ci_lo']:+.5f},{m7_p['ci_hi']:+.5f}]) m6={m6_p['delta']:+.5f} | "
                f"C1={by_s['Class1_twins']['delta']:+.5f} C2A={by_s['Class2A_coconut']['delta']:+.5f} "
                f"C2B={by_s['Class2B_unannot']['delta']:+.5f} C3A={by_s['Class3A_1hop']['delta']:+.5f}"
            )

    report = {
        "schema_version": "w31a_stage15_indb_boardsim_eval/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "prior_shrinkage_pct": 0.0,
        "n_boot": int(args.n_boot),
        "model_health_cli": mh_checks,
        "train_summary_s15": {
            "total_epoch": train_sum.get("total_epoch"),
            "best_val_score": train_sum.get("best_val_score"),
            "peak_vram_gb": train_sum.get("peak_vram_gb"),
            "init_val_non_e180": train_sum.get("init_val_non_e180"),
            "init_metasci_zs": train_sum.get("init_metasci_zs"),
            "history": train_sum.get("history"),
        },
        "eval_full_report_s15_checks": {
            "p3_pass": eval_rep.get("p3_pass"),
            "p3_blind_max_abs": eval_rep.get("p3_blind_max_abs"),
            "p3_stereo_max_abs_diff": eval_rep.get("p3_stereo_max_abs_diff"),
            "p3_stereo_n_checked": eval_rep.get("p3_stereo_n_checked"),
            "metasci_zs": eval_rep.get("metasci_zs"),
            "gpu_cpu_parity": eval_rep.get("gpu_cpu_parity"),
            "parity_pass": eval_rep.get("parity_pass"),
            "s_sel_p1_status": eval_rep.get("s_sel_p1_status"),
        },
        "standalone_mrr25": standalone_tbl,
        "s15_vs_ep16_paired": s15_vs_ep16,
        "adduct_breakdown": adduct_breakdown,
        "orthogonality": ortho,
        "pure_forward_ensembles": fwd_ens,
        "s02_exposure_did": s02,
        "combiner_v2_nested_5fold_oof": oof_cv2_report,
        "boardsim_ac_dev23_indb": boardsim_indb,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _log(f"Wrote {args.out_json} in {report['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
