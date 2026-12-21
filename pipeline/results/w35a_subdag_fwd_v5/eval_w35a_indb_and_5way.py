#!/usr/bin/env python3
"""Wave 35A (`SubDAG-512` Ep 16) — 0-CU Full Standalone, Adduct/Mass Slices, Orthogonality,
5-Way Pure-Forward Ensemble, S0-2 Exposure DiD, S_sel P1 Null Audit, Variance-Locked Nested 5-Fold OOF
`combiner_v2`, and Coupled `boardsim_ac dev_2_3` In-DB Replay.

Zero GPU compute (`0.0 CU`), zero CASMI reads, zero `sealed_1_3` reads, zero production edits.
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
from typing import Any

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
from pipeline.results.w29a_fiora_g3_graphormer import eval_w29a_stage1 as W29  # noqa: E402
from pipeline.subformula_ranker import scorer as SR_SCORER  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
FULL_DIR = OUT / "w35a_subdag_fwd_v5" / "colab_out" / "full"
DEFAULT_SUBDAG_SCORES = FULL_DIR / "dev04_scores_full.parquet"
DEFAULT_SSEL_NULL = FULL_DIR / "s_sel_p1_null_scores.parquet"
DEFAULT_FG3_S15 = Path(
    "/home/dean/mass-spec-w29a-fiora-g3-graphormer/build/w29a_fiora_g3_graphormer/colab_out_s15_s2/stage15/dev04_scores_full_s15.parquet"
)
DEFAULT_RX_S15 = Path(
    "/home/dean/mass-spec-w31a-ringexo-fwd-v4/build/w31a_ringexo_fwd_v4/colab_out_s15/stage15/dev04_scores_full_s15.parquet"
)
DEFAULT_RX_EP16 = Path(
    "/home/dean/mass-spec-w31a-ringexo-fwd-v4/build/w31a_ringexo_fwd_v4/colab_out/full/dev04_scores_full_best.parquet"
)
M7_PROBES_JSON = ROOT / "pipeline" / "results" / "w16_probe_calibration" / "m7_probes.json"
DEFAULT_OUT = RES_DIR / "eval_w35a_indb_and_5way_report.json"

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
        comb = (1.0 - w) * W29._zscore_1d(b_fill) + w * W29._zscore_1d(a_fill)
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
    ap.add_argument("--subdag-scores", type=Path, default=DEFAULT_SUBDAG_SCORES)
    ap.add_argument("--fg3-s15", type=Path, default=DEFAULT_FG3_S15)
    ap.add_argument("--rx-s15", type=Path, default=DEFAULT_RX_S15)
    ap.add_argument("--rx-ep16", type=Path, default=DEFAULT_RX_EP16)
    ap.add_argument("--ssel-null", type=Path, default=DEFAULT_SSEL_NULL)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--skip-boardsim", action="store_true", default=False)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    _log("=== 1. Official pipeline/model_health.py CLI checks ===")
    mh_checks = {
        "ep16_best_warmstart": _run_mh_cli(FULL_DIR / "subdag_best.record.json"),
        "phase0_ep5_from_init": _run_mh_cli(OUT / "w35a_subdag_fwd_v5" / "colab_out" / "phase0" / "subdag_best.record.json"),
    }
    for k, v in mh_checks.items():
        _log(f"  model_health[{k}]: rc={v['rc']} min_rel_l2={v.get('min_rel_l2')} ({v.get('min_rel_l2_module')})")

    _log("\n=== 2. Loading dev04_cube + up16 stack context ===")
    ctx = W29.load_stack_context(
        up16_pack_dir=W29.DEFAULT_UP16_PACK,
        up16_scored_dir=W29.DEFAULT_UP16_SCORED,
        w18b_scores_pq=W29.DEFAULT_W18B_SCORES,
    )
    mols = ctx["mols"]
    slices = ctx["slices"]
    n_mol = ctx["n_mol"]
    s_mol = ctx["s_mol"]
    sl_full = ctx["sl_full"]
    n_cands = len(sl_full)
    folds = mols["fold"].astype(str).to_numpy()
    fiora_u16 = ctx["w18b_cols"]["fiora_u16_hybrid"]

    sd = ctx["align_parquet"](args.subdag_scores, "subdag_")
    fg3_s15 = ctx["align_parquet"](args.fg3_s15, "fg3_") if args.fg3_s15.is_file() else None
    rx_s15 = ctx["align_parquet"](args.rx_s15, "ringexo_") if args.rx_s15.is_file() else None
    rx_ep16 = ctx["align_parquet"](args.rx_ep16, "ringexo_") if args.rx_ep16.is_file() else None

    _log("\n=== 3. Standalone MRR@25, Per-Adduct/Mass Slices, Orthogonality, & 5-Way Pure-Forward Ensembles ===")
    score_vecs: dict[str, np.ndarray] = {
        "glacier_v2": ctx["g2_bf"],
        "fiora_v2": fiora_u16,
        "subdag_ep16_hybrid": sd["subdag_u16_hybrid"],
        "subdag_ep16_entropy": sd["subdag_u16_entropy"],
        "subdag_ep16_cosine": sd["subdag_u16_cosine"],
    }
    if "subdag_u3_hybrid" in sd:
        score_vecs["subdag_ep16_u3_hybrid"] = sd["subdag_u3_hybrid"]
    if fg3_s15 is not None:
        score_vecs["fg3_s15_hybrid"] = fg3_s15["fg3_u16_hybrid"]
        score_vecs["fg3_s15_entropy"] = fg3_s15["fg3_u16_entropy"]
    if rx_ep16 is not None:
        score_vecs["rx_ep16_nl_hybrid"] = rx_ep16["ringexo_u16_nl_hybrid"]
    if rx_s15 is not None:
        score_vecs["rx_s15_nl_hybrid"] = rx_s15["ringexo_u16_nl_hybrid"]
        score_vecs["rx_s15_hybrid"] = rx_s15["ringexo_u16_hybrid"]
        score_vecs["rx_s15_entropy"] = rx_s15["ringexo_u16_entropy"]

    rr_map: dict[str, np.ndarray] = {}
    standalone_tbl: dict[str, Any] = {}
    for name, arr in score_vecs.items():
        rr, _ = W29.compute_standalone_mrr(sl_full, arr, n_mol)
        rr_map[name] = rr
        standalone_tbl[name] = {sl: round(float(rr[m].mean()), 5) for sl, m in slices.items()}
        _log(
            f"  [Standalone {name:22s}] Env={standalone_tbl[name]['enveda_168']:.5f} "
            f"TIMS={standalone_tbl[name]['timsbench_17']:.5f} PubNP={standalone_tbl[name]['public_np']:.5f} "
            f"GNPS={standalone_tbl[name]['gnps_timstof']:.5f} PubChem={standalone_tbl[name]['pubchem_only']:.5f} "
            f"All={standalone_tbl[name]['dev04_all']:.5f}"
        )

    # Per-adduct & mass breakdown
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
            for k in ("glacier_v2", "fiora_v2", "fg3_s15_hybrid", "rx_s15_nl_hybrid", "subdag_ep16_hybrid", "subdag_ep16_entropy"):
                if k in rr_map:
                    row[k] = round(float(rr_map[k][m].mean()), 5)
            tbl[aname] = row
        adduct_breakdown[ds_name] = tbl
        if ds_name == "enveda_natural_products":
            for aname in ("gt500Da", "M+Cl", "M+FA-H", "M+Na", "M+K", "has_na_k"):
                if aname in tbl:
                    r = tbl[aname]
                    _log(
                        f"  [Enveda {aname:8s} n={r['n']:2d}] SubDAG_hyb={r.get('subdag_ep16_hybrid')} "
                        f"SubDAG_ent={r.get('subdag_ep16_entropy')} | FG3={r.get('fg3_s15_hybrid')} "
                        f"RX_S15={r.get('rx_s15_nl_hybrid')} | G2={r.get('glacier_v2')}"
                    )

    # Pairwise Spearman orthogonality vs ALL 4 other forward simulators
    ortho = {
        "subdag_hyb_vs_glacier_v2": W29.compute_spearman_orthogonality(sl_full, sd["subdag_u16_hybrid"], ctx["g2_bf"], slices),
        "subdag_hyb_vs_fiora_v2": W29.compute_spearman_orthogonality(sl_full, sd["subdag_u16_hybrid"], fiora_u16, slices),
        "subdag_ent_vs_glacier_v2": W29.compute_spearman_orthogonality(sl_full, sd["subdag_u16_entropy"], ctx["g2_bf"], slices),
    }
    if fg3_s15 is not None:
        ortho["subdag_hyb_vs_fg3_s15"] = W29.compute_spearman_orthogonality(sl_full, sd["subdag_u16_hybrid"], fg3_s15["fg3_u16_hybrid"], slices)
    if rx_s15 is not None:
        ortho["subdag_hyb_vs_rx_s15"] = W29.compute_spearman_orthogonality(sl_full, sd["subdag_u16_hybrid"], rx_s15["ringexo_u16_nl_hybrid"], slices)
    for ok, ov in ortho.items():
        ev_o = ov.get("enveda_168", {})
        all_o = ov.get("dev04_all", {})
        _log(
            f"  [Ortho {ok:26s}] Enveda med_all={ev_o.get('median_spearman_all')} med_sf={ev_o.get('median_spearman_sf')} "
            f"| All med_all={all_o.get('median_spearman_all')} med_sf={all_o.get('median_spearman_sf')}"
        )

    # Pure-Forward Ensembles: 2-way -> 3-way -> 4-way -> 5-way!
    def _z(v: np.ndarray) -> np.ndarray:
        return _zscore_per_mol(v, s_mol, n_mol)

    z_g2 = _z(ctx["g2_bf"])
    z_fi2 = _z(fiora_u16)
    z_sd_h = _z(sd["subdag_u16_hybrid"])
    z_sd_e = _z(sd["subdag_u16_entropy"])
    rr_2way, _ = W29.compute_standalone_mrr(sl_full, 0.70 * z_g2 + 0.30 * z_fi2, n_mol)
    fwd_ens: dict[str, Any] = {
        "2way_g2_fi2_70_30": {sl: round(float(rr_2way[m].mean()), 5) for sl, m in slices.items()},
    }
    if fg3_s15 is not None and rx_s15 is not None:
        z_fg3 = _z(fg3_s15["fg3_u16_hybrid"])
        z_rx = _z(rx_s15["ringexo_u16_nl_hybrid"])
        rr_3way, _ = W29.compute_standalone_mrr(sl_full, 0.50 * z_g2 + 0.25 * z_fi2 + 0.25 * z_fg3, n_mol)
        rr_4way, _ = W29.compute_standalone_mrr(sl_full, 0.45 * z_g2 + 0.20 * z_fi2 + 0.20 * z_fg3 + 0.15 * z_rx, n_mol)
        fwd_ens["3way_g2_fi2_fg3s15"] = {sl: round(float(rr_3way[m].mean()), 5) for sl, m in slices.items()}
        fwd_ens["4way_g2_fi2_fg3s15_rxs15"] = {sl: round(float(rr_4way[m].mean()), 5) for sl, m in slices.items()}
        _log(
            f"  [FwdEns 3-Way] Env={fwd_ens['3way_g2_fi2_fg3s15']['enveda_168']:.5f} TIMS={fwd_ens['3way_g2_fi2_fg3s15']['timsbench_17']:.5f} "
            f"PubNP={fwd_ens['3way_g2_fi2_fg3s15']['public_np']:.5f} All={fwd_ens['3way_g2_fi2_fg3s15']['dev04_all']:.5f}"
        )
        _log(
            f"  [FwdEns 4-Way] Env={fwd_ens['4way_g2_fi2_fg3s15_rxs15']['enveda_168']:.5f} TIMS={fwd_ens['4way_g2_fi2_fg3s15_rxs15']['timsbench_17']:.5f} "
            f"PubNP={fwd_ens['4way_g2_fi2_fg3s15_rxs15']['public_np']:.5f} All={fwd_ens['4way_g2_fi2_fg3s15_rxs15']['dev04_all']:.5f}"
        )

        for lbl, vec, ref_rr in [
            ("pair_fg3_subdag_hyb_60_40", 0.60 * z_fg3 + 0.40 * z_sd_h, rr_map["fg3_s15_hybrid"]),
            ("pair_fg3_subdag_ent_60_40", 0.60 * z_fg3 + 0.40 * z_sd_e, rr_map["fg3_s15_hybrid"]),
            ("pair_rx_subdag_hyb_50_50", 0.50 * z_rx + 0.50 * z_sd_h, rr_map["rx_s15_nl_hybrid"]),
            ("4way_subdag_hyb_vs_3way", 0.45 * z_g2 + 0.20 * z_fi2 + 0.20 * z_fg3 + 0.15 * z_sd_h, rr_3way),
            ("4way_subdag_ent_vs_3way", 0.45 * z_g2 + 0.20 * z_fi2 + 0.20 * z_fg3 + 0.15 * z_sd_e, rr_3way),
            ("5way_38_16_18_14_14_hyb_vs_4way", 0.38 * z_g2 + 0.16 * z_fi2 + 0.18 * z_fg3 + 0.14 * z_rx + 0.14 * z_sd_h, rr_4way),
            ("5way_38_16_18_14_14_ent_vs_4way", 0.38 * z_g2 + 0.16 * z_fi2 + 0.18 * z_fg3 + 0.14 * z_rx + 0.14 * z_sd_e, rr_4way),
            ("5way_35_15_18_14_18_ent_vs_4way", 0.35 * z_g2 + 0.15 * z_fi2 + 0.18 * z_fg3 + 0.14 * z_rx + 0.18 * z_sd_e, rr_4way),
            ("5way_equal20_ent_vs_4way", 0.20 * z_g2 + 0.20 * z_fi2 + 0.20 * z_fg3 + 0.20 * z_rx + 0.20 * z_sd_e, rr_4way),
        ]:
            rr_c, _ = W29.compute_standalone_mrr(sl_full, vec, n_mol)
            fwd_ens[lbl] = {sl: _paired_ci_10k(rr_c, ref_rr, m, n_boot=args.n_boot) for sl, m in slices.items()}
            _log(
                f"  [FwdEns {lbl:32s}] Env={fwd_ens[lbl]['enveda_168']['cand']:.5f}({fwd_ens[lbl]['enveda_168']['delta']:+.5f}) "
                f"TIMS={fwd_ens[lbl]['timsbench_17']['cand']:.5f}({fwd_ens[lbl]['timsbench_17']['delta']:+.5f}) "
                f"PubNP={fwd_ens[lbl]['public_np']['cand']:.5f}({fwd_ens[lbl]['public_np']['delta']:+.5f}) "
                f"All={fwd_ens[lbl]['dev04_all']['cand']:.5f}({fwd_ens[lbl]['dev04_all']['delta']:+.5f} "
                f"[{fwd_ens[lbl]['dev04_all']['ci_lo']:+.5f},{fwd_ens[lbl]['dev04_all']['ci_hi']:+.5f}])"
            )

    # ---- 4. S0-2 Exposure DiD & S_sel P1 Null Audit ----
    _log("\n=== 4. S0-2 Exposure DiD & S_sel P1 Foreign-Donor Null Audit ===")
    w28a_mols_p = Path("/home/dean/mass-spec-w28a-massformer-bidir-np/build/w28a_massformer_bidir_np/pack/molecules.parquet")
    s02 = W29.compute_exposure_did(sl_full, mols, sd["subdag_u16_hybrid"], ctx["f2_v"], w28a_mols_p)
    ta = s02.get("train_all", {})
    tp_did = ta.get("train_pos", {}).get("did_signal_minus_control", {})
    _log(
        f"  S0-2: overlap={s02.get('dev04_answer_train_overlap')} "
        f"train_all_dz={tp_did.get('mean')} CI={tp_did.get('ci95')} "
        f"verdict={ta.get('gate', {}).get('status_strict')}"
    )
    ssel_audit: dict[str, Any] = {}
    if args.ssel_null.is_file():
        p1_df = pd.read_parquet(args.ssel_null)
        sc_p1 = p1_df["score"].to_numpy(dtype=np.float64)
        fin = sc_p1[np.isfinite(sc_p1)]
        ssel_audit = {
            "n_rows": len(p1_df),
            "mean": round(float(fin.mean()), 5),
            "median": round(float(np.median(fin)), 5),
            "p95": round(float(np.percentile(fin, 95)), 5),
            "p99": round(float(np.percentile(fin, 99)), 5),
            "frac_gt_05": round(float((fin > 0.5).mean()), 6),
        }
        _log(f"  S_sel P1 null audit: {ssel_audit}")

    # ---- 5. Dedicated-Slot `combiner_v2` Nested 5-Fold OOF ----
    _log("\n=== 5. Dedicated-Slot `combiner_v2` Nested 5-Fold OOF (stdR==1.0, 0% prior shrinkage, w>=0) ===")
    cv2_ship, _ = scv2.load_config(ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json")
    w_ship = rank_combiner.resolve(J.ENS4_WEIGHT_SET)
    b_w, c_w = float(w_ship["b"]), float(w_ship["c"])
    regimes = mols["regime"].astype(str).tolist()
    fla_sl = ctx["fla_sl"]

    scans_df = pd.read_parquet(W29.DEFAULT_UP16_PACK / "up16_scans_meta.parquet").sort_values("scan_global_id").reset_index(drop=True)
    nak_scan_mols = set(scans_df[scans_df["adduct"].isin(["[M+Na]+", "[M+K]+"])]["mol_idx"].astype(int).unique().tolist())
    non_nak_scans = np.array([mi not in nak_scan_mols for mi in range(n_mol)], dtype=bool)
    has_nak_scans = ~non_nak_scans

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

    g2_0501, _ = W29.blend_three_forward_into_glacier_slot(ctx["g2_v"], fiora_u16, None, s_mol, n_mol, w_fiora=0.14, w_fg3=0.0, fill_na_k=True)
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
        cv2_fg3, _ = _blend_channel_per_mol(cv2_0501, fg3_s15["fg3_u16_hybrid"], s_mol, n_mol, w_by_mol=0.18, mol_active_mask=non_nak_scans)
        sp_fg3 = _cv2_to_sp(cv2_fg3)
        res_fg3 = ctx["eval_sp_stacks"](sp_fg3)
        anchors_cv2["base_0501_plus_fg3_s15"] = (cv2_fg3, sp_fg3, res_fg3)
        _log(
            f"  [Anchor +FG3_S15 w0.18 non_nak] Env={res_fg3['stack_0501']['noref'][slices['enveda_168']].mean():.5f} "
            f"TIMS={res_fg3['stack_0501']['noref'][slices['timsbench_17']].mean():.5f} "
            f"All={res_fg3['stack_0501']['noref'].mean():.5f}"
        )
        if rx_s15 is not None:
            cv2_fg3_rx, _ = _blend_channel_per_mol(cv2_fg3, rx_s15["ringexo_u16_nl_hybrid"], s_mol, n_mol, w_by_mol=0.10, mol_active_mask=None)
            sp_fg3_rx = _cv2_to_sp(cv2_fg3_rx)
            res_fg3_rx = ctx["eval_sp_stacks"](sp_fg3_rx)
            anchors_cv2["base_0501_plus_fg3_rx_4way"] = (cv2_fg3_rx, sp_fg3_rx, res_fg3_rx)
            _log(
                f"  [Anchor +FG3_S15 +RX_S15 w0.10] Env={res_fg3_rx['stack_0501']['noref'][slices['enveda_168']].mean():.5f} "
                f"TIMS={res_fg3_rx['stack_0501']['noref'][slices['timsbench_17']].mean():.5f} "
                f"All={res_fg3_rx['stack_0501']['noref'].mean():.5f}"
            )

    routing_masks = {"all": None, "non_nak": non_nak_scans, "has_na_k": has_nak_scans}
    sd_signals = {"subdag_hybrid": sd["subdag_u16_hybrid"], "subdag_entropy": sd["subdag_u16_entropy"]}

    oof_cv2_report: dict[str, Any] = {}
    candidate_sps_for_boardsim: dict[str, tuple[np.ndarray, np.ndarray]] = {"base_0501": (sp_base_0501, cv2_0501)}
    for ak in ("base_0501_plus_fg3_s15", "base_0501_plus_fg3_rx_4way"):
        if ak in anchors_cv2:
            candidate_sps_for_boardsim[ak] = (anchors_cv2[ak][1], anchors_cv2[ak][0])

    for anc_name, (anc_cv2, _anc_sp, anc_res) in anchors_cv2.items():
        oof_cv2_report[anc_name] = {}
        for sig_name, sig_arr in sd_signals.items():
            for r_name, r_mask in routing_masks.items():
                arm_id = f"{sig_name}_{r_name}"
                grid_rr: dict[float, dict[str, Any]] = {}
                for w in WEIGHT_GRID:
                    if w == 0.0:
                        grid_rr[w] = anc_res
                    else:
                        c_w_vec, _ = _blend_channel_per_mol(anc_cv2, sig_arr, s_mol, n_mol, w_by_mol=w, mol_active_mask=r_mask)
                        grid_rr[w] = ctx["eval_sp_stacks"](_cv2_to_sp(c_w_vec))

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
                    f"  [OOF {anc_name:24s} | {arm_id:22s}] w={list(chosen.values())} | "
                    f"vsAnc Env={nr['enveda_168']['delta']:+.5f} TB={nr['timsbench_17']['delta']:+.5f} "
                    f"PubNP={nr['public_np']['delta']:+.5f} GNPS={nr['gnps_timstof']['delta']:+.5f} "
                    f"All={nr['dev04_all']['delta']:+.5f}[{nr['dev04_all']['ci_lo']:+.4f},{nr['dev04_all']['ci_hi']:+.4f}] | "
                    f"vs0501 All={nr0['dev04_all']['delta']:+.5f}"
                )
                if anc_name == "base_0501" and arm_id in ("subdag_hybrid_non_nak", "subdag_entropy_non_nak") and float(np.max(oof_w)) > 0.0:
                    candidate_sps_for_boardsim[f"{anc_name}__{arm_id}"] = (sp_oof, cv2_oof)

    # Also add pooled 4-way & 5-way non_nak multi-forward arms (equal post-cv2 dilution budget)
    if fg3_s15 is not None and rx_s15 is not None:
        z_fg3_s = _zscore_per_mol(fg3_s15["fg3_u16_hybrid"], s_mol, n_mol)
        z_rx_s = _zscore_per_mol(rx_s15["ringexo_u16_nl_hybrid"], s_mol, n_mol)
        z_sd_es = _zscore_per_mol(sd["subdag_u16_entropy"], s_mol, n_mol)
        for p_lbl, p_sig in [
            ("pooled_4way_fg3_rx_non_nak_w20", 0.60 * z_fg3_s + 0.40 * z_rx_s),
            ("pooled_5way_fg3_rx_sd_ent_non_nak_w20", 0.45 * z_fg3_s + 0.25 * z_rx_s + 0.30 * z_sd_es),
        ]:
            cv_p, _ = _blend_channel_per_mol(cv2_0501, p_sig, s_mol, n_mol, w_by_mol=0.20, mol_active_mask=non_nak_scans)
            candidate_sps_for_boardsim[p_lbl] = (_cv2_to_sp(cv_p), cv_p)

    # ---- 6. Coupled `boardsim_ac dev_2_3` In-DB Replay ----
    boardsim_indb: dict[str, Any] = {}
    if not args.skip_boardsim:
        _log("\n=== 6. Coupled `boardsim_ac dev_2_3` In-DB Replay (n_boot=10,000) ===")
        m7_weights = json.loads(M7_PROBES_JSON.read_text(encoding="utf-8"))["weights"]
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
                if matched == 0:
                    arm_cache[k] = (df0, excl)
                    return df0, excl
                sp_all[sl_idx] = new_sl
                tot[sl_idx] = tot[sl_idx] + (new_sl - old_sl)
                df_n = df0.copy()
                df_n["sp_all"] = sp_all
                df_n["tot_base"] = tot
                arm_cache[k] = (df_n, excl)
                return df_n, excl

            BAC._prepare_molecule_stage1_stage2 = _prep_a
            try:
                bctx._prob_cache.clear()
                bs_res[aname] = BAC.evaluate_profile_across_boards(bctx, boards, replace(spec_now13, name=aname), precomputed_bdn_pairs=bdn_pairs)
            finally:
                BAC._prepare_molecule_stage1_stage2 = orig_prep
                bctx._prob_cache.clear()

        ref_0501 = bs_res["base_0501"]
        ref_fg3 = bs_res.get("base_0501_plus_fg3_s15")
        ref_4way = bs_res.get("base_0501_plus_fg3_rx_4way")
        ref_p4w = bs_res.get("pooled_4way_fg3_rx_non_nak_w20")

        def _strata_delta(rc: dict[str, Any], rb: dict[str, Any]) -> dict[str, Any]:
            out_s: dict[str, Any] = {}
            mc, sc = rc["_mrr_flat"], rc["_strata_flat"]
            mb, sb = rb["_mrr_flat"], rb["_strata_flat"]
            for st in BAC.STRATA:
                mask_c = sc == st
                mask_b = sb == st
                vc = float(mc[mask_c].mean()) if mask_c.any() else 0.0
                vb = float(mb[mask_b].mean()) if mask_b.any() else 0.0
                out_s[st] = {"cand": round(vc, 5), "base": round(vb, 5), "delta": round(vc - vb, 5)}
            return out_s

        for aname, r in bs_res.items():
            c0 = BAC.compute_expected_board_mrr(r, ref_0501, weight_presets=weight_presets, n_boot=args.n_boot, seed=BAC.BASE_SEED)
            p_m7 = c0["presets"]["m7_probes"]
            p_m6 = c0["presets"]["m6_sub1_calibrated"]
            by_st = _strata_delta(r, ref_0501)
            ent: dict[str, Any] = {
                "m7_probes_vs_0501": p_m7,
                "m6_sub1_vs_0501": p_m6,
                "by_stratum_vs_0501": by_st,
            }
            if ref_fg3 is not None and aname != "base_0501_plus_fg3_s15":
                cfg = BAC.compute_expected_board_mrr(r, ref_fg3, weight_presets=weight_presets, n_boot=args.n_boot, seed=BAC.BASE_SEED)
                ent["m7_probes_vs_fg3"] = cfg["presets"]["m7_probes"]
            if ref_4way is not None and aname != "base_0501_plus_fg3_rx_4way":
                c4w = BAC.compute_expected_board_mrr(r, ref_4way, weight_presets=weight_presets, n_boot=args.n_boot, seed=BAC.BASE_SEED)
                ent["m7_probes_vs_4way"] = c4w["presets"]["m7_probes"]
            if ref_p4w is not None and aname != "pooled_4way_fg3_rx_non_nak_w20":
                cp4 = BAC.compute_expected_board_mrr(r, ref_p4w, weight_presets=weight_presets, n_boot=args.n_boot, seed=BAC.BASE_SEED)
                ent["m7_probes_vs_pooled_4way"] = cp4["presets"]["m7_probes"]
            boardsim_indb[aname] = ent
            _log(
                f"  [BoardSim In-DB {aname:44s}] m7={p_m7['mean_cand']:.5f}({p_m7['delta']:+.5f} [{p_m7['ci_lo']:+.5f},{p_m7['ci_hi']:+.5f}]) "
                f"| m6={p_m6['delta']:+.5f} | 2A={by_st['Class2A_coconut']['delta']:+.5f} 2B={by_st['Class2B_unannot']['delta']:+.5f}"
            )

    report = {
        "schema_version": "w35a_subdag_indb_5way_report/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "model_health_cli": mh_checks,
        "standalone_mrr25": standalone_tbl,
        "adduct_mass_breakdown": adduct_breakdown,
        "orthogonality_spearman": ortho,
        "pure_forward_ensembles": fwd_ens,
        "s0_2_exposure_did": s02,
        "s_sel_p1_null_audit": ssel_audit,
        "combiner_v2_nested_oof": oof_cv2_report,
        "boardsim_dev23_indb": boardsim_indb,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {args.out_json} in {report['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
