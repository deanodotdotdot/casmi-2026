"""Idea #67 kill-test: Energy-Matched Reference Blending inside Hard S5 Library Promotion.

Sweeps `w_ce in {0.65, 0.75, 0.85}` x `delta_ce in {15, 20}` eV via strict 5-fold OOF on dev04
against `wave_d_s4_t1a_v2_t1c` (and checks parity with W9-G `metasci_clean.parquet` overlay),
plus a matched random-CE negative control and stepped-interval CE sensitivity check.

DROP thresholds:
  - 5-fold OOF `np_0_4 noref < +0.0035`
  - 5-fold OOF `np_0_4 has_ref_twins < -0.0015`
  - 5-fold OOF `enveda_0_4 twins < -0.0025`
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from pipeline.evaluation import judge
from pipeline.results.track1a_w10d_lib_guards.common import (
    FOLDS,
    W10DDev04Harness,
    format_diff,
    reduce_pairs_with_ce_blend,
    summarize_against_base,
)

OUT_DIR = Path(__file__).resolve().parent
W_CE_GRID = (0.65, 0.75, 0.85)
DELTA_CE_GRID = (15.0, 20.0)


def _pair_ce_matched_mask(
    d: dict[str, Any],
    ref_ce_mean: np.ndarray,
    ref_ce_min: np.ndarray,
    ref_ce_max: np.ndarray,
    delta_ce: float,
    *,
    ce_mode: str = "mean",
) -> np.ndarray:
    pairs = d["pairs"]
    all_s = pairs["all_s"]
    all_r = pairs["all_r"]
    if len(all_s) == 0:
        return np.zeros(0, dtype=bool)
    if ce_mode == "mean":
        qc = d["q_ce_mean"][all_s]
        rc = ref_ce_mean[all_r]
        return np.isfinite(qc) & np.isfinite(rc) & (np.abs(qc - rc) <= float(delta_ce))
    if ce_mode == "interval":
        qlo, qhi = d["q_ce_min"][all_s], d["q_ce_max"][all_s]
        rlo, rhi = ref_ce_min[all_r], ref_ce_max[all_r]
        valid = np.isfinite(qlo) & np.isfinite(rlo)
        dist = np.maximum(0.0, np.maximum(qlo - rhi, rlo - qhi))
        return valid & (dist <= float(delta_ce))
    raise ValueError(f"Unknown ce_mode: {ce_mode}")


def run_sweep(
    harness: W10DDev04Harness,
    ref_ce_mean: np.ndarray,
    ref_ce_min: np.ndarray,
    ref_ce_max: np.ndarray,
    *,
    ce_mode: str = "mean",
    label: str = "mean_ce",
) -> dict[str, Any]:
    pb = float(harness.cfg.library_polarity_blend)
    rr_by_key: dict[tuple[float, float], dict[str, np.ndarray]] = {}
    fixed_reports: dict[str, Any] = {}
    blend_counts: dict[str, dict[str, int]] = {}

    for delta_ce in DELTA_CE_GRID:
        # Precompute matched masks per (ds, mode)
        masks_by_dm: dict[tuple[str, str], np.ndarray] = {}
        for mode in ("noref", "twins"):
            for ds in judge.DC.DEV_DATASETS:
                d = harness.cache[(ds, mode)]
                masks_by_dm[(ds, mode)] = _pair_ce_matched_mask(
                    d, ref_ce_mean, ref_ce_min, ref_ce_max, delta_ce, ce_mode=ce_mode
                )
        for w_ce in W_CE_GRID:
            lib_map: dict[tuple[str, str], np.ndarray] = {}
            c_counts: dict[str, int] = {}
            for mode in ("noref", "twins"):
                for ds in judge.DC.DEV_DATASETS:
                    d = harness.cache[(ds, mode)]
                    lib_b, n_b = reduce_pairs_with_ce_blend(
                        len(d["mol_arr"]),
                        d["pairs"],
                        polarity_blend=pb,
                        w_ce=w_ce,
                        matched_mask=masks_by_dm[(ds, mode)],
                    )
                    # Verify bit-exact untouched when query has zero finite CEs (timsbench, gnps)
                    if not np.isfinite(d["q_ce_mean"]).any():
                        assert np.array_equal(lib_b, d["lib"], equal_nan=True), f"Non-zero diff on null-CE dataset {ds}/{mode}!"
                    lib_map[(ds, mode)] = lib_b
                    c_counts[f"{ds}_{mode}"] = n_b
            rr_c, _ = harness.evaluate(lib_by_ds_mode=lib_map, modes=("noref", "twins", "nolib"), recompute_t1c=True)
            # Verify nolib exact invariance
            assert np.array_equal(rr_c["nolib"], harness.base_rr["nolib"]), "nolib changed!"
            rr_by_key[(w_ce, delta_ce)] = rr_c
            cell = f"w{w_ce:.2f}_d{int(delta_ce)}"
            fixed_reports[cell] = summarize_against_base(
                rr_c, harness.base_rr, harness.masks, harness.has_ref_mask, modes=("noref", "twins", "nolib")
            )
            blend_counts[cell] = c_counts

    # Strict 5-fold OOF selection over the 6 grid cells (with baseline fallback if no cell passes train guards)
    folds = harness.folds
    m_np = harness.masks["np_0_4"]
    m_np_hrt = m_np & harness.has_ref_mask
    m_env = harness.masks["enveda_0_4"]

    oof_rr = {mode: harness.base_rr[mode].copy() for mode in ("noref", "twins", "nolib")}
    per_fold_selection: dict[str, Any] = {}
    for f in FOLDS:
        in_f = folds == f
        tr_f = (~in_f) & np.isin(folds, list(FOLDS))
        best_key: tuple[float, float] | None = None
        best_np_nr = -1e9
        tr_table = {}
        for delta_ce in DELTA_CE_GRID:
            for w_ce in W_CE_GRID:
                rr_c = rr_by_key[(w_ce, delta_ce)]
                d_np_nr = float((rr_c["noref"][m_np & tr_f] - harness.base_rr["noref"][m_np & tr_f]).mean())
                d_np_tw = float((rr_c["twins"][m_np & tr_f] - harness.base_rr["twins"][m_np & tr_f]).mean())
                d_np_hrt = float((rr_c["twins"][m_np_hrt & tr_f] - harness.base_rr["twins"][m_np_hrt & tr_f]).mean())
                d_env_tw = float((rr_c["twins"][m_env & tr_f] - harness.base_rr["twins"][m_env & tr_f]).mean())
                ok = (d_np_hrt >= -0.0015) and (d_env_tw >= -0.0025)
                cell = f"w{w_ce:.2f}_d{int(delta_ce)}"
                tr_table[cell] = {
                    "tr_np_nr": round(d_np_nr, 6),
                    "tr_np_tw": round(d_np_tw, 6),
                    "tr_np_hrt": round(d_np_hrt, 6),
                    "tr_env_tw": round(d_env_tw, 6),
                    "passes_guard": ok,
                }
                if ok and d_np_nr > best_np_nr:
                    best_np_nr = d_np_nr
                    best_key = (w_ce, delta_ce)
        if best_key is not None and best_np_nr > 0.0:
            sel_name = f"w{best_key[0]:.2f}_d{int(best_key[1])}"
            for mode in ("noref", "twins", "nolib"):
                oof_rr[mode][in_f] = rr_by_key[best_key][mode][in_f]
        else:
            sel_name = "baseline"
        per_fold_selection[f] = {"selected": sel_name, "train_table": tr_table}

    oof_report = summarize_against_base(
        oof_rr, harness.base_rr, harness.masks, harness.has_ref_mask, modes=("noref", "twins", "nolib")
    )

    print(f"\n=== Idea #67 [{label}] Fixed Grid vs baseline ===", flush=True)
    hdr = f"{'cell':>10s} | {'np_nr':>22s} | {'np_tw':>22s} | {'np_hrt':>22s} | {'env_nr':>22s} | {'env_tw':>22s} | {'dev_nr':>22s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for delta_ce in DELTA_CE_GRID:
        for w_ce in W_CE_GRID:
            cell = f"w{w_ce:.2f}_d{int(delta_ce)}"
            r = fixed_reports[cell]
            print(
                f"{cell:>10s} | "
                f"{r['noref']['np_0_4']['diff']:+.4f} [{r['noref']['np_0_4']['lo']:+.3f},{r['noref']['np_0_4']['hi']:+.3f}] | "
                f"{r['twins']['np_0_4']['diff']:+.4f} [{r['twins']['np_0_4']['lo']:+.3f},{r['twins']['np_0_4']['hi']:+.3f}] | "
                f"{r['twins']['np_0_4_has_ref']['diff']:+.4f} [{r['twins']['np_0_4_has_ref']['lo']:+.3f},{r['twins']['np_0_4_has_ref']['hi']:+.3f}] | "
                f"{r['noref']['enveda_0_4']['diff']:+.4f} [{r['noref']['enveda_0_4']['lo']:+.3f},{r['noref']['enveda_0_4']['hi']:+.3f}] | "
                f"{r['twins']['enveda_0_4']['diff']:+.4f} [{r['twins']['enveda_0_4']['lo']:+.3f},{r['twins']['enveda_0_4']['hi']:+.3f}] | "
                f"{r['noref']['dev_0_4']['diff']:+.4f} [{r['noref']['dev_0_4']['lo']:+.3f},{r['noref']['dev_0_4']['hi']:+.3f}]",
                flush=True,
            )

    print(f"\n--- [{label}] Strict 5-fold OOF ---", flush=True)
    print("Per-fold selections:", {f: per_fold_selection[f]["selected"] for f in FOLDS}, flush=True)
    for mode, sl in (
        ("noref", "np_0_4"),
        ("twins", "np_0_4"),
        ("twins", "np_0_4_has_ref"),
        ("noref", "enveda_0_4"),
        ("twins", "enveda_0_4"),
        ("noref", "timsbench"),
        ("noref", "np_cho"),
        ("noref", "dev_pubchem_only"),
        ("noref", "dev_0_4"),
        ("twins", "dev_0_4"),
        ("nolib", "np_0_4"),
    ):
        print(f"  {mode:5s} {sl:18s}: {format_diff(oof_report[mode][sl])}", flush=True)

    return {
        "label": label,
        "ce_mode": ce_mode,
        "fixed": fixed_reports,
        "blend_counts": blend_counts,
        "oof_selections": per_fold_selection,
        "oof": oof_report,
    }


def main() -> None:
    t0 = time.time()
    print("=== Loading base dev04 harness (wave_d_s4_t1a_v2_t1c) ===", flush=True)
    harness = W10DDev04Harness(use_metasci=False)

    # 1. Primary: scalar mean CE matching
    res_mean = run_sweep(
        harness, harness.ref_ce_mean, harness.ref_ce_min, harness.ref_ce_max,
        ce_mode="mean", label="mean_ce",
    )

    # 2. Sensitivity: stepped-interval CE matching
    res_interval = run_sweep(
        harness, harness.ref_ce_mean, harness.ref_ce_min, harness.ref_ce_max,
        ce_mode="interval", label="interval_ce",
    )

    # 3. Matched negative control: randomly permute finite reference CEs across the reference library (seed=42)
    rng = np.random.default_rng(42)
    rand_mean = harness.ref_ce_mean.copy()
    fin_idx = np.flatnonzero(np.isfinite(rand_mean))
    rand_mean[fin_idx] = rng.permutation(rand_mean[fin_idx])
    res_random = run_sweep(
        harness, rand_mean, rand_mean, rand_mean,
        ce_mode="mean", label="random_ce_control",
    )

    # 4. MetaSci overlay check (wave_d_s4_t1a_v2_t1c + metasci_clean.parquet)
    print("\n=== Loading MetaSci overlay dev04 harness ===", flush=True)
    harness_ms = W10DDev04Harness(use_metasci=True)
    res_metasci = run_sweep(
        harness_ms, harness_ms.ref_ce_mean, harness_ms.ref_ce_min, harness_ms.ref_ce_max,
        ce_mode="mean", label="metasci_overlay_mean_ce",
    )

    # Check verdict against DROP thresholds on primary OOF
    o = res_mean["oof"]
    np_nr = o["noref"]["np_0_4"]["diff"]
    np_hrt = o["twins"]["np_0_4_has_ref"]["diff"]
    env_tw = o["twins"]["enveda_0_4"]["diff"]
    passes = (np_nr >= 0.0035) and (np_hrt >= -0.0015) and (env_tw >= -0.0025)
    verdict = "CANDIDATE_KEEP" if passes else "DROP"
    print(f"\n=== Idea #67 Verdict: {verdict} (OOF np_nr={np_nr:+.4f}, np_hrt={np_hrt:+.4f}, env_tw={env_tw:+.4f}) [{time.time() - t0:.1f}s] ===", flush=True)

    out = {
        "idea": "#67",
        "verdict": verdict,
        "thresholds": {"np_0_4_noref_min": 0.0035, "np_0_4_has_ref_twins_min": -0.0015, "enveda_0_4_twins_min": -0.0025},
        "mean_ce": res_mean,
        "interval_ce": res_interval,
        "random_ce_control": res_random,
        "metasci_overlay_mean_ce": res_metasci,
        "seconds": round(time.time() - t0, 1),
    }
    (OUT_DIR / "exp67_ce_blend.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {OUT_DIR / 'exp67_ce_blend.json'}", flush=True)


if __name__ == "__main__":
    main()
