"""Idea #49c kill-test: Strict 5-fold OOF check of `t1a_v2` unweighted `library_cutoff`
in `{0.75, 0.77, 0.78, 0.79}` (plus `0.76, 0.80` for completeness) on top of `wave_d_s4_t1a_v2_t1c`.

Gate requirements:
  - `np_0_4 twins >= -0.0015`
  - `np_0_4 has_ref_twins >= -0.0015`
  - `enveda_0_4 twins >= -0.0030`
  - Check per-fold stability across all 5 folds (`0..4`).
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
from pipeline.isomer_rank import library_match as LM
from pipeline.results.track1_w9d_analogue_prior.common import (
    Dev04T1Av2T1CHarness,
    format_diff,
    paired_diff,
    summarize_against_base,
)

OUT_DIR = Path(__file__).resolve().parent
GRID_ALL = (0.75, 0.76, 0.77, 0.78, 0.79, 0.80)
GRID_OOF = (0.75, 0.77, 0.78, 0.79)
FOLDS = ("0", "1", "2", "3", "4")


def main() -> None:
    t0 = time.time()
    print("Loading Dev04T1Av2T1CHarness...", flush=True)
    harness = Dev04T1Av2T1CHarness()
    cfg = harness.cfg

    rr_by_cut: dict[float, dict[str, np.ndarray]] = {}
    fixed_reports: dict[str, Any] = {}

    for cut in GRID_ALL:
        if abs(cut - float(cfg.library_cutoff)) < 1e-12:
            rr_by_cut[cut] = harness.base_rr
            fixed_reports[f"{cut:.2f}"] = summarize_against_base(
                harness.base_rr, harness.base_rr, harness.masks, harness.has_ref_mask, modes=("noref", "twins", "nolib")
            )
            continue
        cut_map: dict[tuple[str, str], np.ndarray] = {}
        for mode in ("noref", "twins"):
            for ds in judge.DC.DEV_DATASETS:
                d = harness.cache[(ds, mode)]
                cut_map[(ds, mode)] = LM.effective_library_cutoff(
                    float(cut),
                    d["mol_arr"],
                    d["sp"],
                    e180_mask=d["e180_mask"],
                    e180_high_gate_cutoff=float(cfg.e180_high_gate_cutoff),
                    light_cutoff=cfg.library_light_cutoff,
                    light_precursor_mz=float(cfg.library_light_precursor_mz),
                )
        rr_c, _ = harness.evaluate(cut_by_ds_mode=cut_map, modes=("noref", "twins", "nolib"), recompute_t1c=True)
        rr_by_cut[cut] = rr_c
        rep = summarize_against_base(rr_c, harness.base_rr, harness.masks, harness.has_ref_mask, modes=("noref", "twins", "nolib"))
        fixed_reports[f"{cut:.2f}"] = rep

    print("\n=== Idea #49c Fixed Unweighted Cutoffs vs wave_d_s4_t1a_v2_t1c (cut=0.75) ===", flush=True)
    hdr = f"{'cut':>5s} | {'np_nr':>18s} | {'np_tw':>18s} | {'np_hrt':>18s} | {'env_nr':>18s} | {'env_tw':>18s} | {'dev_nr':>18s} | {'dev_tw':>18s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for cut in GRID_ALL:
        r = fixed_reports[f"{cut:.2f}"]
        print(
            f"{cut:5.2f} | "
            f"{r['noref']['np_0_4']['diff']:+.4f} [{r['noref']['np_0_4']['lo']:+.3f},{r['noref']['np_0_4']['hi']:+.3f}] | "
            f"{r['twins']['np_0_4']['diff']:+.4f} [{r['twins']['np_0_4']['lo']:+.3f},{r['twins']['np_0_4']['hi']:+.3f}] | "
            f"{r['twins']['np_0_4_has_ref']['diff']:+.4f} [{r['twins']['np_0_4_has_ref']['lo']:+.3f},{r['twins']['np_0_4_has_ref']['hi']:+.3f}] | "
            f"{r['noref']['enveda_0_4']['diff']:+.4f} [{r['noref']['enveda_0_4']['lo']:+.3f},{r['noref']['enveda_0_4']['hi']:+.3f}] | "
            f"{r['twins']['enveda_0_4']['diff']:+.4f} [{r['twins']['enveda_0_4']['lo']:+.3f},{r['twins']['enveda_0_4']['hi']:+.3f}] | "
            f"{r['noref']['dev_0_4']['diff']:+.4f} [{r['noref']['dev_0_4']['lo']:+.3f},{r['noref']['dev_0_4']['hi']:+.3f}] | "
            f"{r['twins']['dev_0_4']['diff']:+.4f} [{r['twins']['dev_0_4']['lo']:+.3f},{r['twins']['dev_0_4']['hi']:+.3f}]",
            flush=True,
        )

    # Strict 5-fold OOF over GRID_OOF = {0.75, 0.77, 0.78, 0.79}
    folds = harness.folds
    m_np = harness.masks["np_0_4"]
    m_np_hrt = m_np & harness.has_ref_mask
    m_env = harness.masks["enveda_0_4"]
    m_dev = harness.masks["dev_0_4"]

    oof_rr = {mode: harness.base_rr[mode].copy() for mode in ("noref", "twins", "nolib")}
    per_fold_selection: dict[str, Any] = {}
    per_fold_grid: dict[str, dict[str, Any]] = {}

    for f in FOLDS:
        in_f = folds == f
        tr_f = (~in_f) & np.isin(folds, list(FOLDS))
        # Evaluate each candidate on train folds
        best_cut = 0.75
        best_np_nr = -1e9
        tr_table = {}
        for cut in GRID_OOF:
            d_np_nr = float((rr_by_cut[cut]["noref"][m_np & tr_f] - harness.base_rr["noref"][m_np & tr_f]).mean())
            d_np_tw = float((rr_by_cut[cut]["twins"][m_np & tr_f] - harness.base_rr["twins"][m_np & tr_f]).mean())
            d_np_hrt = float((rr_by_cut[cut]["twins"][m_np_hrt & tr_f] - harness.base_rr["twins"][m_np_hrt & tr_f]).mean())
            d_env_tw = float((rr_by_cut[cut]["twins"][m_env & tr_f] - harness.base_rr["twins"][m_env & tr_f]).mean())
            ok = (d_np_tw >= -0.0015) and (d_np_hrt >= -0.0015) and (d_env_tw >= -0.0030)
            tr_table[f"{cut:.2f}"] = {
                "tr_np_nr": round(d_np_nr, 6),
                "tr_np_tw": round(d_np_tw, 6),
                "tr_np_hrt": round(d_np_hrt, 6),
                "tr_env_tw": round(d_env_tw, 6),
                "passes_gate": ok,
            }
            if ok and d_np_nr > best_np_nr:
                best_np_nr = d_np_nr
                best_cut = cut

        for mode in ("noref", "twins", "nolib"):
            oof_rr[mode][in_f] = rr_by_cut[best_cut][mode][in_f]

        # Per-fold held-out metrics for every cut in GRID_OOF
        fold_eval = {}
        for cut in GRID_OOF:
            fold_eval[f"{cut:.2f}"] = {
                "val_np_nr": round(float((rr_by_cut[cut]["noref"][m_np & in_f] - harness.base_rr["noref"][m_np & in_f]).mean()), 6),
                "val_np_tw": round(float((rr_by_cut[cut]["twins"][m_np & in_f] - harness.base_rr["twins"][m_np & in_f]).mean()), 6),
                "val_np_hrt": round(float((rr_by_cut[cut]["twins"][m_np_hrt & in_f] - harness.base_rr["twins"][m_np_hrt & in_f]).mean()), 6),
                "val_env_nr": round(float((rr_by_cut[cut]["noref"][m_env & in_f] - harness.base_rr["noref"][m_env & in_f]).mean()), 6),
                "val_env_tw": round(float((rr_by_cut[cut]["twins"][m_env & in_f] - harness.base_rr["twins"][m_env & in_f]).mean()), 6),
                "val_dev_tw": round(float((rr_by_cut[cut]["twins"][m_dev & in_f] - harness.base_rr["twins"][m_dev & in_f]).mean()), 6),
            }
        per_fold_grid[f] = fold_eval
        per_fold_selection[f] = {
            "selected_cut": best_cut,
            "train_metrics": tr_table,
            "val_selected": fold_eval[f"{best_cut:.2f}"],
        }

    oof_report = summarize_against_base(oof_rr, harness.base_rr, harness.masks, harness.has_ref_mask, modes=("noref", "twins", "nolib"))
    print("\n=== Strict 5-Fold OOF Selection ===", flush=True)
    for f in FOLDS:
        sel = per_fold_selection[f]
        vs = sel["val_selected"]
        print(
            f"  fold {f}: selected={sel['selected_cut']:.2f} | "
            f"val np_nr={vs['val_np_nr']:+.4f} np_tw={vs['val_np_tw']:+.4f} np_hrt={vs['val_np_hrt']:+.4f} "
            f"env_nr={vs['val_env_nr']:+.4f} env_tw={vs['val_env_tw']:+.4f}",
            flush=True,
        )
    print("\n=== OOF Aggregate vs wave_d_s4_t1a_v2_t1c ===", flush=True)
    for mode in ("noref", "twins"):
        r = oof_report[mode]
        extra = f" | np_hrt={format_diff(r['np_0_4_has_ref'])}" if mode == "twins" else ""
        print(
            f"  {mode:5s} | np={format_diff(r['np_0_4'])} | env={format_diff(r['enveda_0_4'])} | "
            f"dev={format_diff(r['dev_0_4'])}{extra}",
            flush=True,
        )

    out = {
        "grid_all": list(GRID_ALL),
        "grid_oof": list(GRID_OOF),
        "fixed_vs_t1a_v2_t1c": fixed_reports,
        "oof_selection": per_fold_selection,
        "per_fold_grid": per_fold_grid,
        "oof_vs_t1a_v2_t1c": oof_report,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_json = OUT_DIR / "exp49c_cutoff_oof.json"
    out_json.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nWrote {out_json} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
