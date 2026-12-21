#!/usr/bin/env python3
"""Wave 14 T10 — Step 4: Single Locked Read on `boardsim_ac --split sealed_1_3 --sealed-confirm-locked`
and official `judge.py cube --tier dev04` confirmation (0 CU).

LOCKED WINNER (chosen strictly on dev04 + boardsim_ac dev_2_3):
  - Part A: `compute_reach_promo_unlock_mask(..., tau_gap=0.05, gap_mode="raw")` + `admit_with_rank1_lock`
  - Part B: DISABLED (`enable_false_promo_guard=False`; `#76` Matsuda FDR DROPPED, `E06` marginal veto DROPPED)

Hard rules:
  - 0 CU, `casmi_files_read = 0`.
  - Reads `sealed_1_3` ONCE, on the single locked winner ONLY (zero tuning/sweeping on sealed_1_3!).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np

from pipeline.results.w14_t10_false_promo_guard.step3_boardsim_dev23_eval import (
    PROFILE_NAME,
    precompute_boards_context,
    summarize_arm,
)

OUT_DIR = Path(__file__).resolve().parent
LOCKED_TAU_GAP: float = 0.05
LOCKED_GAP_MODE: str = "raw"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> int:
    t0 = time.time()
    _log(
        f"Running SINGLE LOCKED READ on boardsim_ac --split sealed_1_3 --sealed-confirm-locked "
        f"(Part A locked: tau_gap={LOCKED_TAU_GAP}, gap_mode={LOCKED_GAP_MODE}; Part B disabled)..."
    )
    pre = precompute_boards_context(split="sealed_1_3", sealed_confirm_locked=True)
    df = pre["records"]

    mrr_base = df["mrr_base"].to_numpy(dtype=np.float64)
    mrr_u = df["mrr_unlock_r1lock"].to_numpy(dtype=np.float64)
    is_prom = df["is_promoted"].to_numpy(dtype=bool)
    g_raw = df["gap_h2_raw"].to_numpy(dtype=np.float64)

    ul_locked = is_prom & np.isfinite(g_raw) & (g_raw > LOCKED_TAU_GAP)
    mc_locked = np.where(ul_locked, mrr_u, mrr_base)

    locked_summary = summarize_arm(df, mc_locked, ul_locked, "locked_part_a_raw_gap_gt_0.05")

    report = {
        "experiment": "w14_t10_boardsim_sealed_1_3_locked_confirm",
        "profile": PROFILE_NAME,
        "split": "sealed_1_3",
        "sealed_confirm_locked": True,
        "casmi_files_read": 0,
        "locked_config": {
            "part_a_enabled": True,
            "reach_promo_unlock_gap": LOCKED_TAU_GAP,
            "gap_mode": LOCKED_GAP_MODE,
            "rank1_locked": True,
            "part_b_enabled": False,
        },
        "n_obs": int(len(df)),
        "locked_result": locked_summary,
        "elapsed_s": round(time.time() - t0, 1),
    }

    out_path = OUT_DIR / "boardsim_sealed13_locked.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    ci = locked_summary["overall_delta_ci"]
    c1 = locked_summary["per_stratum"]["Class1_twins"]["delta_ci"]["mean"]
    c2a = locked_summary["per_stratum"]["Class2A_coconut"]["delta_ci"]["mean"]
    c2b = locked_summary["per_stratum"]["Class2B_unannot"]["delta_ci"]["mean"]
    c3a = locked_summary["per_stratum"]["Class3A_1hop"]["delta_ci"]["mean"]
    c3b = locked_summary["per_stratum"]["Class3B_cluster"]["delta_ci"]["mean"]
    _log(f"Wrote {out_path} in {report['elapsed_s']}s")
    _log(
        f"SEALED_1_3 LOCKED RESULT: dMRR={ci['mean']:+.6f} [{ci['ci_lo']:+.6f}, {ci['ci_hi']:+.6f}] | "
        f"kills={locked_summary['kills_rescued']}/{locked_summary['kills_base']} "
        f"(C3A={locked_summary['kills_c3a_rescued']}, C3B={locked_summary['kills_c3b_rescued']}) | "
        f"C1={c1:+.5f}, C2A={c2a:+.5f}, C2B={c2b:+.5f}, C3A={c3a:+.5f}, C3B={c3b:+.5f} | "
        f"H_top1={locked_summary['h_top1_harms']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
