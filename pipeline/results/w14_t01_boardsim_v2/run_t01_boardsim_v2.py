#!/usr/bin/env python3
"""Reproducible 0-CU runner for Wave 14 Task Card T01 (`boardsim_ac` v2).

Runs:
  1. `dev_2_3` historical calibration backtest (`historical_calibration.{json,csv}`).
  2. Measurement M8 (per-molecule fate table) + Measurement M9 (input-ablated Class 2B baselines)
     on `dev_2_3` using `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`.

Zero GPU compute, zero CASMI reads, zero reads of `sealed_1_3` scores.
"""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.evaluation import boardsim_ac as BAC


def main() -> int:
    out_dir = Path(__file__).resolve().parent
    BAC.run_historical_backtest(split="dev_2_3", out_dir=out_dir)
    BAC.run_m9_class2b_ablations(
        profile_name="wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1",
        split="dev_2_3",
        out_json=out_dir / "m9_class2b_ablations_dev23.json",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
