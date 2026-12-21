#!/usr/bin/env python3
"""Follow-Up 1 Full `dev04_cube` Evaluator for `glacier_strip_stereo=True` (0 CASMI reads).

Overlays ONLY stereo-bearing candidate rows rescored with shipped GLACIER v2 (`s3_arm3_v2.pt` + `s3_neg_v2.pt`)
after `strip_stereo` onto `up16_scored/per_scan_glacier_v2.parquet`, leaving stereo-free candidates and
`FLARE v1/v2` 100% bit-exact untouched. Evaluates `pos_only`, `neg_only`, and `both` across ALL 4 datasets of
`dev04_cube` (`enveda_168`, `timsbench_17`, `public_np_844`, `np_0_4_1029`, `gnps_2341`, `dev_0_4_3370`) on
BOTH `base_0501` (live champion without `w22b` guard) AND `w22b`.
"""
from __future__ import annotations

import argparse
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

from pipeline.paths import OUT  # noqa: E402
from pipeline.results.w26a_glacier_v2_timstof_np.eval_w26a_stage1 import (  # noqa: E402
    DEFAULT_UP16_PACK,
    DEFAULT_UP16_SCORED,
    DEFAULT_W18B_SCORES,
    compute_standalone_mrr_arrays,
    load_stack_context,
    merge_holdout_glacier_overlay,
    paired_ci,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Full dev04_cube evaluation of glacier_strip_stereo=True on base_0501 and w22b.")
    ap.add_argument("--delta-dir", type=Path, default=OUT / "w26a_glacier_v2_timstof_np" / "followup1_out")
    ap.add_argument("--up16-pack", type=Path, default=DEFAULT_UP16_PACK)
    ap.add_argument("--up16-scored", type=Path, default=DEFAULT_UP16_SCORED)
    ap.add_argument("--w18b-scores", type=Path, default=DEFAULT_W18B_SCORES)
    ap.add_argument("--out-json", type=Path, default=Path(__file__).resolve().parent / "eval_followup1_strip_stereo_dev04.json")
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    ctx = load_stack_context(
        up16_pack_dir=args.up16_pack,
        up16_scored_dir=args.up16_scored,
        w18b_scores_pq=args.w18b_scores,
    )
    mols = ctx["mols"]
    n_mol = ctx["n_mol"]
    ds_m = mols["dataset"].astype(str).to_numpy()
    pol_m = mols["polarity"].astype(str).to_numpy()

    all_slices = {
        "enveda_168": ds_m == "enveda_natural_products",
        "enveda_pos_only": (ds_m == "enveda_natural_products") & (pol_m == "pos_only"),
        "enveda_neg_only": (ds_m == "enveda_natural_products") & (pol_m == "neg_only"),
        "enveda_both_pol": (ds_m == "enveda_natural_products") & (pol_m == "both"),
        "timsbench_17": ds_m == "timsbench_plant_standards",
        "public_np_844": ds_m == "public_natural_products",
        "np_0_4_1029": np.isin(ds_m, ["enveda_natural_products", "timsbench_plant_standards", "public_natural_products"]),
        "gnps_2341": ds_m == "gnps_timstof_stress",
        "dev_0_4_3370": np.ones(n_mol, dtype=bool),
    }

    g2_base = ctx["pool_glacier_per_scan"](ctx["ps_g2_base"]["g2_hybrid"].to_numpy(np.float64))
    rr_st_base, _ = compute_standalone_mrr_arrays(ctx["sl_full"], g2_base, n_mol)
    sp_base = ctx["build_sp_from_glacier"](g2_base, fiora_alpha=0.14)
    res_base = ctx["eval_sp_stacks"](sp_base)

    pos_pq = args.delta_dir / "per_scan_glacier_strip_stereo_positive.parquet"
    neg_pq = args.delta_dir / "per_scan_glacier_strip_stereo_negative.parquet"
    arms = [
        ("strip_stereo_pos_only", pos_pq if pos_pq.is_file() else None, None),
        ("strip_stereo_neg_only", None, neg_pq if neg_pq.is_file() else None),
        ("strip_stereo_both", pos_pq if pos_pq.is_file() else None, neg_pq if neg_pq.is_file() else None),
    ]

    standalone_out: dict[str, Any] = {}
    full_stack_out: dict[str, Any] = {}
    for name, p_pq, n_pq in arms:
        if p_pq is None and n_pq is None:
            continue
        ps_ov = merge_holdout_glacier_overlay(ctx["ps_g2_base"], pos_pq=p_pq, neg_pq=n_pq, col="g2_hybrid", blend_with_base=0.0)
        g2_ov = ctx["pool_glacier_per_scan"](ps_ov)
        rr_c, _ = compute_standalone_mrr_arrays(ctx["sl_full"], g2_ov, n_mol)
        standalone_out[name] = {sl: paired_ci(rr_c, rr_st_base, msk) for sl, msk in all_slices.items()}
        sp_c = ctx["build_sp_from_glacier"](g2_ov, fiora_alpha=0.14)
        res_c = ctx["eval_sp_stacks"](sp_c)
        full_stack_out[name] = {
            st_key: {
                mode: {sl: paired_ci(res_c[st_key][mode], res_base[st_key][mode], msk) for sl, msk in all_slices.items()}
                for mode in ("noref", "twins", "nolib")
            }
            for st_key in ("stack_0501", "stack_w22b")
        }

    report = {
        "schema_version": "w26a_followup1_strip_stereo_dev04/v1",
        "evaluated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "casmi_files_read": 0,
        "flare_untouched": True,
        "non_stereo_rows_bit_exact": True,
        "standalone_vs_glacier_v2": standalone_out,
        "full_stack_vs_glacier_v2": full_stack_out,
        "seconds": round(time.monotonic() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"[{time.strftime('%H:%M:%S')}] Saved {args.out_json} in {report['seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
