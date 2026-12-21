#!/usr/bin/env python3
"""Standalone CPU FP32 verification of `ringexo_v4_s15_s2_ens50.pt` bundle exactness.

Reproduces both:
1. Full 1,700-row (17-molecule) zero-shot TIMS Bench distribution of
   `|ens50_bundle_{m} - ens50_{m}|` from `s2b_unseen_dev04_scores.parquet`
   (where `s15` was scored on L4 BF16 and `s2b` + `ens50_bundle` on A100 BF16),
   confirming exact `0.000000` MRR@25 difference across all 4 metrics.
2. Deterministic CPU FP32 (`use_amp=False`) inference of `ringexo_v4_s15_best.pt`,
   `ringexo_v4_s2b_fulldata_best.pt`, and `ringexo_v4_s15_s2_ens50.pt` on the exact
   worst cross-GPU BF16 rows (`CNNOJESRGZKMKP`, `BQDIPKQTGIUKTO`) plus neighbors,
   confirming exact `0.0` FP32 error across all 4 metrics.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.ringexo_fwd.colab_run_w31a_s2 import DEFAULT_DEV04_BUNDLE  # noqa: E402
from pipeline.ringexo_fwd.eval_stage2 import _build_dev04_query_dict  # noqa: E402
from pipeline.ringexo_fwd.infer import (  # noqa: E402
    DEFAULT_NULL_CE_POLICY,
    load_ringexo_bundle,
    score_ringexo_bundle_queries,
)

METRICS = ("hybrid", "entropy", "cosine", "nl_hybrid")


def _mrr25(df: pd.DataFrame, col: str) -> float:
    vals: list[float] = []
    for _mid, g in df.groupby("molecule_id", sort=False):
        sc = g[col].to_numpy(dtype=np.float64)
        ans = g["is_answer"].to_numpy(dtype=bool)
        if not ans.any():
            continue
        a = float(sc[ans].max())
        r = int(np.sum(sc > a)) + 1
        vals.append(1.0 / r if r <= 25 else 0.0)
    return float(np.mean(vals)) if vals else 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify RingExo-416 ens50 bundle CPU FP32 exactness.")
    ap.add_argument(
        "--scores-pq",
        type=Path,
        default=ROOT / "build" / "w31a_ringexo_fwd_v4" / "stage2" / "colab_out" / "s2b" / "s2b_unseen_dev04_scores.parquet",
    )
    ap.add_argument("--dev04-bundle", type=Path, default=DEFAULT_DEV04_BUNDLE)
    ap.add_argument(
        "--s15-ckpt",
        type=Path,
        default=ROOT / "build" / "w31a_ringexo_fwd_v4" / "colab_out_s15" / "stage15" / "ringexo_v4_s15_best.pt",
    )
    ap.add_argument(
        "--s2b-ckpt",
        type=Path,
        default=ROOT / "build" / "w31a_ringexo_fwd_v4" / "stage2" / "colab_out" / "s2b" / "ringexo_v4_s2b_fulldata_best.pt",
    )
    ap.add_argument(
        "--ens50-ckpt",
        type=Path,
        default=ROOT / "build" / "w31a_ringexo_fwd_v4" / "stage2" / "colab_out" / "s2b" / "ringexo_v4_s15_s2_ens50.pt",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=ROOT / "pipeline" / "results" / "w31a_ringexo_fwd_v4" / "verify_s2b_ens50_cpu_fp32.json",
    )
    args = ap.parse_args()

    # 1. Full TIMS Bench cross-GPU BF16 diff & MRR@25 parity from saved Stage-2B parquet
    df = pq.read_table(args.scores_pq).to_pandas()
    tb = df[df["dataset"] == "timsbench_plant_standards"].reset_index(drop=True)
    bf16_stats: dict[str, Any] = {}
    worst_pairs_seen: list[tuple[str, str, str]] = []
    for m in METRICS:
        c_avg = f"ens50_{m}"
        c_bun = f"ens50_bundle_{m}"
        d = np.abs(tb[c_bun].to_numpy(dtype=np.float64) - tb[c_avg].to_numpy(dtype=np.float64))
        mrr_avg = _mrr25(tb, c_avg)
        mrr_bun = _mrr25(tb, c_bun)
        worst_i = int(np.argmax(d))
        r = tb.iloc[worst_i]
        triple = ("timsbench_plant_standards", str(r["molecule_id"]), str(r["key"]))
        if triple not in worst_pairs_seen:
            worst_pairs_seen.append(triple)
        bf16_stats[m] = {
            "max_abs_diff": round(float(d.max()), 8),
            "p99_abs_diff": round(float(np.percentile(d, 99)), 8),
            "mean_abs_diff": round(float(d.mean()), 8),
            "n_gt_2e_3": int(np.sum(d > 2e-3)),
            "mrr25_avg": round(mrr_avg, 8),
            "mrr25_bundle": round(mrr_bun, 8),
            "mrr25_abs_diff": round(abs(mrr_bun - mrr_avg), 12),
            "worst_molecule_id": str(r["molecule_id"]),
            "worst_key": str(r["key"]),
        }

    # 2. Deterministic CPU FP32 verification on the exact worst rows + neighbors
    cand = pq.read_table(args.dev04_bundle / "candidates.parquet").to_pandas()
    q16 = pq.read_table(args.dev04_bundle / "queries_up_to_16_spectra.parquet").to_pandas()
    sub_parts: list[pd.DataFrame] = []
    for ds, mid, key in worst_pairs_seen:
        g = cand[(cand["dataset"] == ds) & (cand["molecule_id"] == mid)]
        sub_parts.append(g[g["key"] == key].head(1))
        sub_parts.append(g[g["key"] != key].head(2))
    sub = pd.concat(sub_parts, ignore_index=True)
    q_sub = q16[q16["molecule_id"].isin(set(sub["molecule_id"].astype(str)))].reset_index(drop=True)
    qd = _build_dev04_query_dict(q_sub)
    smis = sub["smiles"].astype(str).tolist()
    mids = [f"{d}|{m}" for d, m in zip(sub["dataset"].astype(str), sub["molecule_id"].astype(str))]

    h_s15 = load_ringexo_bundle(args.s15_ckpt, device="cpu")
    h_s2b = load_ringexo_bundle(args.s2b_ckpt, device="cpu")
    h_ens = load_ringexo_bundle(args.ens50_ckpt, device="cpu")

    sc15 = score_ringexo_bundle_queries(
        h_s15, smis, mids, qd, device="cpu", batch_size=8, n_proc=1,
        null_ce_policy=DEFAULT_NULL_CE_POLICY, use_amp=False,
    )
    sc2b = score_ringexo_bundle_queries(
        h_s2b, smis, mids, qd, device="cpu", batch_size=8, n_proc=1,
        null_ce_policy=DEFAULT_NULL_CE_POLICY, use_amp=False,
    )
    sc_e = score_ringexo_bundle_queries(
        h_ens, smis, mids, qd, device="cpu", batch_size=8, n_proc=1,
        null_ce_policy=DEFAULT_NULL_CE_POLICY, use_amp=False,
    )

    cpu_fp32_max_abs_diff: dict[str, float] = {}
    overall_max = 0.0
    for m in METRICS:
        avg = 0.5 * sc15[m] + 0.5 * sc2b[m]
        diff = float(np.max(np.abs(sc_e[m] - avg)))
        cpu_fp32_max_abs_diff[m] = diff
        overall_max = max(overall_max, diff)

    out = {
        "schema_version": "w31a_verify_s2b_ens50_cpu_fp32/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mass_spec_disable_fast_chem": os.environ.get("MASS_SPEC_DISABLE_FAST_CHEM", ""),
        "timsbench_n_rows": int(len(tb)),
        "timsbench_n_mols": int(tb["molecule_id"].nunique()),
        "cross_gpu_bf16_timsbench": bf16_stats,
        "cpu_fp32_checked_rows": int(len(sub)),
        "cpu_fp32_checked_pairs": [
            {"dataset": d, "molecule_id": m, "key": k}
            for d, m, k in zip(sub["dataset"].astype(str), sub["molecule_id"].astype(str), sub["key"].astype(str))
        ],
        "cpu_fp32_max_abs_diff_by_metric": cpu_fp32_max_abs_diff,
        "cpu_fp32_overall_max_abs_diff": overall_max,
        "cpu_fp32_exact_pass": bool(overall_max <= 1e-6),
        "timsbench_mrr25_exact_pass": bool(all(v["mrr25_abs_diff"] == 0.0 for v in bf16_stats.values())),
    }
    tmp = args.out_json.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    tmp.replace(args.out_json)
    print(json.dumps(out, indent=2, sort_keys=True))
    assert out["cpu_fp32_exact_pass"], f"CPU FP32 bundle mismatch: {overall_max}"
    assert out["timsbench_mrr25_exact_pass"], "TIMS Bench MRR@25 mismatch!"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
