"""Phase 1 0-CU Local Runner for Wave 14-4 Task Card T31.

Performs strictly local 0-CU preparation:
  1. Collects strict dual-key (`IK14` + RDKit `competition_key`) + Morgan-2048 `T >= 0.72`
     congener ban set (fails loudly if any ban file is missing; 0 CASMI reads; 0 `sealed_1_3` reads).
  2. Samples 5,000 leak-free real `COCONUT` molecules & representative spectra from
     `build/w13_unified_timstof_pack/` and verifies 0 overlaps.
  3. Generates local 0-CU Reach Stage-1 candidate pools (`lao` Tier-3A & `cluster_out_072`
     Tier-3B leave-congener-out + same-formula known shortlist).
  4. Writes:
     - `build/w14_t31_specialist_5k/selected_5k_molecules.parquet` (exact 5,000-mol table)
     - `build/w14_t31_specialist_5k/spectra.parquet` (`colab_batch_score.py`-compatible)
     - `build/w14_t31_specialist_5k/candidates_stage2.parquet` & `stage2_shards/shard_XXXX.parquet`
     - `build/w14_t31_specialist_5k/episode_candidates.parquet`
     - `pipeline/results/w14_t31_specialist_5k/selected_5k_manifest.json` (committed record with
       SHA-256s, exact 0-overlap audit, real Stage-2 pair count, and projected 1x L4 CU).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads  # noqa: E402

configure_worker_threads(1)

import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.isomer_rank import specialist_v3_scaleup as S3  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

RES_DIR = Path(__file__).resolve().parent


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_parquet(path: Path, df: pd.DataFrame) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), path, compression="zstd")
    return {
        "path": str(path),
        "rows": int(len(df)),
        "bytes": int(path.stat().st_size),
        "sha256": S3.sha256_file(path),
    }


def write_stage2_shards(
    stage2_pairs_df: pd.DataFrame,
    shards_dir: Path,
    *,
    mols_per_shard: int = 500,
) -> list[dict[str, Any]]:
    """Partition `stage2_pairs_df` by `molecule_id` into deterministic `shard_XXXX.parquet` files."""
    shards_dir.mkdir(parents=True, exist_ok=True)
    for old in shards_dir.glob("shard_*.parquet"):
        old.unlink()
    mids = sorted(stage2_pairs_df["molecule_id"].astype(str).unique().tolist())
    n_shards = max(1, int(math.ceil(len(mids) / max(1, int(mols_per_shard)))))
    shard_meta: list[dict[str, Any]] = []
    for idx in range(n_shards):
        chunk_mids = set(mids[idx * mols_per_shard : (idx + 1) * mols_per_shard])
        sub = stage2_pairs_df[stage2_pairs_df["molecule_id"].astype(str).isin(chunk_mids)].reset_index(drop=True)
        sid = f"shard_{idx:04d}"
        info = _write_parquet(shards_dir / f"{sid}.parquet", sub)
        info["shard_id"] = sid
        info["n_molecules"] = int(len(chunk_mids))
        shard_meta.append(info)
    return shard_meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 1 0-CU local corpus selection & Reach Stage-1 pool builder for T31")
    ap.add_argument("--pack-dir", type=Path, default=INPUTS / "w13_unified_timstof_pack")
    ap.add_argument("--work-dir", type=Path, default=OUT / "w14_t31_specialist_5k")
    ap.add_argument("--manifest-out", type=Path, default=RES_DIR / "selected_5k_manifest.json")
    ap.add_argument("--n-target", type=int, default=S3.DEFAULT_TARGET_MOLECULES)
    ap.add_argument("--tau-congener", type=float, default=S3.DEFAULT_CONGENER_TAU)
    ap.add_argument("--mols-per-shard", type=int, default=500)
    ap.add_argument("--processes", type=int, default=4)
    args = ap.parse_args(argv)

    t0 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] Step 1: Collecting strict dual-key + T>={args.tau_congener} congener ban set...", flush=True)
    ban_set = S3.collect_strict_ban_set(ROOT, tau_congener=args.tau_congener, include_dev04=True)
    print(f"[{time.strftime('%H:%M:%S')}] Ban set ready: {json.dumps(ban_set.stats)}", flush=True)

    print(f"[{time.strftime('%H:%M:%S')}] Step 2: Sampling {args.n_target:,} leak-free COCONUT molecules from {args.pack_dir}...", flush=True)
    sel_df, spec_df, samp_stats = S3.sample_leak_free_coconut_5k(
        args.pack_dir,
        ban_set,
        n_target=args.n_target,
        tau_congener=args.tau_congener,
    )
    print(f"[{time.strftime('%H:%M:%S')}] Sampled {len(sel_df):,} molecules: {json.dumps(samp_stats)}", flush=True)

    print(f"[{time.strftime('%H:%M:%S')}] Step 3: Building local 0-CU Reach Stage-1 pools (lao & cluster_out_072)...", flush=True)
    stage2_df, ep_df, pool_stats = S3.build_stage1_multicond_pools(
        sel_df,
        spec_df,
        ban_set,
        tau_congener=args.tau_congener,
        processes=args.processes,
    )
    print(f"[{time.strftime('%H:%M:%S')}] Stage-1 pools ready: {json.dumps(pool_stats)}", flush=True)

    wdir = Path(args.work_dir)
    wdir.mkdir(parents=True, exist_ok=True)

    # Save exact 5,000-molecule table with required columns (`mol_idx, ik14, smiles, competition_key, formula`) + metadata
    sel_table_info = _write_parquet(wdir / "selected_5k_molecules.parquet", sel_df)
    spec_table_info = _write_parquet(wdir / "spectra.parquet", spec_df)
    stage2_info = _write_parquet(wdir / "candidates_stage2.parquet", stage2_df)
    ep_info = _write_parquet(wdir / "episode_candidates.parquet", ep_df)
    shards_info = write_stage2_shards(stage2_df, wdir / "stage2_shards", mols_per_shard=args.mols_per_shard)

    # Compute canonical CSV SHA-256 over the exact 5-column identity table
    core_cols = ["mol_idx", "ik14", "smiles", "competition_key", "formula"]
    core_csv_bytes = sel_df[core_cols].to_csv(index=False).encode("utf-8")
    core_csv_sha = S3._sha256_bytes(core_csv_bytes)

    manifest = {
        "schema_version": S3.MANIFEST_SCHEMA_VERSION,
        "generated_utc": _utc_now(),
        "n_molecules": int(len(sel_df)),
        "core_columns": core_cols,
        "selected_5k_core_csv_sha256": core_csv_sha,
        "sample_rows_head5": sel_df[core_cols].head(5).to_dict(orient="records"),
        "ban_set_stats": ban_set.stats,
        "sampling_stats": samp_stats,
        "zero_leakage_audit": samp_stats["zero_leakage_audit"],
        "stage1_pool_stats": pool_stats,
        "artifacts": {
            "selected_5k_molecules_parquet": sel_table_info,
            "spectra_parquet": spec_table_info,
            "candidates_stage2_parquet": stage2_info,
            "episode_candidates_parquet": ep_info,
            "n_stage2_shards": len(shards_info),
            "stage2_shards": shards_info,
        },
        "elapsed_total_s": round(time.time() - t0, 2),
    }
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[{time.strftime('%H:%M:%S')}] Wrote manifest -> {args.manifest_out} (total {manifest['elapsed_total_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
