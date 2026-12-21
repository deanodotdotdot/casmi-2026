"""Batched non-TF32 fp32 GPU simulator for downstream shortlisted negative-family candidates.

Reads a parquet manifest of `(smiles, glacier_smiles, adduct, energy, instrument, heavy_atoms)` rows,
simulates them with `TrainableGLACIER` (TF32 off, `--gpu-procs 2` with `< 24 GiB` RAM guard), and saves
a compact parquet store keyed by `(smiles, adduct, energy, instrument)` -> `(mz_f32, intensity_f32)` (top 256 peaks).

Usage:
  python -I pipeline/results/glacier_neg/scripts/downstream_neg_sim.py \
      --ckpt build/glacier_neg/stage2/s2_neg/best.pt \
      --manifest build/glacier_neg/downstream/dev_manifest.parquet \
      --out build/glacier_neg/downstream/dev_sims.parquet \
      --device cuda --batch 64 --workers 4 --gpu-procs 2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import neg_common as C  # noqa: E402
import simulate_neg_gpu as SNG  # noqa: E402
from pipeline.glacier.timstof import load_checkpoint  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--gpu-procs", type=int, default=2)
    args = ap.parse_args()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    t0 = time.time()
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_parquet(args.manifest)
    valid = manifest[manifest["glacier_smiles"].notna()].drop_duplicates(
        subset=["glacier_smiles", "adduct", "energy", "instrument"]
    ).reset_index(drop=True)

    eff_gpu_procs = int(args.gpu_procs)
    eff_workers = int(args.workers)
    if eff_gpu_procs > 1 and args.device.startswith("cuda") and torch.cuda.is_available():
        host_ram_gb = 0.0
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as mf:
                for line in mf:
                    if line.startswith("MemTotal:"):
                        host_ram_gb = int(line.split()[1]) / (1024.0 * 1024.0)
                        break
        except OSError:
            host_ram_gb = 0.0
        if 0.0 < host_ram_gb < 24.0:
            eff_gpu_procs = 1
            eff_workers = min(eff_workers, 2)

    C.log(f"Simulating {len(valid):,} unique downstream negative jobs (device={args.device}, gpu_procs={eff_gpu_procs})...")
    if eff_gpu_procs > 1 and args.device.startswith("cuda") and torch.cuda.is_available() and len(valid) >= eff_gpu_procs * 2:
        sims, _, timing = SNG.run_batched_simulations_multiprocess(
            args.ckpt, valid, args.device, args.batch, eff_workers, eff_gpu_procs, None, out_p.parent
        )
    else:
        net = load_checkpoint(args.ckpt, threads=args.threads if args.device == "cpu" else None, device=args.device)
        sims, _, timing = SNG.run_batched_simulations(net, valid, args.device, args.batch, eff_workers, parity_quads=None)

    gs_list, ad_list, en_list, inst_list, mz_list, it_list = [], [], [], [], [], []
    for (gs, ad, en, inst), idx in sims.idx_map.items():
        a, b = int(sims.off[idx]), int(sims.off[idx + 1])
        gs_list.append(gs)
        ad_list.append(ad)
        en_list.append(float(en))
        inst_list.append(inst)
        mz_list.append(sims.mz[a:b])
        it_list.append(sims.it[a:b])

    tbl = pa.table(
        {
            "glacier_smiles": pa.array(gs_list, pa.string()),
            "adduct": pa.array(ad_list, pa.string()),
            "energy": pa.array(en_list, pa.float64()),
            "instrument": pa.array(inst_list, pa.string()),
            "mz": pa.array(mz_list, pa.list_(pa.float32())),
            "intensity": pa.array(it_list, pa.list_(pa.float32())),
        }
    )
    tmp = out_p.with_suffix(".parquet.tmp")
    pq.write_table(tbl, tmp, compression="zstd")
    tmp.rename(out_p)

    rec = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint": str(args.ckpt),
        "checkpoint_sha256": C.sha256_file(args.ckpt),
        "rows": int(len(tbl)),
        "timing": timing,
        "total_seconds": round(time.time() - t0, 2),
    }
    C.write_json(rec, out_p.with_suffix(".record.json"))
    C.log(f"Wrote {len(tbl):,} downstream negative simulations -> {out_p} ({out_p.stat().st_size / 1e6:.1f} MB) in {rec['total_seconds']}s")


if __name__ == "__main__":
    main()
