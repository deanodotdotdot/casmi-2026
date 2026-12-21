"""Committed, reproducible driver for mining the leak-free, congener-free W14-T36 COCONUT 2.0 transform library.

Excludes from COCONUT 2.0 mining:
  1. `collect_t36_banned_keys()` (`final_slice_t1.txt`, `exclude_keys.txt`, `exclude_alias_keys.txt`,
     all `dev04` truth keys, all `boardsim_ac` `timstof_np_expanded.parquet` keys across both splits,
     CASMI 2022 transfer + CASMI 2017 answer keys ONLY [zero CASMI spectra read!], and all
     `external_check` fold answer keys across the 4 dev datasets).
  2. All `T >= 0.72` Morgan-2048 congeners of ALL `timstof_np_expanded.parquet` (`in_primary_pool == True`,
     both `dev_2_3` AND `sealed_1_3` — exclusion ONLY, never evaluating `sealed_1_3`!).

Saves compact zstd Parquet + JSON metadata (`< 50 MB`) to worktree `build/w14_t36_mined_coconut_transforms/`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pyarrow.parquet as pq

from pipeline.formula_to_isomer import mined_coconut_transforms as MCT
from pipeline.paths import INPUTS, OUT


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="Mine leak-free congener-free COCONUT 2.0 1+2-site transforms (W14-T36)")
    ap.add_argument("--out-dir", type=Path, default=OUT / "w14_t36_mined_coconut_transforms")
    ap.add_argument("--min-support", type=int, default=5)
    ap.add_argument("--congener-tau", type=float, default=0.72)
    ap.add_argument("--cut2-stride", type=int, default=3)
    ap.add_argument("--processes", type=int, default=2)
    args = ap.parse_args()

    # Load ALL primary-pool timstof_np_expanded SMILES (both dev_2_3 AND sealed_1_3) for exclusion ONLY
    bs_df = pq.read_table(
        INPUTS / "eval_boardsim_ac" / "timstof_np_expanded.parquet",
        columns=["in_primary_pool", "primary_smiles"],
    ).to_pandas()
    prim = bs_df[bs_df["in_primary_pool"] == True]  # noqa: E712
    target_smis = sorted({str(s).strip() for s in prim["primary_smiles"].dropna().tolist() if str(s).strip()})
    print(
        f"[T36 mine driver] Loaded {len(target_smis)} unique primary-pool target SMILES "
        f"(dev_2_3 + sealed_1_3, exclusion ONLY) for T >= {args.congener_tau} congener filtering",
        flush=True,
    )

    res = MCT.mine_coconut_2_transforms(
        exclude_congener_smiles=target_smis,
        congener_tau=float(args.congener_tau),
        min_support=int(args.min_support),
        cut2_stride=int(args.cut2_stride),
        processes=int(args.processes),
        log_fn=lambda m: print(m, flush=True),
    )
    pq_p, meta_p = MCT.save_library_parquet_and_meta(res, args.out_dir)
    print(f"[T36 mine driver] SAVED: {pq_p} ({pq_p.stat().st_size} bytes, sha256={_sha256(pq_p)})", flush=True)
    print(f"[T36 mine driver] META:  {meta_p} ({meta_p.stat().st_size} bytes, sha256={_sha256(meta_p)})", flush=True)
    print("[T36 mine driver] COUNTS:", json.dumps(res["counts"], indent=2), flush=True)
    print("[T36 mine driver] PROVENANCE:", json.dumps(res["provenance"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
