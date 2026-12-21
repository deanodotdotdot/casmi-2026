"""Merge 12 Wave B Neg shards into coconut_glacier_neg_parents.parquet and combine with Pos into unified coconut_glacier_parents.parquet."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys
from pipeline.glacier import simulate_coconut_parents as SCP
from pipeline.paths import OUT

OUT_DIR = Path(__file__).resolve().parent
WORK_OUT = OUT / "w12_coconut_glacier_parents"
POS_PQ = WORK_OUT / "coconut_glacier_pos_parents.parquet"
NEG_SHARDS_DIR = WORK_OUT / "sim_neg"
NEG_PQ = WORK_OUT / "coconut_glacier_neg_parents.parquet"
UNIFIED_PQ = WORK_OUT / "coconut_glacier_parents.parquet"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_table(tbl: pa.Table, banned_ik14: set[str], expected_pols: set[str]) -> dict:
    iks = tbl["ik14"].to_pylist()
    pols = set(tbl["polarity"].to_pylist())
    if not pols.issubset(expected_pols):
        raise RuntimeError(f"Unexpected polarities: {pols} vs {expected_pols}")
    n_leaks = sum(1 for k in iks if str(k)[:14] in banned_ik14)
    mzs = tbl["mz"].to_pylist()
    its = tbl["inten"].to_pylist()
    n_empty = 0
    n_nan = 0
    for m, it in zip(mzs, its):
        if not m or not it or len(m) != len(it):
            n_empty += 1
            continue
        if not (np.all(np.isfinite(m)) and np.all(np.isfinite(it))):
            n_nan += 1
    if n_leaks != 0 or n_empty != 0 or n_nan != 0:
        raise RuntimeError(f"Integrity failed: n_leaks={n_leaks}, n_empty={n_empty}, n_nan={n_nan}")
    return {
        "n_rows": int(tbl.num_rows),
        "n_unique_ik14": int(len(set(iks))),
        "polarities": sorted(pols),
        "n_banned_leaks": int(n_leaks),
        "n_empty_spectra": int(n_empty),
        "n_nan_spectra": int(n_nan),
    }


def main() -> None:
    t0 = time.time()
    banned_raw, _ = collect_banned_keys()
    banned_ik14 = {str(k)[:14] for k in banned_raw}

    # 1. Merge 12 Neg shards
    shard_dirs = sorted(NEG_SHARDS_DIR.glob("shard_*_of_12"))
    if len(shard_dirs) != 12:
        raise RuntimeError(f"Expected 12 neg shards, found {len(shard_dirs)}")
    SCP.merge_shard_parquets(shard_dirs, NEG_PQ)
    neg_tbl = pq.read_table(NEG_PQ)
    neg_stats = _verify_table(neg_tbl, banned_ik14, {"neg"})
    neg_stats["path"] = str(NEG_PQ)
    neg_stats["size_bytes"] = int(NEG_PQ.stat().st_size)
    neg_stats["size_mib"] = round(NEG_PQ.stat().st_size / (1024 * 1024), 2)
    neg_stats["sha256"] = _sha256(NEG_PQ)
    print(f"Verified Neg store: {neg_stats['n_rows']:,} rows, {neg_stats['size_mib']} MiB, sha256={neg_stats['sha256'][:12]}...", flush=True)

    # 2. Combine Pos + Neg into unified coconut_glacier_parents.parquet
    pos_tbl = pq.read_table(POS_PQ)
    unified_tbl = pa.concat_tables([pos_tbl, neg_tbl])
    pq.write_table(unified_tbl, UNIFIED_PQ, compression="zstd")
    uni_stats = _verify_table(unified_tbl, banned_ik14, {"pos", "neg"})
    uni_stats["path"] = str(UNIFIED_PQ)
    uni_stats["size_bytes"] = int(UNIFIED_PQ.stat().st_size)
    uni_stats["size_mib"] = round(UNIFIED_PQ.stat().st_size / (1024 * 1024), 2)
    uni_stats["sha256"] = _sha256(UNIFIED_PQ)
    print(f"Verified Unified Pos+Neg store: {uni_stats['n_rows']:,} rows, {uni_stats['size_mib']} MiB, sha256={uni_stats['sha256'][:12]}...", flush=True)

    manifest = {
        "elapsed_sec": round(time.time() - t0, 2),
        "casmi_files_read": 0,
        "pos_store": json.loads((OUT_DIR / "pos_store_manifest.json").read_text(encoding="utf-8")),
        "neg_store": neg_stats,
        "unified_store": uni_stats,
    }
    out_json = OUT_DIR / "pos_neg_store_manifest.json"
    out_json.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_json} in {manifest['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
