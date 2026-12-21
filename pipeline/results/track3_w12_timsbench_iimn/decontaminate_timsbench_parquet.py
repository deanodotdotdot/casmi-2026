"""Decontaminate `build/w12_timsbench_iimn/timsbench_27studies_spectra.parquet`
in place so it is 100% leak-free on disk before installation into `main/build/`
for Priority 4 `DreaMS` SSL (`#14a`):
  1. Drops every spectrum within 10 ppm AND fragment_cosine >= 0.85 of ANY
     `dev04` (pos & neg) or `data/competition/test.parquet` spectrum.
  2. Adds boolean column `overlaps_piper_study` (`study_id == "MSV000090327"`)
     so downstream SSL callers combining with Piper (`MSV000090327`) can
     exclude duplicate-study spectra cleanly.
  3. Updates `parse_stats.json` with exact decontaminated row counts, byte size,
     and SHA-256 checksum.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = Path(__file__).resolve().parent
for p in (str(ROOT), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(threads=1)

import numpy as np
import pandas as pd

from pipeline.isomer_rank import cosine as COS
import run_iimn_timsbench as RIT

TB_PQ = ROOT / "build/w12_timsbench_iimn/timsbench_27studies_spectra.parquet"
PARSE_STATS = SCRIPTS_DIR / "parse_stats.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    df = pd.read_parquet(TB_PQ)
    n_before = len(df)
    eval_ov = RIT.load_eval_overlap_by_polarity()

    ov_mask = np.zeros(n_before, dtype=bool)
    for pol in ("+", "-"):
        idx = np.flatnonzero(df["polarity"].to_numpy() == pol)
        if len(idx) == 0:
            continue
        sub = df.iloc[idx]
        p_pmz = sub["precursor_mz"].to_numpy(dtype=np.float64)
        p_off, p_mz, p_it = RIT.flatten_spectra(sub["mz"], sub["inten"])
        e_pmz, e_off, e_mz, e_it = eval_ov[pol]
        ov_mask[idx] = RIT._check_overlap_mask(
            p_pmz, p_off, p_mz, p_it, e_pmz, e_off, e_mz, e_it,
            RIT.OVERLAP_PPM, RIT.OVERLAP_COS_MIN, COS.TOL_DA, COS.BELOW_PRECURSOR,
        )

    n_dropped = int(ov_mask.sum())
    clean = df[~ov_mask].reset_index(drop=True)
    clean["overlaps_piper_study"] = (clean["study_id"].astype(str) == "MSV000090327").astype(bool)

    tmp_pq = TB_PQ.with_suffix(".parquet.tmp")
    clean.to_parquet(tmp_pq, index=False, compression="zstd")
    tmp_pq.replace(TB_PQ)

    new_bytes = TB_PQ.stat().st_size
    new_sha = sha256_file(TB_PQ)
    n_piper_ov = int(clean["overlaps_piper_study"].sum())
    n_non_piper = int((~clean["overlaps_piper_study"]).sum())

    if PARSE_STATS.is_file():
        st = json.loads(PARSE_STATS.read_text(encoding="utf-8"))
    else:
        st = {}
    st["decontamination"] = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rows_before_overlap_filter": n_before,
        "rows_dropped_dev04_or_test_10ppm_cos085": n_dropped,
        "rows_clean": int(len(clean)),
        "rows_overlaps_piper_study_MSV000090327": n_piper_ov,
        "rows_clean_non_piper": n_non_piper,
    }
    st["output_parquet"] = {
        "path": str(TB_PQ),
        "bytes": new_bytes,
        "mb": round(new_bytes / 1e6, 2),
        "sha256": new_sha,
    }
    PARSE_STATS.write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8")
    print(
        f"[decontam] {n_before:,} -> {len(clean):,} clean rows "
        f"(dropped {n_dropped:,} dev04/test overlaps; {n_piper_ov:,} overlaps_piper_study, "
        f"{n_non_piper:,} strictly non-Piper) | {new_bytes:,} B | sha256={new_sha}"
    )


if __name__ == "__main__":
    main()
