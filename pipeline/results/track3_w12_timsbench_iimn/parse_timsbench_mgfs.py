"""Parse all 27 non-NIST TIMS-Bench study MGFs from Zenodo 20816379
(`data_clean_2026-06-23.zip`, CC-BY-4.0) into a compact Parquet file:
`build/w12_timsbench_iimn/timsbench_27studies_spectra.parquet`.

STRICT NIST EXCLUSION: Never opens or extracts `all_sorted_library_spectra.parquet`
or any library file outside `public_dataset/`. Parses raw MGFs strictly as text.

Usage:
  SWARM_MAX_CORES=4 OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I \
    pipeline/results/track3_w12_timsbench_iimn/parse_timsbench_mgfs.py --delete-raw-zip
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any
import zipfile

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(threads=1)

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

RAW_ZIP = ROOT / "build/w12_timsbench_iimn/raw/data_clean_2026-06-23.zip"
OUT_PARQUET = ROOT / "build/w12_timsbench_iimn/timsbench_27studies_spectra.parquet"
OUT_STATS = ROOT / "pipeline/results/track3_w12_timsbench_iimn/parse_stats.json"
EXPECTED_MD5 = "89c87d04ffe2d2314f0ed474c2e11e8d"

_FLOAT_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def file_hash(path: Path, algo: str = "sha256") -> str:
    h = hashlib.new(algo)
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_polarity(ionmode: str, charge_str: str, name_str: str) -> str:
    s = (ionmode or "").strip().lower()
    if s in ("positive", "pos", "+", "1+"):
        return "+"
    if s in ("negative", "neg", "-", "1-"):
        return "-"
    c = (charge_str or "").strip()
    if "-" in c:
        return "-"
    if "+" in c:
        return "+"
    if name_str.endswith("-"):
        return "-"
    return "+"


def parse_charge(charge_str: str) -> int:
    m = re.search(r"(\d+)", charge_str or "")
    if not m:
        return 1
    v = int(m.group(1))
    return 1 if v == 0 else v


def parse_rt_sec(meta: dict[str, str]) -> float:
    for k in ("RTINSECONDS", "RETENTION_TIME", "RT"):
        v = meta.get(k)
        if v:
            m = _FLOAT_RE.search(v)
            if m:
                val = float(m.group(0))
                if math.isfinite(val):
                    return val
    v_min = meta.get("RTINMINUTES")
    if v_min:
        m = _FLOAT_RE.search(v_min)
        if m:
            val = float(m.group(0))
            if math.isfinite(val):
                return val * 60.0
    return float("nan")


def parse_ce_ev(meta: dict[str, str]) -> float:
    for k in ("COLLISION_ENERGY", "CE", "COLLISION_ENERGY_EV"):
        v = meta.get(k)
        if v:
            nums = [float(x) for x in _FLOAT_RE.findall(v)]
            nums = [x for x in nums if math.isfinite(x) and x > 0]
            if nums:
                return float(np.mean(nums))
    return float("nan")


def parse_im(meta: dict[str, str]) -> float:
    for k in ("ION_MOBILITY", "IM", "CCS", "ONE_OVER_K0", "1/K0"):
        v = meta.get(k)
        if v:
            m = _FLOAT_RE.search(v)
            if m:
                val = float(m.group(0))
                if math.isfinite(val):
                    return val
    return float("nan")


def clean_peaks(
    mzs: list[float], ints: list[float], precursor_mz: float, max_peaks: int = 128
) -> tuple[list[float], list[float]]:
    if not mzs:
        return [], []
    m_arr = np.asarray(mzs, dtype=np.float64)
    i_arr = np.asarray(ints, dtype=np.float64)
    valid = (
        np.isfinite(m_arr)
        & np.isfinite(i_arr)
        & (m_arr > 10.0)
        & (m_arr <= precursor_mz + 2.0)
        & (i_arr > 0.0)
    )
    m_arr = m_arr[valid]
    i_arr = i_arr[valid]
    if m_arr.size == 0:
        return [], []
    mx = float(i_arr.max())
    if mx <= 0.0:
        return [], []
    i_arr = i_arr / mx
    keep = i_arr >= 0.001
    m_arr = m_arr[keep]
    i_arr = i_arr[keep]
    if m_arr.size > max_peaks:
        top_idx = np.argpartition(-i_arr, max_peaks)[:max_peaks]
        m_arr = m_arr[top_idx]
        i_arr = i_arr[top_idx]
    ord_idx = np.argsort(m_arr, kind="mergesort")
    return m_arr[ord_idx].astype(np.float32).tolist(), i_arr[ord_idx].astype(np.float32).tolist()


def parse_member_mgf(
    zf: zipfile.ZipFile, member: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    # Path format: data_clean_tmp/{public_dataset,groundtruth_dataset}/<study_id>/raw/<tool>/<filename>.mgf
    parts = Path(member).parts
    study_id = "UNKNOWN"
    tool = "unknown"
    for parent_dir in ("public_dataset", "groundtruth_dataset"):
        if parent_dir in parts:
            idx = parts.index(parent_dir)
            if idx + 1 < len(parts):
                study_id = parts[idx + 1]
            break
    low = member.lower()
    if "mzmine" in low:
        tool = "mzmine"
    elif "metaboscape" in low:
        tool = "metaboscape"
    elif "msdial" in low:
        tool = "msdial"

    rows: list[dict[str, Any]] = []
    n_raw = 0
    n_lt3_peaks = 0
    n_bad_pmz = 0
    n_bad_charge = 0
    n_has_rt = 0
    n_has_ce = 0
    n_has_im = 0
    pol_counts: Counter[str] = Counter()

    in_entry = False
    meta: dict[str, str] = {}
    pk_mz: list[float] = []
    pk_it: list[float] = []

    with zf.open(member, "r") as raw_fh:
        text_fh = io.TextIOWrapper(raw_fh, encoding="utf-8", errors="replace")
        for line in text_fh:
            s = line.strip()
            if not s:
                continue
            if s == "BEGIN IONS":
                in_entry = True
                meta = {}
                pk_mz = []
                pk_it = []
                continue
            if s == "END IONS":
                if not in_entry:
                    continue
                in_entry = False
                n_raw += 1
                try:
                    pmz = float(meta.get("PEPMASS", "0").split()[0])
                except ValueError:
                    n_bad_pmz += 1
                    continue
                if not (50.0 <= pmz <= 1450.0):
                    n_bad_pmz += 1
                    continue
                ch = parse_charge(meta.get("CHARGE", ""))
                if ch != 1:
                    n_bad_charge += 1
                    continue
                cmz, cit = clean_peaks(pk_mz, pk_it, pmz)
                if len(cmz) < 3:
                    n_lt3_peaks += 1
                    continue
                pol = parse_polarity(meta.get("IONMODE", ""), meta.get("CHARGE", ""), meta.get("NAME", ""))
                rt_s = parse_rt_sec(meta)
                ce_ev = parse_ce_ev(meta)
                im_val = parse_im(meta)
                if math.isfinite(rt_s):
                    n_has_rt += 1
                if math.isfinite(ce_ev):
                    n_has_ce += 1
                if math.isfinite(im_val):
                    n_has_im += 1
                pol_counts[pol] += 1
                scan_str = meta.get("SCANS") or meta.get("FEATURE_ID") or str(n_raw)
                rows.append(
                    {
                        "study_id": study_id,
                        "tool": tool,
                        "member_name": Path(member).name,
                        "scan": str(scan_str),
                        "rt_sec": float(rt_s),
                        "im": float(im_val),
                        "precursor_mz": float(pmz),
                        "polarity": pol,
                        "charge": int(ch),
                        "adduct_raw": str(meta.get("ADDUCT", "")),
                        "ce_ev": float(ce_ev),
                        "ce_raw": str(meta.get("COLLISION_ENERGY", "")),
                        "mz": cmz,
                        "inten": cit,
                    }
                )
                continue
            if not in_entry:
                continue
            if "=" in s:
                k, v = s.split("=", 1)
                meta[k.strip().upper()] = v.strip()
            else:
                toks = s.split()
                if len(toks) >= 2:
                    try:
                        pk_mz.append(float(toks[0]))
                        pk_it.append(float(toks[1]))
                    except ValueError:
                        pass

    stats = {
        "member": member,
        "study_id": study_id,
        "tool": tool,
        "n_raw": n_raw,
        "n_kept": len(rows),
        "n_lt3_peaks": n_lt3_peaks,
        "n_bad_pmz": n_bad_pmz,
        "n_bad_charge": n_bad_charge,
        "n_has_rt": n_has_rt,
        "n_has_ce": n_has_ce,
        "n_has_im": n_has_im,
        "polarities": dict(pol_counts),
    }
    return rows, stats


def main() -> None:
    p = argparse.ArgumentParser(description="Parse 27 non-NIST TIMS-Bench study MGFs into compact Parquet")
    p.add_argument("--zip-path", type=str, default=str(RAW_ZIP))
    p.add_argument("--out-parquet", type=str, default=str(OUT_PARQUET))
    p.add_argument("--delete-raw-zip", action="store_true", help="Delete 9.12 GB raw zip after Parquet verified")
    args = p.parse_args()

    t0 = time.time()
    zpath = Path(args.zip_path)
    assert zpath.is_file(), f"Missing {zpath}"
    zbytes = zpath.stat().st_size
    print(f"[parse] Verifying MD5 of {zpath.name} ({zbytes:,} bytes)...")
    zmd5 = file_hash(zpath, "md5")
    assert zmd5 == EXPECTED_MD5, f"MD5 mismatch: got {zmd5}, expected {EXPECTED_MD5}"
    print(f"[parse] MD5 verified: {zmd5} (CC-BY-4.0, Zenodo 20816379)")

    all_rows: list[dict[str, Any]] = []
    member_stats: list[dict[str, Any]] = []
    excluded_nist: list[str] = []

    with zipfile.ZipFile(zpath, "r") as zf:
        all_names = zf.namelist()
        excluded_nist = [n for n in all_names if "all_sorted_library_spectra" in n]
        mgf_members = sorted(
            n for n in all_names
            if n.lower().endswith(".mgf")
            and "all_sorted_library_spectra" not in n
        )
        print(f"[parse] Found {len(mgf_members)} non-NIST study MGFs (excluded {len(excluded_nist)} NIST library files)")
        for idx, mem in enumerate(mgf_members, start=1):
            rows, st = parse_member_mgf(zf, mem)
            all_rows.extend(rows)
            member_stats.append(st)
            print(
                f"  [{idx:02d}/{len(mgf_members)}] {st['study_id']}/{st['tool']}/{Path(mem).name}: "
                f"kept={st['n_kept']:,}/{st['n_raw']:,} (rt={st['n_has_rt']:,}, pol={st['polarities']})"
            )

    df = pd.DataFrame(all_rows)
    out_pq = Path(args.out_parquet)
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_pq, index=False, compression="zstd")
    pq_bytes = out_pq.stat().st_size
    pq_sha = file_hash(out_pq, "sha256")

    summary = {
        "schema": "timsbench_27studies_parse/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_s": round(time.time() - t0, 2),
        "source": {
            "zenodo_record_id": 20816379,
            "license": "CC-BY-4.0",
            "zip_name": zpath.name,
            "zip_bytes": zbytes,
            "zip_md5": zmd5,
            "excluded_nist_members": excluded_nist,
        },
        "output_parquet": {
            "path": str(out_pq),
            "bytes": pq_bytes,
            "mb": round(pq_bytes / 1e6, 2),
            "sha256": pq_sha,
        },
        "totals": {
            "n_mgf_files": len(member_stats),
            "n_studies": int(df["study_id"].nunique()) if len(df) else 0,
            "n_raw_spectra": sum(s["n_raw"] for s in member_stats),
            "n_kept_spectra": int(len(df)),
            "n_with_rt": int(df["rt_sec"].notna().sum()) if len(df) else 0,
            "n_with_ce": int(df["ce_ev"].notna().sum()) if len(df) else 0,
            "n_with_im": int(df["im"].notna().sum()) if len(df) else 0,
            "by_polarity": {str(k): int(v) for k, v in df["polarity"].value_counts().items()} if len(df) else {},
            "by_tool": {str(k): int(v) for k, v in df["tool"].value_counts().items()} if len(df) else {},
            "by_study": {str(k): int(v) for k, v in df["study_id"].value_counts().items()} if len(df) else {},
        },
        "per_mgf": member_stats,
    }
    OUT_STATS.parent.mkdir(parents=True, exist_ok=True)
    OUT_STATS.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[parse] DONE in {summary['elapsed_s']}s -> {out_pq} ({summary['output_parquet']['mb']} MB, sha256={pq_sha[:12]})")
    print("Totals:", json.dumps(summary["totals"], indent=2))

    if args.delete_raw_zip and zpath.exists():
        zpath.unlink()
        print(f"[parse] Deleted 9.12 GB raw zip: {zpath}")


if __name__ == "__main__":
    main()
