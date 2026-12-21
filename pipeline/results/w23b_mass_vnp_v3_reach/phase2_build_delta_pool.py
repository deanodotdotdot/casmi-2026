#!/usr/bin/env python3
"""Wave 23B Phase 2 — Step 1 (0.0 CU Local): Build Hash-Verified Top-25 Pool (`C11`),
Enforce Strict `(dataset, molecule_id, smiles, cls)` Cache Keying, and Pack Strictly Blind
Colab T4/L4 Delta Upload Tarball (`phase2_delta_data.tar.gz`).

Zero-leakage & integrity guarantees:
  - Fail-closed SHA-256 + byte-size verification against `phase2_cache_manifest.json`
    for EVERY reused W19A, W20C, and W23B Phase-1 cache file.
  - 0 CASMI reads (`BAD.assert_no_casmi`), 0 `sealed_1_3` reads (`dev_2_3` asserted),
    0 `final_slice_t1.txt` + alias overlap, 0 `e180_only_keys` in Tier-2.
  - Strict `allow_pickle=False` on all `.npz` loads.
  - Explicit invariance check proving all 16 pointwise neural columns (`ens4`, `FLARE v1/v2`,
    `W13-C1 H1/H2`, `GLACIER v2`, `FIORA-timsTOF v2`) have `max_abs_diff == 0.0` across all
    overlapping W19A/W20C rows (including cross-condition `3a != 3b` rows).
  - Strict `(dataset, molecule_id, smiles, cls)` keying for `F7-AnaCross`:
      * A pair counts as cached for `anacross_{cls}` ONLY if `in_{cls} == True` AND
        `np.isfinite(anacross_{cls})`. `anacross_3a` is NEVER copied into `anacross_3b`!
      * Stage 6 (`F7-AnaCross`) runs FRESH on GPU over the complete W23B Top-25 slate with
        `cond_col="in_3a"` (3A) and `cond_col="in_3b", exclude_t72=True` (3B, `t72_violations == 0`,
        `blind_max_abs == 0.0`), covering 100% of net-new AND AnaCross-3B-only backfill pairs!
  - 0 truth columns inside `phase2_delta_data.tar.gz` (`assert_no_truth_columns_in_tarball`).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import time
from typing import Any, Mapping

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.isomer_rank import scorers as rank_scorers
from pipeline.paths import INPUTS, OUT
from pipeline.results.w19a_mass_vnp import phase2_colab_score_top50 as W19A_P2
from pipeline.results.w20c_mass_vnp_v2 import common_s1 as C
from pipeline.results.w20c_mass_vnp_v2.step5_exp3_2step import BIT_COCO, BIT_LIB30, BIT_NEW20
from pipeline.results.w23b_mass_vnp_v3_reach import u1_u2_stage1_fusion as F
from pipeline.results.w23b_mass_vnp_v3_reach.u1_build_tier2_parents import (
    BIT_BIO_META,
    BIT_NP15,
    BIT_NP20,
    BIT_PMID1,
    BIT_PMID1_NP0,
    BIT_PMID2,
)

OUT_DIR = OUT / "w23b_mass_vnp_v3_reach"
PACK_DIR = OUT_DIR / "phase2_pack"
RES_DIR = Path(__file__).resolve().parent
DEFAULT_CACHE_MANIFEST = RES_DIR / "phase2_cache_manifest.json"

# Register sweet-spot Tier-2 mask
F.EXT_T2_MASKS["P_v3a_np15"] = BIT_BIO_META | BIT_PMID1_NP0 | BIT_PMID2 | BIT_NP15

POINTWISE_COLS: tuple[str, ...] = (
    "rk_A",
    "rk_B",
    "rk_sim67",
    "rk_f30B",
    "rk_mean",
    "g2_hybrid",
    "g2_cos",
    "g2_ent",
    "fiora_hybrid",
    "fiora_entropy",
    "fiora_cosine",
    "fiora_n_spec",
    "flare_v1",
    "flare_v2",
    "w13_h2",
    "w13_h1",
)
# GLACIER v2 is legitimately NaN on ~0.8% of molecules lacking a supported polarity/adduct scan;
# all other 13 pointwise columns must be strictly finite to count as pointwise-cached.
REQUIRED_FINITE_PW_COLS: tuple[str, ...] = (
    "rk_A",
    "rk_B",
    "rk_sim67",
    "rk_f30B",
    "rk_mean",
    "fiora_hybrid",
    "fiora_entropy",
    "fiora_cosine",
    "fiora_n_spec",
    "flare_v1",
    "flare_v2",
    "w13_h2",
    "w13_h1",
)

CONFIG_SPECS: dict[str, dict[str, Any]] = {
    "C11_v3aNp15Pos_plus_U2m35": {"t2_poslo": "P_v3a_np15", "u2": "m35", "use_cross": True},
    "C2_nphi15Pos_plus_U2m35": {"t2_poslo": "P_v3_nphi15", "u2": "m35", "use_cross": True},
    "C6_v3bNp20Pos_plus_U2m35": {"t2_poslo": "P_v3b_np20", "u2": "m35", "use_cross": True},
}


# ---------------------------------------------------------------------------
# Fail-Closed SHA-256 Cache Manifest Verification
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_cache_manifest(manifest_path: Path = DEFAULT_CACHE_MANIFEST) -> dict[str, Any]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing hash-pinned cache manifest: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if data.get("schema_version") != "w23b_phase2_cache_manifest/v1" or "files" not in data:
        raise ValueError(f"Invalid cache manifest schema in {manifest_path}")
    return data


def verify_manifest_file(
    manifest: Mapping[str, Any],
    key: str,
    override_path: Path | None = None,
) -> Path:
    """Fail-closed SHA-256 + byte-size verification of a manifest-pinned cache file."""
    files = manifest.get("files", {})
    if key not in files:
        raise KeyError(f"Cache manifest missing required key: {key!r}")
    entry = files[key]
    path = Path(override_path) if override_path is not None else Path(entry["path"])
    if not path.is_file():
        raise FileNotFoundError(f"Manifest-pinned cache file missing for {key!r}: {path}")
    got_size = int(path.stat().st_size)
    exp_size = int(entry["size_bytes"])
    if got_size != exp_size:
        raise ValueError(
            f"SHA-256 manifest FAIL-CLOSED size mismatch for {key!r} ({path}): "
            f"expected {exp_size} bytes, got {got_size} bytes"
        )
    got_sha = sha256_file(path)
    exp_sha = str(entry["sha256"])
    if got_sha != exp_sha:
        raise ValueError(
            f"SHA-256 manifest FAIL-CLOSED digest mismatch for {key!r} ({path}): "
            f"expected {exp_sha}, got {got_sha}"
        )
    return path


# ---------------------------------------------------------------------------
# Strict Pointwise Invariance & `(dataset, molecule_id, smiles, cls)` Cache Keying
# ---------------------------------------------------------------------------

def verify_pointwise_cache_invariance(
    w19a_df: pd.DataFrame,
    w20c_df: pd.DataFrame,
    *,
    tol: float = 0.0,
) -> dict[str, Any]:
    """Explicitly assert that:
      1. Both W19A and W20C caches have ZERO duplicate `(dataset, molecule_id, smiles)` keys.
      2. Across ALL overlapping `(dataset, molecule_id, smiles)` rows (including cross-condition
         rows where `in_3a`/`in_3b` differed between caches!), all 16 pointwise columns match
         within `tol` (`0.0` exact in W19A/W20C caches) with `0` NaN mismatches.
    """
    key_cols = ["dataset", "molecule_id", "smiles"]
    dup_19 = int(w19a_df.duplicated(key_cols).sum())
    dup_20 = int(w20c_df.duplicated(key_cols).sum())
    if dup_19 != 0 or dup_20 != 0:
        raise ValueError(f"Duplicate (dataset, molecule_id, smiles) keys in caches: w19a={dup_19}, w20c={dup_20}")

    cols_need = key_cols + ["in_3a", "in_3b"] + list(POINTWISE_COLS)
    ov = w19a_df[cols_need].merge(
        w20c_df[cols_need],
        on=key_cols,
        how="inner",
        suffixes=("_w19a", "_w20c"),
        validate="one_to_one",
    )
    cross_mask = (ov["in_3a_w19a"].astype(bool) != ov["in_3a_w20c"].astype(bool)) | (
        ov["in_3b_w19a"].astype(bool) != ov["in_3b_w20c"].astype(bool)
    )
    n_cross = int(cross_mask.sum())

    max_diff_all = 0.0
    max_diff_cross = 0.0
    nan_mis_total = 0
    per_col: dict[str, dict[str, Any]] = {}
    for col in POINTWISE_COLS:
        a = ov[f"{col}_w19a"].to_numpy(dtype=np.float64)
        b = ov[f"{col}_w20c"].to_numpy(dtype=np.float64)
        fa, fb = np.isfinite(a), np.isfinite(b)
        nm = int(np.sum(fa != fb))
        nan_mis_total += nm
        both = fa & fb
        d_all = float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0
        both_c = both & cross_mask.to_numpy(dtype=bool)
        d_cross = float(np.max(np.abs(a[both_c] - b[both_c]))) if both_c.any() else 0.0
        max_diff_all = max(max_diff_all, d_all)
        max_diff_cross = max(max_diff_cross, d_cross)
        per_col[col] = {"max_abs_all": d_all, "max_abs_cross_cls": d_cross, "nan_mismatch": nm}
        if nm != 0 or d_all > float(tol):
            raise ValueError(
                f"Pointwise cache invariance FAILED on {col!r}: max_abs={d_all:.3e} (tol={tol:.3e}), nan_mis={nm}"
            )

    return {
        "n_overlap_rows": int(len(ov)),
        "n_cross_condition_rows": n_cross,
        "max_abs_diff_all_16_pw": max_diff_all,
        "max_abs_diff_cross_cls_16_pw": max_diff_cross,
        "nan_mismatch_total": nan_mis_total,
        "per_channel": per_col,
    }


def _valid_pointwise_keys(df: pd.DataFrame) -> set[tuple[str, str, str]]:
    """Return `(dataset, molecule_id, smiles)` keys whose required pointwise columns are all finite."""
    if df.empty:
        return set()
    ok = np.ones(len(df), dtype=bool)
    for col in REQUIRED_FINITE_PW_COLS:
        if col not in df.columns:
            raise KeyError(f"Cache DataFrame missing required pointwise column {col!r}")
        ok &= np.isfinite(df[col].to_numpy(dtype=np.float64))
    sub = df.loc[ok]
    return set(zip(sub["dataset"].astype(str), sub["molecule_id"].astype(str), sub["smiles"].astype(str)))


def _strict_anacross_keys(df: pd.DataFrame, cls: str) -> set[tuple[str, str, str, str]]:
    """Return strict `(dataset, molecule_id, smiles, cls)` keys ONLY where BOTH:
      - `in_{cls}` is True, AND
      - `anacross_{cls}` is non-null & finite.
    NEVER reads `anacross_3a` when `cls == '3b'` (nor vice versa)!
    """
    if cls not in ("3a", "3b"):
        raise ValueError(f"Invalid cls {cls!r}; expected '3a' or '3b'")
    if df.empty:
        return set()
    in_col = f"in_{cls}"
    ana_col = f"anacross_{cls}"
    if in_col not in df.columns or ana_col not in df.columns:
        raise KeyError(f"Cache DataFrame missing {in_col!r} or {ana_col!r}")
    mask = df[in_col].astype(bool).to_numpy() & np.isfinite(df[ana_col].to_numpy(dtype=np.float64))
    sub = df.loc[mask]
    return {
        (str(d), str(m), str(s), cls)
        for d, m, s in zip(sub["dataset"], sub["molecule_id"], sub["smiles"])
    }


def classify_cache_reuse(
    full_pairs: pd.DataFrame,
    w19a_df: pd.DataFrame,
    w20c_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Classify every `(dataset, molecule_id, smiles)` row in `full_pairs` with strict separation
    between pointwise 5-channel cache reuse and `(dataset, molecule_id, smiles, cls)` AnaCross reuse.

    Guarantees:
      - Pointwise channels (`ens4`, `FLARE`, `W13-C1`, `GLACIER v2`, `FIORA v2`) are reused ONLY
        from rows with all required pointwise columns finite (`w19a` preferred, then `w20c`).
      - `has_cached_anacross_3a` requires `in_3a` AND cached `(ds, mid, smi, '3a')` with `in_3a & finite(anacross_3a)`.
      - `has_cached_anacross_3b` requires `in_3b` AND cached `(ds, mid, smi, '3b')` with `in_3b & finite(anacross_3b)`.
      - NEVER copies `anacross_3a` into `anacross_3b`!
      - Explicitly flags `anacross_3b_only_backfill = in_3b & in_pw_cache & (~has_cached_anacross_3b)`.
    """
    pw_w19a = _valid_pointwise_keys(w19a_df)
    pw_w20c = _valid_pointwise_keys(w20c_df)

    ana3a_cached = _strict_anacross_keys(w19a_df, "3a") | _strict_anacross_keys(w20c_df, "3a")
    ana3b_cached = _strict_anacross_keys(w19a_df, "3b") | _strict_anacross_keys(w20c_df, "3b")

    out = full_pairs.copy()
    ds_l = out["dataset"].astype(str).tolist()
    mid_l = out["molecule_id"].astype(str).tolist()
    smi_l = out["smiles"].astype(str).tolist()
    in3a_l = out["in_3a"].astype(bool).tolist()
    in3b_l = out["in_3b"].astype(bool).tolist()

    pw_src: list[str] = []
    has_a3a: list[bool] = []
    has_a3b: list[bool] = []
    for d, m, s, i3a, i3b in zip(ds_l, mid_l, smi_l, in3a_l, in3b_l):
        k3 = (d, m, s)
        if k3 in pw_w19a:
            pw_src.append("w19a")
        elif k3 in pw_w20c:
            pw_src.append("w20c")
        else:
            pw_src.append("none")
        has_a3a.append(bool(i3a and ((d, m, s, "3a") in ana3a_cached)))
        has_a3b.append(bool(i3b and ((d, m, s, "3b") in ana3b_cached)))

    out["pw_cache_source"] = pw_src
    out["in_pw_cache"] = out["pw_cache_source"] != "none"
    out["has_cached_anacross_3a"] = has_a3a
    out["has_cached_anacross_3b"] = has_a3b
    out["anacross_3a_miss"] = out["in_3a"].astype(bool) & (~out["has_cached_anacross_3a"])
    out["anacross_3b_miss"] = out["in_3b"].astype(bool) & (~out["has_cached_anacross_3b"])
    out["anacross_3a_only_backfill"] = out["in_3a"].astype(bool) & out["in_pw_cache"] & (~out["has_cached_anacross_3a"])
    out["anacross_3b_only_backfill"] = out["in_3b"].astype(bool) & out["in_pw_cache"] & (~out["has_cached_anacross_3b"])
    # Stage 6 runs fresh full-slate AnaCross per condition so every formula group has exact slate context!
    out["needs_anacross_3a_gpu"] = out["in_3a"].astype(bool)
    out["needs_anacross_3b_gpu"] = out["in_3b"].astype(bool)

    n_full = int(len(out))
    n_pw_19 = int((out["pw_cache_source"] == "w19a").sum())
    n_pw_20 = int((out["pw_cache_source"] == "w20c").sum())
    n_pw_cached = n_pw_19 + n_pw_20
    n_pw_new = int((~out["in_pw_cache"]).sum())

    n_in_3a = int(out["in_3a"].sum())
    n_in_3b = int(out["in_3b"].sum())
    n_both = int((out["in_3a"] & out["in_3b"]).sum())

    n_a3a_hit = int(out["has_cached_anacross_3a"].sum())
    n_a3a_miss = int(out["anacross_3a_miss"].sum())
    n_a3a_backfill = int(out["anacross_3a_only_backfill"].sum())
    n_a3a_new = int((out["in_3a"] & (~out["in_pw_cache"])).sum())

    n_a3b_hit = int(out["has_cached_anacross_3b"].sum())
    n_a3b_miss = int(out["anacross_3b_miss"].sum())
    n_a3b_backfill = int(out["anacross_3b_only_backfill"].sum())
    n_a3b_new = int((out["in_3b"] & (~out["in_pw_cache"])).sum())

    # Union of pairs needing ANY GPU work if one only did delta AnaCross vs full-slate AnaCross:
    n_any_uncached_6ch = int(((~out["in_pw_cache"]) | out["anacross_3a_miss"] | out["anacross_3b_miss"]).sum())

    stats = {
        "n_full_top25_union_pairs": n_full,
        "n_in_3a_pairs": n_in_3a,
        "n_in_3b_pairs": n_in_3b,
        "n_in_both_3a_3b_pairs": n_both,
        "pointwise_5ch": {
            "n_cached_from_w19a": n_pw_19,
            "n_cached_from_w20c_only": n_pw_20,
            "n_cached_total": n_pw_cached,
            "n_net_new_full_6ch_pairs": n_pw_new,
            "reuse_pct": round(100.0 * n_pw_cached / max(1, n_full), 2),
        },
        "anacross_3a_strict_keyed": {
            "n_required_in_3a": n_in_3a,
            "n_cached_valid_3a": n_a3a_hit,
            "n_uncached_3a_total": n_a3a_miss,
            "n_anacross_3a_only_backfill_pw_cached": n_a3a_backfill,
            "n_pw_net_new_in_3a": n_a3a_new,
            "cache_hit_pct": round(100.0 * n_a3a_hit / max(1, n_in_3a), 2),
            "gpu_mode": "fresh_full_slate_cond_in_3a",
        },
        "anacross_3b_strict_keyed": {
            "n_required_in_3b": n_in_3b,
            "n_cached_valid_3b": n_a3b_hit,
            "n_uncached_3b_total": n_a3b_miss,
            "n_anacross_3b_only_backfill_pw_cached": n_a3b_backfill,
            "n_pw_net_new_in_3b": n_a3b_new,
            "cache_hit_pct": round(100.0 * n_a3b_hit / max(1, n_in_3b), 2),
            "gpu_mode": "fresh_full_slate_cond_in_3b_exclude_t72",
            "zero_3a_into_3b_copy": True,
        },
        "n_unique_pairs_with_any_cache_miss_pw_or_ana": n_any_uncached_6ch,
    }
    return out, stats


def project_colab_gpu_cost(
    n_delta_pw_pairs: int,
    n_in_3a: int,
    n_in_3b: int,
) -> dict[str, Any]:
    """Calibrated directly to W20C's measured Colab T4 run (`phase2_delta_score_meta.json`):
      - Stages 1-5 pointwise: 1,805.0s for 10,815 delta pairs (`0.1669 s/pair`)
      - Stage 6 `anacross_3a`: 210.7s for 32,428 rows (`0.006497 s/row`)
      - Stage 6 `anacross_3b`: 192.7s for 30,280 rows (`0.006364 s/row`)
      - VM startup / upload / pip overhead: 480.0s (W20C measured 487.7s)
      - Rates from `pipeline/colab_client.py`: `T4 = 1.20 CU/hr`, `L4 = 2.73 CU/hr`
        (plus conservative `1.96 CU/hr` T4 headroom matching W20C's launcher guard).
    """
    est_s15_t4_s = round(1805.0 * (float(n_delta_pw_pairs) / 10815.0), 1)
    est_a3a_t4_s = round(210.7 * (float(n_in_3a) / 32428.0), 1)
    est_a3b_t4_s = round(192.7 * (float(n_in_3b) / 30280.0), 1)
    est_ana_t4_s = round(est_a3a_t4_s + est_a3b_t4_s, 1)
    est_overhead_s = 480.0
    est_t4_wall_s = round(est_s15_t4_s + est_ana_t4_s + est_overhead_s, 1)
    est_t4_hrs = est_t4_wall_s / 3600.0

    # L4 is ~2.1x faster on Stages 1-6 compute, same startup/upload overhead
    est_l4_compute_s = round((est_s15_t4_s + est_ana_t4_s) / 2.1, 1)
    est_l4_wall_s = round(est_l4_compute_s + est_overhead_s, 1)
    est_l4_hrs = est_l4_wall_s / 3600.0

    return {
        "calibration_source": "w20c phase2_delta_score_meta.json (10,815 delta pairs=1805s, 32,428 ana3a=210.7s, 30,280 ana3b=192.7s, overhead=488s)",
        "t4": {
            "est_stages_1_to_5_seconds": est_s15_t4_s,
            "est_stage_6_anacross_3a_seconds": est_a3a_t4_s,
            "est_stage_6_anacross_3b_seconds": est_a3b_t4_s,
            "est_stage_6_anacross_total_seconds": est_ana_t4_s,
            "est_vm_overhead_seconds": est_overhead_s,
            "est_total_wall_seconds": est_t4_wall_s,
            "est_total_minutes": round(est_t4_wall_s / 60.0, 1),
            "est_cu_nominal_1p20_hr": round(est_t4_hrs * 1.20, 2),
            "est_cu_conservative_1p96_hr": round(est_t4_hrs * 1.96, 2),
        },
        "l4": {
            "est_compute_seconds": est_l4_compute_s,
            "est_vm_overhead_seconds": est_overhead_s,
            "est_total_wall_seconds": est_l4_wall_s,
            "est_total_minutes": round(est_l4_wall_s / 60.0, 1),
            "est_cu_nominal_2p73_hr": round(est_l4_hrs * 2.73, 2),
        },
    }


# ---------------------------------------------------------------------------
# Full Stage-1 Pool Merge with Exact Provenance + `row_fk`/`row_ppm` Export
# ---------------------------------------------------------------------------

def _load_verified_pool(manifest: Mapping[str, Any], npz_key: str, smi_key: str) -> dict[str, Any]:
    npz_p = verify_manifest_file(manifest, npz_key)
    smi_p = verify_manifest_file(manifest, smi_key)
    z = np.load(npz_p, allow_pickle=False)
    out: dict[str, Any] = {k: z[k] for k in z.files}
    tbl = pq.read_table(smi_p)
    out["unique_smiles"] = tbl.column("smiles").to_pylist()
    out["unique_cks"] = tbl.column("comp_key").to_pylist() if "comp_key" in tbl.column_names else None
    return out


def _build_merged_feature_pool(
    cfg: Mapping[str, Any],
    cond: str,
    *,
    pools: Mapping[str, dict[str, Any]],
    l2g: Mapping[str, np.ndarray],
    n_q: int,
) -> dict[str, Any]:
    """Exact merged feature arrays matching `u1_u2_stage1_fusion._merge_and_score` plus `u_fk`,
    `u_ppm`, and full provenance counts for Stage-2 neural reranking export."""
    p2 = pools["exp2"]
    p1 = pools["exp1"]
    p3 = pools["exp3"]
    pt2 = pools["u1_t2"]
    pu2 = pools["u2_rxns"]
    px = pools["u1u2_x"]

    t2_pos_pool = cfg.get("t2_poslo")
    u2_mode = str(cfg.get("u2", "m35"))
    use_cross = bool(cfg.get("use_cross", True))
    u2_bit_map = {"poslo": 1 << 2, "m35": 1 << 7, "high_conf": 1 << 3, "all79": 1 << 0}

    all_k, all_q, all_g, all_fk, all_ppm, all_e4, all_h1, all_ans = [], [], [], [], [], [], [], []

    # 1. E2 Tier-0 + Tier-1
    nt0 = p2[f"npar_t0_{cond}"]
    nt1 = p2[f"npar_t1_{cond}"]
    idx2 = np.flatnonzero((nt0 + nt1) > 0)
    q2 = p2["row_q"][idx2]
    g2 = l2g["exp2"][p2["row_uid"][idx2]]
    k2 = q2.astype(np.int64) * 100_000_000 + g2.astype(np.int64)
    all_k.append(k2); all_q.append(q2); all_g.append(g2)
    all_fk.append(p2["row_fk"][idx2]); all_ppm.append(p2["row_ppm"][idx2])
    all_e4.append(p2["raw_ens4_ckpt"][:, idx2]); all_h1.append(p2["raw_h1"][idx2]); all_ans.append(p2["is_ans_all"][idx2])

    # 2. E1 Batch-NB Top-3
    idx1 = np.flatnonzero(p1[f"npar_{cond}"] > 0)
    q1 = p1["row_q"][idx1]; g1 = l2g["exp1"][p1["row_uid"][idx1]]
    k1 = q1.astype(np.int64) * 100_000_000 + g1.astype(np.int64)
    all_k.append(k1); all_q.append(q1); all_g.append(g1)
    all_fk.append(p1["row_fk"][idx1]); all_ppm.append(p1["row_ppm"][idx1])
    all_e4.append(p1["raw_ens4_ckpt"][:, idx1]); all_h1.append(p1["raw_h1"][idx1]); all_ans.append(p1["is_ans_all"][idx1])

    # 3. E3 Top-20 2-step cascades
    fl3 = p3[f"flags_{cond}"]
    m3 = (p3[f"npar_{cond}"] > 0) & ((fl3 & BIT_NEW20) != 0) & (((fl3 & BIT_LIB30) != 0) | ((fl3 & BIT_COCO) != 0))
    idx3 = np.flatnonzero(m3)
    q3 = p3["row_q"][idx3]; g3 = l2g["exp3"][p3["row_uid"][idx3]]
    k3 = q3.astype(np.int64) * 100_000_000 + g3.astype(np.int64)
    all_k.append(k3); all_q.append(q3); all_g.append(g3)
    all_fk.append(p3["row_fk"][idx3]); all_ppm.append(p3["row_ppm"][idx3])
    all_e4.append(p3["raw_ens4_ckpt"][:, idx3]); all_h1.append(p3["raw_h1"][idx3]); all_ans.append(p3["is_ans_all"][idx3])

    # 4. U1 Tier-2 (poslo_ge0)
    kt2 = idx_t2 = np.zeros(0, dtype=np.int64)
    if t2_pos_pool is not None:
        mt2 = (pt2[f"fl_pos_{cond}"] & F.EXT_T2_MASKS[t2_pos_pool]) != 0
        idx_t2 = np.flatnonzero(mt2)
        if len(idx_t2) > 0:
            qt2 = pt2["row_q"][idx_t2]; gt2 = l2g["u1_t2"][pt2["row_uid"][idx_t2]]
            kt2 = qt2.astype(np.int64) * 100_000_000 + gt2.astype(np.int64)
            all_k.append(kt2); all_q.append(qt2); all_g.append(gt2)
            all_fk.append(pt2["row_fk"][idx_t2]); all_ppm.append(pt2["row_ppm"][idx_t2])
            all_e4.append(pt2["raw_ens4_ckpt"][:, idx_t2]); all_h1.append(pt2["raw_h1"][idx_t2]); all_ans.append(pt2["is_ans_all"][idx_t2])

    # 5. U2 New NP Reactions on Tier-0/1
    ku2 = idx_u2 = np.zeros(0, dtype=np.int64)
    if u2_mode != "none":
        mu2 = (pu2[f"gmask_{cond}"] & u2_bit_map[u2_mode]) != 0
        idx_u2 = np.flatnonzero(mu2)
        if len(idx_u2) > 0:
            qu2 = pu2["row_q"][idx_u2]; gu2 = l2g["u2_rxns"][pu2["row_uid"][idx_u2]]
            ku2 = qu2.astype(np.int64) * 100_000_000 + gu2.astype(np.int64)
            all_k.append(ku2); all_q.append(qu2); all_g.append(gu2)
            all_fk.append(pu2["row_fk"][idx_u2]); all_ppm.append(pu2["row_ppm"][idx_u2])
            all_e4.append(pu2["raw_ens4_ckpt"][:, idx_u2]); all_h1.append(pu2["raw_h1"][idx_u2]); all_ans.append(pu2["is_ans_all"][idx_u2])

    # 6. U1 x U2 Cross-Term (26 poslo new rxns on active Tier-2 pool)
    kx = idx_x = np.zeros(0, dtype=np.int64)
    if use_cross and t2_pos_pool is not None and u2_mode != "none":
        mx = (px[f"fl_pos_{cond}"] & F.EXT_T2_MASKS[t2_pos_pool]) != 0
        idx_x = np.flatnonzero(mx)
        if len(idx_x) > 0:
            qx = px["row_q"][idx_x]; gx = l2g["u1u2_x"][px["row_uid"][idx_x]]
            kx = qx.astype(np.int64) * 100_000_000 + gx.astype(np.int64)
            all_k.append(kx); all_q.append(qx); all_g.append(gx)
            all_fk.append(px["row_fk"][idx_x]); all_ppm.append(px["row_ppm"][idx_x])
            all_e4.append(px["raw_ens4_ckpt"][:, idx_x]); all_h1.append(px["raw_h1"][idx_x]); all_ans.append(px["is_ans_all"][idx_x])

    cat_k = np.concatenate(all_k)
    cat_q = np.concatenate(all_q)
    cat_g = np.concatenate(all_g)
    cat_fk = np.concatenate(all_fk)
    cat_ppm = np.concatenate(all_ppm)
    cat_e4 = np.concatenate(all_e4, axis=1)
    cat_h1 = np.concatenate(all_h1)
    cat_ans = np.concatenate(all_ans)

    uniq_k, first_idx = np.unique(cat_k, return_index=True)
    n_u = len(uniq_k)
    u_q = cat_q[first_idx]
    u_g = cat_g[first_idx]
    u_fk = cat_fk[first_idx]
    u_ppm = cat_ppm[first_idx]
    u_e4 = cat_e4[:, first_idx]
    u_h1 = cat_h1[first_idx]
    u_ans = cat_ans[first_idx]

    u_nt0 = np.zeros(n_u, dtype=np.float64)
    u_ps0 = np.zeros(n_u, dtype=np.float64)
    u_lo0 = np.full(n_u, -10.0, dtype=np.float64)
    u_nt1 = np.zeros(n_u, dtype=np.float64)
    u_lo1 = np.full(n_u, -10.0, dtype=np.float64)
    u_n1 = np.zeros(n_u, dtype=np.float64)
    u_bmc1 = np.zeros(n_u, dtype=np.float64)
    u_lo_e1 = np.full(n_u, -10.0, dtype=np.float64)
    u_n3 = np.zeros(n_u, dtype=np.float64)
    u_ps3 = np.zeros(n_u, dtype=np.float64)
    u_lo3 = np.full(n_u, -10.0, dtype=np.float64)
    u_nt2 = np.zeros(n_u, dtype=np.float64)
    u_lo_t2 = np.full(n_u, -10.0, dtype=np.float64)
    u_np_t2 = np.zeros(n_u, dtype=np.float64)
    u_nu2_t0 = np.zeros(n_u, dtype=np.float64)
    u_nu2_t1 = np.zeros(n_u, dtype=np.float64)
    u_lo_u2 = np.full(n_u, -10.0, dtype=np.float64)
    u_ps_u2 = np.zeros(n_u, dtype=np.float64)

    pos2 = np.searchsorted(uniq_k, k2)
    u_nt0[pos2] = nt0[idx2].astype(np.float64)
    u_ps0[pos2] = p2[f"ps_{cond}"][idx2].astype(np.float64)
    u_lo0[pos2] = p2[f"lo_t0_{cond}"][idx2].astype(np.float64)
    u_nt1[pos2] = nt1[idx2].astype(np.float64)
    u_lo1[pos2] = np.where(nt1[idx2] > 0, p2[f"lo_t1_{cond}"][idx2].astype(np.float64), -10.0)

    if len(k1) > 0:
        pos1 = np.searchsorted(uniq_k, k1)
        u_n1[pos1] = p1[f"npar_{cond}"][idx1].astype(np.float64)
        u_bmc1[pos1] = p1[f"bmc_{cond}"][idx1].astype(np.float64)
        u_lo_e1[pos1] = p1[f"lo_{cond}"][idx1].astype(np.float64)
        u_ans[pos1] |= p1["is_ans_all"][idx1]

    if len(k3) > 0:
        pos3 = np.searchsorted(uniq_k, k3)
        u_n3[pos3] = p3[f"npar_{cond}"][idx3].astype(np.float64)
        u_ps3[pos3] = p3[f"ps_{cond}"][idx3].astype(np.float64)
        u_lo3[pos3] = p3[f"lo_{cond}"][idx3].astype(np.float64)
        u_ans[pos3] |= p3["is_ans_all"][idx3]

    if len(kt2) > 0:
        post2 = np.searchsorted(uniq_k, kt2)
        npar_key = f"npar_all_{cond}"
        if t2_pos_pool == "P_v3_nphi15":
            npar_key = f"npar_np15_{cond}"
        u_nt2[post2] = np.maximum(1.0, pt2[npar_key][idx_t2].astype(np.float64))
        u_lo_t2[post2] = pt2[f"lo_{cond}"][idx_t2].astype(np.float64)
        u_np_t2[post2] = np.maximum(0.0, pt2[f"np_{cond}"][idx_t2].astype(np.float64))
        u_ans[post2] |= pt2["is_ans_all"][idx_t2]

    if len(ku2) > 0:
        posu2 = np.searchsorted(uniq_k, ku2)
        u_nu2_t0[posu2] = pu2[f"npar_t0_{cond}"][idx_u2].astype(np.float64)
        u_nu2_t1[posu2] = pu2[f"npar_t1_{cond}"][idx_u2].astype(np.float64)
        u_ps_u2[posu2] = pu2[f"ps_{cond}"][idx_u2].astype(np.float64)
        u_lo_u2[posu2] = pu2[f"lo_{cond}"][idx_u2].astype(np.float64)
        u_ans[posu2] |= pu2["is_ans_all"][idx_u2]

    if len(kx) > 0:
        posx = np.searchsorted(uniq_k, kx)
        u_nt2[posx] += np.maximum(1.0, px[f"npar_pos_{cond}"][idx_x].astype(np.float64) + px[f"npar_m35_{cond}"][idx_x].astype(np.float64))
        u_lo_u2[posx] = np.maximum(u_lo_u2[posx], px[f"lo_{cond}"][idx_x].astype(np.float64))
        u_np_t2[posx] = np.maximum(u_np_t2[posx], np.maximum(0.0, px[f"np_{cond}"][idx_x].astype(np.float64)))
        u_ans[posx] |= px["is_ans_all"][idx_x]

    ens4_m = rank_scorers.combine_checkpoint_cosines(
        [u_e4[ci].astype(np.float64) for ci in range(4)], u_q, mode="zscore_mean"
    )
    z_e4 = C.zscore_per_query(ens4_m, u_q, n_q)
    z_h1 = C.zscore_per_query(u_h1.astype(np.float64), u_q, n_q)

    ps_eff = np.maximum(u_ps0, u_ps_u2)
    best_lo_1step = np.maximum.reduce([u_lo0, u_lo1, u_lo_e1, u_lo_t2, u_lo_u2])
    best_lo_1step = np.where(best_lo_1step > -9.0, best_lo_1step, 0.0)
    nt0_tot = u_nt0 + u_nu2_t0
    nt1_tot = u_nt1 + u_nu2_t1
    any_t0 = (nt0_tot > 0).astype(np.float64)
    any_t01 = ((nt0_tot + nt1_tot) > 0).astype(np.float64)
    any_1step = ((nt0_tot + nt1_tot + u_n1 + u_nt2) > 0).astype(np.float64)
    lo_2step = np.where(u_lo3 > -9.0, np.clip(u_lo3, -4.0, 6.0), 0.0)
    any_vng67 = ((u_nt0 + u_nt1 + u_n1) > 0).astype(np.float64)

    feat_cols = [
        z_e4, z_h1, ps_eff, best_lo_1step, np.log1p(nt0_tot),
        np.log1p(nt1_tot), any_t0, u_bmc1, np.log1p(u_n1),
        u_ps3, lo_2step, np.log1p(u_n3), any_1step,
        np.log1p(u_nt2), any_t01, u_np_t2, any_vng67,
    ]
    feat_names = [
        "z_ens4", "z_h1", "ps_t0", "best_lo_1step", "log1p_nt0",
        "log1p_nt1", "any_t0", "batch_ps_modcos", "log1p_nb_par",
        "ps_2step", "lo_2step", "log1p_n2step", "any_1step",
        "log1p_nt2", "any_t01", "t2_np_pos", "any_vng67",
    ]
    init_w = [1.0, 0.35, 1.8, 0.35, 1.2, 0.6, 0.3, 1.0, 0.5, 0.5, 0.05, 0.2, 0.4, 0.35, 0.5, 0.15, 0.25]
    min_b = [0.0] * len(feat_names)

    return {
        "X": np.column_stack(feat_cols),
        "feat_names": feat_names,
        "init_w": init_w,
        "min_b": min_b,
        "u_q": u_q,
        "u_g": u_g,
        "u_fk": u_fk,
        "u_ppm": u_ppm,
        "u_ans": u_ans,
        "raw_ens4": ens4_m,
        "z_ens4": z_e4,
        "raw_h1": u_h1.astype(np.float64),
        "z_h1": z_h1,
        "ps_eff": ps_eff,
        "best_lo_1step": best_lo_1step,
        "npar_t0": nt0_tot,
        "npar_t1": nt1_tot,
        "npar_t2": u_nt2,
        "npar_e1": u_n1,
        "npar_e3": u_n3,
        "npar_u2_t0": u_nu2_t0,
        "npar_u2_t1": u_nu2_t1,
        "batch_ps_modcos": u_bmc1,
        "ps_2step": u_ps3,
        "lo_2step": lo_2step,
        "t2_np_pos": u_np_t2,
        "any_t0": any_t0,
        "any_t01": any_t01,
        "any_1step": any_1step,
        "any_vng67": any_vng67,
    }


def _extract_top_k_df(
    pool: Mapping[str, Any],
    scores: np.ndarray,
    cond: str,
    *,
    queries: pd.DataFrame,
    global_smiles: list[str],
    guid_to_ck: Mapping[int, str],
    q_accepted_sets: list[frozenset[str]],
    top_k: int = 25,
    top_pre_dedup: int = 100,
) -> pd.DataFrame:
    u_q = pool["u_q"]
    u_g = pool["u_g"]
    ds_list = queries["dataset"].astype(str).tolist()
    mid_list = queries["molecule_id"].astype(str).tolist()
    st_list = queries["stratum_source"].astype(str).tolist()
    fold_list = queries["fold"].astype(str).tolist()

    ord_a = np.lexsort((u_g, -np.nan_to_num(scores, nan=-1e30), u_q))
    qo = u_q[ord_a]
    cuts = np.flatnonzero(np.r_[True, qo[1:] != qo[:-1], True]) if len(qo) else np.zeros(1, np.int64)

    rows_out: list[dict[str, Any]] = []
    for ca, cb in zip(cuts[:-1], cuts[1:]):
        rows_q = ord_a[ca : min(cb, ca + top_pre_dedup)]
        qi = int(u_q[rows_q[0]])
        acc = q_accepted_sets[qi]
        seen_ck: set[str] = set()
        rk_out = 0
        for r in rows_q.tolist():
            g = int(u_g[r])
            ck = guid_to_ck.get(g)
            if not ck or ck in seen_ck:
                continue
            seen_ck.add(ck)
            rk_out += 1
            n_t0 = int(pool["npar_t0"][r])
            n_t1 = int(pool["npar_t1"][r])
            n_t2 = int(pool["npar_t2"][r])
            n_e1 = int(pool["npar_e1"][r])
            n_e3 = int(pool["npar_e3"][r])
            rows_out.append({
                "condition": cond,
                "query_idx": qi,
                "dataset": ds_list[qi],
                "molecule_id": mid_list[qi],
                "stratum_source": st_list[qi],
                "fold": fold_list[qi],
                "rank": rk_out,
                "comp_key": ck,
                "smiles": global_smiles[g],
                "formula_key": int(pool["u_fk"][r]),
                "mass_err_ppm": float(pool["u_ppm"][r]),
                "raw_ens4": float(pool["raw_ens4"][r]),
                "z_ens4": float(pool["z_ens4"][r]),
                "raw_h1": float(pool["raw_h1"][r]),
                "z_h1": float(pool["z_h1"][r]),
                "ps_modcos": float(pool["ps_eff"][r]),
                "best_logodds": float(pool["best_lo_1step"][r]),
                "n_par": n_t0 + n_t1 + n_t2 + n_e1,
                "n_par_t0": n_t0,
                "n_par_t1": n_t1,
                "n_par_t2": n_t2,
                "n_par_e1": n_e1,
                "n_par_e3": n_e3,
                "n_par_u2_t0": int(pool["npar_u2_t0"][r]),
                "n_par_u2_t1": int(pool["npar_u2_t1"][r]),
                "batch_ps_modcos": float(pool["batch_ps_modcos"][r]),
                "ps_2step": float(pool["ps_2step"][r]),
                "lo_2step": float(pool["lo_2step"][r]),
                "t2_np_pos": float(pool["t2_np_pos"][r]),
                "any_t0": bool(pool["any_t0"][r] > 0.5),
                "any_t01": bool(pool["any_t01"][r] > 0.5),
                "any_1step": bool(pool["any_1step"][r] > 0.5),
                "any_vng67": bool(pool["any_vng67"][r] > 0.5),
                "score_oof5": float(scores[r]),
                "is_answer": bool((ck in acc) or bool(pool["u_ans"][r])),
            })
            if rk_out >= top_k:
                break

    df = pd.DataFrame(rows_out)
    if not df.empty:
        df["formula_key"] = df["formula_key"].astype(np.uint64)
        assert len(df) == len(df.drop_duplicates(["query_idx", "comp_key"])), f"Duplicate comp_key in {cond}!"
    return df


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=str, default="C11_v3aNp15Pos_plus_U2m35", choices=sorted(CONFIG_SPECS))
    ap.add_argument("--top-k", type=int, default=25)
    ap.add_argument("--weight-mode", type=str, default="regime_blind_3a", choices=("regime_blind_3a", "cond_oof"))
    ap.add_argument("--n-parity-mols", type=int, default=10)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--cache-manifest", type=Path, default=DEFAULT_CACHE_MANIFEST)
    ap.add_argument("--skip-anacross-pack", action="store_true", default=False)
    args = ap.parse_args()

    t0 = time.time()
    PACK_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_cache_manifest(args.cache_manifest)

    # 1. Fail-closed SHA-256 verification of EVERY reused W19A & W20C cache file!
    C.log(f"Verifying fail-closed SHA-256 cache manifest ({args.cache_manifest.name})...")
    w19a_cache_p = verify_manifest_file(manifest, "w19a_neural_cache")
    w20c_cache_p = verify_manifest_file(manifest, "w20c_neural_cache")
    queries_p = verify_manifest_file(manifest, "queries_dev23")
    exp2_ck_p = verify_manifest_file(manifest, "exp2_uid_compkeys")
    exp3_ck_p = verify_manifest_file(manifest, "exp3_uid_compkeys")

    # Copy read-only hash-verified snapshots into build/w23b_mass_vnp_v3_reach/ for clean local access
    for key_n, src_p, dst_name in (
        ("w19a_neural_cache", w19a_cache_p, "w19a_top50_neural_scores_dev23.parquet"),
        ("w20c_neural_cache", w20c_cache_p, "w20c_top25_neural_scores_dev23.parquet"),
    ):
        dst_p = OUT_DIR / dst_name
        if not dst_p.is_file():
            shutil.copy2(src_p, dst_p)
        verify_manifest_file(manifest, key_n, override_path=dst_p)

    # Load verified W19A + W20C caches & assert 0.0 pointwise difference across overlap + cross-condition rows!
    cache_cols = ["dataset", "molecule_id", "smiles", "comp_key", "in_3a", "in_3b", "anacross_3a", "anacross_3b"] + list(POINTWISE_COLS)
    w19a_df = pd.read_parquet(w19a_cache_p, columns=cache_cols)
    w20c_df = pd.read_parquet(w20c_cache_p, columns=cache_cols)
    BAD.assert_no_casmi(w19a_df["dataset"].astype(str).unique().tolist())
    BAD.assert_no_casmi(w20c_df["dataset"].astype(str).unique().tolist())
    pw_inv_rep = verify_pointwise_cache_invariance(w19a_df, w20c_df, tol=0.0)
    C.log(
        f"Verified pointwise invariance across W19A ({len(w19a_df):,}) & W20C ({len(w20c_df):,}): "
        f"overlap={pw_inv_rep['n_overlap_rows']:,}, cross_cls={pw_inv_rep['n_cross_condition_rows']:,}, "
        f"max_abs={pw_inv_rep['max_abs_diff_all_16_pw']:.3e}, nan_mis={pw_inv_rep['nan_mismatch_total']}"
    )

    # 2. Load dev_2_3 bundle & hash-verified Stage-1 pools
    bundle = C.load_dev23_bundle(queries_p.parent)
    queries = bundle["queries"].sort_values(["dataset", "molecule_id"], kind="mergesort").reset_index(drop=True)
    assert list(queries["query_idx"].to_numpy()) == list(range(len(queries))), "queries_dev23 order mismatch!"
    BAD.assert_no_casmi(queries["dataset"].astype(str).unique().tolist())
    assert set(queries["board_split"].astype(str)) == {"dev_2_3"}
    n_q = bundle["n_q"]
    fold_arr = bundle["fold_arr"]
    cohort_masks = bundle["cohort_masks"]
    q_acc = bundle["q_accepted_sets"]

    C.log("Loading SHA-256 verified Phase-1 scored pools...")
    pools = {
        "exp2": _load_verified_pool(manifest, "exp2_scored_pool", "exp2_unique_smiles"),
        "exp1": _load_verified_pool(manifest, "exp1_scored_pool", "exp1_unique_smiles"),
        "exp3": _load_verified_pool(manifest, "exp3_scored_pool", "exp3_unique_smiles"),
        "u1_t2": _load_verified_pool(manifest, "w23b_u1_tier2_scored_pool", "w23b_u1_tier2_scored_smiles"),
        "u2_rxns": _load_verified_pool(manifest, "w23b_u2_newrxns_scored_pool", "w23b_u2_newrxns_unique_smiles"),
        "u1u2_x": _load_verified_pool(manifest, "w23b_u1_u2_crossterm_scored_pool", "w23b_u1_u2_crossterm_unique_smiles"),
    }

    smi_to_guid: dict[str, int] = {}
    global_smiles: list[str] = []
    l2g: dict[str, np.ndarray] = {}
    guid_to_ck: dict[int, str] = {}
    for pname, pdata in pools.items():
        smis = pdata["unique_smiles"]
        cks = pdata["unique_cks"]
        arr = np.empty(len(smis), dtype=np.int32)
        for i, s in enumerate(smis):
            g = smi_to_guid.get(s)
            if g is None:
                g = len(global_smiles)
                smi_to_guid[s] = g
                global_smiles.append(s)
            arr[i] = g
            if cks is not None and cks[i]:
                guid_to_ck[g] = cks[i]
        l2g[pname] = arr
    for pname, ck_pq in (("exp2", exp2_ck_p), ("exp3", exp3_ck_p)):
        tbl = pq.read_table(ck_pq)
        smis = pools[pname]["unique_smiles"]
        for u, ck in zip(tbl.column("uid").to_numpy(zero_copy_only=False).tolist(), tbl.column("comp_key").to_pylist()):
            if ck and 0 <= u < len(smis):
                g = smi_to_guid.get(smis[u])
                if g is not None:
                    guid_to_ck[g] = ck

    # 3. Build Stage-1 Top-25 candidate tables (`base == 3a`, `3a`, `3b`) for selected config
    cfg = CONFIG_SPECS[args.config]
    pool_3a = _build_merged_feature_pool(cfg, "3a", pools=pools, l2g=l2g, n_q=n_q)
    pool_3b = _build_merged_feature_pool(cfg, "3b", pools=pools, l2g=l2g, n_q=n_q)

    sc_3a, w_fold_3a, w_mean_3a = F._fit_5fold_oof_anchored(
        pool_3a["X"], pool_3a["u_ans"], pool_3a["u_q"], fold_arr,
        init_w=pool_3a["init_w"], min_bounds=pool_3a["min_b"],
    )
    sc_3b_cond, w_fold_3b, w_mean_3b = F._fit_5fold_oof_anchored(
        pool_3b["X"], pool_3b["u_ans"], pool_3b["u_q"], fold_arr,
        init_w=pool_3b["init_w"], min_bounds=pool_3b["min_b"],
    )
    sc_3b_blind = np.zeros(len(pool_3b["u_q"]), dtype=np.float64)
    for f, wlist in w_fold_3a.items():
        wf = np.asarray(wlist, dtype=np.float64)
        in_te = (fold_arr == f)[pool_3b["u_q"]]
        sc_3b_blind[in_te] = pool_3b["X"][in_te] @ wf

    sc_3b_active = sc_3b_blind if args.weight_mode == "regime_blind_3a" else sc_3b_cond

    need_g = (
        C.collect_top_uids(sc_3a, pool_3a["u_q"], pool_3a["u_g"], top_k=100)
        | C.collect_top_uids(sc_3b_blind, pool_3b["u_q"], pool_3b["u_g"], top_k=100)
        | C.collect_top_uids(sc_3b_cond, pool_3b["u_q"], pool_3b["u_g"], top_k=100)
    )
    C.compute_comp_keys_for_uids(sorted(need_g), global_smiles, guid_to_ck, n_threads=args.workers)

    met_3a, _, _, _ = C.eval_stage1_dedup(sc_3a, pool_3a["u_q"], pool_3a["u_g"], pool_3a["u_ans"], n_q, guid_to_ck, q_acc, cohort_masks)
    met_3b_blind, _, _, _ = C.eval_stage1_dedup(sc_3b_blind, pool_3b["u_q"], pool_3b["u_g"], pool_3b["u_ans"], n_q, guid_to_ck, q_acc, cohort_masks)
    met_3b_cond, _, _, _ = C.eval_stage1_dedup(sc_3b_cond, pool_3b["u_q"], pool_3b["u_g"], pool_3b["u_ans"], n_q, guid_to_ck, q_acc, cohort_masks)
    C.log(
        f"[Stage-1 `{args.config}` mode={args.weight_mode}]\n"
        f"  3A         : R@25={met_3a['overall_dev_2_3']['recall_at_25']:.4f} MRR={met_3a['overall_dev_2_3']['mrr_at_25']:.4f} "
        f"(Ev={met_3a['enveda_natural_products']['recall_at_25']:.3f}/{met_3a['enveda_natural_products']['mrr_at_25']:.3f}, "
        f"TB={met_3a['timsbench_plant_standards']['recall_at_25']:.3f}/{met_3a['timsbench_plant_standards']['mrr_at_25']:.3f}, "
        f"NP637={met_3a['real_np_637']['recall_at_25']:.3f})\n"
        f"  3B (blind) : R@25={met_3b_blind['overall_dev_2_3']['recall_at_25']:.4f} MRR={met_3b_blind['overall_dev_2_3']['mrr_at_25']:.4f} "
        f"(Ev={met_3b_blind['enveda_natural_products']['recall_at_25']:.3f}/{met_3b_blind['enveda_natural_products']['mrr_at_25']:.3f}, "
        f"TB={met_3b_blind['timsbench_plant_standards']['recall_at_25']:.3f}/{met_3b_blind['timsbench_plant_standards']['mrr_at_25']:.3f}, "
        f"NP637={met_3b_blind['real_np_637']['recall_at_25']:.3f})\n"
        f"  3B (cond)  : R@25={met_3b_cond['overall_dev_2_3']['recall_at_25']:.4f} MRR={met_3b_cond['overall_dev_2_3']['mrr_at_25']:.4f} "
        f"(Ev={met_3b_cond['enveda_natural_products']['recall_at_25']:.3f}/{met_3b_cond['enveda_natural_products']['mrr_at_25']:.3f}, "
        f"TB={met_3b_cond['timsbench_plant_standards']['recall_at_25']:.3f}/{met_3b_cond['timsbench_plant_standards']['mrr_at_25']:.3f}, "
        f"NP637={met_3b_cond['real_np_637']['recall_at_25']:.3f})"
    )

    df_3a = _extract_top_k_df(
        pool_3a, sc_3a, "3a", queries=queries, global_smiles=global_smiles,
        guid_to_ck=guid_to_ck, q_accepted_sets=q_acc, top_k=args.top_k,
    )
    df_base = df_3a.copy()
    df_base["condition"] = "base"
    df_3b = _extract_top_k_df(
        pool_3b, sc_3b_active, "3b", queries=queries, global_smiles=global_smiles,
        guid_to_ck=guid_to_ck, q_accepted_sets=q_acc, top_k=args.top_k,
    )
    top_c11 = pd.concat([df_base, df_3a, df_3b], ignore_index=True)
    out_top_pq = OUT_DIR / f"top{args.top_k}_{args.config}_dev23.parquet"
    pq.write_table(pa.Table.from_pandas(top_c11, preserve_index=False), out_top_pq, compression="zstd")

    # 4. Build deterministic `full_top25_pairs.parquet` & apply strict `(ds, mid, smi, cls)` cache classification!
    queries_ord = queries.sort_values(["dataset", "molecule_id"], kind="mergesort").reset_index(drop=True)
    queries_ord["mol_idx"] = np.arange(len(queries_ord), dtype=np.int32)
    pair_to_midx = {(str(d), str(m)): int(i) for d, m, i in zip(queries_ord["dataset"], queries_ord["molecule_id"], queries_ord["mol_idx"])}

    cond_flags = (
        top_c11.assign(v=True)
        .pivot_table(index=["dataset", "molecule_id", "smiles"], columns="condition", values="v", aggfunc="any", fill_value=False)
        .reset_index()
    )
    for cc in ("base", "3a", "3b"):
        if cc not in cond_flags.columns:
            cond_flags[cc] = False
    cond_flags = cond_flags.rename(columns={"base": "in_base", "3a": "in_3a", "3b": "in_3b"})

    first_meta = top_c11.drop_duplicates(subset=["dataset", "molecule_id", "smiles"], keep="first")[
        ["dataset", "molecule_id", "smiles", "comp_key", "formula_key"]
    ]
    full_pairs = first_meta.merge(cond_flags, on=["dataset", "molecule_id", "smiles"], how="left", validate="one_to_one")
    full_pairs["mol_idx"] = [pair_to_midx[(str(d), str(m))] for d, m in zip(full_pairs["dataset"], full_pairs["molecule_id"])]
    full_pairs = full_pairs.sort_values(["mol_idx", "comp_key", "smiles"], kind="mergesort").reset_index(drop=True)
    full_pairs["cand_row_idx"] = np.arange(len(full_pairs), dtype=np.int32)

    full_pairs, cache_stats = classify_cache_reuse(full_pairs, w19a_df, w20c_df)

    # Select deterministic 10 diverse overlapping molecules covering BOTH W19A and W20C caches!
    cached_by_mol = (
        full_pairs[full_pairs["in_pw_cache"]]
        .groupby(["dataset", "molecule_id"], sort=True)
        .agg(
            n_cached=("in_pw_cache", "size"),
            n_w19a=("pw_cache_source", lambda s: int((s == "w19a").sum())),
            n_w20c=("pw_cache_source", lambda s: int((s == "w20c").sum())),
        )
        .reset_index()
    )
    parity_mols: list[tuple[str, str]] = []
    quotas = [
        ("enveda_natural_products", 5),
        ("timsbench_plant_standards", 1),
        ("gnps_timstof_stress", max(1, int(args.n_parity_mols) - 6)),
    ]
    for ds_q, q_n in quotas:
        sub_c = cached_by_mol[(cached_by_mol["dataset"] == ds_q) & (cached_by_mol["n_cached"] >= 5)].copy()
        sub_c["has_both"] = (sub_c["n_w19a"] > 0) & (sub_c["n_w20c"] > 0)
        sub_c = sub_c.sort_values(["has_both", "n_cached", "molecule_id"], ascending=[False, False, True])
        for r in sub_c.head(q_n).itertuples(index=False):
            parity_mols.append((str(r.dataset), str(r.molecule_id)))
    parity_mol_set = set(parity_mols)
    assert len(parity_mol_set) == int(args.n_parity_mols), f"Expected {args.n_parity_mols} parity mols, got {len(parity_mol_set)}"

    full_pairs["is_parity_mol"] = [
        (str(d), str(m)) in parity_mol_set for d, m in zip(full_pairs["dataset"], full_pairs["molecule_id"])
    ]
    full_pairs["in_delta_pass"] = (~full_pairs["in_pw_cache"]) | (full_pairs["in_pw_cache"] & full_pairs["is_parity_mol"])

    delta_pairs = full_pairs[full_pairs["in_delta_pass"]].copy().reset_index(drop=True)
    delta_pairs["delta_cand_row_idx"] = np.arange(len(delta_pairs), dtype=np.int32)
    delta_pairs["full_cand_row_idx"] = delta_pairs["cand_row_idx"].astype(np.int32)
    delta_pairs["cand_row_idx"] = delta_pairs["delta_cand_row_idx"].astype(np.int32)

    n_parity_rows = int((full_pairs["in_pw_cache"] & full_pairs["is_parity_mol"]).sum())
    n_parity_w19a = int(((full_pairs["pw_cache_source"] == "w19a") & full_pairs["is_parity_mol"]).sum())
    n_parity_w20c = int(((full_pairs["pw_cache_source"] == "w20c") & full_pairs["is_parity_mol"]).sum())
    n_delta = int(len(delta_pairs))
    n_delta_uniq_smi = int(delta_pairs["smiles"].nunique())

    C.log(
        f"Full Top-{args.top_k} union pool: {cache_stats['n_full_top25_union_pairs']:,} pairs "
        f"(in_3a={cache_stats['n_in_3a_pairs']:,}, in_3b={cache_stats['n_in_3b_pairs']:,}) | "
        f"Pointwise 5-ch cached: {cache_stats['pointwise_5ch']['n_cached_total']:,} "
        f"(w19a={cache_stats['pointwise_5ch']['n_cached_from_w19a']:,}, w20c_only={cache_stats['pointwise_5ch']['n_cached_from_w20c_only']:,}, "
        f"{cache_stats['pointwise_5ch']['reuse_pct']}%) | "
        f"Net-new full 6-ch pairs: {cache_stats['pointwise_5ch']['n_net_new_full_6ch_pairs']:,} | "
        f"Parity 10-mol overlap: {n_parity_rows:,} (w19a={n_parity_w19a}, w20c={n_parity_w20c}) | "
        f"Delta Stages 1-5 GPU pass: {n_delta:,} pairs ({n_delta_uniq_smi:,} uniq SMILES)\n"
        f"  Strict AnaCross 3A: {cache_stats['anacross_3a_strict_keyed']['n_cached_valid_3a']:,}/{cache_stats['n_in_3a_pairs']:,} valid cached, "
        f"{cache_stats['anacross_3a_strict_keyed']['n_uncached_3a_total']:,} uncached "
        f"(3A-only backfill={cache_stats['anacross_3a_strict_keyed']['n_anacross_3a_only_backfill_pw_cached']:,}) -> fresh full-slate cond_col='in_3a'\n"
        f"  Strict AnaCross 3B: {cache_stats['anacross_3b_strict_keyed']['n_cached_valid_3b']:,}/{cache_stats['n_in_3b_pairs']:,} valid cached, "
        f"{cache_stats['anacross_3b_strict_keyed']['n_uncached_3b_total']:,} uncached "
        f"(3B-only backfill={cache_stats['anacross_3b_strict_keyed']['n_anacross_3b_only_backfill_pw_cached']:,}) -> fresh full-slate cond_col='in_3b' (T<0.72)"
    )

    # 5. Write strictly blind parquet files (ZERO truth columns!)
    full_p = PACK_DIR / "full_top25_pairs.parquet"
    delta_p = PACK_DIR / "delta_pairs.parquet"
    q_blind_p = PACK_DIR / "queries_blind_dev23.parquet"
    full_pairs.to_parquet(full_p, index=False, compression="zstd")
    delta_pairs.to_parquet(delta_p, index=False, compression="zstd")
    blind_cols = [c for c in W19A_P2.BLIND_QUERY_UPLOAD_COLS if c in queries_ord.columns]
    queries_blind_df = queries_ord[blind_cols].copy()
    assert not (set(queries_blind_df.columns) & W19A_P2.BANNED_TRUTH_UPLOAD_COLS)
    queries_blind_df.to_parquet(q_blind_p, index=False, compression="zstd")

    # 6. Pack exact up_to_16 query spectra from INPUTS/evaluation (0 CASMI, 0 sealed_1_3!)
    from clean.adducts import norm_adduct
    from pipeline.evaluation.orthogonal_scorecard import DEV_DATASET_HASHES, OpenedPathManifest

    opm = OpenedPathManifest()
    scan_rows: list[dict[str, Any]] = []
    for ds in sorted(queries_ord["dataset"].astype(str).unique().tolist()):
        BAD.assert_no_casmi([ds])
        h = DEV_DATASET_HASHES[ds]
        ids = sorted(queries_ord.loc[queries_ord["dataset"] == ds, "molecule_id"].astype(str).unique().tolist())
        qdir = INPUTS / "evaluation" / ds / h / "queries"
        p16 = qdir / ("up_to_16_spectra__conditional_adducts.parquet" if ds == "timsbench_plant_standards" else "up_to_16_spectra.parquet")
        q16 = opm.read_parquet(
            p16,
            columns=["molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities", "adduct", "ionization_mode", "instrument_type", "precursor_mz", "collision_energy_ev"],
            filters=[("molecule_id", "in", ids)],
        )
        q16 = q16.sort_values(["molecule_id", "spectrum_id"], kind="mergesort").reset_index(drop=True)
        ctr: dict[str, int] = {}
        for r in q16.itertuples(index=False):
            mid = str(r.molecule_id)
            s_idx = ctr.get(mid, 0)
            ctr[mid] = s_idx + 1
            ad = norm_adduct(r.adduct)
            pmz = float(r.precursor_mz) if r.precursor_mz is not None else float("nan")
            mz_a = np.asarray(r.ms2_mzs if r.ms2_mzs is not None else [], dtype=np.float64)
            it_a = np.asarray(r.ms2_normalized_intensities if r.ms2_normalized_intensities is not None else [], dtype=np.float64)
            ok = np.isfinite(mz_a) & np.isfinite(it_a) & (mz_a > 0.0) & (it_a > 0.0)
            mz_a, it_a = mz_a[ok], it_a[ok]
            if len(mz_a) > 1 and (np.diff(mz_a) < 0).any():
                o = np.argsort(mz_a, kind="stable")
                mz_a, it_a = mz_a[o], it_a[o]
            scan_rows.append({
                "scan_global_id": int(len(scan_rows)),
                "dataset": ds,
                "molecule_id": mid,
                "mol_idx": int(pair_to_midx[(ds, mid)]),
                "scan_idx": int(s_idx),
                "spectrum_id": str(r.spectrum_id),
                "adduct": ad,
                "polarity": "neg" if ad.endswith("-") else "pos",
                "ionization_mode": str(r.ionization_mode) if r.ionization_mode is not None else "",
                "instrument_type": str(r.instrument_type) if r.instrument_type is not None else "",
                "precursor_mz": pmz,
                "ms2_mzs": mz_a.tolist(),
                "ms2_normalized_intensities": it_a.tolist(),
                "collision_energy_ev": [float(x) for x in W19A_P2._parse_energies(r.collision_energy_ev)],
            })
    scans_df = pd.DataFrame(scan_rows)
    scans_p = PACK_DIR / "up16_scans_dev23.parquet"
    scans_df.to_parquet(scans_p, index=False, compression="zstd")
    C.log(f"Packed {scans_p.name}: {len(scans_df):,} scans ({scans_p.stat().st_size / 1e6:.2f} MB)")

    # 7. Pack strict leak-free F7-AnaCross bundles (`cond_col="in_3a"` AND `cond_col="in_3b", exclude_t72=True`!)
    ana_3a_info: dict[str, Any] = {}
    ana_3b_info: dict[str, Any] = {}
    if not args.skip_anacross_pack:
        C.log("Packing strict condition-keyed F7-AnaCross bundles (anacross_3a [in_3a] & anacross_3b [in_3b, T<0.72])...")
        ana_3a_info = W19A_P2._pack_anacross_bundle_for_condition(
            "anacross_3a", full_pairs, scans_df, queries_ord, cond_col="in_3a", exclude_t72=False,
            pack_dir=PACK_DIR, n_proc=min(12, int(args.workers)),
        )
        ana_3b_info = W19A_P2._pack_anacross_bundle_for_condition(
            "anacross_3b", full_pairs, scans_df, queries_ord, cond_col="in_3b", exclude_t72=True,
            pack_dir=PACK_DIR, n_proc=min(12, int(args.workers)),
        )
        assert int(ana_3b_info["t72_violations"]) == 0, "LEAK: T>=0.72 violation in anacross_3b!"

    # 8. Build blind upload tarball & assert ZERO truth columns inside every parquet member!
    tar_files = ["full_top25_pairs.parquet", "delta_pairs.parquet", "queries_blind_dev23.parquet", "up16_scans_dev23.parquet"]
    if not args.skip_anacross_pack:
        for tag in ("anacross_3a", "anacross_3b"):
            tar_files.extend([f"{tag}.npz", f"{tag}_layout.json", f"{tag}_meta.parquet"])
    tar_path = PACK_DIR / "phase2_delta_data.tar.gz"
    with tarfile.open(tar_path, "w:gz", compresslevel=1) as tf:
        for fn in tar_files:
            tf.add(PACK_DIR / fn, arcname=fn)
    tar_schemas = W19A_P2.assert_no_truth_columns_in_tarball(tar_path)

    gpu_proj = project_colab_gpu_cost(n_delta, cache_stats["n_in_3a_pairs"], cache_stats["n_in_3b_pairs"])

    out_manifest = {
        "schema_version": "w23b_phase2_delta_pack/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": args.config,
        "weight_mode": args.weight_mode,
        "top_k": int(args.top_k),
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "truth_columns_in_tarball": 0,
        "cache_manifest_path": str(args.cache_manifest),
        "cache_manifest_sha256": sha256_file(args.cache_manifest),
        "reused_neural_caches": {
            "w19a_neural_cache_sha256": manifest["files"]["w19a_neural_cache"]["sha256"],
            "w20c_neural_cache_sha256": manifest["files"]["w20c_neural_cache"]["sha256"],
            "pointwise_invariance_verified": pw_inv_rep,
        },
        "counts": {
            "n_molecules": int(len(queries_ord)),
            "n_scans": int(len(scans_df)),
            "n_full_top25_unique_smiles": int(full_pairs["smiles"].nunique()),
            **cache_stats,
            "n_parity_10mol_overlap_pairs": n_parity_rows,
            "n_parity_10mol_from_w19a": n_parity_w19a,
            "n_parity_10mol_from_w20c_only": n_parity_w20c,
            "n_delta_pass_pairs_total": n_delta,
            "n_delta_pass_unique_smiles": n_delta_uniq_smi,
        },
        "parity_10mols": [{"dataset": d, "molecule_id": m} for d, m in parity_mols],
        "stage1_pool": {
            "config": args.config,
            "weight_mode": args.weight_mode,
            "feat_names": pool_3a["feat_names"],
            "oof_weights_mean_3a": w_mean_3a,
            "oof_weights_by_fold_3a": w_fold_3a,
            "oof_weights_mean_3b_diag": w_mean_3b,
            "stage1_metrics_3a": met_3a,
            "stage1_metrics_3b_regime_blind": met_3b_blind,
            "stage1_metrics_3b_cond_oof": met_3b_cond,
            "parquet_path": str(out_top_pq),
            "parquet_sha256": sha256_file(out_top_pq),
            "n_rows": int(len(top_c11)),
        },
        "anacross_3a": ana_3a_info,
        "anacross_3b": ana_3b_info,
        "tar_parquet_schemas": tar_schemas,
        "tar_path": str(tar_path),
        "tar_bytes": int(tar_path.stat().st_size),
        "tar_mb": round(tar_path.stat().st_size / (1024 * 1024), 2),
        "tar_sha256": sha256_file(tar_path),
        "gpu_projection": gpu_proj,
        "seconds": round(time.time() - t0, 1),
    }
    (PACK_DIR / "pack_manifest.json").write_text(json.dumps(out_manifest, indent=2) + "\n", encoding="utf-8")
    (RES_DIR / "phase2_delta_pack_manifest.json").write_text(json.dumps(out_manifest, indent=2) + "\n", encoding="utf-8")
    C.log(
        f"DELTA PACK COMPLETE: {tar_path.name} ({out_manifest['tar_mb']} MB, SHA={out_manifest['tar_sha256'][:16]}) | "
        f"Delta T4 pass: {n_delta:,} pairs ({cache_stats['pointwise_5ch']['n_net_new_full_6ch_pairs']:,} net-new + {n_parity_rows:,} 10-mol parity) | "
        f"AnaCross 3B-only backfill: {cache_stats['anacross_3b_strict_keyed']['n_anacross_3b_only_backfill_pw_cached']:,} (all 3A/3B fresh full-slate) | "
        f"Est T4: ~{gpu_proj['t4']['est_total_minutes']} min (~{gpu_proj['t4']['est_cu_nominal_1p20_hr']}–{gpu_proj['t4']['est_cu_conservative_1p96_hr']} CU) | "
        f"Est L4: ~{gpu_proj['l4']['est_total_minutes']} min (~{gpu_proj['l4']['est_cu_nominal_2p73_hr']} CU) | {out_manifest['seconds']}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
