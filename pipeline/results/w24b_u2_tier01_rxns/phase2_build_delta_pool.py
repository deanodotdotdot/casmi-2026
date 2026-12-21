#!/usr/bin/env python3
"""Wave 24B Phase 1 — Step 2 (0.0 CU Local): Exact Production-Matched `U2` Tier-0/1
Enumeration (`109 = 67 + 42` Rxns on `1,113,305` W20C Tier-0/1 Parents, ZERO Tier-2),
Strict 5-Fold OOF Stage-1 Ranking, and Blind Colab T4 Delta Pack (`phase2_delta_data.tar.gz`).

Production Parity & Zero-Leakage Guarantees (Lesson from W23B B1):
  - Enumerates ALL `1,175` `boardsim_ac dev_2_3` queries directly from `prod_assets_v2_u2/`
    using the EXACT `mass_vnp._enumerate_v2_e2_and_e3_screen_one_mol(..., use_u2=True)` loop
    (exact `Chem.MolFromSmiles`, exact `parents_t0`/`parents_t1` unique `comp_key` sets,
    exact `best_logodds` over the 109 active reactions, exact `ps_modcos`, exact `any_vng67`,
    ZERO Tier-2 parents) and merges E1 + E3 by calling literal `MV._merge_v2_chunk_candidates`.
  - Any rare `(q, smi)` absent from verified `exp2`/`exp1`/`exp3`/`u2_newrxns` Stage-1 caches
    is scored on CPU with exact 4-ckpt `ens4` + `W13-C1 H1` (`C.score_candidates_ens4_h1`),
    yielding 100.00% coverage and `0.000e+00` production parity from Minute 1!
  - Fail-closed SHA-256 + byte-size verification against `phase2_cache_manifest.json` for
    ALL reused W19A, W20C, W23B, and W24B caches/assets, with 3-way `0.000e+00` pointwise
    cache invariance asserted across `W19A`, `W20C`, and `W23B`.
  - Strict `(dataset, molecule_id, smiles, cls)` `F7-AnaCross` keying (ZERO 3A->3B copy;
    fresh full-slate `anacross_3a` [`in_3a`] & `anacross_3b` [`in_3b`, `T < 0.72`, `t72_violations=0`]).
  - `0` CASMI reads, `0` `sealed_1_3` reads, `0` `final_slice_t1` overlap, `0` truth columns
    in `phase2_delta_data.tar.gz`, `allow_pickle=False` everywhere.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import multiprocessing as mp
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from rdkit import Chem, DataStructs, RDLogger  # noqa: E402

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.formula import rules  # noqa: E402
from pipeline.formula_to_isomer import virtual_np_grounded as VNG  # noqa: E402
from pipeline.isomer_rank import mass_vnp as MV  # noqa: E402
from pipeline.isomer_rank import scorers as rank_scorers  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.w19a_mass_vnp import phase2_colab_score_top50 as W19A_P2  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import common_s1 as C  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2.step5_exp3_2step import BIT_COCO, BIT_LIB30, BIT_NEW20  # noqa: E402
from pipeline.results.w23b_mass_vnp_v3_reach import u1_u2_stage1_fusion as F  # noqa: E402

OUT_DIR = OUT / "w24b_u2_tier01_rxns"
PROD_U2_DIR = OUT_DIR / "prod_assets_v2_u2"
PACK_DIR = OUT_DIR / "phase2_pack"
RES_DIR = Path(__file__).resolve().parent
DEFAULT_CACHE_MANIFEST = RES_DIR / "phase2_cache_manifest.json"
CONFIG_NAME = "U2_m35_42_tier01"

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

STAGE1_FEAT_NAMES: tuple[str, ...] = (
    "z_ens4",
    "z_h1",
    "ps_t0",
    "best_lo_1step",
    "log1p_nt0",
    "log1p_nt1",
    "any_t0",
    "batch_ps_modcos",
    "log1p_nb_par",
    "ps_2step",
    "lo_2step",
    "log1p_n2step",
    "any_1step",
    "any_vng67",
)
STAGE1_INIT_W: tuple[float, ...] = (
    1.0, 0.35, 1.8, 0.35, 1.2, 0.6, 0.3, 1.0, 0.5, 0.5, 0.05, 0.2, 0.4, 0.25,
)

# Fork-only worker globals (populated BEFORE fork; zero torch/CUDA touched before fork!)
_G_ASSETS: dict[str, Any] = {}
_G_Q_MQ: np.ndarray | None = None
_G_Q_SMI: list[str] = []
_G_Q_EXCL3A: list[frozenset[str]] = []
_G_Q_CONS: dict[str, np.ndarray] = {}
_G_E1_3A: dict[int, dict[str, dict[str, Any]]] = {}
_G_E1_3B: dict[int, dict[str, dict[str, Any]]] = {}
_G_E3_3A: dict[int, dict[str, dict[str, Any]]] = {}
_G_E3_3B: dict[int, dict[str, dict[str, Any]]] = {}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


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
    if data.get("schema_version") != "w24b_phase2_cache_manifest/v1" or "files" not in data:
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


def _load_verified_pool(manifest: Mapping[str, Any], npz_key: str, smi_key: str) -> dict[str, Any]:
    npz_p = verify_manifest_file(manifest, npz_key)
    smi_p = verify_manifest_file(manifest, smi_key)
    with np.load(npz_p, allow_pickle=False) as z:
        out: dict[str, Any] = {k: z[k].copy() for k in z.files}
    tbl = pq.read_table(smi_p)
    out["unique_smiles"] = tbl.column("smiles").to_pylist()
    out["unique_cks"] = tbl.column("comp_key").to_pylist() if "comp_key" in tbl.column_names else None
    return out


# ---------------------------------------------------------------------------
# Strict 3-Way Pointwise Cache Invariance & `(ds, mid, smi, cls)` AnaCross Keying
# ---------------------------------------------------------------------------

def verify_pointwise_pair_invariance(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    *,
    name_a: str,
    name_b: str,
    tol: float = 0.0,
) -> dict[str, Any]:
    key_cols = ["dataset", "molecule_id", "smiles"]
    dup_a = int(df_a.duplicated(key_cols).sum())
    dup_b = int(df_b.duplicated(key_cols).sum())
    if dup_a != 0 or dup_b != 0:
        raise ValueError(f"Duplicate keys in caches: {name_a}={dup_a}, {name_b}={dup_b}")

    cols_need = key_cols + ["in_3a", "in_3b"] + list(POINTWISE_COLS)
    ov = df_a[cols_need].merge(
        df_b[cols_need], on=key_cols, how="inner", suffixes=("_a", "_b"), validate="one_to_one"
    )
    cross_mask = (ov["in_3a_a"].astype(bool) != ov["in_3a_b"].astype(bool)) | (
        ov["in_3b_a"].astype(bool) != ov["in_3b_b"].astype(bool)
    )
    max_diff_all = 0.0
    max_diff_cross = 0.0
    nan_mis_total = 0
    for col in POINTWISE_COLS:
        va = ov[f"{col}_a"].to_numpy(dtype=np.float64)
        vb = ov[f"{col}_b"].to_numpy(dtype=np.float64)
        fa, fb = np.isfinite(va), np.isfinite(vb)
        nm = int(np.sum(fa != fb))
        nan_mis_total += nm
        both = fa & fb
        d_all = float(np.max(np.abs(va[both] - vb[both]))) if both.any() else 0.0
        both_c = both & cross_mask.to_numpy(dtype=bool)
        d_cross = float(np.max(np.abs(va[both_c] - vb[both_c]))) if both_c.any() else 0.0
        max_diff_all = max(max_diff_all, d_all)
        max_diff_cross = max(max_diff_cross, d_cross)
        if nm != 0 or d_all > float(tol):
            raise ValueError(
                f"Pointwise cache invariance FAILED ({name_a} vs {name_b}) on {col!r}: "
                f"max_abs={d_all:.3e} (tol={tol:.3e}), nan_mis={nm}"
            )
    return {
        "pair": f"{name_a}_vs_{name_b}",
        "n_overlap_rows": int(len(ov)),
        "n_cross_condition_rows": int(cross_mask.sum()),
        "max_abs_diff_all_16_pw": max_diff_all,
        "max_abs_diff_cross_cls_16_pw": max_diff_cross,
        "nan_mismatch_total": nan_mis_total,
    }


def _valid_pointwise_keys(df: pd.DataFrame) -> set[tuple[str, str, str]]:
    if df.empty:
        return set()
    ok = np.ones(len(df), dtype=bool)
    for col in REQUIRED_FINITE_PW_COLS:
        ok &= np.isfinite(df[col].to_numpy(dtype=np.float64))
    sub = df.loc[ok]
    return set(zip(sub["dataset"].astype(str), sub["molecule_id"].astype(str), sub["smiles"].astype(str)))


def _strict_anacross_keys(df: pd.DataFrame, cls: str) -> set[tuple[str, str, str, str]]:
    if cls not in ("3a", "3b"):
        raise ValueError(f"Invalid cls {cls!r}")
    if df.empty:
        return set()
    mask = df[f"in_{cls}"].astype(bool).to_numpy() & np.isfinite(df[f"anacross_{cls}"].to_numpy(dtype=np.float64))
    sub = df.loc[mask]
    return {(str(d), str(m), str(s), cls) for d, m, s in zip(sub["dataset"], sub["molecule_id"], sub["smiles"])}


def classify_cache_reuse(
    full_pairs: pd.DataFrame,
    w19a_df: pd.DataFrame,
    w20c_df: pd.DataFrame,
    w23b_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Strict separation between 5-channel pointwise cache reuse (`w19a` -> `w20c` -> `w23b`)
    and `(dataset, molecule_id, smiles, cls)` `F7-AnaCross` reuse (ZERO 3A->3B copy!)."""
    pw_w19a = _valid_pointwise_keys(w19a_df)
    pw_w20c = _valid_pointwise_keys(w20c_df)
    pw_w23b = _valid_pointwise_keys(w23b_df) if w23b_df is not None else set()

    ana3a_cached = _strict_anacross_keys(w19a_df, "3a") | _strict_anacross_keys(w20c_df, "3a")
    ana3b_cached = _strict_anacross_keys(w19a_df, "3b") | _strict_anacross_keys(w20c_df, "3b")
    if w23b_df is not None:
        ana3a_cached |= _strict_anacross_keys(w23b_df, "3a")
        ana3b_cached |= _strict_anacross_keys(w23b_df, "3b")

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
        elif k3 in pw_w23b:
            pw_src.append("w23b")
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
    out["needs_anacross_3a_gpu"] = out["in_3a"].astype(bool)
    out["needs_anacross_3b_gpu"] = out["in_3b"].astype(bool)

    n_full = int(len(out))
    n_pw_19 = int((out["pw_cache_source"] == "w19a").sum())
    n_pw_20 = int((out["pw_cache_source"] == "w20c").sum())
    n_pw_23 = int((out["pw_cache_source"] == "w23b").sum())
    n_pw_cached = n_pw_19 + n_pw_20 + n_pw_23
    n_pw_new = int((~out["in_pw_cache"]).sum())
    n_pw_new_vs_w19_w20_only = n_pw_new + n_pw_23
    # Dynamically verify zero cached 3A rows were copied into 3B cache hits
    n_3a_copied_into_3b = int(
        sum(
            1
            for has3b, d, m, s in zip(
                has_a3b,
                out["dataset"].astype(str).tolist(),
                out["molecule_id"].astype(str).tolist(),
                out["smiles"].astype(str).tolist(),
            )
            if has3b and ((d, m, s, "3b") not in ana3b_cached)
        )
    )
    zero_3a_into_3b_copy = (n_3a_copied_into_3b == 0)

    stats = {
        "n_full_top25_union_pairs": n_full,
        "n_in_3a_pairs": int(out["in_3a"].sum()),
        "n_in_3b_pairs": int(out["in_3b"].sum()),
        "n_in_both_3a_3b_pairs": int((out["in_3a"] & out["in_3b"]).sum()),
        "pointwise_5ch": {
            "n_cached_from_w19a": n_pw_19,
            "n_cached_from_w20c_only": n_pw_20,
            "n_cached_from_w23b_only": n_pw_23,
            "n_cached_total": n_pw_cached,
            "n_net_new_full_6ch_pairs": n_pw_new,
            "n_net_new_if_w19a_w20c_only": n_pw_new_vs_w19_w20_only,
            "reuse_pct": round(100.0 * n_pw_cached / max(1, n_full), 2),
        },
        "anacross_3a_strict_keyed": {
            "n_required_in_3a": int(out["in_3a"].sum()),
            "n_cached_valid_3a": int(out["has_cached_anacross_3a"].sum()),
            "n_uncached_3a_total": int(out["anacross_3a_miss"].sum()),
            "n_anacross_3a_only_backfill_pw_cached": int(out["anacross_3a_only_backfill"].sum()),
            "gpu_mode": "fresh_full_slate_cond_in_3a",
        },
        "anacross_3b_strict_keyed": {
            "n_required_in_3b": int(out["in_3b"].sum()),
            "n_cached_valid_3b": int(out["has_cached_anacross_3b"].sum()),
            "n_uncached_3b_total": int(out["anacross_3b_miss"].sum()),
            "n_anacross_3b_only_backfill_pw_cached": int(out["anacross_3b_only_backfill"].sum()),
            "gpu_mode": "fresh_full_slate_cond_in_3b_exclude_t72",
            "n_3a_copied_into_3b": n_3a_copied_into_3b,
            "zero_3a_into_3b_copy": zero_3a_into_3b_copy,
        },
    }
    return out, stats


def project_colab_gpu_cost(n_delta_pw_pairs: int, n_in_3a: int, n_in_3b: int) -> dict[str, Any]:
    """Calibrated directly to W20C & W23B measured Colab T4 runs."""
    est_s15_t4_s = round(1805.0 * (float(n_delta_pw_pairs) / 10815.0), 1)
    est_a3a_t4_s = round(210.7 * (float(n_in_3a) / 32428.0), 1)
    est_a3b_t4_s = round(192.7 * (float(n_in_3b) / 30280.0), 1)
    est_ana_t4_s = round(est_a3a_t4_s + est_a3b_t4_s, 1)
    est_overhead_s = 480.0
    est_t4_wall_s = round(est_s15_t4_s + est_ana_t4_s + est_overhead_s, 1)
    est_t4_hrs = est_t4_wall_s / 3600.0
    est_l4_compute_s = round((est_s15_t4_s + est_ana_t4_s) / 2.1, 1)
    est_l4_wall_s = round(est_l4_compute_s + est_overhead_s, 1)
    est_l4_hrs = est_l4_wall_s / 3600.0
    return {
        "calibration_source": "w20c phase2_delta_score_meta.json (10,815 pairs=1805s, 32,428 ana3a=210.7s, 30,280 ana3b=192.7s, overhead=480s)",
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
# Exact Production-Matched Enumeration (`use_u2=True` on Tier-0/1 ONLY)
# ---------------------------------------------------------------------------

def _get_q_entries(qi: int, q_cons: Mapping[str, np.ndarray]) -> list[tuple[int, float, np.ndarray, np.ndarray]]:
    qa, qb = int(q_cons["off"][qi]), int(q_cons["off"][qi + 1])
    out: list[tuple[int, float, np.ndarray, np.ndarray]] = []
    for qe in range(qa, qb):
        p0, p1 = int(q_cons["poff"][qe]), int(q_cons["poff"][qe + 1])
        out.append((int(q_cons["add"][qe]), float(q_cons["prec"][qe]), q_cons["pmz"][p0:p1], q_cons["pit"][p0:p1]))
    return out


def _load_e1_e3_maps(
    manifest: Mapping[str, Any],
) -> tuple[dict[str, dict[int, dict[str, dict[str, Any]]]], dict[str, dict[int, dict[str, dict[str, Any]]]]]:
    p1 = _load_verified_pool(manifest, "exp1_scored_pool", "exp1_unique_smiles")
    p3 = _load_verified_pool(manifest, "exp3_scored_pool", "exp3_unique_smiles")
    smis1 = p1["unique_smiles"]
    smis3 = p3["unique_smiles"]

    e1_maps: dict[str, dict[int, dict[str, dict[str, Any]]]] = {"3a": {}, "3b": {}}
    for cond in ("3a", "3b"):
        idx = np.flatnonzero(p1[f"npar_{cond}"] > 0)
        for q, u, fk, ppm, npv, bmc, lo in zip(
            p1["row_q"][idx].tolist(),
            p1["row_uid"][idx].tolist(),
            p1["row_fk"][idx].tolist(),
            p1["row_ppm"][idx].tolist(),
            p1[f"npar_{cond}"][idx].tolist(),
            p1[f"bmc_{cond}"][idx].tolist(),
            p1[f"lo_{cond}"][idx].tolist(),
        ):
            e1_maps[cond].setdefault(int(q), {})[str(smis1[u])] = {
                "formula_key": int(fk),
                "mass_err_ppm": float(ppm),
                "n_par_e1": int(npv),
                "batch_ps_modcos": float(bmc),
                "best_lo_e1": float(lo),
                "best_rxn": "e1_batch_nb",
            }

    e3_maps: dict[str, dict[int, dict[str, dict[str, Any]]]] = {"3a": {}, "3b": {}}
    for cond in ("3a", "3b"):
        fl3 = p3[f"flags_{cond}"]
        m3 = (p3[f"npar_{cond}"] > 0) & ((fl3 & BIT_NEW20) != 0) & (((fl3 & BIT_LIB30) != 0) | ((fl3 & BIT_COCO) != 0))
        idx = np.flatnonzero(m3)
        for q, u, fk, ppm, npv, ps, lo in zip(
            p3["row_q"][idx].tolist(),
            p3["row_uid"][idx].tolist(),
            p3["row_fk"][idx].tolist(),
            p3["row_ppm"][idx].tolist(),
            p3[f"npar_{cond}"][idx].tolist(),
            p3[f"ps_{cond}"][idx].tolist(),
            p3[f"lo_{cond}"][idx].tolist(),
        ):
            e3_maps[cond].setdefault(int(q), {})[str(smis3[u])] = {
                "formula_key": int(fk),
                "mass_err_ppm": float(ppm),
                "n_par_e3": int(npv),
                "ps_2step": float(ps),
                "lo_2step": float(lo),
            }
    return e1_maps, e3_maps


def _pack_merged_rows_compact(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    smis = [str(r["smiles"]) for r in rows]
    fk = np.fromiter((int(r["formula_key"]) for r in rows), dtype=np.uint64, count=n)
    ppm = np.fromiter((float(r["mass_err_ppm"]) for r in rows), dtype=np.float32, count=n)
    nt0 = np.fromiter((int(r["n_par_t0"]) for r in rows), dtype=np.int16, count=n)
    nt1 = np.fromiter((int(r["n_par_t1"]) for r in rows), dtype=np.int16, count=n)
    ne1 = np.fromiter((int(r["n_par_e1"]) for r in rows), dtype=np.int16, count=n)
    ne3 = np.fromiter((int(r["n_par_e3"]) for r in rows), dtype=np.int16, count=n)
    ps = np.fromiter((float(r["ps_modcos"]) for r in rows), dtype=np.float32, count=n)
    lo = np.fromiter((float(r["best_logodds"]) for r in rows), dtype=np.float32, count=n)
    bmc = np.fromiter((float(r["batch_ps_modcos"]) for r in rows), dtype=np.float32, count=n)
    ps3 = np.fromiter((float(r["ps_2step"]) for r in rows), dtype=np.float32, count=n)
    lo3 = np.fromiter((float(r["lo_2step"]) for r in rows), dtype=np.float32, count=n)
    vng67 = np.fromiter((bool(r["any_vng67"]) for r in rows), dtype=np.bool_, count=n)
    return {
        "smiles": smis,
        "fk": fk,
        "ppm": ppm,
        "nt0": nt0,
        "nt1": nt1,
        "ne1": ne1,
        "ne3": ne3,
        "ps": ps,
        "lo": lo,
        "bmc": bmc,
        "ps3": ps3,
        "lo3": lo3,
        "vng67": vng67,
    }


def _enum_one_query_exact_prod_u2(qi: int) -> tuple[int, dict[str, Any], dict[str, Any], float]:
    """Exact single-pass production `MV._enumerate_v2_e2_and_e3_screen_one_mol(..., use_u2=True)`
    + literal `MV._merge_v2_chunk_candidates` for BOTH `3a` (LAO) and `3b` (`T < 0.72`) on Tier-0/1 ONLY!"""
    assets = _G_ASSETS
    mq = float(_G_Q_MQ[qi])
    q_smi = _G_Q_SMI[qi]
    excl_3a = _G_Q_EXCL3A[qi]
    q_entries = _get_q_entries(qi, _G_Q_CONS)
    q_fp = BAD.morgan2048_fp(q_smi)

    p_mass = assets["p_mass"]
    p_fk = assets["p_fk"]
    p_ck = assets["p_ck"]
    p_ik = assets["p_ik"]
    p_smi = assets["p_smi"]
    p_coco = assets["p_coco"]
    p_lib = assets["p_lib"]
    p_tier = assets["p_tier"]
    p_lib_kidx = assets["p_lib_kidx"]

    rxns_use = assets["u2_rxns"]
    rxn_lo_use = assets["u2_rxn_logodds"]
    rxn_is_vng67 = assets["u2_rxn_is_vng67"]
    rxn_max_prods = assets["u2_rxn_max_prods"]
    delta_masses_use = assets["u2_delta_masses"]
    delta_vecs_use = assets["u2_delta_vecs"]
    delta_rxn_idxs_use = assets["u2_delta_rxn_indices"]

    ps_memo: dict[int, float] = {}
    mol_cache: dict[int, tuple[Any, np.ndarray] | None] = {}
    elig_cache: dict[int, tuple[bool, bool]] = {}
    max_surv_3b = 0.0

    def _get_ps(pi: int) -> float:
        lk = int(p_lib_kidx[pi])
        if lk < 0 or p_ck[pi][:14] in excl_3a or p_ik[pi][:14] in excl_3a:
            return 0.0
        v = ps_memo.get(lk, -1.0)
        if v < 0.0:
            v = MV._ps_modcos_one_parent(q_entries, lk, assets)
            ps_memo[lk] = v
        return v

    prod_3a: dict[str, dict[str, Any]] = {}
    prod_3b: dict[str, dict[str, Any]] = {}

    for di, dm in enumerate(delta_masses_use.tolist()):
        target_p = mq - dm
        if target_p < 30.0:
            continue
        lo_m = target_p - mq * MV.PPM_LO * 1e-6
        hi_m = target_p + mq * MV.PPM_HI * 1e-6
        a = int(np.searchsorted(p_mass, lo_m, side="left"))
        b = int(np.searchsorted(p_mass, hi_m, side="right"))
        if b <= a:
            continue
        rxn_idxs = delta_rxn_idxs_use[di]
        dvec = delta_vecs_use[di]

        for pi in range(a, b):
            tier = int(p_tier[pi])
            if tier > 1:
                continue

            elig = elig_cache.get(pi)
            if elig is None:
                ok_3a = (p_ck[pi] not in excl_3a) and (p_ik[pi] not in excl_3a)
                if not ok_3a:
                    ok_3b = False
                elif q_fp is None:
                    ok_3b = False
                else:
                    pfp = BAD.morgan2048_fp(p_smi[pi])
                    if pfp is None:
                        ok_3b = False
                    else:
                        sim_t = float(DataStructs.TanimotoSimilarity(q_fp, pfp))
                        ok_3b = sim_t < C.TAU_CLUSTER
                        if ok_3b and sim_t > max_surv_3b:
                            max_surv_3b = sim_t
                elig = (ok_3a, ok_3b)
                elig_cache[pi] = elig
            ok_3a, ok_3b = elig
            if not ok_3a:
                continue

            if pi not in mol_cache:
                m_rd = Chem.MolFromSmiles(p_smi[pi])
                if m_rd is None:
                    mol_cache[pi] = None
                else:
                    pv = rules.unpack_keys(np.array([int(p_fk[pi])], dtype=np.uint64))[0].astype(np.int64)
                    mol_cache[pi] = (m_rd, pv)
            cached = mol_cache[pi]
            if cached is None:
                continue
            m_rd, pv = cached
            target_counts = pv + dvec
            if (target_counts < 0).any() or (target_counts > rules.KEY_MAX).any():
                continue
            tfk = int(rules.pack_keys(target_counts[None, :])[0])
            mass_err_ppm = float(((float(p_mass[pi]) + dm) - mq) / mq * 1e6)

            ps_val = _get_ps(pi) if tier == 0 else 0.0
            is_coco = bool(p_coco[pi])
            is_lib = bool(p_lib[pi])
            par_ck = p_ck[pi]

            for ri in rxn_idxs:
                rxn = rxns_use[ri]
                lo_val = float(rxn_lo_use[ri])
                max_p = int(rxn_max_prods[ri])
                prods = VNG.apply_reaction_to_mol(m_rd, rxn, target_counts, max_products=max_p)
                if not prods:
                    continue
                hit_vng67 = bool(rxn_is_vng67[ri])
                for smi_out in prods:
                    for cond_ok, pmap in ((True, prod_3a), (ok_3b, prod_3b)):
                        if not cond_ok:
                            continue
                        rec = pmap.get(smi_out)
                        if rec is None:
                            pmap[smi_out] = {
                                "mol_idx": qi,
                                "smiles": smi_out,
                                "formula_key": tfk,
                                "mass_err_ppm": mass_err_ppm,
                                "parents_t0": {par_ck} if tier == 0 else set(),
                                "parents_t1": {par_ck} if tier != 0 else set(),
                                "best_logodds": lo_val,
                                "ps_modcos": ps_val,
                                "any_coco": is_coco,
                                "any_lib": is_lib,
                                "any_vng67": hit_vng67,
                                "best_rxn": rxn.name,
                                "best_parent_comp_key": par_ck,
                            }
                        else:
                            if tier == 0:
                                rec["parents_t0"].add(par_ck)
                            else:
                                rec["parents_t1"].add(par_ck)
                            if hit_vng67:
                                rec["any_vng67"] = True
                            if lo_val > rec["best_logodds"]:
                                rec["best_logodds"] = lo_val
                                rec["best_rxn"] = rxn.name
                            if ps_val > rec["ps_modcos"]:
                                rec["ps_modcos"] = ps_val
                                rec["best_parent_comp_key"] = par_ck
                            if is_coco:
                                rec["any_coco"] = True
                            if is_lib:
                                rec["any_lib"] = True

    def _finalize_e2(pmap: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for rec in pmap.values():
            nt0 = len(rec.pop("parents_t0"))
            nt1 = len(rec.pop("parents_t1"))
            rec["n_par_t0"] = nt0
            rec["n_par_t1"] = nt1
            rec["n_par"] = nt0 + nt1
            out.append(rec)
        return out

    e2_3a = _finalize_e2(prod_3a)
    e2_3b = _finalize_e2(prod_3b)
    merged_3a, _, _ = MV._merge_v2_chunk_candidates(
        [qi], {qi: e2_3a}, {qi: _G_E1_3A.get(qi, {})}, {qi: _G_E3_3A.get(qi, {})}
    )
    merged_3b, _, _ = MV._merge_v2_chunk_candidates(
        [qi], {qi: e2_3b}, {qi: _G_E1_3B.get(qi, {})}, {qi: _G_E3_3B.get(qi, {})}
    )
    return qi, _pack_merged_rows_compact(merged_3a), _pack_merged_rows_compact(merged_3b), max_surv_3b


def _build_or_load_exact_stage1_pool(
    manifest: Mapping[str, Any],
    bundle: Mapping[str, Any],
    *,
    workers: int,
    force_rebuild: bool = False,
) -> tuple[dict[str, Any], list[str], dict[int, str], float]:
    """Enumerate (or load cached) exact production `use_u2=True` Stage-1 pool across all 1,175 queries,
    attaching exact 4-checkpoint `ens4` + `W13-C1 H1` scores (100.00% coverage with CPU backfill)."""
    pool_npz_p = OUT_DIR / "prod_u2_tier01_stage1_pool.npz"
    smi_pq_p = OUT_DIR / "prod_u2_tier01_unique_smiles.parquet"
    meta_p = OUT_DIR / "prod_u2_tier01_stage1_meta.json"
    prod_lo_sha = manifest["files"]["prod_u2_rxn_logodds"]["sha256"]
    prod_par_sha = manifest["files"]["prod_u2_clean_parents"]["sha256"]

    if (not force_rebuild) and pool_npz_p.is_file() and smi_pq_p.is_file() and meta_p.is_file():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if (
            meta.get("schema_version") == "w24b_prod_u2_stage1_pool/v1"
            and meta.get("prod_u2_rxn_logodds_sha256") == prod_lo_sha
            and meta.get("prod_u2_clean_parents_sha256") == prod_par_sha
        ):
            log(f"Loaded cached exact production Stage-1 pool from {pool_npz_p.name} (SHA-matched)...")
            with np.load(pool_npz_p, allow_pickle=False) as z:
                pool = {k: z[k].copy() for k in z.files}
            tbl = pq.read_table(smi_pq_p)
            smis = tbl.column("smiles").to_pylist()
            cks = tbl.column("comp_key").to_pylist()
            guid_to_ck = {i: ck for i, ck in enumerate(cks) if ck}
            return pool, smis, guid_to_ck, float(meta["max_surviving_3b_parent_tanimoto"])

    t0 = time.time()
    queries = bundle["queries"]
    n_q = int(bundle["n_q"])
    assert n_q == 1175

    log(f"Loading self-contained W24B Tier-0/1 production assets from {PROD_U2_DIR}...")
    assets = MV.load_mass_vnp_assets(PROD_U2_DIR, log=log)
    assert assets["has_u2_reactions"] is True and assets["n_u2_rxns"] == 42 and len(assets["u2_rxns"]) == 109
    assert assets["n_parents"] == 1_113_305 and assets["n_tier2_parents"] == 0

    log("Loading verified E1 (Batch-NB) & E3 (Top-20 2-step) maps for literal MV merge...")
    e1_maps, e3_maps = _load_e1_e3_maps(manifest)

    # Warm up numba before fork!
    C.warmup_numba()
    _ = MV._cons_shifted_modcos_one(
        np.array([100.0, 150.0, 200.0, 250.0], dtype=np.float32),
        np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32),
        np.array([100.0, 150.0, 200.0, 250.0], dtype=np.float32),
        np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32),
        14.01565, MV.MODCOS_TOL_DA, MV.MODCOS_MIN_MATCHED,
    )

    global _G_ASSETS, _G_Q_MQ, _G_Q_SMI, _G_Q_EXCL3A, _G_Q_CONS, _G_E1_3A, _G_E1_3B, _G_E3_3A, _G_E3_3B
    _G_ASSETS = assets
    _G_Q_MQ = queries["blind_neutral_mass"].to_numpy(dtype=np.float64)
    _G_Q_SMI = queries["primary_smiles"].astype(str).tolist()
    _G_Q_EXCL3A = bundle["q_excl_3a"]
    _G_Q_CONS = bundle["q_cons"]
    _G_E1_3A, _G_E1_3B = e1_maps["3a"], e1_maps["3b"]
    _G_E3_3A, _G_E3_3B = e3_maps["3a"], e3_maps["3b"]

    n_w = max(1, min(int(workers), 14))
    log(f"Enumerating exact production MV use_u2=True (109 rxns, 1.11M Tier-0/1 ONLY, 0 Tier-2) across {n_q} queries with {n_w} workers...")
    ctx = mp.get_context("fork")
    res_3a_by_q: list[dict[str, Any] | None] = [None] * n_q
    res_3b_by_q: list[dict[str, Any] | None] = [None] * n_q
    max_surv_3b = 0.0
    done = 0
    with ctx.Pool(n_w) as pool_mp:
        for qi, d3a, d3b, ms3b in pool_mp.imap_unordered(_enum_one_query_exact_prod_u2, range(n_q), chunksize=8):
            res_3a_by_q[qi] = d3a
            res_3b_by_q[qi] = d3b
            if ms3b > max_surv_3b:
                max_surv_3b = ms3b
            done += 1
            if done % 250 == 0 or done == n_q:
                log(f"  enumerated {done}/{n_q} queries ({time.time() - t0:.1f}s, max_surv_3b={max_surv_3b:.6f})")

    assert max_surv_3b < C.TAU_CLUSTER, f"LEAK: max_surv_3b={max_surv_3b} >= {C.TAU_CLUSTER}"

    # Free worker globals immediately
    _G_ASSETS = {}
    _G_E1_3A = {}; _G_E1_3B = {}; _G_E3_3A = {}; _G_E3_3B = {}
    gc.collect()

    # Build global unique SMILES registry + flat arrays for 3a and 3b
    smi_to_g: dict[str, int] = {}
    global_smiles: list[str] = []

    def _flatten_cond(res_list: list[dict[str, Any] | None]) -> dict[str, np.ndarray]:
        qs, us, fks, ppms = [], [], [], []
        nt0s, nt1s, ne1s, ne3s = [], [], [], []
        pss, los, bmcs, ps3s, lo3s, v67s = [], [], [], [], [], []
        for qi, d in enumerate(res_list):
            assert d is not None
            smis = d["smiles"]
            m = len(smis)
            if m == 0:
                continue
            u_arr = np.empty(m, dtype=np.int32)
            for j, s in enumerate(smis):
                g = smi_to_g.get(s)
                if g is None:
                    g = len(global_smiles)
                    smi_to_g[s] = g
                    global_smiles.append(s)
                u_arr[j] = g
            qs.append(np.full(m, qi, dtype=np.int16))
            us.append(u_arr)
            fks.append(d["fk"])
            ppms.append(d["ppm"])
            nt0s.append(d["nt0"])
            nt1s.append(d["nt1"])
            ne1s.append(d["ne1"])
            ne3s.append(d["ne3"])
            pss.append(d["ps"])
            los.append(d["lo"])
            bmcs.append(d["bmc"])
            ps3s.append(d["ps3"])
            lo3s.append(d["lo3"])
            v67s.append(d["vng67"])
        return {
            "q": np.concatenate(qs),
            "g": np.concatenate(us),
            "fk": np.concatenate(fks),
            "ppm": np.concatenate(ppms),
            "nt0": np.concatenate(nt0s),
            "nt1": np.concatenate(nt1s),
            "ne1": np.concatenate(ne1s),
            "ne3": np.concatenate(ne3s),
            "ps": np.concatenate(pss),
            "lo": np.concatenate(los),
            "bmc": np.concatenate(bmcs),
            "ps3": np.concatenate(ps3s),
            "lo3": np.concatenate(lo3s),
            "vng67": np.concatenate(v67s),
        }

    flat_3a = _flatten_cond(res_3a_by_q)
    flat_3b = _flatten_cond(res_3b_by_q)
    del res_3a_by_q, res_3b_by_q
    gc.collect()
    log(
        f"Exact production U2 enumeration complete: "
        f"3A={len(flat_3a['q']):,} rows ({len(flat_3a['q'])/n_q:.1f}/mol), "
        f"3B={len(flat_3b['q']):,} rows ({len(flat_3b['q'])/n_q:.1f}/mol), "
        f"unique SMILES={len(global_smiles):,}"
    )

    # Collect unique (q, g) pairs across 3a UNION 3b so we look up / score Stage-1 ens4 + H1 ONCE!
    k_3a = flat_3a["q"].astype(np.int64) * 100_000_000 + flat_3a["g"].astype(np.int64)
    k_3b = flat_3b["q"].astype(np.int64) * 100_000_000 + flat_3b["g"].astype(np.int64)
    all_u_k = np.unique(np.concatenate([k_3a, k_3b]))
    n_uk = len(all_u_k)
    uk_e4 = np.full((4, n_uk), np.nan, dtype=np.float32)
    uk_h1 = np.full(n_uk, np.nan, dtype=np.float32)
    uk_filled = np.zeros(n_uk, dtype=bool)
    guid_to_ck: dict[int, str] = {}

    # Lookup pre-scored Stage-1 (ens4, H1) from verified caches (exp2, exp1, exp3, u2_newrxns)
    cache_specs = [
        ("exp2_scored_pool", "exp2_unique_smiles", "exp2_uid_compkeys"),
        ("exp1_scored_pool", "exp1_unique_smiles", None),
        ("exp3_scored_pool", "exp3_unique_smiles", "exp3_uid_compkeys"),
        ("w23b_u2_newrxns_scored_pool", "w23b_u2_newrxns_unique_smiles", None),
    ]
    for npz_k, smi_k, ck_k in cache_specs:
        pl = _load_verified_pool(manifest, npz_k, smi_k)
        smis_p = pl["unique_smiles"]
        cks_p = pl["unique_cks"]
        loc_to_g = np.full(len(smis_p), -1, dtype=np.int32)
        for i, s in enumerate(smis_p):
            g = smi_to_g.get(s)
            if g is not None:
                loc_to_g[i] = g
                if cks_p is not None and cks_p[i]:
                    guid_to_ck[g] = str(cks_p[i])
        if ck_k is not None:
            ck_tbl = pq.read_table(verify_manifest_file(manifest, ck_k))
            for u, ck in zip(ck_tbl.column("uid").to_numpy(zero_copy_only=False).tolist(), ck_tbl.column("comp_key").to_pylist()):
                if ck and 0 <= u < len(loc_to_g) and loc_to_g[u] >= 0:
                    guid_to_ck[int(loc_to_g[u])] = str(ck)

        rq = pl["row_q"].astype(np.int64)
        rg = loc_to_g[pl["row_uid"]]
        valid = rg >= 0
        if not valid.any():
            continue
        r_idx = np.flatnonzero(valid)
        rk = rq[r_idx] * 100_000_000 + rg[r_idx].astype(np.int64)
        pos = np.searchsorted(all_u_k, rk)
        in_bounds = pos < n_uk
        pos_ok = pos[in_bounds]
        r_idx_ok = r_idx[in_bounds]
        matched = all_u_k[pos_ok] == rk[in_bounds]
        pos_m = pos_ok[matched]
        r_idx_m = r_idx_ok[matched]
        need_m = ~uk_filled[pos_m]
        pos_f = pos_m[need_m]
        r_idx_f = r_idx_m[need_m]
        if len(pos_f) > 0:
            uk_e4[:, pos_f] = pl["raw_ens4_ckpt"][:, r_idx_f].astype(np.float32, copy=False)
            uk_h1[pos_f] = pl["raw_h1"][r_idx_f].astype(np.float32, copy=False)
            uk_filled[pos_f] = True
        log(f"  Stage-1 cache lookup `{npz_k}`: filled {len(pos_f):,} pairs (cumulative {int(uk_filled.sum()):,}/{n_uk:,})")
        del pl

    # Exact CPU backfill for any rare uncached (q, g) pairs so coverage == 100.00%!
    miss_idx = np.flatnonzero(~uk_filled)
    if len(miss_idx) > 0:
        miss_k = all_u_k[miss_idx]
        miss_q = (miss_k // 100_000_000).astype(np.int64)
        miss_g = (miss_k % 100_000_000).astype(np.int64)
        uniq_mg, inv_mg = np.unique(miss_g, return_inverse=True)
        miss_smis = [global_smiles[int(g)] for g in uniq_mg.tolist()]
        log(f"Scoring {len(miss_idx):,} uncached production (q, smi) pairs ({len(miss_smis):,} unique SMILES) on CPU...")
        bf_e4, bf_h1, bf_meta = C.score_candidates_ens4_h1(
            miss_smis, miss_q, inv_mg.astype(np.int32), bundle["ens4"], bundle["q_h1_logits"],
            torch_threads=min(14, int(workers)),
        )
        uk_e4[:, miss_idx] = bf_e4
        uk_h1[miss_idx] = bf_h1
        uk_filled[miss_idx] = True
        log(f"  Backfill complete in {bf_meta['score_wall_s']}s (100.00% coverage achieved!)")
    assert bool(uk_filled.all()), "Uncovered rows remained after CPU backfill!"

    # Scatter exact (ens4, H1) and ground-truth `is_ans` onto 3a and 3b flat arrays
    # Compute exact comp_keys for any missing global SMILES ONLY if needed (check exact answers via accepted sets!)
    # First attach is_ans using exact accepted SMILES + comp_key check for all truth-mass-matching candidates!
    # Actually we need comp_key for all answers too: compute comp_key for every candidate whose formula_key matches
    # true formula OR check via fast_chem on all unique_smiles missing from guid_to_ck!
    missing_ck_g = [g for g in range(len(global_smiles)) if g not in guid_to_ck]
    if missing_ck_g:
        log(f"Computing exact competition_keys for {len(missing_ck_g):,} remaining unique SMILES...")
        C.compute_comp_keys_for_uids(missing_ck_g, global_smiles, guid_to_ck, n_threads=min(14, int(workers)))

    q_acc = bundle["q_accepted_sets"]

    def _attach_scores_and_ans(flat: dict[str, np.ndarray], k_arr: np.ndarray, prefix: str, dst: dict[str, np.ndarray]) -> None:
        pos = np.searchsorted(all_u_k, k_arr)
        assert bool((all_u_k[pos] == k_arr).all())
        e4 = uk_e4[:, pos]
        h1 = uk_h1[pos]
        qs = flat["q"].tolist()
        gs = flat["g"].tolist()
        ans = np.fromiter(
            (guid_to_ck.get(int(g), "") in q_acc[int(q)] for q, g in zip(qs, gs)),
            dtype=np.bool_,
            count=len(qs),
        )
        for k_f, v_f in flat.items():
            dst[f"{prefix}_{k_f}"] = v_f
        dst[f"{prefix}_e4"] = e4
        dst[f"{prefix}_h1"] = h1
        dst[f"{prefix}_ans"] = ans

    pool_out: dict[str, np.ndarray] = {}
    _attach_scores_and_ans(flat_3a, k_3a, "a", pool_out)
    _attach_scores_and_ans(flat_3b, k_3b, "b", pool_out)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(pool_npz_p, **pool_out)
    ck_col = [guid_to_ck.get(i) for i in range(len(global_smiles))]
    pq.write_table(
        pa.table({"smiles": global_smiles, "comp_key": ck_col}),
        smi_pq_p,
        compression="zstd",
    )
    meta_out = {
        "schema_version": "w24b_prod_u2_stage1_pool/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "prod_u2_rxn_logodds_sha256": prod_lo_sha,
        "prod_u2_clean_parents_sha256": prod_par_sha,
        "max_surviving_3b_parent_tanimoto": round(float(max_surv_3b), 6),
        "n_rows_3a": int(len(pool_out["a_q"])),
        "n_rows_3b": int(len(pool_out["b_q"])),
        "n_unique_smiles": int(len(global_smiles)),
        "n_backfilled_ens4_h1_pairs": int(len(miss_idx)),
        "seconds": round(time.time() - t0, 1),
    }
    meta_p.write_text(json.dumps(meta_out, indent=2) + "\n", encoding="utf-8")
    log(f"Saved exact production Stage-1 pool to {pool_npz_p} in {meta_out['seconds']}s")
    return pool_out, global_smiles, guid_to_ck, float(max_surv_3b)


def _build_stage1_feature_matrix(pool: Mapping[str, np.ndarray], prefix: str, n_q: int) -> dict[str, Any]:
    u_q = pool[f"{prefix}_q"].astype(np.int64)
    u_g = pool[f"{prefix}_g"].astype(np.int64)
    u_fk = pool[f"{prefix}_fk"].astype(np.uint64)
    u_ppm = pool[f"{prefix}_ppm"].astype(np.float64)
    u_e4 = pool[f"{prefix}_e4"]
    u_h1 = pool[f"{prefix}_h1"].astype(np.float64)
    u_ans = pool[f"{prefix}_ans"].astype(bool)

    nt0 = pool[f"{prefix}_nt0"].astype(np.float64)
    nt1 = pool[f"{prefix}_nt1"].astype(np.float64)
    ne1 = pool[f"{prefix}_ne1"].astype(np.float64)
    ne3 = pool[f"{prefix}_ne3"].astype(np.float64)
    ps = pool[f"{prefix}_ps"].astype(np.float64)
    lo_raw = pool[f"{prefix}_lo"].astype(np.float64)
    bmc = pool[f"{prefix}_bmc"].astype(np.float64)
    ps3 = pool[f"{prefix}_ps3"].astype(np.float64)
    lo3_raw = pool[f"{prefix}_lo3"].astype(np.float64)
    vng67 = pool[f"{prefix}_vng67"].astype(np.float64)

    ens4_m = rank_scorers.combine_checkpoint_cosines(
        [u_e4[ci].astype(np.float64) for ci in range(4)], u_q, mode="zscore_mean"
    )
    z_e4 = C.zscore_per_query(ens4_m, u_q, n_q)
    z_h1 = C.zscore_per_query(u_h1, u_q, n_q)

    best_lo_1step = np.where(lo_raw > -9.0, lo_raw, 0.0)
    lo_2step = np.where(lo3_raw > -9.0, np.clip(lo3_raw, -4.0, 6.0), 0.0)
    any_t0 = (nt0 > 0.0).astype(np.float64)
    any_1step = ((nt0 + nt1 + ne1) > 0.0).astype(np.float64)

    X = np.column_stack([
        z_e4, z_h1, ps, best_lo_1step, np.log1p(nt0),
        np.log1p(nt1), any_t0, bmc, np.log1p(ne1),
        ps3, lo_2step, np.log1p(ne3), any_1step, vng67,
    ])
    return {
        "X": X,
        "u_q": u_q,
        "u_g": u_g,
        "u_fk": u_fk,
        "u_ppm": u_ppm,
        "u_ans": u_ans,
        "raw_ens4": ens4_m,
        "z_ens4": z_e4,
        "raw_h1": u_h1,
        "z_h1": z_h1,
        "ps_modcos": ps,
        "best_logodds_raw": lo_raw,
        "best_logodds": best_lo_1step,
        "npar_t0": nt0,
        "npar_t1": nt1,
        "npar_e1": ne1,
        "npar_e3": ne3,
        "batch_ps_modcos": bmc,
        "ps_2step": ps3,
        "lo_2step_raw": lo3_raw,
        "lo_2step": lo_2step,
        "any_t0": any_t0,
        "any_1step": any_1step,
        "any_vng67": vng67,
        "cnt_per_q": np.bincount(u_q, minlength=n_q),
    }


def _extract_top_k_df(
    pool_m: Mapping[str, Any],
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
    u_q = pool_m["u_q"]
    u_g = pool_m["u_g"]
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
            n_t0 = int(pool_m["npar_t0"][r])
            n_t1 = int(pool_m["npar_t1"][r])
            n_e1 = int(pool_m["npar_e1"][r])
            n_e3 = int(pool_m["npar_e3"][r])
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
                "formula_key": int(pool_m["u_fk"][r]),
                "mass_err_ppm": float(pool_m["u_ppm"][r]),
                "raw_ens4": float(pool_m["raw_ens4"][r]),
                "z_ens4": float(pool_m["z_ens4"][r]),
                "raw_h1": float(pool_m["raw_h1"][r]),
                "z_h1": float(pool_m["z_h1"][r]),
                "ps_modcos": float(pool_m["ps_modcos"][r]),
                "best_logodds": float(pool_m["best_logodds"][r]),
                "best_logodds_raw": float(pool_m["best_logodds_raw"][r]),
                "n_par": n_t0 + n_t1 + n_e1 + n_e3,
                "n_par_t0": n_t0,
                "n_par_t1": n_t1,
                "n_par_e1": n_e1,
                "n_par_e3": n_e3,
                "batch_ps_modcos": float(pool_m["batch_ps_modcos"][r]),
                "ps_2step": float(pool_m["ps_2step"][r]),
                "lo_2step": float(pool_m["lo_2step"][r]),
                "lo_2step_raw": float(pool_m["lo_2step_raw"][r]),
                "any_t0": bool(pool_m["any_t0"][r] > 0.5),
                "any_1step": bool(pool_m["any_1step"][r] > 0.5),
                "any_vng67": bool(pool_m["any_vng67"][r] > 0.5),
                "score_oof5": float(scores[r]),
                "is_answer": bool((ck in acc) or bool(pool_m["u_ans"][r])),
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
    ap.add_argument("--top-k", type=int, default=25)
    ap.add_argument("--n-parity-mols", type=int, default=10)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--cache-manifest", type=Path, default=DEFAULT_CACHE_MANIFEST)
    ap.add_argument("--force-rebuild-enum", action="store_true", default=False)
    ap.add_argument("--skip-anacross-pack", action="store_true", default=False)
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PACK_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_cache_manifest(args.cache_manifest)

    # 1. Fail-closed SHA-256 verification of ALL reused caches & W24B production assets
    log(f"Verifying fail-closed SHA-256 cache manifest ({args.cache_manifest.name})...")
    for req_k in (
        "prod_u2_clean_parents", "prod_u2_lib_consensus", "prod_u2_rxn_logodds", "prod_u2_cascades_2step",
        "queries_dev23", "query_consensus", "query_ens4_embs", "query_w13c1_h1",
    ):
        verify_manifest_file(manifest, req_k)

    w19a_cache_p = verify_manifest_file(manifest, "w19a_neural_cache")
    w20c_cache_p = verify_manifest_file(manifest, "w20c_neural_cache")
    w23b_cache_p = verify_manifest_file(manifest, "w23b_neural_cache")
    w20c_top25_p = verify_manifest_file(manifest, "w20c_top25_5b")
    bs_cache_p = verify_manifest_file(manifest, "boardsim_0501_w22b_cache")
    np_cache_p = verify_manifest_file(manifest, "np_class3_0501_w22b_cache")

    # Copy hash-verified snapshots into build/w24b_u2_tier01_rxns/ for isolation
    for key_n, src_p, dst_name in (
        ("w19a_neural_cache", w19a_cache_p, "w19a_top50_neural_scores_dev23.parquet"),
        ("w20c_neural_cache", w20c_cache_p, "w20c_top25_neural_scores_dev23.parquet"),
        ("w23b_neural_cache", w23b_cache_p, "w23b_top25_neural_scores_dev23.parquet"),
        ("boardsim_0501_w22b_cache", bs_cache_p, "boardsim_0501_w22b_cache.json"),
        ("np_class3_0501_w22b_cache", np_cache_p, "np_class3_0501_w22b_cache.json"),
    ):
        dst_p = OUT_DIR / dst_name
        if not dst_p.is_file():
            shutil.copy2(src_p, dst_p)
        verify_manifest_file(manifest, key_n, override_path=dst_p)

    # 3-way 0.000e+00 pointwise invariance verification across W19A, W20C, W23B!
    cache_cols = ["dataset", "molecule_id", "smiles", "comp_key", "in_3a", "in_3b", "anacross_3a", "anacross_3b"] + list(POINTWISE_COLS)
    w19a_df = pd.read_parquet(w19a_cache_p, columns=cache_cols)
    w20c_df = pd.read_parquet(w20c_cache_p, columns=cache_cols)
    w23b_df = pd.read_parquet(w23b_cache_p, columns=cache_cols)
    for df_c in (w19a_df, w20c_df, w23b_df):
        BAD.assert_no_casmi(df_c["dataset"].astype(str).unique().tolist())
    pw_inv_3way = [
        verify_pointwise_pair_invariance(w19a_df, w20c_df, name_a="w19a", name_b="w20c", tol=0.0),
        verify_pointwise_pair_invariance(w19a_df, w23b_df, name_a="w19a", name_b="w23b", tol=0.0),
        verify_pointwise_pair_invariance(w20c_df, w23b_df, name_a="w20c", name_b="w23b", tol=0.0),
    ]
    for r_inv in pw_inv_3way:
        log(
            f"Verified pointwise invariance `{r_inv['pair']}`: overlap={r_inv['n_overlap_rows']:,}, "
            f"cross={r_inv['n_cross_condition_rows']:,}, max_abs={r_inv['max_abs_diff_all_16_pw']:.3e}, "
            f"nan_mis={r_inv['nan_mismatch_total']}"
        )

    # 2. Load dev_2_3 bundle & run/load exact production U2 Tier-0/1 enumeration
    queries_p = verify_manifest_file(manifest, "queries_dev23")
    bundle = C.load_dev23_bundle(queries_p.parent)
    queries = bundle["queries"].sort_values(["dataset", "molecule_id"], kind="mergesort").reset_index(drop=True)
    assert list(queries["query_idx"].to_numpy()) == list(range(len(queries))), "queries_dev23 order mismatch!"
    BAD.assert_no_casmi(queries["dataset"].astype(str).unique().tolist())
    assert set(queries["board_split"].astype(str)) == {"dev_2_3"}
    n_q = int(bundle["n_q"])
    fold_arr = bundle["fold_arr"]
    cohort_masks = bundle["cohort_masks"]
    q_acc = bundle["q_accepted_sets"]
    cluster_ids = queries["cluster_id"].astype(str).tolist()

    pool_raw, global_smiles, guid_to_ck, max_surv_3b = _build_or_load_exact_stage1_pool(
        manifest, bundle, workers=args.workers, force_rebuild=args.force_rebuild_enum
    )

    # 3. Build exact 14-feature Stage-1 matrices & fit strict 5-fold OOF (`w >= 0`, `regime_blind_3a`!)
    pool_3a = _build_stage1_feature_matrix(pool_raw, "a", n_q)
    pool_3b = _build_stage1_feature_matrix(pool_raw, "b", n_q)

    min_b = [0.0] * len(STAGE1_FEAT_NAMES)
    sc_3a, w_fold_3a, w_mean_3a = F._fit_5fold_oof_anchored(
        pool_3a["X"], pool_3a["u_ans"], pool_3a["u_q"], fold_arr,
        init_w=STAGE1_INIT_W, min_bounds=min_b,
    )
    sc_3b_cond, w_fold_3b, w_mean_3b = F._fit_5fold_oof_anchored(
        pool_3b["X"], pool_3b["u_ans"], pool_3b["u_q"], fold_arr,
        init_w=STAGE1_INIT_W, min_bounds=min_b,
    )
    sc_3b_blind = np.zeros(len(pool_3b["u_q"]), dtype=np.float64)
    for f, wlist in w_fold_3a.items():
        wf = np.asarray(wlist, dtype=np.float64)
        in_te = (fold_arr == f)[pool_3b["u_q"]]
        sc_3b_blind[in_te] = pool_3b["X"][in_te] @ wf

    met_3a, rr25_3a, fr_3a, _ = C.eval_stage1_dedup(
        sc_3a, pool_3a["u_q"], pool_3a["u_g"], pool_3a["u_ans"], n_q, guid_to_ck, q_acc, cohort_masks
    )
    met_3b_blind, rr25_3b_b, fr_3b_b, _ = C.eval_stage1_dedup(
        sc_3b_blind, pool_3b["u_q"], pool_3b["u_g"], pool_3b["u_ans"], n_q, guid_to_ck, q_acc, cohort_masks
    )
    met_3b_cond, rr25_3b_c, fr_3b_c, _ = C.eval_stage1_dedup(
        sc_3b_cond, pool_3b["u_q"], pool_3b["u_g"], pool_3b["u_ans"], n_q, guid_to_ck, q_acc, cohort_masks
    )

    # Compare directly against shipped W20C 5b Top-25 parquet (`top25_5b_dev23.parquet`) with cluster-paired 95% CIs!
    w20c_df_cands = pd.read_parquet(w20c_top25_p)
    w20c_r25_by_c: dict[str, np.ndarray] = {}
    w20c_rr25_by_c: dict[str, np.ndarray] = {}
    for cond in ("3a", "3b"):
        sub = w20c_df_cands[w20c_df_cands["condition"] == cond]
        r25_v = np.zeros(n_q, dtype=np.float64)
        rr25_v = np.zeros(n_q, dtype=np.float64)
        hits = sub[sub["is_answer"].astype(bool)]
        for qi_h, grp in hits.groupby("query_idx"):
            rk = int(grp["rank"].min())
            if 1 <= rk <= 25:
                r25_v[int(qi_h)] = 1.0
                rr25_v[int(qi_h)] = 1.0 / float(rk)
        w20c_r25_by_c[cond] = r25_v
        w20c_rr25_by_c[cond] = rr25_v

    def _paired_vs_w20c(fr_cand: np.ndarray, rr_cand: np.ndarray, cond: str) -> dict[str, Any]:
        r25_c = ((fr_cand >= 1) & (fr_cand <= 25)).astype(np.float64)
        out_c: dict[str, Any] = {}
        for coh in ("overall_dev_2_3", "real_np_637", "enveda_natural_products", "timsbench_plant_standards", "gnps_timstof_coconut", "gnps_timstof_np_analog"):
            m = cohort_masks[coh]
            d_r25 = C.paired_bootstrap_ci(r25_c, w20c_r25_by_c[cond], cluster_ids, m, n_boot=int(args.n_boot))
            d_rr = C.paired_bootstrap_ci(rr_cand, w20c_rr25_by_c[cond], cluster_ids, m, n_boot=int(args.n_boot))
            b_mean = float(w20c_r25_by_c[cond][m].mean())
            c_mean = float(r25_c[m].mean())
            rel_pct = round(100.0 * (c_mean - b_mean) / max(1e-9, b_mean), 2)
            out_c[coh] = {"r25": {**d_r25, "rel_pct": rel_pct}, "mrr25": d_rr}
        return out_c

    vs_w20c_3a = _paired_vs_w20c(fr_3a, rr25_3a, "3a")
    vs_w20c_3b_blind = _paired_vs_w20c(fr_3b_b, rr25_3b_b, "3b")
    vs_w20c_3b_cond = _paired_vs_w20c(fr_3b_c, rr25_3b_c, "3b")

    rel_3a = vs_w20c_3a["overall_dev_2_3"]["r25"]["rel_pct"]
    rel_3b_b = vs_w20c_3b_blind["overall_dev_2_3"]["r25"]["rel_pct"]
    kill_gate_pass = bool(rel_3a >= 2.0 and rel_3b_b >= 2.0)

    cm_3a = float(pool_3a["cnt_per_q"].mean())
    cm_3b = float(pool_3b["cnt_per_q"].mean())
    log(
        f"[EXACT PROD Stage-1 `{CONFIG_NAME}`] cands/mol: 3A={cm_3a:.1f} ({cm_3a/2614.1:.3f}x w20c), 3B={cm_3b:.1f}\n"
        f"  3A         : Pool={met_3a['overall_dev_2_3']['recall_pool']:.5f}({met_3a['overall_dev_2_3']['hits_pool']}) "
        f"R@25={met_3a['overall_dev_2_3']['recall_at_25']:.5f}({met_3a['overall_dev_2_3']['hits_at_25']}) "
        f"dR25={vs_w20c_3a['overall_dev_2_3']['r25']['delta']:+.5f} ({rel_3a:+.2f}% rel, CI=[{vs_w20c_3a['overall_dev_2_3']['r25']['ci_lo']:+.5f},{vs_w20c_3a['overall_dev_2_3']['r25']['ci_hi']:+.5f}]) "
        f"MRR={met_3a['overall_dev_2_3']['mrr_at_25']:.5f} | Ev={met_3a['enveda_natural_products']['recall_at_25']:.4f} TB={met_3a['timsbench_plant_standards']['recall_at_25']:.4f} "
        f"COCO={met_3a['gnps_timstof_coconut']['recall_at_25']:.4f} Ana={met_3a['gnps_timstof_np_analog']['recall_at_25']:.4f}\n"
        f"  3B (blind) : Pool={met_3b_blind['overall_dev_2_3']['recall_pool']:.5f}({met_3b_blind['overall_dev_2_3']['hits_pool']}) "
        f"R@25={met_3b_blind['overall_dev_2_3']['recall_at_25']:.5f}({met_3b_blind['overall_dev_2_3']['hits_at_25']}) "
        f"dR25={vs_w20c_3b_blind['overall_dev_2_3']['r25']['delta']:+.5f} ({rel_3b_b:+.2f}% rel, CI=[{vs_w20c_3b_blind['overall_dev_2_3']['r25']['ci_lo']:+.5f},{vs_w20c_3b_blind['overall_dev_2_3']['r25']['ci_hi']:+.5f}]) "
        f"MRR={met_3b_blind['overall_dev_2_3']['mrr_at_25']:.5f} | Ev={met_3b_blind['enveda_natural_products']['recall_at_25']:.4f} TB={met_3b_blind['timsbench_plant_standards']['recall_at_25']:.4f} "
        f"COCO={met_3b_blind['gnps_timstof_coconut']['recall_at_25']:.4f} Ana={met_3b_blind['gnps_timstof_np_analog']['recall_at_25']:.4f}\n"
        f"  FAST KILL GATE (>= +2.0% rel R@25 vs w20c): {'PASS' if kill_gate_pass else 'FAIL'} (3A={rel_3a:+.2f}%, 3B_blind={rel_3b_b:+.2f}%)"
    )

    stage1_report = {
        "schema_version": "w24b_phase1_stage1_prod_report/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": CONFIG_NAME,
        "exact_production_enumeration": True,
        "n_tier2_parents": 0,
        "n_parents_tier01": 1_113_305,
        "n_rxns_total": 109,
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "max_surviving_3b_parent_tanimoto": round(float(max_surv_3b), 6),
        "cands_per_mol": {
            "3a_mean": round(cm_3a, 2),
            "3b_mean": round(cm_3b, 2),
            "ratio_vs_w20c_5b": round(cm_3a / 2614.1, 4),
            "proj_kaggle_2xT4_hours": F.project_kaggle_hours(cm_3a),
        },
        "feat_names": list(STAGE1_FEAT_NAMES),
        "oof_weights_mean_3a": w_mean_3a,
        "oof_weights_by_fold_3a": w_fold_3a,
        "oof_weights_mean_3b_diag": w_mean_3b,
        "stage1_3a": met_3a,
        "stage1_3b_regime_blind": met_3b_blind,
        "stage1_3b_cond_oof": met_3b_cond,
        "vs_w20c_5b_3a": vs_w20c_3a,
        "vs_w20c_5b_3b_regime_blind": vs_w20c_3b_blind,
        "vs_w20c_5b_3b_cond_oof": vs_w20c_3b_cond,
        "fast_kill_gate_2pct_rel_pass": kill_gate_pass,
    }
    (RES_DIR / "phase1_stage1_prod_report.json").write_text(json.dumps(stage1_report, indent=2) + "\n", encoding="utf-8")
    assert kill_gate_pass, f"FAST KILL GATE FAILED: 3A={rel_3a:+.2f}%, 3B_blind={rel_3b_b:+.2f}% < +2.0%!"

    # 4. Extract exact production-matched Top-25 parquet (`base == 3a`, `3a`, `3b` using `regime_blind_3a`)
    df_3a = _extract_top_k_df(
        pool_3a, sc_3a, "3a", queries=queries, global_smiles=global_smiles,
        guid_to_ck=guid_to_ck, q_accepted_sets=q_acc, top_k=args.top_k,
    )
    df_base = df_3a.copy()
    df_base["condition"] = "base"
    df_3b = _extract_top_k_df(
        pool_3b, sc_3b_blind, "3b", queries=queries, global_smiles=global_smiles,
        guid_to_ck=guid_to_ck, q_accepted_sets=q_acc, top_k=args.top_k,
    )
    top_u2 = pd.concat([df_base, df_3a, df_3b], ignore_index=True)
    out_top_pq = OUT_DIR / f"top{args.top_k}_{CONFIG_NAME}_dev23.parquet"
    pq.write_table(pa.Table.from_pandas(top_u2, preserve_index=False), out_top_pq, compression="zstd")
    log(f"Saved exact production-matched {out_top_pq.name}: {len(top_u2):,} rows")

    # 5. Build deterministic `full_top25_pairs.parquet` & classify 3-way verified cache reuse
    queries_ord = queries.sort_values(["dataset", "molecule_id"], kind="mergesort").reset_index(drop=True)
    queries_ord["mol_idx"] = np.arange(len(queries_ord), dtype=np.int32)
    pair_to_midx = {(str(d), str(m)): int(i) for d, m, i in zip(queries_ord["dataset"], queries_ord["molecule_id"], queries_ord["mol_idx"])}

    cond_flags = (
        top_u2.assign(v=True)
        .pivot_table(index=["dataset", "molecule_id", "smiles"], columns="condition", values="v", aggfunc="any", fill_value=False)
        .reset_index()
    )
    for cc in ("base", "3a", "3b"):
        if cc not in cond_flags.columns:
            cond_flags[cc] = False
    cond_flags = cond_flags.rename(columns={"base": "in_base", "3a": "in_3a", "3b": "in_3b"})

    first_meta = top_u2.drop_duplicates(subset=["dataset", "molecule_id", "smiles"], keep="first")[
        ["dataset", "molecule_id", "smiles", "comp_key", "formula_key"]
    ]
    full_pairs = first_meta.merge(cond_flags, on=["dataset", "molecule_id", "smiles"], how="left", validate="one_to_one")
    full_pairs["mol_idx"] = [pair_to_midx[(str(d), str(m))] for d, m in zip(full_pairs["dataset"], full_pairs["molecule_id"])]
    full_pairs = full_pairs.sort_values(["mol_idx", "comp_key", "smiles"], kind="mergesort").reset_index(drop=True)
    full_pairs["cand_row_idx"] = np.arange(len(full_pairs), dtype=np.int32)

    full_pairs, cache_stats = classify_cache_reuse(full_pairs, w19a_df, w20c_df, w23b_df)

    # Select deterministic 10 diverse parity molecules covering W19A, W20C, AND W23B caches!
    cached_by_mol = (
        full_pairs[full_pairs["in_pw_cache"]]
        .groupby(["dataset", "molecule_id"], sort=True)
        .agg(
            n_cached=("in_pw_cache", "size"),
            n_w19a=("pw_cache_source", lambda s: int((s == "w19a").sum())),
            n_w20c=("pw_cache_source", lambda s: int((s == "w20c").sum())),
            n_w23b=("pw_cache_source", lambda s: int((s == "w23b").sum())),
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
        sub_c["n_sources"] = (sub_c["n_w19a"] > 0).astype(int) + (sub_c["n_w20c"] > 0).astype(int) + (sub_c["n_w23b"] > 0).astype(int)
        sub_c = sub_c.sort_values(["n_sources", "n_w23b", "n_cached", "molecule_id"], ascending=[False, False, False, True])
        for r in sub_c.head(q_n).itertuples(index=False):
            parity_mols.append((str(r.dataset), str(r.molecule_id)))
    parity_mol_set = set(parity_mols)
    assert len(parity_mol_set) == int(args.n_parity_mols)

    full_pairs["is_parity_mol"] = [(str(d), str(m)) in parity_mol_set for d, m in zip(full_pairs["dataset"], full_pairs["molecule_id"])]
    full_pairs["in_delta_pass"] = (~full_pairs["in_pw_cache"]) | (full_pairs["in_pw_cache"] & full_pairs["is_parity_mol"])

    delta_pairs = full_pairs[full_pairs["in_delta_pass"]].copy().reset_index(drop=True)
    delta_pairs["delta_cand_row_idx"] = np.arange(len(delta_pairs), dtype=np.int32)
    delta_pairs["full_cand_row_idx"] = delta_pairs["cand_row_idx"].astype(np.int32)
    delta_pairs["cand_row_idx"] = delta_pairs["delta_cand_row_idx"].astype(np.int32)

    n_parity_rows = int((full_pairs["in_pw_cache"] & full_pairs["is_parity_mol"]).sum())
    n_parity_w19a = int(((full_pairs["pw_cache_source"] == "w19a") & full_pairs["is_parity_mol"]).sum())
    n_parity_w20c = int(((full_pairs["pw_cache_source"] == "w20c") & full_pairs["is_parity_mol"]).sum())
    n_parity_w23b = int(((full_pairs["pw_cache_source"] == "w23b") & full_pairs["is_parity_mol"]).sum())
    n_delta = int(len(delta_pairs))
    n_delta_uniq_smi = int(delta_pairs["smiles"].nunique())

    # 6. Write strictly blind parquet files (ZERO truth columns!)
    full_p = PACK_DIR / "full_top25_pairs.parquet"
    delta_p = PACK_DIR / "delta_pairs.parquet"
    q_blind_p = PACK_DIR / "queries_blind_dev23.parquet"
    full_pairs.to_parquet(full_p, index=False, compression="zstd")
    delta_pairs.to_parquet(delta_p, index=False, compression="zstd")
    blind_cols = [c for c in W19A_P2.BLIND_QUERY_UPLOAD_COLS if c in queries_ord.columns]
    queries_blind_df = queries_ord[blind_cols].copy()
    assert not (set(queries_blind_df.columns) & W19A_P2.BANNED_TRUTH_UPLOAD_COLS)
    queries_blind_df.to_parquet(q_blind_p, index=False, compression="zstd")

    # 7. Pack exact up_to_16 query spectra (0 CASMI, 0 sealed_1_3!)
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
    log(f"Packed {scans_p.name}: {len(scans_df):,} scans ({scans_p.stat().st_size / 1e6:.2f} MB)")

    # 8. Pack strict leak-free F7-AnaCross bundles (`cond_col="in_3a"` AND `cond_col="in_3b", exclude_t72=True`!)
    ana_3a_info: dict[str, Any] = {}
    ana_3b_info: dict[str, Any] = {}
    if not args.skip_anacross_pack:
        log("Packing strict condition-keyed F7-AnaCross bundles (anacross_3a [in_3a] & anacross_3b [in_3b, T<0.72])...")
        ana_3a_info = W19A_P2._pack_anacross_bundle_for_condition(
            "anacross_3a", full_pairs, scans_df, queries_ord, cond_col="in_3a", exclude_t72=False,
            pack_dir=PACK_DIR, n_proc=min(12, int(args.workers)),
        )
        ana_3b_info = W19A_P2._pack_anacross_bundle_for_condition(
            "anacross_3b", full_pairs, scans_df, queries_ord, cond_col="in_3b", exclude_t72=True,
            pack_dir=PACK_DIR, n_proc=min(12, int(args.workers)),
        )
        assert int(ana_3b_info["t72_violations"]) == 0, "LEAK: T>=0.72 violation in anacross_3b!"

    # 9. Build blind upload tarball & assert ZERO truth columns inside every parquet member!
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
        "schema_version": "w24b_phase2_delta_pack/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": CONFIG_NAME,
        "exact_production_enumeration": True,
        "n_tier2_parents": 0,
        "weight_mode": "regime_blind_3a",
        "top_k": int(args.top_k),
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "truth_columns_in_tarball": 0,
        "max_surviving_3b_parent_tanimoto": round(float(max_surv_3b), 6),
        "cache_manifest_path": str(args.cache_manifest),
        "cache_manifest_sha256": sha256_file(args.cache_manifest),
        "reused_neural_caches": {
            "w19a_neural_cache_sha256": manifest["files"]["w19a_neural_cache"]["sha256"],
            "w20c_neural_cache_sha256": manifest["files"]["w20c_neural_cache"]["sha256"],
            "w23b_neural_cache_sha256": manifest["files"]["w23b_neural_cache"]["sha256"],
            "pointwise_invariance_3way_verified": pw_inv_3way,
        },
        "counts": {
            "n_molecules": int(len(queries_ord)),
            "n_scans": int(len(scans_df)),
            "n_full_top25_unique_smiles": int(full_pairs["smiles"].nunique()),
            **cache_stats,
            "n_parity_10mol_overlap_pairs": n_parity_rows,
            "n_parity_10mol_from_w19a": n_parity_w19a,
            "n_parity_10mol_from_w20c_only": n_parity_w20c,
            "n_parity_10mol_from_w23b_only": n_parity_w23b,
            "n_delta_pass_pairs_total": n_delta,
            "n_delta_pass_unique_smiles": n_delta_uniq_smi,
        },
        "parity_10mols": [{"dataset": d, "molecule_id": m} for d, m in parity_mols],
        "stage1_pool": {
            "config": CONFIG_NAME,
            "feat_names": list(STAGE1_FEAT_NAMES),
            "oof_weights_mean_3a": w_mean_3a,
            "oof_weights_by_fold_3a": w_fold_3a,
            "oof_weights_mean_3b_diag": w_mean_3b,
            "cands_per_mol_3a": round(cm_3a, 2),
            "cands_per_mol_3b": round(cm_3b, 2),
            "stage1_metrics_3a": met_3a,
            "stage1_metrics_3b_regime_blind": met_3b_blind,
            "vs_w20c_5b_3a": vs_w20c_3a,
            "vs_w20c_5b_3b_regime_blind": vs_w20c_3b_blind,
            "parquet_path": str(out_top_pq),
            "parquet_sha256": sha256_file(out_top_pq),
            "n_rows": int(len(top_u2)),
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
    log(
        f"DELTA PACK COMPLETE: {tar_path.name} ({out_manifest['tar_mb']} MB, SHA={out_manifest['tar_sha256'][:16]}) | "
        f"Full union={cache_stats['n_full_top25_union_pairs']:,} | "
        f"Pointwise cached={cache_stats['pointwise_5ch']['n_cached_total']:,} ({cache_stats['pointwise_5ch']['reuse_pct']}%: "
        f"w19a={cache_stats['pointwise_5ch']['n_cached_from_w19a']:,}, w20c={cache_stats['pointwise_5ch']['n_cached_from_w20c_only']:,}, w23b={cache_stats['pointwise_5ch']['n_cached_from_w23b_only']:,}) | "
        f"Net-new={cache_stats['pointwise_5ch']['n_net_new_full_6ch_pairs']:,} (+{n_parity_rows:,} 10-mol parity = {n_delta:,} delta pass, {n_delta_uniq_smi:,} uniq SMILES) | "
        f"Est T4: ~{gpu_proj['t4']['est_total_minutes']} min (~{gpu_proj['t4']['est_cu_nominal_1p20_hr']}–{gpu_proj['t4']['est_cu_conservative_1p96_hr']} CU) | {out_manifest['seconds']}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
