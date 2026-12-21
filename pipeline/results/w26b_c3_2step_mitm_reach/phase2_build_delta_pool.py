#!/usr/bin/env python3
"""Wave 26B Phase 1 — Step 2 (0.0 CU Local): Exact Literal Production `MITM v2` Tier-0/1
Enumeration (`109` U2 NP Rxns calibrated ±5ppm + Mechanism 2 LibAll + Mechanism 1 Neural Tier-0/1
2-Step MITM on `1,113,305` Clean Parents ONLY, ZERO Tier-2), Strict 5-Fold OOF Stage-1 + 2-Step
Quota Ranking (`K25_Q4`, `K25_Q5`, `K30_Q5`), and Blind Colab T4 Delta Pack (`phase2_delta_data.tar.gz`).

Production Parity & Zero-Leakage Guarantees:
  - Enumerates ALL `1,175` `boardsim_ac dev_2_3` queries directly from `prod_assets_v2_mitm/`
    by calling LITERAL `MV._enumerate_v2_mitm_screen_one_mol`, LITERAL `MV._select_mitm_v2_tasks_for_mol`,
    LITERAL `MV._enumerate_mitm_v2_for_mol`, LITERAL `MV._merge_v2_mitm_chunk_candidates`, and
    LITERAL `MV._select_quota_topk_indices` independently for `3a` (LAO) and `3b` (`T < 0.72`).
  - Condition-isolated Mechanism-1 parent neural z-scoring (`3b` z-scores strictly within `T < 0.72`
    parents — ZERO `T >= 0.72` parents ever enter `3b`'s mean/std!).
  - Fail-closed SHA-256 + byte-size verification against `phase2_cache_manifest.json` for ALL reused
    caches/assets, with 6-pair `0.000e+00` pointwise invariance asserted across all 4 verified T4
    neural caches (`W19A`, `W20C`, `W23B`, `W24B`).
  - Packs exact slate-matched `F7-AnaCross` bundles for BOTH exact `K=25` (`K25_Q5`: `anacross_k25_3a` /
    `anacross_k25_3b`) AND `K=30` (`K30_Q5`: `anacross_3a` / `anacross_3b`, strict superset of `K25_Q4`
    and `K25_Q5`), with `exclude_t72=True` and `t72_violations == 0` asserted on BOTH `3b` bundles!
  - `0` CASMI reads, `0` `sealed_1_3` reads, `0` `final_slice_t1` overlap, `0` Tier-2 parents,
    `0` truth columns in `phase2_delta_data.tar.gz`, `allow_pickle=False` everywhere.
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
from rdkit import DataStructs, RDLogger  # noqa: E402

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.isomer_rank import mass_vnp as MV  # noqa: E402
from pipeline.isomer_rank import scorers as rank_scorers  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.w19a_mass_vnp import phase2_colab_score_top50 as W19A_P2  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import common_s1 as C  # noqa: E402
from pipeline.results.w23b_mass_vnp_v3_reach import u1_u2_stage1_fusion as F  # noqa: E402

OUT_DIR = OUT / "w26b_c3_2step_mitm_reach"
PROD_MITM_DIR = OUT_DIR / "prod_assets_v2_mitm"
PACK_DIR = OUT_DIR / "phase2_pack"
RES_DIR = Path(__file__).resolve().parent
DEFAULT_CACHE_MANIFEST = RES_DIR / "phase2_cache_manifest.json"
CONFIG_NAME = "MITM_v2_M100_K200_LibAll_PPM5corr"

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

# Clean 16-feature unified Stage-1 vector (ALL strictly >= 0 positive evidence, 0 Tier-2!)
UNIFIED_FEAT_NAMES: tuple[str, ...] = (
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
    "mass_gauss",
    "is_mitm_lib",
)
UNIFIED_INIT_W: tuple[float, ...] = (
    1.0, 0.28, 1.10, 0.28, 0.65, 0.78, 0.0, 0.25, 0.30,
    0.30, 0.05, 0.10, 0.35, 0.05, 0.90, 0.05,
)

# Clean 8-feature dedicated 2-step MITM sub-ranker vector (ALL strictly >= 0!)
SUB2STEP_FEAT_NAMES: tuple[str, ...] = (
    "z_ens4_2s",
    "z_h1_2s",
    "ps_2step",
    "lo_2step",
    "log1p_n2step",
    "mass_gauss",
    "is_mitm_lib",
    "is_mitm_iso",
)
SUB2STEP_INIT_W: tuple[float, ...] = (1.0, 0.45, 1.10, 0.35, 1.10, 1.50, 0.20, 0.05)

# Fork-only worker globals (populated BEFORE fork; zero torch/CUDA touched before fork!)
_G_ASSETS: dict[str, Any] = {}
_G_Q_MQ: np.ndarray | None = None
_G_Q_SMI: list[str] = []
_G_Q_EXCL3A: list[frozenset[str]] = []
_G_Q_CONS: dict[str, np.ndarray] = {}
_G_E1_3A: dict[int, dict[str, dict[str, Any]]] = {}
_G_E1_3B: dict[int, dict[str, dict[str, Any]]] = {}
_G_PAR_NEU_3A: list[dict[int, float]] = []
_G_PAR_NEU_3B: list[dict[int, float]] = []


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
    if data.get("schema_version") != "w26b_phase2_cache_manifest/v1" or "files" not in data:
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
# Strict 4-Way (6-Pair) Pointwise Cache Invariance & `(ds, mid, smi, cls)` AnaCross Keying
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


def classify_cache_reuse_4way(
    full_pairs: pd.DataFrame,
    w19a_df: pd.DataFrame,
    w20c_df: pd.DataFrame,
    w23b_df: pd.DataFrame,
    w24b_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Strict 4-way separation between 5-channel pointwise cache reuse (`w19a -> w20c -> w23b -> w24b`)
    and strict `(dataset, molecule_id, smiles, cls)` `F7-AnaCross` tracking (ZERO 3A->3B copy!)."""
    pw_w19a = _valid_pointwise_keys(w19a_df)
    pw_w20c = _valid_pointwise_keys(w20c_df)
    pw_w23b = _valid_pointwise_keys(w23b_df)
    pw_w24b = _valid_pointwise_keys(w24b_df)

    ana3a_cached = (
        _strict_anacross_keys(w19a_df, "3a")
        | _strict_anacross_keys(w20c_df, "3a")
        | _strict_anacross_keys(w23b_df, "3a")
        | _strict_anacross_keys(w24b_df, "3a")
    )
    ana3b_cached = (
        _strict_anacross_keys(w19a_df, "3b")
        | _strict_anacross_keys(w20c_df, "3b")
        | _strict_anacross_keys(w23b_df, "3b")
        | _strict_anacross_keys(w24b_df, "3b")
    )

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
        elif k3 in pw_w24b:
            pw_src.append("w24b")
        else:
            pw_src.append("none")
        has_a3a.append(bool(i3a and ((d, m, s, "3a") in ana3a_cached)))
        has_a3b.append(bool(i3b and ((d, m, s, "3b") in ana3b_cached)))

    out["pw_cache_source"] = pw_src
    out["in_pw_cache"] = out["pw_cache_source"] != "none"
    out["has_cached_anacross_3a"] = has_a3a
    out["has_cached_anacross_3b"] = has_a3b
    out["needs_anacross_3a_gpu"] = out["in_3a"].astype(bool)
    out["needs_anacross_3b_gpu"] = out["in_3b"].astype(bool)

    n_full = int(len(out))
    n_pw_19 = int((out["pw_cache_source"] == "w19a").sum())
    n_pw_20 = int((out["pw_cache_source"] == "w20c").sum())
    n_pw_23 = int((out["pw_cache_source"] == "w23b").sum())
    n_pw_24 = int((out["pw_cache_source"] == "w24b").sum())
    n_pw_cached = n_pw_19 + n_pw_20 + n_pw_23 + n_pw_24
    n_pw_new = int((~out["in_pw_cache"]).sum())

    n_3a_copied_into_3b = int(
        sum(
            1
            for has3b, d, m, s in zip(has_a3b, ds_l, mid_l, smi_l)
            if has3b and ((d, m, s, "3b") not in ana3b_cached)
        )
    )
    assert n_3a_copied_into_3b == 0, f"LEAK: {n_3a_copied_into_3b} 3A rows leaked into 3B cache hits!"

    stats = {
        "n_full_union_pairs": n_full,
        "n_in_k30_3a_pairs": int(out["in_3a"].sum()),
        "n_in_k30_3b_pairs": int(out["in_3b"].sum()),
        "n_in_k25q4_3a_pairs": int(out["in_k25_q4_3a"].sum()),
        "n_in_k25q4_3b_pairs": int(out["in_k25_q4_3b"].sum()),
        "pointwise_5ch": {
            "n_cached_from_w19a": n_pw_19,
            "n_cached_from_w20c_only": n_pw_20,
            "n_cached_from_w23b_only": n_pw_23,
            "n_cached_from_w24b_only": n_pw_24,
            "n_cached_total": n_pw_cached,
            "n_net_new_full_6ch_pairs": n_pw_new,
            "reuse_pct": round(100.0 * n_pw_cached / max(1, n_full), 2),
        },
        "anacross_strict_keyed": {
            "k25_q4_gpu_mode": "fresh_full_slate_k25_q4_3a_and_3b_exclude_t72",
            "k30_q5_gpu_mode": "fresh_full_slate_k30_q5_3a_and_3b_exclude_t72",
            "n_3a_copied_into_3b": n_3a_copied_into_3b,
            "zero_3a_into_3b_copy": True,
        },
    }
    return out, stats


def project_colab_gpu_cost(
    n_delta_pw_pairs: int,
    n_k25_3a: int,
    n_k25_3b: int,
    n_k30_3a: int,
    n_k30_3b: int,
) -> dict[str, Any]:
    """Calibrated directly to measured W20C & W24B Colab T4 delta runs."""
    est_s15_t4_s = round(1805.0 * (float(n_delta_pw_pairs) / 10815.0), 1)
    est_a_k25_s = round(210.7 * (float(n_k25_3a) / 32428.0) + 192.7 * (float(n_k25_3b) / 30280.0), 1)
    est_a_k30_s = round(210.7 * (float(n_k30_3a) / 32428.0) + 192.7 * (float(n_k30_3b) / 30280.0), 1)
    est_ana_t4_s = round(est_a_k25_s + est_a_k30_s, 1)
    est_overhead_s = 480.0
    est_t4_wall_s = round(est_s15_t4_s + est_ana_t4_s + est_overhead_s, 1)
    est_t4_hrs = est_t4_wall_s / 3600.0
    est_l4_compute_s = round((est_s15_t4_s + est_ana_t4_s) / 2.1, 1)
    est_l4_wall_s = round(est_l4_compute_s + est_overhead_s, 1)
    est_l4_hrs = est_l4_wall_s / 3600.0
    return {
        "calibration_source": "w20c/w24b measured T4 runs (10,815 pw=1805s, 32,428 ana3a=210.7s, 30,280 ana3b=192.7s, overhead=480s)",
        "t4": {
            "est_stages_1_to_5_seconds": est_s15_t4_s,
            "est_stage_6_anacross_k25_seconds": est_a_k25_s,
            "est_stage_6_anacross_k30_seconds": est_a_k30_s,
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
# Exact Literal Production `MV` MITM v2 Enumeration (Clean Tier-0/1 ONLY, 0 Tier-2!)
# ---------------------------------------------------------------------------

def get_q_entries(qi: int, q_cons: Mapping[str, np.ndarray]) -> list[tuple[int, float, np.ndarray, np.ndarray]]:
    qa, qb = int(q_cons["off"][qi]), int(q_cons["off"][qi + 1])
    out: list[tuple[int, float, np.ndarray, np.ndarray]] = []
    for qe in range(qa, qb):
        p0, p1 = int(q_cons["poff"][qe]), int(q_cons["poff"][qe + 1])
        out.append((int(q_cons["add"][qe]), float(q_cons["prec"][qe]), q_cons["pmz"][p0:p1], q_cons["pit"][p0:p1]))
    return out


def load_e1_maps(manifest: Mapping[str, Any]) -> dict[str, dict[int, dict[str, dict[str, Any]]]]:
    p1 = _load_verified_pool(manifest, "exp1_scored_pool", "exp1_unique_smiles")
    smis1 = p1["unique_smiles"]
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
    return e1_maps


def make_condition_parent_filters(
    q_smi: str,
    excl_3a: frozenset[str],
    assets: Mapping[str, Any],
) -> tuple[Any, Any, list[float]]:
    """Create leak-free `filter_3a(pi)` and `filter_3b(pi)` sharing per-query Tanimoto cache."""
    p_ck = assets["p_ck"]
    p_ik = assets["p_ik"]
    p_smi = assets["p_smi"]
    q_fp = BAD.morgan2048_fp(q_smi)
    sim_cache: dict[int, bool] = {}
    max_surv_3b = [0.0]

    def filter_3a(pi: int) -> bool:
        return (p_ck[pi] not in excl_3a) and (p_ik[pi] not in excl_3a)

    def filter_3b(pi: int) -> bool:
        v = sim_cache.get(pi)
        if v is not None:
            return v
        if not filter_3a(pi) or q_fp is None:
            sim_cache[pi] = False
            return False
        pfp = BAD.morgan2048_fp(p_smi[pi])
        if pfp is None:
            sim_cache[pi] = False
            return False
        sim_t = float(DataStructs.TanimotoSimilarity(q_fp, pfp))
        ok = sim_t < C.TAU_CLUSTER
        if ok and sim_t > max_surv_3b[0]:
            max_surv_3b[0] = sim_t
        sim_cache[pi] = ok
        return ok

    return filter_3a, filter_3b, max_surv_3b


def _phase_a_screen_one_query(qi: int) -> dict[str, Any]:
    """Call LITERAL `MV._enumerate_v2_mitm_screen_one_mol` for `3a` and `3b` independently."""
    assets = _G_ASSETS
    mq = float(_G_Q_MQ[qi])
    q_smi = _G_Q_SMI[qi]
    excl_3a = _G_Q_EXCL3A[qi]
    q_entries = get_q_entries(qi, _G_Q_CONS)
    f3a, f3b, max_s3b = make_condition_parent_filters(q_smi, excl_3a, assets)

    e2_3a, lib_3a, neu_3a = MV._enumerate_v2_mitm_screen_one_mol(
        qi, mq, q_entries, True, excl_3a, assets, parent_filter_fn=f3a
    )
    e2_3b, lib_3b, neu_3b = MV._enumerate_v2_mitm_screen_one_mol(
        qi, mq, q_entries, True, excl_3a, assets, parent_filter_fn=f3b
    )
    return {
        "qi": qi,
        "e2_3a": e2_3a,
        "lib_3a": lib_3a,
        "neu_3a": neu_3a,
        "e2_3b": e2_3b,
        "lib_3b": lib_3b,
        "neu_3b": neu_3b,
        "max_surv_3b": float(max_s3b[0]),
    }


def _pack_merged_rows_compact(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    smis = [str(r["smiles"]) for r in rows]
    fk = np.fromiter((int(r["formula_key"]) for r in rows), dtype=np.uint64, count=n)
    ppm = np.fromiter((float(r["mass_err_ppm"]) for r in rows), dtype=np.float32, count=n)
    ppm_c = np.fromiter((float(r["mass_err_ppm_corr"]) for r in rows), dtype=np.float32, count=n)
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
    mlib = np.fromiter((bool(r["is_mitm_lib"]) for r in rows), dtype=np.bool_, count=n)
    miso = np.fromiter((bool(r["is_mitm_iso"]) for r in rows), dtype=np.bool_, count=n)
    return {
        "smiles": smis, "fk": fk, "ppm": ppm, "ppm_c": ppm_c,
        "nt0": nt0, "nt1": nt1, "ne1": ne1, "ne3": ne3,
        "ps": ps, "lo": lo, "bmc": bmc, "ps3": ps3, "lo3": lo3,
        "vng67": vng67, "mlib": mlib, "miso": miso,
    }


def _phase_c_mitm_and_merge_one_query(task: tuple[Any, ...]) -> tuple[int, dict[str, Any], dict[str, Any]]:
    """Call LITERAL `MV._select_mitm_v2_tasks_for_mol` + `MV._enumerate_mitm_v2_for_mol` +
    `MV._merge_v2_mitm_chunk_candidates` for both `3a` and `3b`."""
    qi, e2_3a, lib_3a, neu_3a, e2_3b, lib_3b, neu_3b = task
    assets = _G_ASSETS
    mq = float(_G_Q_MQ[qi])

    tasks_3a = MV._select_mitm_v2_tasks_for_mol(lib_3a, neu_3a, _G_PAR_NEU_3A[qi], assets)
    mitm_3a = MV._enumerate_mitm_v2_for_mol(qi, mq, tasks_3a, assets)
    merged_3a, _, _ = MV._merge_v2_mitm_chunk_candidates([qi], {qi: e2_3a}, {qi: _G_E1_3A.get(qi, {})}, {qi: mitm_3a})

    tasks_3b = MV._select_mitm_v2_tasks_for_mol(lib_3b, neu_3b, _G_PAR_NEU_3B[qi], assets)
    mitm_3b = MV._enumerate_mitm_v2_for_mol(qi, mq, tasks_3b, assets)
    merged_3b, _, _ = MV._merge_v2_mitm_chunk_candidates([qi], {qi: e2_3b}, {qi: _G_E1_3B.get(qi, {})}, {qi: mitm_3b})

    return qi, _pack_merged_rows_compact(merged_3a), _pack_merged_rows_compact(merged_3b)


def compute_condition_parent_neural_scores(
    neu_by_q: list[list[tuple[int, int, float, float]]],
    raw_e4_lut: dict[tuple[int, int], np.ndarray],
    raw_h1_lut: dict[tuple[int, int], float],
    n_q: int,
) -> list[dict[int, float]]:
    """Condition-isolated Mechanism-1 parent neural z-scoring (`z_ens4 + 0.30 * z_h1` strictly within
    that condition's own `neu_in_win` parents — ZERO `T >= 0.72` contamination of `3b` mean/std!)."""
    q_list: list[int] = []
    p_list: list[int] = []
    for qi in range(n_q):
        seen_p: set[int] = set()
        for _cid, pi, _ps, _ap in neu_by_q[qi]:
            pi_i = int(pi)
            if pi_i not in seen_p:
                seen_p.add(pi_i)
                q_list.append(qi)
                p_list.append(pi_i)
    if not q_list:
        return [{} for _ in range(n_q)]

    n = len(q_list)
    q_arr = np.asarray(q_list, dtype=np.int64)
    e4_arr = np.empty((4, n), dtype=np.float64)
    h1_arr = np.empty(n, dtype=np.float64)
    for i, (qi, pi) in enumerate(zip(q_list, p_list)):
        e4_arr[:, i] = raw_e4_lut[(qi, pi)]
        h1_arr[i] = raw_h1_lut[(qi, pi)]

    e4_comb = rank_scorers.combine_checkpoint_cosines([e4_arr[ci] for ci in range(4)], q_arr, mode="zscore_mean")
    z_e4 = C.zscore_per_query(e4_comb, q_arr, n_q)
    z_h1 = C.zscore_per_query(h1_arr, q_arr, n_q)
    par_neu = z_e4 + 0.30 * z_h1

    out: list[dict[int, float]] = [{} for _ in range(n_q)]
    for qi, pi, sc in zip(q_list, p_list, par_neu.tolist()):
        out[qi][pi] = float(sc)
    return out


def _build_or_load_exact_stage1_pool(
    manifest: Mapping[str, Any],
    bundle: Mapping[str, Any],
    *,
    workers: int,
    force_rebuild: bool = False,
) -> tuple[dict[str, Any], list[str], dict[int, str], float]:
    """Run (or load cached) exact literal production `MITM v2` Stage-1 pool across all 1,175 queries."""
    pool_npz_p = OUT_DIR / "prod_mitm_v2_stage1_pool.npz"
    smi_pq_p = OUT_DIR / "prod_mitm_v2_unique_smiles.parquet"
    meta_p = OUT_DIR / "prod_mitm_v2_stage1_meta.json"
    par_sc_p = OUT_DIR / "prod_mitm_v2_parent_scores_dev23.npz"

    prod_cat_sha = manifest["files"]["prod_mitm_catalog"]["sha256"]
    prod_lo_sha = manifest["files"]["prod_mitm_rxn_logodds"]["sha256"]
    prod_par_sha = manifest["files"]["prod_mitm_clean_parents"]["sha256"]

    if (not force_rebuild) and pool_npz_p.is_file() and smi_pq_p.is_file() and meta_p.is_file() and par_sc_p.is_file():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if (
            meta.get("schema_version") == "w26b_prod_mitm_v2_stage1_pool/v1"
            and meta.get("prod_mitm_catalog_sha256") == prod_cat_sha
            and meta.get("prod_mitm_rxn_logodds_sha256") == prod_lo_sha
            and meta.get("prod_mitm_clean_parents_sha256") == prod_par_sha
        ):
            log(f"Loaded cached exact literal production Stage-1 pool from {pool_npz_p.name} (SHA-matched)...")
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

    log(f"Loading self-contained W26B Tier-0/1 production assets from {PROD_MITM_DIR}...")
    assets = MV.load_mass_vnp_assets(PROD_MITM_DIR, log=log)
    assert assets["has_u2_reactions"] is True and len(assets["u2_rxns"]) == 109
    assert assets["has_mitm_v2"] is True and len(assets["mitm_v2_specs"]) == 1592
    assert assets["n_parents"] == 1_113_305 and assets["n_tier2_parents"] == 0

    log("Loading verified E1 (Batch-NB) maps for literal MV merge...")
    e1_maps = load_e1_maps(manifest)

    # Warm up numba before fork!
    C.warmup_numba()
    _ = MV._cons_shifted_modcos_one(
        np.array([100.0, 150.0, 200.0, 250.0], dtype=np.float32),
        np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32),
        np.array([100.0, 150.0, 200.0, 250.0], dtype=np.float32),
        np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32),
        14.01565, MV.MODCOS_TOL_DA, MV.MODCOS_MIN_MATCHED,
    )

    global _G_ASSETS, _G_Q_MQ, _G_Q_SMI, _G_Q_EXCL3A, _G_Q_CONS, _G_E1_3A, _G_E1_3B, _G_PAR_NEU_3A, _G_PAR_NEU_3B
    _G_ASSETS = assets
    _G_Q_MQ = queries["blind_neutral_mass"].to_numpy(dtype=np.float64)
    _G_Q_SMI = queries["primary_smiles"].astype(str).tolist()
    _G_Q_EXCL3A = bundle["q_excl_3a"]
    _G_Q_CONS = bundle["q_cons"]
    _G_E1_3A, _G_E1_3B = e1_maps["3a"], e1_maps["3b"]

    n_w = max(1, min(int(workers), 14))
    log(f"Phase A: Running LITERAL MV._enumerate_v2_mitm_screen_one_mol (3a & 3b) across {n_q} queries with {n_w} workers...")
    tA = time.time()
    ctx = mp.get_context("fork")
    e2_3a_all: list[Any] = [None] * n_q
    lib_3a_all: list[Any] = [None] * n_q
    neu_3a_all: list[Any] = [None] * n_q
    e2_3b_all: list[Any] = [None] * n_q
    lib_3b_all: list[Any] = [None] * n_q
    neu_3b_all: list[Any] = [None] * n_q
    max_surv_3b = 0.0
    done = 0
    with ctx.Pool(n_w) as pool_mp:
        for res in pool_mp.imap_unordered(_phase_a_screen_one_query, range(n_q), chunksize=4):
            qi = int(res["qi"])
            e2_3a_all[qi] = res["e2_3a"]
            lib_3a_all[qi] = res["lib_3a"]
            neu_3a_all[qi] = res["neu_3a"]
            e2_3b_all[qi] = res["e2_3b"]
            lib_3b_all[qi] = res["lib_3b"]
            neu_3b_all[qi] = res["neu_3b"]
            if res["max_surv_3b"] > max_surv_3b:
                max_surv_3b = float(res["max_surv_3b"])
            done += 1
            if done % 250 == 0 or done == n_q:
                log(f"  Phase A {done}/{n_q} ({time.time() - tA:.1f}s, max_surv_3b={max_surv_3b:.6f})")
    assert max_surv_3b < C.TAU_CLUSTER, f"LEAK: max_surv_3b={max_surv_3b} >= {C.TAU_CLUSTER}"

    # Phase B: Score unique `(qi, pi)` Mechanism-1 parents with `ens4 + W13-C1 H1` and z-score SEPARATELY per condition!
    tB = time.time()
    qp_keys_list: list[int] = []
    for qi in range(n_q):
        seen_p: set[int] = set()
        for lst in (neu_3a_all[qi], neu_3b_all[qi]):
            for _cid, pi, _ps, _ap in lst:
                pi_i = int(pi)
                if pi_i not in seen_p:
                    seen_p.add(pi_i)
                    qp_keys_list.append(qi * 10_000_000 + pi_i)
    qp_keys = np.unique(np.asarray(qp_keys_list, dtype=np.int64))
    qp_q = (qp_keys // 10_000_000).astype(np.int64)
    qp_p = (qp_keys % 10_000_000).astype(np.int64)
    uniq_p, inv_p = np.unique(qp_p, return_inverse=True)
    p_smi_all = assets["p_smi"]
    uniq_p_smis = [p_smi_all[int(pi)] for pi in uniq_p.tolist()]

    log(f"Phase B: Scoring {len(qp_keys):,} unique (q, parent) Mechanism-1 pairs ({len(uniq_p_smis):,} unique parents)...")
    par_e4, par_h1, _ = C.score_candidates_ens4_h1(
        uniq_p_smis, qp_q, inv_p.astype(np.int32), bundle["ens4"], bundle["q_h1_logits"],
        torch_threads=min(14, n_w),
    )
    raw_e4_lut = {(int(q), int(p)): par_e4[:, i].astype(np.float64) for i, (q, p) in enumerate(zip(qp_q.tolist(), qp_p.tolist()))}
    raw_h1_lut = {(int(q), int(p)): float(par_h1[i]) for i, (q, p) in enumerate(zip(qp_q.tolist(), qp_p.tolist()))}

    par_neu_3a = compute_condition_parent_neural_scores(neu_3a_all, raw_e4_lut, raw_h1_lut, n_q)
    par_neu_3b = compute_condition_parent_neural_scores(neu_3b_all, raw_e4_lut, raw_h1_lut, n_q)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        par_sc_p,
        qp_q=qp_q.astype(np.int16),
        qp_p=qp_p.astype(np.int32),
        par_e4=par_e4.astype(np.float32),
        par_h1=par_h1.astype(np.float32),
    )
    del raw_e4_lut, raw_h1_lut
    log(f"Phase B done in {time.time() - tB:.1f}s (condition-isolated 3a & 3b parent z-scoring!)")

    # Phase C: Run LITERAL `MV._select_mitm_v2_tasks_for_mol` + `MV._enumerate_mitm_v2_for_mol` + `MV._merge_v2_mitm_chunk_candidates`!
    tC = time.time()
    _G_PAR_NEU_3A = par_neu_3a
    _G_PAR_NEU_3B = par_neu_3b
    phase_c_tasks = [
        (qi, e2_3a_all[qi], lib_3a_all[qi], neu_3a_all[qi], e2_3b_all[qi], lib_3b_all[qi], neu_3b_all[qi])
        for qi in range(n_q)
    ]
    res_3a_by_q: list[dict[str, Any] | None] = [None] * n_q
    res_3b_by_q: list[dict[str, Any] | None] = [None] * n_q
    log(f"Phase C: Running LITERAL MV 2-step MITM enumeration + merge across {n_q} queries with {n_w} workers...")
    done = 0
    with ctx.Pool(n_w) as pool_mp:
        for qi, d3a, d3b in pool_mp.imap_unordered(_phase_c_mitm_and_merge_one_query, phase_c_tasks, chunksize=4):
            res_3a_by_q[qi] = d3a
            res_3b_by_q[qi] = d3b
            done += 1
            if done % 250 == 0 or done == n_q:
                log(f"  Phase C {done}/{n_q} ({time.time() - tC:.1f}s)")

    # Free worker globals immediately
    _G_ASSETS = {}
    _G_E1_3A = {}; _G_E1_3B = {}
    _G_PAR_NEU_3A = []; _G_PAR_NEU_3B = []
    del e2_3a_all, lib_3a_all, neu_3a_all, e2_3b_all, lib_3b_all, neu_3b_all, phase_c_tasks
    gc.collect()

    # Flatten into compact global SMILES registry
    smi_to_g: dict[str, int] = {}
    global_smiles: list[str] = []

    def _flatten_cond(res_list: list[dict[str, Any] | None]) -> dict[str, np.ndarray]:
        qs, us, fks, ppms, ppmcs = [], [], [], [], []
        nt0s, nt1s, ne1s, ne3s = [], [], [], []
        pss, los, bmcs, ps3s, lo3s, v67s, mlibs, misos = [], [], [], [], [], [], [], []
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
            ppmcs.append(d["ppm_c"])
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
            mlibs.append(d["mlib"])
            misos.append(d["miso"])
        return {
            "q": np.concatenate(qs), "g": np.concatenate(us), "fk": np.concatenate(fks),
            "ppm": np.concatenate(ppms), "ppm_c": np.concatenate(ppmcs),
            "nt0": np.concatenate(nt0s), "nt1": np.concatenate(nt1s),
            "ne1": np.concatenate(ne1s), "ne3": np.concatenate(ne3s),
            "ps": np.concatenate(pss), "lo": np.concatenate(los), "bmc": np.concatenate(bmcs),
            "ps3": np.concatenate(ps3s), "lo3": np.concatenate(lo3s),
            "vng67": np.concatenate(v67s), "mlib": np.concatenate(mlibs), "miso": np.concatenate(misos),
        }

    flat_3a = _flatten_cond(res_3a_by_q)
    flat_3b = _flatten_cond(res_3b_by_q)
    del res_3a_by_q, res_3b_by_q
    gc.collect()
    log(
        f"Exact literal production MITM v2 enumeration complete: "
        f"3A={len(flat_3a['q']):,} rows ({len(flat_3a['q'])/n_q:.1f}/mol), "
        f"3B={len(flat_3b['q']):,} rows ({len(flat_3b['q'])/n_q:.1f}/mol), "
        f"unique SMILES={len(global_smiles):,}"
    )

    # Phase D: Stage-1 (ens4 + W13-C1 H1) lookup across verified caches + exact CPU backfill to 100.00%
    MULT = 100_000_000
    k_3a = flat_3a["q"].astype(np.int64) * MULT + flat_3a["g"].astype(np.int64)
    k_3b = flat_3b["q"].astype(np.int64) * MULT + flat_3b["g"].astype(np.int64)
    all_u_k = np.unique(np.concatenate([k_3a, k_3b]))
    n_uk = len(all_u_k)
    uk_e4 = np.full((4, n_uk), np.nan, dtype=np.float32)
    uk_h1 = np.full(n_uk, np.nan, dtype=np.float32)
    uk_filled = np.zeros(n_uk, dtype=bool)
    guid_to_ck: dict[int, str] = {}

    # 1. Verified Stage-1 (a_*/b_* format) caches: w24b_stage1, arm_ppm, arm_mitm_v2
    for npz_k, smi_k in (
        ("w24b_stage1_pool", "w24b_stage1_smiles"),
        ("w26b_arm_ppm_pool", "w26b_arm_ppm_smiles"),
        ("w26b_arm_mitm_v2_pool", "w26b_arm_mitm_v2_smiles"),
    ):
        pl = _load_verified_pool(manifest, npz_k, smi_k)
        smis_p = pl["unique_smiles"]
        cks_p = pl["unique_cks"]
        loc_to_g = np.full(len(smis_p), -1, dtype=np.int32)
        for i, s in enumerate(smis_p):
            g = smi_to_g.get(s)
            if g is not None:
                loc_to_g[i] = g
                if cks_p is not None and cks_p[i] and g not in guid_to_ck:
                    guid_to_ck[g] = str(cks_p[i])
        n_added = 0
        for pfx in ("a", "b"):
            rq = pl[f"{pfx}_q"].astype(np.int64)
            rg = loc_to_g[pl[f"{pfx}_g"]]
            valid = rg >= 0
            if not valid.any():
                continue
            r_idx = np.flatnonzero(valid)
            rk = rq[r_idx] * MULT + rg[r_idx].astype(np.int64)
            pos = np.searchsorted(all_u_k, rk)
            in_b = pos < n_uk
            pos_ok = pos[in_b]
            r_idx_ok = r_idx[in_b]
            matched = all_u_k[pos_ok] == rk[in_b]
            pos_m = pos_ok[matched]
            r_idx_m = r_idx_ok[matched]
            need_m = ~uk_filled[pos_m]
            pos_f = pos_m[need_m]
            r_idx_f = r_idx_m[need_m]
            if len(pos_f) > 0:
                uk_e4[:, pos_f] = pl[f"{pfx}_e4"][:, r_idx_f].astype(np.float32, copy=False)
                uk_h1[pos_f] = pl[f"{pfx}_h1"][r_idx_f].astype(np.float32, copy=False)
                uk_filled[pos_f] = True
                n_added += len(pos_f)
        log(f"  Stage-1 cache lookup `{npz_k}`: filled {n_added:,} pairs (cumulative {int(uk_filled.sum()):,}/{n_uk:,})")
        del pl

    # 2. Exact CPU backfill for any uncached `(q, g)` pairs (100.00% coverage!)
    miss_idx = np.flatnonzero(~uk_filled)
    if len(miss_idx) > 0:
        miss_k = all_u_k[miss_idx]
        miss_q = (miss_k // MULT).astype(np.int64)
        miss_g = (miss_k % MULT).astype(np.int64)
        uniq_mg, inv_mg = np.unique(miss_g, return_inverse=True)
        miss_smis = [global_smiles[int(g)] for g in uniq_mg.tolist()]
        log(f"Scoring {len(miss_idx):,} uncached production (q, smi) pairs ({len(miss_smis):,} unique SMILES) on CPU...")
        bf_e4, bf_h1, bf_meta = C.score_candidates_ens4_h1(
            miss_smis, miss_q, inv_mg.astype(np.int32), bundle["ens4"], bundle["q_h1_logits"],
            torch_threads=min(14, n_w),
        )
        uk_e4[:, miss_idx] = bf_e4
        uk_h1[miss_idx] = bf_h1
        uk_filled[miss_idx] = True
        log(f"  Backfill complete in {bf_meta['score_wall_s']}s (100.00% coverage achieved!)")
    assert bool(uk_filled.all()), "Uncovered rows remained after CPU backfill!"

    missing_ck_g = [g for g in range(len(global_smiles)) if g not in guid_to_ck]
    if missing_ck_g:
        log(f"Computing exact competition_keys for {len(missing_ck_g):,} remaining unique SMILES...")
        C.compute_comp_keys_for_uids(missing_ck_g, global_smiles, guid_to_ck, n_threads=min(14, n_w))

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

    np.savez(pool_npz_p, **pool_out)
    ck_col = [guid_to_ck.get(i) for i in range(len(global_smiles))]
    pq.write_table(pa.table({"smiles": global_smiles, "comp_key": ck_col}), smi_pq_p, compression="zstd")
    meta_out = {
        "schema_version": "w26b_prod_mitm_v2_stage1_pool/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "prod_mitm_catalog_sha256": prod_cat_sha,
        "prod_mitm_rxn_logodds_sha256": prod_lo_sha,
        "prod_mitm_clean_parents_sha256": prod_par_sha,
        "max_surviving_3b_parent_tanimoto": round(float(max_surv_3b), 6),
        "n_rows_3a": int(len(pool_out["a_q"])),
        "n_rows_3b": int(len(pool_out["b_q"])),
        "n_unique_smiles": int(len(global_smiles)),
        "n_backfilled_ens4_h1_pairs": int(len(miss_idx)),
        "seconds": round(time.time() - t0, 1),
    }
    meta_p.write_text(json.dumps(meta_out, indent=2) + "\n", encoding="utf-8")
    log(f"Saved exact literal production Stage-1 pool to {pool_npz_p} in {meta_out['seconds']}s")
    return pool_out, global_smiles, guid_to_ck, float(max_surv_3b)


def build_stage1_matrices(pool: Mapping[str, np.ndarray], prefix: str, n_q: int) -> dict[str, Any]:
    """Build exact 16-feature unified matrix AND 8-feature dedicated 2-step sub-ranker matrix."""
    u_q = pool[f"{prefix}_q"].astype(np.int64)
    u_g = pool[f"{prefix}_g"].astype(np.int64)
    u_fk = pool[f"{prefix}_fk"].astype(np.uint64)
    u_ppm = pool[f"{prefix}_ppm"].astype(np.float64)
    u_ppm_c = pool[f"{prefix}_ppm_c"].astype(np.float64)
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
    mlib = pool[f"{prefix}_mlib"].astype(np.float64)
    miso = pool[f"{prefix}_miso"].astype(np.float64)

    ens4_m = rank_scorers.combine_checkpoint_cosines(
        [u_e4[ci].astype(np.float64) for ci in range(4)], u_q, mode="zscore_mean"
    )
    z_e4 = C.zscore_per_query(ens4_m, u_q, n_q)
    z_h1 = C.zscore_per_query(u_h1, u_q, n_q)

    best_lo_1step = np.where(lo_raw > -9.0, lo_raw, 0.0)
    lo_2step = np.where(lo3_raw > -9.0, np.clip(lo3_raw, -4.0, 6.0), 0.0)
    any_t0 = (nt0 > 0.0).astype(np.float64)
    any_1step = ((nt0 + nt1 + ne1) > 0.0).astype(np.float64)
    mass_gauss = np.exp(-0.5 * (np.abs(u_ppm_c) / 3.5) ** 2)

    X_uni = np.column_stack([
        z_e4, z_h1, ps, best_lo_1step, np.log1p(nt0),
        np.log1p(nt1), any_t0, bmc, np.log1p(ne1),
        ps3, lo_2step, np.log1p(ne3), any_1step, vng67,
        mass_gauss, mlib,
    ])

    # Dedicated 2-step MITM sub-pool (`n_par_e3 > 0`, z-scored strictly within 2-step candidates per query!)
    m2_idx = np.flatnonzero(ne3 > 0.0)
    m2_q = u_q[m2_idx]
    m2_ans = u_ans[m2_idx]
    m2_e4_comb = rank_scorers.combine_checkpoint_cosines(
        [u_e4[ci, m2_idx].astype(np.float64) for ci in range(4)], m2_q, mode="zscore_mean"
    )
    m2_z_e4 = C.zscore_per_query(m2_e4_comb, m2_q, n_q)
    m2_z_h1 = C.zscore_per_query(u_h1[m2_idx], m2_q, n_q)
    X_2s = np.column_stack([
        m2_z_e4, m2_z_h1, ps3[m2_idx], lo_2step[m2_idx],
        np.log1p(ne3[m2_idx]), mass_gauss[m2_idx], mlib[m2_idx], miso[m2_idx],
    ])

    return {
        "X_uni": X_uni,
        "X_2s": X_2s,
        "m2_idx": m2_idx,
        "m2_q": m2_q,
        "m2_ans": m2_ans,
        "u_q": u_q,
        "u_g": u_g,
        "u_fk": u_fk,
        "u_ppm": u_ppm,
        "u_ppm_c": u_ppm_c,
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
        "mass_gauss": mass_gauss,
        "is_mitm_lib": mlib,
        "is_mitm_iso": miso,
        "cnt_per_q": np.bincount(u_q, minlength=n_q),
        "cnt_2s_per_q": np.bincount(m2_q, minlength=n_q),
    }


def extract_quota_topk_df_and_metrics(
    pool_m: Mapping[str, Any],
    u_scores: np.ndarray,
    s2_scores: np.ndarray,
    cond: str,
    *,
    queries: pd.DataFrame,
    global_smiles: list[str],
    guid_to_ck: Mapping[int, str],
    q_accepted_sets: list[frozenset[str]],
    cohort_masks: Mapping[str, np.ndarray],
    k_total: int,
    k_2step_reserve: int,
) -> tuple[pd.DataFrame, dict[str, Any], np.ndarray, np.ndarray]:
    """Extract exact tautomer-deduplicated Top-K table via LITERAL `MV._select_quota_topk_indices`."""
    n_q = len(queries)
    u_q = pool_m["u_q"]
    u_g = pool_m["u_g"]
    u_ans = pool_m["u_ans"]
    m2_idx = pool_m["m2_idx"]
    m2_q = pool_m["m2_q"]
    ds_list = queries["dataset"].astype(str).tolist()
    mid_list = queries["molecule_id"].astype(str).tolist()
    st_list = queries["stratum_source"].astype(str).tolist()
    fold_list = queries["fold"].astype(str).tolist()

    # Map row_idx -> 2-step score for recording on every row
    s2_by_row = np.full(len(u_q), np.nan, dtype=np.float64)
    s2_by_row[m2_idx] = s2_scores

    # Deterministic per-query sorted order (tie-break by global smiles id `u_g`!)
    ord_u = np.lexsort((u_g, -np.nan_to_num(u_scores, nan=-1e30), u_q))
    qu = u_q[ord_u]
    cuts_u = np.flatnonzero(np.r_[True, qu[1:] != qu[:-1], True]) if len(qu) else np.zeros(1, np.int64)
    u_by_q: dict[int, np.ndarray] = {int(qu[ca]): ord_u[ca:cb] for ca, cb in zip(cuts_u[:-1], cuts_u[1:])}

    ord_m = np.lexsort((u_g[m2_idx], -np.nan_to_num(s2_scores, nan=-1e30), m2_q))
    qm = m2_q[ord_m]
    cuts_m = np.flatnonzero(np.r_[True, qm[1:] != qm[:-1], True]) if len(qm) else np.zeros(1, np.int64)
    m_by_q: dict[int, np.ndarray] = {int(qm[ca]): m2_idx[ord_m[ca:cb]] for ca, cb in zip(cuts_m[:-1], cuts_m[1:])}

    def _row_to_ck(r: int) -> str | None:
        return guid_to_ck.get(int(u_g[r]))

    rows_out: list[dict[str, Any]] = []
    pool_hit = np.zeros(n_q, dtype=bool)
    first_rank = np.zeros(n_q, dtype=np.int32)
    rr_at_k = np.zeros(n_q, dtype=np.float64)

    for qi in range(n_q):
        acc = q_accepted_sets[qi]
        u_rows = u_by_q.get(qi)
        m_rows = m_by_q.get(qi)
        if u_rows is not None and bool(u_ans[u_rows].any()):
            pool_hit[qi] = True

        picked = MV._select_quota_topk_indices(
            u_rows.tolist() if u_rows is not None else (),
            m_rows.tolist() if m_rows is not None else (),
            _row_to_ck,
            k_total=k_total,
            k_2step_reserve=k_2step_reserve,
        )
        for rk_out, (r, ck, slot_src) in enumerate(picked, 1):
            g = int(u_g[r])
            n_t0 = int(pool_m["npar_t0"][r])
            n_t1 = int(pool_m["npar_t1"][r])
            n_e1 = int(pool_m["npar_e1"][r])
            n_e3 = int(pool_m["npar_e3"][r])
            is_ans = bool((ck in acc) or bool(u_ans[r]))
            if is_ans and first_rank[qi] == 0:
                first_rank[qi] = rk_out
                rr_at_k[qi] = 1.0 / float(rk_out)
            rows_out.append({
                "condition": cond,
                "query_idx": qi,
                "dataset": ds_list[qi],
                "molecule_id": mid_list[qi],
                "stratum_source": st_list[qi],
                "fold": fold_list[qi],
                "rank": rk_out,
                "slot_source": slot_src,
                "comp_key": ck,
                "smiles": global_smiles[g],
                "formula_key": int(pool_m["u_fk"][r]),
                "mass_err_ppm": float(pool_m["u_ppm"][r]),
                "mass_err_ppm_corr": float(pool_m["u_ppm_c"][r]),
                "mass_gauss": float(pool_m["mass_gauss"][r]),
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
                "is_mitm_lib": bool(pool_m["is_mitm_lib"][r] > 0.5),
                "is_mitm_iso": bool(pool_m["is_mitm_iso"][r] > 0.5),
                "score_oof5": float(u_scores[r]),
                "score_2step_oof5": float(s2_by_row[r]) if np.isfinite(s2_by_row[r]) else float("nan"),
                "is_answer": is_ans,
            })

    df = pd.DataFrame(rows_out)
    if not df.empty:
        df["formula_key"] = df["formula_key"].astype(np.uint64)
        assert len(df) == len(df.drop_duplicates(["query_idx", "comp_key"])), f"Duplicate comp_key in {cond}!"

    metrics: dict[str, Any] = {}
    for coh, cm in cohort_masks.items():
        n_c = int(cm.sum())
        ph_c = int(pool_hit[cm].sum())
        fr_c = first_rank[cm]
        rk_c = int(((fr_c >= 1) & (fr_c <= k_total)).sum())
        r1_c = int((fr_c == 1).sum())
        r5_c = int(((fr_c >= 1) & (fr_c <= 5)).sum())
        r10_c = int(((fr_c >= 1) & (fr_c <= 10)).sum())
        metrics[coh] = {
            "n": n_c,
            "hits_pool": ph_c,
            "recall_pool": round(ph_c / max(1, n_c), 5),
            "hits_at_k": rk_c,
            "recall_at_k": round(rk_c / max(1, n_c), 5),
            "mrr_at_k": round(float(rr_at_k[cm].mean()), 5),
            "recall_at_1": round(r1_c / max(1, n_c), 5),
            "recall_at_5": round(r5_c / max(1, n_c), 5),
            "recall_at_10": round(r10_c / max(1, n_c), 5),
        }
    return df, metrics, rr_at_k, first_rank


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-parity-mols", type=int, default=10)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--cache-manifest", type=Path, default=DEFAULT_CACHE_MANIFEST)
    ap.add_argument("--force-rebuild-enum", action="store_true", default=False)
    ap.add_argument("--skip-anacross-pack", action="store_true", default=False)
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PACK_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_cache_manifest(args.cache_manifest)

    # 1. Fail-closed SHA-256 verification of ALL reused caches & W26B production assets
    log(f"Verifying fail-closed SHA-256 cache manifest ({args.cache_manifest.name})...")
    for req_k in (
        "prod_mitm_clean_parents", "prod_mitm_lib_consensus", "prod_mitm_rxn_logodds",
        "prod_mitm_cascades_2step", "prod_mitm_catalog",
        "queries_dev23", "query_consensus", "query_ens4_embs", "query_w13c1_h1",
    ):
        verify_manifest_file(manifest, req_k)

    w19a_cache_p = verify_manifest_file(manifest, "w19a_neural_cache")
    w20c_cache_p = verify_manifest_file(manifest, "w20c_neural_cache")
    w23b_cache_p = verify_manifest_file(manifest, "w23b_neural_cache")
    w24b_cache_p = verify_manifest_file(manifest, "w24b_neural_cache")
    w24b_top25_p = verify_manifest_file(manifest, "w24b_top25_u2")
    bs_cache_p = verify_manifest_file(manifest, "boardsim_0501_w22b_cache")
    np_cache_p = verify_manifest_file(manifest, "np_class3_0501_w22b_cache")

    # Snapshot hash-verified files into build/w26b_c3_2step_mitm_reach/ for isolation
    for key_n, src_p, dst_name in (
        ("w19a_neural_cache", w19a_cache_p, "w19a_top50_neural_scores_dev23.parquet"),
        ("w20c_neural_cache", w20c_cache_p, "w20c_top25_neural_scores_dev23.parquet"),
        ("w23b_neural_cache", w23b_cache_p, "w23b_top25_neural_scores_dev23.parquet"),
        ("w24b_neural_cache", w24b_cache_p, "w24b_top25_neural_scores_dev23.parquet"),
        ("boardsim_0501_w22b_cache", bs_cache_p, "boardsim_0501_w22b_cache.json"),
        ("np_class3_0501_w22b_cache", np_cache_p, "np_class3_0501_w22b_cache.json"),
    ):
        dst_p = OUT_DIR / dst_name
        if not dst_p.is_file():
            shutil.copy2(src_p, dst_p)
        verify_manifest_file(manifest, key_n, override_path=dst_p)

    # 6-pair (4-way) 0.000e+00 pointwise invariance verification across W19A, W20C, W23B, W24B!
    cache_cols = ["dataset", "molecule_id", "smiles", "comp_key", "in_3a", "in_3b", "anacross_3a", "anacross_3b"] + list(POINTWISE_COLS)
    w19a_df = pd.read_parquet(w19a_cache_p, columns=cache_cols)
    w20c_df = pd.read_parquet(w20c_cache_p, columns=cache_cols)
    w23b_df = pd.read_parquet(w23b_cache_p, columns=cache_cols)
    w24b_df = pd.read_parquet(w24b_cache_p, columns=cache_cols)
    for df_c in (w19a_df, w20c_df, w23b_df, w24b_df):
        BAD.assert_no_casmi(df_c["dataset"].astype(str).unique().tolist())

    named_caches = [("w19a", w19a_df), ("w20c", w20c_df), ("w23b", w23b_df), ("w24b", w24b_df)]
    pw_inv_6pair = []
    for i in range(len(named_caches)):
        for j in range(i + 1, len(named_caches)):
            na, dfa = named_caches[i]
            nb, dfb = named_caches[j]
            r_inv = verify_pointwise_pair_invariance(dfa, dfb, name_a=na, name_b=nb, tol=0.0)
            pw_inv_6pair.append(r_inv)
            log(
                f"Verified 4-way pointwise invariance `{r_inv['pair']}`: overlap={r_inv['n_overlap_rows']:,}, "
                f"cross={r_inv['n_cross_condition_rows']:,}, max_abs={r_inv['max_abs_diff_all_16_pw']:.3e}, "
                f"nan_mis={r_inv['nan_mismatch_total']}"
            )

    # 2. Load dev_2_3 bundle & run/load exact literal production MITM v2 enumeration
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

    # 3. Build exact Stage-1 unified (16f) + dedicated 2-step sub-ranker (8f) matrices & fit strict 5-fold OOF (`w >= 0`!)
    pool_3a = build_stage1_matrices(pool_raw, "a", n_q)
    pool_3b = build_stage1_matrices(pool_raw, "b", n_q)

    sc_3a, wf_uni_3a, wm_uni_3a = F._fit_5fold_oof_anchored(
        pool_3a["X_uni"], pool_3a["u_ans"], pool_3a["u_q"], fold_arr,
        init_w=UNIFIED_INIT_W, min_bounds=[0.0] * len(UNIFIED_FEAT_NAMES),
    )
    sc_3b_cond, wf_uni_3b, wm_uni_3b = F._fit_5fold_oof_anchored(
        pool_3b["X_uni"], pool_3b["u_ans"], pool_3b["u_q"], fold_arr,
        init_w=UNIFIED_INIT_W, min_bounds=[0.0] * len(UNIFIED_FEAT_NAMES),
    )
    sc_3b_blind = np.zeros(len(pool_3b["u_q"]), dtype=np.float64)
    for f, wlist in wf_uni_3a.items():
        in_te = (fold_arr == f)[pool_3b["u_q"]]
        sc_3b_blind[in_te] = pool_3b["X_uni"][in_te] @ np.asarray(wlist, dtype=np.float64)

    s2_3a, wf_s2_3a, wm_s2_3a = F._fit_5fold_oof_anchored(
        pool_3a["X_2s"], pool_3a["m2_ans"], pool_3a["m2_q"], fold_arr,
        init_w=SUB2STEP_INIT_W, min_bounds=[0.0] * len(SUB2STEP_FEAT_NAMES),
    )
    s2_3b_cond, wf_s2_3b, wm_s2_3b = F._fit_5fold_oof_anchored(
        pool_3b["X_2s"], pool_3b["m2_ans"], pool_3b["m2_q"], fold_arr,
        init_w=SUB2STEP_INIT_W, min_bounds=[0.0] * len(SUB2STEP_FEAT_NAMES),
    )
    s2_3b_blind = np.zeros(len(pool_3b["m2_q"]), dtype=np.float64)
    for f, wlist in wf_s2_3a.items():
        in_te = (fold_arr == f)[pool_3b["m2_q"]]
        s2_3b_blind[in_te] = pool_3b["X_2s"][in_te] @ np.asarray(wlist, dtype=np.float64)

    # Assert ALL weights strictly >= 0!
    for w_arr in list(wf_uni_3a.values()) + list(wf_s2_3a.values()):
        assert all(float(x) >= 0.0 for x in w_arr), f"Negative Stage-1 weight detected: {w_arr}"

    # Load shipped W24B_u2 baseline Top-25 for cluster-paired 95% CIs!
    w24b_t25 = pd.read_parquet(w24b_top25_p)
    w24b_r25_by_c: dict[str, np.ndarray] = {}
    w24b_rr25_by_c: dict[str, np.ndarray] = {}
    for cond in ("3a", "3b"):
        sub = w24b_t25[w24b_t25["condition"] == cond]
        r25_v = np.zeros(n_q, dtype=np.float64)
        rr25_v = np.zeros(n_q, dtype=np.float64)
        for qi_h, grp in sub[sub["is_answer"].astype(bool)].groupby("query_idx"):
            rk = int(grp["rank"].min())
            if 1 <= rk <= 25:
                r25_v[int(qi_h)] = 1.0
                rr25_v[int(qi_h)] = 1.0 / float(rk)
        w24b_r25_by_c[cond] = r25_v
        w24b_rr25_by_c[cond] = rr25_v

    def _paired_vs_w24b(fr_cand: np.ndarray, rr_cand: np.ndarray, cond: str, k_tot: int) -> dict[str, Any]:
        rk_c = ((fr_cand >= 1) & (fr_cand <= k_tot)).astype(np.float64)
        out_c: dict[str, Any] = {}
        for coh in (
            "overall_dev_2_3", "real_np_637", "enveda_natural_products",
            "timsbench_plant_standards", "gnps_timstof_coconut", "gnps_timstof_np_analog",
        ):
            m = cohort_masks[coh]
            d_rk = C.paired_bootstrap_ci(rk_c, w24b_r25_by_c[cond], cluster_ids, m, n_boot=int(args.n_boot))
            d_rr = C.paired_bootstrap_ci(rr_cand, w24b_rr25_by_c[cond], cluster_ids, m, n_boot=int(args.n_boot))
            b_mean = float(w24b_r25_by_c[cond][m].mean())
            c_mean = float(rk_c[m].mean())
            rel_pct = round(100.0 * (c_mean - b_mean) / max(1e-9, b_mean), 2)
            out_c[coh] = {"r_at_k": {**d_rk, "rel_pct": rel_pct}, "mrr_at_k": d_rr}
        return out_c

    # 4. Extract exact tautomer-deduplicated Top-K tables via LITERAL `MV._select_quota_topk_indices`!
    cm_3a = float(pool_3a["cnt_per_q"].mean())
    cm_3b = float(pool_3b["cnt_per_q"].mean())
    cm_2s_3a = float(pool_3a["cnt_2s_per_q"].mean())

    policy_tables: dict[str, pd.DataFrame] = {}
    policy_reports: dict[str, Any] = {}
    for pname, k_tot, k_res in (("K25_Q4", 25, 4), ("K25_Q5", 25, 5), ("K30_Q5", 30, 5)):
        df_3a, m_3a, rr_3a, fr_3a = extract_quota_topk_df_and_metrics(
            pool_3a, sc_3a, s2_3a, "3a", queries=queries, global_smiles=global_smiles,
            guid_to_ck=guid_to_ck, q_accepted_sets=q_acc, cohort_masks=cohort_masks,
            k_total=k_tot, k_2step_reserve=k_res,
        )
        df_base = df_3a.copy()
        df_base["condition"] = "base"
        df_3b, m_3b_b, rr_3b_b, fr_3b_b = extract_quota_topk_df_and_metrics(
            pool_3b, sc_3b_blind, s2_3b_blind, "3b", queries=queries, global_smiles=global_smiles,
            guid_to_ck=guid_to_ck, q_accepted_sets=q_acc, cohort_masks=cohort_masks,
            k_total=k_tot, k_2step_reserve=k_res,
        )
        _, m_3b_c, rr_3b_c, fr_3b_c = extract_quota_topk_df_and_metrics(
            pool_3b, sc_3b_cond, s2_3b_cond, "3b", queries=queries, global_smiles=global_smiles,
            guid_to_ck=guid_to_ck, q_accepted_sets=q_acc, cohort_masks=cohort_masks,
            k_total=k_tot, k_2step_reserve=k_res,
        )
        df_all = pd.concat([df_base, df_3a, df_3b], ignore_index=True)
        pq_path = OUT_DIR / f"top{k_tot}_q{k_res}_{CONFIG_NAME}_dev23.parquet"
        pq.write_table(pa.Table.from_pandas(df_all, preserve_index=False), pq_path, compression="zstd")
        policy_tables[pname] = df_all

        vs24_3a = _paired_vs_w24b(fr_3a, rr_3a, "3a", k_tot)
        vs24_3b_b = _paired_vs_w24b(fr_3b_b, rr_3b_b, "3b", k_tot)
        vs24_3b_c = _paired_vs_w24b(fr_3b_c, rr_3b_c, "3b", k_tot)
        # Kaggle 2xT4 hours: base Stage-1 scaling + Stage-2 delta (`+0.32h` for K=30 vs K=25)
        k_hrs = round(F.project_kaggle_hours(cm_3a) + (0.32 if k_tot == 30 else 0.0), 2)

        policy_reports[pname] = {
            "k_total": k_tot,
            "k_2step_reserve": k_res,
            "proj_kaggle_2xT4_hours": k_hrs,
            "parquet_path": str(pq_path),
            "parquet_sha256": sha256_file(pq_path),
            "n_rows": int(len(df_all)),
            "stage1_3a": m_3a,
            "stage1_3b_regime_blind": m_3b_b,
            "stage1_3b_cond_oof": m_3b_c,
            "vs_w24b_u2_3a": vs24_3a,
            "vs_w24b_u2_3b_regime_blind": vs24_3b_b,
            "vs_w24b_u2_3b_cond_oof": vs24_3b_c,
        }
        log(
            f"[EXACT PROD Stage-1 `{pname}` | cands/mol={cm_3a:.1f} (2s={cm_2s_3a:.1f}) | Kaggle={k_hrs:.2f}h]\n"
            f"  3A         : Pool={m_3a['overall_dev_2_3']['recall_pool']:.5f}({m_3a['overall_dev_2_3']['hits_pool']}) "
            f"R@{k_tot}={m_3a['overall_dev_2_3']['recall_at_k']:.5f}({m_3a['overall_dev_2_3']['hits_at_k']}) "
            f"rel={vs24_3a['overall_dev_2_3']['r_at_k']['rel_pct']:+.2f}% CI=[{vs24_3a['overall_dev_2_3']['r_at_k']['ci_lo']:+.5f},{vs24_3a['overall_dev_2_3']['r_at_k']['ci_hi']:+.5f}] "
            f"| Ev={m_3a['enveda_natural_products']['recall_at_k']:.4f} TB={m_3a['timsbench_plant_standards']['recall_at_k']:.4f} "
            f"COCO={m_3a['gnps_timstof_coconut']['recall_at_k']:.4f} Ana={m_3a['gnps_timstof_np_analog']['recall_at_k']:.4f}\n"
            f"  3B (blind) : Pool={m_3b_b['overall_dev_2_3']['recall_pool']:.5f}({m_3b_b['overall_dev_2_3']['hits_pool']}) "
            f"R@{k_tot}={m_3b_b['overall_dev_2_3']['recall_at_k']:.5f}({m_3b_b['overall_dev_2_3']['hits_at_k']}) "
            f"rel={vs24_3b_b['overall_dev_2_3']['r_at_k']['rel_pct']:+.2f}% CI=[{vs24_3b_b['overall_dev_2_3']['r_at_k']['ci_lo']:+.5f},{vs24_3b_b['overall_dev_2_3']['r_at_k']['ci_hi']:+.5f}] "
            f"| Ev={m_3b_b['enveda_natural_products']['recall_at_k']:.4f} TB={m_3b_b['timsbench_plant_standards']['recall_at_k']:.4f} "
            f"COCO={m_3b_b['gnps_timstof_coconut']['recall_at_k']:.4f} Ana={m_3b_b['gnps_timstof_np_analog']['recall_at_k']:.4f}"
        )

    # Verify exact mathematical comp_key superset invariant: K25_Q4 and K25_Q5 comp_keys are 100% subsets of K30_Q5!
    top30_df = policy_tables["K30_Q5"]
    top25_q5_df = policy_tables["K25_Q5"]
    top25_q4_df = policy_tables["K25_Q4"]
    ck_k30 = set(zip(top30_df["condition"], top30_df["dataset"], top30_df["molecule_id"], top30_df["comp_key"]))
    ck_k25q5 = set(zip(top25_q5_df["condition"], top25_q5_df["dataset"], top25_q5_df["molecule_id"], top25_q5_df["comp_key"]))
    ck_k25q4 = set(zip(top25_q4_df["condition"], top25_q4_df["dataset"], top25_q4_df["molecule_id"], top25_q4_df["comp_key"]))
    assert ck_k25q5.issubset(ck_k30), f"comp_key subset violation: {len(ck_k25q5 - ck_k30)} K25_Q5 comp_keys missing from K30_Q5!"
    assert ck_k25q4.issubset(ck_k30), f"comp_key subset violation: {len(ck_k25q4 - ck_k30)} K25_Q4 comp_keys missing from K30_Q5!"
    log(f"Verified exact comp_key superset property: K25_Q4 ({len(ck_k25q4):,}) ⊂ K30_Q5 ({len(ck_k30):,}) and K25_Q5 ({len(ck_k25q5):,}) ⊂ K30_Q5!")

    # Go-Big Kill Gate check on exact K=25 (`K25_Q4` & `K25_Q5`) AND `K30_Q5`!
    rel_k25q4_3b = policy_reports["K25_Q4"]["vs_w24b_u2_3b_regime_blind"]["overall_dev_2_3"]["r_at_k"]["rel_pct"]
    rel_k30q5_3b = policy_reports["K30_Q5"]["vs_w24b_u2_3b_regime_blind"]["overall_dev_2_3"]["r_at_k"]["rel_pct"]
    kill_gate_pass = bool(rel_k25q4_3b >= 5.0 and policy_reports["K30_Q5"]["proj_kaggle_2xT4_hours"] <= 5.5)
    log(f"GO-BIG KILL GATE (>= +5.0% rel 3B R@25 vs w24b_u2, Kaggle <= 5.5h): {'PASS' if kill_gate_pass else 'FAIL'} (K25_Q4 3B={rel_k25q4_3b:+.2f}%, K30_Q5 3B={rel_k30q5_3b:+.2f}%)")
    assert kill_gate_pass, f"GO-BIG KILL GATE FAILED: K25_Q4 3B={rel_k25q4_3b:+.2f}%"

    stage1_report = {
        "schema_version": "w26b_phase1_stage1_prod_report/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": CONFIG_NAME,
        "exact_production_enumeration": True,
        "n_tier2_parents": 0,
        "n_parents_tier01": 1_113_305,
        "n_rxns_total": 109,
        "n_mitm_deltas_total": 1592,
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "max_surviving_3b_parent_tanimoto": round(float(max_surv_3b), 6),
        "cands_per_mol": {
            "3a_mean": round(cm_3a, 2),
            "3b_mean": round(cm_3b, 2),
            "2step_3a_mean": round(cm_2s_3a, 2),
            "ratio_vs_w20c_5b": round(cm_3a / 2614.1, 4),
            "ratio_vs_w24b_u2": round(cm_3a / 2890.0, 4),
        },
        "unified_feat_names": list(UNIFIED_FEAT_NAMES),
        "oof_weights_unified_mean_3a": wm_uni_3a,
        "oof_weights_unified_by_fold_3a": wf_uni_3a,
        "oof_weights_unified_mean_3b_diag": wm_uni_3b,
        "sub2step_feat_names": list(SUB2STEP_FEAT_NAMES),
        "oof_weights_sub2step_mean_3a": wm_s2_3a,
        "oof_weights_sub2step_by_fold_3a": wf_s2_3a,
        "oof_weights_sub2step_mean_3b_diag": wm_s2_3b,
        "policies": policy_reports,
        "go_big_kill_gate_5pct_rel_3b_pass": kill_gate_pass,
    }
    (RES_DIR / "phase1_stage1_prod_report.json").write_text(json.dumps(stage1_report, indent=2) + "\n", encoding="utf-8")

    # 5. Build deterministic `full_top30_pairs.parquet` = exact SMILES union of `K30_Q5 ∪ K25_Q4` (covers rare tautomer SMILES!)
    queries_ord = queries.sort_values(["dataset", "molecule_id"], kind="mergesort").reset_index(drop=True)
    queries_ord["mol_idx"] = np.arange(len(queries_ord), dtype=np.int32)
    pair_to_midx = {(str(d), str(m)): int(i) for d, m, i in zip(queries_ord["dataset"], queries_ord["molecule_id"], queries_ord["mol_idx"])}

    union_df = pd.concat([top30_df, top25_q4_df], ignore_index=True)
    first_meta = union_df.drop_duplicates(subset=["dataset", "molecule_id", "smiles"], keep="first")[
        ["dataset", "molecule_id", "smiles", "comp_key", "formula_key"]
    ].copy()

    k30_base_set = set(zip(top30_df.loc[top30_df["condition"] == "base", "dataset"], top30_df.loc[top30_df["condition"] == "base", "molecule_id"], top30_df.loc[top30_df["condition"] == "base", "smiles"]))
    k30_3a_set = set(zip(top30_df.loc[top30_df["condition"] == "3a", "dataset"], top30_df.loc[top30_df["condition"] == "3a", "molecule_id"], top30_df.loc[top30_df["condition"] == "3a", "smiles"]))
    k30_3b_set = set(zip(top30_df.loc[top30_df["condition"] == "3b", "dataset"], top30_df.loc[top30_df["condition"] == "3b", "molecule_id"], top30_df.loc[top30_df["condition"] == "3b", "smiles"]))
    k25q4_3a_set = set(zip(top25_q4_df.loc[top25_q4_df["condition"] == "3a", "dataset"], top25_q4_df.loc[top25_q4_df["condition"] == "3a", "molecule_id"], top25_q4_df.loc[top25_q4_df["condition"] == "3a", "smiles"]))
    k25q4_3b_set = set(zip(top25_q4_df.loc[top25_q4_df["condition"] == "3b", "dataset"], top25_q4_df.loc[top25_q4_df["condition"] == "3b", "molecule_id"], top25_q4_df.loc[top25_q4_df["condition"] == "3b", "smiles"]))

    full_pairs = first_meta.copy()
    full_pairs["mol_idx"] = [pair_to_midx[(str(d), str(m))] for d, m in zip(full_pairs["dataset"], full_pairs["molecule_id"])]
    full_pairs = full_pairs.sort_values(["mol_idx", "comp_key", "smiles"], kind="mergesort").reset_index(drop=True)
    full_pairs["cand_row_idx"] = np.arange(len(full_pairs), dtype=np.int32)

    row_keys_fp = list(zip(full_pairs["dataset"].astype(str), full_pairs["molecule_id"].astype(str), full_pairs["smiles"].astype(str)))
    full_pairs["in_base"] = [k in k30_base_set for k in row_keys_fp]
    full_pairs["in_3a"] = [k in k30_3a_set for k in row_keys_fp]
    full_pairs["in_3b"] = [k in k30_3b_set for k in row_keys_fp]
    full_pairs["in_k25_q4_3a"] = [k in k25q4_3a_set for k in row_keys_fp]
    full_pairs["in_k25_q4_3b"] = [k in k25q4_3b_set for k in row_keys_fp]

    full_pairs, cache_stats = classify_cache_reuse_4way(full_pairs, w19a_df, w20c_df, w23b_df, w24b_df)

    # Select deterministic 10 diverse parity molecules covering ALL 4 caches (`w19a`, `w20c`, `w23b`, `w24b`)!
    cached_by_mol = (
        full_pairs[full_pairs["in_pw_cache"]]
        .groupby(["dataset", "molecule_id"], sort=True)
        .agg(
            n_cached=("in_pw_cache", "size"),
            n_w19a=("pw_cache_source", lambda s: int((s == "w19a").sum())),
            n_w20c=("pw_cache_source", lambda s: int((s == "w20c").sum())),
            n_w23b=("pw_cache_source", lambda s: int((s == "w23b").sum())),
            n_w24b=("pw_cache_source", lambda s: int((s == "w24b").sum())),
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
        sub_c["n_sources"] = (
            (sub_c["n_w19a"] > 0).astype(int)
            + (sub_c["n_w20c"] > 0).astype(int)
            + (sub_c["n_w23b"] > 0).astype(int)
            + (sub_c["n_w24b"] > 0).astype(int)
        )
        sub_c = sub_c.sort_values(["n_sources", "n_w24b", "n_cached", "molecule_id"], ascending=[False, False, False, True])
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
    n_par_by_src = {
        src: int(((full_pairs["pw_cache_source"] == src) & full_pairs["is_parity_mol"]).sum())
        for src in ("w19a", "w20c", "w23b", "w24b")
    }
    n_delta = int(len(delta_pairs))
    n_delta_uniq_smi = int(delta_pairs["smiles"].nunique())

    # 6. Write strictly blind parquet files (ZERO truth columns!)
    full_p = PACK_DIR / "full_top30_pairs.parquet"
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

    # 8. Pack exact slate-matched leak-free F7-AnaCross bundles for BOTH K25_Q4 AND K30_Q5!
    ana_info: dict[str, Any] = {}
    ana_tags = [
        ("anacross_k25_3a", "in_k25_q4_3a", False),
        ("anacross_k25_3b", "in_k25_q4_3b", True),
        ("anacross_3a", "in_3a", False),
        ("anacross_3b", "in_3b", True),
    ]
    if not args.skip_anacross_pack:
        log("Packing exact slate-matched F7-AnaCross bundles (K25_Q4 3a/3b + K30_Q5 3a/3b, strict T<0.72 on 3b)...")
        for tag, ccol, excl_t72 in ana_tags:
            info = W19A_P2._pack_anacross_bundle_for_condition(
                tag, full_pairs, scans_df, queries_ord, cond_col=ccol, exclude_t72=excl_t72,
                pack_dir=PACK_DIR, n_proc=min(12, int(args.workers)),
            )
            if excl_t72:
                assert int(info["t72_violations"]) == 0, f"LEAK: T>=0.72 violation in {tag}!"
            ana_info[tag] = info

    # 9. Build blind upload tarball & assert ZERO truth columns inside every parquet member!
    tar_files = ["full_top30_pairs.parquet", "delta_pairs.parquet", "queries_blind_dev23.parquet", "up16_scans_dev23.parquet"]
    if not args.skip_anacross_pack:
        for tag, _, _ in ana_tags:
            tar_files.extend([f"{tag}.npz", f"{tag}_layout.json", f"{tag}_meta.parquet"])
    tar_path = PACK_DIR / "phase2_delta_data.tar.gz"
    with tarfile.open(tar_path, "w:gz", compresslevel=1) as tf:
        for fn in tar_files:
            tf.add(PACK_DIR / fn, arcname=fn)
    tar_schemas = W19A_P2.assert_no_truth_columns_in_tarball(tar_path)

    gpu_proj = project_colab_gpu_cost(
        n_delta,
        cache_stats["n_in_k25q4_3a_pairs"],
        cache_stats["n_in_k25q4_3b_pairs"],
        cache_stats["n_in_k30_3a_pairs"],
        cache_stats["n_in_k30_3b_pairs"],
    )

    out_manifest = {
        "schema_version": "w26b_phase2_delta_pack/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": CONFIG_NAME,
        "exact_production_enumeration": True,
        "n_tier2_parents": 0,
        "weight_mode": "regime_blind_3a",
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
            "w24b_neural_cache_sha256": manifest["files"]["w24b_neural_cache"]["sha256"],
            "pointwise_invariance_6pair_verified": pw_inv_6pair,
        },
        "counts": {
            "n_molecules": int(len(queries_ord)),
            "n_scans": int(len(scans_df)),
            "n_full_union_unique_smiles": int(full_pairs["smiles"].nunique()),
            **cache_stats,
            "n_parity_10mol_overlap_pairs": n_parity_rows,
            "n_parity_10mol_by_source": n_par_by_src,
            "n_delta_pass_pairs_total": n_delta,
            "n_delta_pass_unique_smiles": n_delta_uniq_smi,
        },
        "parity_10mols": [{"dataset": d, "molecule_id": m} for d, m in parity_mols],
        "stage1_pool": {
            "config": CONFIG_NAME,
            "unified_feat_names": list(UNIFIED_FEAT_NAMES),
            "oof_weights_unified_mean_3a": wm_uni_3a,
            "oof_weights_unified_by_fold_3a": wf_uni_3a,
            "sub2step_feat_names": list(SUB2STEP_FEAT_NAMES),
            "oof_weights_sub2step_mean_3a": wm_s2_3a,
            "oof_weights_sub2step_by_fold_3a": wf_s2_3a,
            "cands_per_mol_3a": round(cm_3a, 2),
            "cands_per_mol_3b": round(cm_3b, 2),
            "policies": {
                pk: {
                    "k_total": pv["k_total"],
                    "k_2step_reserve": pv["k_2step_reserve"],
                    "parquet_path": pv["parquet_path"],
                    "parquet_sha256": pv["parquet_sha256"],
                    "n_rows": pv["n_rows"],
                    "stage1_3a_r_at_k": pv["stage1_3a"]["overall_dev_2_3"]["recall_at_k"],
                    "stage1_3b_blind_r_at_k": pv["stage1_3b_regime_blind"]["overall_dev_2_3"]["recall_at_k"],
                    "vs_w24b_3b_rel_pct": pv["vs_w24b_u2_3b_regime_blind"]["overall_dev_2_3"]["r_at_k"]["rel_pct"],
                }
                for pk, pv in policy_reports.items()
            },
        },
        "anacross_bundles": ana_info,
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
        f"Full K30_Q5 union={cache_stats['n_full_union_pairs']:,} | "
        f"4-way pointwise cached={cache_stats['pointwise_5ch']['n_cached_total']:,} ({cache_stats['pointwise_5ch']['reuse_pct']}%: "
        f"w19a={cache_stats['pointwise_5ch']['n_cached_from_w19a']:,}, w20c={cache_stats['pointwise_5ch']['n_cached_from_w20c_only']:,}, "
        f"w23b={cache_stats['pointwise_5ch']['n_cached_from_w23b_only']:,}, w24b={cache_stats['pointwise_5ch']['n_cached_from_w24b_only']:,}) | "
        f"Net-new={cache_stats['pointwise_5ch']['n_net_new_full_6ch_pairs']:,} (+{n_parity_rows:,} 10-mol parity = {n_delta:,} delta pass, {n_delta_uniq_smi:,} uniq SMILES) | "
        f"Est T4: ~{gpu_proj['t4']['est_total_minutes']} min (~{gpu_proj['t4']['est_cu_nominal_1p20_hr']}–{gpu_proj['t4']['est_cu_conservative_1p96_hr']} CU) | {out_manifest['seconds']}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
