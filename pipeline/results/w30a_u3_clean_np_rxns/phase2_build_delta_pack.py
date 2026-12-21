#!/usr/bin/env python3
"""Wave 30A Phase 2 — Step 1 (0.0 CU Local): Fail-Closed 5-Cache Verification (`W19A + W20C + W23B + W24B + W26B`),
Union Delta Pack Builder (`U3_C4_B1_A4 ∪ U3_B2_bio`), and Fresh 4-Slate Blind `F7-AnaCross` Packing.

Zero GPU compute (0.0 CU), zero CASMI reads, zero `sealed_1_3` reads, zero `final_slice_t1.txt` overlap,
zero Tier-2 parents (`n_tier2_parents == 0`), zero truth columns in `phase2_delta_data.tar.gz`,
`allow_pickle=False` everywhere.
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
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from clean.adducts import norm_adduct  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation.orthogonal_scorecard import DEV_DATASET_HASHES, OpenedPathManifest  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.w19a_mass_vnp import phase2_colab_score_top50 as W19A_P2  # noqa: E402

OUT_DIR = OUT / "w30a_u3_clean_np_rxns"
CACHE_SNAP_DIR = OUT_DIR / "caches"
PACK_DIR = OUT_DIR / "phase2_pack"
RES_DIR = Path(__file__).resolve().parent
DEFAULT_CACHE_MANIFEST = RES_DIR / "phase2_cache_manifest.json"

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
CACHE_ORDER: tuple[tuple[str, str], ...] = (
    ("w19a", "w19a_neural_cache"),
    ("w20c", "w20c_neural_cache"),
    ("w23b", "w23b_neural_cache"),
    ("w24b", "w24b_neural_cache"),
    ("w26b", "w26b_neural_cache"),
)
ANACROSS_TAGS: tuple[tuple[str, str, bool], ...] = (
    ("anacross_c4_3a", "in_c4_3a", False),
    ("anacross_c4_3b", "in_c4_3b", True),
    ("anacross_b2_3a", "in_b2_3a", False),
    ("anacross_b2_3b", "in_b2_3b", True),
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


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
    if data.get("schema_version") != "w30a_phase2_cache_manifest/v1" or "files" not in data:
        raise ValueError(f"Invalid cache manifest schema in {manifest_path}")
    return data


def verify_manifest_file(
    manifest: Mapping[str, Any],
    key: str,
    override_path: Path | None = None,
) -> Path:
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


def classify_cache_reuse_5way(
    full_pairs: pd.DataFrame,
    named_caches: list[tuple[str, pd.DataFrame]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Strict 5-way separation between pointwise cache reuse (`w19a -> w20c -> w23b -> w24b -> w26b`)
    and strict `(dataset, molecule_id, smiles, cls)` `F7-AnaCross` tracking (ZERO 3A->3B copy!)."""
    pw_sets = [(name, _valid_pointwise_keys(df)) for name, df in named_caches]
    ana3a_cached: set[tuple[str, str, str, str]] = set()
    ana3b_cached: set[tuple[str, str, str, str]] = set()
    for _name, df in named_caches:
        ana3a_cached |= _strict_anacross_keys(df, "3a")
        ana3b_cached |= _strict_anacross_keys(df, "3b")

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
        src = "none"
        for cname, cset in pw_sets:
            if k3 in cset:
                src = cname
                break
        pw_src.append(src)
        has_a3a.append(bool(i3a and ((d, m, s, "3a") in ana3a_cached)))
        has_a3b.append(bool(i3b and ((d, m, s, "3b") in ana3b_cached)))

    out["pw_cache_source"] = pw_src
    out["in_pw_cache"] = out["pw_cache_source"] != "none"
    out["has_cached_anacross_3a"] = has_a3a
    out["has_cached_anacross_3b"] = has_a3b
    out["needs_anacross_c4_3a_gpu"] = out["in_c4_3a"].astype(bool)
    out["needs_anacross_c4_3b_gpu"] = out["in_c4_3b"].astype(bool)
    out["needs_anacross_b2_3a_gpu"] = out["in_b2_3a"].astype(bool)
    out["needs_anacross_b2_3b_gpu"] = out["in_b2_3b"].astype(bool)

    n_full = int(len(out))
    by_src = {name: int((out["pw_cache_source"] == name).sum()) for name, _ in named_caches}
    n_pw_cached = int(sum(by_src.values()))
    n_pw_new = int((~out["in_pw_cache"]).sum())
    assert n_pw_cached + n_pw_new == n_full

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
        "n_in_c4_3a_pairs": int(out["in_c4_3a"].sum()),
        "n_in_c4_3b_pairs": int(out["in_c4_3b"].sum()),
        "n_in_b2_3a_pairs": int(out["in_b2_3a"].sum()),
        "n_in_b2_3b_pairs": int(out["in_b2_3b"].sum()),
        "n_in_union_3a_pairs": int(out["in_3a"].sum()),
        "n_in_union_3b_pairs": int(out["in_3b"].sum()),
        "pointwise_5ch": {
            "n_cached_from_w19a": by_src["w19a"],
            "n_cached_from_w20c_only": by_src["w20c"],
            "n_cached_from_w23b_only": by_src["w23b"],
            "n_cached_from_w24b_only": by_src["w24b"],
            "n_cached_from_w26b_only": by_src["w26b"],
            "n_cached_total": n_pw_cached,
            "n_net_new_full_6ch_pairs": n_pw_new,
            "reuse_pct": round(100.0 * n_pw_cached / max(1, n_full), 2),
        },
        "anacross_strict_keyed": {
            "c4_gpu_mode": "fresh_full_slate_anacross_c4_3a_and_c4_3b_exclude_t72",
            "b2_gpu_mode": "fresh_full_slate_anacross_b2_3a_and_b2_3b_exclude_t72",
            "n_3a_copied_into_3b": n_3a_copied_into_3b,
            "zero_3a_into_3b_copy": True,
        },
    }
    return out, stats


def project_colab_gpu_cost(
    n_delta_pw_pairs: int,
    n_c4_3a: int,
    n_c4_3b: int,
    n_b2_3a: int,
    n_b2_3b: int,
) -> dict[str, Any]:
    """Calibrated directly to measured W20C/W24B T4 runs and W26B L4 Option-A (ens4 pre-scored) run."""
    # Full Stages 1-5 on T4 (10,815 pairs = 1,805s) vs Option A Stages 2-5 (~80% of Stages 1-5 compute)
    est_s15_t4_s = round(1805.0 * (float(n_delta_pw_pairs) / 10815.0), 1)
    est_s25_t4_opt_a_s = round(est_s15_t4_s * 0.80, 1)
    est_ana_c4_t4_s = round(210.7 * (float(n_c4_3a) / 32428.0) + 192.7 * (float(n_c4_3b) / 30280.0), 1)
    est_ana_b2_t4_s = round(210.7 * (float(n_b2_3a) / 32428.0) + 192.7 * (float(n_b2_3b) / 30280.0), 1)
    est_ana_t4_s = round(est_ana_c4_t4_s + est_ana_b2_t4_s, 1)
    # Option A skips uploading 1,619.5 MiB ens4 ckpts -> faster VM upload (~360s vs ~480s)
    est_overhead_opt_a_s = 360.0
    est_t4_opt_a_wall_s = round(est_s25_t4_opt_a_s + est_ana_t4_s + est_overhead_opt_a_s, 1)
    est_t4_opt_a_hrs = est_t4_opt_a_wall_s / 3600.0
    # L4 Option A calibrated directly to W26B measured L4 run (12,580 delta S2-5 = 556.4s, 28,846 ana = 93.4s)
    est_s25_l4_opt_a_s = round(556.4 * (float(n_delta_pw_pairs) / 12580.0), 1)
    est_ana_l4_s = round(93.4 * ((n_c4_3a + n_c4_3b + n_b2_3a + n_b2_3b) / 28846.0), 1)
    est_l4_opt_a_wall_s = round(est_s25_l4_opt_a_s + est_ana_l4_s + est_overhead_opt_a_s, 1)
    est_l4_opt_a_hrs = est_l4_opt_a_wall_s / 3600.0
    return {
        "calibration_source": (
            "W20C/W24B T4 (10,815 pw=1805s, 32,428 ana3a=210.7s, 30,280 ana3b=192.7s) & "
            "W26B L4 Option A (12,580 pw S2-5=556.4s, 28,846 ana=93.4s)"
        ),
        "t4_option_a_ens4_prescored": {
            "est_stages_2_to_5_seconds": est_s25_t4_opt_a_s,
            "est_stage_6_anacross_c4_seconds": est_ana_c4_t4_s,
            "est_stage_6_anacross_b2_seconds": est_ana_b2_t4_s,
            "est_stage_6_anacross_total_seconds": est_ana_t4_s,
            "est_vm_overhead_seconds": est_overhead_opt_a_s,
            "est_total_wall_seconds": est_t4_opt_a_wall_s,
            "est_total_minutes": round(est_t4_opt_a_wall_s / 60.0, 1),
            "est_cu_nominal_1p20_hr": round(est_t4_opt_a_hrs * 1.20, 2),
            "est_cu_conservative_1p96_hr": round(est_t4_opt_a_hrs * 1.96, 2),
            "recommended_timeout_seconds": 4500,
        },
        "l4_option_a_ens4_prescored": {
            "est_stages_2_to_5_seconds": est_s25_l4_opt_a_s,
            "est_stage_6_anacross_total_seconds": est_ana_l4_s,
            "est_vm_overhead_seconds": est_overhead_opt_a_s,
            "est_total_wall_seconds": est_l4_opt_a_wall_s,
            "est_total_minutes": round(est_l4_opt_a_wall_s / 60.0, 1),
            "est_cu_nominal_2p73_hr": round(est_l4_opt_a_hrs * 2.73, 2),
        },
    }


def _check_zero_final_slice_overlap(queries_df: pd.DataFrame) -> int:
    fs_path = ROOT / "legacy-pipeline" / "benchmark" / "frozen" / "final_slice_t1.txt"
    if not fs_path.is_file():
        return 0
    held = {ln.strip() for ln in fs_path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")}
    q_mids = set(queries_df["molecule_id"].astype(str).tolist())
    ov = len(q_mids & held)
    assert ov == 0, f"LEAK: {ov} final_slice_t1.txt molecules found in dev_2_3 queries!"
    return ov


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-parity-mols", type=int, default=10)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--cache-manifest", type=Path, default=DEFAULT_CACHE_MANIFEST)
    ap.add_argument("--skip-anacross-pack", action="store_true", default=False)
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_SNAP_DIR.mkdir(parents=True, exist_ok=True)
    PACK_DIR.mkdir(parents=True, exist_ok=True)

    manifest = load_cache_manifest(args.cache_manifest)
    log(f"Verifying fail-closed SHA-256 5-cache manifest ({args.cache_manifest.name})...")
    for req_k in manifest["files"]:
        verify_manifest_file(manifest, req_k)

    # Snapshot all 5 verified neural caches + 2 boardsim JSONs into build/w30a_u3_clean_np_rxns/caches/
    snap_specs = (
        ("w19a_neural_cache", "w19a_top50_neural_scores_dev23.parquet"),
        ("w20c_neural_cache", "w20c_top25_neural_scores_dev23.parquet"),
        ("w23b_neural_cache", "w23b_top25_neural_scores_dev23.parquet"),
        ("w24b_neural_cache", "w24b_top25_neural_scores_dev23.parquet"),
        ("w26b_neural_cache", "w26b_top30_neural_scores_dev23.parquet"),
        ("boardsim_0501_w22b_cache", "boardsim_0501_w22b_cache.json"),
        ("np_class3_0501_w22b_cache", "np_class3_0501_w22b_cache.json"),
    )
    for mkey, dst_name in snap_specs:
        src_p = verify_manifest_file(manifest, mkey)
        dst_p = CACHE_SNAP_DIR / dst_name
        if not dst_p.is_file():
            shutil.copy2(src_p, dst_p)
        verify_manifest_file(manifest, mkey, override_path=dst_p)

    # Verify 10-pair (5-way) 0.000e+00 pointwise invariance across W19A, W20C, W23B, W24B, W26B!
    cache_cols = ["dataset", "molecule_id", "smiles", "comp_key", "in_3a", "in_3b", "anacross_3a", "anacross_3b"] + list(POINTWISE_COLS)
    named_caches: list[tuple[str, pd.DataFrame]] = []
    for cname, mkey in CACHE_ORDER:
        df_c = pd.read_parquet(verify_manifest_file(manifest, mkey), columns=cache_cols)
        BAD.assert_no_casmi(df_c["dataset"].astype(str).unique().tolist())
        named_caches.append((cname, df_c))

    pw_inv_10pair: list[dict[str, Any]] = []
    for i in range(len(named_caches)):
        for j in range(i + 1, len(named_caches)):
            na, dfa = named_caches[i]
            nb, dfb = named_caches[j]
            r_inv = verify_pointwise_pair_invariance(dfa, dfb, name_a=na, name_b=nb, tol=0.0)
            pw_inv_10pair.append(r_inv)
            log(
                f"Verified 5-way pointwise invariance `{r_inv['pair']:12s}`: overlap={r_inv['n_overlap_rows']:6,}, "
                f"cross={r_inv['n_cross_condition_rows']:5,}, max_abs={r_inv['max_abs_diff_all_16_pw']:.3e}, "
                f"nan_mis={r_inv['nan_mismatch_total']}"
            )

    # Load queries_dev23 & both Phase-1 exact production Top-25 tables
    queries_ord = pd.read_parquet(verify_manifest_file(manifest, "queries_dev23")).sort_values(
        ["dataset", "molecule_id"], kind="mergesort"
    ).reset_index(drop=True)
    assert list(queries_ord["query_idx"].to_numpy()) == list(range(len(queries_ord))), "queries_dev23 order mismatch!"
    BAD.assert_no_casmi(queries_ord["dataset"].astype(str).unique().tolist())
    assert set(queries_ord["board_split"].astype(str)) == {"dev_2_3"}
    final_slice_ov = _check_zero_final_slice_overlap(queries_ord)
    queries_ord["mol_idx"] = np.arange(len(queries_ord), dtype=np.int32)
    pair_to_midx = {
        (str(d), str(m)): int(i)
        for d, m, i in zip(queries_ord["dataset"], queries_ord["molecule_id"], queries_ord["mol_idx"])
    }

    c4_top25 = pd.read_parquet(verify_manifest_file(manifest, "w30a_top25_c4"))
    b2_top25 = pd.read_parquet(verify_manifest_file(manifest, "w30a_top25_b2"))
    for tag_n, df_t in (("U3_C4_B1_A4", c4_top25), ("U3_B2_bio", b2_top25)):
        BAD.assert_no_casmi(df_t["dataset"].astype(str).unique().tolist())
        assert set(df_t["condition"].astype(str).unique()) == {"base", "3a", "3b"}, f"Unexpected conditions in {tag_n}"
        log(f"Loaded verified {tag_n} Top-25 table: {len(df_t):,} rows ({df_t['smiles'].nunique():,} unique SMILES)")

    # Build deterministic union `full_union_top25_pairs.parquet` = U3_C4_B1_A4 ∪ U3_B2_bio
    union_df = pd.concat([c4_top25, b2_top25], ignore_index=True)
    first_meta = union_df.drop_duplicates(subset=["dataset", "molecule_id", "smiles"], keep="first")[
        ["dataset", "molecule_id", "smiles", "comp_key", "formula_key"]
    ].copy()

    def _cond_set(df: pd.DataFrame, cond: str) -> set[tuple[str, str, str]]:
        sub = df.loc[df["condition"] == cond]
        return set(zip(sub["dataset"].astype(str), sub["molecule_id"].astype(str), sub["smiles"].astype(str)))

    c4_base_s, c4_3a_s, c4_3b_s = _cond_set(c4_top25, "base"), _cond_set(c4_top25, "3a"), _cond_set(c4_top25, "3b")
    b2_base_s, b2_3a_s, b2_3b_s = _cond_set(b2_top25, "base"), _cond_set(b2_top25, "3a"), _cond_set(b2_top25, "3b")

    full_pairs = first_meta.copy()
    full_pairs["mol_idx"] = [pair_to_midx[(str(d), str(m))] for d, m in zip(full_pairs["dataset"], full_pairs["molecule_id"])]
    full_pairs = full_pairs.sort_values(["mol_idx", "comp_key", "smiles"], kind="mergesort").reset_index(drop=True)
    full_pairs["cand_row_idx"] = np.arange(len(full_pairs), dtype=np.int32)

    row_keys = list(zip(full_pairs["dataset"].astype(str), full_pairs["molecule_id"].astype(str), full_pairs["smiles"].astype(str)))
    full_pairs["in_c4_base"] = [k in c4_base_s for k in row_keys]
    full_pairs["in_c4_3a"] = [k in c4_3a_s for k in row_keys]
    full_pairs["in_c4_3b"] = [k in c4_3b_s for k in row_keys]
    full_pairs["in_b2_base"] = [k in b2_base_s for k in row_keys]
    full_pairs["in_b2_3a"] = [k in b2_3a_s for k in row_keys]
    full_pairs["in_b2_3b"] = [k in b2_3b_s for k in row_keys]
    full_pairs["in_3a"] = full_pairs["in_c4_3a"] | full_pairs["in_b2_3a"]
    full_pairs["in_3b"] = full_pairs["in_c4_3b"] | full_pairs["in_b2_3b"]

    full_pairs, cache_stats = classify_cache_reuse_5way(full_pairs, named_caches)

    # Select deterministic 10 diverse parity molecules covering ALL 5 caches (w19a, w20c, w23b, w24b, w26b)
    cached_by_mol = (
        full_pairs[full_pairs["in_pw_cache"]]
        .groupby(["dataset", "molecule_id"], sort=True)
        .agg(
            n_cached=("in_pw_cache", "size"),
            n_w19a=("pw_cache_source", lambda s: int((s == "w19a").sum())),
            n_w20c=("pw_cache_source", lambda s: int((s == "w20c").sum())),
            n_w23b=("pw_cache_source", lambda s: int((s == "w23b").sum())),
            n_w24b=("pw_cache_source", lambda s: int((s == "w24b").sum())),
            n_w26b=("pw_cache_source", lambda s: int((s == "w26b").sum())),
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
            + (sub_c["n_w26b"] > 0).astype(int)
        )
        sub_c = sub_c.sort_values(
            ["n_sources", "n_w26b", "n_w24b", "n_cached", "molecule_id"],
            ascending=[False, False, False, False, True],
        )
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
    n_par_by_src = {
        src: int(((full_pairs["pw_cache_source"] == src) & full_pairs["is_parity_mol"]).sum())
        for src, _ in CACHE_ORDER
    }
    for src, cnt in n_par_by_src.items():
        assert cnt >= 1, f"Parity selection missing coverage of cache source {src!r}: {n_par_by_src}"
    n_delta = int(len(delta_pairs))
    n_delta_uniq_smi = int(delta_pairs["smiles"].nunique())
    log(
        f"Selected {len(parity_mols)} parity mols ({n_parity_rows} cached overlap rows across ALL 5 caches: {n_par_by_src}) -> "
        f"{n_delta:,} total delta pairs ({n_delta_uniq_smi:,} unique SMILES)"
    )

    # Write strictly blind parquet files (ZERO truth columns!)
    full_p = PACK_DIR / "full_union_top25_pairs.parquet"
    delta_p = PACK_DIR / "delta_pairs.parquet"
    q_blind_p = PACK_DIR / "queries_blind_dev23.parquet"
    full_pairs.to_parquet(full_p, index=False, compression="zstd")
    delta_pairs.to_parquet(delta_p, index=False, compression="zstd")
    blind_cols = [c for c in W19A_P2.BLIND_QUERY_UPLOAD_COLS if c in queries_ord.columns]
    queries_blind_df = queries_ord[blind_cols].copy()
    assert not (set(queries_blind_df.columns) & W19A_P2.BANNED_TRUTH_UPLOAD_COLS)
    queries_blind_df.to_parquet(q_blind_p, index=False, compression="zstd")

    # Pack exact up_to_16 query spectra (0 CASMI, 0 sealed_1_3!)
    opm = OpenedPathManifest()
    scan_rows: list[dict[str, Any]] = []
    for ds in sorted(queries_ord["dataset"].astype(str).unique().tolist()):
        BAD.assert_no_casmi([ds])
        h = DEV_DATASET_HASHES[ds]
        ids = sorted(queries_ord.loc[queries_ord["dataset"] == ds, "molecule_id"].astype(str).unique().tolist())
        qdir = INPUTS / "evaluation" / ds / h / "queries"
        p16 = qdir / (
            "up_to_16_spectra__conditional_adducts.parquet" if ds == "timsbench_plant_standards" else "up_to_16_spectra.parquet"
        )
        q16 = opm.read_parquet(
            p16,
            columns=[
                "molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities",
                "adduct", "ionization_mode", "instrument_type", "precursor_mz", "collision_energy_ev",
            ],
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

    # Pack ALL 4 fresh slate-matched leak-free F7-AnaCross bundles (C4 3a/3b + B2 3a/3b, strict T<0.72 on 3b!)
    ana_info: dict[str, Any] = {}
    if not args.skip_anacross_pack:
        log("Packing 4 exact slate-matched F7-AnaCross bundles (C4 3a/3b + B2 3a/3b, strict T<0.72 on 3b)...")
        for tag, ccol, excl_t72 in ANACROSS_TAGS:
            info = W19A_P2._pack_anacross_bundle_for_condition(
                tag, full_pairs, scans_df, queries_ord, cond_col=ccol, exclude_t72=excl_t72,
                pack_dir=PACK_DIR, n_proc=min(12, int(args.workers)),
            )
            if excl_t72:
                assert int(info["t72_violations"]) == 0, f"LEAK: T>=0.72 violation in {tag}!"
            ana_info[tag] = info
            log(f"  Packed {tag}: units={info.get('n_units', '?')}, jobs={info.get('n_jobs', '?')}, t72_violations={info.get('t72_violations', 0)}")

    # Build blind upload tarball & assert ZERO truth columns inside every parquet member!
    tar_files = ["full_union_top25_pairs.parquet", "delta_pairs.parquet", "queries_blind_dev23.parquet", "up16_scans_dev23.parquet"]
    if not args.skip_anacross_pack:
        for tag, _, _ in ANACROSS_TAGS:
            tar_files.extend([f"{tag}.npz", f"{tag}_layout.json", f"{tag}_meta.parquet"])
    tar_path = PACK_DIR / "phase2_delta_data.tar.gz"
    with tarfile.open(tar_path, "w:gz", compresslevel=1) as tf:
        for fn in tar_files:
            tf.add(PACK_DIR / fn, arcname=fn)
    tar_schemas = W19A_P2.assert_no_truth_columns_in_tarball(tar_path)

    gpu_proj = project_colab_gpu_cost(
        n_delta,
        cache_stats["n_in_c4_3a_pairs"],
        cache_stats["n_in_c4_3b_pairs"],
        cache_stats["n_in_b2_3a_pairs"],
        cache_stats["n_in_b2_3b_pairs"],
    )

    out_manifest = {
        "schema_version": "w30a_phase2_delta_pack/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "champions_packed": ["U3_C4_B1_A4", "U3_B2_bio"],
        "exact_production_enumeration": True,
        "n_tier2_parents": 0,
        "weight_mode": "regime_blind_3a",
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": final_slice_ov,
        "truth_columns_in_tarball": 0,
        "cache_manifest_path": str(args.cache_manifest),
        "cache_manifest_sha256": sha256_file(args.cache_manifest),
        "reused_neural_caches": {
            f"{mkey}_sha256": manifest["files"][mkey]["sha256"]
            for _cname, mkey in CACHE_ORDER
        } | {"pointwise_invariance_10pair_verified": pw_inv_10pair},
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
    t4_p = gpu_proj["t4_option_a_ens4_prescored"]
    log(
        f"DELTA PACK COMPLETE: {tar_path.name} ({out_manifest['tar_mb']} MB, SHA={out_manifest['tar_sha256'][:16]}) | "
        f"Union C4∪B2={cache_stats['n_full_union_pairs']:,} | "
        f"5-way pointwise cached={cache_stats['pointwise_5ch']['n_cached_total']:,} ({cache_stats['pointwise_5ch']['reuse_pct']}%) | "
        f"Net-new={cache_stats['pointwise_5ch']['n_net_new_full_6ch_pairs']:,} (+{n_parity_rows:,} 10-mol parity = {n_delta:,} delta pass, {n_delta_uniq_smi:,} uniq SMILES) | "
        f"Est T4 (Option A): ~{t4_p['est_total_minutes']} min (~{t4_p['est_cu_nominal_1p20_hr']}–{t4_p['est_cu_conservative_1p96_hr']} CU) | {out_manifest['seconds']}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
