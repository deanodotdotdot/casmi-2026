#!/usr/bin/env python3
"""Wave 23B Phase 2 — Step 2: Delta Colab T4/L4 GPU Scorer, Local Parity Smoke, and
Fail-Closed Cache Merger (`0` 3A->3B AnaCross leak, SHA-256 verified caches).

Scoring architecture:
  - Stages 1-5 (`ens4`, `FLARE v1/v2`, `W13-C1 H1/H2`, `GLACIER v2` pos+neg, `FIORA-timsTOF v2`)
    run ONLY on `delta_pairs.parquet` = `(net-new pointwise pairs not in W19A/W20C caches)
    UNION (10-molecule parity overlap covering W19A and W20C)`.
  - Stage 6 (`F7-AnaCross`) runs FRESH on GPU over `full_top25_pairs.parquet` with:
      * `anacross_3a` strictly on `in_3a == True` (`~in_3a` masked to NaN)
      * `anacross_3b` strictly on `in_3b == True` (`exclude_t72=True`, `t72_violations == 0`,
        `blind_max_abs == 0.0`, `~in_3b` masked to NaN)
    ZERO cached `anacross_3a` is ever reused or copied into `anacross_3b`!

Security & Colab discipline:
  - `allow_pickle=False`, `weights_only=True` enforced on all loads.
  - Fail-closed SHA-256 verification of W19A & W20C neural caches via `phase2_cache_manifest.json`.
  - Named session default `-s w23b-mass-vnp-p2`, explicit command/job timeouts, hard CU cap,
    and guaranteed `colab stop -s <session>` in an outer `try ... finally:` block.

CLI modes:
  --smoke-parity-local N   0 CU local CPU check on N overlapping parity molecules vs W19A/W20C caches.
  --launch-colab --dry-run 0 CU preflight validating tarball, SHA-256s, resume files, and CU cap.
  --launch-colab           Submit delta job to Colab (`-s w23b-mass-vnp-p2`; ONLY after Opus PASS & approval!).
  --score / --remote       Execute Stages 1-6 (on Colab GPU or local CPU).
  --verify-and-merge       0 CU local post-GPU: verify 10-mol T4-vs-T4 parity vs W19A/W20C caches,
                           enforce strict 3A/3B AnaCross separation, and write merged parquet.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from pipeline.paths import INPUTS, OUT  # noqa: E402

WORK_DIR = OUT / "w23b_mass_vnp_v3_reach"
DEFAULT_PACK_DIR = WORK_DIR / "phase2_pack"
DEFAULT_OUT_DIR = WORK_DIR / "phase2_out"
RES_DIR = _HERE.parent if len(_HERE.parents) > 3 else Path.cwd()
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

STAGE_FILES: tuple[str, ...] = (
    "per_scan_ens4.parquet",
    "per_scan_flare.parquet",
    "per_scan_w13c1.parquet",
    "per_scan_glacier_v2.parquet",
    "fiora_v2_cand.parquet",
    "anacross_3a_pooled.parquet",
    "anacross_3b_pooled.parquet",
)

STAGE_CKPTS: dict[str, tuple[str, ...]] = {
    "per_scan_ens4.parquet": ("rk_A", "rk_B", "rk_sim67", "rk_f30B"),
    "per_scan_flare.parquet": ("flare_v1", "flare_v2"),
    "per_scan_w13c1.parquet": ("w13c1",),
    "per_scan_glacier_v2.parquet": ("glacier_pos", "glacier_neg"),
    "fiora_v2_cand.parquet": ("fiora_v2",),
    "anacross_3a_pooled.parquet": ("anacross_1", "anacross_2"),
    "anacross_3b_pooled.parquet": ("anacross_1", "anacross_2"),
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _import_w19a_lib():
    """Import W19A audited scoring library (remote `/content/w19a_scorer_lib.py` or local repo)."""
    try:
        import w19a_scorer_lib as lib  # type: ignore[import-not-found]
        return lib
    except ImportError:
        from pipeline.results.w19a_mass_vnp import phase2_colab_score_top50 as lib
        return lib


def _safe_load_npz(path: Path) -> Any:
    """Enforce `allow_pickle=False` on all numpy archive reads."""
    return np.load(path, allow_pickle=False)


def _safe_torch_load(path: Path, map_location: str = "cpu") -> Any:
    """Enforce `weights_only=True` on any direct torch checkpoint read."""
    return torch.load(path, map_location=map_location, weights_only=True)


def _load_verified_pointwise_reference(manifest_path: Path) -> tuple[pd.DataFrame, dict[str, str]]:
    """Load SHA-256 verified W19A + W20C neural caches (fail-closed) and combine into one
    unified pointwise reference table (`w19a` preferred where overlapping; exact 0.0 diff asserted)."""
    from pipeline.results.w23b_mass_vnp_v3_reach import phase2_build_delta_pool as P2B

    manifest = P2B.load_cache_manifest(manifest_path)
    w19a_p = P2B.verify_manifest_file(manifest, "w19a_neural_cache")
    w20c_p = P2B.verify_manifest_file(manifest, "w20c_neural_cache")
    cols = ["dataset", "molecule_id", "smiles", "in_3a", "in_3b"] + list(POINTWISE_COLS)
    w19a_df = pd.read_parquet(w19a_p, columns=cols)
    w20c_df = pd.read_parquet(w20c_p, columns=cols)
    P2B.verify_pointwise_cache_invariance(w19a_df, w20c_df, tol=0.0)

    key_cols = ["dataset", "molecule_id", "smiles"]
    w19a_keys = set(zip(w19a_df["dataset"].astype(str), w19a_df["molecule_id"].astype(str), w19a_df["smiles"].astype(str)))
    w20c_only_mask = [
        (str(d), str(m), str(s)) not in w19a_keys
        for d, m, s in zip(w20c_df["dataset"], w20c_df["molecule_id"], w20c_df["smiles"])
    ]
    w19a_part = w19a_df[key_cols + list(POINTWISE_COLS)].assign(_ref_source="w19a")
    w20c_part = w20c_df.loc[w20c_only_mask, key_cols + list(POINTWISE_COLS)].assign(_ref_source="w20c")
    ref_df = pd.concat([w19a_part, w20c_part], ignore_index=True)
    assert int(ref_df.duplicated(key_cols).sum()) == 0
    shas = {
        "w19a_neural_cache_sha256": manifest["files"]["w19a_neural_cache"]["sha256"],
        "w20c_neural_cache_sha256": manifest["files"]["w20c_neural_cache"]["sha256"],
    }
    return ref_df, shas


# ---------------------------------------------------------------------------
# Remote / Local GPU Delta Scoring Runner (`--score`)
# ---------------------------------------------------------------------------

def run_score_delta(
    pack_dir: Path,
    ckpt_dir: Path | None,
    out_dir: Path,
    *,
    delta_out_pq: Path,
    anacross_out_pq: Path,
    device: str = "auto",
    n_cpu: int | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    lib = _import_w19a_lib()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_str = ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    cpus = int(n_cpu or max(1, min(10, os.cpu_count() or 2)))
    ckpt_map = (
        {k: ckpt_dir / Path(v).name for k, v in lib.CKPT_REL_PATHS.items()}
        if ckpt_dir is not None
        else {k: INPUTS / v for k, v in lib.CKPT_REL_PATHS.items()}
    )
    log(f"[W23B Delta Score] device={dev_str} ({torch.cuda.get_device_name(0) if dev_str.startswith('cuda') else 'cpu'}), cpus={cpus}")

    delta_df = pd.read_parquet(pack_dir / "delta_pairs.parquet")
    full_df = pd.read_parquet(pack_dir / "full_top25_pairs.parquet")
    scans_df = pd.read_parquet(pack_dir / "up16_scans_dev23.parquet")

    # Stages 1-5 on `delta_pairs.parquet` ONLY (net-new pointwise + 10-mol parity overlap)
    d_layout = lib.build_pair_layout(delta_df, scans_df)
    log(
        f"[Stages 1-5 Delta Layout] {len(d_layout['active_mols']):,} mols, {d_layout['n_cands']:,} delta pairs, "
        f"{len(d_layout['uniq_smis']):,} unique SMILES, {d_layout['n_pairs']:,} (pair, scan) evals"
    )

    ps_e4 = lib.score_stage_ens4(d_layout, ckpt_map, out_dir, dev_str, cpus)
    rk_pooled = {
        k: lib.pool_per_scan_scores(ps_e4[k], d_layout["scans_df"], d_layout["mol_slices"], d_layout["n_cands"], lib.POOL_SPECS["ens4"])
        for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")
    }
    rk_mean = np.nanmean(np.stack([rk_pooled[k] for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")], axis=0), axis=0)
    del ps_e4
    gc.collect()

    ps_fw = lib.score_stage_flare_and_w13c1(d_layout, ckpt_map, out_dir, dev_str, cpus, mol_chunk_size=300)
    f1_p = lib.pool_per_scan_scores(ps_fw["flare_v1"], d_layout["scans_df"], d_layout["mol_slices"], d_layout["n_cands"], lib.POOL_SPECS["flare_v1"])
    f2_p = lib.pool_per_scan_scores(ps_fw["flare_v2"], d_layout["scans_df"], d_layout["mol_slices"], d_layout["n_cands"], lib.POOL_SPECS["flare_v2"])
    w13_h2_p = lib.pool_per_scan_scores(ps_fw["w13_h2"], d_layout["scans_df"], d_layout["mol_slices"], d_layout["n_cands"], lib.POOL_SPECS["w13c1"])
    w13_h1_p = lib.pool_per_scan_scores(ps_fw["w13_h1"], d_layout["scans_df"], d_layout["mol_slices"], d_layout["n_cands"], lib.POOL_SPECS["w13c1"])
    del ps_fw
    gc.collect()

    ps_g2 = lib.score_stage_glacier_v2(d_layout, ckpt_map, out_dir, dev_str, cpus, mol_chunk_size=1200)
    g2_hyb_p = lib.pool_per_scan_scores(ps_g2["g2_hybrid"], d_layout["scans_df"], d_layout["mol_slices"], d_layout["n_cands"], lib.POOL_SPECS["glacier"])
    g2_cos_p = lib.pool_per_scan_scores(ps_g2["g2_cos"], d_layout["scans_df"], d_layout["mol_slices"], d_layout["n_cands"], lib.POOL_SPECS["glacier"])
    g2_ent_p = lib.pool_per_scan_scores(ps_g2["g2_ent"], d_layout["scans_df"], d_layout["mol_slices"], d_layout["n_cands"], lib.POOL_SPECS["glacier"])
    del ps_g2
    gc.collect()

    if dev_str.startswith("cuda"):
        # Reset TF32 before FIORA so L4/Ada matches T4 FP32 parity cleanly (`<= 1e-4`)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    fiora_res = lib.score_stage_fiora_v2(d_layout, ckpt_map, out_dir, dev_str, cpus, batch_size=512)

    d_keep = [
        "dataset", "molecule_id", "smiles", "comp_key", "formula_key",
        "mol_idx", "full_cand_row_idx", "pw_cache_source", "in_pw_cache", "is_parity_mol",
    ]
    d_out = d_layout["cands_df"][d_keep].copy()
    d_out["rk_A"] = rk_pooled["rk_A"].astype(np.float32)
    d_out["rk_B"] = rk_pooled["rk_B"].astype(np.float32)
    d_out["rk_sim67"] = rk_pooled["rk_sim67"].astype(np.float32)
    d_out["rk_f30B"] = rk_pooled["rk_f30B"].astype(np.float32)
    d_out["rk_mean"] = rk_mean.astype(np.float32)
    d_out["g2_hybrid"] = g2_hyb_p.astype(np.float32)
    d_out["g2_cos"] = g2_cos_p.astype(np.float32)
    d_out["g2_ent"] = g2_ent_p.astype(np.float32)
    d_out["fiora_hybrid"] = fiora_res["fiora_hybrid"].astype(np.float32)
    d_out["fiora_entropy"] = fiora_res["fiora_entropy"].astype(np.float32)
    d_out["fiora_cosine"] = fiora_res["fiora_cosine"].astype(np.float32)
    d_out["fiora_n_spec"] = fiora_res["fiora_n_spec"].astype(np.int32)
    d_out["flare_v1"] = f1_p.astype(np.float32)
    d_out["flare_v2"] = f2_p.astype(np.float32)
    d_out["w13_h2"] = w13_h2_p.astype(np.float32)
    d_out["w13_h1"] = w13_h1_p.astype(np.float32)
    delta_out_pq.parent.mkdir(parents=True, exist_ok=True)
    d_out.to_parquet(delta_out_pq, index=False, compression="zstd")
    log(f"[Stages 1-5] Saved {delta_out_pq} ({len(d_out):,} rows, {delta_out_pq.stat().st_size / 1e6:.2f} MB)")

    # Stage 6: Complete-context strict condition-keyed F7-AnaCross (`in_3a` & `in_3b` with T<0.72)
    f_layout = lib.build_pair_layout(full_df, scans_df)
    log(f"[Stage 6 Full Layout] {len(f_layout['active_mols']):,} mols, {f_layout['n_cands']:,} full Top-25 pairs")
    ana_3a_p, ana_3a_info = lib.score_stage_anacross_bundle("anacross_3a", pack_dir, f_layout, ckpt_map, out_dir, dev_str)
    ana_3b_p, ana_3b_info = lib.score_stage_anacross_bundle("anacross_3b", pack_dir, f_layout, ckpt_map, out_dir, dev_str)
    if not ana_3a_info.get("skipped"):
        assert float(ana_3a_info.get("blind_max_abs", 1.0)) == 0.0, f"AnaCross 3a blind violation: {ana_3a_info}"
    if not ana_3b_info.get("skipped"):
        assert float(ana_3b_info.get("blind_max_abs", 1.0)) == 0.0, f"AnaCross 3b blind violation: {ana_3b_info}"
    assert len(ana_3a_p) == len(full_df) and len(ana_3b_p) == len(full_df)

    # Strict condition masking: NEVER emit finite anacross_3a on ~in_3a or anacross_3b on ~in_3b!
    c_in3a = f_layout["cands_df"]["in_3a"].astype(bool).to_numpy()
    c_in3b = f_layout["cands_df"]["in_3b"].astype(bool).to_numpy()
    ana_3a_clean = np.where(c_in3a, ana_3a_p.astype(np.float32), np.float32(np.nan))
    ana_3b_clean = np.where(c_in3b, ana_3b_p.astype(np.float32), np.float32(np.nan))

    a_out = f_layout["cands_df"][
        ["dataset", "molecule_id", "smiles", "comp_key", "formula_key", "mol_idx", "cand_row_idx", "in_3a", "in_3b"]
    ].copy()
    a_out["anacross_3a"] = ana_3a_clean
    a_out["anacross_3b"] = ana_3b_clean
    anacross_out_pq.parent.mkdir(parents=True, exist_ok=True)
    a_out.to_parquet(anacross_out_pq, index=False, compression="zstd")
    log(f"[Stage 6] Saved {anacross_out_pq} ({len(a_out):,} rows, {anacross_out_pq.stat().st_size / 1e6:.2f} MB)")

    meta = {
        "schema_version": "w23b_phase2_delta_score_meta/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": dev_str,
        "gpu": torch.cuda.get_device_name(0) if dev_str.startswith("cuda") else None,
        "n_delta_rows": int(len(d_out)),
        "n_delta_unique_smiles": int(len(d_layout["uniq_smis"])),
        "n_full_anacross_rows": int(len(a_out)),
        "anacross_3a": {k: v for k, v in ana_3a_info.items() if k != "per_scan_pot"},
        "anacross_3b": {k: v for k, v in ana_3b_info.items() if k != "per_scan_pot"},
        "delta_parquet": str(delta_out_pq),
        "delta_sha256": _sha256_file(delta_out_pq),
        "anacross_parquet": str(anacross_out_pq),
        "anacross_sha256": _sha256_file(anacross_out_pq),
        "total_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "phase2_delta_score_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    log(f"[W23B Delta Score] COMPLETE in {meta['total_seconds']}s")
    return meta


# ---------------------------------------------------------------------------
# Post-GPU Verification & Fail-Closed W19A/W20C Cache Merge (`--verify-and-merge`)
# ---------------------------------------------------------------------------

def verify_and_merge_scores(
    pack_dir: Path,
    delta_pq: Path,
    anacross_pq: Path,
    manifest_path: Path,
    final_out_pq: Path,
    *,
    parity_tol: float = 1e-4,
) -> dict[str, Any]:
    """Fail-closed post-GPU verification & merge:
      1. Verify SHA-256 of W19A & W20C neural caches against `phase2_cache_manifest.json`.
      2. Check 10-molecule T4-vs-T4 parity across ALL 16 pointwise columns vs W19A/W20C caches.
      3. Merge pointwise scores (`w19a`/`w20c` cache for cached rows, fresh GPU delta for net-new).
      4. Attach fresh full-slate `anacross_3a` (masked to `in_3a`) & `anacross_3b` (masked to `in_3b`);
         assert ZERO 3A->3B copy and ZERO finite values outside each condition mask!
    """
    t0 = time.time()
    lib = _import_w19a_lib()
    from pipeline.fiora_timstof.prod_scorer import blend_fiora_into_glacier_slot
    from pipeline.isomer_rank import scorers as rank_scorers

    ref_df, ref_shas = _load_verified_pointwise_reference(manifest_path)
    full_df = pd.read_parquet(pack_dir / "full_top25_pairs.parquet")
    delta_df = pd.read_parquet(delta_pq)
    ana_df = pd.read_parquet(anacross_pq)

    # 1. Exact 10-molecule parity check (T4-vs-T4) against SHA-256 verified W19A + W20C caches!
    par_new = delta_df[delta_df["in_pw_cache"].astype(bool) & delta_df["is_parity_mol"].astype(bool)].copy()
    assert len(par_new) > 0, "No 10-molecule parity rows found in delta_pointwise_scores.parquet!"
    key_cols = ["dataset", "molecule_id", "smiles"]
    par_cmp = par_new.merge(
        ref_df[key_cols + list(POINTWISE_COLS) + ["_ref_source"]],
        on=key_cols,
        how="inner",
        suffixes=("_new", "_ref"),
        validate="one_to_one",
    )
    assert len(par_cmp) == len(par_new), f"Parity merge mismatch: {len(par_cmp)} != {len(par_new)}"

    parity_checks: list[dict[str, Any]] = []
    fp16_tight_cols = {"flare_v1", "flare_v2", "w13_h2", "w13_h1"}
    g2_fp16_cols = {"g2_hybrid", "g2_cos", "g2_ent"}
    for col in POINTWISE_COLS:
        g = par_cmp[f"{col}_new"].to_numpy(dtype=np.float64)
        r = par_cmp[f"{col}_ref"].to_numpy(dtype=np.float64)
        fg, fr = np.isfinite(g), np.isfinite(r)
        nan_mis = int(np.sum(fg != fr))
        both = fg & fr
        max_abs = float(np.max(np.abs(g[both] - r[both]))) if both.any() else 0.0
        mean_abs = float(np.mean(np.abs(g[both] - r[both]))) if both.any() else 0.0
        pr = float(np.corrcoef(g[both], r[both])[0, 1]) if int(both.sum()) >= 2 and np.std(g[both]) > 1e-12 else 1.0
        if col in g2_fp16_cols:
            col_tol = max(5e-3, float(parity_tol))
            passed = (nan_mis == 0) and (max_abs <= col_tol) and (pr >= 0.9999)
        elif col in fp16_tight_cols:
            col_tol = max(5e-4, float(parity_tol))
            passed = (nan_mis == 0) and (max_abs <= col_tol) and (pr >= 0.9999)
        else:
            col_tol = float(parity_tol)
            passed = (nan_mis == 0) and (max_abs <= col_tol)
        parity_checks.append({
            "channel": col,
            "n_compared": int(both.sum()),
            "nan_mismatch": nan_mis,
            "max_abs_diff": max_abs,
            "mean_abs_diff": mean_abs,
            "pearson_r": round(pr, 8),
            "tol": col_tol,
            "passed": passed,
        })
        log(f"  [10-mol T4 Parity] {col:14s}: n={int(both.sum()):3d} nan_mis={nan_mis} max_abs={max_abs:.2e} r={pr:.6f} (tol={col_tol:.0e}) -> {'PASS' if passed else 'FAIL'}")

    all_parity_pass = all(c["passed"] for c in parity_checks)
    pre_rep = {
        "schema_version": "w23b_phase2_parity_merge/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **ref_shas,
        "n_parity_rows_checked": int(len(par_cmp)),
        "n_parity_rows_w19a": int((par_cmp["_ref_source"] == "w19a").sum()),
        "n_parity_rows_w20c_only": int((par_cmp["_ref_source"] == "w20c").sum()),
        "n_parity_mols": int(par_cmp[["dataset", "molecule_id"]].drop_duplicates().shape[0]),
        "parity_all_passed": all_parity_pass,
        "parity_checks": parity_checks,
    }
    (RES_DIR / "phase2_parity_merge_report.json").write_text(json.dumps(pre_rep, indent=2) + "\n", encoding="utf-8")
    assert all_parity_pass, f"10-molecule parity FAILED: {[c for c in parity_checks if not c['passed']]}"

    # 2. Merge pointwise scores (verified W19A/W20C caches for cached rows, fresh GPU delta for net-new)
    net_new_df = delta_df[~delta_df["in_pw_cache"].astype(bool)][key_cols + list(POINTWISE_COLS)].copy()
    cached_needed = full_df[full_df["in_pw_cache"].astype(bool)][key_cols].merge(
        ref_df[key_cols + list(POINTWISE_COLS)], on=key_cols, how="left", validate="one_to_one"
    )
    pw_all = pd.concat([cached_needed, net_new_df], ignore_index=True)

    # 3. Attach fresh full-slate AnaCross with strict condition masks (`0` 3A->3B leak!)
    merged = full_df.merge(pw_all, on=key_cols, how="left", validate="one_to_one").merge(
        ana_df[key_cols + ["anacross_3a", "anacross_3b"]], on=key_cols, how="left", validate="one_to_one"
    )
    assert len(merged) == len(full_df)
    assert int(merged["rk_mean"].isna().sum()) == 0, "Missing rk_mean after cache+delta merge!"

    in3a = merged["in_3a"].astype(bool).to_numpy()
    in3b = merged["in_3b"].astype(bool).to_numpy()
    a3a = np.where(in3a, merged["anacross_3a"].to_numpy(dtype=np.float32), np.float32(np.nan))
    a3b = np.where(in3b, merged["anacross_3b"].to_numpy(dtype=np.float32), np.float32(np.nan))
    merged["anacross_3a"] = a3a
    merged["anacross_3b"] = a3b

    assert int(np.isfinite(a3a[~in3a]).sum()) == 0, "LEAK: finite anacross_3a outside in_3a!"
    assert int(np.isfinite(a3b[~in3b]).sum()) == 0, "LEAK: finite anacross_3b outside in_3b!"
    ana3a_cov = float(np.isfinite(a3a[in3a]).mean()) if in3a.any() else 0.0
    ana3b_cov = float(np.isfinite(a3b[in3b]).mean()) if in3b.any() else 0.0
    assert ana3a_cov > 0.90, f"Low anacross_3a finite coverage inside in_3a: {ana3a_cov:.4f} <= 0.90!"
    assert ana3b_cov > 0.90, f"Low anacross_3b finite coverage inside in_3b: {ana3b_cov:.4f} <= 0.90!"
    both_fin = in3a & in3b & np.isfinite(a3a) & np.isfinite(a3b)
    frac_diff_3a_3b = float(np.mean(np.abs(a3a[both_fin] - a3b[both_fin]) > 1e-6)) if both_fin.any() else 0.0
    assert (not both_fin.any()) or (frac_diff_3a_3b > 0.05), (
        f"Suspiciously identical anacross_3a vs anacross_3b (frac_diff={frac_diff_3a_3b:.4f})!"
    )

    # 4. Recompute pool-level derived columns cleanly on complete full_top25_pairs
    mol_arr = merged["mol_idx"].to_numpy(dtype=np.int64)
    rk_zmean = rank_scorers.combine_checkpoint_cosines(
        [merged[k].to_numpy(dtype=np.float64) for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")],
        mol_arr,
        mode="zscore_mean",
    )
    n_mol_max = int(mol_arr.max()) + 1 if len(mol_arr) else 0
    g2_fiora_14, blend_stats = blend_fiora_into_glacier_slot(
        merged["g2_hybrid"].to_numpy(dtype=np.float64),
        merged["fiora_hybrid"].to_numpy(dtype=np.float64),
        mol_arr,
        np.arange(len(mol_arr), dtype=np.int64),
        n_mol_max,
        0.14,
        fill_na_k=True,
    )
    comb_v2_fiora = lib.compute_unshifted_combiner_v2(
        rk_zmean, g2_fiora_14, merged["flare_v1"].to_numpy(dtype=np.float64), merged["flare_v2"].to_numpy(dtype=np.float64)
    )
    merged["rk_zmean"] = rk_zmean.astype(np.float32)
    merged["g2_fiora_14"] = g2_fiora_14.astype(np.float32)
    merged["comb_v2_fiora"] = comb_v2_fiora.astype(np.float32)

    final_out_pq.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(final_out_pq, index=False, compression="zstd")
    rep = {
        **pre_rep,
        "n_full_rows": int(len(merged)),
        "n_cached_pointwise": int(len(cached_needed)),
        "n_net_new_from_gpu": int(len(net_new_df)),
        "anacross_3a_finite_coverage_in_3a": round(ana3a_cov, 5),
        "anacross_3b_finite_coverage_in_3b": round(ana3b_cov, 5),
        "anacross_3a_3b_overlap_frac_distinct": round(frac_diff_3a_3b, 5),
        "fiora_blend_stats": blend_stats,
        "output_parquet": str(final_out_pq),
        "output_sha256": _sha256_file(final_out_pq),
        "seconds": round(time.time() - t0, 2),
    }
    (RES_DIR / "phase2_parity_merge_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    log(f"MERGED & VERIFIED {final_out_pq} ({len(merged):,} rows, SHA={rep['output_sha256'][:16]}) in {rep['seconds']}s")
    return rep


# ---------------------------------------------------------------------------
# 0-CU Local CPU Parity Smoke (`--smoke-parity-local`)
# ---------------------------------------------------------------------------

def run_local_parity_smoke(pack_dir: Path, manifest_path: Path, n_mols: int = 2, n_cpu: int = 8) -> dict[str, Any]:
    """0-CU local CPU check: runs exact Stages 1-5 delta scorer on `n_mols` molecules from
    `parity_10mols` and verifies tight agreement against SHA-256 verified W19A/W20C caches!"""
    t0 = time.time()
    lib = _import_w19a_lib()
    ref_df, ref_shas = _load_verified_pointwise_reference(manifest_path)
    delta_df = pd.read_parquet(pack_dir / "delta_pairs.parquet")
    scans_df = pd.read_parquet(pack_dir / "up16_scans_dev23.parquet")

    par_all = delta_df[delta_df["in_pw_cache"].astype(bool) & delta_df["is_parity_mol"].astype(bool)].copy()
    mol_list = sorted(par_all[["dataset", "molecule_id"]].drop_duplicates().itertuples(index=False, name=None))
    counts = par_all.groupby(["dataset", "molecule_id"]).size().to_dict()
    mol_list.sort(key=lambda dm: (counts[dm], dm))
    picked = mol_list[: max(1, int(n_mols))]
    picked_set = set(picked)

    sub_d = par_all[[(str(d), str(m)) in picked_set for d, m in zip(par_all["dataset"], par_all["molecule_id"])]].copy()
    sub_d = sub_d.sort_values(["mol_idx", "cand_row_idx"], kind="mergesort").reset_index(drop=True)
    m_map = {int(m): i for i, m in enumerate(sorted(sub_d["mol_idx"].unique().tolist()))}
    sub_d["mol_idx"] = sub_d["mol_idx"].map(m_map).astype(np.int32)
    sub_d["cand_row_idx"] = np.arange(len(sub_d), dtype=np.int32)

    sub_sc = scans_df[[(str(d), str(m)) in picked_set for d, m in zip(scans_df["dataset"], scans_df["molecule_id"])]].copy()
    sub_sc["mol_idx"] = sub_sc["mol_idx"].map(m_map).astype(np.int32)
    sub_sc = sub_sc.sort_values(["mol_idx", "scan_idx"], kind="mergesort").reset_index(drop=True)
    sub_sc["scan_global_id"] = np.arange(len(sub_sc), dtype=np.int32)

    log(f"[Local Parity Smoke] Running Stages 1-5 on CPU for {len(picked)} parity mols ({len(sub_d)} pairs, {len(sub_sc)} scans)...")
    layout = lib.build_pair_layout(sub_d, sub_sc)
    ckpt_map = {k: INPUTS / v for k, v in lib.CKPT_REL_PATHS.items()}

    with tempfile.TemporaryDirectory(prefix="w23b_p2_smoke_") as td:
        tmp_out = Path(td)
        ps_e4 = lib.score_stage_ens4(layout, ckpt_map, tmp_out, "cpu", n_cpu)
        rk_p = {
            k: lib.pool_per_scan_scores(ps_e4[k], layout["scans_df"], layout["mol_slices"], layout["n_cands"], lib.POOL_SPECS["ens4"])
            for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")
        }
        ps_fw = lib.score_stage_flare_and_w13c1(layout, ckpt_map, tmp_out, "cpu", n_cpu, mol_chunk_size=10)
        f1_p = lib.pool_per_scan_scores(ps_fw["flare_v1"], layout["scans_df"], layout["mol_slices"], layout["n_cands"], lib.POOL_SPECS["flare_v1"])
        f2_p = lib.pool_per_scan_scores(ps_fw["flare_v2"], layout["scans_df"], layout["mol_slices"], layout["n_cands"], lib.POOL_SPECS["flare_v2"])
        h2_p = lib.pool_per_scan_scores(ps_fw["w13_h2"], layout["scans_df"], layout["mol_slices"], layout["n_cands"], lib.POOL_SPECS["w13c1"])
        h1_p = lib.pool_per_scan_scores(ps_fw["w13_h1"], layout["scans_df"], layout["mol_slices"], layout["n_cands"], lib.POOL_SPECS["w13c1"])
        ps_g2 = lib.score_stage_glacier_v2(layout, ckpt_map, tmp_out, "cpu", n_cpu, mol_chunk_size=10)
        g2_p = lib.pool_per_scan_scores(ps_g2["g2_hybrid"], layout["scans_df"], layout["mol_slices"], layout["n_cands"], lib.POOL_SPECS["glacier"])
        fi_r = lib.score_stage_fiora_v2(layout, ckpt_map, tmp_out, "cpu", n_cpu, batch_size=64)

    got_df = layout["cands_df"][["dataset", "molecule_id", "smiles"]].copy()
    for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B"):
        got_df[k] = rk_p[k]
    got_df["flare_v1"] = f1_p
    got_df["flare_v2"] = f2_p
    got_df["w13_h2"] = h2_p
    got_df["w13_h1"] = h1_p
    got_df["g2_hybrid"] = g2_p
    got_df["fiora_hybrid"] = fi_r["fiora_hybrid"]

    cmp = got_df.merge(ref_df, on=["dataset", "molecule_id", "smiles"], how="inner", suffixes=("_cpu", "_t4"), validate="one_to_one")
    assert len(cmp) == len(got_df)
    checks: list[dict[str, Any]] = []
    for col, tol, cpu_vs_gpu in (
        ("rk_A", 1e-4, False),
        ("rk_B", 1e-4, False),
        ("rk_sim67", 1e-4, False),
        ("rk_f30B", 1e-4, False),
        ("fiora_hybrid", 1e-4, False),
        ("flare_v1", 1e-4, False),
        ("flare_v2", 1e-4, False),
        ("g2_hybrid", 1.5e-3, True),
        ("w13_h2", 1.5e-3, True),
        ("w13_h1", 5e-2, True),
    ):
        g = cmp[f"{col}_cpu"].to_numpy(dtype=np.float64)
        r = cmp[f"{col}_t4"].to_numpy(dtype=np.float64)
        fg, fr = np.isfinite(g), np.isfinite(r)
        nan_mis = int(np.sum(fg != fr))
        both = fg & fr
        max_abs = float(np.max(np.abs(g[both] - r[both]))) if both.any() else 0.0
        mean_abs = float(np.mean(np.abs(g[both] - r[both]))) if both.any() else 0.0
        pr = float(np.corrcoef(g[both], r[both])[0, 1]) if int(both.sum()) >= 2 and np.std(g[both]) > 1e-12 else 1.0
        passed = (nan_mis == 0) and ((mean_abs < tol and pr > 0.999) if cpu_vs_gpu else (max_abs < tol))
        checks.append({
            "channel": col, "n": int(both.sum()), "nan_mismatch": nan_mis,
            "max_abs_diff": max_abs, "mean_abs_diff": mean_abs, "pearson_r": round(pr, 8), "passed": passed,
        })
        log(f"  [CPU vs Cached-T4] {col:14s}: n={int(both.sum()):2d} nan_mis={nan_mis} max_abs={max_abs:.2e} mean_abs={mean_abs:.2e} r={pr:.6f} -> {'PASS' if passed else 'FAIL'}")

    all_ok = all(c["passed"] for c in checks)
    rep = {
        "schema_version": "w23b_phase2_local_parity_smoke/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **ref_shas,
        "molecules": [{"dataset": d, "molecule_id": m} for d, m in picked],
        "n_pairs": int(len(got_df)),
        "all_passed": all_ok,
        "checks": checks,
        "seconds": round(time.time() - t0, 1),
    }
    (RES_DIR / "phase2_local_parity_smoke.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    assert all_ok, f"Local CPU parity smoke FAILED: {[c for c in checks if not c['passed']]}"
    log(f"[Local Parity Smoke] ALL PASSED in {rep['seconds']}s")
    return rep


# ---------------------------------------------------------------------------
# Colab Launcher (`-s w23b-mass-vnp-p2`, Explicit `finally: colab stop` Guard)
# ---------------------------------------------------------------------------

def _force_stop_colab_session(session: str, cfg_path: Path) -> None:
    """Belt-and-suspenders explicit `colab stop -s <session>` executed in outer `finally:`."""
    from pipeline.colab_client import build_stop_cmd

    cmd = build_stop_cmd(session, cfg_path)
    try:
        subprocess.run(cmd, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL, check=False)
        log(f"[finally] Issued explicit stop guard: {' '.join(cmd)}")
    except Exception as exc:
        log(f"[finally] Warning while stopping session {session}: {exc}")


def launch_colab(args: argparse.Namespace) -> dict[str, Any]:
    from pipeline.colab_client import (
        APPROX_CU_PER_HR,
        BUNDLE_INCLUDE_DIRS,
        BUNDLE_INCLUDE_FILES,
        MIN_CU_BALANCE_GUARD,
        build_code_tarball,
        build_usage_cmd,
        parse_colab_usage,
        session_config_path,
    )
    from pipeline.colab_job import read_cumulative_cu, run_colab_job

    lib = _import_w19a_lib()
    pack_dir = Path(args.pack_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = out_dir / "colab_meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    # Verify manifest before launching anything
    _load_verified_pointwise_reference(Path(args.cache_manifest))

    extra_files = (
        "pipeline/gpu_accel.py",
        "pipeline/evaluation/orthogonal_scorecard.py",
        "pipeline/evaluation/boardsim_ac_data.py",
    )
    extra_dirs = ("pipeline/fiora_timstof", "pipeline/subformula_ranker", "pipeline/orth_anacross")
    inc_files = tuple(dict.fromkeys((*BUNDLE_INCLUDE_FILES, *extra_files)))
    inc_dirs = tuple(dict.fromkeys((*BUNDLE_INCLUDE_DIRS, *extra_dirs)))
    chk_tar = out_dir / "code_w23b_check.tar.gz"
    build_code_tarball(chk_tar, root=ROOT, include_files=inc_files, include_dirs=inc_dirs)
    with tarfile.open(chk_tar, "r:gz") as tf:
        names = set(tf.getnames())
    for req in (
        "pipeline/gpu_accel.py",
        "pipeline/fiora_timstof/prod_scorer.py",
        "pipeline/subformula_ranker/scorer.py",
        "pipeline/orth_anacross/prod_scorer.py",
    ):
        assert req in names, f"Code tarball missing {req}!"
    chk_tar.unlink(missing_ok=True)

    data_tar = pack_dir / "phase2_delta_data.tar.gz"
    if not data_tar.is_file():
        raise FileNotFoundError(f"Run phase2_build_delta_pool.py first; missing {data_tar}")
    lib.assert_no_truth_columns_in_tarball(data_tar)

    w19a_lib_path = ROOT / "pipeline" / "results" / "w19a_mass_vnp" / "phase2_colab_score_top50.py"
    assert w19a_lib_path.is_file()
    uploads: list[tuple[Path, str]] = [
        (_HERE, "/content/phase2_colab_score_delta.py"),
        (w19a_lib_path, "/content/w19a_scorer_lib.py"),
        (data_tar, "/content/phase2_delta_data.tar.gz"),
    ]
    sha_checks = [
        f"echo {shlex.quote(_sha256_file(_HERE) + '  /content/phase2_colab_score_delta.py')} | sha256sum -c - || exit 91",
        f"echo {shlex.quote(_sha256_file(w19a_lib_path) + '  /content/w19a_scorer_lib.py')} | sha256sum -c - || exit 91",
        f"echo {shlex.quote(_sha256_file(data_tar) + '  /content/phase2_delta_data.tar.gz')} | sha256sum -c - || exit 91",
    ]
    remote_out = "/content/w23b_phase2_out"
    remote_delta_pq = "/content/delta_pointwise_scores.parquet"
    remote_ana_pq = "/content/full_top25_anacross_scores.parquet"

    need_ckpts: set[str] = set()
    resume_copies: list[str] = []
    for fn in STAGE_FILES:
        lp_s = out_dir / fn
        if lp_s.is_file() and lp_s.stat().st_size > 0:
            rp_s = f"/content/resume_{fn}"
            uploads.append((lp_s, rp_s))
            sha_checks.append(f"echo {shlex.quote(_sha256_file(lp_s) + '  ' + rp_s)} | sha256sum -c - || exit 93")
            resume_copies.append(f"cp {rp_s} {remote_out}/{fn}")
            log(f"[resume] Reusing local synced stage {fn} ({lp_s.stat().st_size / 1e6:.2f} MB)")
        else:
            need_ckpts.update(STAGE_CKPTS[fn])

    for k, rel in lib.CKPT_REL_PATHS.items():
        if k not in need_ckpts:
            continue
        lp = INPUTS / rel
        if not lp.is_file():
            raise FileNotFoundError(f"Missing checkpoint {k}: {lp}")
        rp = f"/content/{lp.name}"
        uploads.append((lp, rp))
        sha_checks.append(f"echo {shlex.quote(_sha256_file(lp) + '  ' + rp)} | sha256sum -c - || exit 92")

    resume_prefix = (" && ".join(resume_copies) + " && ") if resume_copies else ""
    remote_cmd = (
        "( set -euo pipefail; cd /content/code || exit 90; "
        f"mkdir -p /content/w23b_pack {remote_out} && "
        + " && ".join(sha_checks) + " && "
        + resume_prefix +
        "tar xzf /content/phase2_delta_data.tar.gz -C /content/w23b_pack && "
        "(python -c 'import rdkit' 2>/dev/null || pip install -q rdkit) && "
        f"PYTHONPATH=/content:/content/code python -u /content/phase2_colab_score_delta.py --score "
        f"--pack-dir /content/w23b_pack --ckpt-dir /content --out-dir {remote_out} "
        f"--delta-out-parquet {remote_delta_pq} --anacross-out-parquet {remote_ana_pq} --device cuda:0 )"
    )

    sync_files = [(f"{remote_out}/{fn}", out_dir / fn) for fn in STAGE_FILES]
    cap_cu = float(args.max_cu_budget)
    prior_cu = float(read_cumulative_cu(out_dir / "colab_cu_ledger.jsonl"))
    rate = float(APPROX_CU_PER_HR.get(args.gpu.upper(), 1.96))
    max_s = max(300, int(max(0.0, cap_cu - prior_cu - 0.3) / rate * 3600.0) - 180)
    t_gpu = min(int(args.timeout_seconds), max_s)

    fb_list = [g.strip() for g in str(getattr(args, "fallback_gpu", "") or "").split(",") if g.strip()]
    job_kw = dict(
        session=args.session,
        remote_cmd=remote_cmd,
        out_dir=out_dir,
        gpu=args.gpu,
        fallback_gpu=fb_list,
        timeout_seconds=t_gpu,
        max_cu_budget=cap_cu,
        hard_cumulative_cu_cap=cap_cu,
        startup_buffer_cu=0.3,
        max_active_sessions=6,
        extra_include_files=extra_files,
        extra_include_dirs=extra_dirs,
        upload_files=uploads,
        download_artifacts=[
            (remote_delta_pq, WORK_DIR / "delta_pointwise_scores.parquet"),
            (remote_ana_pq, WORK_DIR / "full_top25_anacross_scores.parquet"),
            (f"{remote_out}/phase2_delta_score_meta.json", out_dir / "phase2_delta_score_meta.json"),
        ] + sync_files,
        sync_checkpoints_during_poll=True,
        checkpoint_sync_paths=sync_files,
        checkpoint_sync_interval_seconds=300,
        stall_timeout_seconds=1200,
    )
    if args.dry_run:
        res = run_colab_job(**job_kw, dry_run=True)
        log(
            f"[dry-run] Validated Colab {args.gpu} delta job (session={args.session}, "
            f"uploads={len(uploads)}, timeout={t_gpu}s, cap={cap_cu} CU; 0.0 CU spent)"
        )
        return res

    cfg = session_config_path(args.session, meta_dir)
    ures = subprocess.run(build_usage_cmd(cfg), capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    uinfo = parse_colab_usage(ures.stdout)
    if uinfo.get("balance_cu") is None or float(uinfo["balance_cu"]) - MIN_CU_BALANCE_GUARD < cap_cu:
        raise RuntimeError(f"Insufficient CU balance: {uinfo}")
    try:
        return run_colab_job(**job_kw, dry_run=False)
    finally:
        # Guaranteed outer VM release even on keyboard interrupt or unexpected wrapper exception!
        _force_stop_colab_session(args.session, cfg)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke-parity-local", type=int, default=None, help="Run 0-CU local CPU parity smoke on N overlap mols")
    ap.add_argument("--score", "--remote", dest="score", action="store_true", default=False)
    ap.add_argument("--launch-colab", action="store_true", default=False)
    ap.add_argument("--dry-run", action="store_true", default=False)
    ap.add_argument("--verify-and-merge", action="store_true", default=False)
    ap.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK_DIR)
    ap.add_argument("--ckpt-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--cache-manifest", type=Path, default=DEFAULT_CACHE_MANIFEST)
    ap.add_argument("--delta-out-parquet", type=Path, default=WORK_DIR / "delta_pointwise_scores.parquet")
    ap.add_argument("--anacross-out-parquet", type=Path, default=WORK_DIR / "full_top25_anacross_scores.parquet")
    ap.add_argument("--final-merged-parquet", type=Path, default=WORK_DIR / "top25_neural_scores_dev23.parquet")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--n-cpu", type=int, default=8)
    ap.add_argument("-s", "--session", type=str, default="w23b-mass-vnp-p2")
    ap.add_argument("--gpu", type=str, default="T4")
    ap.add_argument("--fallback-gpu", type=str, default="")
    ap.add_argument("--max-cu-budget", type=float, default=3.5)
    ap.add_argument("--timeout-seconds", type=int, default=5400)
    args = ap.parse_args()

    if args.smoke_parity_local is not None:
        run_local_parity_smoke(args.pack_dir, args.cache_manifest, n_mols=int(args.smoke_parity_local), n_cpu=int(args.n_cpu))
        return 0
    if args.score:
        run_score_delta(
            args.pack_dir,
            args.ckpt_dir,
            args.out_dir,
            delta_out_pq=args.delta_out_parquet,
            anacross_out_pq=args.anacross_out_parquet,
            device=args.device,
            n_cpu=args.n_cpu,
        )
        return 0
    if args.verify_and_merge:
        verify_and_merge_scores(
            args.pack_dir,
            args.delta_out_parquet,
            args.anacross_out_parquet,
            args.cache_manifest,
            args.final_merged_parquet,
        )
        return 0
    if args.launch_colab:
        launch_colab(args)
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
