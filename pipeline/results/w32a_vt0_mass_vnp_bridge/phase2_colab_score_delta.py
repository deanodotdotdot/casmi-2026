#!/usr/bin/env python3
"""Wave 32A Phase 2 — Step 3: Option-A Local CPU `ens4` Pre-Scorer, Local 1-Mol Stages 1–5
CPU Parity Smoke, Colab `T4` GPU Delta Scorer (`-s w32a-clean-lp-p2`, `--gpu T4`,
timeout `<= 3600s`, budget cap `<= 2.0 CU`, guaranteed `colab stop -s w32a-clean-lp-p2` in
`try/finally` — NEVER touching Wave 31A's active L4!), and Fail-Closed 6-Cache Merger
(`W19A + W20C + W23B + W24B + W26B + W30A`, `0` 3A->3B AnaCross leak).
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

WORK_DIR = OUT / "w32a_vt0_mass_vnp_bridge"
DEFAULT_PACK_DIR = WORK_DIR / "phase2_pack"
DEFAULT_OUT_DIR = WORK_DIR / "phase2_out"
RES_DIR = _HERE.parent if len(_HERE.parents) > 3 else Path.cwd()
DEFAULT_CACHE_MANIFEST = RES_DIR / "phase2_cache_manifest.json"

POINTWISE_COLS: tuple[str, ...] = (
    "rk_A", "rk_B", "rk_sim67", "rk_f30B", "rk_mean",
    "g2_hybrid", "g2_cos", "g2_ent",
    "fiora_hybrid", "fiora_entropy", "fiora_cosine", "fiora_n_spec",
    "flare_v1", "flare_v2", "w13_h2", "w13_h1",
)

W24B_EXACT_SCHEMA_COLS: tuple[str, ...] = (
    "dataset", "molecule_id", "smiles", "comp_key", "formula_key",
    "in_3a", "in_3b", "in_base", "mol_idx", "cand_row_idx",
    "pw_cache_source", "in_pw_cache",
    "has_cached_anacross_3a", "has_cached_anacross_3b",
    "anacross_3a_miss", "anacross_3b_miss",
    "anacross_3a_only_backfill", "anacross_3b_only_backfill",
    "needs_anacross_3a_gpu", "needs_anacross_3b_gpu",
    "is_parity_mol", "in_delta_pass",
    "rk_A", "rk_B", "rk_sim67", "rk_f30B", "rk_mean",
    "g2_hybrid", "g2_cos", "g2_ent",
    "fiora_hybrid", "fiora_entropy", "fiora_cosine", "fiora_n_spec",
    "flare_v1", "flare_v2", "w13_h2", "w13_h1",
    "anacross_3a", "anacross_3b",
    "rk_zmean", "g2_fiora_14", "comb_v2_fiora",
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _import_w19a_lib():
    try:
        import w19a_scorer_lib as lib  # type: ignore[import-not-found]
        return lib
    except ImportError:
        from pipeline.results.w19a_mass_vnp import phase2_colab_score_top50 as lib
        return lib


def _detect_slates(full_df: pd.DataFrame) -> list[tuple[str, str]]:
    slates: list[tuple[str, str]] = []
    for pfx in ("t400", "all"):
        if f"in_{pfx}_3a" in full_df.columns:
            slates.append((f"anacross_{pfx}_3a", f"in_{pfx}_3a"))
            slates.append((f"anacross_{pfx}_3b", f"in_{pfx}_3b"))
    assert slates, f"No known arm columns in full_union_top25_pairs.parquet: {list(full_df.columns)}"
    return slates


def _stage_files_and_ckpts(slates: list[tuple[str, str]]) -> tuple[tuple[str, ...], dict[str, tuple[str, ...]]]:
    base_files = [
        "per_scan_ens4.parquet",
        "per_scan_flare.parquet",
        "per_scan_w13c1.parquet",
        "per_scan_glacier_v2.parquet",
        "fiora_v2_cand.parquet",
    ]
    ckpts: dict[str, tuple[str, ...]] = {
        "per_scan_ens4.parquet": ("rk_A", "rk_B", "rk_sim67", "rk_f30B"),
        "per_scan_flare.parquet": ("flare_v1", "flare_v2"),
        "per_scan_w13c1.parquet": ("w13c1",),
        "per_scan_glacier_v2.parquet": ("glacier_pos", "glacier_neg"),
        "fiora_v2_cand.parquet": ("fiora_v2",),
    }
    for tag, _ in slates:
        fn = f"{tag}_pooled.parquet"
        base_files.append(fn)
        ckpts[fn] = ("anacross_1", "anacross_2")
    return tuple(base_files), ckpts


def _load_verified_pointwise_reference_6way(manifest_path: Path) -> tuple[pd.DataFrame, dict[str, str]]:
    """Load fail-closed SHA-256 verified W19A..W30A 6 neural caches, assert 15-pair `0.000e+00`
    invariance, and combine into one unified pointwise reference."""
    from pipeline.results.w30a_u3_clean_np_rxns import phase2_build_delta_pack as W30A_P2B
    from pipeline.results.w32a_vt0_mass_vnp_bridge import phase2_build_delta_pack as P2B

    manifest = P2B.load_cache_manifest(manifest_path)
    cols = ["dataset", "molecule_id", "smiles", "in_3a", "in_3b"] + list(POINTWISE_COLS)
    named: list[tuple[str, pd.DataFrame]] = []
    shas: dict[str, str] = {}
    for src_name, mkey in P2B.CACHE_ORDER_6:
        p = P2B.verify_manifest_file(manifest, mkey)
        shas[f"{mkey}_sha256"] = manifest["files"][mkey]["sha256"]
        named.append((src_name, pd.read_parquet(p, columns=cols)))

    for i in range(len(named)):
        for j in range(i + 1, len(named)):
            W30A_P2B.verify_pointwise_pair_invariance(named[i][1], named[j][1], name_a=named[i][0], name_b=named[j][0], tol=0.0)

    key_cols = ["dataset", "molecule_id", "smiles"]
    seen: set[tuple[str, str, str]] = set()
    parts: list[pd.DataFrame] = []
    for src_name, df_s in named:
        keep_mask: list[bool] = []
        for d, m, s in zip(df_s["dataset"].astype(str), df_s["molecule_id"].astype(str), df_s["smiles"].astype(str)):
            k = (d, m, s)
            if k in seen:
                keep_mask.append(False)
            else:
                seen.add(k)
                keep_mask.append(True)
        parts.append(df_s.loc[keep_mask, key_cols + list(POINTWISE_COLS)].assign(_ref_source=src_name))
    ref_df = pd.concat(parts, ignore_index=True)
    assert int(ref_df.duplicated(key_cols).sum()) == 0
    return ref_df, shas


def prescore_ens4_local(
    pack_dir: Path,
    out_dir: Path,
    manifest_path: Path,
    *,
    n_cpu: int = 4,
    tol: float = 1e-5,
) -> dict[str, Any]:
    """Option A fast-upload (0.0 CU): Pre-score Stage-1 `ens4` locally on CPU and hard-verify
    `max_abs <= 1e-5` on all 10-mol parity overlap rows across ALL 6 caches before Colab launch!"""
    t0 = time.time()
    lib = _import_w19a_lib()
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_df, ref_shas = _load_verified_pointwise_reference_6way(manifest_path)

    delta_df = pd.read_parquet(pack_dir / "delta_pairs.parquet")
    scans_df = pd.read_parquet(pack_dir / "up16_scans_dev23.parquet")
    d_layout = lib.build_pair_layout(delta_df, scans_df)
    ckpt_map = {k: INPUTS / v for k, v in lib.CKPT_REL_PATHS.items()}

    log(
        f"[Option-A Local ens4 Pre-Score] {len(d_layout['active_mols']):,} mols, "
        f"{d_layout['n_cands']:,} delta pairs, {len(d_layout['uniq_smis']):,} unique SMILES, "
        f"{d_layout['n_pairs']:,} (pair, scan) evals on {n_cpu} CPUs..."
    )
    ps_e4 = lib.score_stage_ens4(d_layout, ckpt_map, out_dir, "cpu", int(n_cpu))
    rk_pooled = {
        k: lib.pool_per_scan_scores(ps_e4[k], d_layout["scans_df"], d_layout["mol_slices"], d_layout["n_cands"], lib.POOL_SPECS["ens4"])
        for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")
    }
    rk_pooled["rk_mean"] = np.nanmean(
        np.stack([rk_pooled[k] for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")], axis=0), axis=0
    )

    got = d_layout["cands_df"][["dataset", "molecule_id", "smiles", "in_pw_cache", "is_parity_mol"]].copy()
    for k, v in rk_pooled.items():
        got[k] = v.astype(np.float32)

    par_new = got[got["in_pw_cache"].astype(bool) & got["is_parity_mol"].astype(bool)].copy()
    key_cols = ["dataset", "molecule_id", "smiles"]
    par_cmp = par_new.merge(
        ref_df[key_cols + ["rk_A", "rk_B", "rk_sim67", "rk_f30B", "rk_mean", "_ref_source"]],
        on=key_cols, how="inner", suffixes=("_cpu", "_ref"), validate="one_to_one",
    )
    assert len(par_cmp) == len(par_new) and len(par_cmp) > 0

    checks: list[dict[str, Any]] = []
    for col in ("rk_A", "rk_B", "rk_sim67", "rk_f30B", "rk_mean"):
        g = par_cmp[f"{col}_cpu"].to_numpy(dtype=np.float64)
        r = par_cmp[f"{col}_ref"].to_numpy(dtype=np.float64)
        fg, fr = np.isfinite(g), np.isfinite(r)
        nm = int(np.sum(fg != fr))
        both = fg & fr
        diff_v = np.abs(g[both] - r[both])
        max_abs = float(np.max(diff_v)) if len(diff_v) else 0.0
        mean_abs = float(np.mean(diff_v)) if len(diff_v) else 0.0
        pr = float(np.corrcoef(g[both], r[both])[0, 1]) if int(both.sum()) >= 2 else 1.0
        passed = (nm == 0) and (max_abs <= float(tol)) and (pr >= 0.999999)
        checks.append({
            "channel": col, "n_compared": int(both.sum()), "nan_mismatch": nm,
            "max_abs_diff": max_abs, "mean_abs_diff": mean_abs, "pearson_r": round(pr, 9),
            "tol": float(tol), "passed": passed,
        })
        log(f"  [Local CPU ens4 vs Cached GPU Parity] {col:10s}: n={int(both.sum()):3d} nan_mis={nm} max_abs={max_abs:.2e} r={pr:.8f} -> {'PASS' if passed else 'FAIL'}")

    all_ok = all(c["passed"] for c in checks)
    assert all_ok, f"Local CPU ens4 parity FAILED: {[c for c in checks if not c['passed']]}"

    ens4_pq = out_dir / "per_scan_ens4.parquet"
    skipped_bytes = sum((INPUTS / lib.CKPT_REL_PATHS[k]).stat().st_size for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B"))
    rep = {
        "schema_version": "w32a_phase2_local_ens4_prescore/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **ref_shas,
        "per_scan_ens4_parquet": str(ens4_pq),
        "per_scan_ens4_bytes": int(ens4_pq.stat().st_size),
        "per_scan_ens4_sha256": _sha256_file(ens4_pq),
        "n_delta_pairs": int(d_layout["n_cands"]),
        "n_delta_unique_smiles": int(len(d_layout["uniq_smis"])),
        "n_pair_scan_rows": int(d_layout["n_pairs"]),
        "n_parity_rows_checked": int(len(par_cmp)),
        "n_parity_rows_by_source": {s: int((par_cmp["_ref_source"] == s).sum()) for s in ("w19a", "w20c", "w23b", "w24b", "w26b", "w30a")},
        "upload_bytes_saved_ens4_ckpts": int(skipped_bytes),
        "upload_mib_saved_ens4_ckpts": round(skipped_bytes / (1024 * 1024), 2),
        "all_passed": all_ok,
        "checks": checks,
        "seconds": round(time.time() - t0, 1),
    }
    (RES_DIR / "phase2_local_ens4_prescore_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    log(f"[Option-A Local ens4 Pre-Score] ALL 5/5 PASSED (max_abs <= {tol:.0e}) in {rep['seconds']}s | Saved {rep['upload_mib_saved_ens4_ckpts']} MiB upload")
    return rep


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
    log(f"[W32A Delta Score] device={dev_str} ({torch.cuda.get_device_name(0) if dev_str.startswith('cuda') else 'cpu'}), cpus={cpus}")

    delta_df = pd.read_parquet(pack_dir / "delta_pairs.parquet")
    full_df = pd.read_parquet(pack_dir / "full_union_top25_pairs.parquet")
    scans_df = pd.read_parquet(pack_dir / "up16_scans_dev23.parquet")
    slates = _detect_slates(full_df)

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
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    fiora_res = lib.score_stage_fiora_v2(d_layout, ckpt_map, out_dir, dev_str, cpus, batch_size=512)

    d_keep = [
        "dataset", "molecule_id", "smiles", "comp_key", "formula_key",
        "mol_idx", "full_cand_row_idx", "pw_cache_source", "in_pw_cache", "is_parity_mol",
    ]
    d_out = d_layout["cands_df"][d_keep].copy()
    for col, arr in (
        ("rk_A", rk_pooled["rk_A"]), ("rk_B", rk_pooled["rk_B"]),
        ("rk_sim67", rk_pooled["rk_sim67"]), ("rk_f30B", rk_pooled["rk_f30B"]), ("rk_mean", rk_mean),
        ("g2_hybrid", g2_hyb_p), ("g2_cos", g2_cos_p), ("g2_ent", g2_ent_p),
        ("fiora_hybrid", fiora_res["fiora_hybrid"]), ("fiora_entropy", fiora_res["fiora_entropy"]),
        ("fiora_cosine", fiora_res["fiora_cosine"]),
        ("flare_v1", f1_p), ("flare_v2", f2_p), ("w13_h2", w13_h2_p), ("w13_h1", w13_h1_p),
    ):
        d_out[col] = arr.astype(np.float32)
    d_out["fiora_n_spec"] = fiora_res["fiora_n_spec"].astype(np.int32)
    delta_out_pq.parent.mkdir(parents=True, exist_ok=True)
    d_out.to_parquet(delta_out_pq, index=False, compression="zstd")
    log(f"[Stages 1-5] Saved {delta_out_pq} ({len(d_out):,} rows)")

    # Stage 6: Fresh full-slate condition-keyed F7-AnaCross for ALL packed arms!
    f_layout = lib.build_pair_layout(full_df, scans_df)
    a_cols = ["dataset", "molecule_id", "smiles", "comp_key", "formula_key", "mol_idx", "cand_row_idx"] + [cc for _, cc in slates]
    a_out = f_layout["cands_df"][a_cols].copy()
    ana_infos: dict[str, Any] = {}
    for tag, cond_col in slates:
        ap_v, a_info = lib.score_stage_anacross_bundle(tag, pack_dir, f_layout, ckpt_map, out_dir, dev_str)
        if not a_info.get("skipped"):
            assert float(a_info.get("blind_max_abs", 1.0)) == 0.0, f"{tag} blind violation: {a_info}"
        assert len(ap_v) == len(full_df)
        mask_c = f_layout["cands_df"][cond_col].astype(bool).to_numpy()
        a_out[tag] = np.where(mask_c, ap_v.astype(np.float32), np.float32(np.nan))
        ana_infos[tag] = {k: v for k, v in a_info.items() if k != "per_scan_pot"}

    anacross_out_pq.parent.mkdir(parents=True, exist_ok=True)
    a_out.to_parquet(anacross_out_pq, index=False, compression="zstd")
    log(f"[Stage 6] Saved {anacross_out_pq} ({len(a_out):,} rows)")

    meta = {
        "schema_version": "w32a_phase2_delta_score_meta/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": dev_str,
        "gpu": torch.cuda.get_device_name(0) if dev_str.startswith("cuda") else None,
        "n_delta_rows": int(len(d_out)),
        "n_delta_unique_smiles": int(len(d_layout["uniq_smis"])),
        "n_full_anacross_rows": int(len(a_out)),
        "anacross": ana_infos,
        "delta_parquet": str(delta_out_pq),
        "delta_sha256": _sha256_file(delta_out_pq),
        "anacross_parquet": str(anacross_out_pq),
        "anacross_sha256": _sha256_file(anacross_out_pq),
        "total_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "phase2_delta_score_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    log(f"[W32A Delta Score] COMPLETE in {meta['total_seconds']}s")
    return meta


def verify_and_merge_scores(
    pack_dir: Path,
    delta_pq: Path,
    anacross_pq: Path,
    manifest_path: Path,
    union_out_pq: Path,
    *,
    meta_json: Path | None = None,
    parity_tol: float = 1e-4,
) -> dict[str, Any]:
    t0 = time.time()
    lib = _import_w19a_lib()
    from pipeline.fiora_timstof.prod_scorer import blend_fiora_into_glacier_slot
    from pipeline.isomer_rank import scorers as rank_scorers
    from pipeline.results.w30a_u3_clean_np_rxns import phase2_colab_score_delta as W30A_P2S

    run_gpu = "T4"
    if meta_json is not None and meta_json.is_file():
        run_gpu = str(json.loads(meta_json.read_text(encoding="utf-8")).get("gpu") or "T4")
    is_t4_run = "T4" in run_gpu.upper()

    ref_df, ref_shas = _load_verified_pointwise_reference_6way(manifest_path)
    full_df = pd.read_parquet(pack_dir / "full_union_top25_pairs.parquet")
    delta_df = pd.read_parquet(delta_pq)
    ana_df = pd.read_parquet(anacross_pq)
    slates = _detect_slates(full_df)

    par_new = delta_df[delta_df["in_pw_cache"].astype(bool) & delta_df["is_parity_mol"].astype(bool)].copy()
    assert len(par_new) > 0
    key_cols = ["dataset", "molecule_id", "smiles"]
    par_cmp = par_new.merge(
        ref_df[key_cols + list(POINTWISE_COLS) + ["_ref_source"]],
        on=key_cols, how="inner", suffixes=("_new", "_ref"), validate="one_to_one",
    )
    assert len(par_cmp) == len(par_new)

    t4_mask = par_cmp["_ref_source"].isin(["w19a", "w20c", "w23b", "w24b", "w30a"])
    l4_mask = par_cmp["_ref_source"] == "w26b"
    checks_t4 = W30A_P2S._eval_parity_subset(par_cmp.loc[t4_mask], cross_arch=(not is_t4_run), parity_tol=parity_tol, label="T4_caches_5")
    checks_l4 = W30A_P2S._eval_parity_subset(par_cmp.loc[l4_mask], cross_arch=is_t4_run, parity_tol=parity_tol, label="w26b_L4_only") if bool(l4_mask.any()) else []
    checks_all = W30A_P2S._eval_parity_subset(par_cmp, cross_arch=True, parity_tol=parity_tol, label="ALL_6_caches")

    all_parity_pass = all(c["passed"] for c in checks_t4) and all(c["passed"] for c in checks_l4) and all(c["passed"] for c in checks_all)
    pre_rep = {
        "schema_version": "w32a_phase2_parity_merge/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_gpu": run_gpu,
        **ref_shas,
        "n_parity_rows_checked": int(len(par_cmp)),
        "n_parity_rows_by_source": {s: int((par_cmp["_ref_source"] == s).sum()) for s in ("w19a", "w20c", "w23b", "w24b", "w26b", "w30a")},
        "n_parity_mols": int(par_cmp[["dataset", "molecule_id"]].drop_duplicates().shape[0]),
        "parity_all_passed": all_parity_pass,
        "parity_checks": checks_all,
        "parity_checks_t4_caches": checks_t4,
        "parity_checks_w26b_l4_cache": checks_l4,
    }
    (RES_DIR / "phase2_parity_merge_report.json").write_text(json.dumps(pre_rep, indent=2) + "\n", encoding="utf-8")
    assert all_parity_pass, "10-molecule parity FAILED!"

    net_new_df = delta_df[~delta_df["in_pw_cache"].astype(bool)][key_cols + list(POINTWISE_COLS)].copy()
    cached_needed = full_df[full_df["in_pw_cache"].astype(bool)][key_cols].merge(
        ref_df[key_cols + list(POINTWISE_COLS)], on=key_cols, how="left", validate="one_to_one"
    )
    pw_all = pd.concat([cached_needed, net_new_df], ignore_index=True)

    ana_cols = [tag for tag, _ in slates]
    merged = full_df.merge(pw_all, on=key_cols, how="left", validate="one_to_one").merge(
        ana_df[key_cols + ana_cols], on=key_cols, how="left", validate="one_to_one"
    )
    assert len(merged) == len(full_df) and int(merged["rk_mean"].isna().sum()) == 0

    ana_cov: dict[str, float] = {}
    for tag, cond_col in slates:
        in_m = merged[cond_col].astype(bool).to_numpy()
        av = np.where(in_m, merged[tag].to_numpy(dtype=np.float32), np.float32(np.nan))
        merged[tag] = av
        assert int(np.isfinite(av[~in_m]).sum()) == 0
        cov = float(np.isfinite(av[in_m]).mean()) if in_m.any() else 0.0
        assert cov > 0.90
        ana_cov[tag] = round(cov, 5)

    union_out_pq.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(union_out_pq, index=False, compression="zstd")

    arm_outputs: dict[str, Any] = {}
    for pfx, arm_name, out_pq in (
        ("t400", "clean_lp_top400", WORK_DIR / "top25_clean_lp_top400_neural_scores_dev23.parquet"),
        ("all", "clean_lp_all", WORK_DIR / "top25_clean_lp_all_neural_scores_dev23.parquet"),
    ):
        if f"in_{pfx}_3a" not in merged.columns:
            continue
        arm_outputs[arm_name] = W30A_P2S._build_per_champion_neural_parquet(
            merged, tag_prefix=pfx, out_pq=out_pq, lib=lib,
            rank_scorers=rank_scorers, blend_fiora_into_glacier_slot=blend_fiora_into_glacier_slot,
        )

    rep = {
        **pre_rep,
        "n_full_union_rows": int(len(merged)),
        "n_cached_pointwise": int(len(cached_needed)),
        "n_net_new_from_gpu": int(len(net_new_df)),
        "anacross_finite_coverage": ana_cov,
        "union_output_parquet": str(union_out_pq),
        "union_output_sha256": _sha256_file(union_out_pq),
        "arms": arm_outputs,
        "seconds": round(time.time() - t0, 2),
    }
    (RES_DIR / "phase2_parity_merge_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    log(f"MERGED & VERIFIED {list(arm_outputs)} in {rep['seconds']}s")
    return rep


def run_local_parity_smoke(pack_dir: Path, manifest_path: Path, n_mols: int = 1, n_cpu: int = 4) -> dict[str, Any]:
    t0 = time.time()
    lib = _import_w19a_lib()
    ref_df, ref_shas = _load_verified_pointwise_reference_6way(manifest_path)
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

    log(f"[Local Parity Smoke] Running Stages 1-5 on CPU for {len(picked)} parity mol ({len(sub_d)} pairs, {len(sub_sc)} scans, cpus={n_cpu})...")
    layout = lib.build_pair_layout(sub_d, sub_sc)
    ckpt_map = {k: INPUTS / v for k, v in lib.CKPT_REL_PATHS.items()}

    with tempfile.TemporaryDirectory(prefix="w32a_p2_smoke_") as td:
        tmp_out = Path(td)
        ps_e4 = lib.score_stage_ens4(layout, ckpt_map, tmp_out, "cpu", n_cpu)
        rk_p = {k: lib.pool_per_scan_scores(ps_e4[k], layout["scans_df"], layout["mol_slices"], layout["n_cands"], lib.POOL_SPECS["ens4"]) for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")}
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
    got_df["flare_v1"] = f1_p; got_df["flare_v2"] = f2_p
    got_df["w13_h2"] = h2_p; got_df["w13_h1"] = h1_p
    got_df["g2_hybrid"] = g2_p; got_df["fiora_hybrid"] = fi_r["fiora_hybrid"]

    cmp = got_df.merge(ref_df, on=["dataset", "molecule_id", "smiles"], how="inner", suffixes=("_cpu", "_ref"), validate="one_to_one")
    assert len(cmp) == len(got_df)
    checks: list[dict[str, Any]] = []
    for col, tol, cpu_vs_gpu in (
        ("rk_A", 1e-4, False), ("rk_B", 1e-4, False), ("rk_sim67", 1e-4, False), ("rk_f30B", 1e-4, False),
        ("fiora_hybrid", 1e-4, True), ("flare_v1", 5e-4, True), ("flare_v2", 5e-4, True),
        ("g2_hybrid", 1.5e-3, True), ("w13_h2", 1.5e-3, True), ("w13_h1", 5e-2, True),
    ):
        g = cmp[f"{col}_cpu"].to_numpy(dtype=np.float64)
        r = cmp[f"{col}_ref"].to_numpy(dtype=np.float64)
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
        log(f"  [CPU vs Cached-GPU] {col:14s}: n={int(both.sum()):2d} nan_mis={nan_mis} max_abs={max_abs:.2e} r={pr:.6f} -> {'PASS' if passed else 'FAIL'}")

    all_ok = all(c["passed"] for c in checks)
    rep = {
        "schema_version": "w32a_phase2_local_parity_smoke/v1",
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
    log(f"[Local Parity Smoke] ALL 10/10 PASSED in {rep['seconds']}s")
    return rep


def _force_stop_colab_session(session: str, cfg_path: Path) -> None:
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

    # Hard safety guards: named T4 session, timeout <= 3600s, CU cap <= 2.0
    assert args.session == "w32a-clean-lp-p2", f"Unexpected session name: {args.session}"
    assert args.gpu.upper() == "T4", f"Phase 2 must use T4 (never touching Wave 31A L4), got {args.gpu}"
    assert int(args.timeout_seconds) <= 3600, f"timeout_seconds must be <= 3600, got {args.timeout_seconds}"
    assert float(args.max_cu_budget) <= 2.0, f"max_cu_budget must be <= 2.0, got {args.max_cu_budget}"

    lib = _import_w19a_lib()
    pack_dir = Path(args.pack_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = out_dir / "colab_meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    _load_verified_pointwise_reference_6way(Path(args.cache_manifest))
    full_df = pd.read_parquet(pack_dir / "full_union_top25_pairs.parquet")
    slates = _detect_slates(full_df)
    stage_files, stage_ckpts = _stage_files_and_ckpts(slates)

    extra_files = (
        "pipeline/gpu_accel.py",
        "pipeline/evaluation/orthogonal_scorecard.py",
        "pipeline/evaluation/boardsim_ac_data.py",
    )
    extra_dirs = ("pipeline/fiora_timstof", "pipeline/subformula_ranker", "pipeline/orth_anacross")
    inc_files = tuple(dict.fromkeys((*BUNDLE_INCLUDE_FILES, *extra_files)))
    inc_dirs = tuple(dict.fromkeys((*BUNDLE_INCLUDE_DIRS, *extra_dirs)))
    chk_tar = out_dir / "code_w32a_check.tar.gz"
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
        raise FileNotFoundError(f"Run phase2_build_delta_pack.py first; missing {data_tar}")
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
    remote_out = "/content/w32a_phase2_out"
    remote_delta_pq = "/content/delta_pointwise_scores.parquet"
    remote_ana_pq = "/content/full_union_anacross_scores.parquet"

    need_ckpts: set[str] = set()
    resume_copies: list[str] = []
    for fn in stage_files:
        lp_s = out_dir / fn
        if lp_s.is_file() and lp_s.stat().st_size > 0:
            rp_s = f"/content/resume_{fn}"
            uploads.append((lp_s, rp_s))
            sha_checks.append(f"echo {shlex.quote(_sha256_file(lp_s) + '  ' + rp_s)} | sha256sum -c - || exit 93")
            resume_copies.append(f"cp {rp_s} {remote_out}/{fn}")
        else:
            need_ckpts.update(stage_ckpts[fn])

    for k, rel in lib.CKPT_REL_PATHS.items():
        if k not in need_ckpts:
            continue
        lp = INPUTS / rel
        if not lp.is_file():
            raise FileNotFoundError(f"Missing checkpoint {k}: {lp}")
        rp = f"/content/{lp.name}"
        uploads.append((lp, rp))
        sha_checks.append(f"echo {shlex.quote(_sha256_file(lp) + '  ' + rp)} | sha256sum -c - || exit 92")

    total_upload_bytes = sum(lp.stat().st_size for lp, _ in uploads)
    resume_prefix = (" && ".join(resume_copies) + " && ") if resume_copies else ""
    remote_cmd = (
        "( set -euo pipefail; cd /content/code || exit 90; "
        f"mkdir -p /content/w32a_pack {remote_out} && "
        + " && ".join(sha_checks) + " && "
        + resume_prefix +
        "tar xzf /content/phase2_delta_data.tar.gz -C /content/w32a_pack && "
        "(python -c 'import rdkit' 2>/dev/null || pip install -q rdkit) && "
        f"PYTHONPATH=/content:/content/code python -u /content/phase2_colab_score_delta.py --score "
        f"--pack-dir /content/w32a_pack --ckpt-dir /content --out-dir {remote_out} "
        f"--delta-out-parquet {remote_delta_pq} --anacross-out-parquet {remote_ana_pq} --device cuda:0 )"
    )

    sync_files = [(f"{remote_out}/{fn}", out_dir / fn) for fn in stage_files]
    cap_cu = float(args.max_cu_budget)
    prior_cu = float(read_cumulative_cu(out_dir / "colab_cu_ledger.jsonl"))
    rate = float(APPROX_CU_PER_HR.get(args.gpu.upper(), 1.96))
    max_s = max(300, int(max(0.0, cap_cu - prior_cu - 0.3) / rate * 3600.0) - 180)
    t_gpu = min(int(args.timeout_seconds), max_s)

    job_kw = dict(
        session=args.session,
        remote_cmd=remote_cmd,
        out_dir=out_dir,
        gpu=args.gpu,
        fallback_gpu=[],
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
            (remote_ana_pq, WORK_DIR / "full_union_anacross_scores.parquet"),
            (f"{remote_out}/phase2_delta_score_meta.json", out_dir / "phase2_delta_score_meta.json"),
        ] + sync_files,
        sync_checkpoints_during_poll=True,
        checkpoint_sync_paths=sync_files,
        checkpoint_sync_interval_seconds=300,
        stall_timeout_seconds=1200,
    )
    if args.dry_run:
        res = run_colab_job(**job_kw, dry_run=True)
        dry_rep = {
            "schema_version": "w32a_phase2_colab_dryrun/v1",
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "session": args.session,
            "gpu": args.gpu,
            "timeout_seconds": t_gpu,
            "max_cu_budget": cap_cu,
            "colab_cu_spent": 0.0,
            "n_upload_files": len(uploads),
            "total_upload_mib": round(total_upload_bytes / (1024 * 1024), 2),
            "pre_scored_stages": [fn for fn in stage_files if (out_dir / fn).is_file() and (out_dir / fn).stat().st_size > 0],
            "ckpts_uploaded": sorted(need_ckpts),
            "anacross_slates": [t for t, _ in slates],
            "guaranteed_finally_stop": f"colab stop -s {args.session}",
        }
        (RES_DIR / "phase2_colab_dryrun_report.json").write_text(json.dumps(dry_rep, indent=2) + "\n", encoding="utf-8")
        log(
            f"[dry-run] Validated Colab {args.gpu} delta job (session={args.session}, "
            f"uploads={len(uploads)} files / {dry_rep['total_upload_mib']} MiB, "
            f"pre_scored={dry_rep['pre_scored_stages']}, ckpts={dry_rep['ckpts_uploaded']}, "
            f"timeout={t_gpu}s, cap={cap_cu} CU; 0.0 CU spent)"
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
        _force_stop_colab_session(args.session, cfg)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prescore-ens4-local", action="store_true", default=False)
    ap.add_argument("--smoke-parity-local", type=int, default=None)
    ap.add_argument("--score", "--remote", dest="score", action="store_true", default=False)
    ap.add_argument("--launch-colab", action="store_true", default=False)
    ap.add_argument("--dry-run", action="store_true", default=False)
    ap.add_argument("--verify-and-merge", action="store_true", default=False)
    ap.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK_DIR)
    ap.add_argument("--ckpt-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--cache-manifest", type=Path, default=DEFAULT_CACHE_MANIFEST)
    ap.add_argument("--delta-out-parquet", type=Path, default=WORK_DIR / "delta_pointwise_scores.parquet")
    ap.add_argument("--anacross-out-parquet", type=Path, default=WORK_DIR / "full_union_anacross_scores.parquet")
    ap.add_argument("--union-merged-parquet", type=Path, default=WORK_DIR / "top25_union_neural_scores_dev23.parquet")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--n-cpu", type=int, default=4)
    ap.add_argument("-s", "--session", type=str, default="w32a-clean-lp-p2")
    ap.add_argument("--gpu", type=str, default="T4")
    ap.add_argument("--max-cu-budget", type=float, default=2.0)
    ap.add_argument("--timeout-seconds", type=int, default=3600)
    args = ap.parse_args()

    if args.prescore_ens4_local:
        prescore_ens4_local(args.pack_dir, args.out_dir, args.cache_manifest, n_cpu=int(args.n_cpu))
        return 0
    if args.smoke_parity_local is not None:
        run_local_parity_smoke(args.pack_dir, args.cache_manifest, n_mols=int(args.smoke_parity_local), n_cpu=int(args.n_cpu))
        return 0
    if args.score:
        run_score_delta(
            args.pack_dir, args.ckpt_dir, args.out_dir,
            delta_out_pq=args.delta_out_parquet, anacross_out_pq=args.anacross_out_parquet,
            device=args.device, n_cpu=args.n_cpu,
        )
        return 0
    if args.verify_and_merge:
        verify_and_merge_scores(
            args.pack_dir, args.delta_out_parquet, args.anacross_out_parquet,
            args.cache_manifest, args.union_merged_parquet,
            meta_json=args.out_dir / "phase2_delta_score_meta.json",
        )
        return 0
    if args.launch_colab:
        launch_colab(args)
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
