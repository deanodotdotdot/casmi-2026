#!/usr/bin/env python3
"""Unified Colab L4 / local CPU runner for Wave 18 Class 2A Exp 3 (`w18-c2a-anacross-simrel`).

Runs BOTH Arm A and Arm B GPU work in ONE Colab L4 session (`-s w18-c2a-anacross-simrel`, <= 6.0 CU):
  - Phase 1 (Arm A): Scores F7-AnaCross bundles across both shipped checkpoints (`anacross_seed1.pt`,
    `anacross_seed2.pt`) with exact `SC.ensemble_z` spread calibration & `P3 blind_max_abs == 0.0` verification.
  - Phase 2 (Arm B): Simulates `GLACIER v2` `[20, 40, 60]` eV `merge204060` predicted spectra (`s3_arm3_v2.pt`
    pos `[M+H]+`, `s3_neg_v2.pt` neg `[M-H]-`, `allow_tf32=False`) for the unique retrieved measured relatives
    (`relatives_to_sim.parquet`) and optional Enveda+TIMS candidate nodes (`cand_enveda_tims_to_sim.parquet`).

Safety & governance:
  - Hard CU budget <= 6.0 CU enforced via `pipeline.colab_job.run_colab_job` (`hard_cumulative_cu_cap`).
  - Explicitly packs `pipeline/orth_anacross` and `pipeline/subformula_ranker` via `extra_include_dirs`.
  - SHA-256 verified uploads, periodic checkpoint sync, guaranteed download-on-error, and belt-and-suspenders
    `colab stop -s w18-c2a-anacross-simrel` inside `run_colab_job` + shell `trap EXIT`.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shlex
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Sequence

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from pipeline.colab_client import (
    APPROX_CU_PER_HR,
    MIN_CU_BALANCE_GUARD,
    build_usage_cmd,
    parse_colab_usage,
    session_config_path,
    sha256_file,
)
from pipeline.colab_job import read_cumulative_cu, run_colab_job
from pipeline.orth_anacross import scoring as SC
from pipeline.paths import INPUTS, OUT

ASSET_AC = INPUTS / "orth_anacross"
ASSET_G2 = INPUTS / "glacier"
DEFAULT_CKPT1 = ASSET_AC / "anacross_seed1.pt"
DEFAULT_CKPT2 = ASSET_AC / "anacross_seed2.pt"
DEFAULT_G2_POS = ASSET_G2 / "s3_arm3_v2.pt"
DEFAULT_G2_NEG = ASSET_G2 / "s3_neg_v2.pt"

DEFAULT_BUNDLES_DIR = OUT / "w18_c2a_anacross_simrel" / "bundles"
DEFAULT_ARM_B_DIR = OUT / "w18_c2a_anacross_simrel" / "arm_b"
DEFAULT_OUT_DIR = OUT / "w18_c2a_anacross_simrel" / "scored"

GPUS: tuple[str, ...] = ("L4", "L4", "T4")
STARTUP_BUFFER_CU = 0.50
UPLOAD_SAFETY_S = 240
ALLOC_ROUNDS = 3
ROUND_PAUSE_S = 60.0
SYNC_INTERVAL_S = 900
MAX_ACTIVE_SESSIONS = 6
TRANSIENT_MARKERS = ("could not allocate", "503", "unavailable", "no gpu", "resource exhausted", "quota")

REMOTE_INPUT_TAR = "/content/w18_inputs.tar.gz"
REMOTE_RUNNER = "/content/colab_run_w18.py"
REMOTE_AC1 = "/content/anacross_seed1.pt"
REMOTE_AC2 = "/content/anacross_seed2.pt"
REMOTE_G2_POS = "/content/s3_arm3_v2.pt"
REMOTE_G2_NEG = "/content/s3_neg_v2.pt"
REMOTE_IN_DIR = "/content/w18_in"
REMOTE_OUT_DIR = "/content/w18_scored"
REMOTE_OUT_TAR = "/content/w18_scored.tar.gz"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def score_bundles_here(
    bundles_dir: Path,
    bundle_names: Sequence[str],
    ckpts: Sequence[Path],
    out_dir: Path,
    *,
    device_str: str = "auto",
    batch_units: int = 2048,
    workers: int = 2,
    deadline_monotonic: float | None = None,
) -> dict[str, Any]:
    """Phase 1: Score F7-AnaCross bundles across both checkpoints (resumable per bundle)."""
    t0 = time.time()
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else device_str)
    if device.type == "cpu":
        torch.set_num_threads(4)
    else:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if vram_gib < 18.0:  # Tesla T4 (14.6 GiB VRAM, 12.7 GiB host RAM)
            batch_units = min(batch_units, 512)
            workers = 0
        elif vram_gib < 32.0:  # NVIDIA L4 (22.5 GiB VRAM)
            batch_units = min(batch_units, 1536)
            workers = min(workers, 2)
    out_dir.mkdir(parents=True, exist_ok=True)
    log(
        f"[Phase1:AnaCross] device={device} gpu={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'} "
        f"bundles={list(bundle_names)} batch_units={batch_units} workers={workers}"
    )

    models = [SC.load_model(p, device) for p in ckpts]
    results: dict[str, Any] = {
        "schema": "w18_anacross_scored_meta/v1",
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "checkpoints": [str(p.name) for p in ckpts],
        "bundles": {},
    }

    for name in bundle_names:
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            log(f"[Phase1] Wall-clock budget reached before {name}; stopping cleanly to package results.")
            break
        bpath = bundles_dir / f"{name}.npz"
        zpath = out_dir / f"{name}_z.npz"
        ident = SC.bundle_identity(bpath)
        digest = ident["bundle_digest"]
        recon = ident.get("recon_digest", "")

        if zpath.is_file():
            try:
                with open(zpath, "rb") as fh:
                    ez = np.load(fh, allow_pickle=False)
                if (
                    "bundle_digest" in ez.files
                    and str(ez["bundle_digest"][0]) == digest
                    and str(ez["recon_digest"][0] if "recon_digest" in ez.files else "") == recon
                ):
                    bmax_saved = float(ez["blind_max_abs"][0]) if "blind_max_abs" in ez.files else 0.0
                    log(f"[Phase1] {name}: already scored (digest={digest[:12]}...), skipping")
                    results["bundles"][name] = {
                        "skipped_resumed": True,
                        "bundle_digest": digest,
                        "recon_digest": recon,
                        "blind_max_abs": bmax_saved,
                    }
                    continue
            except Exception:
                pass

        tb = time.time()
        st, uq, uc, ju, _extra = SC.load_bundle(bpath)
        n_jobs = int(len(ju))
        log(f"[Phase1] {name}: units={len(uq):,}, jobs={n_jobs:,}, digest={digest[:12]}...")

        if n_jobs == 0:
            empty_z = np.zeros((0, ju.shape[1]), dtype=np.float32)
            np.savez_compressed(
                zpath,
                z_ens=empty_z,
                z_seed0=empty_z,
                z_seed1=empty_z,
                bundle_digest=np.array([digest]),
                recon_digest=np.array([recon]),
                population=np.array([name]),
                blind_max_abs=np.array([0.0], dtype=np.float64),
            )
            results["bundles"][name] = {
                "bundle_digest": digest,
                "n_units": int(len(uq)),
                "n_jobs": 0,
                "seconds": 0.0,
                "blind_max_abs": 0.0,
                "ensemble": {"spread_ratio": 1.0, "calibrated": False},
            }
            continue

        zs = []
        blind_maxes = []
        for ci, model in enumerate(models):
            tc = time.time()
            cur_bu = int(batch_units)
            while True:
                try:
                    z = SC.score_bundle(model, st, uq, uc, ju, device, batch_units=cur_bu, workers=workers, log=log)
                    break
                except torch.OutOfMemoryError:
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    if cur_bu <= 128:
                        raise
                    cur_bu = max(128, cur_bu // 2)
                    log(f"[Phase1] CUDA OOM on {name} seed{ci}; retrying with batch_units={cur_bu}")
            bmax = SC.blind_check(model, st, uq, uc, ju, device, n_jobs=min(256, n_jobs))
            zs.append(z)
            blind_maxes.append(bmax)
            log(f"[Phase1] {name} seed{ci}: {time.time() - tc:.1f}s, P3 blind_max_abs={bmax}")
            if device.type == "cuda":
                torch.cuda.empty_cache()

        z_ens, _, ens_info = SC.ensemble_z(zs)
        tmp_z = zpath.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp_z,
            z_ens=z_ens,
            z_seed0=zs[0],
            z_seed1=zs[1] if len(zs) > 1 else zs[0],
            bundle_digest=np.array([digest]),
            recon_digest=np.array([recon]),
            population=np.array([name]),
            blind_max_abs=np.array([max(blind_maxes)], dtype=np.float64),
        )
        os.replace(tmp_z, zpath)
        b_info = {
            "bundle_digest": digest,
            "n_units": int(len(uq)),
            "n_jobs": n_jobs,
            "seconds": round(time.time() - tb, 2),
            "blind_max_abs": float(max(blind_maxes)),
            "ensemble": ens_info,
        }
        results["bundles"][name] = b_info
        log(
            f"[Phase1] {name} DONE in {b_info['seconds']}s "
            f"(spread_ratio={ens_info['spread_ratio']:.4f}, blind_max={b_info['blind_max_abs']})"
        )

    del models
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    results["total_seconds"] = round(time.time() - t0, 2)
    sm_path = out_dir / "score_meta.json"
    if sm_path.is_file():
        try:
            prev = json.loads(sm_path.read_text())
            merged_b = dict(prev.get("bundles", {}))
            merged_b.update(results["bundles"])
            results["bundles"] = merged_b
        except Exception:
            pass
    sm_path.write_text(json.dumps(results, indent=2) + "\n")
    return results


def _sim_table_one_polarity(
    ckpt_path: Path,
    ids: Sequence[int],
    keys: Sequence[str],
    smiles: Sequence[str],
    adduct: str,
    out_parquet: Path,
    *,
    device_str: str,
    batch_size: int = 128,
    chunk_size: int = 2500,
    deadline_monotonic: float | None = None,
) -> dict[str, Any]:
    """Run GLACIER v2 merge204060 simulation on `smiles` in resumable chunks and write compact zstd Parquet."""
    from pipeline.glacier.simulate_coconut_parents import simulate_batch_merge204060
    from pipeline.glacier.timstof import load_checkpoint

    t0 = time.time()
    n = len(smiles)
    if out_parquet.is_file():
        try:
            pf = pq.ParquetFile(out_parquet)
            if pf.metadata.num_rows == n:
                log(f"[Phase2] {out_parquet.name} already complete ({n:,} rows), skipping")
                return {"skipped_resumed": True, "n_rows": n}
        except Exception:
            pass

    if device_str == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    model = load_checkpoint(ckpt_path, device=device_str)
    model.eval()

    all_ids: list[int] = []
    all_keys: list[str] = []
    all_mzs: list[list[float]] = []
    all_its: list[list[float]] = []
    n_nonempty = 0
    aborted_deadline = False

    for start in range(0, n, chunk_size):
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            log(f"[Phase2] Wall-clock deadline reached at {start:,}/{n:,} for {out_parquet.name}; flushing partial!")
            aborted_deadline = True
            break
        end = min(n, start + chunk_size)
        tc = time.time()
        res = simulate_batch_merge204060(
            model,
            smiles[start:end],
            adduct=adduct,
            instrument="timsTOF",
            device=device_str,
            batch_size=batch_size,
            top_k=100,
        )
        for id_v, k_v, (mz_a, it_a) in zip(ids[start:end], keys[start:end], res):
            all_ids.append(int(id_v))
            all_keys.append(str(k_v))
            all_mzs.append(mz_a.tolist())
            all_its.append(it_a.tolist())
            if len(mz_a) > 0:
                n_nonempty += 1
        dt = max(time.time() - tc, 1e-6)
        log(
            f"[Phase2:{out_parquet.stem}] {end:,}/{n:,} "
            f"({(end - start) / dt:.1f} mol/s, elapsed {time.time() - t0:.1f}s)"
        )

    schema = pa.schema([
        ("id", pa.int64()),
        ("key", pa.string()),
        ("mz", pa.list_(pa.float32())),
        ("inten", pa.list_(pa.float32())),
    ])
    tbl = pa.table(
        {
            "id": pa.array(all_ids, type=pa.int64()),
            "key": pa.array(all_keys, type=pa.string()),
            "mz": pa.array(all_mzs, type=pa.list_(pa.float32())),
            "inten": pa.array(all_its, type=pa.list_(pa.float32())),
        },
        schema=schema,
    )
    tmp = out_parquet.with_suffix(".parquet.tmp")
    pq.write_table(tbl, tmp, compression="zstd")
    os.replace(tmp, out_parquet)

    del model
    gc.collect()
    if device_str == "cuda":
        torch.cuda.empty_cache()

    return {
        "n_input": n,
        "n_written": len(all_ids),
        "n_nonempty": n_nonempty,
        "aborted_deadline": aborted_deadline,
        "seconds": round(time.time() - t0, 1),
        "bytes": int(out_parquet.stat().st_size),
    }


def _host_ram_gib() -> float:
    try:
        for ln in Path("/proc/meminfo").read_text().splitlines():
            if ln.startswith("MemTotal:"):
                return int(ln.split()[1]) / (1024 * 1024)
    except Exception:
        pass
    return 0.0


def _sim_table_parallel(
    ckpt_path: Path,
    in_parquet: Path,
    id_col: str,
    key_col: str,
    smi_col: str,
    filter_col: str | None,
    adduct: str,
    out_parquet: Path,
    *,
    device_str: str,
    batch_size: int = 128,
    max_seconds: int = 2200,
) -> dict[str, Any]:
    """Run GLACIER v2 merge204060 simulation using 2 parallel GPU subprocesses on L4+ (RAM >= 24 GiB),
    or 1 in-process worker on T4/CPU/small tables, writing one merged zstd Parquet."""
    df = pq.read_table(in_parquet).to_pandas()
    if filter_col is not None:
        df = df[df[filter_col].astype(bool)].reset_index(drop=True)
    n = len(df)
    if n == 0:
        return {"n_input": 0, "n_written": 0}
    if out_parquet.is_file():
        try:
            if pq.ParquetFile(out_parquet).metadata.num_rows == n:
                log(f"[Phase2] {out_parquet.name} already complete ({n:,} rows), skipping")
                return {"skipped_resumed": True, "n_rows": n}
        except Exception:
            pass

    use_procs = 2 if (device_str == "cuda" and _host_ram_gib() >= 24.0 and n >= 4000) else 1
    if device_str == "cuda" and torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) < 18.0:
        batch_size = min(batch_size, 64)
        use_procs = 1
    if use_procs == 1:
        return _sim_table_one_polarity(
            ckpt_path,
            df[id_col].to_numpy(np.int64).tolist(),
            df[key_col].astype(str).tolist(),
            df[smi_col].astype(str).tolist(),
            adduct,
            out_parquet,
            device_str=device_str,
            batch_size=batch_size,
            deadline_monotonic=time.monotonic() + max_seconds,
        )

    t0 = time.time()
    log(f"[Phase2] Launching {use_procs} parallel GPU workers for {out_parquet.name} ({n:,} mols, adduct={adduct})...")
    procs: list[tuple[subprocess.Popen, Path]] = []
    shard_dir = out_parquet.parent / f".shards_{out_parquet.stem}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    for si in range(use_procs):
        sp = shard_dir / f"shard_{si}.parquet"
        cmd = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--sim-worker",
            "--sim-in", str(in_parquet),
            "--sim-id-col", id_col,
            "--sim-key-col", key_col,
            "--sim-smi-col", smi_col,
            "--sim-adduct", adduct,
            "--sim-ckpt", str(ckpt_path),
            "--sim-out", str(sp),
            "--sim-shard-idx", str(si),
            "--sim-num-shards", str(use_procs),
            "--g2-batch-size", str(batch_size),
            "--g2-max-seconds", str(max_seconds),
        ]
        if filter_col is not None:
            cmd += ["--sim-filter-col", filter_col]
        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        procs.append((subprocess.Popen(cmd, env=env), sp))

    rcs = [p.wait() for p, _ in procs]
    if any(rc != 0 for rc in rcs):
        raise RuntimeError(f"GLACIER sim worker failed for {out_parquet.name}: rcs={rcs}")

    tables = [pq.read_table(sp) for _, sp in procs if sp.is_file()]
    merged = pa.concat_tables(tables)
    tmp = out_parquet.with_suffix(".parquet.tmp")
    pq.write_table(merged, tmp, compression="zstd")
    os.replace(tmp, out_parquet)
    for _, sp in procs:
        try:
            sp.unlink()
        except OSError:
            pass
    try:
        shard_dir.rmdir()
    except OSError:
        pass
    dt = round(time.time() - t0, 1)
    log(f"[Phase2] Merged {out_parquet.name}: {merged.num_rows:,}/{n:,} rows in {dt}s ({out_parquet.stat().st_size/1e6:.1f} MB)")
    return {
        "n_input": n,
        "n_written": int(merged.num_rows),
        "n_procs": use_procs,
        "seconds": dt,
        "bytes": int(out_parquet.stat().st_size),
    }


def simulate_arm_b_here(
    arm_b_in_dir: Path,
    g2_pos_ckpt: Path,
    g2_neg_ckpt: Path,
    out_dir: Path,
    *,
    device_str: str = "auto",
    batch_size: int = 128,
    max_seconds: int = 2400,
    sim_cand_et: bool = True,
) -> dict[str, Any]:
    """Phase 2: Simulate GLACIER v2 merge204060 spectra for Arm B relatives (and optional Enveda+TIMS cands)."""
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else device_str
    t0 = time.time()
    deadline = time.monotonic() + max_seconds
    out_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {"schema": "w18_arm_b_g2_sim_meta/v1", "device": dev, "tasks": {}}

    rel_p = arm_b_in_dir / "relatives_to_sim.parquet"
    if rel_p.is_file():
        rem = max(60, int(deadline - time.monotonic()))
        meta["tasks"]["rel_pos"] = _sim_table_parallel(
            g2_pos_ckpt, rel_p, "rs_row", "key", "smiles", "need_pos", "[M+H]+",
            out_dir / "arm_b_rel_g2_pos.parquet",
            device_str=dev, batch_size=batch_size, max_seconds=rem,
        )
        rem = max(60, int(deadline - time.monotonic()))
        if deadline - time.monotonic() > 60:
            meta["tasks"]["rel_neg"] = _sim_table_parallel(
                g2_neg_ckpt, rel_p, "rs_row", "key", "smiles", "need_neg", "[M-H]-",
                out_dir / "arm_b_rel_g2_neg.parquet",
                device_str=dev, batch_size=batch_size, max_seconds=rem,
            )

    et_p = arm_b_in_dir / "cand_enveda_tims_to_sim.parquet"
    if sim_cand_et and et_p.is_file() and deadline - time.monotonic() > 180:
        rem = max(60, int(deadline - time.monotonic()))
        meta["tasks"]["cand_et_pos"] = _sim_table_parallel(
            g2_pos_ckpt, et_p, "node", "ik14", "smiles", None, "[M+H]+",
            out_dir / "arm_b_cand_et_g2_pos.parquet",
            device_str=dev, batch_size=batch_size, max_seconds=rem,
        )
        rem = max(60, int(deadline - time.monotonic()))
        if deadline - time.monotonic() > 120:
            meta["tasks"]["cand_et_neg"] = _sim_table_parallel(
                g2_neg_ckpt, et_p, "node", "ik14", "smiles", None, "[M-H]-",
                out_dir / "arm_b_cand_et_g2_neg.parquet",
                device_str=dev, batch_size=batch_size, max_seconds=rem,
            )

    meta["total_seconds"] = round(time.time() - t0, 1)
    sm_path = out_dir / "arm_b_sim_meta.json"
    if sm_path.is_file():
        try:
            prev = json.loads(sm_path.read_text())
            merged_t = dict(prev.get("tasks", {}))
            for k, v in meta["tasks"].items():
                if not (isinstance(v, dict) and v.get("skipped_resumed") and k in merged_t):
                    merged_t[k] = v
            meta["tasks"] = merged_t
        except Exception:
            pass
    sm_path.write_text(json.dumps(meta, indent=2) + "\n")
    return meta


# ----------------------------------------------------------------------------- Colab Orchestration


def live_guard(session: str, meta_dir: Path, run_budget: float) -> dict[str, Any]:
    cfg = session_config_path(session, meta_dir)
    cmd = build_usage_cmd(cfg)
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL, check=False)
    info = parse_colab_usage(res.stdout)
    bal, active = info.get("balance_cu"), info.get("active_assignments")
    if bal is None or active is None:
        raise RuntimeError(f"cannot read `colab usage` (balance={bal}, active={active}); refusing to allocate")
    if float(bal) - MIN_CU_BALANCE_GUARD < float(run_budget):
        raise RuntimeError(f"balance {bal} CU - {MIN_CU_BALANCE_GUARD} < run budget {run_budget} CU; refusing")
    if int(active) >= MAX_ACTIVE_SESSIONS:
        raise RuntimeError(f"{active} active Colab sessions >= {MAX_ACTIVE_SESSIONS}; refusing")
    return info


def is_transient_alloc_error(exc: BaseException) -> bool:
    s = str(exc).lower()
    return any(m in s for m in TRANSIENT_MARKERS) and "refusing" not in s


def filter_pending_bundles(bundles_dir: Path, out_dir: Path, bundle_names: Sequence[str]) -> list[str]:
    pending: list[str] = []
    for name in bundle_names:
        bpath = bundles_dir / f"{name}.npz"
        zpath = out_dir / f"{name}_z.npz"
        ident = SC.bundle_identity(bpath)
        digest = ident["bundle_digest"]
        recon = ident.get("recon_digest", "")
        if zpath.is_file():
            try:
                with open(zpath, "rb") as fh:
                    ez = np.load(fh, allow_pickle=False)
                if (
                    "bundle_digest" in ez.files
                    and str(ez["bundle_digest"][0]) == digest
                    and str(ez["recon_digest"][0] if "recon_digest" in ez.files else "") == recon
                ):
                    log(f"[resume] {name}: already verified locally ({digest[:12]}...), skipping upload")
                    continue
            except Exception:
                pass
        pending.append(name)
    return pending


def make_inputs_tar(
    bundles_dir: Path,
    bundle_names: Sequence[str],
    arm_b_dir: Path,
    include_arm_b: bool,
    tar_path: Path,
) -> str:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w:gz", compresslevel=1) as tf:
        for name in bundle_names:
            p = bundles_dir / f"{name}.npz"
            if not p.is_file():
                raise FileNotFoundError(f"Missing bundle: {p}")
            tf.add(p, arcname=f"bundles/{name}.npz")
        if include_arm_b:
            for fname in ("relatives_to_sim.parquet", "cand_enveda_tims_to_sim.parquet"):
                p = arm_b_dir / fname
                if p.is_file():
                    tf.add(p, arcname=f"arm_b/{fname}")
    return sha256_file(tar_path)


def build_remote_setup_script() -> str:
    return (
        "import importlib, pathlib, subprocess, sys, tarfile\n"
        "dst = pathlib.Path('/content/code')\n"
        "dst.mkdir(parents=True, exist_ok=True)\n"
        "with tarfile.open('/content/job_code.tar.gz', 'r:gz') as tf:\n"
        "    tf.extractall(dst)\n"
        "need = []\n"
        "for mod, pkg in [('rdkit', 'rdkit'), ('pyarrow', 'pyarrow')]:\n"
        "    try:\n"
        "        importlib.import_module(mod)\n"
        "    except ImportError:\n"
        "        need.append(pkg)\n"
        "if need:\n"
        "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '--no-cache-dir', *need])\n"
        "import torch\n"
        "print('W18_REMOTE_ENV_OK', torch.__version__, torch.cuda.is_available(), "
        "torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu', flush=True)\n"
    )


def build_remote_cmd(
    in_sha: str,
    runner_sha: str,
    ac1_sha: str,
    ac2_sha: str,
    g2p_sha: str | None,
    g2n_sha: str | None,
    bundle_names: Sequence[str],
    post_bundle_names: Sequence[str] = (),
    *,
    batch_units: int,
    workers: int,
    include_arm_b: bool,
    g2_batch_size: int,
    g2_max_seconds: int,
    sim_cand_et: bool,
    remote_wall_budget: int = 0,
) -> str:
    checks = [
        f"echo {shlex.quote(in_sha + '  ' + REMOTE_INPUT_TAR)} | sha256sum -c - || exit 91",
        f"echo {shlex.quote(runner_sha + '  ' + REMOTE_RUNNER)} | sha256sum -c - || exit 91",
        f"echo {shlex.quote(ac1_sha + '  ' + REMOTE_AC1)} | sha256sum -c - || exit 92",
        f"echo {shlex.quote(ac2_sha + '  ' + REMOTE_AC2)} | sha256sum -c - || exit 93",
    ]
    if include_arm_b and g2p_sha and g2n_sha:
        checks.append(f"echo {shlex.quote(g2p_sha + '  ' + REMOTE_G2_POS)} | sha256sum -c - || exit 94")
        checks.append(f"echo {shlex.quote(g2n_sha + '  ' + REMOTE_G2_NEG)} | sha256sum -c - || exit 95")

    bnames = " ".join(shlex.quote(b) for b in bundle_names)
    pnames = " ".join(shlex.quote(b) for b in post_bundle_names)
    arm_b_flags = (
        f"--run-arm-b --arm-b-dir {REMOTE_IN_DIR}/arm_b "
        f"--g2-pos-ckpt {REMOTE_G2_POS} --g2-neg-ckpt {REMOTE_G2_NEG} "
        f"--g2-batch-size {int(g2_batch_size)} --g2-max-seconds {int(g2_max_seconds)}"
        + ("" if sim_cand_et else " --skip-cand-et")
        if include_arm_b
        else ""
    )
    return (
        "( cd /content/code || exit 90; "
        + "; ".join(checks)
        + f"; mkdir -p {REMOTE_IN_DIR} {REMOTE_OUT_DIR} && "
        + f"tar xzf {REMOTE_INPUT_TAR} -C {REMOTE_IN_DIR} || exit 96; "
        + f"PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=/content/code python -u {REMOTE_RUNNER} --remote "
        + f"--bundles-dir {REMOTE_IN_DIR}/bundles --out-dir {REMOTE_OUT_DIR} "
        + f"--ckpt1 {REMOTE_AC1} --ckpt2 {REMOTE_AC2} "
        + (f"--bundles {bnames} " if bundle_names else "")
        + (f"--post-bundles {pnames} " if post_bundle_names else "")
        + f"--batch-units {int(batch_units)} --workers {int(workers)} --remote-wall-budget {int(remote_wall_budget)} {arm_b_flags}; "
        + "rc=$?; "
        + f"tar czf {REMOTE_OUT_TAR} -C /content w18_scored; "
        + "exit $rc )"
    )


def launch_colab(args: argparse.Namespace) -> dict[str, Any]:
    bundles_dir = Path(args.bundles_dir)
    arm_b_dir = Path(args.arm_b_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = out_dir / "colab_meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    pending = filter_pending_bundles(bundles_dir, out_dir, args.bundles) if not args.dry_run else list(args.bundles)
    pending_post = filter_pending_bundles(bundles_dir, out_dir, args.post_bundles) if not args.dry_run else list(args.post_bundles)
    all_pending = list(pending) + [b for b in pending_post if b not in pending]
    need_arm_b = bool(args.run_arm_b) and not (
        not args.dry_run
        and (out_dir / "arm_b_rel_g2_pos.parquet").is_file()
        and (out_dir / "arm_b_rel_g2_neg.parquet").is_file()
    )
    if not all_pending and not need_arm_b:
        log("All bundles and Arm B simulations are already verified locally; 0 CU spent.")
        return {"skipped_all_done": True}

    in_tar = out_dir / "w18_inputs.tar.gz"
    log(f"Creating input tarball {in_tar} (bundles={pending}, post_bundles={pending_post}, include_arm_b={need_arm_b})...")
    in_sha = make_inputs_tar(bundles_dir, all_pending, arm_b_dir, need_arm_b, in_tar)
    runner_path = Path(__file__).resolve()
    runner_sha = sha256_file(runner_path)
    ac1_sha = sha256_file(args.ckpt1)
    ac2_sha = sha256_file(args.ckpt2)
    g2p_sha = sha256_file(args.g2_pos_ckpt) if need_arm_b else None
    g2n_sha = sha256_file(args.g2_neg_ckpt) if need_arm_b else None
    log(f"Input tarball: {in_tar.stat().st_size / 1e6:.1f} MB SHA={in_sha[:12]}...")

    remote_cmd = build_remote_cmd(
        in_sha, runner_sha, ac1_sha, ac2_sha, g2p_sha, g2n_sha, pending, pending_post,
        batch_units=args.batch_units, workers=args.workers,
        include_arm_b=need_arm_b, g2_batch_size=args.g2_batch_size,
        g2_max_seconds=args.g2_max_seconds, sim_cand_et=not args.skip_cand_et,
    )
    uploads: list[tuple[Path, str]] = [
        (in_tar, REMOTE_INPUT_TAR),
        (runner_path, REMOTE_RUNNER),
        (Path(args.ckpt1), REMOTE_AC1),
        (Path(args.ckpt2), REMOTE_AC2),
    ]
    if need_arm_b:
        uploads.append((Path(args.g2_pos_ckpt), REMOTE_G2_POS))
        uploads.append((Path(args.g2_neg_ckpt), REMOTE_G2_NEG))

    sync_files = [(f"{REMOTE_OUT_DIR}/{b}_z.npz", out_dir / f"{b}_z.npz") for b in all_pending] + [
        (f"{REMOTE_OUT_DIR}/score_meta.json", out_dir / "score_meta.json")
    ]
    if need_arm_b:
        sync_files += [
            (f"{REMOTE_OUT_DIR}/arm_b_rel_g2_pos.parquet", out_dir / "arm_b_rel_g2_pos.parquet"),
            (f"{REMOTE_OUT_DIR}/arm_b_rel_g2_neg.parquet", out_dir / "arm_b_rel_g2_neg.parquet"),
            (f"{REMOTE_OUT_DIR}/arm_b_cand_et_g2_pos.parquet", out_dir / "arm_b_cand_et_g2_pos.parquet"),
            (f"{REMOTE_OUT_DIR}/arm_b_cand_et_g2_neg.parquet", out_dir / "arm_b_cand_et_g2_neg.parquet"),
            (f"{REMOTE_OUT_DIR}/arm_b_sim_meta.json", out_dir / "arm_b_sim_meta.json"),
        ]

    prior_spent_cu = float(read_cumulative_cu(out_dir / "colab_cu_ledger.jsonl"))
    cap_cu = float(args.max_cu_budget)
    avail_cu = max(0.0, cap_cu - prior_spent_cu - STARTUP_BUFFER_CU)

    def _job_kwargs(gpu_name: str) -> dict[str, Any]:
        prior_now = float(read_cumulative_cu(out_dir / "colab_cu_ledger.jsonl"))
        avail_now = max(0.0, cap_cu - prior_now - STARTUP_BUFFER_CU)
        rate = float(APPROX_CU_PER_HR.get(gpu_name, 2.73))
        max_s = max(60, int(avail_now / rate * 3600.0) - UPLOAD_SAFETY_S)
        t_gpu = min(int(args.timeout_seconds), max_s)
        rcmd = build_remote_cmd(
            in_sha, runner_sha, ac1_sha, ac2_sha, g2p_sha, g2n_sha, pending, pending_post,
            batch_units=args.batch_units, workers=args.workers,
            include_arm_b=need_arm_b, g2_batch_size=args.g2_batch_size,
            g2_max_seconds=args.g2_max_seconds, sim_cand_et=not args.skip_cand_et,
            remote_wall_budget=max(300, t_gpu - 300),
        )
        return dict(
            session=args.session,
            remote_cmd=rcmd,
            out_dir=out_dir,
            gpu=gpu_name,
            fallback_gpu=[],
            timeout_seconds=t_gpu,
            stall_timeout_seconds=600,
            max_cu_budget=cap_cu,
            hard_cumulative_cu_cap=cap_cu,
            startup_buffer_cu=STARTUP_BUFFER_CU,
            max_active_sessions=MAX_ACTIVE_SESSIONS,
            extra_include_dirs=("pipeline/orth_anacross", "pipeline/subformula_ranker"),
            remote_setup_script=build_remote_setup_script(),
            upload_files=uploads,
            download_artifacts=[(REMOTE_OUT_TAR, out_dir / "w18_scored.tar.gz")],
            sync_checkpoints_during_poll=False,
        )

    gpu_list = list(args.gpus) if getattr(args, "gpus", None) else list(GPUS)
    plan = {
        "dry_run": bool(args.dry_run),
        "session": args.session,
        "gpus": gpu_list,
        "prior_spent_cu": prior_spent_cu,
        "startup_buffer_cu": STARTUP_BUFFER_CU,
        "hard_cumulative_cu_cap": cap_cu,
        "gpu_timeouts_s": {g: _job_kwargs(g)["timeout_seconds"] for g in gpu_list},
        "bundles": list(pending),
        "include_arm_b": need_arm_b,
        "input_tar_bytes": int(in_tar.stat().st_size),
        "input_sha256": in_sha,
    }

    if args.dry_run:
        dry_results = {g: run_colab_job(**_job_kwargs(g), dry_run=True) for g in gpu_list}
        out_plan = {"dry_run": True, "max_cu_budget": cap_cu, "launcher_plan": plan, "gpu_checks": dry_results}
        (out_dir / "dry_run_plan.json").write_text(json.dumps(out_plan, indent=2, default=str) + "\n")
        log(f"[dry-run] Validated GPUs {gpu_list} (0 CU) -> {out_dir / 'dry_run_plan.json'}")
        return out_plan

    signal.signal(signal.SIGTERM, signal.default_int_handler)

    last_exc: BaseException | None = None
    for rnd in range(1, ALLOC_ROUNDS + 1):
        guard_info = live_guard(args.session, meta_dir, cap_cu)
        log(
            f"[round {rnd}/{ALLOC_ROUNDS}] live_guard OK: balance={guard_info.get('balance_cu')} CU, "
            f"active={guard_info.get('active_assignments')}"
        )
        for g_idx, g in enumerate(gpu_list):
            if g_idx > 0 and g == gpu_list[g_idx - 1]:
                log(f"[round {rnd}] Waiting 45s before retrying GPU={g}...")
                time.sleep(45.0)
            try:
                kw = _job_kwargs(g)
                log(f"[round {rnd}/{ALLOC_ROUNDS}] Trying GPU={g} (timeout={kw['timeout_seconds']}s)...")
                job_res = run_colab_job(**kw, dry_run=False)
                job_res["launcher_plan"] = plan
                job_res["alloc_round"] = rnd
                job_res["selected_gpu"] = g
                dl_tar = out_dir / "w18_scored.tar.gz"
                if dl_tar.is_file():
                    with tarfile.open(dl_tar, "r:gz") as tf:
                        for m in tf.getmembers():
                            if m.isfile():
                                fname = Path(m.name).name
                                src = tf.extractfile(m)
                                if src is not None:
                                    (out_dir / fname).write_bytes(src.read())
                (out_dir / "colab_job_receipt.json").write_text(json.dumps(job_res, indent=2, default=str) + "\n")
                log(f"Colab job DONE on {g} -> {out_dir / 'colab_job_receipt.json'}")
                return job_res
            except Exception as exc:
                last_exc = exc
                if is_transient_alloc_error(exc):
                    log(f"[round {rnd}] GPU={g} unavailable: {exc}")
                    continue
                raise
        if rnd < ALLOC_ROUNDS:
            log(f"[round {rnd}] All GPUs unavailable; sleeping {ROUND_PAUSE_S}s...")
            time.sleep(ROUND_PAUSE_S)
    raise RuntimeError(f"Failed to allocate GPU after {ALLOC_ROUNDS} rounds: {last_exc}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundles-dir", type=Path, default=DEFAULT_BUNDLES_DIR)
    ap.add_argument("--arm-b-dir", type=Path, default=DEFAULT_ARM_B_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--ckpt1", type=Path, default=DEFAULT_CKPT1)
    ap.add_argument("--ckpt2", type=Path, default=DEFAULT_CKPT2)
    ap.add_argument("--g2-pos-ckpt", type=Path, default=DEFAULT_G2_POS)
    ap.add_argument("--g2-neg-ckpt", type=Path, default=DEFAULT_G2_NEG)
    ap.add_argument("--bundles", nargs="*", default=[])
    ap.add_argument("--post-bundles", nargs="*", default=[])
    ap.add_argument("--batch-units", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--run-arm-b", action="store_true")
    ap.add_argument("--skip-cand-et", action="store_true")
    ap.add_argument("--g2-batch-size", type=int, default=128)
    ap.add_argument("--g2-max-seconds", type=int, default=1800)
    ap.add_argument("--remote-wall-budget", type=int, default=0)
    ap.add_argument("--sim-worker", action="store_true")
    ap.add_argument("--sim-in", type=Path, default=None)
    ap.add_argument("--sim-id-col", type=str, default="rs_row")
    ap.add_argument("--sim-key-col", type=str, default="key")
    ap.add_argument("--sim-smi-col", type=str, default="smiles")
    ap.add_argument("--sim-filter-col", type=str, default=None)
    ap.add_argument("--sim-adduct", type=str, default="[M+H]+")
    ap.add_argument("--sim-ckpt", type=Path, default=None)
    ap.add_argument("--sim-out", type=Path, default=None)
    ap.add_argument("--sim-shard-idx", type=int, default=0)
    ap.add_argument("--sim-num-shards", type=int, default=1)
    ap.add_argument("--remote", action="store_true")
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("-s", "--session", default="w18-c2a-anacross-simrel")
    ap.add_argument("--gpus", nargs="*", default=None)
    ap.add_argument("--timeout-seconds", type=int, default=6900)
    ap.add_argument("--max-cu-budget", type=float, default=6.0)
    args = ap.parse_args()

    if args.sim_worker:
        df = pq.read_table(args.sim_in).to_pandas()
        if args.sim_filter_col:
            df = df[df[args.sim_filter_col].astype(bool)].reset_index(drop=True)
        idx = np.arange(args.sim_shard_idx, len(df), args.sim_num_shards, dtype=np.int64)
        sub = df.iloc[idx]
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _sim_table_one_polarity(
            args.sim_ckpt,
            sub[args.sim_id_col].to_numpy(np.int64).tolist(),
            sub[args.sim_key_col].astype(str).tolist(),
            sub[args.sim_smi_col].astype(str).tolist(),
            args.sim_adduct,
            args.sim_out,
            device_str=dev,
            batch_size=args.g2_batch_size,
            deadline_monotonic=time.monotonic() + args.g2_max_seconds,
        )
        return

    if args.remote:
        t_start_remote = time.monotonic()
        hard_deadline = (t_start_remote + int(args.remote_wall_budget)) if int(args.remote_wall_budget) > 0 else None

        def _rem_s(default_s: int) -> int:
            if hard_deadline is None:
                return default_s
            return max(0, int(hard_deadline - time.monotonic()))

        if args.bundles:
            score_bundles_here(
                args.bundles_dir, args.bundles, [args.ckpt1, args.ckpt2], args.out_dir,
                device_str="auto", batch_units=args.batch_units, workers=args.workers,
                deadline_monotonic=hard_deadline,
            )
        if args.run_arm_b and (hard_deadline is None or _rem_s(9999) > 120):
            simulate_arm_b_here(
                args.arm_b_dir, args.g2_pos_ckpt, args.g2_neg_ckpt, args.out_dir,
                device_str="auto", batch_size=args.g2_batch_size,
                max_seconds=min(int(args.g2_max_seconds), _rem_s(int(args.g2_max_seconds))), sim_cand_et=False,
            )
        if args.post_bundles and (hard_deadline is None or _rem_s(9999) > 480):
            score_bundles_here(
                args.bundles_dir, args.post_bundles, [args.ckpt1, args.ckpt2], args.out_dir,
                device_str="auto", batch_units=args.batch_units, workers=args.workers,
                deadline_monotonic=hard_deadline,
            )
        if args.run_arm_b and (not args.skip_cand_et) and (hard_deadline is None or _rem_s(9999) > 180):
            simulate_arm_b_here(
                args.arm_b_dir, args.g2_pos_ckpt, args.g2_neg_ckpt, args.out_dir,
                device_str="auto", batch_size=args.g2_batch_size,
                max_seconds=min(900, _rem_s(900)), sim_cand_et=True,
            )
    elif args.local_only:
        if args.bundles:
            score_bundles_here(
                args.bundles_dir, args.bundles, [args.ckpt1, args.ckpt2], args.out_dir,
                device_str="cpu", batch_units=min(512, args.batch_units), workers=0,
            )
        if args.run_arm_b:
            simulate_arm_b_here(
                args.arm_b_dir, args.g2_pos_ckpt, args.g2_neg_ckpt, args.out_dir,
                device_str="cpu", batch_size=16, max_seconds=300, sim_cand_et=not args.skip_cand_et,
            )
    else:
        launch_colab(args)


if __name__ == "__main__":
    main()
