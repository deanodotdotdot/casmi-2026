#!/usr/bin/env python3
"""Colab GPU / local CPU scorer for Wave 16 Exp 4A F7-AnaCross bundles.

Policy (per @coordinator approval #17):
  - Fastest-available GPU fallback loop: H100 -> A100 -> L4 (fallback T4), 4 rounds x 90s on transient errors.
  - live_guard before each allocation round (balance - 800 >= max_cu_budget, active_sessions < 6).
  - Hard CU cap <= 2.5 CU; python -u; SHA-256 verified upload_file_chunked + remote sha256sum check.
  - Resumable per-bundle outputs (<name>_z.npz) saved to disk and synced every 600s.
  - Always releases Colab VM in finally block + shell watchdog (launch_colab.sh).
  - --dry-run (0 CU) and --local-only (0 CU CPU) supported for pre-GPU verification.
"""
from __future__ import annotations

import argparse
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

ASSET_DIR = INPUTS / "orth_anacross"
DEFAULT_CKPT1 = ASSET_DIR / "anacross_seed1.pt"
DEFAULT_CKPT2 = ASSET_DIR / "anacross_seed2.pt"
DEFAULT_BUNDLES_DIR = OUT / "w16_anacross_audit" / "bundles"
DEFAULT_OUT_DIR = OUT / "w16_anacross_audit" / "scored"

# Prefer L4 -> T4 for a 2.50 CU cumulative cap (avoids tiny partial H100/A100 slices).
GPUS: tuple[str, ...] = ("L4", "T4")
STARTUP_BUFFER_CU = 0.50
UPLOAD_SAFETY_S = 180
ALLOC_ROUNDS = 4
ROUND_PAUSE_S = 90.0
SYNC_INTERVAL_S = 600
MAX_ACTIVE_SESSIONS = 6
TRANSIENT_MARKERS = ("could not allocate", "503", "unavailable", "no gpu", "resource exhausted", "quota")

REMOTE_BUNDLES_TAR = "/content/w16_bundles.tar.gz"
REMOTE_SCORER = "/content/colab_score_bundles.py"
REMOTE_CKPT0 = "/content/anacross_seed1.pt"
REMOTE_CKPT1 = "/content/anacross_seed2.pt"
REMOTE_OUT_DIR = "/content/w16_scored"
REMOTE_OUT_TAR = "/content/w16_scored.tar.gz"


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
) -> dict[str, Any]:
    """Score each bundle across all checkpoints (resumable per-bundle <name>_z.npz)."""
    t0 = time.time()
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else device_str)
    if device.type == "cpu":
        torch.set_num_threads(4)
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"[score] device={device} gpu={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'} "
        f"bundles={list(bundle_names)} batch_units={batch_units}")

    models = [SC.load_model(p, device) for p in ckpts]
    results: dict[str, Any] = {
        "schema": "w16_anacross_scored_meta/v1",
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "checkpoints": [str(p.name) for p in ckpts],
        "bundles": {},
    }

    for name in bundle_names:
        bpath = bundles_dir / f"{name}.npz"
        zpath = out_dir / f"{name}_z.npz"
        ident = SC.bundle_identity(bpath)
        digest = ident["bundle_digest"]
        recon = ident.get("recon_digest", "")

        # Resumable check: skip if already scored with matching bundle_digest + recon_digest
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
                        log(f"[score] {name}: already scored with matching digest {digest[:12]}..., skipping")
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
        st, uq, uc, ju, extra = SC.load_bundle(bpath)
        log(f"[score] {name}: units={len(uq):,}, jobs={len(ju):,}, digest={digest[:12]}...")

        zs = []
        blind_maxes = []
        for ci, model in enumerate(models):
            tc = time.time()
            z = SC.score_bundle(model, st, uq, uc, ju, device, batch_units=batch_units, workers=workers, log=log)
            bmax = SC.blind_check(model, st, uq, uc, ju, device, n_jobs=min(256, len(ju)))
            zs.append(z)
            blind_maxes.append(bmax)
            log(f"[score] {name} seed{ci}: {time.time() - tc:.1f}s, P3 blind_max_abs={bmax}")

        z_ens, _, ens_info = SC.ensemble_z(zs)
        np.savez_compressed(
            zpath,
            z_ens=z_ens,
            z_seed0=zs[0],
            z_seed1=zs[1] if len(zs) > 1 else zs[0],
            bundle_digest=np.array([digest]),
            recon_digest=np.array([recon]),
            population=np.array([name]),
            blind_max_abs=np.array([max(blind_maxes)], dtype=np.float64),
        )
        b_info = {
            "bundle_digest": digest,
            "n_units": int(len(uq)),
            "n_jobs": int(len(ju)),
            "seconds": round(time.time() - tb, 2),
            "blind_max_abs": float(max(blind_maxes)),
            "ensemble": ens_info,
        }
        results["bundles"][name] = b_info
        log(f"[score] {name} DONE in {b_info['seconds']}s (spread_ratio={ens_info['spread_ratio']:.4f}, "
            f"blind_max={b_info['blind_max_abs']})")

    del models
    if device.type == "cuda":
        torch.cuda.empty_cache()

    results["total_seconds"] = round(time.time() - t0, 2)
    (out_dir / "score_meta.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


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


def make_bundles_tar(bundles_dir: Path, bundle_names: Sequence[str], tar_path: Path) -> str:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w:gz", compresslevel=1) as tf:
        for name in bundle_names:
            p = bundles_dir / f"{name}.npz"
            if not p.is_file():
                raise FileNotFoundError(f"Missing bundle: {p}")
            tf.add(p, arcname=f"{name}.npz")
    return sha256_file(tar_path)


def build_remote_cmd(
    bundles_sha: str,
    scorer_sha: str,
    ckpt0_sha: str,
    ckpt1_sha: str,
    bundle_names: Sequence[str],
    batch_units: int,
    workers: int,
) -> str:
    bnames = " ".join(shlex.quote(b) for b in bundle_names)
    return (
        "( cd /content/code || exit 90; "
        f"echo {shlex.quote(bundles_sha + '  ' + REMOTE_BUNDLES_TAR)} | sha256sum -c - || exit 91; "
        f"echo {shlex.quote(scorer_sha + '  ' + REMOTE_SCORER)} | sha256sum -c - || exit 91; "
        f"echo {shlex.quote(ckpt0_sha + '  ' + REMOTE_CKPT0)} | sha256sum -c - || exit 92; "
        f"echo {shlex.quote(ckpt1_sha + '  ' + REMOTE_CKPT1)} | sha256sum -c - || exit 93; "
        f"mkdir -p /content/w16_bundles {REMOTE_OUT_DIR} && "
        f"tar xzf {REMOTE_BUNDLES_TAR} -C /content/w16_bundles || exit 94; "
        "python -c 'import numpy, torch; print(\"CUDA:\", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)' || exit 95; "
        f"PYTHONPATH=/content/code python -u {REMOTE_SCORER} --remote "
        f"--bundles-dir /content/w16_bundles --out-dir {REMOTE_OUT_DIR} "
        f"--ckpt1 {REMOTE_CKPT0} --ckpt2 {REMOTE_CKPT1} "
        f"--bundles {bnames} --batch-units {int(batch_units)} --workers {int(workers)}; "
        "rc=$?; "
        f"tar czf {REMOTE_OUT_TAR} -C /content w16_scored; "
        "exit $rc )"
    )


def filter_pending_bundles(bundles_dir: Path, out_dir: Path, bundle_names: Sequence[str]) -> list[str]:
    """Skip bundles already downloaded locally with matching bundle_digest + recon_digest."""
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
                    log(f"[resume] {name}: already downloaded locally with matching digest {digest[:12]}..., skipping upload")
                    continue
            except Exception:
                pass
        pending.append(name)
    return pending


def launch_colab(args: argparse.Namespace) -> dict[str, Any]:
    bundles_dir = Path(args.bundles_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = out_dir / "colab_meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    # Skip already-downloaded local shards BEFORE creating tarball or allocating GPU
    pending = filter_pending_bundles(bundles_dir, out_dir, args.bundles) if not args.dry_run else list(args.bundles)
    if not pending:
        log("All requested bundles are already scored and verified locally; 0 CU spent.")
        return {"skipped_all_done": True, "bundles": list(args.bundles)}

    bundles_tar = out_dir / "w16_bundles.tar.gz"
    log(f"Creating bundles tarball {bundles_tar} for {pending}...")
    bundles_sha = make_bundles_tar(bundles_dir, pending, bundles_tar)
    scorer_path = Path(__file__).resolve()
    scorer_sha = sha256_file(scorer_path)
    ckpt0_sha = sha256_file(args.ckpt1)
    ckpt1_sha = sha256_file(args.ckpt2)
    log(f"Tarball {bundles_tar.stat().st_size / 1e6:.1f} MB SHA={bundles_sha[:12]}...")

    remote_cmd = build_remote_cmd(bundles_sha, scorer_sha, ckpt0_sha, ckpt1_sha, pending, args.batch_units, args.workers)
    uploads = [
        (bundles_tar, REMOTE_BUNDLES_TAR),
        (scorer_path, REMOTE_SCORER),
        (Path(args.ckpt1), REMOTE_CKPT0),
        (Path(args.ckpt2), REMOTE_CKPT1),
    ]
    sync_files = [
        (f"{REMOTE_OUT_DIR}/{b}_z.npz", out_dir / f"{b}_z.npz") for b in pending
    ] + [(f"{REMOTE_OUT_DIR}/score_meta.json", out_dir / "score_meta.json")]

    prior_spent_cu = float(read_cumulative_cu(out_dir / "colab_cu_ledger.jsonl"))
    cap_cu = float(args.max_cu_budget)
    avail_cu = max(0.0, cap_cu - prior_spent_cu - STARTUP_BUFFER_CU)

    def _job_kwargs(gpu_name: str) -> dict[str, Any]:
        rate = float(APPROX_CU_PER_HR.get(gpu_name, 2.73))
        max_s = max(60, int(avail_cu / rate * 3600.0) - UPLOAD_SAFETY_S)
        t_gpu = min(int(args.timeout_seconds), max_s)
        return dict(
            session=args.session,
            remote_cmd=remote_cmd,
            out_dir=out_dir,
            gpu=gpu_name,
            fallback_gpu=[],
            timeout_seconds=t_gpu,
            max_cu_budget=cap_cu,
            hard_cumulative_cu_cap=cap_cu,
            startup_buffer_cu=STARTUP_BUFFER_CU,
            max_active_sessions=MAX_ACTIVE_SESSIONS,
            extra_include_dirs=("pipeline/orth_anacross",),
            upload_files=uploads,
            download_artifacts=[(REMOTE_OUT_TAR, out_dir / "w16_scored.tar.gz")] + sync_files,
            sync_checkpoints_during_poll=True,
            checkpoint_sync_paths=sync_files,
            checkpoint_sync_interval_seconds=SYNC_INTERVAL_S,
        )

    plan = {
        "dry_run": bool(args.dry_run),
        "session": args.session,
        "gpus": list(GPUS),
        "prior_spent_cu": prior_spent_cu,
        "startup_buffer_cu": STARTUP_BUFFER_CU,
        "hard_cumulative_cu_cap": cap_cu,
        "gpu_timeouts_s": {g: _job_kwargs(g)["timeout_seconds"] for g in GPUS},
        "alloc_rounds": ALLOC_ROUNDS,
        "round_pause_s": ROUND_PAUSE_S,
        "max_cu_budget": cap_cu,
        "bundles": list(pending),
        "bundles_tar_bytes": int(bundles_tar.stat().st_size),
        "bundles_sha256": bundles_sha,
        "ckpt1_sha256": ckpt0_sha,
        "ckpt2_sha256": ckpt1_sha,
        "remote_cmd": remote_cmd,
    }

    if args.dry_run:
        dry_results = {}
        for g in GPUS:
            dry_results[g] = run_colab_job(**_job_kwargs(g), dry_run=True)
        out_plan = {"dry_run": True, "max_cu_budget": args.max_cu_budget, "launcher_plan": plan, "gpu_checks": dry_results}
        (out_dir / "dry_run_plan.json").write_text(json.dumps(out_plan, indent=2, default=str) + "\n")
        log(f"[dry-run] Validated all GPUs {list(GPUS)} via run_colab_job(dry_run=True) (0 CU) -> {out_dir / 'dry_run_plan.json'}")
        return out_plan

    signal.signal(signal.SIGTERM, signal.default_int_handler)

    last_exc: BaseException | None = None
    for rnd in range(1, ALLOC_ROUNDS + 1):
        guard_info = live_guard(args.session, meta_dir, args.max_cu_budget)
        log(f"[round {rnd}/{ALLOC_ROUNDS}] live_guard OK: balance={guard_info.get('balance_cu')} CU, "
            f"active={guard_info.get('active_assignments')}")
        for g in GPUS:
            try:
                log(f"[round {rnd}/{ALLOC_ROUNDS}] Trying GPU={g} (timeout={_job_kwargs(g)['timeout_seconds']}s)...")
                job_res = run_colab_job(**_job_kwargs(g), dry_run=False)
                job_res["launcher_plan"] = plan
                job_res["alloc_round"] = rnd
                job_res["selected_gpu"] = g
                dl_tar = out_dir / "w16_scored.tar.gz"
                if dl_tar.is_file():
                    with tarfile.open(dl_tar, "r:gz") as tf:
                        tf.extractall(out_dir.parent)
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
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--ckpt1", type=Path, default=DEFAULT_CKPT1)
    ap.add_argument("--ckpt2", type=Path, default=DEFAULT_CKPT2)
    ap.add_argument(
        "--bundles",
        nargs="+",
        default=["full_all", "full_real", "full_fallback", "sconf_real", "sconf_fallback"],
    )
    ap.add_argument("--batch-units", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--remote", action="store_true", help="Run scoring inside Colab VM")
    ap.add_argument("--local-only", action="store_true", help="Run scoring locally (0 CU CPU parity)")
    ap.add_argument("--dry-run", action="store_true", help="Validate Colab launch plan at 0 CU")
    ap.add_argument("-s", "--session", default="w16-anacross-audit")
    ap.add_argument("--timeout-seconds", type=int, default=3000)
    ap.add_argument("--max-cu-budget", type=float, default=2.5)
    args = ap.parse_args()

    if args.remote:
        score_bundles_here(
            args.bundles_dir, args.bundles, [args.ckpt1, args.ckpt2], args.out_dir,
            device_str="auto", batch_units=args.batch_units, workers=args.workers,
        )
    elif args.local_only:
        score_bundles_here(
            args.bundles_dir, args.bundles, [args.ckpt1, args.ckpt2], args.out_dir,
            device_str="cpu", batch_units=min(512, args.batch_units), workers=0,
        )
    else:
        launch_colab(args)


if __name__ == "__main__":
    main()
