"""Colab A100 Launcher for W13-C2 (`FLARE v3_proper`, Full-Horizon `B = 512`).

COORDINATOR-ONLY GPU EXECUTION:
  - Implementer runs ONLY `--dry-run` (0 CU, zero Colab API calls) during Stage-0.
  - Only the coordinator executes without `--dry-run` AFTER fresh read-only reviewer `PASS`.

Features:
  - Uses `pipeline.colab_client` (`ColabSession`, chunked SHA-256 transfers, detached watchdog,
    guaranteed `colab stop -s <name>` on exit/interrupt).
  - Transfers ONLY the 4 required files from `build/w13_unified_timstof_pack/` (~1.22 GiB total,
    skipping `morgan4096_packed.npy` and `maccs166_packed.npy`), clean init checkpoints
    (`ranker_v2_v2_A_best_ema.pt` + `s3_arm3_v2.pt`), pre-exported `banned_keys.txt` (0 CASMI reads),
    and the production code tarball (`pipeline/` + `clean/`).
  - Supports multi-segment resumable training (`--resume-from <local_resume_state.pt>`) with
    soft wall-clock cap so EMA checkpoints + `resume_state.pt` always sync back cleanly.
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.colab_client import (  # noqa: E402
    ColabSession,
    build_code_tarball,
    compute_cu_budget_check,
    sha256_file,
)
from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

PACK_REQUIRED_FILES: tuple[str, ...] = (
    "molecules.parquet",
    "real_spectra.parquet",
    "sim_spectra.parquet",
    "formula_hard_negatives_tanimoto_v2_csr.npz",
)
REMOTE_WORK = "/content/w13c2_flare"
REMOTE_PACK = f"{REMOTE_WORK}/pack"
REMOTE_OUT = f"{REMOTE_WORK}/out"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def resolve_gpu_train_params(
    allocated_gpu: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Select GPU-appropriate micro-batch / grad-accum / checkpointing / memory-bank settings.

    - `A100` / `H100`: native `batch_size=512, grad_accum=1, grad_checkpointing=False, memory_bank_size=0` (unchanged).
    - `L4` / `T4`: `batch_size=128, grad_accum=4, grad_checkpointing=True, memory_bank_size=384`
      (`effective_batch = 512`, full `128 + 384 = 512` InfoNCE negatives per micro-batch!).
    """
    gpu_u = str(allocated_gpu or "").strip().upper()
    if gpu_u in ("A100", "H100"):
        bs = int(args.batch_size)
        ga = max(1, int(args.grad_accum))
        gc = bool(args.grad_checkpointing)
        mb = max(0, int(args.memory_bank_size))
    else:
        bs = 128
        ga = 4
        gc = True
        mb = 384
    eff = bs * ga
    if eff < 256:
        raise ValueError(
            f"W13-C2 requires full-horizon effective batch_size (batch_size * grad_accum) >= 256, got {bs} * {ga} = {eff}"
        )
    return {
        "gpu": gpu_u or "UNKNOWN",
        "batch_size": bs,
        "grad_accum": ga,
        "effective_batch": eff,
        "grad_checkpointing": gc,
        "memory_bank_size": mb,
    }


def build_remote_train_cmd(args: argparse.Namespace, *, allocated_gpu: str | None = None) -> list[str]:
    wall_cap = max(300, int(args.timeout_seconds) - 360)
    gp = resolve_gpu_train_params(allocated_gpu or args.gpu, args)
    cmd = [
        "python3",
        "-u",
        "-I",
        f"{REMOTE_WORK}/code/pipeline/flare/train_v3_proper.py",
        "--run-name",
        args.run_name,
        "--pack-dir",
        REMOTE_PACK,
        "--out-dir",
        REMOTE_OUT,
        "--ranker-init",
        f"{REMOTE_WORK}/ranker_v2_v2_A_best_ema.pt",
        "--glacier-init",
        f"{REMOTE_WORK}/s3_arm3_v2.pt",
        "--banned-keys-file",
        f"{REMOTE_WORK}/banned_keys.txt",
        "--epochs",
        str(args.epochs),
        "--steps-per-epoch",
        str(args.steps_per_epoch),
        "--batch-size",
        str(gp["batch_size"]),
        "--grad-accum",
        str(gp["grad_accum"]),
        "--memory-bank-size",
        str(gp["memory_bank_size"]),
        "--e180-frac",
        str(args.e180_frac),
        "--other-real-frac",
        str(args.other_real_frac),
        "--sim-frac",
        str(args.sim_frac),
        "--max-neg-per-batch",
        str(args.max_neg_per_batch),
        "--k-negatives",
        str(args.k_negatives),
        "--curriculum-final-share",
        str(args.curriculum_final_share),
        "--lr-dreams",
        str(args.lr_dreams),
        "--lr-graphormer",
        str(args.lr_graphormer),
        "--lr-heads",
        str(args.lr_heads),
        "--max-scale",
        str(args.max_scale),
        "--ema-decay",
        str(args.ema_decay),
        "--checkpoint-every-steps",
        str(args.checkpoint_every_steps),
        "--val-every-epochs",
        str(args.val_every_epochs),
        "--workers",
        str(args.workers),
        "--seed",
        str(args.seed),
        "--max-wall-seconds",
        str(wall_cap),
    ]
    if gp["grad_checkpointing"]:
        cmd.append("--grad-checkpointing")
    return cmd


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Colab A100 launcher for W13-C2 FLARE v3_proper")
    ap.add_argument("--session", default="w13c2-flare-a100", help="Named Colab session (-s)")
    ap.add_argument("--gpu", default="A100", help="Primary Colab GPU (A100 recommended for B=512)")
    ap.add_argument("--fallback-gpu", default="", help="Optional fallback GPU list")
    ap.add_argument("--timeout-seconds", type=int, default=3000, help="Per-segment Colab timeout (<= 3300s)")
    ap.add_argument("--max-cu-budget", type=float, default=12.0, help="Per-segment worst-case CU cap")
    ap.add_argument("--run-name", default="flare_v3_proper")
    ap.add_argument("--pack-dir", type=Path, default=INPUTS / "w13_unified_timstof_pack")
    ap.add_argument("--ranker-init", type=Path, default=INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_A_best_ema.pt")
    ap.add_argument("--glacier-init", type=Path, default=INPUTS / "glacier" / "s3_arm3_v2.pt")
    ap.add_argument("--out-dir", type=Path, default=OUT / "track3_w13c_flare_proper")
    ap.add_argument("--resume-from", type=Path, default=None, help="Optional local resume_state.pt to continue training")

    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--steps-per-epoch", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--memory-bank-size", type=int, default=0)
    ap.add_argument("--e180-frac", type=float, default=0.275)
    ap.add_argument("--other-real-frac", type=float, default=0.225)
    ap.add_argument("--sim-frac", type=float, default=0.500)
    ap.add_argument("--max-neg-per-batch", type=int, default=384)
    ap.add_argument("--k-negatives", type=int, default=2)
    ap.add_argument("--curriculum-final-share", type=float, default=0.35)
    ap.add_argument("--lr-dreams", type=float, default=3e-5)
    ap.add_argument("--lr-graphormer", type=float, default=5e-5)
    ap.add_argument("--lr-heads", type=float, default=5e-4)
    ap.add_argument("--max-scale", type=float, default=150.0)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--checkpoint-every-steps", type=int, default=1500)
    ap.add_argument("--val-every-epochs", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--dry-run", action="store_true", help="Verify local inputs, tarball, and CU budget without calling Colab")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if int(args.batch_size) * max(1, int(args.grad_accum)) < 256:
        raise ValueError(
            f"W13-C2 requires full-horizon effective batch_size (batch_size * grad_accum) >= 256 (recommended 512), "
            f"got {args.batch_size} * {args.grad_accum} = {int(args.batch_size) * max(1, int(args.grad_accum))}"
        )

    # 1. Verify all local inputs upfront
    missing: list[str] = []
    local_files: list[tuple[str, Path]] = []
    for fn in PACK_REQUIRED_FILES:
        p = args.pack_dir / fn
        if not p.is_file():
            missing.append(str(p))
        else:
            local_files.append((f"{REMOTE_PACK}/{fn}", p))
    for name, p in (("ranker_init", args.ranker_init), ("glacier_init", args.glacier_init)):
        if not p.is_file():
            missing.append(f"{name}: {p}")
        else:
            local_files.append((f"{REMOTE_WORK}/{p.name}", p))
    if args.resume_from is not None and not args.resume_from.is_file():
        missing.append(f"resume_from: {args.resume_from}")
    if missing:
        raise FileNotFoundError(f"Missing required local files: {missing}")

    budget = compute_cu_budget_check(args.gpu, args.fallback_gpu or None, args.timeout_seconds, args.max_cu_budget)
    if not budget["within_budget"]:
        raise RuntimeError(f"CU budget check failed: {json.dumps(budget)}")

    gpu_profiles = {
        g: {
            **resolve_gpu_train_params(g, args),
            "remote_cmd": build_remote_train_cmd(args, allocated_gpu=g),
        }
        for g in budget["candidate_gpus"]
    }
    log(f"CU budget check PASS: {json.dumps(budget)}")

    with tempfile.TemporaryDirectory(prefix="w13c2_stage_") as td:
        td_path = Path(td)
        tar_path = td_path / "code.tar.gz"
        built_tar = build_code_tarball(tar_path, root=ROOT)
        tar_bytes = built_tar.stat().st_size
        tar_sha = sha256_file(built_tar)
        log(f"Built code tarball: {tar_bytes / (1024 * 1024):.2f} MiB (sha256={tar_sha[:12]}...)")

        banned_keys, bstats = collect_banned_keys()
        banned_txt = td_path / "banned_keys.txt"
        banned_txt.write_text("\n".join(sorted(banned_keys)) + "\n", encoding="utf-8")
        log(f"Exported banned_keys.txt: {len(banned_keys):,} keys (casmi_files_read={bstats.get('casmi_files_read', 0)})")

        if args.dry_run:
            summary = {
                "dry_run": True,
                "session": args.session,
                "budget": budget,
                "code_tarball": {"bytes": tar_bytes, "sha256": tar_sha},
                "banned_keys_count": len(banned_keys),
                "upload_files": [
                    {"remote": r, "local": str(p), "mib": round(p.stat().st_size / (1024 * 1024), 2)}
                    for r, p in local_files
                ],
                "gpu_profiles": gpu_profiles,
                "remote_cmd": gpu_profiles[budget["candidate_gpus"][0]]["remote_cmd"],
            }
            print(json.dumps(summary, indent=2))
            return 0

        args.out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        gpus = [args.gpu] + [g.strip() for g in args.fallback_gpu.split(",") if g.strip()]

        with ColabSession(
            args.session,
            args.out_dir,
            gpus=gpus,
            log=log,
        ) as sess:
            # Prepare remote workspace & install RDKit / PyArrow if needed
            sess.exec_python(
                f"""
import os, subprocess, sys
for d in ({REMOTE_WORK!r}, {REMOTE_PACK!r}, {REMOTE_OUT!r}, "{REMOTE_WORK}/code"):
    os.makedirs(d, exist_ok=True)
try:
    import rdkit, pyarrow
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "rdkit", "pyarrow"])
print("REMOTE_ENV_READY")
""",
                remote_timeout=180,
                local_timeout=210,
            )

            # Upload code tarball + banned_keys + pack + init checkpoints
            sess.upload_file_chunked(built_tar, f"{REMOTE_WORK}/code.tar.gz")
            sess.exec_python(
                f"""
import tarfile
with tarfile.open("{REMOTE_WORK}/code.tar.gz", "r:gz") as tf:
    tf.extractall("{REMOTE_WORK}/code")
print("CODE_EXTRACTED")
""",
                remote_timeout=60,
                local_timeout=90,
            )
            sess.upload_file_chunked(banned_txt, f"{REMOTE_WORK}/banned_keys.txt")
            for rpath, lpath in local_files:
                sess.upload_file_chunked(lpath, rpath)
            if args.resume_from is not None:
                sess.upload_file_chunked(args.resume_from, f"{REMOTE_OUT}/resume_state.pt")

            # Resolve GPU-specific training command from ACTUAL allocated GPU (`sess.allocated_gpu`)!
            alloc_gpu = str(getattr(sess, "allocated_gpu", None) or args.gpu)
            active_profile = resolve_gpu_train_params(alloc_gpu, args)
            remote_cmd = build_remote_train_cmd(args, allocated_gpu=alloc_gpu)
            log(f"Allocated GPU={alloc_gpu} -> profile={json.dumps(active_profile)}")

            # Launch detached training job (`train_v3_proper.py` sets sys.path itself under `python3 -u -I`)
            remote_cmd_str = (
                f"cd {REMOTE_WORK}/code && OMP_NUM_THREADS=1 "
                + " ".join(shlex.quote(x) for x in remote_cmd)
            )
            job_prefix = f"{REMOTE_OUT}/train"
            sess.launch_detached(remote_cmd_str, job_prefix=job_prefix)
            poll_res = sess.poll_remote_job(
                job_prefix=job_prefix,
                timeout_seconds=args.timeout_seconds,
                stall_timeout_seconds=600,
            )
            log(f"Remote job finished: {json.dumps(poll_res)}")

            # Download EMA checkpoints, records, resume_state, and train.log
            dl_names = [
                f"{args.run_name}_ema.pt",
                f"{args.run_name}_ema.record.json",
                f"{args.run_name}_best_ema.pt",
                f"{args.run_name}_best_ema.record.json",
                "resume_state.pt",
                "train.log",
            ]
            downloaded: dict[str, Any] = {}
            for fn in dl_names:
                r_p = f"{REMOTE_OUT}/{fn}"
                l_p = args.out_dir / fn
                try:
                    sess.download_file_chunked(r_p, l_p)
                    downloaded[fn] = {
                        "path": str(l_p),
                        "bytes": l_p.stat().st_size,
                        "sha256": sha256_file(l_p),
                    }
                except Exception as exc:
                    log(f"Skipping optional remote file {fn}: {exc}")

        elapsed = round(time.monotonic() - t0, 2)
        meta = {
            "session": args.session,
            "elapsed_s": elapsed,
            "budget": budget,
            "poll_result": poll_res,
            "downloaded": downloaded,
        }
        (args.out_dir / "colab_run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        log(f"Saved Colab run metadata -> {args.out_dir / 'colab_run_meta.json'}")

        # Run local model_health.py check on downloaded EMA record
        ema_rec = args.out_dir / f"{args.run_name}_ema.record.json"
        if ema_rec.is_file():
            rc = subprocess.call([sys.executable, "-I", str(ROOT / "pipeline" / "model_health.py"), str(ema_rec)])
            log(f"model_health.py exit code: {rc}")
            return int(rc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
