"""Coordinator-only Colab L4/A100 launcher for W13-C3 GLACIER v3 (`PG-04` frag-subgraph init + post-decoder skip).

Uses exact `pipeline.colab_client.ColabSession` bound-method signatures:
  - `exec_python(code, ...)`
  - `upload_file_chunked(local_path, remote_path, ...)`
  - `launch_detached(remote_cmd, job_prefix=...)`
  - `poll_remote_job(job_prefix=..., timeout_seconds=..., stall_timeout_seconds=...)`
  - `download_file_chunked(remote_path, local_path, ...)`

Supports `--dry-run` (0 CU, zero Colab CLI calls), `enforce_cu_budget`, soft wall-clock cap,
`resume_state.pt` upload/download, and automatic `pipeline.model_health.check_record` verification.
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.colab_client import (
    ColabSession,
    build_code_tarball,
    enforce_cu_budget,
)
from pipeline.model_health import check_record
from pipeline.paths import INPUTS, OUT


def _tar_dir(src_dir: Path, dst_tar: Path) -> Path:
    dst_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_tar.with_name(f".{dst_tar.name}.tmp")
    with tarfile.open(tmp, "w:gz") as tf:
        for p in sorted(src_dir.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=str(p.relative_to(src_dir)))
    tmp.replace(dst_tar)
    return dst_tar


def build_remote_train_cmd(
    *,
    steps: int,
    n_replay: int,
    n_close_pairs: int,
    lambda_diff: float,
    lambda_anchor: float,
    lambda_anticollapse: float,
    init_gate_logit: float,
    lr_new: float,
    lr_dec: float,
    lr_enc: float,
    gpu_type: str,
    soft_minutes: float,
    max_cu: float,
    has_resume: bool,
    seed: int,
    timeout_margin_minutes: float = 5.0,
) -> str:
    # Give GNU `timeout -s INT` a +5 min margin above Python's own `--max-minutes` soft cap so Python
    # exits 0 cleanly (saving final checkpoints) instead of racing timeout into rc=124.
    hard_timeout_sec = max(420, int((float(soft_minutes) + float(timeout_margin_minutes)) * 60))
    resume_arg = " --resume-state /content/w13c3_inputs/resume_state.pt" if has_resume else ""
    return (
        f"timeout -s INT {hard_timeout_sec} env --default-signal=INT PYTHONPATH=/content/w13c3_code "
        f"python3 -u /content/w13c3_code/train_glacier_v3.py "
        f"--init /content/w13c3_inputs/s3_arm3_v2.pt "
        f"--pack-dir /content/w13c3_inputs/pack_pos "
        f"--out-dir /content/w13c3_out "
        f"--steps {int(steps)} --n-replay {int(n_replay)} --n-close-pairs {int(n_close_pairs)} "
        f"--lambda-diff {float(lambda_diff)} --lambda-anchor {float(lambda_anchor)} "
        f"--lambda-anticollapse {float(lambda_anticollapse)} --init-gate-logit {float(init_gate_logit)} "
        f"--lr-new {float(lr_new)} --lr-dec {float(lr_dec)} --lr-enc {float(lr_enc)} "
        f"--amp-dtype bf16 --eval-every 250 --log-every 50 "
        f"--gpu-type {gpu_type} --max-minutes {float(soft_minutes):.1f} --max-cu {float(max_cu):.2f} "
        f"--device cuda --seed {int(seed)}{resume_arg}"
    )


def run_colab_train(
    *,
    session: str = "w13c3-glacier-v3",
    gpu: str = "L4",
    fallback_gpu: str = "",
    init_ckpt: Path | None = None,
    pack_dir: Path | None = None,
    out_dir: Path | None = None,
    resume_state: Path | None = None,
    steps: int = 3000,
    n_replay: int = 12,
    n_close_pairs: int = 8,
    lambda_diff: float = 2.0,
    lambda_anchor: float = 0.05,
    lambda_anticollapse: float = 0.5,
    init_gate_logit: float = -1.0,
    lr_new: float = 2e-4,
    lr_dec: float = 4e-5,
    lr_enc: float = 2e-5,
    timeout_seconds: int = 3000,
    soft_minutes: float = 42.0,
    stall_timeout_seconds: int = 600,
    max_cu_budget: float = 2.5,
    allow_low_cu: bool = False,
    seed: int = 0,
    dry_run: bool = False,
    session_cls: type[ColabSession] = ColabSession,
) -> dict[str, Any]:
    init_ckpt = Path(init_ckpt) if init_ckpt is not None else (INPUTS / "glacier" / "s3_arm3_v2.pt")
    pack_dir = Path(pack_dir) if pack_dir is not None else (OUT / "w13c3_glacier_v3" / "pack_pos_v2")
    out_dir = Path(out_dir) if out_dir is not None else (OUT / "w13c3_glacier_v3" / "run2")
    train_script = Path(__file__).resolve().parent / "train_glacier_v3.py"
    model_health_script = ROOT / "pipeline" / "model_health.py"

    fb_list = [g.strip() for g in str(fallback_gpu).split(",") if g.strip()]
    cu_check = enforce_cu_budget(gpu, fb_list, timeout_seconds, max_cu_budget)
    has_resume = bool(resume_state is not None and Path(resume_state).is_file())
    remote_cmd = build_remote_train_cmd(
        steps=steps,
        n_replay=n_replay,
        n_close_pairs=n_close_pairs,
        lambda_diff=lambda_diff,
        lambda_anchor=lambda_anchor,
        lambda_anticollapse=lambda_anticollapse,
        init_gate_logit=init_gate_logit,
        lr_new=lr_new,
        lr_dec=lr_dec,
        lr_enc=lr_enc,
        gpu_type=gpu,
        soft_minutes=soft_minutes,
        max_cu=max_cu_budget,
        has_resume=has_resume,
        seed=seed,
    )

    plan = {
        "schema_version": "w13c3_glacier_v3_colab_plan/v1",
        "dry_run": bool(dry_run),
        "session": session,
        "gpus": [gpu, *fb_list],
        "cu_budget_check": cu_check,
        "init_ckpt": str(init_ckpt),
        "pack_dir": str(pack_dir),
        "out_dir": str(out_dir),
        "resume_state": str(resume_state) if has_resume else None,
        "remote_cmd": remote_cmd,
    }
    if dry_run:
        print(json.dumps(plan, indent=2), flush=True)
        return plan

    if not init_ckpt.is_file():
        raise FileNotFoundError(f"Missing init checkpoint: {init_ckpt}")
    if not (pack_dir / "train_spectra.parquet").is_file():
        raise FileNotFoundError(f"Missing training pack in {pack_dir}; run build_pack.py first")

    out_dir.mkdir(parents=True, exist_ok=True)
    staging = out_dir / "_staging"
    staging.mkdir(parents=True, exist_ok=True)
    code_tar = build_code_tarball(staging / "w13c3_code.tar.gz", root=ROOT)
    pack_tar = _tar_dir(pack_dir, staging / "pack_pos.tar.gz")

    t0 = time.time()
    ledger_path = out_dir / "colab_cu_ledger.jsonl"
    with session_cls(
        session,
        out_dir,
        gpus=[gpu, *fb_list],
        allow_low_cu=allow_low_cu,
        ledger_path=ledger_path,
        ledger_extra={"experiment": "w13c3_glacier_v3", "steps": int(steps)},
    ) as sess:
        sess.exec_python(
            "import os\n"
            "for d in ('/content/w13c3_code', '/content/w13c3_inputs/pack_pos', '/content/w13c3_out', '/content/w13c3_job'):\n"
            "    os.makedirs(d, exist_ok=True)\n"
            "print('DIRS_OK', flush=True)\n",
            remote_timeout=60,
            local_timeout=90,
        )
        sess.upload_file_chunked(code_tar, "/content/w13c3_code.tar.gz")
        sess.upload_file_chunked(train_script, "/content/w13c3_code/train_glacier_v3.py")
        sess.upload_file_chunked(init_ckpt, "/content/w13c3_inputs/s3_arm3_v2.pt")
        sess.upload_file_chunked(pack_tar, "/content/w13c3_inputs/pack_pos.tar.gz")
        if has_resume and resume_state is not None:
            sess.upload_file_chunked(Path(resume_state), "/content/w13c3_inputs/resume_state.pt")

        sess.exec_python(
            "import subprocess, tarfile\n"
            "with tarfile.open('/content/w13c3_code.tar.gz', 'r:gz') as tf:\n"
            "    tf.extractall('/content/w13c3_code')\n"
            "with tarfile.open('/content/w13c3_inputs/pack_pos.tar.gz', 'r:gz') as tf:\n"
            "    tf.extractall('/content/w13c3_inputs/pack_pos')\n"
            "try:\n"
            "    import rdkit, pyarrow\n"
            "except ImportError:\n"
            "    subprocess.run(['pip', 'install', '-q', 'rdkit', 'pyarrow'], check=True)\n"
            "print('SETUP_OK', flush=True)\n",
            remote_timeout=180,
            local_timeout=240,
        )
        # Upload pipeline/model_health.py right after tarball extraction (not in BUNDLE_INCLUDE_FILES)
        sess.upload_file_chunked(model_health_script, "/content/w13c3_code/pipeline/model_health.py")

        sess.launch_detached(remote_cmd, job_prefix="/content/w13c3_job/train")
        poll_res = sess.poll_remote_job(
            job_prefix="/content/w13c3_job/train",
            timeout_seconds=timeout_seconds,
            stall_timeout_seconds=stall_timeout_seconds,
        )

        required_artifacts = (
            "best.pt",
            "best.record.json",
            "last.pt",
            "last.record.json",
            "resume_state.pt",
            "train_summary.json",
        )
        downloaded: dict[str, str] = {}
        for fname in required_artifacts:
            r_p = f"/content/w13c3_out/{fname}"
            l_p = out_dir / fname
            downloaded[fname] = sess.download_file_chunked(r_p, l_p)

    # Verify model health locally (fail-closed)
    health_failures: dict[str, list[str]] = {}
    for rec_name in ("best.record.json", "last.record.json"):
        rec_p = out_dir / rec_name
        if rec_p.is_file():
            fails = check_record(json.loads(rec_p.read_text(encoding="utf-8")))
            health_failures[rec_name] = fails

    result = {
        **plan,
        "poll_result": poll_res,
        "downloaded_sha256": downloaded,
        "model_health_failures": health_failures,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "colab_run_report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--session", default="w13c3-glacier-v3")
    ap.add_argument("--gpu", default="L4")
    ap.add_argument("--fallback-gpu", default="")
    ap.add_argument("--init-ckpt", type=Path, default=None)
    ap.add_argument("--pack-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--resume-state", type=Path, default=None)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--n-replay", type=int, default=12)
    ap.add_argument("--n-close-pairs", type=int, default=8)
    ap.add_argument("--lambda-diff", type=float, default=2.0)
    ap.add_argument("--lambda-anchor", type=float, default=0.05)
    ap.add_argument("--lambda-anticollapse", type=float, default=0.5)
    ap.add_argument("--init-gate-logit", type=float, default=-1.0)
    ap.add_argument("--lr-new", type=float, default=2e-4)
    ap.add_argument("--lr-dec", type=float, default=4e-5)
    ap.add_argument("--lr-enc", type=float, default=2e-5)
    ap.add_argument("--timeout-seconds", type=int, default=3000)
    ap.add_argument("--soft-minutes", type=float, default=42.0)
    ap.add_argument("--stall-timeout-seconds", type=int, default=600)
    ap.add_argument("--max-cu-budget", type=float, default=2.5)
    ap.add_argument("--allow-low-cu", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    run_colab_train(
        session=args.session,
        gpu=args.gpu,
        fallback_gpu=args.fallback_gpu,
        init_ckpt=args.init_ckpt,
        pack_dir=args.pack_dir,
        out_dir=args.out_dir,
        resume_state=args.resume_state,
        steps=args.steps,
        n_replay=args.n_replay,
        n_close_pairs=args.n_close_pairs,
        lambda_diff=args.lambda_diff,
        lambda_anchor=args.lambda_anchor,
        lambda_anticollapse=args.lambda_anticollapse,
        init_gate_logit=args.init_gate_logit,
        lr_new=args.lr_new,
        lr_dec=args.lr_dec,
        lr_enc=args.lr_enc,
        timeout_seconds=args.timeout_seconds,
        soft_minutes=args.soft_minutes,
        stall_timeout_seconds=args.stall_timeout_seconds,
        max_cu_budget=args.max_cu_budget,
        allow_low_cu=args.allow_low_cu,
        seed=args.seed,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
