"""Colab GPU launcher for Wave 2-E: Anti-Memorization Differential Listwise Cross-Candidate
Set-Transformer (`exp-w2-diff-reranker`, Track 3 CHO), built on shared `pipeline/colab_client.py`.

Operational safety & budget guards (`AGENTS.md` + `COLAB_OPERATIONS.md`):
  - Uses `ColabSession` enforcing `colab usage` (`min_cu=1000.0`), `colab sessions`
    (`max_active_sessions=2`), isolated per-session `--config`, GPU fallback `L4 -> A100 -> T4`,
    and unconditional `colab stop` in `__exit__`.
  - Enforces `--max-cu-budget` (default `8.0` CU; expected L4 run ~`0.5-1.5` CU) across primary
    AND all fallback GPUs via `compute_cu_budget_check` BEFORE allocating any VM.
  - Immediately downloads `diff_reranker_best.pt`, `diff_reranker_best.record.json`, and
    `train_log.json` before any scoring or teardown, and verifies SHA-256 + `load_checkpoint(..., strict=True)`.

Subcommands:
  plan   0-CU local dry run verifying pack, leakage_audit.json, tarball, SHA-256s, and CU budget
         (NEVER calls `colab`!).
  train  Allocate Colab GPU (coordinator ONLY after fresh read-only pre-run review `PASS`!),
         train, download checkpoint & logs, verify health gates, and stop VM.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import colab_client as CC  # noqa: E402
from pipeline.isomer_rank.diff_reranker import load_checkpoint  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

DEFAULT_PACK = OUT / "track3_diff_reranker" / "train_pack"
DEFAULT_OUT = OUT / "track3_diff_reranker" / "colab_run"
DEFAULT_COLAB_DIR = OUT / "track3_diff_reranker" / "colab"
REMOTE_ROOT = "/content/diff_reranker"
TRAIN_SCRIPT_REL = "pipeline/results/track3_diff_reranker/train_diff_reranker.py"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def verify_pack_and_budget(
    *,
    pack_dir: Path,
    gpu: str,
    fallback_gpus: list[str],
    timeout_seconds: int,
    max_cu_budget: float,
) -> dict[str, Any]:
    train_npz = pack_dir / "train_pack.npz"
    val_npz = pack_dir / "val_pack.npz"
    audit_json = pack_dir / "leakage_audit.json"
    for p in (train_npz, val_npz, audit_json):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required pack artifact: {p}")

    audit = json.loads(audit_json.read_text())
    for k in (
        "leak_train_vs_banned_full",
        "leak_train_vs_banned_ik14",
        "leak_val_vs_banned_full",
        "leak_val_vs_banned_ik14",
        "leak_train_vs_val_ik14",
        "casmi_files_read",
    ):
        if int(audit.get(k, -1)) != 0:
            raise RuntimeError(f"Leakage / CASMI audit check failed: {k}={audit.get(k)!r}")

    budget = CC.compute_cu_budget_check(
        gpu=gpu,
        fallback_gpu=fallback_gpus,
        timeout_seconds=timeout_seconds,
        max_cu_budget=max_cu_budget,
    )
    if not budget.get("within_budget", False):
        raise RuntimeError(f"CU budget check failed: {budget}")

    return {
        "pack_dir": str(pack_dir),
        "train_pack_bytes": train_npz.stat().st_size,
        "train_pack_sha256": CC.sha256_file(train_npz),
        "val_pack_bytes": val_npz.stat().st_size,
        "val_pack_sha256": CC.sha256_file(val_npz),
        "audit": audit,
        "budget": budget,
    }


def build_diff_code_tarball(bundle_path: Path) -> Path:
    """Build production tarball + `train_diff_reranker.py`."""
    inc_files = tuple(CC.BUNDLE_INCLUDE_FILES) + (TRAIN_SCRIPT_REL,)
    return CC.build_code_tarball(bundle_path, root=ROOT, include_files=inc_files)


def cmd_plan(args: argparse.Namespace) -> None:
    fallbacks = [g.strip() for g in args.fallback_gpu.split(",") if g.strip()]
    info = verify_pack_and_budget(
        pack_dir=args.pack_dir,
        gpu=args.gpu,
        fallback_gpus=fallbacks,
        timeout_seconds=args.timeout_seconds,
        max_cu_budget=args.max_cu_budget,
    )
    args.colab_dir.mkdir(parents=True, exist_ok=True)
    tar_path = args.colab_dir / "diff_reranker_code.tar.gz"
    build_diff_code_tarball(tar_path)
    info["code_tarball_bytes"] = tar_path.stat().st_size
    info["code_tarball_sha256"] = CC.sha256_file(tar_path)
    info["exact_train_command"] = (
        f".venv/bin/python -I pipeline/results/track3_diff_reranker/colab_train_diff_reranker.py train "
        f"--session {args.session} --gpu {args.gpu} --fallback-gpu {args.fallback_gpu} "
        f"--timeout-seconds {args.timeout_seconds} --max-cu-budget {args.max_cu_budget} "
        f"--epochs {args.epochs} --batch-size {args.batch_size} --lr {args.lr}"
    )
    plan_path = args.colab_dir / "plan.json"
    plan_path.write_text(json.dumps(info, indent=2) + "\n")
    log(
        f"PLAN OK (0 CU): train_pack={info['train_pack_bytes']/1e6:.1f} MB, "
        f"val_pack={info['val_pack_bytes']/1e6:.1f} MB, "
        f"code_tar={info['code_tarball_bytes']/1e6:.2f} MB, "
        f"worst_case_cu={info['budget'].get('worst_case_cu', 'n/a')} <= {args.max_cu_budget}"
    )
    log(f"Plan written to {plan_path}")


def cmd_train(args: argparse.Namespace) -> None:
    fallbacks = [g.strip() for g in args.fallback_gpu.split(",") if g.strip()]
    info = verify_pack_and_budget(
        pack_dir=args.pack_dir,
        gpu=args.gpu,
        fallback_gpus=fallbacks,
        timeout_seconds=args.timeout_seconds,
        max_cu_budget=args.max_cu_budget,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.colab_dir.mkdir(parents=True, exist_ok=True)

    tar_path = args.colab_dir / "diff_reranker_code.tar.gz"
    build_diff_code_tarball(tar_path)

    gpu_order = tuple([args.gpu] + [g for g in fallbacks if g != args.gpu])
    with CC.ColabSession(
        args.session,
        args.colab_dir,
        gpus=gpu_order,
        min_cu=1000.0,
        max_active_sessions=2,
        ledger_extra={"experiment": "exp-w2-diff-reranker", "budget": info["budget"]},
        log=log,
    ) as sess:
        cfg_path = sess.config_path
        # 0. Create remote directories BEFORE uploading (Jupyter Contents API returns HTTP 500 otherwise)
        mkdir_code = (
            "import pathlib\n"
            f"root = pathlib.Path({REMOTE_ROOT!r})\n"
            "for sub in ('', 'code', 'repo', 'pack', 'out', 'job'):\n"
            "    (root / sub if sub else root).mkdir(parents=True, exist_ok=True)\n"
            "print('MKDIR_OK')\n"
        )
        mkdir_res = CC.exec_python(sess.session, mkdir_code, cfg_path, log=log)
        if "MKDIR_OK" not in (getattr(mkdir_res, "stdout", "") or ""):
            raise RuntimeError(f"Remote mkdir failed (missing MKDIR_OK): {getattr(mkdir_res, 'stdout', '')!r}")

        # 1. Upload code tarball + packs
        CC.upload_file_chunked(sess.session, tar_path, f"{REMOTE_ROOT}/code.tar.gz", cfg_path, log=log)
        CC.upload_file_chunked(
            sess.session,
            args.pack_dir / "train_pack.npz",
            f"{REMOTE_ROOT}/pack/train_pack.npz",
            cfg_path,
            log=log,
        )
        CC.upload_file_chunked(
            sess.session,
            args.pack_dir / "val_pack.npz",
            f"{REMOTE_ROOT}/pack/val_pack.npz",
            cfg_path,
            log=log,
        )

        # 2. Extract code and launch detached training job
        extract_code = (
            "import pathlib, tarfile\n"
            f"p = pathlib.Path({REMOTE_ROOT!r})\n"
            "(p / 'repo').mkdir(parents=True, exist_ok=True)\n"
            "(p / 'out').mkdir(parents=True, exist_ok=True)\n"
            "with tarfile.open(p / 'code.tar.gz') as tf:\n"
            "    tf.extractall(p / 'repo')\n"
            "print('EXTRACTED_OK')\n"
        )
        extract_res = CC.exec_python(sess.session, extract_code, cfg_path, log=log)
        if "EXTRACTED_OK" not in (getattr(extract_res, "stdout", "") or ""):
            raise RuntimeError(f"Remote extract failed (missing EXTRACTED_OK): {getattr(extract_res, 'stdout', '')!r}")

        max_train_s = max(300, args.timeout_seconds - 300)
        remote_cmd = (
            f"cd {shlex.quote(REMOTE_ROOT + '/repo')} && "
            f"python3 -I {shlex.quote(TRAIN_SCRIPT_REL)} "
            f"--pack-dir {shlex.quote(REMOTE_ROOT + '/pack')} "
            f"--out-dir {shlex.quote(REMOTE_ROOT + '/out')} "
            f"--epochs {int(args.epochs)} "
            f"--twin-epochs {int(args.twin_epochs)} "
            f"--batch-size {int(args.batch_size)} "
            f"--lr {float(args.lr)} "
            f"--max-train-seconds {int(max_train_s)} "
            f"--device cuda"
        )
        CC.launch_detached_job(sess.session, remote_cmd, cfg_path, job_prefix=f"{REMOTE_ROOT}/job/train", log=log)
        poll_res = CC.poll_remote_job(
            sess.session,
            cfg_path,
            job_prefix=f"{REMOTE_ROOT}/job/train",
            timeout_seconds=args.timeout_seconds,
            stall_timeout_seconds=600,
            poll_interval_seconds=30,
            log=log,
        )
        log(f"Remote training finished: {poll_res}")

        # 3. Immediately download checkpoint + record + train_log before teardown
        for fname in ("diff_reranker_best.pt", "diff_reranker_best.record.json", "train_log.json"):
            CC.download_file_chunked(
                sess.session,
                f"{REMOTE_ROOT}/out/{fname}",
                args.out_dir / fname,
                cfg_path,
                log=log,
            )

    # 4. Local strict verification after VM is stopped
    ckpt_path = args.out_dir / "diff_reranker_best.pt"
    rec_path = args.out_dir / "diff_reranker_best.record.json"
    rec = json.loads(rec_path.read_text())
    actual_sha = CC.sha256_file(ckpt_path)
    if actual_sha != rec.get("checkpoint_sha256"):
        raise RuntimeError(f"SHA-256 mismatch: expected {rec.get('checkpoint_sha256')}, got {actual_sha}")
    model, _meta = load_checkpoint(ckpt_path, device="cpu", strict=True)
    health = rec.get("health", {})
    log(
        f"DOWNLOAD & VERIFY OK: {ckpt_path} ({ckpt_path.stat().st_size/1e6:.2f} MB), "
        f"params={model.param_count():,}, health_passed={health.get('passed')}, "
        f"alpha={health.get('alpha')}, logit_scale={health.get('logit_scale')}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "train"):
        p = sub.add_parser(name)
        p.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK)
        p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
        p.add_argument("--colab-dir", type=Path, default=DEFAULT_COLAB_DIR)
        p.add_argument("--session", default="diff-reranker-1")
        p.add_argument("--gpu", default="L4")
        p.add_argument("--fallback-gpu", default="T4,A100")
        p.add_argument("--timeout-seconds", type=int, default=1800)
        p.add_argument("--max-cu-budget", type=float, default=8.0)
        p.add_argument("--epochs", type=int, default=16)
        p.add_argument("--twin-epochs", type=int, default=6)
        p.add_argument("--batch-size", type=int, default=64)
        p.add_argument("--lr", type=float, default=3e-4)

    args = ap.parse_args()
    if args.cmd == "plan":
        cmd_plan(args)
    else:
        cmd_train(args)


if __name__ == "__main__":
    main()
