"""Colab GPU launcher for FLARE-Cross v2 (`exp-w1-flare-cross-v2`) using `pipeline/colab_client.py`.

Operational safety & budget guards:
  - Uses `pipeline.colab_client.ColabSession` (isolated per-session `--config`, >1,000 CU guard,
    2-GPU swarm session cap, unconditional `colab stop -s <name>` in `__exit__`).
  - Defaults to `--gpu L4 --fallback-gpu A100` (per `COLAB_OPERATIONS.md`) with hard per-job
    timeouts `< 3300s` (`--timeout-seconds 3000` for training, `--score-timeout-seconds 1200` for
    chunked `dev04_eval_pack` scoring) and `--max-cu-budget 35.0`.
  - Fail-safe decoupled two-stage remote execution in one GPU session:
      Stage 1: Remote 6-epoch training ONLY (no `dev04_eval_pack` scoring).
      Stage 2: IMMEDIATE SHA-256-verified download of `flare_cross_best_ema.pt`,
               `flare_cross_best_ema.record.json`, `train_log.json`, and `train_job.log`
               BEFORE scoring begins (a scoring issue can NEVER lose trained weights).
      Stage 3: Remote chunked `dev04_eval_pack` scoring (`<= 25,000` unique SMILES/chunk,
               peak host RAM `< 6 GiB`).
      Stage 4: Download `dev04_flare_cross_scores.parquet`, updated `.record.json`, and
               `score_job.log`.
  - Post-download verifies `FlareCrossBondModel.load(..., strict=True)` and health gates.

Modes:
  --mode plan   0-CU local dry run verifying pack, dev04 pack, base checkpoints, sizes, SHA-256s,
                and CU budget (NEVER calls colab!).
  --mode train  Coordinator ONLY after pre-run independent review PASS!
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import colab_client as cc  # noqa: E402
from pipeline.isomer_rank.flare_cross import FlareCrossBondModel  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

DEFAULT_PACK = OUT / "track3_flare_cross" / "train_pack"
DEFAULT_DEV04_PACK = OUT / "track3_flare_cross" / "dev04_eval_pack"
DEFAULT_FLARE_V2 = INPUTS / "flare" / "flare_v2_ema.pt"
DEFAULT_GLACIER_V2 = INPUTS / "glacier" / "s3_arm3_v2.pt"
DEFAULT_OUT = OUT / "track3_flare_cross" / "colab_run"
TRAIN_SCRIPT = ROOT / "pipeline" / "results" / "track3_flare_cross" / "train_flare_cross.py"
REMOTE_ROOT = "/content/flare_cross"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _dir_tar_gz(src_dir: Path, dst_tar: Path) -> Path:
    dst_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dst_tar, "w:gz") as tf:
        for p in sorted(src_dir.iterdir()):
            if p.is_file():
                tf.add(p, arcname=p.name)
    return dst_tar


def build_remote_train_cmd(args: argparse.Namespace) -> str:
    """Build remote training-only command (deliberately omits --dev04-pack so weights download first)."""
    timeout_s = cc.validate_timeout_seconds(int(args.timeout_seconds))
    max_train_s = min(int(args.max_train_seconds), max(300, timeout_s - 240))
    py_cmd = [
        "python3",
        "-u",
        f"{REMOTE_ROOT}/train_flare_cross.py",
        "--pack",
        f"{REMOTE_ROOT}/train_pack",
        "--flare-v2-ckpt",
        f"{REMOTE_ROOT}/flare_v2_ema.pt",
        "--glacier-v2-ckpt",
        f"{REMOTE_ROOT}/s3_arm3_v2.pt",
        "--out",
        f"{REMOTE_ROOT}/out",
        "--device",
        "cuda",
        "--d-cross",
        str(args.d_cross),
        "--n-cross-layers",
        str(args.n_cross_layers),
        "--n-cross-heads",
        str(args.n_cross_heads),
        "--epochs",
        str(args.epochs),
        "--steps-per-epoch",
        str(args.steps_per_epoch),
        "--batch-size",
        str(args.batch_size),
        "--grad-accum",
        str(args.grad_accum),
        "--k-neg",
        str(args.k_neg),
        "--k-inbatch",
        str(args.k_inbatch),
        "--real-frac",
        str(args.real_frac),
        "--lr-spec-backbone",
        str(args.lr_spec_backbone),
        "--lr-spec-cond",
        str(args.lr_spec_cond),
        "--lr-mol-graphormer",
        str(args.lr_mol_graphormer),
        "--lr-heads",
        str(args.lr_heads),
        "--lr-cross-fusion",
        str(args.lr_cross_fusion),
        "--lr-scorer",
        str(args.lr_scorer),
        "--ema-decay",
        str(args.ema_decay),
        "--init-scale",
        str(args.init_scale),
        "--init-beta",
        str(args.init_beta),
        "--val-max-mols",
        str(args.val_max_mols),
        "--max-train-seconds",
        str(max_train_s),
        "--seed",
        str(args.seed),
        "--allow-health-fail",
    ]
    inner = " ".join(shlex.quote(x) for x in py_cmd)
    return f"PYTHONPATH={REMOTE_ROOT}/code timeout -k 30 {timeout_s} {inner}"


def build_remote_score_cmd(args: argparse.Namespace) -> str:
    """Build remote chunked dev04_eval_pack scoring-only command (runs after checkpoint download)."""
    score_timeout_s = cc.validate_timeout_seconds(int(args.score_timeout_seconds))
    py_cmd = [
        "python3",
        "-u",
        f"{REMOTE_ROOT}/train_flare_cross.py",
        "--score-only-ckpt",
        f"{REMOTE_ROOT}/out/flare_cross_best_ema.pt",
        "--dev04-pack",
        f"{REMOTE_ROOT}/dev04_eval_pack",
        "--out",
        f"{REMOTE_ROOT}/out",
        "--device",
        "cuda",
        "--max-unique-smiles-per-chunk",
        str(args.max_unique_smiles_per_chunk),
    ]
    inner = " ".join(shlex.quote(x) for x in py_cmd)
    return f"PYTHONPATH={REMOTE_ROOT}/code timeout -k 30 {score_timeout_s} {inner}"


def _check_combined_cu_budget(args: argparse.Namespace) -> dict[str, Any]:
    """Verify worst-case CU across both train and score stages stays within --max-cu-budget."""
    train_chk = cc.compute_cu_budget_check(
        args.gpu, args.fallback_gpu, int(args.timeout_seconds), float(args.max_cu_budget)
    )
    score_chk = cc.compute_cu_budget_check(
        args.gpu, args.fallback_gpu, int(args.score_timeout_seconds), float(args.max_cu_budget)
    )
    combined_by_gpu = {
        g: round(train_chk["worst_case_cu_by_gpu"][g] + score_chk["worst_case_cu_by_gpu"][g], 3)
        for g in train_chk["candidate_gpus"]
    }
    worst_cu = max(combined_by_gpu.values())
    budget = float(args.max_cu_budget)
    within = all(v <= budget for v in combined_by_gpu.values())
    if not within:
        raise RuntimeError(
            f"Combined train+score worst-case CU {worst_cu:.2f} exceeds --max-cu-budget {budget:.2f} "
            f"(by GPU: {combined_by_gpu})"
        )
    return {
        "candidate_gpus": train_chk["candidate_gpus"],
        "train_timeout_seconds": int(args.timeout_seconds),
        "score_timeout_seconds": int(args.score_timeout_seconds),
        "max_cu_budget": budget,
        "approx_cu_per_hr": train_chk["approx_cu_per_hr"],
        "worst_case_cu_by_gpu": combined_by_gpu,
        "worst_case_cu": worst_cu,
        "within_budget": within,
    }


def run_plan(args: argparse.Namespace) -> dict[str, Any]:
    """0-CU local dry run verifying all inputs, leakage audit, CU budget, and remote commands (NEVER calls colab!)."""
    req_pack = [
        args.pack / "molecules.parquet",
        args.pack / "spectra.parquet",
        args.pack / "structures.parquet",
        args.pack / "isomer_pools.parquet",
        args.pack / "val_panel.parquet",
        args.pack / "leakage_audit.json",
    ]
    req_dev04 = [
        args.dev04_pack / "shortlist.parquet",
        args.dev04_pack / "spectra.parquet",
        args.dev04_pack / "manifest.json",
    ]
    for p in req_pack + req_dev04 + [args.flare_v2_ckpt, args.glacier_v2_ckpt, TRAIN_SCRIPT]:
        if not p.is_file():
            raise FileNotFoundError(f"Missing required input for Colab run: {p}")

    audit = json.loads((args.pack / "leakage_audit.json").read_text())
    if any(int(v) != 0 for v in audit.get("leakage_hits", {}).values()):
        raise RuntimeError(f"Refusing plan: non-zero leakage hits in {args.pack / 'leakage_audit.json'}")
    if int(audit.get("casmi_files_read", -1)) != 0:
        raise RuntimeError("Refusing plan: casmi_files_read != 0")

    budget = _check_combined_cu_budget(args)
    remote_train_cmd = build_remote_train_cmd(args)
    remote_score_cmd = build_remote_score_cmd(args)
    pack_mb = round(sum(p.stat().st_size for p in args.pack.iterdir() if p.is_file()) / (1024 * 1024), 2)
    dev04_mb = round(sum(p.stat().st_size for p in args.dev04_pack.iterdir() if p.is_file()) / (1024 * 1024), 2)
    f2_mb = round(args.flare_v2_ckpt.stat().st_size / (1024 * 1024), 2)
    g2_mb = round(args.glacier_v2_ckpt.stat().st_size / (1024 * 1024), 2)

    cfg_path = Path(args.config) if args.config is not None else cc.session_config_path(args.session, args.out)
    plan = {
        "mode": "plan",
        "session": args.session,
        "config_path": str(cfg_path),
        "gpu_order": budget["candidate_gpus"],
        "budget_check": budget,
        "pack_dir": str(args.pack),
        "pack_mb": pack_mb,
        "dev04_pack_dir": str(args.dev04_pack),
        "dev04_pack_mb": dev04_mb,
        "flare_v2_ckpt": {"path": str(args.flare_v2_ckpt), "mb": f2_mb, "sha256": cc.sha256_file(args.flare_v2_ckpt)},
        "glacier_v2_ckpt": {"path": str(args.glacier_v2_ckpt), "mb": g2_mb, "sha256": cc.sha256_file(args.glacier_v2_ckpt)},
        "total_upload_mb_approx": round(pack_mb + dev04_mb + f2_mb + g2_mb + 2.0, 2),
        "leakage_audit_counts": audit.get("counts", {}),
        "leakage_hits": audit.get("leakage_hits", {}),
        "remote_train_cmd": remote_train_cmd,
        "remote_score_cmd": remote_score_cmd,
        "train_downloads_immediate": [
            "flare_cross_best_ema.pt",
            "flare_cross_best_ema.record.json",
            "train_log.json",
        ],
        "score_downloads": [
            "dev04_flare_cross_scores.parquet",
            "flare_cross_best_ema.record.json",
        ],
    }
    print(json.dumps(plan, indent=2))
    return plan


def run_train(args: argparse.Namespace) -> dict[str, Any]:
    """Allocate Colab GPU via `colab_client.ColabSession`, train -> download weights -> score dev04 -> download scores -> stop VM."""
    plan = run_plan(args)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    gpus = plan["budget_check"]["candidate_gpus"]

    with tempfile.TemporaryDirectory(prefix="flare_cross_stage_") as tmp_s:
        tmp_dir = Path(tmp_s)
        code_tar = cc.build_code_tarball(tmp_dir / "code.tar.gz", root=ROOT)
        pack_tar = _dir_tar_gz(args.pack, tmp_dir / "train_pack.tar.gz")
        dev04_tar = _dir_tar_gz(args.dev04_pack, tmp_dir / "dev04_eval_pack.tar.gz")

        ledger_path = out_dir / "cu_ledger.jsonl"
        sess = cc.ColabSession(
            args.session,
            out_dir,
            gpus=gpus,
            ledger_path=ledger_path,
            ledger_extra={"experiment": "exp-w1-flare-cross-v2"},
        )
        if args.config is not None:
            sess.config_path = Path(args.config)
            sess.config_path.parent.mkdir(parents=True, exist_ok=True)

        with sess:
            log(f"Allocated Colab session -s {args.session} on {sess.allocated_gpu} (config={sess.config_path})")
            # Prepare remote dirs & verify rdkit/pyarrow/torch
            setup_py = (
                "import os, subprocess, sys\n"
                f"for d in ({REMOTE_ROOT!r}, '{REMOTE_ROOT}/code', '{REMOTE_ROOT}/train_pack', '{REMOTE_ROOT}/dev04_eval_pack', '{REMOTE_ROOT}/out'):\n"
                "    os.makedirs(d, exist_ok=True)\n"
                "try:\n"
                "    import rdkit\n"
                "except ImportError:\n"
                "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'rdkit'])\n"
                "import torch, pyarrow, rdkit\n"
                "print('ENV_OK', torch.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')\n"
            )
            res_env = sess.exec_python(setup_py, remote_timeout=240, local_timeout=300)
            log(res_env.stdout.strip())

            # Upload code, trainer script, base checkpoints, train pack, and dev04 pack
            sess.upload_file_chunked(code_tar, f"{REMOTE_ROOT}/code.tar.gz")
            sess.upload_file_chunked(TRAIN_SCRIPT, f"{REMOTE_ROOT}/train_flare_cross.py")
            sess.upload_file_chunked(args.flare_v2_ckpt, f"{REMOTE_ROOT}/flare_v2_ema.pt")
            sess.upload_file_chunked(args.glacier_v2_ckpt, f"{REMOTE_ROOT}/s3_arm3_v2.pt")
            sess.upload_file_chunked(pack_tar, f"{REMOTE_ROOT}/train_pack.tar.gz")
            sess.upload_file_chunked(dev04_tar, f"{REMOTE_ROOT}/dev04_eval_pack.tar.gz")

            unpack_py = (
                "import tarfile\n"
                f"for src, dst in [('code.tar.gz', 'code'), ('train_pack.tar.gz', 'train_pack'), ('dev04_eval_pack.tar.gz', 'dev04_eval_pack')]:\n"
                f"    with tarfile.open(f'{REMOTE_ROOT}/' + src, 'r:gz') as tf:\n"
                f"        tf.extractall(f'{REMOTE_ROOT}/' + dst)\n"
                "print('UNPACK_OK')\n"
            )
            log(sess.exec_python(unpack_py, remote_timeout=180, local_timeout=240).stdout.strip())

            # Stage 1: Remote training ONLY
            remote_train_cmd = build_remote_train_cmd(args)
            log(f"Stage 1 — Launching detached training job: {remote_train_cmd}")
            sess.launch_detached(remote_train_cmd, job_prefix=f"{REMOTE_ROOT}/train_job")
            poll_train = sess.poll_remote_job(
                job_prefix=f"{REMOTE_ROOT}/train_job",
                timeout_seconds=int(args.timeout_seconds),
                stall_timeout_seconds=600,
                poll_interval_seconds=30,
            )
            log(f"Stage 1 training finished cleanly: {poll_train}")

            # Stage 2: IMMEDIATELY download trained checkpoint + record + train_log BEFORE scoring!
            log("Stage 2 — Downloading trained checkpoint & logs BEFORE dev04 scoring...")
            for fname in plan["train_downloads_immediate"]:
                sess.download_file_chunked(f"{REMOTE_ROOT}/out/{fname}", out_dir / fname)
            sess.download_file_chunked(f"{REMOTE_ROOT}/train_job.log", out_dir / "remote_train_job.log")
            log(f"Saved trained checkpoint safely -> {out_dir / 'flare_cross_best_ema.pt'}")

            # Stage 3: Remote chunked dev04_eval_pack scoring (safe even if scoring fails: weights already local!)
            if not args.skip_dev04_score:
                remote_score_cmd = build_remote_score_cmd(args)
                log(f"Stage 3 — Launching detached chunked dev04 scoring job: {remote_score_cmd}")
                sess.launch_detached(remote_score_cmd, job_prefix=f"{REMOTE_ROOT}/score_job")
                poll_score = sess.poll_remote_job(
                    job_prefix=f"{REMOTE_ROOT}/score_job",
                    timeout_seconds=int(args.score_timeout_seconds),
                    stall_timeout_seconds=600,
                    poll_interval_seconds=30,
                )
                log(f"Stage 3 dev04 scoring finished cleanly: {poll_score}")

                # Stage 4: Download scored dev04 parquet + updated record + score log
                for fname in plan["score_downloads"]:
                    sess.download_file_chunked(f"{REMOTE_ROOT}/out/{fname}", out_dir / fname)
                sess.download_file_chunked(f"{REMOTE_ROOT}/score_job.log", out_dir / "remote_score_job.log")

    # Post-download verification (strict load + health gate check)
    ckpt_p = out_dir / "flare_cross_best_ema.pt"
    rec_p = out_dir / "flare_cross_best_ema.record.json"
    FlareCrossBondModel.load(ckpt_p, device="cpu", strict=True)
    rec = json.loads(rec_p.read_text())
    if not rec.get("health", {}).get("passed", False):
        raise RuntimeError(f"Downloaded checkpoint failed health gates: {rec.get('health')}")
    log(f"Post-download verification PASSED: {ckpt_p} (sha256={cc.sha256_file(ckpt_p)[:12]}...)")
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Colab GPU launcher for FLARE-Cross v2 (fail-safe train -> download -> chunked score).")
    ap.add_argument("--mode", choices=("plan", "train"), default="plan")
    ap.add_argument("-s", "--session", default="flare-cross-v2")
    ap.add_argument("--config", type=Path, default=None, help="Optional isolated colab --config JSON path.")
    ap.add_argument("--gpu", default="L4")
    ap.add_argument("--fallback-gpu", default="A100")
    ap.add_argument("--max-cu-budget", type=float, default=35.0)
    ap.add_argument("--timeout-seconds", type=int, default=3000)
    ap.add_argument("--max-train-seconds", type=int, default=2700)
    ap.add_argument("--score-timeout-seconds", type=int, default=1200)
    ap.add_argument("--max-unique-smiles-per-chunk", type=int, default=25_000)
    ap.add_argument("--skip-dev04-score", action="store_true")
    ap.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--dev04-pack", type=Path, default=DEFAULT_DEV04_PACK)
    ap.add_argument("--flare-v2-ckpt", type=Path, default=DEFAULT_FLARE_V2)
    ap.add_argument("--glacier-v2-ckpt", type=Path, default=DEFAULT_GLACIER_V2)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--d-cross", type=int, default=192)
    ap.add_argument("--n-cross-layers", type=int, default=2)
    ap.add_argument("--n-cross-heads", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--steps-per-epoch", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--k-neg", type=int, default=8)
    ap.add_argument("--k-inbatch", type=int, default=7)
    ap.add_argument("--real-frac", type=float, default=0.55)
    ap.add_argument("--lr-spec-backbone", type=float, default=2.0e-5)
    ap.add_argument("--lr-spec-cond", type=float, default=1.5e-4)
    ap.add_argument("--lr-mol-graphormer", type=float, default=6.0e-5)
    ap.add_argument("--lr-heads", type=float, default=2.5e-4)
    ap.add_argument("--lr-cross-fusion", type=float, default=5.0e-4)
    ap.add_argument("--lr-scorer", type=float, default=2.0e-4)
    ap.add_argument("--ema-decay", type=float, default=0.992)
    ap.add_argument("--init-scale", type=float, default=40.0)
    ap.add_argument("--init-beta", type=float, default=0.50)
    ap.add_argument("--val-max-mols", type=int, default=800)
    ap.add_argument("--seed", type=int, default=20261202)
    args = ap.parse_args(argv)

    if args.mode == "plan":
        run_plan(args)
    else:
        run_train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
