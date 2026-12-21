"""Colab GPU launcher for `SubformulaStoichModel` (`exp-w3-subformula-stoich`) using `pipeline/colab_client.py`.

Operational safety & budget guards:
  - Uses `pipeline.colab_client.ColabSession` (isolated per-session `--config`, >1,000 CU guard,
    2-GPU swarm session cap, unconditional `colab stop -s <name>` in `__exit__`).
  - Prefers `L4` (`--gpu L4 --fallback-gpu T4,A100` — `L4` at 2.33 CU/hr -> ~1.55 CU for 40 min!).
  - **Two-phase remote execution** (preventing any scoring OOM from losing a trained checkpoint):
      1. Phase 1: Train `train_subformula.py` -> IMMEDIATELY download & SHA-256 verify
         `subformula_stoich_best_ema.pt`, `subformula_stoich_best_ema.record.json`, `train_log.json`.
      2. Phase 2: Score `dev04_eval_pack/` in low-RAM chunks (`--score-dev04-only`) -> download
         `dev04_subformula_scores.parquet`.
  - Post-download verifies `SubformulaStoichModel.load(..., strict=True)` and ML/DL Health Gates.

Modes:
  --mode plan   0-CU local dry run verifying pack, dev04 pack, leakage audit, feature parity,
                sizes, SHA-256s, and CU budget (NEVER calls colab!).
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
from pipeline.isomer_rank.subformula_scorer import SubformulaStoichModel  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

DEFAULT_PACK = OUT / "track3_subformula_stoich" / "train_pack"
DEFAULT_DEV04_PACK = OUT / "track3_subformula_stoich" / "dev04_eval_pack"
DEFAULT_OUT = OUT / "track3_subformula_stoich" / "colab_run"
TRAIN_SCRIPT = ROOT / "pipeline" / "results" / "track3_subformula_stoich" / "train_subformula.py"
REMOTE_ROOT = "/content/subformula_stoich"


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
    timeout_s = cc.validate_timeout_seconds(int(args.timeout_seconds))
    max_train_s = min(int(args.max_train_seconds), max(300, timeout_s - 480))
    py_cmd = [
        "python3",
        "-u",
        f"{REMOTE_ROOT}/train_subformula.py",
        "--pack",
        f"{REMOTE_ROOT}/train_pack",
        "--out",
        f"{REMOTE_ROOT}/out",
        "--device",
        "cuda",
        "--epochs",
        str(args.epochs),
        "--steps-per-epoch",
        str(args.steps_per_epoch),
        "--batch-size",
        str(args.batch_size),
        "--k-neg",
        str(args.k_neg),
        "--lr",
        str(args.lr),
        "--ema-decay",
        str(args.ema_decay),
        "--max-train-seconds",
        str(max_train_s),
        "--seed",
        str(args.seed),
        "--allow-health-fail",
    ]
    inner = " ".join(shlex.quote(x) for x in py_cmd)
    return f"PYTHONPATH={REMOTE_ROOT}/code timeout -k 30 {timeout_s} {inner}"


def build_remote_score_cmd(args: argparse.Namespace) -> str:
    py_cmd = [
        "python3",
        "-u",
        f"{REMOTE_ROOT}/train_subformula.py",
        "--score-dev04-only",
        "--ckpt",
        f"{REMOTE_ROOT}/out/subformula_stoich_best_ema.pt",
        "--dev04-pack",
        f"{REMOTE_ROOT}/dev04_eval_pack",
        "--out",
        f"{REMOTE_ROOT}/out",
        "--device",
        "cuda",
    ]
    inner = " ".join(shlex.quote(x) for x in py_cmd)
    return f"PYTHONPATH={REMOTE_ROOT}/code timeout -k 30 900 {inner}"


def run_plan(args: argparse.Namespace) -> dict[str, Any]:
    """0-CU local dry run verifying all inputs, leakage audit, feature parity, and CU budget (NEVER calls colab!)."""
    req_pack = [
        args.pack / "molecules.parquet",
        args.pack / "spectra.parquet",
        args.pack / "isomer_pools.parquet",
        args.pack / "val_panel.parquet",
        args.pack / "leakage_audit.json",
        args.pack / "feature_parity_report.json",
    ]
    req_dev04 = [
        args.dev04_pack / "shortlist.parquet",
        args.dev04_pack / "spectra.parquet",
        args.dev04_pack / "manifest.json",
    ]
    for p in req_pack + req_dev04 + [TRAIN_SCRIPT]:
        if not p.is_file():
            raise FileNotFoundError(f"Missing required input for Colab run: {p}")

    audit = json.loads((args.pack / "leakage_audit.json").read_text())
    if any(int(v) != 0 for v in audit.get("leakage_hits", {}).values()):
        raise RuntimeError(f"Refusing plan: non-zero leakage hits in {args.pack / 'leakage_audit.json'}")
    if int(audit.get("casmi_files_read", -1)) != 0:
        raise RuntimeError("Refusing plan: casmi_files_read != 0")

    parity = json.loads((args.pack / "feature_parity_report.json").read_text())
    if not parity.get("all_train_cols_std_gt_1e4", False):
        raise RuntimeError(f"Refusing plan: dead input columns {parity.get('dead_train_cols')}")

    budget = cc.enforce_cu_budget(
        args.gpu,
        args.fallback_gpu,
        int(args.timeout_seconds),
        float(args.max_cu_budget),
    )

    pack_mb = sum(p.stat().st_size for p in req_pack) / (1024 * 1024)
    dev04_mb = sum(p.stat().st_size for p in req_dev04) / (1024 * 1024)
    plan = {
        "mode": "plan",
        "session_name": args.session_name,
        "gpu": args.gpu,
        "fallback_gpu": args.fallback_gpu,
        "budget_check": budget,
        "pack_size_mb": round(pack_mb, 2),
        "dev04_pack_size_mb": round(dev04_mb, 2),
        "leakage_hits": audit["leakage_hits"],
        "casmi_files_read": audit["casmi_files_read"],
        "all_train_cols_std_gt_1e4": parity["all_train_cols_std_gt_1e4"],
        "remote_train_cmd": build_remote_train_cmd(args),
        "remote_score_cmd": build_remote_score_cmd(args),
    }
    print(json.dumps(plan, indent=2))
    return plan


def run_train(args: argparse.Namespace) -> dict[str, Any]:
    """Coordinator-only Colab GPU training + immediate checkpoint download + chunked dev04 scoring."""
    plan = run_plan(args)
    args.out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="subformula_colab_") as td:
        td_p = Path(td)
        code_tar = cc.build_code_tarball(td_p / "code.tar.gz")
        pack_tar = _dir_tar_gz(args.pack, td_p / "train_pack.tar.gz")
        dev04_tar = _dir_tar_gz(args.dev04_pack, td_p / "dev04_eval_pack.tar.gz")

        fallbacks = [g.strip() for g in str(args.fallback_gpu).split(",") if g.strip()]
        gpu_chain: list[str] = [str(args.gpu).strip()]
        for g in fallbacks:
            if g and g not in gpu_chain:
                gpu_chain.append(g)

        with cc.ColabSession(
            session=args.session_name,
            out_dir=args.out,
            gpus=tuple(gpu_chain),
            allow_low_cu=bool(args.allow_low_cu),
            ledger_path=args.out / "cu_ledger.jsonl",
        ) as sess:
            # 1. Prepare remote dirs & upload bundles
            r_env = sess.exec_python(
                f"import os, subprocess\n"
                f"for sub in ('code', 'train_pack', 'dev04_eval_pack', 'out', 'job_train', 'job_score'):\n"
                f"    os.makedirs(f'{REMOTE_ROOT}/{{sub}}', exist_ok=True)\n"
                f"subprocess.run(['pip', 'install', '-q', 'rdkit', 'pyarrow', 'numba'], check=True)\n"
                f"print('REMOTE_ENV_READY')\n"
            )
            if "REMOTE_ENV_READY" not in (r_env.stdout or ""):
                raise RuntimeError(f"Remote env setup failed: stdout={r_env.stdout!r} stderr={r_env.stderr!r}")
            sess.upload_file_chunked(code_tar, f"{REMOTE_ROOT}/code.tar.gz")
            sess.upload_file_chunked(pack_tar, f"{REMOTE_ROOT}/train_pack.tar.gz")
            sess.upload_file_chunked(dev04_tar, f"{REMOTE_ROOT}/dev04_eval_pack.tar.gz")
            sess.upload_file_chunked(TRAIN_SCRIPT, f"{REMOTE_ROOT}/train_subformula.py")

            r_unp = sess.exec_python(
                f"import tarfile\n"
                f"for src, dst in [\n"
                f"    ('{REMOTE_ROOT}/code.tar.gz', '{REMOTE_ROOT}/code'),\n"
                f"    ('{REMOTE_ROOT}/train_pack.tar.gz', '{REMOTE_ROOT}/train_pack'),\n"
                f"    ('{REMOTE_ROOT}/dev04_eval_pack.tar.gz', '{REMOTE_ROOT}/dev04_eval_pack'),\n"
                f"]:\n"
                f"    with tarfile.open(src, 'r:gz') as tf:\n"
                f"        tf.extractall(dst)\n"
                f"print('UNPACKED_OK')\n"
            )
            if "UNPACKED_OK" not in (r_unp.stdout or ""):
                raise RuntimeError(f"Remote unpack failed: stdout={r_unp.stdout!r} stderr={r_unp.stderr!r}")

            # 2. Phase 1: Train
            log("Phase 1: Launching detached GPU training...")
            train_prefix = f"{REMOTE_ROOT}/job_train/run"
            sess.launch_detached(
                build_remote_train_cmd(args),
                job_prefix=train_prefix,
            )
            train_res = sess.poll_remote_job(
                job_prefix=train_prefix,
                timeout_seconds=int(args.timeout_seconds),
                stall_timeout_seconds=600,
            )
            if int(train_res.get("rc", 1)) != 0:
                raise RuntimeError(f"Remote training failed: {train_res}")

            # 3. IMMEDIATELY download trained checkpoint & logs BEFORE dev04 scoring!
            log("Phase 1 complete — immediately downloading checkpoint & health record...")
            for fname in ("subformula_stoich_best_ema.pt", "subformula_stoich_best_ema.record.json", "train_log.json"):
                sess.download_file_chunked(f"{REMOTE_ROOT}/out/{fname}", args.out / fname)

            # 4. Phase 2: Chunked dev04 scoring
            log("Phase 2: Launching chunked dev04_eval_pack scoring...")
            score_prefix = f"{REMOTE_ROOT}/job_score/run"
            sess.launch_detached(
                build_remote_score_cmd(args),
                job_prefix=score_prefix,
            )
            score_res = sess.poll_remote_job(
                job_prefix=score_prefix,
                timeout_seconds=900,
                stall_timeout_seconds=300,
            )
            if int(score_res.get("rc", 1)) != 0:
                raise RuntimeError(f"Remote dev04 scoring failed (checkpoint already safely downloaded!): {score_res}")

            sess.download_file_chunked(
                f"{REMOTE_ROOT}/out/dev04_subformula_scores.parquet",
                args.out / "dev04_subformula_scores.parquet",
            )

    # Post-download strict load & health-record verification
    ckpt = args.out / "subformula_stoich_best_ema.pt"
    rec_path = args.out / "subformula_stoich_best_ema.record.json"
    model = SubformulaStoichModel.load(ckpt, device="cpu", strict=True)
    rec = json.loads(rec_path.read_text()) if rec_path.is_file() else {}
    all_passed = bool(rec.get("all_gates_passed", False))
    log(
        f"Verified downloaded checkpoint strict load: scalar_health={model.scalar_health()} "
        f"all_gates_passed={all_passed} rel_l2={rec.get('rel_l2_movement')} gates={rec.get('gates')}"
    )
    if not all_passed:
        log("WARNING: downloaded checkpoint record reports all_gates_passed=False; inspect before promoting!")
    return {"plan": plan, "ckpt": str(ckpt), "scalar_health": model.scalar_health(), "all_gates_passed": all_passed, "record": rec}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Colab GPU launcher for SubformulaStoichModel.")
    ap.add_argument("--mode", choices=("plan", "train"), default="plan")
    ap.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--dev04-pack", type=Path, default=DEFAULT_DEV04_PACK)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--session-name", default="subformula-stoich-l4")
    ap.add_argument("--gpu", default="L4")
    ap.add_argument("--fallback-gpu", default="T4")
    ap.add_argument("--timeout-seconds", type=int, default=2400)
    ap.add_argument("--max-train-seconds", type=int, default=1600)
    ap.add_argument("--max-cu-budget", type=float, default=6.0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--steps-per-epoch", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--k-neg", type=int, default=15)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--allow-low-cu", action="store_true")
    args = ap.parse_args(argv)

    if args.mode == "plan":
        run_plan(args)
    else:
        run_train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
