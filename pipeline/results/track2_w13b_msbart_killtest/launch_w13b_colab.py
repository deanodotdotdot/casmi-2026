"""Coordinator-only Colab GPU launcher for W13-B MS-BART Phase-0 fine-tune & kill-test (< 2.8 CU).

Uses `pipeline/colab_client.py` (`ColabSession`, `compute_cu_budget_check`, chunked transfer,
`build_code_tarball`, `launch_detached_job`, `poll_remote_job`) with `env --default-signal=INT`.
Workers MUST NOT run this script without `--mode plan`! Only the coordinator allocates Colab GPUs
after a fresh read-only pre-run reviewer returns `PASS`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline import colab_client as CC
from pipeline.paths import INPUTS, OUT

RESULTS_DIR = Path(__file__).resolve().parent
MS_BART_BUILD = OUT / "msbart"
DEFAULT_PG03_POSTERIORS = INPUTS / "pregate_pg03_fp_ceiling" / "dev04_fp_posteriors.npz"

REMOTE_RDKIT_SETUP_PY = (
    "import subprocess, sys\n"
    "try:\n"
    "    import rdkit\n"
    "    from rdkit import Chem\n"
    "except ImportError:\n"
    "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'rdkit'], check=True)\n"
    "    import rdkit\n"
    "    from rdkit import Chem\n"
    "assert Chem.MolFromSmiles('CCO') is not None, 'RDKit sanity check failed'\n"
    "print('RDKIT_OK:', rdkit.__version__, flush=True)\n"
)


def build_run_plan(
    *,
    gpu: str = "L4",
    fallback_gpu: str = "T4",
    timeout_s: int = 3300,
    max_cu: float = 2.8,
    base_checkpoint: str | None = None,
    real_fp_posteriors: str | None = None,
    epochs: int = 4,
    batch_size: int = 128,
    eval_samples: int = 256,
) -> dict[str, Any]:
    budget = CC.compute_cu_budget_check(
        gpu=gpu,
        fallback_gpu=fallback_gpu,
        timeout_seconds=timeout_s,
        max_cu_budget=max_cu,
    )
    if not budget["within_budget"]:
        raise ValueError(
            f"Worst-case CU {budget['worst_case_cu']} exceeds max_cu={max_cu} across {budget['candidate_gpus']}"
        )
    real_fp_flag = " --real-fp-posteriors /content/w13b/dev04_fp_posteriors.npz" if real_fp_posteriors else ""
    return {
        "schema_version": "w13b_colab_plan/v1",
        "gpu": gpu,
        "fallback_gpu": fallback_gpu,
        "timeout_seconds": timeout_s,
        "max_cu_budget": max_cu,
        "budget_check": budget,
        "epochs": epochs,
        "batch_size": batch_size,
        "eval_samples": eval_samples,
        "base_checkpoint": base_checkpoint,
        "real_fp_posteriors": real_fp_posteriors,
        "pack_parquet": str(MS_BART_BUILD / "coconut_leakfree_finetune.parquet"),
        "vocab_json": str(MS_BART_BUILD / "coconut_selfies_vocab.json"),
        "targets_parquet": str(MS_BART_BUILD / "targets_44.parquet"),
        "remote_cmd_template": (
            "env --default-signal=INT python3 -u -I train_and_eval_msbart.py "
            "--pack-parquet /content/w13b/coconut_leakfree_finetune.parquet "
            "--vocab-json /content/w13b/coconut_selfies_vocab.json "
            "--targets-parquet /content/w13b/targets_44.parquet "
            "--out-dir /content/w13b/out "
            f"--epochs {epochs} --batch-size {batch_size} "
            f"--eval-samples {eval_samples} --timing-step 100 "
            f"--max-wall-s {timeout_s} --max-cu {max_cu}{real_fp_flag}"
        ),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="W13-B Colab launcher (plan/dry-run mode for workers; run mode for coordinator only).")
    ap.add_argument("--mode", choices=("plan", "run"), default="plan")
    ap.add_argument("--dry-run", action="store_true", help="Alias for --mode plan (0 GPU calls).")
    ap.add_argument("--session", default="w13b-msbart-p0")
    ap.add_argument("--gpu", default="L4")
    ap.add_argument("--fallback-gpu", default="T4")
    ap.add_argument("--timeout-s", type=int, default=3300)
    ap.add_argument("--max-cu", type=float, default=2.8)
    ap.add_argument("--base-checkpoint", default=None)
    ap.add_argument(
        "--real-fp-posteriors",
        default=str(DEFAULT_PG03_POSTERIORS) if DEFAULT_PG03_POSTERIORS.is_file() else None,
        help="Path to PG-03 dev04_fp_posteriors.npz (set to '' to disable).",
    )
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-samples", type=int, default=256)
    ap.add_argument("--out-dir", type=Path, default=MS_BART_BUILD / "colab_run")
    args = ap.parse_args(argv)

    real_fp = args.real_fp_posteriors or None
    plan = build_run_plan(
        gpu=args.gpu,
        fallback_gpu=args.fallback_gpu,
        timeout_s=args.timeout_s,
        max_cu=args.max_cu,
        base_checkpoint=args.base_checkpoint,
        real_fp_posteriors=real_fp,
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_samples=args.eval_samples,
    )
    if args.dry_run or args.mode == "plan":
        print(json.dumps(plan, indent=2))
        return 0

    # Coordinator-only execution path (ColabSession enforces min_cu=800 and max_active_sessions=6)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    code_tar = out_dir / "code.tar.gz"
    CC.build_code_tarball(
        code_tar,
        root=REPO_ROOT,
        include_dirs=tuple(CC.BUNDLE_INCLUDE_DIRS) + ("pipeline/denovo",),
    )

    with CC.ColabSession(
        session=args.session,
        out_dir=out_dir,
        gpus=(args.gpu, args.fallback_gpu),
        min_cu=CC.MIN_CU_BALANCE_GUARD,
        max_active_sessions=CC.DEFAULT_MAX_ACTIVE_SESSIONS,
    ) as sess:
        sess.exec_python("import os; os.makedirs('/content/w13b/out', exist_ok=True)")
        sess.exec_python(REMOTE_RDKIT_SETUP_PY)
        sess.upload_file_chunked(code_tar, "/content/w13b/code.tar.gz")
        sess.upload_file_chunked(RESULTS_DIR / "train_and_eval_msbart.py", "/content/w13b/train_and_eval_msbart.py")
        sess.upload_file_chunked(Path(plan["pack_parquet"]), "/content/w13b/coconut_leakfree_finetune.parquet")
        sess.upload_file_chunked(Path(plan["vocab_json"]), "/content/w13b/coconut_selfies_vocab.json")
        sess.upload_file_chunked(Path(plan["targets_parquet"]), "/content/w13b/targets_44.parquet")
        if real_fp:
            sess.upload_file_chunked(Path(real_fp), "/content/w13b/dev04_fp_posteriors.npz")
        wheels = sorted((MS_BART_BUILD / "wheels").glob("selfies-*.whl"), reverse=True)
        wheel_flag = ""
        if wheels:
            sess.upload_file_chunked(wheels[0], f"/content/w13b/{wheels[0].name}")
            wheel_flag = f" --selfies-wheel /content/w13b/{wheels[0].name}"
        base_flag = ""
        if args.base_checkpoint:
            bp = Path(args.base_checkpoint)
            sess.upload_file_chunked(bp, f"/content/w13b/{bp.name}")
            base_flag = f" --base-checkpoint /content/w13b/{bp.name}"

        sess.exec_python(
            "import subprocess; subprocess.run(['tar', '-xzf', '/content/w13b/code.tar.gz', '-C', '/content/w13b'], check=True)"
        )
        remote_cmd = (
            f"cd /content/w13b && {plan['remote_cmd_template']}{wheel_flag}{base_flag}"
        )
        sess.launch_detached(remote_cmd, job_prefix="/content/w13b/run")
        status: dict[str, Any] = {}
        rc = None
        downloaded: list[str] = []
        try:
            status = sess.poll_remote_job(job_prefix="/content/w13b/run", timeout_seconds=args.timeout_s)
            rc = status.get("rc")
        finally:
            # Always rescue any artifacts written to disk (checkpoint / record / eval) even if eval fails
            for fname in ("msbart_w13b.record.json", "phase0_eval.json", "msbart_w13b.pt"):
                rpath = f"/content/w13b/out/{fname}"
                chk = sess.exec_python(f"import os; print('EXISTS' if os.path.isfile({rpath!r}) else 'MISSING')")
                if "EXISTS" in (chk.stdout or ""):
                    sess.download_file_chunked(rpath, out_dir / fname)
                    downloaded.append(fname)
        print(json.dumps({"status": status, "rc": rc, "downloaded": downloaded, "out_dir": str(out_dir)}, indent=2))
        return 0 if rc == 0 else (int(rc) if isinstance(rc, int) and rc != 0 else 1)


if __name__ == "__main__":
    raise SystemExit(main())
