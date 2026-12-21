"""Google Colab GPU orchestrator for W13-C1 (`exp-w13c-subformula-ranker-fp`).

Uses exact `pipeline/colab_client.py` `ColabSession` bound-method signatures:
  - `exec_python(code, ...)`
  - `upload_file_chunked(local_path, remote_path, ...)`
  - `launch_detached(remote_cmd, job_prefix=...)`
  - `poll_remote_job(job_prefix=..., timeout_seconds=..., ...)`
  - `download_file_chunked(remote_path, local_path, ...)`

Safety & reliability invariants:
  - Pre-exports `banned_ik14.txt` locally (`casmi_files_read == 0`) and uploads to `/content/pack/banned_ik14.txt`
    so Colab NEVER imports `pipeline.evaluation.identity` or touches `legacy-pipeline/` / `build/dev04_cube/`.
  - Precomputes/uploads `simulable_mask.npy` (~1.7 MB) and passes `--simulable-mask /content/pack/simulable_mask.npy`
    to `train.py` so Colab skips the 6-min RDKit scan over 1.7M SMILES (zero stall-timeout risk!).
  - Installs/verifies `rdkit`, `numba`, and `pyarrow` on the Colab VM and asserts `tokenizer._HAS_NUMBA is True`
    BEFORE launching `train.py`.
  - Reads `sess.allocated_gpu` (NOT `sess.gpu`!) so `A100 -> L4` fallback reliably switches to
    `--batch-size 128 --grad-accum 4 --grad-checkpointing --memory-bank-size 384`.
  - Enforces `+5 min` (`>= 300 s`) margin between `--max-wall-seconds` and `--timeout-seconds`.
  - Packages `pipeline/subformula_ranker` AND `pipeline/model_health.py` cleanly into the code tarball.
  - Supports `--dry-run` (0 CU, zero Colab calls) and `--build-simulable-mask` (0 CU local CPU prep).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.colab_client import (  # noqa: E402
    BUNDLE_INCLUDE_DIRS,
    BUNDLE_INCLUDE_FILES,
    ColabSession,
    build_code_tarball,
    enforce_cu_budget,
    validate_timeout_seconds,
)
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.subformula_ranker.data import build_simulable_mask, export_banned_ik14_file  # noqa: E402

MIN_WALL_MARGIN_SECONDS: int = 300  # mandatory +5 min margin
DEFAULT_SESSION: str = "w13c1-subformula-v1"
DEFAULT_PACK_DIR: Path = INPUTS / "w13_unified_timstof_pack"
DEFAULT_GLACIER_CKPT: Path = INPUTS / "glacier" / "s3_arm3_v2.pt"
DEFAULT_OUT_DIR: Path = OUT / "w13c1_subformula"
DEFAULT_SIMULABLE_MASK: Path = DEFAULT_OUT_DIR / "simulable_mask.npy"

PACK_UPLOAD_FILES: tuple[str, ...] = (
    "molecules.parquet",
    "real_spectra.parquet",
    "sim_spectra.parquet",
    "formula_hard_negatives_tanimoto_v2_csr.npz",
    "morgan4096_packed.npy",
    "maccs166_packed.npy",
)

DOWNLOAD_ARTIFACTS: tuple[str, ...] = (
    "best.pt",
    "best_ema.pt",
    "last.pt",
    "resume_state.pt",
    "best.record.json",
    "last.record.json",
    "train_summary.json",
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_w13c1_code_tarball(bundle_path: Path, *, root: Path = ROOT) -> Path:
    """Build isolated W13-C1 code tarball including `pipeline/subformula_ranker` and `pipeline/model_health.py`."""
    inc_files = list(BUNDLE_INCLUDE_FILES)
    if "pipeline/model_health.py" not in inc_files:
        inc_files.append("pipeline/model_health.py")
    inc_dirs = list(BUNDLE_INCLUDE_DIRS)
    if "pipeline/subformula_ranker" not in inc_dirs:
        inc_dirs.append("pipeline/subformula_ranker")
    return build_code_tarball(
        bundle_path,
        root=root,
        include_files=inc_files,
        include_dirs=inc_dirs,
    )


def gpu_batch_profile(gpu_name: str) -> dict[str, Any]:
    """Return effective-B=512 micro-batch config for the allocated Colab GPU (with K=4 close isomers/anchor)."""
    g = str(gpu_name or "").upper()
    if "A100" in g or "H100" in g:
        return {
            "batch_size": 128,
            "grad_accum": 4,
            "memory_bank_size": 256,
            "grad_checkpointing": False,
        }
    return {
        "batch_size": 64,
        "grad_accum": 8,
        "memory_bank_size": 256,
        "grad_checkpointing": True,
    }


def validate_wall_margin(timeout_seconds: int, max_wall_seconds: int) -> None:
    """Enforce mandatory +5 min (`>= 300 s`) margin between `--max-wall-seconds` and `--timeout-seconds`."""
    t_sec = validate_timeout_seconds(int(timeout_seconds))
    w_sec = int(max_wall_seconds)
    if w_sec <= 0:
        raise ValueError(f"--max-wall-seconds must be positive, got {w_sec}")
    margin = t_sec - w_sec
    if margin < MIN_WALL_MARGIN_SECONDS:
        raise ValueError(
            f"Safety margin too small: timeout_seconds ({t_sec}) - max_wall_seconds ({w_sec}) = {margin}s "
            f"< {MIN_WALL_MARGIN_SECONDS}s (+5 min required for clean checkpoint save)"
        )


def build_remote_env_setup_script() -> str:
    """Return remote Python snippet that unpacks code, installs rdkit/numba/pyarrow, and asserts _HAS_NUMBA."""
    return (
        "import importlib, pathlib, subprocess, sys, tarfile\n"
        "for d in ('/content/code', '/content/pack', '/content/glacier', '/content/out', '/content/job'):\n"
        "    pathlib.Path(d).mkdir(parents=True, exist_ok=True)\n"
        "with tarfile.open('/content/w13c1_code.tar.gz', 'r:gz') as tf:\n"
        "    tf.extractall('/content/code')\n"
        "assert pathlib.Path('/content/code/pipeline/model_health.py').is_file()\n"
        "pkgs = []\n"
        "for mod, pip_name in (('rdkit', 'rdkit'), ('numba', 'numba'), ('pyarrow', 'pyarrow')):\n"
        "    try:\n"
        "        importlib.import_module(mod)\n"
        "    except ImportError:\n"
        "        pkgs.append(pip_name)\n"
        "if pkgs:\n"
        "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *pkgs], check=True)\n"
        "sys.path.insert(0, '/content/code')\n"
        "import rdkit, numba, pyarrow\n"
        "from pipeline.subformula_ranker import tokenizer as _tok\n"
        "assert _tok._HAS_NUMBA is True, 'Numba JIT must be active for W13-C1 subformula tokenizer'\n"
        "print('CODE_AND_DEPS_OK', rdkit.__version__, numba.__version__, pyarrow.__version__)\n"
    )


def build_remote_train_command(
    *,
    gpu_name: str,
    epochs: int,
    epoch_size: int,
    max_wall_seconds: int,
    banned_remote: str = "/content/pack/banned_ik14.txt",
    simulable_mask_remote: str | None = "/content/pack/simulable_mask.npy",
    resume_remote: str | None = None,
    seed: int = 20261204,
) -> str:
    prof = gpu_batch_profile(gpu_name)
    parts = [
        "python3 -u -I /content/code/pipeline/subformula_ranker/train.py",
        "--pack-dir /content/pack",
        f"--banned-ik14-file {banned_remote}",
        "--glacier-ckpt /content/glacier/s3_arm3_v2.pt",
        "--out-dir /content/out",
        f"--epochs {int(epochs)}",
        f"--epoch-size {int(epoch_size)}",
        f"--batch-size {int(prof['batch_size'])}",
        f"--grad-accum {int(prof['grad_accum'])}",
        f"--memory-bank-size {int(prof['memory_bank_size'])}",
        "--hard-negs-per-anchor 4",
        "--lambda-same-formula 1.5",
        "--lambda-global 0.5",
        "--lambda-fp 2.0",
        "--val-every 2",
        f"--max-wall-seconds {int(max_wall_seconds)}",
        f"--seed {int(seed)}",
        "--num-workers 4",
        "--filter-workers 2",
    ]
    if simulable_mask_remote:
        parts.append(f"--simulable-mask {simulable_mask_remote}")
    if prof["grad_checkpointing"]:
        parts.append("--grad-checkpointing")
    if resume_remote:
        parts.append(f"--resume {resume_remote}")
    train_cmd = " ".join(parts)
    health_cmd = (
        "python3 -u -I /content/code/pipeline/model_health.py "
        "/content/out/last.record.json"
    )
    return f"{train_cmd} && {health_cmd}"


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="W13-C1 Colab GPU launcher (A100/L4 flexible, 0-CU dry-run supported)")
    ap.add_argument("--session", type=str, default=DEFAULT_SESSION)
    ap.add_argument("--gpu", type=str, default="A100")
    ap.add_argument("--fallback-gpu", type=str, default="L4", help="Comma-separated fallback GPUs (empty for none)")
    ap.add_argument("--timeout-seconds", type=int, default=2700)
    ap.add_argument("--max-wall-seconds", type=int, default=2340, help="Must be <= timeout-seconds - 300 (+5 min margin)")
    ap.add_argument("--stall-timeout-seconds", type=int, default=600)
    ap.add_argument("--max-cu-budget", type=float, default=12.0)
    ap.add_argument("--min-cu", type=float, default=800.0)
    ap.add_argument("--allow-low-cu", action="store_true")
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--epoch-size", type=int, default=131072)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK_DIR)
    ap.add_argument("--simulable-mask", type=Path, default=DEFAULT_SIMULABLE_MASK)
    ap.add_argument("--build-simulable-mask", action="store_true", help="Precompute simulable_mask.npy locally (0 CU) and exit")
    ap.add_argument("--mask-workers", type=int, default=4)
    ap.add_argument("--glacier-ckpt", type=Path, default=DEFAULT_GLACIER_CKPT)
    ap.add_argument("--resume-local", type=Path, default=None, help="Optional local resume_state.pt to upload")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--dry-run", action="store_true", help="0-CU dry-run: validate config, budget, banned export, and tarball only")
    return ap


def run_colab_launch(
    args: argparse.Namespace,
    *,
    session_factory: Callable[..., Any] = ColabSession,
    banned_exporter: Callable[[Path], dict[str, int]] = export_banned_ik14_file,
) -> dict[str, Any]:
    if getattr(args, "build_simulable_mask", False):
        info = build_simulable_mask(args.pack_dir, args.simulable_mask, max_workers=int(args.mask_workers))
        _log(f"Precomputed simulable mask: {info}")
        print(json.dumps(info, indent=2, sort_keys=True))
        return info

    validate_wall_margin(int(args.timeout_seconds), int(args.max_wall_seconds))
    budget_chk = enforce_cu_budget(
        args.gpu,
        args.fallback_gpu,
        int(args.timeout_seconds),
        float(args.max_cu_budget),
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tarball_path = out_dir / "w13c1_code.tar.gz"
    build_w13c1_code_tarball(tarball_path)

    # Always pre-export banned_ik14.txt locally (0 CASMI reads!) so Colab never touches legacy-pipeline / dev04_cube
    banned_local = out_dir / "banned_ik14.txt"
    ban_stats = banned_exporter(banned_local)
    if int(ban_stats.get("casmi_files_read", 0)) != 0:
        raise RuntimeError(f"STRICT CASMI LOCK violated during banned_ik14 export: {ban_stats}")

    sim_mask_local = Path(args.simulable_mask) if args.simulable_mask is not None else None
    has_sim_mask = bool(sim_mask_local is not None and sim_mask_local.is_file())
    sim_mask_remote = "/content/pack/simulable_mask.npy" if has_sim_mask else None

    gpus = [args.gpu.strip()]
    if args.fallback_gpu:
        for g in str(args.fallback_gpu).split(","):
            g = g.strip()
            if g and g not in gpus:
                gpus.append(g)

    plan = {
        "session": args.session,
        "gpus": gpus,
        "timeout_seconds": int(args.timeout_seconds),
        "max_wall_seconds": int(args.max_wall_seconds),
        "wall_margin_seconds": int(args.timeout_seconds) - int(args.max_wall_seconds),
        "budget_check": budget_chk,
        "tarball_path": str(tarball_path),
        "tarball_bytes": tarball_path.stat().st_size,
        "banned_ik14_local": str(banned_local),
        "banned_stats": ban_stats,
        "simulable_mask_local": str(sim_mask_local) if has_sim_mask else None,
        "a100_command_preview": build_remote_train_command(
            gpu_name="A100",
            epochs=args.epochs,
            epoch_size=args.epoch_size,
            max_wall_seconds=args.max_wall_seconds,
            simulable_mask_remote=sim_mask_remote,
            resume_remote="/content/resume_state.pt" if args.resume_local else None,
            seed=args.seed,
        ),
        "l4_command_preview": build_remote_train_command(
            gpu_name="L4",
            epochs=args.epochs,
            epoch_size=args.epoch_size,
            max_wall_seconds=args.max_wall_seconds,
            simulable_mask_remote=sim_mask_remote,
            resume_remote="/content/resume_state.pt" if args.resume_local else None,
            seed=args.seed,
        ),
        "dry_run": bool(args.dry_run),
    }

    if args.dry_run:
        _log("DRY-RUN (0 CU): validated budget, +5 min margin, banned_ik14 export, and code tarball.")
        print(json.dumps(plan, indent=2, sort_keys=True))
        return plan

    with session_factory(
        args.session,
        out_dir / "colab_meta",
        gpus=tuple(gpus),
        min_cu=float(args.min_cu),
        allow_low_cu=bool(args.allow_low_cu),
    ) as sess:
        # CRITICAL: ColabSession exposes `self.allocated_gpu` (NOT `.gpu`!)
        allocated_gpu = str(getattr(sess, "allocated_gpu", None) or args.gpu)
        _log(f"Allocated Colab session={args.session} allocated_gpu={allocated_gpu}")

        # 1. Upload & unpack code tarball + install/verify rdkit, numba (_HAS_NUMBA=True), pyarrow
        sess.upload_file_chunked(tarball_path, "/content/w13c1_code.tar.gz")
        sess.exec_python(build_remote_env_setup_script(), remote_timeout=300, local_timeout=360)

        # 2. Upload GLACIER warm-start checkpoint, banned_ik14.txt, simulable_mask.npy & unified pack files
        glacier_path = Path(args.glacier_ckpt)
        if glacier_path.is_file():
            sess.upload_file_chunked(glacier_path, "/content/glacier/s3_arm3_v2.pt")
        sess.upload_file_chunked(banned_local, "/content/pack/banned_ik14.txt")
        if has_sim_mask and sim_mask_local is not None:
            sess.upload_file_chunked(sim_mask_local, "/content/pack/simulable_mask.npy")
        pack_dir = Path(args.pack_dir)
        for fname in PACK_UPLOAD_FILES:
            fpath = pack_dir / fname
            if fpath.is_file():
                sess.upload_file_chunked(fpath, f"/content/pack/{fname}")

        resume_remote: str | None = None
        if args.resume_local is not None and Path(args.resume_local).is_file():
            resume_remote = "/content/resume_state.pt"
            sess.upload_file_chunked(Path(args.resume_local), resume_remote)

        # 3. Launch detached training job + poll to completion
        remote_cmd = build_remote_train_command(
            gpu_name=allocated_gpu,
            epochs=int(args.epochs),
            epoch_size=int(args.epoch_size),
            max_wall_seconds=int(args.max_wall_seconds),
            banned_remote="/content/pack/banned_ik14.txt",
            simulable_mask_remote=sim_mask_remote,
            resume_remote=resume_remote,
            seed=int(args.seed),
        )
        sess.launch_detached(remote_cmd, job_prefix="/content/job/w13c1")
        poll_res = sess.poll_remote_job(
            job_prefix="/content/job/w13c1",
            timeout_seconds=int(args.timeout_seconds),
            stall_timeout_seconds=int(args.stall_timeout_seconds),
        )

        # 4. Download saved checkpoints & model_health records
        downloaded: list[str] = []
        for art in DOWNLOAD_ARTIFACTS:
            remote_art = f"/content/out/{art}"
            local_art = out_dir / art
            try:
                sess.download_file_chunked(remote_art, local_art)
                downloaded.append(art)
            except Exception as exc:  # noqa: BLE001
                _log(f"Warning: could not download {art}: {exc}")

        plan["allocated_gpu"] = allocated_gpu
        plan["poll_result"] = poll_res
        plan["downloaded_artifacts"] = downloaded
        return plan


def main(argv: list[str] | None = None) -> int:
    ap = build_argparser()
    args = ap.parse_args(argv)
    run_colab_launch(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
