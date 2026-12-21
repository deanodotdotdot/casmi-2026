"""Google Colab 1x L4 GPU launcher for Wave 14-4 Task Card T29 (W13-C1 DPO/Plackett-Luce Hard-CHO).

Safety & reliability invariants:
  - Named session `-s w14-t29-dpo-cho` with guaranteed VM release via `ColabSession.__exit__`
    and cumulative CU tracking via `ledger_path`.
  - Hard CU budget cap `<= 5.5 CU` at `2.73 CU/hr` (`L4`, `timeout_seconds <= 3300`, `<= 2.50 CU/segment`).
  - Mandatory `+5 min` (`>= 300 s`) margin between `--max-wall-seconds` and `--timeout-seconds`.
  - Decouples `--mode precache` from `--mode train` (`--stage precache|train|all`):
    * Pre-caches frozen teacher `(h2_ref, h1_ref)` in its own detached job and downloads
      `teacher_scores_ref.npz` immediately BEFORE launching `--mode train`.
    * Training loop holds ZERO live frozen teacher model, saves periodic resume checkpoints
      every `--save-every 500` steps, and enforces the 100-step timing check & abort guard.
  - Always downloads all available artifacts (`best_ema.pt`, `last_ema.pt`, `last.pt`,
    `resume_state.pt`, `last.record.json`, `train_summary.json`, `teacher_scores_ref.npz`,
    `killgate_cho_pairs.json`) INSIDE `with ColabSession(...)` before VM close, even on
    non-zero remote exit.
  - Treats `PG-04` kill-gate exit code `2` cleanly as a completed `FAIL_KILLGATE` (`DROP`) result
    rather than a crash.
  - `--dry-run` (0 CU) verifies budget, margin, banned keys, code tarball, AND that `init_ckpt`
    and all mined slate files exist on disk.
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
    APPROX_CU_PER_HR,
    BUNDLE_INCLUDE_DIRS,
    BUNDLE_INCLUDE_FILES,
    ColabSession,
    build_code_tarball,
    enforce_cu_budget,
    validate_timeout_seconds,
)
from pipeline.paths import OUT  # noqa: E402
from pipeline.subformula_ranker.dpo_train import (  # noqa: E402
    DEFAULT_INIT_CKPT,
    export_banned_keys_file,
)

DEFAULT_SESSION: str = "w14-t29-dpo-cho"
HARD_CU_CAP: float = 5.5
L4_CU_PER_HR: float = float(APPROX_CU_PER_HR["L4"])  # 2.73 CU/hr
MIN_WALL_MARGIN_SECONDS: int = 300
DEFAULT_SLATE_DIR: Path = OUT / "w14_t29_w13c1_dpo_cho" / "slates"
DEFAULT_OUT_DIR: Path = OUT / "w14_t29_w13c1_dpo_cho"
SETUP_OVERHEAD_SECONDS: int = 360
POLL_GRACE_SECONDS: int = 180

SLATE_UPLOAD_FILES: tuple[str, ...] = (
    "train_slates.parquet",
    "val_cho_slates.parquet",
    "slate_molecules.parquet",
    "slate_fp5286_packed.npy",
    "mining_manifest.json",
)

DOWNLOAD_ARTIFACTS: tuple[str, ...] = (
    "teacher_scores_ref.npz",
    "best_ema.pt",
    "last_ema.pt",
    "last.pt",
    "resume_state.pt",
    "last.record.json",
    "train_summary.json",
    "killgate_cho_pairs.json",
)


DOWNLOAD_JOB_LOGS: tuple[str, ...] = (
    "/content/job/t29_precache.log",
    "/content/job/t29_train.log",
)


def compute_prior_ledger_cu(ledger_path: Path, *, default_gpu: str = "L4") -> float:
    """Sum prior CU spend from JSONL `cu_ledger.json` using max(spent_cu, elapsed_s * rate / 3600)."""
    p = Path(ledger_path)
    if not p.is_file():
        return 0.0
    total = 0.0
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        row = json.loads(s)
        spent = float(row.get("spent_cu") or 0.0)
        elapsed_s = float(row.get("elapsed_s") or 0.0)
        gpu_name = str(row.get("allocated_gpu") or row.get("gpu") or default_gpu).upper()
        rate = float(APPROX_CU_PER_HR.get(gpu_name, L4_CU_PER_HR))
        est = elapsed_s * rate / 3600.0
        total += max(spent, est)
    return round(total, 4)


def compute_stage_worst_case_cu(
    *,
    stage: str,
    gpu: str,
    precache_timeout_seconds: int,
    train_timeout_seconds: int,
    has_local_teacher: bool,
) -> float:
    """Worst-case CU for this invocation including setup (360s) and poll grace (180s/job)."""
    rate = float(APPROX_CU_PER_HR.get(str(gpu).upper(), L4_CU_PER_HR))
    total_s = float(SETUP_OVERHEAD_SECONDS)
    if stage in ("precache", "all") and not has_local_teacher:
        total_s += float(precache_timeout_seconds) + float(POLL_GRACE_SECONDS)
    if stage in ("train", "all"):
        total_s += float(train_timeout_seconds) + float(POLL_GRACE_SECONDS)
    return round(total_s * rate / 3600.0, 4)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_t29_code_tarball(bundle_path: Path, *, root: Path = ROOT) -> Path:
    """Package production code including `pipeline/subformula_ranker` and `pipeline/model_health.py`."""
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


def validate_wall_margin(timeout_seconds: int, max_wall_seconds: int) -> None:
    t_sec = validate_timeout_seconds(int(timeout_seconds))
    w_sec = int(max_wall_seconds)
    if w_sec <= 0:
        raise ValueError(f"--max-wall-seconds must be positive, got {w_sec}")
    margin = t_sec - w_sec
    if margin < MIN_WALL_MARGIN_SECONDS:
        raise ValueError(
            f"Safety margin too small: timeout_seconds ({t_sec}) - max_wall_seconds ({w_sec}) = {margin}s "
            f"< {MIN_WALL_MARGIN_SECONDS}s (+5 min required)"
        )


def validate_required_inputs(init_ckpt: Path, slate_dir: Path) -> dict[str, int]:
    """Fail loudly if initial W13-C1 checkpoint or any mined slate artifact is missing."""
    sizes: dict[str, int] = {}
    if not init_ckpt.is_file():
        raise FileNotFoundError(f"Initial W13-C1 checkpoint not found: {init_ckpt}")
    sizes[init_ckpt.name] = int(init_ckpt.stat().st_size)
    missing: list[str] = []
    for fname in SLATE_UPLOAD_FILES:
        fp = slate_dir / fname
        if not fp.is_file():
            missing.append(str(fp))
        else:
            sizes[fname] = int(fp.stat().st_size)
    if missing:
        raise FileNotFoundError(
            f"Missing mined slate artifact(s) in {slate_dir} (run dpo_train.py --mode mine first): {missing}"
        )
    return sizes


def build_remote_env_setup_script() -> str:
    return (
        "import importlib, pathlib, subprocess, sys, tarfile\n"
        "for d in ('/content/code', '/content/slates', '/content/ckpt', '/content/out', '/content/job'):\n"
        "    pathlib.Path(d).mkdir(parents=True, exist_ok=True)\n"
        "with tarfile.open('/content/t29_code.tar.gz', 'r:gz') as tf:\n"
        "    tf.extractall('/content/code')\n"
        "assert pathlib.Path('/content/code/pipeline/model_health.py').is_file()\n"
        "assert pathlib.Path('/content/code/pipeline/subformula_ranker/dpo_train.py').is_file()\n"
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
        "assert _tok._HAS_NUMBA is True, 'Numba JIT must be active'\n"
        "print('T29_ENV_OK', rdkit.__version__, numba.__version__, pyarrow.__version__)\n"
    )


def build_remote_precache_command() -> str:
    """Standalone frozen-teacher pre-cache command (exits & frees 100% of VRAM before training)."""
    return " ".join(
        [
            "python3 -u -I /content/code/pipeline/subformula_ranker/dpo_train.py",
            "--mode precache",
            "--init-ckpt /content/ckpt/w13c1_subformula_v2_last.pt",
            "--train-slates /content/slates/train_slates.parquet",
            "--slate-molecules /content/slates/slate_molecules.parquet",
            "--slate-fp5286 /content/slates/slate_fp5286_packed.npy",
            "--teacher-scores-npz /content/out/teacher_scores_ref.npz",
            "--out-dir /content/out",
            "--device cuda",
        ]
    )


def build_remote_train_command(
    *,
    max_steps: int = 3000,
    batch_size: int = 32,
    grad_accum: int = 4,
    lr: float = 3e-5,
    ema_decay: float = 0.999,
    lambda_anchor: float = 0.15,
    save_every: int = 500,
    timing_check_step: int = 100,
    max_projected_wall_seconds: int = 5400,
    max_wall_seconds: int = 2400,
    seed: int = 20261205,
    resume_remote: str | None = None,
) -> str:
    """Zero-live-teacher train -> model_health.py -> kill-gate (exit code 2 handled cleanly as DROP)."""
    train_parts = [
        "python3 -u -I /content/code/pipeline/subformula_ranker/dpo_train.py",
        "--mode train",
        "--init-ckpt /content/ckpt/w13c1_subformula_v2_last.pt",
        "--train-slates /content/slates/train_slates.parquet",
        "--slate-molecules /content/slates/slate_molecules.parquet",
        "--slate-fp5286 /content/slates/slate_fp5286_packed.npy",
        "--teacher-scores-npz /content/out/teacher_scores_ref.npz",
        "--out-dir /content/out",
        f"--max-steps {int(max_steps)}",
        f"--batch-size {int(batch_size)}",
        f"--grad-accum {int(grad_accum)}",
        f"--lr {float(lr)}",
        f"--ema-decay {float(ema_decay)}",
        f"--lambda-anchor {float(lambda_anchor)}",
        f"--save-every {int(save_every)}",
        f"--timing-check-step {int(timing_check_step)}",
        f"--max-projected-wall-seconds {int(max_projected_wall_seconds)}",
        f"--max-wall-seconds {int(max_wall_seconds)}",
        f"--seed {int(seed)}",
        "--grad-checkpointing",
        "--num-workers 2",
        "--device cuda",
    ]
    if resume_remote:
        train_parts.append(f"--resume {resume_remote}")
    train_cmd = " ".join(train_parts)
    health_cmd = "python3 -u -I /content/code/pipeline/model_health.py /content/out/last.record.json"
    kg_inner = " ".join(
        [
            "python3 -u -I /content/code/pipeline/subformula_ranker/dpo_train.py",
            "--mode killgate",
            "--init-ckpt /content/ckpt/w13c1_subformula_v2_last.pt",
            "--post-ckpt /content/out/best_ema.pt",
            "--val-slates /content/slates/val_cho_slates.parquet",
            "--slate-molecules /content/slates/slate_molecules.parquet",
            "--slate-fp5286 /content/slates/slate_fp5286_packed.npy",
            "--out-dir /content/out",
            "--device cuda",
        ]
    )
    # Exit code 2 from killgate means FAIL_KILLGATE (clean DROP), NOT a remote crash!
    # Skip killgate if training stopped early (wall-clock or timing abort) before completing max_steps.
    done_chk = (
        "python3 -c \"import json, sys; d=json.load(open('/content/out/train_summary.json')); "
        "sys.exit(0 if (not d.get('stopped_early') and not d.get('timing_aborted')) else 1)\""
    )
    kg_cmd = (
        f"if {done_chk}; then "
        f"( {kg_inner}; rc=$?; "
        'if [ "$rc" -eq 2 ]; then echo "KILLGATE_FAIL_CLEAN (DROP)"; exit 0; else exit "$rc"; fi ); '
        'else echo "SKIP_KILLGATE_EARLY_STOP"; fi'
    )
    # Wrap ENTIRE chain in ( ... ) so `launch_detached`'s `> job.log 2>&1` captures ALL stage logs!
    return f"( {train_cmd} && {health_cmd} && {kg_cmd} )"


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="W14-T29 Colab 1x L4 launcher (<= 5.5 CU cap, decoupled precache/train, 0-CU --dry-run)"
    )
    ap.add_argument("--session", type=str, default=DEFAULT_SESSION)
    ap.add_argument("--gpu", type=str, default="L4")
    ap.add_argument("--stage", type=str, default="all", choices=("precache", "train", "all"))
    ap.add_argument("--timeout-seconds", type=int, default=3300)
    ap.add_argument("--max-wall-seconds", type=int, default=2400)
    ap.add_argument("--precache-timeout-seconds", type=int, default=900)
    ap.add_argument("--stall-timeout-seconds", type=int, default=600)
    ap.add_argument("--max-cu-budget", type=float, default=HARD_CU_CAP)
    ap.add_argument("--min-cu", type=float, default=800.0)
    ap.add_argument("--allow-low-cu", action="store_true")
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--lambda-anchor", type=float, default=0.15)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--timing-check-step", type=int, default=100)
    ap.add_argument("--max-projected-wall-seconds", type=int, default=5400)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--init-ckpt", type=Path, default=DEFAULT_INIT_CKPT)
    ap.add_argument("--slate-dir", type=Path, default=DEFAULT_SLATE_DIR)
    ap.add_argument("--teacher-scores-local", type=Path, default=None, help="Pre-cached local teacher_scores_ref.npz")
    ap.add_argument("--resume-local", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--dry-run", action="store_true", help="0-CU dry-run: validate inputs, budget, margin, and tarball")
    return ap


def _download_available_artifacts(
    sess: Any,
    out_dir: Path,
    names: tuple[str, ...],
    *,
    job_logs: tuple[str, ...] = (),
) -> list[str]:
    downloaded: list[str] = []
    for fname in names:
        local_dst = out_dir / fname
        try:
            sess.download_file_chunked(f"/content/out/{fname}", local_dst)
            downloaded.append(fname)
        except Exception as exc:  # noqa: BLE001
            _log(f"Info: remote artifact {fname} not downloaded ({exc})")
    for remote_log in job_logs:
        lname = Path(remote_log).name
        local_dst = out_dir / lname
        try:
            sess.download_file_chunked(remote_log, local_dst)
            downloaded.append(lname)
        except Exception as exc:  # noqa: BLE001
            _log(f"Info: remote log {remote_log} not downloaded ({exc})")
    return downloaded


def run_colab_launch(
    args: argparse.Namespace,
    *,
    session_factory: Callable[..., Any] = ColabSession,
    banned_exporter: Callable[[Path], dict[str, int]] = export_banned_keys_file,
) -> dict[str, Any]:
    if float(args.max_cu_budget) > HARD_CU_CAP:
        raise ValueError(f"--max-cu-budget={args.max_cu_budget} exceeds T29 hard cap of {HARD_CU_CAP} CU")
    validate_wall_margin(int(args.timeout_seconds), int(args.max_wall_seconds))
    budget_chk = enforce_cu_budget(
        args.gpu,
        "",
        int(args.timeout_seconds),
        float(args.max_cu_budget),
    )
    input_sizes = validate_required_inputs(Path(args.init_ckpt), Path(args.slate_dir))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tarball_path = out_dir / "t29_code.tar.gz"
    build_t29_code_tarball(tarball_path)

    banned_local = out_dir / "banned_keys.txt"
    ban_stats = banned_exporter(banned_local)
    if int(ban_stats.get("casmi_files_read", 0)) != 0:
        raise RuntimeError(f"STRICT CASMI LOCK violated: {ban_stats}")

    has_local_teacher = bool(args.teacher_scores_local is not None and Path(args.teacher_scores_local).is_file())
    if args.stage == "train" and not has_local_teacher:
        raise FileNotFoundError("--stage train requires an existing --teacher-scores-local file")

    ledger_path = out_dir / "cu_ledger.json"
    prior_cu = compute_prior_ledger_cu(ledger_path, default_gpu=args.gpu)
    seg_worst_case_cu = compute_stage_worst_case_cu(
        stage=str(args.stage),
        gpu=str(args.gpu),
        precache_timeout_seconds=int(args.precache_timeout_seconds),
        train_timeout_seconds=int(args.timeout_seconds),
        has_local_teacher=has_local_teacher,
    )
    projected_cumulative_cu = round(prior_cu + seg_worst_case_cu, 4)
    if projected_cumulative_cu > float(args.max_cu_budget):
        raise ValueError(
            f"Cumulative CU cap exceeded: prior_cu ({prior_cu:.3f}) + seg_worst_case_cu ({seg_worst_case_cu:.3f}) "
            f"= {projected_cumulative_cu:.3f} CU > max_cu_budget ({float(args.max_cu_budget):.3f} CU)"
        )

    precache_cmd = build_remote_precache_command()
    train_cmd = build_remote_train_command(
        max_steps=int(args.max_steps),
        batch_size=int(args.batch_size),
        grad_accum=int(args.grad_accum),
        lr=float(args.lr),
        ema_decay=float(args.ema_decay),
        lambda_anchor=float(args.lambda_anchor),
        save_every=int(args.save_every),
        timing_check_step=int(args.timing_check_step),
        max_projected_wall_seconds=int(args.max_projected_wall_seconds),
        max_wall_seconds=int(args.max_wall_seconds),
        seed=int(args.seed),
        resume_remote="/content/resume_state.pt" if args.resume_local else None,
    )

    plan: dict[str, Any] = {
        "session": args.session,
        "gpu": args.gpu,
        "stage": args.stage,
        "cu_per_hr": L4_CU_PER_HR,
        "hard_cu_cap": HARD_CU_CAP,
        "prior_cu": prior_cu,
        "seg_worst_case_cu": seg_worst_case_cu,
        "projected_cumulative_cu": projected_cumulative_cu,
        "timeout_seconds": int(args.timeout_seconds),
        "max_wall_seconds": int(args.max_wall_seconds),
        "wall_margin_seconds": int(args.timeout_seconds) - int(args.max_wall_seconds),
        "budget_check": budget_chk,
        "ledger_path": str(ledger_path),
        "input_sizes_bytes": input_sizes,
        "tarball_path": str(tarball_path),
        "tarball_bytes": int(tarball_path.stat().st_size),
        "banned_keys_local": str(banned_local),
        "banned_stats": ban_stats,
        "precache_command": precache_cmd,
        "train_command": train_cmd,
        "dry_run": bool(args.dry_run),
    }

    if args.dry_run:
        _log("DRY-RUN (0 CU): validated inputs, 1x L4 budget (<=5.5 CU), +5 min margin, banned keys, and code tarball.")
        print(json.dumps(plan, indent=2, sort_keys=True))
        return plan

    # ColabSession.__exit__ guarantees `colab stop -s <session>` in its own finally: block
    with session_factory(
        args.session,
        out_dir / "colab_meta",
        gpus=(args.gpu.strip(),),
        min_cu=float(args.min_cu),
        allow_low_cu=bool(args.allow_low_cu),
        ledger_path=ledger_path,
        ledger_extra={"task": "w14_t29_w13c1_dpo_cho", "stage": args.stage},
    ) as sess:
        allocated_gpu = str(getattr(sess, "allocated_gpu", None) or args.gpu)
        _log(f"Allocated Colab session={args.session} gpu={allocated_gpu}")

        sess.upload_file_chunked(tarball_path, "/content/t29_code.tar.gz")
        sess.exec_python(build_remote_env_setup_script(), remote_timeout=300, local_timeout=360)
        sess.upload_file_chunked(Path(args.init_ckpt), "/content/ckpt/w13c1_subformula_v2_last.pt")

        slate_dir = Path(args.slate_dir)
        for fname in SLATE_UPLOAD_FILES:
            sess.upload_file_chunked(slate_dir / fname, f"/content/slates/{fname}")

        if has_local_teacher and args.teacher_scores_local is not None:
            sess.upload_file_chunked(Path(args.teacher_scores_local), "/content/out/teacher_scores_ref.npz")
        if args.resume_local is not None and Path(args.resume_local).is_file():
            sess.upload_file_chunked(Path(args.resume_local), "/content/resume_state.pt")

        poll_err: Exception | None = None
        try:
            # Stage 1: Decoupled frozen-teacher precache (unless local teacher_scores_ref.npz was uploaded)
            if args.stage in ("precache", "all") and not has_local_teacher:
                sess.launch_detached(precache_cmd, job_prefix="/content/job/t29_precache")
                precache_res = sess.poll_remote_job(
                    job_prefix="/content/job/t29_precache",
                    timeout_seconds=int(args.precache_timeout_seconds),
                    stall_timeout_seconds=int(args.stall_timeout_seconds),
                )
                plan["precache_poll_result"] = precache_res
                _download_available_artifacts(sess, out_dir, ("teacher_scores_ref.npz",))

            # Stage 2: Zero-live-teacher training + model_health + killgate
            if args.stage in ("train", "all"):
                sess.launch_detached(train_cmd, job_prefix="/content/job/t29_train")
                train_res = sess.poll_remote_job(
                    job_prefix="/content/job/t29_train",
                    timeout_seconds=int(args.timeout_seconds),
                    stall_timeout_seconds=int(args.stall_timeout_seconds),
                )
                plan["train_poll_result"] = train_res
        except Exception as exc:  # noqa: BLE001
            poll_err = exc
            _log(f"Remote job raised {type(exc).__name__}: {exc} — downloading all available artifacts before VM release")
        finally:
            # ALWAYS download artifacts AND job logs BEFORE exiting the `with ColabSession` block!
            plan["downloaded_artifacts"] = _download_available_artifacts(
                sess, out_dir, DOWNLOAD_ARTIFACTS, job_logs=DOWNLOAD_JOB_LOGS
            )

        if poll_err is not None:
            raise poll_err
        return plan


def main(argv: list[str] | None = None) -> int:
    ap = build_argparser()
    args = ap.parse_args(argv)
    run_colab_launch(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
