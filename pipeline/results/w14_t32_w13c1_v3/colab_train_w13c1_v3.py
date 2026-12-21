"""Google Colab 1x A100 launcher for Wave 14-4 T32 Flagship W13-C1 v3 (E12).

Safety & reliability invariants:
  - Default session: `-s w14-t32-w13c1-v3`, `1x A100` (accurate rate from `pipeline/colab_client.py`:
    `APPROX_CU_PER_HR["A100"] = 12.0 CU/hr`).
  - Hard CU budget cap: `<= 32.0 CU` (enforced both per segment via `enforce_cu_budget` and across
    the full 30-epoch run via the 100-step timing check & abort guard `--timing-check-steps 100
    --max-projected-cu <= 32.0`).
  - Pre-exports `banned_ik14.txt` locally (`casmi_files_read == 0`) so Colab NEVER touches
    `legacy-pipeline/`, `build/dev04_cube/`, or CASMI.
  - Supports legacy `PG-01 real_mix` templates (T24/T26 DROP) plus optional `--extra-sim-parquet`
    for mixing in `T25`'s alkali pack if `T25` passes its pilot.
  - Supports multi-segment checkpoint resume (`--resume-local`), automatic `pipeline/model_health.py`
    verification on `/content/out/last.record.json`, and guaranteed `colab stop -s w14-t32-w13c1-v3`
    in a `finally:` block.
  - `--dry-run` validates budget, +5 min wall margin, banned IK14 export, and code tarball at 0 CU.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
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
    build_stop_cmd,
    enforce_cu_budget,
    session_config_path,
    validate_timeout_seconds,
)
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.subformula_ranker.data import build_simulable_mask, export_banned_ik14_file  # noqa: E402

MIN_WALL_MARGIN_SECONDS: int = 300
HARD_MAX_CU_CAP: float = 32.0
STARTUP_UPLOAD_BUFFER_CU: float = 1.0  # ~5 min upload/setup overhead on A100 at 12.0 CU/hr
DEFAULT_SESSION: str = "w14-t32-w13c1-v3"
DEFAULT_PACK_DIR: Path = INPUTS / "w13_unified_timstof_pack"
DEFAULT_GLACIER_CKPT: Path = INPUTS / "glacier" / "s3_arm3_v2.pt"
DEFAULT_OUT_DIR: Path = OUT / "w14_t32_w13c1_v3"
DEFAULT_SIMULABLE_MASK: Path = OUT / "w13c1_subformula" / "simulable_mask.npy"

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


def build_w13c1_v3_code_tarball(bundle_path: Path, *, root: Path = ROOT) -> Path:
    """Build isolated W13-C1 v3 code tarball including `pipeline/subformula_ranker` and `pipeline/model_health.py`."""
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


def gpu_batch_profile_v3(gpu_name: str) -> dict[str, Any]:
    """Return effective B=512 micro-batch profile for W13-C1 v3 (with K=4->8 hard negatives & subgraph tokens)."""
    g = str(gpu_name or "").upper()
    if "A100" in g or "H100" in g:
        return {
            "batch_size": 256,
            "grad_accum": 2,
            "memory_bank_size": 256,
            "grad_checkpointing": False,
            "num_workers": 8,
        }
    return {
        "batch_size": 64,
        "grad_accum": 8,
        "memory_bank_size": 256,
        "grad_checkpointing": True,
        "num_workers": 4,
    }


def validate_wall_margin(timeout_seconds: int, max_wall_seconds: int) -> None:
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


def validate_hard_cu_cap(max_cu_budget: float, max_projected_cu: float) -> None:
    if float(max_cu_budget) <= 0.0 or float(max_cu_budget) > HARD_MAX_CU_CAP:
        raise ValueError(
            f"--max-cu-budget must be in (0, {HARD_MAX_CU_CAP}], got {max_cu_budget}"
        )
    if float(max_projected_cu) <= 0.0 or float(max_projected_cu) > HARD_MAX_CU_CAP:
        raise ValueError(
            f"--max-projected-cu must be in (0, {HARD_MAX_CU_CAP}], got {max_projected_cu}"
        )


def read_cumulative_cu(ledger_path: Path) -> float:
    """Read cumulative CU spent across prior Colab segments from `colab_cu_ledger.jsonl`."""
    p = Path(ledger_path)
    if not p.is_file():
        return 0.0
    total = 0.0
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec.get("spent_cu"), (int, float)):
            total += max(0.0, float(rec["spent_cu"]))
        elif isinstance(rec.get("cu_spent"), (int, float)):
            total += max(0.0, float(rec["cu_spent"]))
        elif isinstance(rec.get("approx_cu_spent"), (int, float)):
            total += max(0.0, float(rec["approx_cu_spent"]))
        elif isinstance(rec.get("elapsed_s"), (int, float)):
            gpu_k = str(rec.get("allocated_gpu") or "A100").upper()
            rate = float(APPROX_CU_PER_HR.get(gpu_k, APPROX_CU_PER_HR["A100"]))
            total += max(0.0, (float(rec["elapsed_s"]) / 3600.0) * rate)
        elif isinstance(rec.get("elapsed_seconds"), (int, float)):
            rate = float(rec.get("approx_cu_per_hr", APPROX_CU_PER_HR["A100"]))
            total += max(0.0, (float(rec["elapsed_seconds"]) / 3600.0) * rate)
    return round(total, 4)


def enforce_cumulative_cu_cap(
    ledger_path: Path,
    segment_worst_cu: float,
    *,
    startup_buffer_cu: float = STARTUP_UPLOAD_BUFFER_CU,
    hard_cap: float = HARD_MAX_CU_CAP,
) -> dict[str, float]:
    """Fail closed if cumulative prior CU + this segment's worst-case CU (incl. upload/startup) exceeds `hard_cap`."""
    prior_cu = read_cumulative_cu(ledger_path)
    projected_cum = round(prior_cu + float(segment_worst_cu) + float(startup_buffer_cu), 4)
    if projected_cum > float(hard_cap):
        raise RuntimeError(
            f"Refusing Colab segment launch: prior_cu ({prior_cu:.2f}) + segment_worst_cu ({float(segment_worst_cu):.2f}) "
            f"+ startup_buffer_cu ({float(startup_buffer_cu):.2f}) = {projected_cum:.2f} CU > hard cap {float(hard_cap):.2f} CU"
        )
    return {
        "prior_cu": prior_cu,
        "segment_worst_cu": round(float(segment_worst_cu), 4),
        "startup_buffer_cu": round(float(startup_buffer_cu), 4),
        "projected_cumulative_cu": projected_cum,
        "hard_cap_cu": float(hard_cap),
    }


def build_remote_env_setup_script() -> str:
    return (
        "import importlib, pathlib, subprocess, sys, tarfile\n"
        "for d in ('/content/code', '/content/pack', '/content/glacier', '/content/out', '/content/job'):\n"
        "    pathlib.Path(d).mkdir(parents=True, exist_ok=True)\n"
        "with tarfile.open('/content/w13c1_v3_code.tar.gz', 'r:gz') as tf:\n"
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
        "from pipeline.subformula_ranker import tokenizer as _tok, data as _dat\n"
        "assert _tok._HAS_NUMBA is True, 'Numba JIT must be active for W13-C1 v3 tokenizer'\n"
        "assert _dat._HAS_NUMBA_SUBG is True, 'Numba JIT must be active for W13-C1 v3 subgraph extractor'\n"
        "print('CODE_AND_DEPS_OK', rdkit.__version__, numba.__version__, pyarrow.__version__)\n"
    )


def build_remote_train_command(
    *,
    gpu_name: str,
    epochs: int,
    epoch_size: int,
    max_wall_seconds: int,
    timing_check_steps: int = 100,
    max_projected_cu: float = 32.0,
    banned_remote: str = "/content/pack/banned_ik14.txt",
    simulable_mask_remote: str | None = "/content/pack/simulable_mask.npy",
    extra_sim_remotes: list[str] | None = None,
    extra_sim_already_styled: bool = False,
    extra_sim_adduct_dropout: bool = False,
    resume_remote: str | None = None,
    seed: int = 20261205,
) -> str:
    prof = gpu_batch_profile_v3(gpu_name)
    cu_rate = float(APPROX_CU_PER_HR.get(str(gpu_name or "A100").upper(), APPROX_CU_PER_HR["A100"]))
    parts = [
        "python3 -u -I /content/code/pipeline/subformula_ranker/train.py",
        "--pack-dir /content/pack",
        f"--banned-ik14-file {banned_remote}",
        "--glacier-ckpt /content/glacier/s3_arm3_v2.pt",
        "--out-dir /content/out",
        "--use-subgraph-tokens",
        "--max-subgraphs 48",
        "--use-sy-conditioning",
        "--use-multiview-neutral-fusion",
        "--multiview-n-layers 2",
        "--multiview-pair-prob 0.50",
        f"--epochs {int(epochs)}",
        f"--epoch-size {int(epoch_size)}",
        f"--batch-size {int(prof['batch_size'])}",
        f"--grad-accum {int(prof['grad_accum'])}",
        f"--memory-bank-size {int(prof['memory_bank_size'])}",
        "--frac-e180 0.28",
        "--frac-real-other 0.22",
        "--frac-sim 0.50",
        "--hard-negs-per-anchor 4",
        "--hard-negs-ramp-k 8",
        "--hard-negs-ramp-start 0.60",
        "--lambda-same-formula 1.5",
        "--lambda-global 0.5",
        "--lambda-fp 2.0",
        "--val-every 2",
        f"--timing-check-steps {int(timing_check_steps)}",
        f"--max-projected-cu {float(max_projected_cu):.2f}",
        f"--gpu-cu-per-hr {cu_rate:.2f}",
        f"--max-wall-seconds {int(max_wall_seconds)}",
        f"--seed {int(seed)}",
        f"--num-workers {int(prof['num_workers'])}",
        "--filter-workers 2",
    ]
    if simulable_mask_remote:
        parts.append(f"--simulable-mask {simulable_mask_remote}")
    if extra_sim_remotes:
        for es in extra_sim_remotes:
            parts.append(f"--extra-sim-parquet {es}")
        if extra_sim_already_styled:
            parts.append("--extra-sim-already-styled")
        if extra_sim_adduct_dropout:
            parts.append("--extra-sim-adduct-dropout")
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
    ap = argparse.ArgumentParser(
        description="W14-4 T32 Flagship W13-C1 v3 Colab 1x A100 launcher (hard <=32 CU cap, 0-CU dry-run supported)"
    )
    ap.add_argument("-s", "--session", type=str, default=DEFAULT_SESSION)
    ap.add_argument("--gpu", type=str, default="A100")
    ap.add_argument("--fallback-gpu", type=str, default="", help="Optional fallback GPU (empty = strict 1x A100)")
    ap.add_argument("--timeout-seconds", type=int, default=3000)
    ap.add_argument("--max-wall-seconds", type=int, default=2640, help="Must be <= timeout-seconds - 300 (+5 min margin)")
    ap.add_argument("--stall-timeout-seconds", type=int, default=600)
    ap.add_argument("--max-cu-budget", type=float, default=12.0, help="Per-segment worst-case CU cap (must be <= 32.0)")
    ap.add_argument("--max-projected-cu", type=float, default=32.0, help="Full-run 100-step timing-check CU abort cap (<= 32.0)")
    ap.add_argument("--timing-check-steps", type=int, default=100)
    ap.add_argument("--min-cu", type=float, default=800.0)
    ap.add_argument("--allow-low-cu", action="store_true")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--epoch-size", type=int, default=131072)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK_DIR)
    ap.add_argument(
        "--extra-sim-parquet",
        type=Path,
        action="append",
        default=None,
        help="Optional local extra sim parquet(s) (e.g. T25 alkali pack) to upload and mix into sim pool",
    )
    ap.add_argument("--extra-sim-already-styled", action="store_true", help="Skip PG-01 re-styling on T25 already-styled rows")
    ap.add_argument("--extra-sim-adduct-dropout", action="store_true", help="Enable per-adduct PG-02 dropout on T25 extra sim rows")
    ap.add_argument("--simulable-mask", type=Path, default=DEFAULT_SIMULABLE_MASK)
    ap.add_argument("--build-simulable-mask", action="store_true", help="Precompute simulable_mask.npy locally (0 CU)")
    ap.add_argument("--mask-workers", type=int, default=4)
    ap.add_argument("--glacier-ckpt", type=Path, default=DEFAULT_GLACIER_CKPT)
    ap.add_argument("--resume-local", type=Path, default=None, help="Optional local resume_state.pt to upload")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--dry-run", action="store_true", help="0-CU dry-run: validate config, budget, banned export, and tarball only")
    return ap


def _force_stop_session(session: str, meta_dir: Path) -> None:
    """Belt-and-suspenders `colab stop -s <session>` guard for `finally:` cleanup."""
    cfg = session_config_path(session, meta_dir)
    if not cfg.is_file():
        return
    try:
        subprocess.run(
            build_stop_cmd(session, cfg),
            capture_output=True,
            text=True,
            timeout=45,
            stdin=subprocess.DEVNULL,
            check=False,
        )
    except Exception:  # noqa: BLE001
        pass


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
    validate_hard_cu_cap(float(args.max_cu_budget), float(args.max_projected_cu))
    budget_chk = enforce_cu_budget(
        args.gpu,
        args.fallback_gpu or None,
        int(args.timeout_seconds),
        float(args.max_cu_budget),
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = out_dir / "colab_cu_ledger.jsonl"
    cum_chk = enforce_cumulative_cu_cap(
        ledger_path,
        float(budget_chk["worst_case_cu"]),
        startup_buffer_cu=STARTUP_UPLOAD_BUFFER_CU,
        hard_cap=HARD_MAX_CU_CAP,
    )
    tarball_path = out_dir / "w13c1_v3_code.tar.gz"
    build_w13c1_v3_code_tarball(tarball_path)

    banned_local = out_dir / "banned_ik14.txt"
    ban_stats = banned_exporter(banned_local)
    if int(ban_stats.get("casmi_files_read", 0)) != 0:
        raise RuntimeError(f"STRICT CASMI LOCK violated during banned_ik14 export: {ban_stats}")

    sim_mask_local = Path(args.simulable_mask) if args.simulable_mask is not None else None
    has_sim_mask = bool(sim_mask_local is not None and sim_mask_local.is_file())
    sim_mask_remote = "/content/pack/simulable_mask.npy" if has_sim_mask else None

    extra_sim_locals: list[Path] = []
    for p in (args.extra_sim_parquet or []):
        ep = Path(p)
        if not ep.is_file():
            raise FileNotFoundError(f"--extra-sim-parquet file not found: {ep}")
        extra_sim_locals.append(ep)
    extra_sim_remotes = [f"/content/pack/extra_sim_{i}.parquet" for i in range(len(extra_sim_locals))]

    gpus = [args.gpu.strip()]
    if args.fallback_gpu:
        for g in str(args.fallback_gpu).split(","):
            g = g.strip()
            if g and g not in gpus:
                gpus.append(g)

    plan = {
        "session": args.session,
        "gpus": gpus,
        "a100_cu_per_hr": float(APPROX_CU_PER_HR["A100"]),
        "timeout_seconds": int(args.timeout_seconds),
        "max_wall_seconds": int(args.max_wall_seconds),
        "wall_margin_seconds": int(args.timeout_seconds) - int(args.max_wall_seconds),
        "timing_check_steps": int(args.timing_check_steps),
        "max_projected_cu": float(args.max_projected_cu),
        "hard_max_cu_cap": HARD_MAX_CU_CAP,
        "ledger_path": str(ledger_path),
        "cumulative_cu_check": cum_chk,
        "budget_check": budget_chk,
        "tarball_path": str(tarball_path),
        "tarball_bytes": tarball_path.stat().st_size,
        "banned_ik14_local": str(banned_local),
        "banned_stats": ban_stats,
        "simulable_mask_local": str(sim_mask_local) if has_sim_mask else None,
        "extra_sim_parquets": [str(p) for p in extra_sim_locals],
        "a100_command_preview": build_remote_train_command(
            gpu_name="A100",
            epochs=args.epochs,
            epoch_size=args.epoch_size,
            max_wall_seconds=args.max_wall_seconds,
            timing_check_steps=args.timing_check_steps,
            max_projected_cu=args.max_projected_cu,
            simulable_mask_remote=sim_mask_remote,
            extra_sim_remotes=extra_sim_remotes,
            extra_sim_already_styled=bool(getattr(args, "extra_sim_already_styled", False)),
            extra_sim_adduct_dropout=bool(getattr(args, "extra_sim_adduct_dropout", False)),
            resume_remote="/content/resume_state.pt" if args.resume_local else None,
            seed=args.seed,
        ),
        "dry_run": bool(args.dry_run),
    }

    if args.dry_run:
        _log("DRY-RUN (0 CU): validated A100 CU rate, <=32 CU cap, cumulative ledger, +5 min margin, banned_ik14 export, and code tarball.")
        print(json.dumps(plan, indent=2, sort_keys=True))
        return plan

    # Fail-loud preflight on real run: pack files and GLACIER checkpoint must exist
    pack_dir = Path(args.pack_dir)
    for fname in PACK_UPLOAD_FILES:
        if not (pack_dir / fname).is_file():
            raise FileNotFoundError(f"Required pack file missing: {pack_dir / fname}")
    glacier_path = Path(args.glacier_ckpt)
    if not glacier_path.is_file():
        raise FileNotFoundError(f"Required GLACIER warm-start checkpoint missing: {glacier_path}")

    meta_dir = out_dir / "colab_meta"
    try:
        with session_factory(
            args.session,
            meta_dir,
            gpus=tuple(gpus),
            min_cu=float(args.min_cu),
            allow_low_cu=bool(args.allow_low_cu),
            ledger_path=ledger_path,
        ) as sess:
            allocated_gpu = str(getattr(sess, "allocated_gpu", None) or args.gpu)
            _log(f"Allocated Colab session={args.session} allocated_gpu={allocated_gpu}")

            sess.upload_file_chunked(tarball_path, "/content/w13c1_v3_code.tar.gz")
            sess.exec_python(build_remote_env_setup_script(), remote_timeout=300, local_timeout=360)

            sess.upload_file_chunked(glacier_path, "/content/glacier/s3_arm3_v2.pt")
            sess.upload_file_chunked(banned_local, "/content/pack/banned_ik14.txt")
            if has_sim_mask and sim_mask_local is not None:
                sess.upload_file_chunked(sim_mask_local, "/content/pack/simulable_mask.npy")
            for fname in PACK_UPLOAD_FILES:
                sess.upload_file_chunked(pack_dir / fname, f"/content/pack/{fname}")
            for lp, rp in zip(extra_sim_locals, extra_sim_remotes):
                sess.upload_file_chunked(lp, rp)
                sc_mol = lp.parent / "alkali_dehyd_sim_molecules.parquet"
                if sc_mol.is_file():
                    sess.upload_file_chunked(sc_mol, "/content/pack/alkali_dehyd_sim_molecules.parquet")

            resume_remote: str | None = None
            if args.resume_local is not None and Path(args.resume_local).is_file():
                resume_remote = "/content/resume_state.pt"
                sess.upload_file_chunked(Path(args.resume_local), resume_remote)

            remote_cmd = build_remote_train_command(
                gpu_name=allocated_gpu,
                epochs=int(args.epochs),
                epoch_size=int(args.epoch_size),
                max_wall_seconds=int(args.max_wall_seconds),
                timing_check_steps=int(args.timing_check_steps),
                max_projected_cu=float(args.max_projected_cu),
                banned_remote="/content/pack/banned_ik14.txt",
                simulable_mask_remote=sim_mask_remote,
                extra_sim_remotes=extra_sim_remotes,
                extra_sim_already_styled=bool(getattr(args, "extra_sim_already_styled", False)),
                extra_sim_adduct_dropout=bool(getattr(args, "extra_sim_adduct_dropout", False)),
                resume_remote=resume_remote,
                seed=int(args.seed),
            )
            sess.launch_detached(remote_cmd, job_prefix="/content/job/w13c1_v3")
            poll_err: Exception | None = None
            poll_res: Any = None
            try:
                poll_res = sess.poll_remote_job(
                    job_prefix="/content/job/w13c1_v3",
                    timeout_seconds=int(args.timeout_seconds),
                    stall_timeout_seconds=int(args.stall_timeout_seconds),
                )
            except Exception as exc:  # noqa: BLE001
                poll_err = exc
                _log(f"Remote job poll raised ({exc}); downloading any saved checkpoints before stopping VM...")

            # Always download saved checkpoints & model_health records before VM stops!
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
            if poll_err is not None:
                raise poll_err
            return plan
    finally:
        if session_factory is ColabSession:
            _force_stop_session(args.session, meta_dir)


def main(argv: list[str] | None = None) -> int:
    ap = build_argparser()
    args = ap.parse_args(argv)
    run_colab_launch(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
