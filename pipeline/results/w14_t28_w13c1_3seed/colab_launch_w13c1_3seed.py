"""Wave 14-4 T28: Concurrent `2x L4` Google Colab Training Launcher for 3-Seed `W13-C1` Ensemble.

Trains two independent seeds of the exact locked `W13-C1` v2 recipe alongside shipped `seedA`
(`build/w13c1_subformula_v2/w13c1_subformula_v2_last.pt`, `seed=20261204`):
  - `w13c1_v2_seedB`: `seed=102`, Colab session `-s w14-t28-seedB`
  - `w13c1_v2_seedC`: `seed=103`, Colab session `-s w14-t28-seedC`

Locked W13-C1 v2 recipe invariants:
  - 28 epochs (`epoch_size=131072`, `256` steps/epoch -> `7,168` nominal steps).
  - 7 max 45-min segments per seed (`14.3325 CU/seed` worst-case <= `16.0 CU/seed` hard cap;
    `28.665 CU` worst-case across 2 seeds) so both seeds reliably complete all 28 epochs.
  - Effective `B=512` on L4 (`--batch-size 64 --grad-accum 8 --memory-bank-size 256 --grad-checkpointing`).
  - `20%` sim subformula dropout (`--sim-subformula-dropout 0.20`).
  - `L_same_formula K=4` (`--hard-negs-per-anchor 4 --lambda-same-formula 1.5 --lambda-global 0.5 --lambda-fp 2.0`).
  - Legacy `PG-01 real_mix` templates ONLY (T24 `timstof_np_unlabelled` confirmed `DROP` -> NEVER used).
  - `strip_stereo=False`, `use_instrument_token=False`, `attention_mask_mode="key"`.
  - Zero `collect_banned_keys()` / `final_slice_t1.txt` / `dev04` / `CASMI` leakage (`casmi_files_read == 0`).

Safety & budget invariants:
  - Hard CU cap: `<= 16.0 CU` per seed at `2.73 CU/hr` on L4 (audited nominal `12.29 CU` / conservative `14.13 CU`).
  - Live 100-step timing check & abort guard: matches ONLY training step lines (`\\bep=\\d+/\\d+\\s+step=(\\d+)`,
    NEVER `global_step=` in resume banners) and starts the clock at the FIRST training step line of each
    segment so startup/resume delays never trigger false aborts.
  - Fail-loud preflight on real runs: requires non-empty `simulable_mask.npy`, GLACIER warm-start checkpoint,
    and all `w13_unified_timstof_pack` files.
  - Always downloads `resume_state.pt`, `last.*`, and `timing_check_100step.json` inside `with sess:` even on
    non-zero remote exit, tracks cumulative CU via `ledger_path`, and guarantees `colab stop -s <name>`
    (with isolated `--config`) in `finally:`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Callable, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.colab_client import (  # noqa: E402
    APPROX_CU_PER_HR,
    BUNDLE_INCLUDE_DIRS,
    BUNDLE_INCLUDE_FILES,
    COLAB_BIN,
    ColabSession,
    build_code_tarball,
    enforce_cu_budget,
    sha256_file,
    validate_timeout_seconds,
)
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.subformula_ranker.data import build_simulable_mask, export_banned_ik14_file  # noqa: E402

MIN_WALL_MARGIN_SECONDS: int = 300
HARD_MAX_CU_PER_SEED: float = 16.0
L4_CU_PER_HR: float = float(APPROX_CU_PER_HR["L4"])  # 2.73 CU/hr
AUDITED_L4_SEC_PER_STEP: float = 1.941
DEFAULT_MAX_SEC_PER_STEP: float = 2.65
DEFAULT_TIMING_CHECK_STEPS: int = 100
DEFAULT_MAX_SEGMENTS: int = 7
DEFAULT_SETUP_OVERHEAD_SECONDS_PER_SEG: int = 360

# Matches ONLY training step lines (e.g., "ep=6/28 step=1300 ..."), NEVER "global_step=1200" in resume banners!
TRAIN_STEP_LINE_PATTERN: str = r"\bep=\d+/\d+\s+step=(\d+)"
TRAIN_STEP_LINE_RE = re.compile(TRAIN_STEP_LINE_PATTERN)

DEFAULT_PACK_DIR: Path = INPUTS / "w13_unified_timstof_pack"
DEFAULT_GLACIER_CKPT: Path = INPUTS / "glacier" / "s3_arm3_v2.pt"
DEFAULT_OUT_ROOT: Path = OUT / "w14_t28_w13c1_3seed"
DEFAULT_SIMULABLE_MASK: Path = DEFAULT_OUT_ROOT / "simulable_mask.npy"

SEED_SPECS: dict[str, dict[str, Any]] = {
    "seedB": {
        "name": "w13c1_v2_seedB",
        "session": "w14-t28-seedB",
        "seed": 102,
    },
    "seedC": {
        "name": "w13c1_v2_seedC",
        "session": "w14-t28-seedC",
        "seed": 103,
    },
}

LOCKED_RECIPE: dict[str, Any] = {
    "epochs": 28,
    "epoch_size": 131072,
    "steps_per_epoch": 256,
    "nominal_total_steps": 7168,
    "effective_batch_size": 512,
    "l4_batch_size": 64,
    "l4_grad_accum": 8,
    "l4_memory_bank_size": 256,
    "l4_grad_checkpointing": True,
    "sim_subformula_dropout": 0.20,
    "hard_negs_per_anchor": 4,
    "lambda_same_formula": 1.5,
    "lambda_global": 0.5,
    "lambda_fp": 2.0,
    "template_source": "legacy_pg01_real_mix",
    "strip_stereo": False,
    "use_instrument_token": False,
    "attention_mask_mode": "key",
}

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
    "timing_check_100step.json",
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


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


def enforce_seed_cu_budget(
    *,
    gpu: str,
    n_segments: int,
    timeout_seconds: int,
    max_cu_per_seed: float,
) -> dict[str, Any]:
    """Enforce hard per-seed CU cap (`<= 16.0 CU/seed`) across all planned Colab segments."""
    cap = float(max_cu_per_seed)
    if cap <= 0.0 or cap > HARD_MAX_CU_PER_SEED + 1e-9:
        raise ValueError(
            f"--max-cu-per-seed must be in (0, {HARD_MAX_CU_PER_SEED}], got {cap}"
        )
    if int(n_segments) < 1:
        raise ValueError(f"--max-segments must be >= 1, got {n_segments}")

    rate = float(APPROX_CU_PER_HR.get(gpu.strip().upper(), L4_CU_PER_HR))
    seg_cu = (float(timeout_seconds) / 3600.0) * rate
    total_worst_cu = seg_cu * float(n_segments)
    if total_worst_cu > cap + 1e-9:
        raise ValueError(
            f"Planned {n_segments} segments x {seg_cu:.3f} CU/seg = {total_worst_cu:.3f} CU "
            f"exceeds per-seed cap {cap:.2f} CU (hard limit {HARD_MAX_CU_PER_SEED:.1f} CU)"
        )
    single_seg_chk = enforce_cu_budget(gpu, "", int(timeout_seconds), cap)
    return {
        "gpu": gpu.strip().upper(),
        "cu_per_hr": rate,
        "n_segments": int(n_segments),
        "timeout_seconds_per_segment": int(timeout_seconds),
        "worst_case_cu_per_segment": round(seg_cu, 4),
        "worst_case_cu_per_seed": round(total_worst_cu, 4),
        "max_cu_per_seed": round(cap, 4),
        "within_budget": True,
        "single_segment_check": single_seg_chk,
    }


def evaluate_100step_timing_guard(
    *,
    elapsed_seconds: float,
    steps_measured: int = DEFAULT_TIMING_CHECK_STEPS,
    total_steps: int = LOCKED_RECIPE["nominal_total_steps"],
    n_segments_est: int = DEFAULT_MAX_SEGMENTS,
    setup_overhead_s_per_seg: int = DEFAULT_SETUP_OVERHEAD_SECONDS_PER_SEG,
    gpu_cu_per_hr: float = L4_CU_PER_HR,
    max_cu_per_seed: float = HARD_MAX_CU_PER_SEED,
    max_sec_per_step: float = DEFAULT_MAX_SEC_PER_STEP,
) -> dict[str, Any]:
    """Evaluate 100-step timing check and decide PASS vs ABORT before burning CU."""
    if steps_measured <= 0:
        raise ValueError(f"steps_measured must be positive, got {steps_measured}")
    if elapsed_seconds <= 0.0:
        raise ValueError(f"elapsed_seconds must be positive, got {elapsed_seconds}")

    sec_per_step = float(elapsed_seconds) / float(steps_measured)
    train_hours = (sec_per_step * float(total_steps)) / 3600.0
    setup_hours = (float(n_segments_est) * float(setup_overhead_s_per_seg)) / 3600.0
    projected_total_hours = train_hours + setup_hours
    projected_total_cu = projected_total_hours * float(gpu_cu_per_hr)

    abort_reasons: list[str] = []
    if sec_per_step > float(max_sec_per_step):
        abort_reasons.append(
            f"sec_per_step={sec_per_step:.3f}s exceeds max_sec_per_step={max_sec_per_step:.3f}s"
        )
    if projected_total_cu > float(max_cu_per_seed):
        abort_reasons.append(
            f"projected_total_cu={projected_total_cu:.2f} exceeds max_cu_per_seed={max_cu_per_seed:.2f}"
        )

    return {
        "steps_measured": int(steps_measured),
        "elapsed_seconds": round(float(elapsed_seconds), 3),
        "sec_per_step": round(sec_per_step, 4),
        "audited_nominal_sec_per_step": AUDITED_L4_SEC_PER_STEP,
        "projected_train_hours": round(train_hours, 4),
        "projected_setup_hours": round(setup_hours, 4),
        "projected_total_hours": round(projected_total_hours, 4),
        "projected_total_cu": round(projected_total_cu, 3),
        "max_cu_per_seed": float(max_cu_per_seed),
        "max_sec_per_step": float(max_sec_per_step),
        "status": "ABORT" if abort_reasons else "PASS",
        "abort": bool(abort_reasons),
        "abort_reasons": abort_reasons,
    }


def monitor_step_lines_for_timing_guard(
    timed_lines: Iterable[tuple[float, str]],
    *,
    check_steps: int = DEFAULT_TIMING_CHECK_STEPS,
    total_steps: int = LOCKED_RECIPE["nominal_total_steps"],
    n_segments_est: int = DEFAULT_MAX_SEGMENTS,
    max_cu_per_seed: float = HARD_MAX_CU_PER_SEED,
    max_sec_per_step: float = DEFAULT_MAX_SEC_PER_STEP,
) -> dict[str, Any] | None:
    """Reference implementation of the live 100-step timing guard over `(timestamp_s, line)` pairs.

    Matches ONLY `TRAIN_STEP_LINE_RE` (`ep=X/Y step=Z`), ignoring `global_step=` in resume banners,
    and anchors `(t_start, step_start)` strictly at the FIRST training step line of the segment.
    """
    t_start: float | None = None
    step_start: int | None = None
    for ts, line in timed_lines:
        m = TRAIN_STEP_LINE_RE.search(line)
        if not m:
            continue
        st = int(m.group(1))
        if step_start is None:
            step_start = st
            t_start = float(ts)
            continue
        done_steps = st - step_start
        if done_steps >= int(check_steps):
            assert t_start is not None
            elapsed = max(1e-3, float(ts) - t_start)
            return evaluate_100step_timing_guard(
                elapsed_seconds=elapsed,
                steps_measured=done_steps,
                total_steps=total_steps,
                n_segments_est=n_segments_est,
                max_cu_per_seed=max_cu_per_seed,
                max_sec_per_step=max_sec_per_step,
            )
    return None


def validate_required_launch_files(
    *,
    pack_dir: Path,
    glacier_ckpt: Path,
    simulable_mask: Path | None,
    strict: bool,
) -> dict[str, Any]:
    """Check required local inputs; fail loudly when `strict=True` (all real GPU runs)."""
    missing: list[str] = []
    if not pack_dir.is_dir():
        missing.append(f"pack_dir:{pack_dir}")
    else:
        for fname in PACK_UPLOAD_FILES:
            if not (pack_dir / fname).is_file():
                missing.append(f"pack_file:{pack_dir / fname}")

    if not glacier_ckpt.is_file():
        missing.append(f"glacier_ckpt:{glacier_ckpt}")

    sim_mask_sha: str | None = None
    sim_mask_bytes: int = 0
    if simulable_mask is None or not simulable_mask.is_file():
        missing.append(f"simulable_mask:{simulable_mask}")
    else:
        sim_mask_bytes = int(simulable_mask.stat().st_size)
        if sim_mask_bytes <= 0:
            missing.append(f"simulable_mask_empty:{simulable_mask}")
        else:
            sim_mask_sha = sha256_file(simulable_mask)

    if strict and missing:
        raise FileNotFoundError(
            "Missing required preflight input(s) for Colab GPU launch: " + ", ".join(missing)
        )

    return {
        "all_present": len(missing) == 0,
        "missing": missing,
        "simulable_mask_bytes": sim_mask_bytes,
        "simulable_mask_sha256": sim_mask_sha,
    }


def build_t28_code_tarball(bundle_path: Path, *, root: Path = ROOT) -> Path:
    """Package `pipeline/subformula_ranker` and `pipeline/model_health.py` cleanly for Colab."""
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


def build_remote_env_setup_script() -> str:
    """Unpack code tarball, install rdkit/numba/pyarrow if missing, and assert Numba JIT."""
    return (
        "import importlib, pathlib, subprocess, sys, tarfile\n"
        "for d in ('/content/code', '/content/pack', '/content/glacier', '/content/out', '/content/job'):\n"
        "    pathlib.Path(d).mkdir(parents=True, exist_ok=True)\n"
        "with tarfile.open('/content/w13c1_t28_code.tar.gz', 'r:gz') as tf:\n"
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
        "print('T28_CODE_AND_DEPS_OK', rdkit.__version__, numba.__version__, pyarrow.__version__)\n"
    )


def build_remote_guarded_runner_script(
    *,
    seed: int,
    gpu_name: str = "L4",
    epochs: int = LOCKED_RECIPE["epochs"],
    epoch_size: int = LOCKED_RECIPE["epoch_size"],
    max_wall_seconds: int = 2340,
    n_segments_est: int = DEFAULT_MAX_SEGMENTS,
    simulable_mask_remote: str | None = "/content/pack/simulable_mask.npy",
    resume_remote: str | None = None,
    timing_check_steps: int = DEFAULT_TIMING_CHECK_STEPS,
    max_sec_per_step: float = DEFAULT_MAX_SEC_PER_STEP,
    max_cu_per_seed: float = HARD_MAX_CU_PER_SEED,
) -> str:
    """Build remote Python wrapper that runs `train.py` with a resume-safe 100-step timing guard."""
    is_a100 = "A100" in str(gpu_name or "").upper() or "H100" in str(gpu_name or "").upper()
    micro_bs = 128 if is_a100 else LOCKED_RECIPE["l4_batch_size"]
    grad_accum = 4 if is_a100 else LOCKED_RECIPE["l4_grad_accum"]
    cu_rate = float(APPROX_CU_PER_HR.get(str(gpu_name or "L4").upper(), L4_CU_PER_HR))
    cmd_parts = [
        "python3", "-u", "-I", "/content/code/pipeline/subformula_ranker/train.py",
        "--pack-dir", "/content/pack",
        "--banned-ik14-file", "/content/pack/banned_ik14.txt",
        "--glacier-ckpt", "/content/glacier/s3_arm3_v2.pt",
        "--out-dir", "/content/out",
        "--epochs", str(int(epochs)),
        "--epoch-size", str(int(epoch_size)),
        "--batch-size", str(micro_bs),
        "--grad-accum", str(grad_accum),
        "--memory-bank-size", str(LOCKED_RECIPE["l4_memory_bank_size"]),
        "--sim-subformula-dropout", str(LOCKED_RECIPE["sim_subformula_dropout"]),
        "--hard-negs-per-anchor", str(LOCKED_RECIPE["hard_negs_per_anchor"]),
        "--lambda-same-formula", str(LOCKED_RECIPE["lambda_same_formula"]),
        "--lambda-global", str(LOCKED_RECIPE["lambda_global"]),
        "--lambda-fp", str(LOCKED_RECIPE["lambda_fp"]),
        "--val-every", "2",
        "--log-every", "25",
        "--max-wall-seconds", str(int(max_wall_seconds)),
        "--seed", str(int(seed)),
        "--num-workers", "4",
        "--filter-workers", "2",
    ]
    if not is_a100:
        cmd_parts.append("--grad-checkpointing")
    if simulable_mask_remote:
        cmd_parts.extend(["--simulable-mask", str(simulable_mask_remote)])
    if resume_remote:
        cmd_parts.extend(["--resume", str(resume_remote)])

    setup_hrs = round((int(n_segments_est) * DEFAULT_SETUP_OVERHEAD_SECONDS_PER_SEG) / 3600.0, 4)
    return (
        "import json, pathlib, re, signal, subprocess, sys, time\n"
        f"CMD = {cmd_parts!r}\n"
        f"CHECK_STEPS = {int(timing_check_steps)}\n"
        f"MAX_SEC_PER_STEP = {float(max_sec_per_step)}\n"
        f"MAX_CU_PER_SEED = {float(max_cu_per_seed)}\n"
        f"TOTAL_STEPS = {int(epochs) * LOCKED_RECIPE['steps_per_epoch']}\n"
        f"SETUP_HOURS = {setup_hrs}\n"
        f"CU_PER_HR = {cu_rate}\n"
        f"STEP_RE = re.compile({TRAIN_STEP_LINE_PATTERN!r})\n"
        "t_start = None\n"
        "step_start = None\n"
        "checked = False\n"
        "proc = subprocess.Popen(CMD, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
        "assert proc.stdout is not None\n"
        "for line in proc.stdout:\n"
        "    print(line, end='', flush=True)\n"
        "    if checked:\n"
        "        continue\n"
        "    m = STEP_RE.search(line)\n"
        "    if not m:\n"
        "        continue\n"
        "    st = int(m.group(1))\n"
        "    if step_start is None:\n"
        "        step_start = st\n"
        "        t_start = time.monotonic()\n"
        "        continue\n"
        "    done_steps = st - step_start\n"
        "    if done_steps >= CHECK_STEPS:\n"
        "        elapsed = max(1e-3, time.monotonic() - t_start)\n"
        "        sps = elapsed / float(done_steps)\n"
        "        rem_steps = max(done_steps, TOTAL_STEPS - step_start)\n"
        "        proj_cu = ((sps * rem_steps) / 3600.0 + SETUP_HOURS) * CU_PER_HR\n"
        "        abort = (sps > MAX_SEC_PER_STEP) or (proj_cu > MAX_CU_PER_SEED)\n"
        "        rec = {'steps_measured': done_steps, 'elapsed_seconds': round(elapsed, 3),\n"
        "               'sec_per_step': round(sps, 4), 'projected_total_cu': round(proj_cu, 3),\n"
        "               'max_sec_per_step': MAX_SEC_PER_STEP, 'max_cu_per_seed': MAX_CU_PER_SEED,\n"
        "               'status': 'ABORT' if abort else 'PASS', 'abort': abort}\n"
        "        pathlib.Path('/content/out/timing_check_100step.json').write_text(json.dumps(rec, indent=2) + '\\n')\n"
        "        print(f'[TIMING_GUARD_100STEP] {rec}', flush=True)\n"
        "        checked = True\n"
        "        if abort:\n"
        "            print('[TIMING_GUARD_100STEP] ABORTING RUN TO PROTECT CU BUDGET!', flush=True)\n"
        "            proc.send_signal(signal.SIGTERM)\n"
        "            proc.wait(timeout=60)\n"
        "            sys.exit(99)\n"
        "rc = proc.wait()\n"
        "if rc != 0:\n"
        "    sys.exit(rc)\n"
        "hc = subprocess.run(['python3', '-u', '-I', '/content/code/pipeline/model_health.py', '/content/out/last.record.json'], check=False)\n"
        "sys.exit(hc.returncode)\n"
    )


def verify_local_model_health(record_path: Path) -> dict[str, Any]:
    """Run `pipeline/model_health.py` locally against a downloaded checkpoint record."""
    if not record_path.is_file():
        return {"record": str(record_path), "exists": False, "passed": False}
    proc = subprocess.run(
        [sys.executable, "-I", str(ROOT / "pipeline" / "model_health.py"), str(record_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "record": str(record_path),
        "exists": True,
        "returncode": int(proc.returncode),
        "passed": proc.returncode == 0,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def _force_colab_stop(session_name: str, config_path: Path | None = None) -> None:
    """Best-effort explicit `colab [--config ...] stop -s <name>` guard for `finally:` cleanup."""
    if not COLAB_BIN.is_file():
        return
    cmd = [str(COLAB_BIN)]
    if config_path is not None:
        cmd.extend(["--config", str(config_path)])
    cmd.extend(["stop", "-s", session_name])
    try:
        subprocess.run(cmd, capture_output=True, text=True, timeout=45, check=False)
    except Exception:  # noqa: BLE001
        pass


def _run_single_seed_colab(
    seed_key: str,
    args: argparse.Namespace,
    *,
    tarball_path: Path,
    banned_local: Path,
    sim_mask_local: Path,
    session_factory: Callable[..., Any] = ColabSession,
) -> dict[str, Any]:
    spec = SEED_SPECS[seed_key]
    session_name = str(spec["session"])
    seed_val = int(spec["seed"])
    out_root = Path(args.out_root)
    seed_out = out_root / str(spec["name"])
    seed_out.mkdir(parents=True, exist_ok=True)
    ledger_path = out_root / "colab_cu_ledger.jsonl"
    sim_mask_remote = "/content/pack/simulable_mask.npy"

    segments_done: list[dict[str, Any]] = []
    for seg_idx in range(1, int(args.max_segments) + 1):
        resume_local = seed_out / "resume_state.pt"
        has_resume = resume_local.is_file()
        meta_dir = seed_out / f"colab_meta_seg{seg_idx}"
        sess = None
        poll_exc_saved: Exception | None = None
        try:
            sess = session_factory(
                session_name,
                meta_dir,
                gpus=(str(args.gpu),),
                min_cu=float(args.min_cu),
                allow_low_cu=bool(args.allow_low_cu),
                ledger_path=ledger_path,
                ledger_extra={"task": "w14_t28", "seed_key": seed_key, "seed": seed_val, "segment": seg_idx},
            )
            with sess:
                allocated_gpu = str(getattr(sess, "allocated_gpu", None) or args.gpu)
                _log(f"[{seed_key} seg {seg_idx}/{args.max_segments}] Allocated {session_name} ({allocated_gpu})")

                sess.upload_file_chunked(tarball_path, "/content/w13c1_t28_code.tar.gz")
                sess.exec_python(build_remote_env_setup_script(), remote_timeout=300, local_timeout=360)

                sess.upload_file_chunked(Path(args.glacier_ckpt), "/content/glacier/s3_arm3_v2.pt")
                sess.upload_file_chunked(banned_local, "/content/pack/banned_ik14.txt")
                sess.upload_file_chunked(sim_mask_local, sim_mask_remote)

                for fname in PACK_UPLOAD_FILES:
                    sess.upload_file_chunked(Path(args.pack_dir) / fname, f"/content/pack/{fname}")

                resume_remote: str | None = None
                if has_resume:
                    resume_remote = "/content/resume_state.pt"
                    sess.upload_file_chunked(resume_local, resume_remote)

                runner_code = build_remote_guarded_runner_script(
                    seed=seed_val,
                    gpu_name=allocated_gpu,
                    epochs=int(args.epochs),
                    epoch_size=int(args.epoch_size),
                    max_wall_seconds=int(args.max_wall_seconds),
                    n_segments_est=int(args.max_segments),
                    simulable_mask_remote=sim_mask_remote,
                    resume_remote=resume_remote,
                    timing_check_steps=int(args.timing_check_steps),
                    max_sec_per_step=float(args.max_sec_per_step),
                    max_cu_per_seed=float(args.max_cu_per_seed),
                )
                sess.exec_python(
                    f"import pathlib; pathlib.Path('/content/job/run_t28_seed.py').write_text({runner_code!r})",
                    remote_timeout=30,
                    local_timeout=60,
                )
                sess.launch_detached(
                    "python3 -u /content/job/run_t28_seed.py",
                    job_prefix="/content/job/w13c1_t28",
                )
                poll_res: Any = None
                try:
                    poll_res = sess.poll_remote_job(
                        job_prefix="/content/job/w13c1_t28",
                        timeout_seconds=int(args.timeout_seconds),
                        stall_timeout_seconds=int(args.stall_timeout_seconds),
                    )
                except Exception as exc:  # noqa: BLE001
                    poll_exc_saved = exc
                    _log(f"[{seed_key} seg {seg_idx}] Remote job raised ({exc}); downloading artifacts before exit.")

                # ALWAYS download artifacts inside `with sess:` before raising or exiting!
                downloaded: list[str] = []
                for art in DOWNLOAD_ARTIFACTS:
                    try:
                        sess.download_file_chunked(f"/content/out/{art}", seed_out / art)
                        downloaded.append(art)
                    except Exception as exc:  # noqa: BLE001
                        _log(f"[{seed_key} seg {seg_idx}] Note: {art} not downloaded ({exc})")

                segments_done.append({
                    "segment": seg_idx,
                    "allocated_gpu": allocated_gpu,
                    "poll_result": poll_res,
                    "poll_error": str(poll_exc_saved) if poll_exc_saved is not None else None,
                    "downloaded": downloaded,
                    "spent_cu": getattr(sess, "spent_cu", None),
                })
        finally:
            cfg_path = getattr(sess, "config_path", None) if sess is not None else None
            if sess is not None and hasattr(sess, "stop"):
                try:
                    sess.stop()
                except Exception:  # noqa: BLE001
                    pass
            _force_colab_stop(session_name, config_path=cfg_path)

        # Inspect timing_check_100step.json FIRST so timing-guard aborts stop cleanly without raising
        timing_path = seed_out / "timing_check_100step.json"
        if timing_path.is_file():
            tchk = json.loads(timing_path.read_text(encoding="utf-8"))
            if tchk.get("abort"):
                _log(f"[{seed_key}] ABORTED cleanly by 100-step timing guard: {tchk}")
                break

        if poll_exc_saved is not None:
            raise poll_exc_saved

        summary_path = seed_out / "train_summary.json"
        if summary_path.is_file():
            tsum = json.loads(summary_path.read_text(encoding="utf-8"))
            if not tsum.get("stopped_early", False):
                _log(f"[{seed_key}] Completed all {args.epochs} epochs in {seg_idx} segment(s).")
                break

    health_last = verify_local_model_health(seed_out / "last.record.json")
    health_best = verify_local_model_health(seed_out / "best.record.json")
    return {
        "seed_key": seed_key,
        "name": spec["name"],
        "session": session_name,
        "seed": seed_val,
        "out_dir": str(seed_out),
        "ledger_path": str(ledger_path),
        "segments": segments_done,
        "model_health_last": health_last,
        "model_health_best": health_best,
    }


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Wave 14-4 T28: Concurrent 2x L4 Colab trainer for W13-C1 3-seed ensemble (seedB=102, seedC=103)"
    )
    ap.add_argument("--seeds", type=str, default="seedB,seedC", help="Comma-separated subset of {seedB,seedC}")
    ap.add_argument("--gpu", type=str, default="L4", help="Colab GPU type (locked to L4 at 2.73 CU/hr)")
    ap.add_argument("--max-segments", type=int, default=DEFAULT_MAX_SEGMENTS, help="Max 45-min segments/seed (7 -> 14.33 CU <= 16.0 cap)")
    ap.add_argument("--timeout-seconds", type=int, default=2700)
    ap.add_argument("--max-wall-seconds", type=int, default=2340, help="Must be <= timeout-seconds - 300 (+5 min margin)")
    ap.add_argument("--stall-timeout-seconds", type=int, default=600)
    ap.add_argument("--max-cu-per-seed", type=float, default=16.0, help="Hard CU cap per seed (<= 16.0 CU)")
    ap.add_argument("--min-cu", type=float, default=800.0)
    ap.add_argument("--allow-low-cu", action="store_true")
    ap.add_argument("--epochs", type=int, default=LOCKED_RECIPE["epochs"])
    ap.add_argument("--epoch-size", type=int, default=LOCKED_RECIPE["epoch_size"])
    ap.add_argument("--timing-check-steps", type=int, default=DEFAULT_TIMING_CHECK_STEPS)
    ap.add_argument("--max-sec-per-step", type=float, default=DEFAULT_MAX_SEC_PER_STEP)
    ap.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK_DIR)
    ap.add_argument("--simulable-mask", type=Path, default=DEFAULT_SIMULABLE_MASK)
    ap.add_argument("--build-simulable-mask", action="store_true", help="Precompute simulable_mask.npy locally (0 CU)")
    ap.add_argument("--mask-workers", type=int, default=2)
    ap.add_argument("--glacier-ckpt", type=Path, default=DEFAULT_GLACIER_CKPT)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument(
        "--dry-run",
        "--plan",
        dest="dry_run",
        action="store_true",
        help="0-CU local CPU dry-run: validate CU cap, +5 min margin, timing guard, banned export, and code tarball",
    )
    return ap


def run_launcher(
    args: argparse.Namespace,
    *,
    session_factory: Callable[..., Any] = ColabSession,
    banned_exporter: Callable[[Path], dict[str, int]] = export_banned_ik14_file,
) -> dict[str, Any]:
    if getattr(args, "build_simulable_mask", False):
        info = build_simulable_mask(args.pack_dir, args.simulable_mask, max_workers=int(args.mask_workers))
        info["sha256"] = sha256_file(args.simulable_mask)
        info["bytes"] = int(Path(args.simulable_mask).stat().st_size)
        _log(f"Precomputed simulable mask: {info}")
        print(json.dumps(info, indent=2, sort_keys=True))
        return info

    seed_keys = [s.strip() for s in str(args.seeds).split(",") if s.strip()]
    if not seed_keys:
        raise ValueError("At least one seed must be specified via --seeds")
    for sk in seed_keys:
        if sk not in SEED_SPECS:
            raise ValueError(f"Unknown seed key {sk!r}; expected subset of {tuple(SEED_SPECS)}")

    validate_wall_margin(int(args.timeout_seconds), int(args.max_wall_seconds))
    budget_chk = enforce_seed_cu_budget(
        gpu=str(args.gpu),
        n_segments=int(args.max_segments),
        timeout_seconds=int(args.timeout_seconds),
        max_cu_per_seed=float(args.max_cu_per_seed),
    )

    sim_mask_local = Path(args.simulable_mask) if args.simulable_mask is not None else None
    preflight = validate_required_launch_files(
        pack_dir=Path(args.pack_dir),
        glacier_ckpt=Path(args.glacier_ckpt),
        simulable_mask=sim_mask_local,
        strict=not bool(args.dry_run),
    )

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    tarball_path = out_root / "w13c1_t28_code.tar.gz"
    build_t28_code_tarball(tarball_path)

    banned_local = out_root / "banned_ik14.txt"
    ban_stats = banned_exporter(banned_local)
    if int(ban_stats.get("casmi_files_read", 0)) != 0:
        raise RuntimeError(f"STRICT CASMI LOCK violated during banned_ik14 export: {ban_stats}")

    sim_mask_remote = "/content/pack/simulable_mask.npy" if preflight["simulable_mask_sha256"] else None

    nominal_timing_check = evaluate_100step_timing_guard(
        elapsed_seconds=AUDITED_L4_SEC_PER_STEP * float(args.timing_check_steps),
        steps_measured=int(args.timing_check_steps),
        total_steps=int(args.epochs) * LOCKED_RECIPE["steps_per_epoch"],
        n_segments_est=int(args.max_segments),
        max_cu_per_seed=float(args.max_cu_per_seed),
        max_sec_per_step=float(args.max_sec_per_step),
    )

    plan: dict[str, Any] = {
        "schema": "w14_t28_colab_plan/v1",
        "dry_run": bool(args.dry_run),
        "casmi_files_read": 0,
        "locked_recipe": LOCKED_RECIPE,
        "seeds": [SEED_SPECS[sk] for sk in seed_keys],
        "concurrency": len(seed_keys),
        "gpu": str(args.gpu).upper(),
        "timeout_seconds": int(args.timeout_seconds),
        "max_wall_seconds": int(args.max_wall_seconds),
        "wall_margin_seconds": int(args.timeout_seconds) - int(args.max_wall_seconds),
        "budget_per_seed": budget_chk,
        "total_worst_case_cu_all_seeds": round(
            float(budget_chk["worst_case_cu_per_seed"]) * len(seed_keys), 4
        ),
        "nominal_100step_timing_guard": nominal_timing_check,
        "preflight_files": preflight,
        "tarball_path": str(tarball_path),
        "tarball_bytes": tarball_path.stat().st_size,
        "banned_ik14_local": str(banned_local),
        "banned_stats": ban_stats,
        "simulable_mask_local": str(sim_mask_local) if preflight["simulable_mask_sha256"] else None,
        "ledger_path": str(out_root / "colab_cu_ledger.jsonl"),
        "runner_script_previews": {
            sk: build_remote_guarded_runner_script(
                seed=int(SEED_SPECS[sk]["seed"]),
                epochs=int(args.epochs),
                epoch_size=int(args.epoch_size),
                max_wall_seconds=int(args.max_wall_seconds),
                n_segments_est=int(args.max_segments),
                simulable_mask_remote=sim_mask_remote,
                timing_check_steps=int(args.timing_check_steps),
                max_sec_per_step=float(args.max_sec_per_step),
                max_cu_per_seed=float(args.max_cu_per_seed),
            )[:320] + "..."
            for sk in seed_keys
        },
    }

    if args.dry_run:
        _log("DRY-RUN / PLAN (0 CU): validated 2x L4 budget (7 segs), +5 min margin, 100-step guard, preflight files, banned export, and tarball.")
        print(json.dumps(plan, indent=2, sort_keys=True))
        return plan

    assert sim_mask_local is not None
    results: dict[str, Any] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(seed_keys)) as pool:
        futs = {
            pool.submit(
                _run_single_seed_colab,
                sk,
                args,
                tarball_path=tarball_path,
                banned_local=banned_local,
                sim_mask_local=sim_mask_local,
                session_factory=session_factory,
            ): sk
            for sk in seed_keys
        }
        for fut in concurrent.futures.as_completed(futs):
            sk = futs[fut]
            results[sk] = fut.result()

    plan["seed_results"] = results
    manifest_path = out_root / "t28_colab_launch_manifest.json"
    manifest_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return plan


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_argparser()
    args = ap.parse_args(list(argv) if argv is not None else None)
    run_launcher(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
