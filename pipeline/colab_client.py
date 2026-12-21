"""Shared Google Colab CLI client, chunked transfer, tarball builder, and job watchdog (`colab_client/v1`).

Provides battle-tested, fail-closed primitives for coordinator-only Colab GPU runs:
  - `ColabSession`: context manager enforcing `colab usage` (`min_cu=150.0` default) and
    `colab sessions` (`max_active_sessions=6` default), automatic GPU fallback `("L4", "A100", "T4")`,
    isolated per-session `--config` placed BEFORE every subcommand, and guaranteed `colab stop -s <name>`
    in `__exit__` (and on allocation timeout / `KeyboardInterrupt`).
  - `exec_python()`: executes a local temp script via `colab exec -f` with 3-attempt retry + backoff
    on transient fresh-kernel timeouts.
  - `upload_file_chunked()` & `download_file_chunked()`: 4-way parallel 24 MB chunking with per-thread
    isolated `--config` copies, single-pass SHA-256 verification, and atomic reassembly.
  - `build_code_tarball()`: packages production `pipeline/` + `clean/` (excluding `pipeline/results/`,
    `pipeline/tests/`, `pipeline/docs/`, `legacy-pipeline/`, `build/`, `.venv`, `__pycache__`) so
    extracting outside the repository passes `python -I ... --help`.
  - `launch_detached_job()` & `poll_remote_job()`: atomic `rc.tmp && mv rc.tmp rc`, structured
    `POLL_STATUS:`/`POLL_LINES:`/`POLL_ALIVE:`/`POLL_TAIL:` markers, `stall_timeout_seconds`,
    `pid_alive and gpu_util > 0%` activity detection bounded by hard deadline (`<= 14400s`, with
    timeouts `> 3600s` gated behind explicit `max_cu_budget > 0` and `stall_timeout_seconds > 0`),
    and opt-in periodic mid-run checkpoint sync.
  - `pull_static_pack_remote()`: fast remote pull for immutable static packs from private Kaggle
    datasets or Google Drive with SHA-256 verification and automatic chunk-upload fallback.

Zero imports from `pipeline.results.*` or `legacy-pipeline` — safe for offline Colab & Kaggle bundles.
"""
from __future__ import annotations

import concurrent.futures
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]

SCHEMA_VERSION = "colab_client/v1"
COLAB_BIN = Path.home() / ".local" / "bin" / "colab"

DEFAULT_GPU_FALLBACK: tuple[str, ...] = ("L4", "A100", "T4")
DEFAULT_TIMEOUT_SECONDS = 2700  # 45 min safe default for short commands
MAX_TIMEOUT_SECONDS = 3300  # legacy safe upper cap (< 1 hour) for unguarded callers
SHORT_COMMAND_MAX_TIMEOUT_SECONDS = 3600  # > 1 hr requires allow_long_timeout + CU budget + stall watchdog
MAX_LONG_TIMEOUT_SECONDS = 14400  # 4 hr hard cap for verified long training runs
MIN_CU_BALANCE_GUARD = 150.0
DEFAULT_MAX_ACTIVE_SESSIONS = 6
DEFAULT_CHUNK_MB = 24
DEFAULT_TRANSFER_WORKERS = 4
DEFAULT_REASSEMBLY_REMOTE_TIMEOUT = 180
DEFAULT_REASSEMBLY_LOCAL_TIMEOUT = 240
DEFAULT_REASSEMBLY_BACKOFF_S = 3.0
DEFAULT_REASSEMBLY_SCALE_THRESHOLD_BYTES = 1 * 1024 * 1024 * 1024  # 1 GiB
DEFAULT_REASSEMBLY_MAX_REMOTE_TIMEOUT = 360
DEFAULT_DL_PREP_REMOTE_TIMEOUT = 45
DEFAULT_DL_PREP_LOCAL_TIMEOUT = 60
DEFAULT_DL_PREP_BACKOFF_S = 3.0
DEFAULT_METADATA_REMOTE_TIMEOUT = 30
DEFAULT_METADATA_LOCAL_TIMEOUT = 45
DEFAULT_METADATA_BACKOFF_S = 3.0
DEFAULT_STALL_TIMEOUT_SECONDS = 600
DEFAULT_HEARTBEAT_IDLE_SECONDS = 90
DEFAULT_POLL_INTERVAL_SECONDS = 30
DEFAULT_CHECKPOINT_SYNC_INTERVAL_SECONDS = 1800  # 30 min opt-in mid-run checkpoint sync

# Conservative worst-case Colab compute-unit rates (CU/hr; L4 updated from 2.33 to measured 2.73 on 3 Dec 2026)
APPROX_CU_PER_HR: dict[str, float] = {
    "T4": 1.2,
    "L4": 2.73,
    "A100": 12.0,
    "H100": 18.0,
}

BUNDLE_INCLUDE_FILES: tuple[str, ...] = (
    "pipeline/__init__.py",
    "pipeline/paths.py",
    "pipeline/config.py",
    "pipeline/amp_utils.py",
    "pipeline/multi_gpu.py",
    "pipeline/colab_client.py",
    "pipeline/colab_job.py",
    "pipeline/threading_guard.py",
    "pipeline/evaluation/__init__.py",
    "pipeline/evaluation/catalog.py",
    "pipeline/evaluation/dev04_cube.py",
    "pipeline/evaluation/frozen_baselines.py",
    "pipeline/evaluation/judge.py",
    "pipeline/evaluation/sim_cache.py",
    "pipeline/evaluation/lao_runner.py",
)
BUNDLE_INCLUDE_DIRS: tuple[str, ...] = (
    "clean",
    "pipeline/profiles",
    "pipeline/spectra",
    "pipeline/formula",
    "pipeline/formula_rank",
    "pipeline/formula_to_isomer",
    "pipeline/isomer_rank",
    "pipeline/glacier",
    "pipeline/flare",
    "pipeline/iceberg",
)
BUNDLE_SKIP_DIRS: frozenset[str] = frozenset({
    "__pycache__",
    ".pytest_cache",
    ".venv",
    "build",
    "data",
    "results",
    "tests",
    "docs",
    "legacy-pipeline",
    "answers_at_places_2_to_25",
    "sources",
})
BUNDLE_SKIP_SUFFIXES: frozenset[str] = frozenset({".pyc", ".pyo", ".tmp", ".md"})


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _default_log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


# --------------------------------------------------------------------------------------------- validation & guards


def validate_timeout_seconds(
    timeout_seconds: int,
    *,
    allow_long_timeout: bool = False,
    max_cu_budget: float | None = None,
    stall_timeout_seconds: int | None = None,
) -> int:
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, int):
        raise ValueError(f"timeout_seconds must be an integer, got {timeout_seconds!r}")
    cap = MAX_LONG_TIMEOUT_SECONDS if allow_long_timeout else MAX_TIMEOUT_SECONDS
    if timeout_seconds < 60 or timeout_seconds > cap:
        raise ValueError(
            f"timeout_seconds must be in [60, {cap}], got {timeout_seconds}"
        )
    if timeout_seconds > SHORT_COMMAND_MAX_TIMEOUT_SECONDS:
        if (
            max_cu_budget is None
            or isinstance(max_cu_budget, bool)
            or not isinstance(max_cu_budget, (int, float))
            or not math.isfinite(float(max_cu_budget))
            or float(max_cu_budget) <= 0.0
        ):
            raise ValueError(
                f"timeout_seconds={timeout_seconds} (> {SHORT_COMMAND_MAX_TIMEOUT_SECONDS}s) requires "
                f"explicit max_cu_budget > 0, got {max_cu_budget!r}"
            )
        if (
            stall_timeout_seconds is None
            or isinstance(stall_timeout_seconds, bool)
            or not isinstance(stall_timeout_seconds, int)
            or stall_timeout_seconds < 60
            or stall_timeout_seconds > MAX_LONG_TIMEOUT_SECONDS
        ):
            raise ValueError(
                f"timeout_seconds={timeout_seconds} (> {SHORT_COMMAND_MAX_TIMEOUT_SECONDS}s) requires "
                f"explicit stall_timeout_seconds in [60, {MAX_LONG_TIMEOUT_SECONDS}], got {stall_timeout_seconds!r}"
            )
    return int(timeout_seconds)


def validate_stall_timeout_seconds(
    stall_timeout_seconds: int,
    *,
    allow_long_timeout: bool = False,
) -> int:
    if isinstance(stall_timeout_seconds, bool) or not isinstance(stall_timeout_seconds, int):
        raise ValueError(f"stall_timeout_seconds must be an integer, got {stall_timeout_seconds!r}")
    cap = MAX_LONG_TIMEOUT_SECONDS if allow_long_timeout else MAX_TIMEOUT_SECONDS
    if stall_timeout_seconds < 60 or stall_timeout_seconds > cap:
        raise ValueError(
            f"stall_timeout_seconds must be in [60, {cap}], got {stall_timeout_seconds}"
        )
    return int(stall_timeout_seconds)


def compute_cu_budget_check(
    gpu: str,
    fallback_gpu: str | Sequence[str] | None,
    timeout_seconds: int,
    max_cu_budget: float,
    *,
    allow_long_timeout: bool = False,
) -> dict[str, Any]:
    """Compute conservative worst-case CU spend across primary AND ALL fallback GPUs."""
    budget = float(max_cu_budget)
    if isinstance(max_cu_budget, bool) or not math.isfinite(budget) or budget <= 0.0:
        raise ValueError(f"max_cu_budget must be a finite positive float, got {max_cu_budget!r}")
    t_sec = validate_timeout_seconds(
        int(timeout_seconds),
        allow_long_timeout=allow_long_timeout,
        max_cu_budget=budget,
        stall_timeout_seconds=DEFAULT_STALL_TIMEOUT_SECONDS,
    )

    raw_gpus = [str(gpu or "").strip()]
    if fallback_gpu:
        if isinstance(fallback_gpu, str):
            raw_gpus.extend(g.strip() for g in fallback_gpu.split(",") if g.strip())
        else:
            raw_gpus.extend(str(g).strip() for g in fallback_gpu if str(g).strip())
    cand_gpus: list[str] = []
    for g in raw_gpus:
        if g and g not in cand_gpus:
            cand_gpus.append(g)
    if not cand_gpus:
        raise ValueError("at least one GPU type must be specified")

    hrs = max(t_sec, 60) / 3600.0
    max_known_rate = max(APPROX_CU_PER_HR.values())
    rates: dict[str, float] = {}
    worst_by_gpu: dict[str, float] = {}
    for g in cand_gpus:
        r = float(APPROX_CU_PER_HR.get(g.upper(), max_known_rate))
        rates[g] = r
        worst_by_gpu[g] = round(hrs * r, 3)

    worst_cu = max(worst_by_gpu.values())
    within = all(v <= budget for v in worst_by_gpu.values())
    return {
        "candidate_gpus": cand_gpus,
        "timeout_seconds": t_sec,
        "timeout_hours": round(hrs, 3),
        "max_cu_budget": budget,
        "approx_cu_per_hr": rates,
        "worst_case_cu_by_gpu": worst_by_gpu,
        "worst_case_cu": worst_cu,
        "within_budget": within,
    }


def enforce_cu_budget(
    gpu: str,
    fallback_gpu: str | Sequence[str] | None,
    timeout_seconds: int,
    max_cu_budget: float,
    *,
    allow_long_timeout: bool = False,
) -> dict[str, Any]:
    chk = compute_cu_budget_check(
        gpu,
        fallback_gpu,
        timeout_seconds,
        max_cu_budget,
        allow_long_timeout=allow_long_timeout,
    )
    if not chk["within_budget"]:
        raise RuntimeError(
            f"Refusing Colab GPU allocation: worst-case CU {chk['worst_case_cu']:.2f} "
            f"(by GPU: {chk['worst_case_cu_by_gpu']}, timeout={chk['timeout_seconds']}s) "
            f"exceeds --max-cu-budget {chk['max_cu_budget']:.2f} CU. "
            "Lower --timeout-seconds, remove high-rate --fallback-gpu, or raise --max-cu-budget explicitly."
        )
    return chk


def parse_colab_usage(stdout: str) -> dict[str, Any]:
    """Parse balance, usage rate, and active assignments from `colab usage` stdout."""
    bal = None
    rate = None
    active = None
    m = re.search(r"Current balance:\s*([0-9][0-9,]*\.?[0-9]*)", stdout or "")
    if m:
        bal = float(m.group(1).replace(",", ""))
    m = re.search(r"Usage rate:\s*([0-9][0-9,]*\.?[0-9]*)", stdout or "")
    if m:
        rate = float(m.group(1).replace(",", ""))
    m = re.search(r"Active assignments:\s*(\d+)", stdout or "")
    if m:
        active = int(m.group(1))
    return {
        "balance_cu": bal,
        "rate_cu_per_hr": rate,
        "active_assignments": active,
    }


def enforce_min_cu_balance(
    usage_info: Mapping[str, Any],
    *,
    allow_low_cu: bool = False,
    min_balance: float = MIN_CU_BALANCE_GUARD,
) -> None:
    """Enforce autonomous > 150 CU swarm floor (user authorized 7 Dec 2026; fail closed on low or unreadable balance unless `allow_low_cu`)."""
    if allow_low_cu:
        return
    bal = usage_info.get("balance_cu")
    if bal is None or not math.isfinite(float(bal)):
        raise RuntimeError(
            "Refusing Colab GPU allocation: unable to read `colab usage` balance "
            "(ask the user first or pass --allow-low-cu with user authorization)."
        )
    if float(bal) <= float(min_balance):
        raise RuntimeError(
            f"Refusing Colab GPU allocation: Colab balance {float(bal):.2f} CU <= {float(min_balance):.0f} CU guard "
            f"(AGENTS.md requires user authorization at <= {float(min_balance):.0f} CU; pass --allow-low-cu only after approval)."
        )


def enforce_max_active_sessions(
    usage_info: Mapping[str, Any],
    *,
    max_active_sessions: int = DEFAULT_MAX_ACTIVE_SESSIONS,
) -> None:
    """Enforce AGENTS.md swarm active Colab session cap (default: at most 6 active sessions)."""
    if isinstance(max_active_sessions, bool) or not isinstance(max_active_sessions, int) or max_active_sessions < 1:
        raise ValueError(f"max_active_sessions must be a positive integer, got {max_active_sessions!r}")
    active = usage_info.get("active_assignments")
    if active is None:
        raise RuntimeError(
            "Refusing Colab GPU allocation: unable to read active assignments count from `colab usage` "
            "(cannot verify swarm active GPU session cap)."
        )
    if int(active) >= int(max_active_sessions):
        raise RuntimeError(
            f"Refusing Colab GPU allocation: {int(active)} active Colab assignment(s) >= "
            f"--max-active-sessions {int(max_active_sessions)} (AGENTS.md swarm {int(max_active_sessions)}-GPU cap)."
        )


def append_cu_ledger(ledger_path: Path, entry: Mapping[str, Any]) -> None:
    ledger_path = Path(ledger_path)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(entry), sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


# --------------------------------------------------------------------------------------------- CLI command builders


def session_config_path(session: str, out_dir: Path) -> Path:
    colab_dir = Path(out_dir) / "colab"
    colab_dir.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(session))
    if not safe:
        raise ValueError(f"invalid Colab session name: {session!r}")
    return colab_dir / f"sessions_{safe}.json"


def build_colab_cmd(subargs: Sequence[str], *, config: Path, colab_bin: Path = COLAB_BIN) -> list[str]:
    """Build a `colab` CLI invocation with `--config <path>` ALWAYS placed BEFORE the subcommand."""
    return [str(colab_bin), "--config", str(config), *[str(x) for x in subargs]]


def build_usage_cmd(config: Path, *, colab_bin: Path = COLAB_BIN) -> list[str]:
    return build_colab_cmd(["usage"], config=config, colab_bin=colab_bin)


def build_sessions_cmd(config: Path, *, colab_bin: Path = COLAB_BIN) -> list[str]:
    return build_colab_cmd(["sessions"], config=config, colab_bin=colab_bin)


def build_new_cmd(session: str, gpu: str, config: Path, *, colab_bin: Path = COLAB_BIN) -> list[str]:
    return build_colab_cmd(["new", "-s", session, "--gpu", gpu], config=config, colab_bin=colab_bin)


def build_upload_cmd(
    session: str,
    local_path: Path | str,
    remote_path: str,
    config: Path,
    *,
    colab_bin: Path = COLAB_BIN,
) -> list[str]:
    return build_colab_cmd(["upload", "-s", session, str(local_path), str(remote_path)], config=config, colab_bin=colab_bin)


def build_exec_file_cmd(
    session: str,
    script_path: Path | str,
    config: Path,
    *,
    remote_timeout: int = 90,
    colab_bin: Path = COLAB_BIN,
) -> list[str]:
    return build_colab_cmd(
        ["exec", "-s", session, "-f", str(script_path), "--timeout", str(int(remote_timeout))],
        config=config,
        colab_bin=colab_bin,
    )


def build_download_cmd(
    session: str,
    remote_path: str,
    local_path: Path | str,
    config: Path,
    *,
    colab_bin: Path = COLAB_BIN,
) -> list[str]:
    return build_colab_cmd(["download", "-s", session, str(remote_path), str(local_path)], config=config, colab_bin=colab_bin)


def build_stop_cmd(session: str, config: Path, *, colab_bin: Path = COLAB_BIN) -> list[str]:
    return build_colab_cmd(["stop", "-s", session], config=config, colab_bin=colab_bin)


# --------------------------------------------------------------------------------------------- subprocess & exec_python


def _run_cmd(cmd: list[str], *, timeout: int = 300, check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"colab command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _run_cmd_retry(
    cmd: list[str],
    *,
    timeout: int = 300,
    retries: int = 3,
    backoff_s: float = 4.0,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    log: Callable[[str], None] = _default_log,
) -> subprocess.CompletedProcess[str]:
    runner = run_cmd if run_cmd is not None else _run_cmd
    sleeper = sleep_fn if sleep_fn is not None else time.sleep
    last_err: Exception | None = None
    n_tries = max(1, int(retries))
    for attempt in range(1, n_tries + 1):
        try:
            return runner(cmd, timeout=timeout, check=True)
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            last_err = exc
            if attempt < n_tries:
                log(f"  retry {attempt}/{n_tries} after error: {str(exc)[-240:]}")
                sleeper(backoff_s * attempt)
    raise RuntimeError(f"Command failed after {n_tries} attempts: {last_err}")


def exec_python(
    session: str,
    code: str,
    config: Path,
    *,
    remote_timeout: int = 90,
    local_timeout: int = 120,
    retries: int = 3,
    backoff_s: float = 10.0,
    check: bool = True,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    log: Callable[[str], None] = _default_log,
) -> subprocess.CompletedProcess[str]:
    """Execute Python code on Colab via `colab --config <cfg> exec -s <session> -f <tmp.py>` with retry + backoff."""
    runner = run_cmd if run_cmd is not None else _run_cmd
    sleeper = sleep_fn if sleep_fn is not None else time.sleep
    n_tries = max(1, int(retries))
    with tempfile.NamedTemporaryFile("w", suffix=".py", prefix="colab_client_exec_", delete=False) as tf:
        tf.write(code)
        tmp_path = Path(tf.name)
    try:
        last_err: Exception | None = None
        for attempt in range(1, n_tries + 1):
            try:
                return runner(
                    build_exec_file_cmd(session, tmp_path, config, remote_timeout=remote_timeout),
                    timeout=local_timeout,
                    check=check,
                )
            except (RuntimeError, subprocess.TimeoutExpired) as exc:
                last_err = exc
                if attempt < n_tries:
                    log(f"  exec retry {attempt}/{n_tries} after error: {str(exc)[-240:]}")
                    sleeper(backoff_s * attempt)
        if not check:
            return subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr=str(last_err))
        raise RuntimeError(f"colab exec failed after {n_tries} attempts: {last_err}")
    finally:
        tmp_path.unlink(missing_ok=True)


# --------------------------------------------------------------------------------------------- chunked transfer


def split_file_chunks(
    src: Path,
    chunk_dir: Path,
    chunk_bytes: int = DEFAULT_CHUNK_MB * 1024 * 1024,
) -> tuple[list[Path], str]:
    """Split `src` into <= `chunk_bytes` parts in `chunk_dir`; return `(chunk_paths, full_sha256)`."""
    if chunk_bytes <= 0:
        raise ValueError(f"chunk_bytes must be positive, got {chunk_bytes}")
    src = Path(src)
    chunk_dir = Path(chunk_dir)
    chunk_dir.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    parts: list[Path] = []
    idx = 0
    with src.open("rb") as fin:
        while True:
            rem = int(chunk_bytes)
            part_path = chunk_dir / f"{src.name}.part{idx:04d}"
            written = 0
            with part_path.open("wb") as fout:
                while rem > 0:
                    buf = fin.read(min(1 << 20, rem))
                    if not buf:
                        break
                    h.update(buf)
                    fout.write(buf)
                    written += len(buf)
                    rem -= len(buf)
            if written == 0:
                part_path.unlink(missing_ok=True)
                break
            parts.append(part_path)
            idx += 1
    if not parts:
        empty_part = chunk_dir / f"{src.name}.part0000"
        empty_part.write_bytes(b"")
        parts.append(empty_part)
    return parts, h.hexdigest()


def reassemble_chunks(chunk_paths: Sequence[Path], dst: Path, expected_sha256: str) -> str:
    """Concatenate `chunk_paths` in order into `dst`, verify SHA-256 (fail-closed!), and clean up chunks."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp")
    h = hashlib.sha256()
    try:
        with tmp.open("wb") as fout:
            for p in chunk_paths:
                with Path(p).open("rb") as fin:
                    for blk in iter(lambda: fin.read(1 << 20), b""):
                        h.update(blk)
                        fout.write(blk)
            fout.flush()
            os.fsync(fout.fileno())
        got = h.hexdigest()
        if got != expected_sha256:
            raise RuntimeError(
                f"Chunk reassembly SHA-256 mismatch for {dst.name}: got {got}, expected {expected_sha256}"
            )
        os.chmod(tmp, 0o644)
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    for p in chunk_paths:
        Path(p).unlink(missing_ok=True)
    return got


def compute_reassembly_timeouts(
    file_size_bytes: int,
    *,
    remote_timeout: int | None = None,
    local_timeout: int | None = None,
) -> tuple[int, int]:
    """Compute `(remote_timeout, local_timeout)` for chunk reassembly / SHA-256 verification.

    For standard bundles (<= 1 GiB), defaults to `(180, 240)` seconds so 400 MB+ checkpoints
    never time out during Colab disk reassembly. For multi-GB bundles (> 1 GiB), scales
    modestly (+15 s per extra GiB, capped at 360 s remote / 420 s local) unless explicitly overridden.
    """
    if isinstance(file_size_bytes, bool) or not isinstance(file_size_bytes, int) or file_size_bytes < 0:
        raise ValueError(f"file_size_bytes must be a non-negative integer, got {file_size_bytes!r}")
    if remote_timeout is not None:
        if isinstance(remote_timeout, bool) or not isinstance(remote_timeout, int) or remote_timeout < 1:
            raise ValueError(f"reassembly_remote_timeout must be a positive integer, got {remote_timeout!r}")
        eff_remote = int(remote_timeout)
    elif file_size_bytes <= DEFAULT_REASSEMBLY_SCALE_THRESHOLD_BYTES:
        eff_remote = DEFAULT_REASSEMBLY_REMOTE_TIMEOUT
    else:
        extra_gib = math.ceil((file_size_bytes - DEFAULT_REASSEMBLY_SCALE_THRESHOLD_BYTES) / (1024 * 1024 * 1024))
        eff_remote = min(
            DEFAULT_REASSEMBLY_MAX_REMOTE_TIMEOUT,
            DEFAULT_REASSEMBLY_REMOTE_TIMEOUT + 15 * extra_gib,
        )

    if local_timeout is not None:
        if isinstance(local_timeout, bool) or not isinstance(local_timeout, int) or local_timeout < 1:
            raise ValueError(f"reassembly_local_timeout must be a positive integer, got {local_timeout!r}")
        eff_local = int(local_timeout)
    else:
        eff_local = eff_remote + (DEFAULT_REASSEMBLY_LOCAL_TIMEOUT - DEFAULT_REASSEMBLY_REMOTE_TIMEOUT)

    if eff_local < eff_remote:
        raise ValueError(
            f"reassembly_local_timeout ({eff_local}s) must be >= reassembly_remote_timeout ({eff_remote}s)"
        )
    return eff_remote, eff_local


def upload_file_chunked(
    session: str,
    local_path: Path,
    remote_path: str,
    config: Path,
    *,
    chunk_mb: int = DEFAULT_CHUNK_MB,
    chunk_bytes: int | None = None,
    retries: int = 3,
    workers: int = DEFAULT_TRANSFER_WORKERS,
    reassembly_remote_timeout: int | None = None,
    reassembly_local_timeout: int | None = None,
    reassembly_backoff_s: float = DEFAULT_REASSEMBLY_BACKOFF_S,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    exec_fn: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    log: Callable[[str], None] = _default_log,
) -> str:
    """Upload `local_path` to `remote_path` via parallel <= `chunk_mb` MB chunks + remote SHA-256 verification."""
    local_path = Path(local_path)
    eff_chunk_bytes = int(chunk_bytes) if chunk_bytes is not None else int(chunk_mb) * 1024 * 1024
    if eff_chunk_bytes <= 0:
        raise ValueError(f"chunk size must be positive, got {eff_chunk_bytes}")
    if isinstance(reassembly_backoff_s, bool) or not math.isfinite(float(reassembly_backoff_s)) or float(reassembly_backoff_s) < 0.0:
        raise ValueError(f"reassembly_backoff_s must be a non-negative finite number, got {reassembly_backoff_s!r}")
    exec_runner = exec_fn if exec_fn is not None else (
        lambda s, code, cfg, **kw: exec_python(s, code, cfg, run_cmd=run_cmd, sleep_fn=sleep_fn, log=log, **kw)
    )
    sz = local_path.stat().st_size
    reasm_remote_t, reasm_local_t = compute_reassembly_timeouts(
        sz,
        remote_timeout=reassembly_remote_timeout,
        local_timeout=reassembly_local_timeout,
    )

    if sz <= eff_chunk_bytes:
        full_sha = sha256_file(local_path)
        _run_cmd_retry(
            build_upload_cmd(session, local_path, remote_path, config),
            timeout=300,
            retries=retries,
            run_cmd=run_cmd,
            sleep_fn=sleep_fn,
            log=log,
        )
        verify_py = (
            "import hashlib\n"
            f"dst = {remote_path!r}\n"
            f"exp = {full_sha!r}\n"
            "h = hashlib.sha256()\n"
            "with open(dst, 'rb') as f:\n"
            "    for blk in iter(lambda: f.read(1 << 20), b''):\n"
            "        h.update(blk)\n"
            "got = h.hexdigest()\n"
            "assert got == exp, f'Remote SHA mismatch for {dst}: {got} != {exp}'\n"
            "print('UPLOAD_SHA_OK', got[:12], flush=True)\n"
        )
        res = exec_runner(
            session,
            verify_py,
            config,
            remote_timeout=reasm_remote_t,
            local_timeout=reasm_local_t,
            retries=retries,
            backoff_s=float(reassembly_backoff_s),
        )
        expected_marker = f"UPLOAD_SHA_OK {full_sha[:12]}"
        if not any(ln.strip() == expected_marker for ln in (res.stdout or "").splitlines()):
            raise RuntimeError(
                f"Remote upload SHA-256 verification failed for {remote_path}: "
                f"missing {expected_marker!r} in exec output\n"
                f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )
        return full_sha

    tmp_dir = Path(tempfile.mkdtemp(prefix="colab_up_"))
    try:
        parts, full_sha = split_file_chunks(local_path, tmp_dir, chunk_bytes=eff_chunk_bytes)
        n_workers = max(1, min(int(workers), len(parts)))
        log(f"  Chunked upload {local_path.name} ({sz / (1024 * 1024):.1f} MB -> {len(parts)} parts, {n_workers} workers)...")
        remote_parts = [f"{remote_path}.part{i:04d}" for i in range(len(parts))]

        def _upload_one(idx: int) -> None:
            w_cfg = tmp_dir / f"sessions_up_w{idx}.json"
            shutil.copy2(config, w_cfg)
            try:
                _run_cmd_retry(
                    build_upload_cmd(session, parts[idx], remote_parts[idx], w_cfg),
                    timeout=300,
                    retries=retries,
                    run_cmd=run_cmd,
                    sleep_fn=sleep_fn,
                    log=log,
                )
            finally:
                w_cfg.unlink(missing_ok=True)

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_upload_one, i) for i in range(len(parts))]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

        reasm_py = (
            "import hashlib, os\n"
            f"parts = {remote_parts!r}\n"
            f"dst = {remote_path!r}\n"
            f"exp = {full_sha!r}\n"
            "os.makedirs(os.path.dirname(dst) or '/content', exist_ok=True)\n"
            "tmp = dst + '.tmp'\n"
            "already_ok = False\n"
            "if os.path.isfile(dst):\n"
            "    h_dst = hashlib.sha256()\n"
            "    with open(dst, 'rb') as f_dst:\n"
            "        for blk in iter(lambda: f_dst.read(1 << 20), b''):\n"
            "            h_dst.update(blk)\n"
            "    if h_dst.hexdigest() == exp:\n"
            "        already_ok = True\n"
            "if already_ok:\n"
            "    if os.path.exists(tmp):\n"
            "        os.remove(tmp)\n"
            "    for p in parts:\n"
            "        if os.path.exists(p): os.remove(p)\n"
            "    print('UPLOAD_REASM_OK', exp[:12], flush=True)\n"
            "else:\n"
            "    if os.path.exists(tmp):\n"
            "        os.remove(tmp)\n"
            "    h = hashlib.sha256()\n"
            "    written_b = 0\n"
            "    next_prog = 256 << 20\n"
            "    try:\n"
            "        with open(tmp, 'wb') as fout:\n"
            "            for p in parts:\n"
            "                with open(p, 'rb') as fin:\n"
            "                    for blk in iter(lambda: fin.read(1 << 20), b''):\n"
            "                        h.update(blk)\n"
            "                        fout.write(blk)\n"
            "                        written_b += len(blk)\n"
            "                        if written_b >= next_prog:\n"
            "                            print('UPLOAD_REASM_PROGRESS', written_b, flush=True)\n"
            "                            next_prog += 256 << 20\n"
            "            fout.flush()\n"
            "            os.fsync(fout.fileno())\n"
            "        got = h.hexdigest()\n"
            "        if got != exp:\n"
            "            raise RuntimeError(f'Remote SHA mismatch for {dst}: {got} != {exp}')\n"
            "        os.replace(tmp, dst)\n"
            "    except BaseException:\n"
            "        if os.path.exists(tmp):\n"
            "            os.remove(tmp)\n"
            "        raise\n"
            "    for p in parts:\n"
            "        if os.path.exists(p): os.remove(p)\n"
            "    print('UPLOAD_REASM_OK', got[:12], flush=True)\n"
        )
        res = exec_runner(
            session,
            reasm_py,
            config,
            remote_timeout=reasm_remote_t,
            local_timeout=reasm_local_t,
            retries=retries,
            backoff_s=float(reassembly_backoff_s),
        )
        expected_marker = f"UPLOAD_REASM_OK {full_sha[:12]}"
        if not any(ln.strip() == expected_marker for ln in (res.stdout or "").splitlines()):
            raise RuntimeError(
                f"Remote chunk reassembly failed for {remote_path}: "
                f"missing {expected_marker!r} in exec output\n"
                f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )
        if res.stdout.strip():
            log(f"  {res.stdout.strip()}")
        return full_sha
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def download_file_chunked(
    session: str,
    remote_path: str,
    local_path: Path,
    config: Path,
    *,
    chunk_mb: int = DEFAULT_CHUNK_MB,
    chunk_bytes: int | None = None,
    retries: int = 3,
    workers: int = DEFAULT_TRANSFER_WORKERS,
    prep_remote_timeout: int = DEFAULT_DL_PREP_REMOTE_TIMEOUT,
    prep_local_timeout: int = DEFAULT_DL_PREP_LOCAL_TIMEOUT,
    prep_backoff_s: float = DEFAULT_DL_PREP_BACKOFF_S,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    exec_fn: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    log: Callable[[str], None] = _default_log,
) -> str:
    """Download `remote_path` to `local_path` via parallel <= `chunk_mb` MB chunks + local SHA-256 verification."""
    local_path = Path(local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    eff_chunk_bytes = int(chunk_bytes) if chunk_bytes is not None else int(chunk_mb) * 1024 * 1024
    if eff_chunk_bytes <= 0:
        raise ValueError(f"chunk size must be positive, got {eff_chunk_bytes}")
    if isinstance(prep_remote_timeout, bool) or not isinstance(prep_remote_timeout, int) or prep_remote_timeout < 1:
        raise ValueError(f"prep_remote_timeout must be a positive integer, got {prep_remote_timeout!r}")
    if isinstance(prep_local_timeout, bool) or not isinstance(prep_local_timeout, int) or prep_local_timeout < prep_remote_timeout:
        raise ValueError(
            f"prep_local_timeout ({prep_local_timeout!r}) must be an integer >= prep_remote_timeout ({prep_remote_timeout})"
        )
    if isinstance(prep_backoff_s, bool) or not math.isfinite(float(prep_backoff_s)) or float(prep_backoff_s) < 0.0:
        raise ValueError(f"prep_backoff_s must be a non-negative finite number, got {prep_backoff_s!r}")
    exec_runner = exec_fn if exec_fn is not None else (
        lambda s, code, cfg, **kw: exec_python(s, code, cfg, run_cmd=run_cmd, sleep_fn=sleep_fn, log=log, **kw)
    )

    prep_py = (
        "import glob, hashlib, json, os\n"
        f"src = {remote_path!r}\n"
        f"cbytes = {eff_chunk_bytes!r}\n"
        "for stale in glob.glob(glob.escape(src) + '.dlpart*'):\n"
        "    if os.path.isfile(stale):\n"
        "        os.remove(stale)\n"
        "sz = os.path.getsize(src)\n"
        "h = hashlib.sha256()\n"
        "parts = []\n"
        "written_total = 0\n"
        "next_prog = 256 << 20\n"
        "if sz <= cbytes:\n"
        "    with open(src, 'rb') as f:\n"
        "        for blk in iter(lambda: f.read(1 << 20), b''):\n"
        "            h.update(blk)\n"
        "else:\n"
        "    idx = 0\n"
        "    try:\n"
        "        with open(src, 'rb') as fin:\n"
        "            while True:\n"
        "                rem = cbytes\n"
        "                p = f'{src}.dlpart{idx:04d}'\n"
        "                p_tmp = p + '.tmp'\n"
        "                if os.path.exists(p_tmp):\n"
        "                    os.remove(p_tmp)\n"
        "                written = 0\n"
        "                try:\n"
        "                    with open(p_tmp, 'wb') as fout:\n"
        "                        while rem > 0:\n"
        "                            buf = fin.read(min(1 << 20, rem))\n"
        "                            if not buf:\n"
        "                                break\n"
        "                            h.update(buf)\n"
        "                            fout.write(buf)\n"
        "                            written += len(buf)\n"
        "                            written_total += len(buf)\n"
        "                            rem -= len(buf)\n"
        "                            if written_total >= next_prog:\n"
        "                                print('DL_PREP_PROGRESS', written_total, flush=True)\n"
        "                                next_prog += 256 << 20\n"
        "                    if written == 0:\n"
        "                        os.remove(p_tmp)\n"
        "                        break\n"
        "                    os.replace(p_tmp, p)\n"
        "                except BaseException:\n"
        "                    if os.path.exists(p_tmp):\n"
        "                        os.remove(p_tmp)\n"
        "                    raise\n"
        "                parts.append(p)\n"
        "                idx += 1\n"
        "    except BaseException:\n"
        "        for p in parts:\n"
        "            if os.path.exists(p):\n"
        "                os.remove(p)\n"
        "        raise\n"
        "print('DL_META:' + json.dumps({'size': sz, 'sha256': h.hexdigest(), 'parts': parts}), flush=True)\n"
    )
    res_meta = exec_runner(
        session,
        prep_py,
        config,
        remote_timeout=int(prep_remote_timeout),
        local_timeout=int(prep_local_timeout),
        retries=retries,
        backoff_s=float(prep_backoff_s),
    )
    meta = None
    for line in res_meta.stdout.splitlines():
        if line.startswith("DL_META:"):
            meta = json.loads(line[len("DL_META:") :])
    if meta is None:
        raise RuntimeError(f"Failed to read remote metadata for {remote_path}")
    exp_sha = str(meta["sha256"])
    remote_parts = list(meta["parts"])

    if not remote_parts:
        tmp = local_path.with_name(f".{local_path.name}.tmp")
        try:
            _run_cmd_retry(
                build_download_cmd(session, remote_path, tmp, config),
                timeout=300,
                retries=retries,
                run_cmd=run_cmd,
                sleep_fn=sleep_fn,
                log=log,
            )
            got = sha256_file(tmp)
            if got != exp_sha:
                raise RuntimeError(f"Download SHA-256 mismatch for {local_path.name}: {got} != {exp_sha}")
            os.chmod(tmp, 0o644)
            os.replace(tmp, local_path)
            return got
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    tmp_dir = Path(tempfile.mkdtemp(prefix="colab_dl_"))
    try:
        n_workers = max(1, min(int(workers), len(remote_parts)))
        log(f"  Chunked download {local_path.name} ({meta['size'] / (1024 * 1024):.1f} MB -> {len(remote_parts)} parts, {n_workers} workers)...")
        local_parts = [tmp_dir / f"{local_path.name}.dlpart{i:04d}" for i in range(len(remote_parts))]

        def _download_one(idx: int) -> None:
            w_cfg = tmp_dir / f"sessions_dl_w{idx}.json"
            shutil.copy2(config, w_cfg)
            try:
                _run_cmd_retry(
                    build_download_cmd(session, remote_parts[idx], local_parts[idx], w_cfg),
                    timeout=300,
                    retries=retries,
                    run_cmd=run_cmd,
                    sleep_fn=sleep_fn,
                    log=log,
                )
            finally:
                w_cfg.unlink(missing_ok=True)

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_download_one, i) for i in range(len(remote_parts))]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

        got = reassemble_chunks(local_parts, local_path, exp_sha)
        log(f"  DOWNLOAD_REASM_OK {local_path.name} {got[:12]}")
        return got
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        exec_runner(
            session,
            f"import os\nfor p in {remote_parts!r}:\n    if os.path.exists(p): os.remove(p)\n",
            config,
            remote_timeout=DEFAULT_METADATA_REMOTE_TIMEOUT,
            local_timeout=DEFAULT_METADATA_LOCAL_TIMEOUT,
            retries=1,
            check=False,
        )


# --------------------------------------------------------------------------------------------- static pack remote pull


def pull_static_pack_remote(
    session: str,
    remote_dir: str,
    config: Path,
    *,
    expected_sha256: Mapping[str, str] | None = None,
    kaggle_dataset: str | None = None,
    gdrive_id: str | None = None,
    gdrive_mounted_path: str | None = None,
    local_pack_dir: Path | str | None = None,
    fallback_to_upload: bool = True,
    remote_timeout: int = 600,
    local_timeout: int = 660,
    chunk_mb: int = DEFAULT_CHUNK_MB,
    workers: int = DEFAULT_TRANSFER_WORKERS,
    retries: int = 3,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    exec_fn: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    log: Callable[[str], None] = _default_log,
) -> dict[str, Any]:
    """Pull an immutable static pack onto Colab from Kaggle or Google Drive with SHA-256 verification.

    Checks whether all expected files are already present on the VM with matching SHA-256; if not,
    attempts fast datacenter pull from `kaggle_dataset` (via `kagglehub` / `kaggle datasets download`),
    `gdrive_mounted_path`, or `gdrive_id` (via `gdown`). Verifies every file in `expected_sha256`.
    If remote pull is unconfigured or fails and `fallback_to_upload=True` with `local_pack_dir`,
    falls back cleanly to `upload_file_chunked()` for missing/mismatched files.
    """
    exp_map = {str(k): str(v).lower() for k, v in (expected_sha256 or {}).items()}
    exec_runner = exec_fn if exec_fn is not None else (
        lambda s, code, cfg, **kw: exec_python(s, code, cfg, run_cmd=run_cmd, sleep_fn=sleep_fn, log=log, **kw)
    )

    remote_source: str | None = None
    if kaggle_dataset:
        remote_source = f"kaggle:{kaggle_dataset}"
    elif gdrive_mounted_path:
        remote_source = f"gdrive_mount:{gdrive_mounted_path}"
    elif gdrive_id:
        remote_source = f"gdrive_id:{gdrive_id}"

    if remote_source is not None and not exp_map:
        raise ValueError(
            f"expected_sha256 must be non-empty when pulling static pack from remote source ({remote_source})"
        )

    fallback_reason: str | None = None
    if remote_source is not None:
        pull_py = (
            "import hashlib, json, os, pathlib, shutil, subprocess, tarfile, zipfile\n"
            f"remote_dir = pathlib.Path({str(remote_dir)!r})\n"
            f"expected = {exp_map!r}\n"
            f"kaggle_dataset = {kaggle_dataset!r}\n"
            f"gdrive_id = {gdrive_id!r}\n"
            f"gdrive_mount = {gdrive_mounted_path!r}\n"
            "remote_dir.mkdir(parents=True, exist_ok=True)\n"
            "def _sha256(p):\n"
            "    h = hashlib.sha256()\n"
            "    with open(p, 'rb') as f:\n"
            "        for blk in iter(lambda: f.read(1 << 20), b''):\n"
            "            h.update(blk)\n"
            "    return h.hexdigest().lower()\n"
            "def _verify_all():\n"
            "    if not expected:\n"
            "        return False, []\n"
            "    missing = []\n"
            "    for rel, exp in expected.items():\n"
            "        fp = remote_dir / rel\n"
            "        if not fp.is_file() or _sha256(fp) != exp:\n"
            "            missing.append(rel)\n"
            "    return len(missing) == 0, missing\n"
            "ok, missing = _verify_all()\n"
            "if ok:\n"
            "    print('STATIC_PACK_PULL_OK:' + json.dumps({'source': 'remote_cache', 'verified': sorted(expected)}), flush=True)\n"
            "else:\n"
            "    pulled_src = None\n"
            "    if kaggle_dataset:\n"
            "        try:\n"
            "            import kagglehub\n"
            "            dl_dir = pathlib.Path(kagglehub.dataset_download(kaggle_dataset))\n"
            "            for src_f in dl_dir.rglob('*'):\n"
            "                if src_f.is_file():\n"
            "                    dst_f = remote_dir / src_f.name\n"
            "                    if not dst_f.exists():\n"
            "                        shutil.copy2(src_f, dst_f)\n"
            "            pulled_src = 'kagglehub'\n"
            "        except Exception:\n"
            "            r = subprocess.run(['kaggle', 'datasets', 'download', '-d', kaggle_dataset, '-p', str(remote_dir), '--unzip'], capture_output=True, text=True)\n"
            "            if r.returncode != 0:\n"
            "                raise RuntimeError(f'kaggle download failed: {r.stderr[-300:]}')\n"
            "            pulled_src = 'kaggle_cli'\n"
            "    elif gdrive_mount:\n"
            "        src_root = pathlib.Path(gdrive_mount)\n"
            "        if not src_root.exists():\n"
            "            raise FileNotFoundError(f'Google Drive mount path missing: {src_root}')\n"
            "        if src_root.is_dir():\n"
            "            for src_f in src_root.rglob('*'):\n"
            "                if src_f.is_file():\n"
            "                    rel = src_f.relative_to(src_root)\n"
            "                    dst_f = remote_dir / rel\n"
            "                    dst_f.parent.mkdir(parents=True, exist_ok=True)\n"
            "                    shutil.copy2(src_f, dst_f)\n"
            "        else:\n"
            "            shutil.copy2(src_root, remote_dir / src_root.name)\n"
            "        pulled_src = 'gdrive_mount'\n"
            "    elif gdrive_id:\n"
            "        arc = remote_dir / 'pack_download.bin'\n"
            "        r = subprocess.run(['gdown', '--id', gdrive_id, '-O', str(arc)], capture_output=True, text=True)\n"
            "        if r.returncode != 0:\n"
            "            raise RuntimeError(f'gdown failed: {r.stderr[-300:]}')\n"
            "        if tarfile.is_tarfile(arc):\n"
            "            with tarfile.open(arc, 'r:*') as tf:\n"
            "                tf.extractall(remote_dir)\n"
            "            arc.unlink(missing_ok=True)\n"
            "        elif zipfile.is_zipfile(arc):\n"
            "            with zipfile.ZipFile(arc, 'r') as zf:\n"
            "                zf.extractall(remote_dir)\n"
            "            arc.unlink(missing_ok=True)\n"
            "        pulled_src = 'gdown'\n"
            "    if expected:\n"
            "        ok2, missing2 = _verify_all()\n"
            "        if not ok2:\n"
            "            raise RuntimeError(f'SHA-256 verification failed after remote pull; missing/mismatched: {missing2}')\n"
            "    print('STATIC_PACK_PULL_OK:' + json.dumps({'source': pulled_src, 'verified': sorted(expected)}), flush=True)\n"
        )
        try:
            res = exec_runner(
                session,
                pull_py,
                config,
                remote_timeout=int(remote_timeout),
                local_timeout=int(local_timeout),
                retries=min(2, max(1, int(retries))),
                backoff_s=DEFAULT_METADATA_BACKOFF_S,
                check=False,
            )
            payload = None
            for ln in (res.stdout or "").splitlines():
                if ln.startswith("STATIC_PACK_PULL_OK:"):
                    payload = json.loads(ln[len("STATIC_PACK_PULL_OK:") :])
            if payload is not None:
                log(f"  Static pack pulled remotely ({payload.get('source')}): {len(payload.get('verified', []))} file(s) verified")
                return {
                    "source": str(payload.get("source") or remote_source),
                    "remote_dir": str(remote_dir),
                    "verified_files": list(payload.get("verified", [])),
                    "fallback_used": False,
                    "fallback_reason": None,
                }
            fallback_reason = (
                f"remote pull ({remote_source}) missing STATIC_PACK_PULL_OK marker "
                f"(rc={res.returncode}): {(res.stderr or res.stdout).strip()[-240:]}"
            )
        except Exception as exc:  # noqa: BLE001
            fallback_reason = f"remote pull ({remote_source}) raised: {exc}"
        log(f"  Warning: {fallback_reason}")
    else:
        fallback_reason = "no remote static-pack source configured"

    if not fallback_to_upload or local_pack_dir is None:
        raise RuntimeError(
            f"Static pack remote pull failed for {remote_dir} ({fallback_reason}) "
            "and chunk-upload fallback is disabled or local_pack_dir is None."
        )

    local_root = Path(local_pack_dir)
    if not local_root.is_dir():
        raise FileNotFoundError(f"Static pack fallback local_pack_dir not found: {local_root}")

    if exp_map:
        rel_files = sorted(exp_map.keys())
    else:
        rel_files = sorted(str(p.relative_to(local_root)) for p in local_root.rglob("*") if p.is_file())
    if not rel_files:
        raise RuntimeError(f"No files found to upload in local_pack_dir: {local_root}")

    uploaded: list[str] = []
    for rel in rel_files:
        lp = local_root / rel
        if not lp.is_file():
            raise FileNotFoundError(f"Static pack fallback file missing: {lp}")
        got_sha = upload_file_chunked(
            session,
            lp,
            f"{str(remote_dir).rstrip('/')}/{rel}",
            config,
            chunk_mb=chunk_mb,
            retries=retries,
            workers=workers,
            run_cmd=run_cmd,
            exec_fn=exec_fn,
            sleep_fn=sleep_fn,
            log=log,
        )
        if rel in exp_map and got_sha.lower() != exp_map[rel]:
            raise RuntimeError(
                f"Local static pack SHA-256 mismatch for {rel}: got {got_sha}, expected {exp_map[rel]}"
            )
        uploaded.append(rel)

    return {
        "source": "chunk_upload_fallback",
        "remote_dir": str(remote_dir),
        "verified_files": uploaded,
        "fallback_used": True,
        "fallback_reason": fallback_reason,
    }


# --------------------------------------------------------------------------------------------- code tarball builder


def build_code_tarball(
    bundle_path: Path,
    *,
    root: Path = ROOT,
    include_files: Sequence[str] = BUNDLE_INCLUDE_FILES,
    include_dirs: Sequence[str] = BUNDLE_INCLUDE_DIRS,
    skip_dirs: frozenset[str] = BUNDLE_SKIP_DIRS,
    skip_suffixes: frozenset[str] = BUNDLE_SKIP_SUFFIXES,
) -> Path:
    """Create a self-contained tar.gz containing ONLY production `clean/` + `pipeline/` runtime modules.

    Excludes `pipeline/results/`, `pipeline/tests/`, `pipeline/docs/`, `build/`, `data/`, `.venv/`,
    `__pycache__/`, and `legacy-pipeline/`.
    """
    bundle_path = Path(bundle_path)
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    root = Path(root).resolve()
    tmp = bundle_path.with_name(f".{bundle_path.name}.tmp")
    added: set[str] = set()
    try:
        with tarfile.open(tmp, "w:gz") as tf:
            for rel in include_files:
                src = root / rel
                if not src.is_file():
                    raise FileNotFoundError(f"Missing required code file for Colab bundle: {src}")
                if rel not in added:
                    tf.add(src, arcname=rel)
                    added.add(rel)
            for rel_dir in include_dirs:
                src_d = root / rel_dir
                if not src_d.is_dir():
                    raise FileNotFoundError(f"Missing required code directory for Colab bundle: {src_d}")
                for p in sorted(src_d.rglob("*")):
                    if not p.is_file():
                        continue
                    rel_p = p.relative_to(root)
                    if any(part in skip_dirs for part in rel_p.parts):
                        continue
                    if p.suffix in skip_suffixes:
                        continue
                    arc = str(rel_p)
                    if arc not in added:
                        tf.add(p, arcname=arc)
                        added.add(arc)
        os.chmod(tmp, 0o644)
        os.replace(tmp, bundle_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return bundle_path


# --------------------------------------------------------------------------------------------- detached job & watchdog


def _parse_poll_output(stdout: str) -> dict[str, Any]:
    """Parse structured `POLL_STATUS:` / `POLL_LINES:` / `POLL_ALIVE:` / `POLL_TAIL:` markers from remote poll."""
    status = "RUNNING"
    n_lines: int | None = None
    pid_alive = False
    tail: list[str] = []
    for raw_ln in (stdout or "").splitlines():
        ln = raw_ln.rstrip("\r")
        if ln.startswith("POLL_STATUS:"):
            val = ln[len("POLL_STATUS:") :].strip()
            if val:
                status = val
        elif ln.startswith("POLL_LINES:"):
            try:
                n_lines = int(ln[len("POLL_LINES:") :].strip())
            except ValueError:
                pass
        elif ln.startswith("POLL_ALIVE:"):
            pid_alive = ln[len("POLL_ALIVE:") :].strip() in ("1", "true", "True")
        elif ln.startswith("POLL_TAIL:"):
            tail.append(ln[len("POLL_TAIL:") :])
    return {
        "status": status,
        "n_lines": n_lines,
        "pid_alive": pid_alive,
        "tail": tail,
    }


def _parse_gpu_util_pct(smi_stdout: str) -> float | None:
    """Parse max GPU utilization percent from `nvidia-smi --query-gpu=utilization.gpu,... --format=csv,noheader`."""
    vals: list[float] = []
    for raw_ln in (smi_stdout or "").splitlines():
        m = re.match(r"\s*([0-9]+(?:\.[0-9]+)?)\s*%", raw_ln)
        if m:
            vals.append(float(m.group(1)))
    return max(vals) if vals else None


def launch_detached_job(
    session: str,
    remote_cmd: str,
    config: Path,
    *,
    job_prefix: str = "/content/job/run",
    exec_fn: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    log: Callable[[str], None] = _default_log,
) -> str:
    """Launch `remote_cmd` detached on Colab with atomic `<prefix>.rc.tmp && mv <prefix>.rc.tmp <prefix>.rc`."""
    exec_runner = exec_fn if exec_fn is not None else (
        lambda s, code, cfg, **kw: exec_python(s, code, cfg, run_cmd=run_cmd, sleep_fn=sleep_fn, log=log, **kw)
    )
    log_p = f"{job_prefix}.log"
    rc_p = f"{job_prefix}.rc"
    rc_tmp_p = f"{job_prefix}.rc.tmp"
    pid_p = f"{job_prefix}.pid"
    token_p = f"{job_prefix}.launch_token"
    launch_token = f"{int(time.time() * 1000)}_{os.getpid()}_{os.urandom(4).hex()}"
    remote_bash_cmd = (
        f"{remote_cmd} > {log_p} 2>&1; "
        f"rc=$?; printf '%s\\n' \"$rc\" > {rc_tmp_p} && "
        f"mv {rc_tmp_p} {rc_p}"
    )
    launch_py = (
        "import os, subprocess\n"
        f"token_p = {token_p!r}\n"
        f"pid_p = {pid_p!r}\n"
        f"launch_token = {launch_token!r}\n"
        "already_launched = False\n"
        "if os.path.isfile(token_p) and os.path.isfile(pid_p):\n"
        "    if open(token_p).read().strip() == launch_token:\n"
        "        existing_pid = open(pid_p).read().strip()\n"
        "        if existing_pid.isdigit():\n"
        "            print('LAUNCHED_PID', existing_pid, flush=True)\n"
        "            already_launched = True\n"
        "if not already_launched:\n"
        f"    for p in ({rc_p!r}, {rc_tmp_p!r}, {pid_p!r}, {log_p!r}, {token_p!r}):\n"
        "        if os.path.exists(p): os.remove(p)\n"
        "    os.makedirs(os.path.dirname(" + repr(log_p) + ") or '/content', exist_ok=True)\n"
        f"    cmd = {remote_bash_cmd!r}\n"
        "    p = subprocess.Popen(['bash', '-lc', cmd], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)\n"
        "    with open(pid_p + '.tmp', 'w') as fh:\n"
        "        fh.write(str(p.pid))\n"
        "    os.replace(pid_p + '.tmp', pid_p)\n"
        "    with open(token_p + '.tmp', 'w') as fh:\n"
        "        fh.write(launch_token)\n"
        "    os.replace(token_p + '.tmp', token_p)\n"
        "    print('LAUNCHED_PID', p.pid, flush=True)\n"
    )
    res = exec_runner(
        session,
        launch_py,
        config,
        remote_timeout=DEFAULT_METADATA_REMOTE_TIMEOUT,
        local_timeout=DEFAULT_METADATA_LOCAL_TIMEOUT,
        backoff_s=DEFAULT_METADATA_BACKOFF_S,
    )
    launched_pid: int | None = None
    for ln in (res.stdout or "").splitlines():
        m = re.match(r"^\s*LAUNCHED_PID\s+(\d+)\s*$", ln)
        if m:
            launched_pid = int(m.group(1))
    if launched_pid is None or launched_pid <= 0:
        raise RuntimeError(
            f"Remote detached job launch failed for {job_prefix}: "
            f"missing 'LAUNCHED_PID <pid>' marker in exec output\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res.stdout.strip()


def sync_remote_checkpoints(
    session: str,
    config: Path,
    checkpoint_sync_paths: Sequence[tuple[str, str | Path]],
    *,
    last_state: dict[str, tuple[int, float]] | None = None,
    checkpoint_sync_fn: Callable[[str, Path], Any] | None = None,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    exec_fn: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    log: Callable[[str], None] = _default_log,
) -> dict[str, Any]:
    """Mid-run checkpoint sync helper: downloads updated remote checkpoints without stopping the VM."""
    pairs = [(str(rp), Path(lp)) for rp, lp in checkpoint_sync_paths]
    synced: list[str] = []
    skipped: list[str] = []
    errors: list[str] = []
    if not pairs:
        return {"synced": synced, "skipped": skipped, "errors": errors}

    if checkpoint_sync_fn is not None:
        for rp, lp in pairs:
            try:
                lp.parent.mkdir(parents=True, exist_ok=True)
                checkpoint_sync_fn(rp, lp)
                synced.append(rp)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{rp}: {exc}")
                log(f"  [ckpt-sync] warning syncing {rp}: {exc}")
        return {"synced": synced, "skipped": skipped, "errors": errors}

    exec_runner = exec_fn if exec_fn is not None else (
        lambda s, code, cfg, **kw: exec_python(s, code, cfg, run_cmd=run_cmd, sleep_fn=sleep_fn, log=log, **kw)
    )
    remote_list = [rp for rp, _ in pairs]
    stat_py = (
        "import json, os\n"
        f"paths = {remote_list!r}\n"
        "out = {}\n"
        "for p in paths:\n"
        "    if os.path.isfile(p):\n"
        "        st = os.stat(p)\n"
        "        out[p] = [int(st.st_size), round(float(st.st_mtime), 2)]\n"
        "print('CKPT_STAT:' + json.dumps(out), flush=True)\n"
    )
    stat_map: dict[str, list[Any]] = {}
    try:
        res = exec_runner(
            session,
            stat_py,
            config,
            remote_timeout=DEFAULT_METADATA_REMOTE_TIMEOUT,
            local_timeout=DEFAULT_METADATA_LOCAL_TIMEOUT,
            retries=1,
            backoff_s=DEFAULT_METADATA_BACKOFF_S,
            check=False,
        )
        for ln in (res.stdout or "").splitlines():
            if ln.startswith("CKPT_STAT:"):
                stat_map = json.loads(ln[len("CKPT_STAT:") :])
    except Exception as exc:  # noqa: BLE001
        errors.append(f"stat: {exc}")
        log(f"  [ckpt-sync] warning checking remote checkpoints: {exc}")
        return {"synced": synced, "skipped": skipped, "errors": errors}

    for rp, lp in pairs:
        if rp not in stat_map:
            skipped.append(rp)
            continue
        cur_sig = (int(stat_map[rp][0]), float(stat_map[rp][1]))
        if last_state is not None and last_state.get(rp) == cur_sig:
            skipped.append(rp)
            continue
        try:
            download_file_chunked(
                session,
                rp,
                lp,
                config,
                run_cmd=run_cmd,
                exec_fn=exec_fn,
                sleep_fn=sleep_fn,
                log=log,
            )
            if last_state is not None:
                last_state[rp] = cur_sig
            synced.append(rp)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{rp}: {exc}")
            log(f"  [ckpt-sync] warning downloading {rp}: {exc}")
    if synced:
        log(f"  [ckpt-sync] synced {len(synced)} checkpoint file(s): {synced}")
    return {"synced": synced, "skipped": skipped, "errors": errors}


def poll_remote_job(
    session: str,
    config: Path,
    *,
    job_prefix: str = "/content/job/run",
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    stall_timeout_seconds: int = DEFAULT_STALL_TIMEOUT_SECONDS,
    poll_interval_seconds: int = DEFAULT_POLL_INTERVAL_SECONDS,
    heartbeat_idle_seconds: int | None = None,
    deadline_grace_seconds: int = 180,
    allow_long_timeout: bool = False,
    max_cu_budget: float | None = None,
    sync_checkpoints_during_poll: bool = False,
    checkpoint_sync_paths: Sequence[tuple[str, str | Path]] | None = None,
    checkpoint_sync_interval_seconds: int = DEFAULT_CHECKPOINT_SYNC_INTERVAL_SECONDS,
    checkpoint_sync_fn: Callable[[str, Path], Any] | None = None,
    exec_fn: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    monotonic_fn: Callable[[], float] | None = None,
    log: Callable[[str], None] = _default_log,
) -> dict[str, Any]:
    """Poll a detached remote job until completion, failure, stall, or hard wall-clock deadline.

    Default upper cap is `MAX_TIMEOUT_SECONDS` (`3300s`). Setting `allow_long_timeout=True` permits
    up to `MAX_LONG_TIMEOUT_SECONDS` (`14400s`), with timeouts `> 3600s` requiring explicit
    `max_cu_budget > 0` and `stall_timeout_seconds >= 60`.
    """
    stall_s = validate_stall_timeout_seconds(
        int(stall_timeout_seconds),
        allow_long_timeout=allow_long_timeout,
    )
    t_sec = validate_timeout_seconds(
        int(timeout_seconds),
        allow_long_timeout=allow_long_timeout,
        max_cu_budget=max_cu_budget,
        stall_timeout_seconds=stall_s,
    )
    if sync_checkpoints_during_poll:
        if (
            isinstance(checkpoint_sync_interval_seconds, bool)
            or not isinstance(checkpoint_sync_interval_seconds, int)
            or checkpoint_sync_interval_seconds < 60
        ):
            raise ValueError(
                f"checkpoint_sync_interval_seconds must be an integer >= 60, got {checkpoint_sync_interval_seconds!r}"
            )
    sleeper = sleep_fn if sleep_fn is not None else time.sleep
    clock = monotonic_fn if monotonic_fn is not None else time.monotonic
    exec_runner = exec_fn if exec_fn is not None else (
        lambda s, code, cfg, **kw: exec_python(s, code, cfg, run_cmd=run_cmd, sleep_fn=sleeper, log=log, **kw)
    )

    rc_p = f"{job_prefix}.rc"
    log_p = f"{job_prefix}.log"
    pid_p = f"{job_prefix}.pid"

    poll_py = (
        "import os\n"
        f"rc_p = {rc_p!r}\n"
        f"log_p = {log_p!r}\n"
        f"pid_p = {pid_p!r}\n"
        "status = 'RUNNING'\n"
        "if os.path.isfile(rc_p):\n"
        "    raw_rc = open(rc_p).read().strip()\n"
        "    if raw_rc:\n"
        "        status = 'DONE:' + raw_rc\n"
        "alive = False\n"
        "if os.path.isfile(pid_p):\n"
        "    try:\n"
        "        pid = int(open(pid_p).read().strip())\n"
        "        os.kill(pid, 0)\n"
        "        alive = True\n"
        "    except Exception:\n"
        "        alive = False\n"
        "lines = open(log_p, errors='replace').read().splitlines() if os.path.isfile(log_p) else []\n"
        "print('POLL_STATUS:' + status)\n"
        "print('POLL_LINES:' + str(len(lines)))\n"
        "print('POLL_ALIVE:' + ('1' if alive else '0'))\n"
        "for ln in lines[-5:]:\n"
        "    print('POLL_TAIL:' + ln)\n"
    )
    smi_py = (
        "import subprocess\n"
        "r = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader'], capture_output=True, text=True)\n"
        "print(r.stdout.strip())\n"
    )
    tail_py = (
        "import os\n"
        f"log_p = {log_p!r}\n"
        "lines = open(log_p, errors='replace').read().splitlines() if os.path.isfile(log_p) else []\n"
        "print('\\n'.join(lines[-80:]))\n"
    )

    t_start = clock()
    last_lines = 0
    last_activity = t_start
    last_log_activity = t_start
    last_ckpt_sync = t_start
    ckpt_last_state: dict[str, tuple[int, float]] = {}
    checkpoint_syncs: list[dict[str, Any]] = []
    eff_hb_idle = (
        int(heartbeat_idle_seconds)
        if heartbeat_idle_seconds is not None
        else min(DEFAULT_HEARTBEAT_IDLE_SECONDS, max(1, stall_s // 2))
    )
    timeout_cap = MAX_LONG_TIMEOUT_SECONDS if allow_long_timeout else MAX_TIMEOUT_SECONDS
    hard_deadline = t_start + min(timeout_cap, t_sec) + max(0, int(deadline_grace_seconds))
    polls = 0
    while True:
        sleeper(poll_interval_seconds)
        polls += 1
        st = exec_runner(
            session,
            poll_py,
            config,
            remote_timeout=DEFAULT_METADATA_REMOTE_TIMEOUT,
            local_timeout=DEFAULT_METADATA_LOCAL_TIMEOUT,
            retries=2,
            backoff_s=DEFAULT_METADATA_BACKOFF_S,
            check=False,
        )
        poll = _parse_poll_output(st.stdout)
        status_line = poll["status"]
        cur_lines = poll["n_lines"] if poll["n_lines"] is not None else last_lines
        pid_alive = bool(poll["pid_alive"])
        now = clock()
        if cur_lines > last_lines:
            last_lines = cur_lines
            last_activity = now
            last_log_activity = now
            for ln in poll["tail"]:
                log(f"[remote] {ln}")
        elif now - last_log_activity >= eff_hb_idle:
            smi = exec_runner(
                session,
                smi_py,
                config,
                remote_timeout=DEFAULT_METADATA_REMOTE_TIMEOUT,
                local_timeout=DEFAULT_METADATA_LOCAL_TIMEOUT,
                retries=2,
                backoff_s=DEFAULT_METADATA_BACKOFF_S,
                check=False,
            ).stdout.strip()
            gpu_util = _parse_gpu_util_pct(smi)
            active_gpu = bool(pid_alive and gpu_util is not None and gpu_util > 0.0)
            if active_gpu:
                last_activity = now
            log(
                f"[heartbeat] log_idle={int(now - last_log_activity)}s stall_idle={int(now - last_activity)}s "
                f"pid_alive={pid_alive} gpu_util={gpu_util}% gpu=({smi})"
            )
        if status_line.startswith("DONE:"):
            rc_str = status_line.split(":", 1)[1].strip()
            try:
                rc = int(rc_str)
            except ValueError as exc:
                raise RuntimeError(f"Remote job wrote invalid return code {rc_str!r}") from exc
            if rc != 0:
                tail = exec_runner(
                    session,
                    tail_py,
                    config,
                    remote_timeout=DEFAULT_METADATA_REMOTE_TIMEOUT,
                    local_timeout=DEFAULT_METADATA_LOCAL_TIMEOUT,
                    retries=2,
                    backoff_s=DEFAULT_METADATA_BACKOFF_S,
                    check=False,
                ).stdout
                raise RuntimeError(f"Remote job failed with rc={rc}:\n{tail}")
            return {
                "rc": rc,
                "polls": polls,
                "elapsed_s": round(now - t_start, 2),
                "n_lines": last_lines,
                "checkpoint_syncs": checkpoint_syncs,
            }
        if (
            sync_checkpoints_during_poll
            and checkpoint_sync_paths
            and (now - last_ckpt_sync) >= int(checkpoint_sync_interval_seconds)
        ):
            sync_res = sync_remote_checkpoints(
                session,
                config,
                checkpoint_sync_paths,
                last_state=ckpt_last_state,
                checkpoint_sync_fn=checkpoint_sync_fn,
                run_cmd=run_cmd,
                exec_fn=exec_fn,
                sleep_fn=sleeper,
                log=log,
            )
            now = clock()
            last_ckpt_sync = now
            checkpoint_syncs.append({"elapsed_s": round(now - t_start, 2), **sync_res})
        if now > hard_deadline:
            raise RuntimeError("Remote job exceeded hard wall-clock deadline!")
        if now - last_activity > stall_s:
            raise RuntimeError(
                f"Remote job stalled (> {stall_s}s without log progress or active GPU utilization)"
            )


# --------------------------------------------------------------------------------------------- ColabSession context manager


class ColabSession:
    """Fail-closed Google Colab GPU session context manager.

    On `__enter__`:
      1. Enforces `colab usage` (`balance_cu > min_cu`, default 150.0) and `active_assignments < max_active_sessions` (default 6).
      2. Audits `colab sessions`.
      3. Allocates `-s <session>` iterating through `gpus` (default `("L4", "A100", "T4")`) using isolated `--config`.
      4. If allocation times out, fails, or is interrupted (`KeyboardInterrupt`), guarantees `colab stop -s <session>`
         + post-stop usage/sessions audit + optional CU ledger append before re-raising.

    On `__exit__`:
      - Unconditionally runs `colab stop -s <session>`, audits post-stop `colab usage` & `colab sessions`,
        and records CU spend to `ledger_path` if provided.
    """

    def __init__(
        self,
        session: str,
        out_dir: str | Path,
        *,
        gpus: Sequence[str] = DEFAULT_GPU_FALLBACK,
        min_cu: float = MIN_CU_BALANCE_GUARD,
        max_active_sessions: int = DEFAULT_MAX_ACTIVE_SESSIONS,
        allow_low_cu: bool = False,
        alloc_timeout: int = 360,
        max_cu_budget: float | None = None,
        ledger_path: str | Path | None = None,
        ledger_extra: Mapping[str, Any] | None = None,
        run_cmd: Callable[..., subprocess.CompletedProcess[str]] | None = None,
        exec_fn: Callable[..., subprocess.CompletedProcess[str]] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        monotonic_fn: Callable[[], float] | None = None,
        log: Callable[[str], None] = _default_log,
    ) -> None:
        self.session = str(session)
        self.out_dir = Path(out_dir)
        self.gpus: tuple[str, ...] = tuple(str(g).strip() for g in gpus if str(g).strip())
        if not self.gpus:
            raise ValueError("gpus must contain at least one GPU name")
        self.min_cu = float(min_cu)
        self.max_active_sessions = int(max_active_sessions)
        self.allow_low_cu = bool(allow_low_cu)
        self.alloc_timeout = int(alloc_timeout)
        self.max_cu_budget: float | None = float(max_cu_budget) if max_cu_budget is not None else None
        self.ledger_path: Path | None = Path(ledger_path) if ledger_path is not None else None
        self.ledger_extra: dict[str, Any] = dict(ledger_extra or {})
        self._run_cmd = run_cmd if run_cmd is not None else _run_cmd
        self._exec_fn = exec_fn
        self._sleep_fn = sleep_fn if sleep_fn is not None else time.sleep
        self._monotonic_fn = monotonic_fn if monotonic_fn is not None else time.monotonic
        self._log = log

        self.config_path: Path = session_config_path(self.session, self.out_dir)
        self.allocated_gpu: str | None = None
        self.alloc_attempted: bool = False
        self.usage_before: dict[str, Any] = {}
        self.usage_after: dict[str, Any] = {}
        self.spent_cu: float | None = None
        self._t_alloc: float = 0.0
        self._closed: bool = False

    def _cleanup(self, status: str) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self.allocated_gpu is not None or self.alloc_attempted or self.config_path.is_file():
                self._log(f"Stopping Colab session -s {self.session} ...")
                self._run_cmd(build_stop_cmd(self.session, self.config_path), timeout=180, check=False)
        finally:
            usage_after_proc = self._run_cmd(build_usage_cmd(self.config_path), timeout=60, check=False)
            self.usage_after = parse_colab_usage(usage_after_proc.stdout)
            self._run_cmd(build_sessions_cmd(self.config_path), timeout=60, check=False)
            spent_cu = None
            if self.usage_before.get("balance_cu") is not None and self.usage_after.get("balance_cu") is not None:
                spent_cu = round(float(self.usage_before["balance_cu"]) - float(self.usage_after["balance_cu"]), 3)
            self.spent_cu = spent_cu
            if self.ledger_path is not None:
                entry = {
                    "timestamp_utc": _utc_now(),
                    "session": self.session,
                    "allocated_gpu": self.allocated_gpu,
                    "status": status,
                    "elapsed_s": round(self._monotonic_fn() - self._t_alloc, 1) if self._t_alloc else 0.0,
                    "balance_before_cu": self.usage_before.get("balance_cu"),
                    "balance_after_cu": self.usage_after.get("balance_cu"),
                    "spent_cu": spent_cu,
                    **self.ledger_extra,
                }
                append_cu_ledger(self.ledger_path, entry)
            self._log(f"Colab usage after: balance={self.usage_after.get('balance_cu')} CU (spent={spent_cu} CU)")

    def __enter__(self) -> "ColabSession":
        usage_before_proc = self._run_cmd(build_usage_cmd(self.config_path), timeout=60, check=False)
        self.usage_before = parse_colab_usage(usage_before_proc.stdout)
        self._log(
            f"Colab usage before: balance={self.usage_before['balance_cu']} CU, "
            f"active={self.usage_before['active_assignments']}"
        )
        enforce_min_cu_balance(self.usage_before, allow_low_cu=self.allow_low_cu, min_balance=self.min_cu)
        enforce_max_active_sessions(self.usage_before, max_active_sessions=self.max_active_sessions)

        sess_before = self._run_cmd(build_sessions_cmd(self.config_path), timeout=60, check=False).stdout.strip()
        if sess_before:
            self._log(f"Colab sessions before:\n{sess_before}")

        self._t_alloc = self._monotonic_fn()
        try:
            for g in self.gpus:
                self._log(f"Allocating Colab session -s {self.session} on {g} (config={self.config_path}) ...")
                self.alloc_attempted = True
                res_new = self._run_cmd(
                    build_new_cmd(self.session, g, self.config_path),
                    timeout=self.alloc_timeout,
                    check=False,
                )
                if res_new.returncode == 0:
                    self.allocated_gpu = g
                    break
                self._log(f"  {g} allocation failed: {(res_new.stderr or res_new.stdout).strip()[-350:]}")
            if self.allocated_gpu is None:
                raise RuntimeError(f"Could not allocate Colab session -s {self.session} on any GPU in {list(self.gpus)}")
        except BaseException:
            self._cleanup("error")
            raise
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._cleanup("ok" if exc_type is None else "error")

    # Convenience methods bound to this session
    def exec_python(
        self,
        code: str,
        *,
        remote_timeout: int = 90,
        local_timeout: int = 120,
        retries: int = 3,
        backoff_s: float = 10.0,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        if self._exec_fn is not None:
            return self._exec_fn(
                self.session,
                code,
                self.config_path,
                remote_timeout=remote_timeout,
                local_timeout=local_timeout,
                retries=retries,
                backoff_s=backoff_s,
                check=check,
            )
        return exec_python(
            self.session,
            code,
            self.config_path,
            remote_timeout=remote_timeout,
            local_timeout=local_timeout,
            retries=retries,
            backoff_s=backoff_s,
            check=check,
            run_cmd=self._run_cmd,
            sleep_fn=self._sleep_fn,
            log=self._log,
        )

    def upload_file_chunked(
        self,
        local_path: Path,
        remote_path: str,
        *,
        chunk_mb: int = DEFAULT_CHUNK_MB,
        chunk_bytes: int | None = None,
        retries: int = 3,
        workers: int = DEFAULT_TRANSFER_WORKERS,
        reassembly_remote_timeout: int | None = None,
        reassembly_local_timeout: int | None = None,
        reassembly_backoff_s: float = DEFAULT_REASSEMBLY_BACKOFF_S,
    ) -> str:
        return upload_file_chunked(
            self.session,
            local_path,
            remote_path,
            self.config_path,
            chunk_mb=chunk_mb,
            chunk_bytes=chunk_bytes,
            retries=retries,
            workers=workers,
            reassembly_remote_timeout=reassembly_remote_timeout,
            reassembly_local_timeout=reassembly_local_timeout,
            reassembly_backoff_s=reassembly_backoff_s,
            run_cmd=self._run_cmd,
            exec_fn=self._exec_fn,
            sleep_fn=self._sleep_fn,
            log=self._log,
        )

    def download_file_chunked(
        self,
        remote_path: str,
        local_path: Path,
        *,
        chunk_mb: int = DEFAULT_CHUNK_MB,
        chunk_bytes: int | None = None,
        retries: int = 3,
        workers: int = DEFAULT_TRANSFER_WORKERS,
        prep_remote_timeout: int = DEFAULT_DL_PREP_REMOTE_TIMEOUT,
        prep_local_timeout: int = DEFAULT_DL_PREP_LOCAL_TIMEOUT,
        prep_backoff_s: float = DEFAULT_DL_PREP_BACKOFF_S,
    ) -> str:
        return download_file_chunked(
            self.session,
            remote_path,
            local_path,
            self.config_path,
            chunk_mb=chunk_mb,
            chunk_bytes=chunk_bytes,
            retries=retries,
            workers=workers,
            prep_remote_timeout=prep_remote_timeout,
            prep_local_timeout=prep_local_timeout,
            prep_backoff_s=prep_backoff_s,
            run_cmd=self._run_cmd,
            exec_fn=self._exec_fn,
            sleep_fn=self._sleep_fn,
            log=self._log,
        )

    def pull_static_pack_remote(
        self,
        remote_dir: str,
        *,
        expected_sha256: Mapping[str, str] | None = None,
        kaggle_dataset: str | None = None,
        gdrive_id: str | None = None,
        gdrive_mounted_path: str | None = None,
        local_pack_dir: Path | str | None = None,
        fallback_to_upload: bool = True,
        remote_timeout: int = 600,
        local_timeout: int = 660,
        chunk_mb: int = DEFAULT_CHUNK_MB,
        workers: int = DEFAULT_TRANSFER_WORKERS,
        retries: int = 3,
    ) -> dict[str, Any]:
        return pull_static_pack_remote(
            self.session,
            remote_dir,
            self.config_path,
            expected_sha256=expected_sha256,
            kaggle_dataset=kaggle_dataset,
            gdrive_id=gdrive_id,
            gdrive_mounted_path=gdrive_mounted_path,
            local_pack_dir=local_pack_dir,
            fallback_to_upload=fallback_to_upload,
            remote_timeout=remote_timeout,
            local_timeout=local_timeout,
            chunk_mb=chunk_mb,
            workers=workers,
            retries=retries,
            run_cmd=self._run_cmd,
            exec_fn=self._exec_fn,
            sleep_fn=self._sleep_fn,
            log=self._log,
        )

    def sync_remote_checkpoints(
        self,
        checkpoint_sync_paths: Sequence[tuple[str, str | Path]],
        *,
        last_state: dict[str, tuple[int, float]] | None = None,
        checkpoint_sync_fn: Callable[[str, Path], Any] | None = None,
    ) -> dict[str, Any]:
        return sync_remote_checkpoints(
            self.session,
            self.config_path,
            checkpoint_sync_paths,
            last_state=last_state,
            checkpoint_sync_fn=checkpoint_sync_fn,
            run_cmd=self._run_cmd,
            exec_fn=self._exec_fn,
            sleep_fn=self._sleep_fn,
            log=self._log,
        )

    def launch_detached(self, remote_cmd: str, *, job_prefix: str = "/content/job/run") -> str:
        return launch_detached_job(
            self.session,
            remote_cmd,
            self.config_path,
            job_prefix=job_prefix,
            exec_fn=self._exec_fn,
            run_cmd=self._run_cmd,
            sleep_fn=self._sleep_fn,
            log=self._log,
        )

    def poll_remote_job(
        self,
        *,
        job_prefix: str = "/content/job/run",
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
        stall_timeout_seconds: int = DEFAULT_STALL_TIMEOUT_SECONDS,
        poll_interval_seconds: int = DEFAULT_POLL_INTERVAL_SECONDS,
        heartbeat_idle_seconds: int | None = None,
        deadline_grace_seconds: int = 180,
        allow_long_timeout: bool = False,
        max_cu_budget: float | None = None,
        sync_checkpoints_during_poll: bool = False,
        checkpoint_sync_paths: Sequence[tuple[str, str | Path]] | None = None,
        checkpoint_sync_interval_seconds: int = DEFAULT_CHECKPOINT_SYNC_INTERVAL_SECONDS,
        checkpoint_sync_fn: Callable[[str, Path], Any] | None = None,
    ) -> dict[str, Any]:
        eff_budget = max_cu_budget if max_cu_budget is not None else self.max_cu_budget
        return poll_remote_job(
            self.session,
            self.config_path,
            job_prefix=job_prefix,
            timeout_seconds=timeout_seconds,
            stall_timeout_seconds=stall_timeout_seconds,
            poll_interval_seconds=poll_interval_seconds,
            heartbeat_idle_seconds=heartbeat_idle_seconds,
            deadline_grace_seconds=deadline_grace_seconds,
            allow_long_timeout=allow_long_timeout,
            max_cu_budget=eff_budget,
            sync_checkpoints_during_poll=sync_checkpoints_during_poll,
            checkpoint_sync_paths=checkpoint_sync_paths,
            checkpoint_sync_interval_seconds=checkpoint_sync_interval_seconds,
            checkpoint_sync_fn=checkpoint_sync_fn,
            exec_fn=self._exec_fn,
            run_cmd=self._run_cmd,
            sleep_fn=self._sleep_fn,
            monotonic_fn=self._monotonic_fn,
            log=self._log,
        )
