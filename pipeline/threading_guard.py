"""Thread oversubscription guard and per-worker CPU core budget helper.

Standard-library-first (optional PyTorch / Numba integration without forcing eager imports):
  - `configure_worker_threads()` pins BLAS/OpenMP/PyTorch/Numba thread env vars and, when
    PyTorch or Numba are loaded (or requested), safely configures runtime thread limits.
  - `mp_worker_initializer()` is a top-level picklable initializer for `ProcessPoolExecutor`
    and `multiprocessing.Pool` (with optional `os.nice()` priority lowering).
  - `worker_env()` produces an isolated environment mapping for `subprocess.run(..., env=...)`
    so child Python processes start with thread caps BEFORE importing NumPy/PyTorch/Numba.
  - `compute_core_budget()` computes a fair per-worker CPU core budget from `nproc`, reserved
    system cores, live non-stale swarm claims, and an optional `SWARM_MAX_CORES` override.

Zero imports from `pipeline.results.*` or `legacy-pipeline` — safe for offline Kaggle `code.zip`.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import sys
import time
from typing import Any, Mapping

from pipeline.paths import ROOT, main_checkout

# Canonical BLAS / OpenMP / PyTorch thread environment variables (safe to mutate at any time).
THREAD_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "TORCH_NUM_THREADS",
)
# Child-process env vars also include NUMBA_NUM_THREADS (must only be set BEFORE `import numba`,
# otherwise Numba's `_env_reloader.update()` raises `Cannot set NUMBA_NUM_THREADS ... once launched`).
CHILD_THREAD_ENV_VARS: tuple[str, ...] = (*THREAD_ENV_VARS, "NUMBA_NUM_THREADS")

DEFAULT_RESERVE_CORES: int = 4
DEFAULT_MIN_CORES: int = 2
DEFAULT_NICE: int = 10
STALE_HEARTBEAT_SECONDS: int = 2 * 3600
SWARM_MAX_CORES_ENV: str = "SWARM_MAX_CORES"
SWARM_DIR_ENV: str = "MASS_SPEC_SWARM_DIR"


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _validate_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def available_cpus() -> int:
    """Return the number of CPUs visible to this process (respecting Linux sched_getaffinity)."""
    if hasattr(os, "sched_getaffinity"):
        try:
            n = len(os.sched_getaffinity(0))
            if n >= 1:
                return int(n)
        except OSError:
            pass
    return max(1, int(os.cpu_count() or 1))


def worker_env(threads: int = 1, base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return an environment dict with all BLAS/OpenMP/PyTorch/Numba thread caps set to `threads`.

    Intended for `subprocess.run(..., env=worker_env(1))` so child processes inherit thread caps
    before importing NumPy, SciPy, PyTorch, or Numba. Does not mutate `os.environ` or `base_env`.
    """
    n = _validate_positive_int(threads, "threads")
    env = dict(os.environ) if base_env is None else {str(k): str(v) for k, v in base_env.items()}
    s = str(n)
    for key in CHILD_THREAD_ENV_VARS:
        env[key] = s
    return env


def configure_worker_threads(
    threads: int = 1,
    *,
    set_env: bool = True,
    set_torch: bool = True,
    set_numba: bool = True,
) -> dict[str, Any]:
    """Pin thread environment variables and runtime thread pools for a worker process.

    - When `set_env=True`, sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
      `VECLIB_MAXIMUM_THREADS`, `NUMEXPR_NUM_THREADS`, `BLIS_NUM_THREADS`, and `TORCH_NUM_THREADS`
      in `os.environ` (plus `NUMBA_NUM_THREADS` ONLY when `numba` is not yet imported, avoiding
      Numba's `_env_reloader` `RuntimeError` during subsequent JIT compilation).
    - When `set_torch=True`, configures `torch.set_num_threads(threads)` (and safely attempts
      `torch.set_num_interop_threads(threads)`, ignoring already-initialized `RuntimeError`)
      whenever PyTorch is already imported (or when `set_env=False` and PyTorch is installed).
      Note: calling `configure_worker_threads(1)` *before* `import torch` caps
      `torch.get_num_threads() == 1` and `numba.get_num_threads() == 1` via environment variables
      without eagerly importing PyTorch/Numba, while `torch.get_num_interop_threads()` remains at
      the PyTorch default (`nproc`) unless `configure_worker_threads()` is also called post-import.
    - When `set_numba=True`, configures `numba.set_num_threads(...)` safely (clamping to
      `numba.config.NUMBA_NUM_THREADS` so increasing above startup config never raises)
      whenever Numba is already imported (or when `set_env=False` and Numba is installed).
    """
    n = _validate_positive_int(threads, "threads")
    info: dict[str, Any] = {
        "threads": n,
        "env_set": False,
        "torch_threads": None,
        "torch_interop_set": False,
        "numba_threads": None,
    }

    if set_env:
        s = str(n)
        for key in THREAD_ENV_VARS:
            os.environ[key] = s
        if "numba" not in sys.modules:
            os.environ["NUMBA_NUM_THREADS"] = s
        info["env_set"] = True

    if set_torch:
        torch_mod = sys.modules.get("torch")
        if torch_mod is None and not set_env:
            try:
                import torch as torch_mod  # type: ignore[no-redef]
            except ImportError:
                torch_mod = None
        if torch_mod is not None:
            try:
                torch_mod.set_num_threads(n)
                info["torch_threads"] = int(torch_mod.get_num_threads())
            except (ValueError, RuntimeError, AttributeError):
                pass
            try:
                torch_mod.set_num_interop_threads(n)
                info["torch_interop_set"] = True
            except (ValueError, RuntimeError, AttributeError):
                info["torch_interop_set"] = False

    if set_numba:
        numba_mod = sys.modules.get("numba")
        if numba_mod is None and not set_env:
            try:
                import numba as numba_mod  # type: ignore[no-redef]
            except ImportError:
                numba_mod = None
        if numba_mod is not None:
            try:
                max_nb = int(getattr(getattr(numba_mod, "config", None), "NUMBA_NUM_THREADS", n))
                target_nb = max(1, min(n, max_nb))
                numba_mod.set_num_threads(target_nb)
                info["numba_threads"] = int(numba_mod.get_num_threads())
            except (ValueError, RuntimeError, AttributeError):
                pass

    return info


def mp_worker_initializer(threads: int = 1, nice_increment: int = 0) -> dict[str, Any]:
    """Top-level picklable initializer for `ProcessPoolExecutor` / `multiprocessing.Pool`.

    Example:
        ProcessPoolExecutor(max_workers=budget["processes"], initializer=mp_worker_initializer, initargs=(1, 10))
    """
    n = _validate_positive_int(threads, "threads")
    inc = _validate_nonneg_int(nice_increment, "nice_increment")
    info = configure_worker_threads(n, set_env=True, set_torch=True, set_numba=True)
    nice_val: int | None = None
    if inc > 0 and hasattr(os, "nice"):
        try:
            nice_val = int(os.nice(inc))
        except OSError:
            nice_val = None
    info["nice_increment"] = inc
    info["nice"] = nice_val
    return info


def _parse_utc(ts: Any) -> float | None:
    if not ts or not isinstance(ts, str):
        return None
    try:
        return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None


def _pid_alive(pid: Any, host: Any) -> bool | None:
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return None
    if host and str(host) != socket.gethostname():
        return None
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def resolve_swarm_state_dir(swarm_state_dir: Path | str | None = None) -> Path:
    """Resolve the out-of-repo swarm coordination directory (`../mass-spec-swarm` or `$MASS_SPEC_SWARM_DIR`)."""
    if swarm_state_dir is not None:
        return Path(swarm_state_dir).expanduser().resolve()
    override = os.environ.get(SWARM_DIR_ENV, "").strip()
    if override:
        return Path(override).expanduser().resolve()
    main_repo = main_checkout(ROOT) or ROOT
    return (main_repo.parent / "mass-spec-swarm").resolve()


def count_active_claims(swarm_state_dir: Path | str | None = None) -> int:
    """Count non-stale active swarm claims in `<swarm_state_dir>/claims/*.json`."""
    state_dir = resolve_swarm_state_dir(swarm_state_dir)
    cdir = state_dir / "claims"
    if not cdir.is_dir():
        return 0
    now = time.time()
    active = 0
    for p in sorted(cdir.glob("*.json")):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(rec, dict):
            continue
        hb_ts = _parse_utc(rec.get("heartbeat_utc") or rec.get("started_utc"))
        age_s = (now - hb_ts) if hb_ts is not None else None
        alive = _pid_alive(rec.get("pid"), rec.get("host"))
        stale = bool((alive is False) or (age_s is not None and age_s > STALE_HEARTBEAT_SECONDS))
        if not stale:
            active += 1
    return active


def _parse_env_max_cores(environ: Mapping[str, str] | None = None) -> int | None:
    env = os.environ if environ is None else environ
    raw = str(env.get(SWARM_MAX_CORES_ENV, "")).strip()
    if not raw:
        return None
    try:
        val = int(raw)
    except ValueError:
        return None
    return val if val >= 1 else None


def compute_core_budget(
    active_workers: int | None = None,
    *,
    reserve_cores: int = DEFAULT_RESERVE_CORES,
    min_cores: int = DEFAULT_MIN_CORES,
    max_cores: int | None = None,
    swarm_state_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Compute a fair per-worker CPU core budget for shared multi-agent boxes.

    Formula:
      - `usable_cores = max(1, nproc - reserve_cores)`
      - `effective_workers = max(1, active_claims)` (using `active_workers` if given, else live claims)
      - `budget_cores = min(nproc, max(min(min_cores, nproc), usable_cores // effective_workers))`
      - If `SWARM_MAX_CORES` env var is a valid positive integer, it overrides `budget_cores`
        (clamped to `[1, nproc]`).
      - If `max_cores` is explicitly passed, `budget_cores = min(budget_cores, max_cores)`.
    """
    res_c = _validate_nonneg_int(reserve_cores, "reserve_cores")
    min_c = _validate_positive_int(min_cores, "min_cores")
    max_c = _validate_positive_int(max_cores, "max_cores") if max_cores is not None else None

    nproc = available_cpus()
    state_dir = resolve_swarm_state_dir(swarm_state_dir)
    if active_workers is not None:
        active_claims = _validate_positive_int(active_workers, "active_workers")
    else:
        active_claims = count_active_claims(state_dir)

    effective_workers = max(1, active_claims)
    usable_cores = max(1, nproc - res_c)
    floor_cores = min(min_c, nproc)
    budget = min(nproc, max(floor_cores, usable_cores // effective_workers))

    env_override = _parse_env_max_cores()
    if env_override is not None:
        budget = min(nproc, max(1, env_override))
    if max_c is not None:
        budget = min(budget, max_c)
    budget = max(1, int(budget))

    return {
        "nproc": nproc,
        "reserve_cores": res_c,
        "usable_cores": usable_cores,
        "active_claims": active_claims,
        "effective_workers": effective_workers,
        "budget_cores": budget,
        "processes": budget,
        "threads_per_proc": 1,
        "omp_num_threads": 1,
        "nice": DEFAULT_NICE,
        "recommended_prefix": f"nice -n {DEFAULT_NICE}",
        "env_override": env_override,
        "swarm_state_dir": str(state_dir),
    }
