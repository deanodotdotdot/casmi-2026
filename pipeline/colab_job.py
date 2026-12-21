"""Shared generic Google Colab training & scoring runner (`colab_job/v1`).

Replaces per-branch Colab launcher boilerplate with one tested, fail-closed module + CLI:
  - Reproducible code tarball packaging (`pipeline/` + `clean/` + extra files/dirs).
  - Optional `simulable_mask.npy` preflight verification (0 CU).
  - Persistent cumulative CU ledger using `max(spent_cu or 0.0, (elapsed_s or 0.0) * rate / 3600.0)`
    matching `pipeline/colab_client.py`'s exact `spent_cu` / `elapsed_s` / `allocated_gpu` schema.
  - Resumed-segment-safe 100-step timing parser matching training step progress lines ONLY
    (explicitly ignoring `global_step=` in checkpoint resume banners).
  - Fast static-pack remote pull (`pull_static_pack_remote`) with automatic chunk-upload fallback.
  - Periodic mid-run checkpoint sync during `poll_remote_job` for 3–4 hr runs (`<= 14400s`).
  - Guaranteed artifact + remote log download INSIDE `with ColabSession(...)` even on non-zero
    remote exit, poll timeout, or stall error.
  - Explicit belt-and-suspenders `colab --config <cfg> stop -s <session>` in an outer `finally:`.

Zero imports from `pipeline.results.*` or `legacy-pipeline`.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.colab_client import (  # noqa: E402
    APPROX_CU_PER_HR,
    BUNDLE_INCLUDE_DIRS,
    BUNDLE_INCLUDE_FILES,
    DEFAULT_CHECKPOINT_SYNC_INTERVAL_SECONDS,
    DEFAULT_GPU_FALLBACK,
    DEFAULT_MAX_ACTIVE_SESSIONS,
    DEFAULT_POLL_INTERVAL_SECONDS,
    DEFAULT_STALL_TIMEOUT_SECONDS,
    DEFAULT_TIMEOUT_SECONDS,
    MAX_LONG_TIMEOUT_SECONDS,
    MAX_TIMEOUT_SECONDS,
    MIN_CU_BALANCE_GUARD,
    SHORT_COMMAND_MAX_TIMEOUT_SECONDS,
    ColabSession,
    build_code_tarball,
    build_stop_cmd,
    enforce_cu_budget,
    session_config_path,
    sha256_file,
    validate_stall_timeout_seconds,
    validate_timeout_seconds,
)

SCHEMA_VERSION = "colab_job/v1"
DEFAULT_STARTUP_BUFFER_CU: float = 0.5
DEFAULT_SHORT_MAX_CU_BUDGET: float = 12.0

# Matches training step progress lines ONLY:
#   - Negative lookbehind `(?<![A-Za-z0-9_])` forbids `global_step=`, `resume_step=`, etc.
#   - Requires either `step <N>/<TOTAL>` or a training metric token (`loss`, `lr`, `s/step`, `steps/s`, `wall`, `elapsed`).
_RESUME_BANNER_RE = re.compile(
    r"(?:global_step\s*=|resuming\s+from|loaded\s+(?:resume|checkpoint)|restored\s+(?:state|checkpoint))",
    re.IGNORECASE,
)
_STEP_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])step(?:\s*[=:]\s*|\s+)(\d+)(?:\s*/\s*(\d+))?\b",
    re.IGNORECASE,
)
_TRAIN_METRIC_RE = re.compile(
    r"(?:\bloss\s*[=:]|\blr\s*[=:]|\bgrad\w*\s*[=:]|\bsteps?/s\b|\bs/step\b|\bms/step\b|\bwall\s*[=:]|\belapsed\s*[=:])",
    re.IGNORECASE,
)
_ELAPSED_RE = re.compile(
    r"(?:\b(?:elapsed|wall|t)\s*[=:]\s*([0-9]+(?:\.[0-9]+)?)\s*s\b(?!\s*/)|\|\s*([0-9]+(?:\.[0-9]+)?)\s*s\b(?!\s*/))",
    re.IGNORECASE,
)
_SEC_PER_STEP_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(ms|s)\s*/\s*step\b", re.IGNORECASE)
_STEPS_PER_SEC_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*steps?\s*/\s*s\b", re.IGNORECASE)


def _default_log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------------------------- tarball & preflight


def build_job_code_tarball(
    bundle_path: Path,
    *,
    root: Path = ROOT,
    extra_include_files: Sequence[str] = (),
    extra_include_dirs: Sequence[str] = (),
) -> Path:
    """Build a reproducible production code tarball (`pipeline/` + `clean/` + optional extra files/dirs)."""
    inc_files = list(BUNDLE_INCLUDE_FILES)
    for rel in extra_include_files:
        s = str(rel).strip()
        if s and s not in inc_files:
            inc_files.append(s)
    inc_dirs = list(BUNDLE_INCLUDE_DIRS)
    for rel in extra_include_dirs:
        s = str(rel).strip()
        if s and s not in inc_dirs:
            inc_dirs.append(s)
    return build_code_tarball(
        Path(bundle_path),
        root=Path(root),
        include_files=inc_files,
        include_dirs=inc_dirs,
    )


def preflight_simulable_mask(
    mask_path: str | Path | None,
    *,
    expected_n_molecules: int | None = None,
    require_exists: bool = False,
) -> dict[str, Any]:
    """Validate optional `simulable_mask.npy` locally at 0 CU before launching a Colab GPU session."""
    if mask_path is None:
        if require_exists:
            raise FileNotFoundError("simulable_mask.npy is required but mask_path is None")
        return {"present": False, "path": None}

    p = Path(mask_path)
    if not p.is_file():
        if require_exists:
            raise FileNotFoundError(f"Required simulable_mask.npy not found: {p}")
        return {"present": False, "path": str(p)}

    arr = np.load(p, allow_pickle=False)
    if arr.ndim != 1:
        raise ValueError(f"simulable_mask.npy must be 1D, got shape {arr.shape}")
    if arr.dtype != np.bool_ and not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"simulable_mask.npy must be boolean or integer mask, got dtype {arr.dtype}")
    n_total = int(arr.shape[0])
    if n_total <= 0:
        raise ValueError("simulable_mask.npy is empty (0 molecules)")
    if expected_n_molecules is not None and n_total != int(expected_n_molecules):
        raise ValueError(
            f"simulable_mask.npy length mismatch: got {n_total}, expected {int(expected_n_molecules)}"
        )
    n_sim = int(np.count_nonzero(arr))
    if n_sim <= 0:
        raise ValueError("simulable_mask.npy has 0 simulable molecules (all False)")
    return {
        "present": True,
        "path": str(p),
        "n_total": n_total,
        "n_simulable": n_sim,
        "frac_simulable": round(n_sim / n_total, 6),
        "sha256": sha256_file(p),
    }


# --------------------------------------------------------------------------------------------- cumulative CU ledger


def compute_ledger_entry_cu(
    rec: Mapping[str, Any],
    *,
    default_gpu: str = "L4",
) -> float:
    """Compute conservative CU for one `colab_client.py` ledger record.

    Uses `max(spent_cu or 0.0, (elapsed_s or 0.0) * rate / 3600.0)` matching `colab_client.py`'s
    exact `spent_cu`, `elapsed_s`, and `allocated_gpu` schema so stale balance reads never undercount.
    """
    raw_spent = rec.get("spent_cu")
    spent_val = 0.0
    if not isinstance(raw_spent, bool) and isinstance(raw_spent, (int, float)) and math.isfinite(float(raw_spent)):
        spent_val = max(0.0, float(raw_spent))

    raw_elapsed = rec.get("elapsed_s")
    elapsed_val = 0.0
    if not isinstance(raw_elapsed, bool) and isinstance(raw_elapsed, (int, float)) and math.isfinite(float(raw_elapsed)):
        elapsed_val = max(0.0, float(raw_elapsed))

    gpu_key = str(rec.get("allocated_gpu") or default_gpu).strip().upper()
    max_rate = max(APPROX_CU_PER_HR.values())
    rate = float(APPROX_CU_PER_HR.get(gpu_key, max_rate))
    elapsed_cu = (elapsed_val * rate) / 3600.0
    return max(spent_val, elapsed_cu)


def read_cumulative_cu(
    ledger_path: str | Path,
    *,
    default_gpu: str = "L4",
) -> float:
    """Sum conservative CU spent across all JSONL entries in `ledger_path`."""
    p = Path(ledger_path)
    if not p.is_file():
        return 0.0
    total = 0.0
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, Mapping):
            total += compute_ledger_entry_cu(rec, default_gpu=default_gpu)
    return round(total, 4)


def enforce_cumulative_cu_cap(
    ledger_path: str | Path,
    segment_worst_cu: float,
    hard_cap_cu: float,
    *,
    startup_buffer_cu: float = DEFAULT_STARTUP_BUFFER_CU,
    default_gpu: str = "L4",
) -> dict[str, float]:
    """Fail closed if prior cumulative CU + this segment's worst-case CU exceeds `hard_cap_cu`."""
    cap = float(hard_cap_cu)
    if isinstance(hard_cap_cu, bool) or not math.isfinite(cap) or cap <= 0.0:
        raise ValueError(f"hard_cap_cu must be a finite positive float, got {hard_cap_cu!r}")
    prior_cu = read_cumulative_cu(ledger_path, default_gpu=default_gpu)
    projected = round(prior_cu + float(segment_worst_cu) + float(startup_buffer_cu), 4)
    if projected > cap:
        raise RuntimeError(
            f"Refusing Colab segment launch: prior_cu ({prior_cu:.2f}) + segment_worst_cu ({float(segment_worst_cu):.2f}) "
            f"+ startup_buffer_cu ({float(startup_buffer_cu):.2f}) = {projected:.2f} CU > hard_cap_cu ({cap:.2f} CU)"
        )
    return {
        "prior_cu": prior_cu,
        "segment_worst_cu": round(float(segment_worst_cu), 4),
        "startup_buffer_cu": round(float(startup_buffer_cu), 4),
        "projected_cumulative_cu": projected,
        "hard_cap_cu": cap,
    }


# --------------------------------------------------------------------------------------------- resumed-segment-safe 100-step timing parser


def parse_training_step_timings(log_text: str) -> list[dict[str, Any]]:
    """Parse training step progress lines ONLY, explicitly ignoring `global_step=` in resume banners.

    Returns a list of dicts `{"step": int, "total_steps": int | None, "elapsed_s": float | None,
    "sec_per_step": float | None, "line": str}` in log order.
    """
    records: list[dict[str, Any]] = []
    for raw_ln in (log_text or "").splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        if _RESUME_BANNER_RE.search(ln):
            continue
        m_step = _STEP_TOKEN_RE.search(ln)
        if not m_step:
            continue
        step = int(m_step.group(1))
        total_steps = int(m_step.group(2)) if m_step.group(2) is not None else None
        # Require either `step N/TOTAL` or an explicit training metric token on the line
        if total_steps is None and not _TRAIN_METRIC_RE.search(ln):
            continue

        elapsed_s: float | None = None
        m_el = _ELAPSED_RE.search(ln)
        if m_el:
            val_s = m_el.group(1) or m_el.group(2)
            if val_s is not None:
                elapsed_s = float(val_s)

        sec_per_step: float | None = None
        m_sps = _SEC_PER_STEP_RE.search(ln)
        if m_sps:
            v = float(m_sps.group(1))
            sec_per_step = v / 1000.0 if m_sps.group(2).lower() == "ms" else v
        else:
            m_rate = _STEPS_PER_SEC_RE.search(ln)
            if m_rate:
                r = float(m_rate.group(1))
                if r > 0.0:
                    sec_per_step = 1.0 / r

        records.append({
            "step": step,
            "total_steps": total_steps,
            "elapsed_s": elapsed_s,
            "sec_per_step": sec_per_step,
            "line": ln,
        })
    return records


def project_cu_from_step_timings(
    log_text: str,
    *,
    total_steps: int,
    gpu: str,
    min_delta_steps: int = 100,
) -> dict[str, Any] | None:
    """Project remaining & total CU from training step progress lines (resumed-segment safe).

    Measures `delta_steps = last_step - first_step` within the current segment rather than assuming
    the segment started at step 0, so resumed segments (e.g. step 1200 -> 1300) compute exact speed.
    Returns `None` if fewer than `min_delta_steps` of progress have been logged.
    """
    rows = parse_training_step_timings(log_text)
    if not rows:
        return None
    first = rows[0]
    last = rows[-1]
    delta_steps = int(last["step"]) - int(first["step"])
    if delta_steps < int(min_delta_steps):
        return None

    sec_per_step: float | None = None
    if first["elapsed_s"] is not None and last["elapsed_s"] is not None and last["elapsed_s"] > first["elapsed_s"]:
        sec_per_step = (float(last["elapsed_s"]) - float(first["elapsed_s"])) / float(delta_steps)
    else:
        rates = [float(r["sec_per_step"]) for r in rows if r["sec_per_step"] is not None and float(r["sec_per_step"]) > 0.0]
        if rates:
            sec_per_step = sum(rates) / len(rates)
    if sec_per_step is None or sec_per_step <= 0.0:
        return None

    gpu_key = str(gpu or "L4").strip().upper()
    rate_cu_hr = float(APPROX_CU_PER_HR.get(gpu_key, max(APPROX_CU_PER_HR.values())))
    remaining_steps = max(0, int(total_steps) - int(last["step"]))
    projected_remaining_s = remaining_steps * sec_per_step
    projected_total_s = int(total_steps) * sec_per_step
    return {
        "segment_start_step": int(first["step"]),
        "current_step": int(last["step"]),
        "delta_steps": delta_steps,
        "sec_per_step": round(sec_per_step, 4),
        "steps_per_cu": round(3600.0 / (sec_per_step * rate_cu_hr), 2),
        "projected_remaining_cu": round((projected_remaining_s / 3600.0) * rate_cu_hr, 4),
        "projected_total_cu": round((projected_total_s / 3600.0) * rate_cu_hr, 4),
        "gpu": gpu_key,
        "cu_per_hr": rate_cu_hr,
    }


# --------------------------------------------------------------------------------------------- stop guard & generic runner


def force_stop_session(
    session: str,
    meta_dir: str | Path,
    *,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> bool:
    """Belt-and-suspenders `colab --config <cfg> stop -s <session>` guard for outer `finally:`."""
    cfg = session_config_path(session, Path(meta_dir))
    cmd = build_stop_cmd(session, cfg)
    try:
        if run_cmd is not None:
            run_cmd(cmd, timeout=45, check=False)
        else:
            subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=45,
                stdin=subprocess.DEVNULL,
                check=False,
            )
        return True
    except Exception:  # noqa: BLE001
        return False


def _default_unpack_script(remote_tarball: str, remote_code_dir: str) -> str:
    return (
        "import pathlib, tarfile\n"
        f"dst = pathlib.Path({remote_code_dir!r})\n"
        "dst.mkdir(parents=True, exist_ok=True)\n"
        f"with tarfile.open({remote_tarball!r}, 'r:gz') as tf:\n"
        "    tf.extractall(dst)\n"
        "print('CODE_UNPACK_OK', str(dst), flush=True)\n"
    )


def run_colab_job(
    *,
    session: str,
    remote_cmd: str,
    out_dir: str | Path,
    gpu: str = "L4",
    fallback_gpu: str | Sequence[str] | None = None,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    stall_timeout_seconds: int = DEFAULT_STALL_TIMEOUT_SECONDS,
    poll_interval_seconds: int = DEFAULT_POLL_INTERVAL_SECONDS,
    max_cu_budget: float | None = None,
    hard_cumulative_cu_cap: float | None = None,
    startup_buffer_cu: float = DEFAULT_STARTUP_BUFFER_CU,
    min_cu: float = MIN_CU_BALANCE_GUARD,
    max_active_sessions: int = DEFAULT_MAX_ACTIVE_SESSIONS,
    allow_low_cu: bool = False,
    job_prefix: str = "/content/job/run",
    remote_code_dir: str = "/content/code",
    remote_tarball_path: str = "/content/job_code.tar.gz",
    extra_include_files: Sequence[str] = (),
    extra_include_dirs: Sequence[str] = (),
    remote_setup_script: str | None = None,
    simulable_mask_path: str | Path | None = None,
    simulable_mask_remote: str = "/content/pack/simulable_mask.npy",
    require_simulable_mask: bool = False,
    expected_n_molecules: int | None = None,
    static_packs: Sequence[Mapping[str, Any]] = (),
    upload_files: Sequence[tuple[str | Path, str]] = (),
    download_artifacts: Sequence[tuple[str, str | Path]] = (),
    sync_checkpoints_during_poll: bool = False,
    checkpoint_sync_paths: Sequence[tuple[str, str | Path]] | None = None,
    checkpoint_sync_interval_seconds: int = DEFAULT_CHECKPOINT_SYNC_INTERVAL_SECONDS,
    checkpoint_sync_fn: Callable[[str, Path], Any] | None = None,
    dry_run: bool = False,
    root: Path = ROOT,
    session_factory: Callable[..., Any] = ColabSession,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    exec_fn: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    monotonic_fn: Callable[[], float] | None = None,
    log: Callable[[str], None] = _default_log,
) -> dict[str, Any]:
    """Run a detached Colab GPU job with CU/timeout guards, static-pack pull, periodic sync, and download-on-error."""
    raw_timeout = int(timeout_seconds)
    is_long = raw_timeout > SHORT_COMMAND_MAX_TIMEOUT_SECONDS
    allow_long = raw_timeout > MAX_TIMEOUT_SECONDS
    if is_long:
        if max_cu_budget is None:
            raise ValueError(
                f"timeout_seconds={raw_timeout} (> {SHORT_COMMAND_MAX_TIMEOUT_SECONDS}s) requires "
                "explicit --max-cu-budget > 0 (refusing implicit default for >1h runs)"
            )
        eff_budget = float(max_cu_budget)
    else:
        eff_budget = float(max_cu_budget) if max_cu_budget is not None else DEFAULT_SHORT_MAX_CU_BUDGET

    stall_s = validate_stall_timeout_seconds(
        int(stall_timeout_seconds),
        allow_long_timeout=allow_long,
    )
    t_sec = validate_timeout_seconds(
        raw_timeout,
        allow_long_timeout=allow_long,
        max_cu_budget=eff_budget,
        stall_timeout_seconds=stall_s,
    )
    budget_chk = enforce_cu_budget(
        gpu,
        fallback_gpu,
        t_sec,
        eff_budget,
        allow_long_timeout=allow_long,
    )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ledger_path = out_path / "colab_cu_ledger.jsonl"

    cum_chk: dict[str, float] | None = None
    if hard_cumulative_cu_cap is not None:
        cum_chk = enforce_cumulative_cu_cap(
            ledger_path,
            float(budget_chk["worst_case_cu"]),
            float(hard_cumulative_cu_cap),
            startup_buffer_cu=float(startup_buffer_cu),
            default_gpu=gpu,
        )

    sim_mask_info = preflight_simulable_mask(
        simulable_mask_path,
        expected_n_molecules=expected_n_molecules,
        require_exists=require_simulable_mask,
    )

    tarball_local = out_path / Path(remote_tarball_path).name
    build_job_code_tarball(
        tarball_local,
        root=root,
        extra_include_files=extra_include_files,
        extra_include_dirs=extra_include_dirs,
    )

    gpus = [str(gpu).strip()]
    if fallback_gpu:
        extra_gpus = (
            [g.strip() for g in fallback_gpu.split(",") if g.strip()]
            if isinstance(fallback_gpu, str)
            else [str(g).strip() for g in fallback_gpu if str(g).strip()]
        )
        for g in extra_gpus:
            if g not in gpus:
                gpus.append(g)

    plan: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "session": str(session),
        "gpus": gpus,
        "timeout_seconds": t_sec,
        "stall_timeout_seconds": stall_s,
        "max_cu_budget": eff_budget,
        "budget_check": budget_chk,
        "cumulative_cu_check": cum_chk,
        "ledger_path": str(ledger_path),
        "tarball_path": str(tarball_local),
        "tarball_bytes": int(tarball_local.stat().st_size),
        "simulable_mask": sim_mask_info,
        "job_prefix": str(job_prefix),
        "remote_cmd": str(remote_cmd),
        "dry_run": bool(dry_run),
        "status": "ok",
    }
    if dry_run:
        log("DRY-RUN (0 CU): validated timeout/CU guards, cumulative ledger, simulable_mask preflight, and code tarball.")
        return plan

    meta_dir = out_path / "colab_meta"
    remote_log_path = f"{job_prefix}.log"
    local_log_path = out_path / f"{Path(job_prefix).name}.log"

    session_kwargs: dict[str, Any] = {
        "gpus": tuple(gpus),
        "min_cu": float(min_cu),
        "max_active_sessions": int(max_active_sessions),
        "allow_low_cu": bool(allow_low_cu),
        "max_cu_budget": eff_budget,
        "ledger_path": ledger_path,
        "log": log,
    }
    if run_cmd is not None:
        session_kwargs["run_cmd"] = run_cmd
    if exec_fn is not None:
        session_kwargs["exec_fn"] = exec_fn
    if sleep_fn is not None:
        session_kwargs["sleep_fn"] = sleep_fn
    if monotonic_fn is not None:
        session_kwargs["monotonic_fn"] = monotonic_fn

    try:
        with session_factory(session, meta_dir, **session_kwargs) as sess:
            allocated_gpu = str(getattr(sess, "allocated_gpu", None) or gpu)
            plan["allocated_gpu"] = allocated_gpu

            sess.upload_file_chunked(tarball_local, remote_tarball_path)
            setup_py = remote_setup_script or _default_unpack_script(remote_tarball_path, remote_code_dir)
            sess.exec_python(setup_py, remote_timeout=300, local_timeout=360)

            static_pack_results: list[dict[str, Any]] = []
            for sp in static_packs:
                sp_res = sess.pull_static_pack_remote(
                    str(sp["remote_dir"]),
                    expected_sha256=sp.get("expected_sha256"),
                    kaggle_dataset=sp.get("kaggle_dataset"),
                    gdrive_id=sp.get("gdrive_id"),
                    gdrive_mounted_path=sp.get("gdrive_mounted_path"),
                    local_pack_dir=sp.get("local_pack_dir"),
                    fallback_to_upload=bool(sp.get("fallback_to_upload", True)),
                )
                static_pack_results.append(sp_res)
            plan["static_pack_results"] = static_pack_results

            if sim_mask_info.get("present") and simulable_mask_path is not None:
                sess.upload_file_chunked(Path(simulable_mask_path), simulable_mask_remote)

            for lp, rp in upload_files:
                sess.upload_file_chunked(Path(lp), str(rp))

            sess.launch_detached(remote_cmd, job_prefix=job_prefix)

            poll_err: BaseException | None = None
            poll_res: dict[str, Any] | None = None
            downloaded: list[str] = []
            download_errors: list[str] = []
            log_downloaded = False

            try:
                poll_res = sess.poll_remote_job(
                    job_prefix=job_prefix,
                    timeout_seconds=t_sec,
                    stall_timeout_seconds=stall_s,
                    poll_interval_seconds=int(poll_interval_seconds),
                    allow_long_timeout=allow_long,
                    max_cu_budget=eff_budget,
                    sync_checkpoints_during_poll=bool(sync_checkpoints_during_poll),
                    checkpoint_sync_paths=checkpoint_sync_paths,
                    checkpoint_sync_interval_seconds=int(checkpoint_sync_interval_seconds),
                    checkpoint_sync_fn=checkpoint_sync_fn,
                )
            except BaseException as exc:
                poll_err = exc
                log(f"Remote job poll interrupted/failed ({exc}); downloading remote log & artifacts before stopping VM...")
            finally:
                # ALWAYS download remote log + requested artifacts INSIDE `with ColabSession(...)`!
                try:
                    sess.download_file_chunked(remote_log_path, local_log_path)
                    log_downloaded = True
                except Exception as exc:  # noqa: BLE001
                    download_errors.append(f"{remote_log_path}: {exc}")
                    log(f"Warning: could not download remote log {remote_log_path}: {exc}")

                for remote_art, local_art in download_artifacts:
                    try:
                        sess.download_file_chunked(str(remote_art), Path(local_art))
                        downloaded.append(str(remote_art))
                    except Exception as exc:  # noqa: BLE001
                        download_errors.append(f"{remote_art}: {exc}")
                        log(f"Warning: could not download artifact {remote_art}: {exc}")

            plan["poll_result"] = poll_res
            plan["log_downloaded"] = log_downloaded
            plan["local_log_path"] = str(local_log_path) if log_downloaded else None
            plan["downloaded_artifacts"] = downloaded
            plan["download_errors"] = download_errors
            plan["status"] = "download_error" if download_errors else "ok"
            if poll_err is not None:
                raise poll_err
            return plan
    finally:
        force_stop_session(session, meta_dir, run_cmd=run_cmd)


# --------------------------------------------------------------------------------------------- CLI


def _parse_pair_arg(spec: str) -> tuple[str, str]:
    if ":" not in spec:
        raise ValueError(f"Expected SRC:DST pair, got {spec!r}")
    src, dst = spec.split(":", 1)
    if not src.strip() or not dst.strip():
        raise ValueError(f"Both sides of SRC:DST must be non-empty, got {spec!r}")
    return src.strip(), dst.strip()


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Shared Google Colab training/scoring job runner (supports 3-4h runs, static-pack pull, periodic checkpoint sync, download-on-error)."
    )
    ap.add_argument("-s", "--session", required=True, type=str, help="Named Colab session (`-s <name>`).")
    ap.add_argument("--remote-cmd", required=True, type=str, help="Remote shell command to launch detached on Colab.")
    ap.add_argument("--out-dir", required=True, type=Path, help="Local output directory for logs, ledger, and artifacts.")
    ap.add_argument("--gpu", type=str, default="L4", help="Primary Colab GPU type (default: L4).")
    ap.add_argument("--fallback-gpu", type=str, default="", help="Optional comma-separated fallback GPU(s).")
    ap.add_argument("--timeout-seconds", type=int, default=DEFAULT_TIMEOUT_SECONDS, help=f"Hard wall-clock timeout in [60, {MAX_LONG_TIMEOUT_SECONDS}].")
    ap.add_argument("--stall-timeout-seconds", type=int, default=DEFAULT_STALL_TIMEOUT_SECONDS, help="Stall watchdog timeout in seconds.")
    ap.add_argument("--poll-interval-seconds", type=int, default=DEFAULT_POLL_INTERVAL_SECONDS)
    ap.add_argument("--max-cu-budget", type=float, default=None, help="Per-segment worst-case CU budget (REQUIRED > 0 for timeouts > 3600s; defaults to 12.0 for <= 3600s).")
    ap.add_argument("--hard-cumulative-cu-cap", type=float, default=None, help="Optional cumulative CU cap across prior + current segments.")
    ap.add_argument("--min-cu", type=float, default=MIN_CU_BALANCE_GUARD)
    ap.add_argument("--max-active-sessions", type=int, default=DEFAULT_MAX_ACTIVE_SESSIONS)
    ap.add_argument("--allow-low-cu", action="store_true")
    ap.add_argument("--job-prefix", type=str, default="/content/job/run")
    ap.add_argument("--extra-include-file", action="append", default=[], help="Extra repo-relative file to include in code tarball.")
    ap.add_argument("--extra-include-dir", action="append", default=[], help="Extra repo-relative dir to include in code tarball.")
    ap.add_argument("--simulable-mask", type=Path, default=None, help="Optional local simulable_mask.npy to validate & upload.")
    ap.add_argument("--require-simulable-mask", action="store_true")
    ap.add_argument("--upload", action="append", default=[], help="Upload LOCAL:REMOTE file pair (repeatable).")
    ap.add_argument("--download", action="append", default=[], help="Download REMOTE:LOCAL artifact pair (repeatable).")
    ap.add_argument("--sync-checkpoints", action="store_true", help="Enable periodic mid-run checkpoint sync during poll.")
    ap.add_argument("--checkpoint-sync-interval-seconds", type=int, default=DEFAULT_CHECKPOINT_SYNC_INTERVAL_SECONDS)
    ap.add_argument("--checkpoint-sync-pair", action="append", default=[], help="Mid-run sync REMOTE:LOCAL pair (repeatable).")
    ap.add_argument("--dry-run", action="store_true", help="Validate guards, preflight, and code tarball at 0 CU.")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    uploads = [(Path(a), b) for a, b in (_parse_pair_arg(x) for x in args.upload)]
    downloads = [(a, Path(b)) for a, b in (_parse_pair_arg(x) for x in args.download)]
    ckpt_pairs = [(a, Path(b)) for a, b in (_parse_pair_arg(x) for x in args.checkpoint_sync_pair)]
    res = run_colab_job(
        session=args.session,
        remote_cmd=args.remote_cmd,
        out_dir=args.out_dir,
        gpu=args.gpu,
        fallback_gpu=args.fallback_gpu or None,
        timeout_seconds=int(args.timeout_seconds),
        stall_timeout_seconds=int(args.stall_timeout_seconds),
        poll_interval_seconds=int(args.poll_interval_seconds),
        max_cu_budget=args.max_cu_budget,
        hard_cumulative_cu_cap=args.hard_cumulative_cu_cap,
        min_cu=float(args.min_cu),
        max_active_sessions=int(args.max_active_sessions),
        allow_low_cu=bool(args.allow_low_cu),
        job_prefix=args.job_prefix,
        extra_include_files=args.extra_include_file,
        extra_include_dirs=args.extra_include_dir,
        simulable_mask_path=args.simulable_mask,
        require_simulable_mask=bool(args.require_simulable_mask),
        upload_files=uploads,
        download_artifacts=downloads,
        sync_checkpoints_during_poll=bool(args.sync_checkpoints),
        checkpoint_sync_paths=ckpt_pairs or None,
        checkpoint_sync_interval_seconds=int(args.checkpoint_sync_interval_seconds),
        dry_run=bool(args.dry_run),
    )
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0 if res.get("status") == "ok" and not res.get("download_errors") else 1


if __name__ == "__main__":
    sys.exit(main())
