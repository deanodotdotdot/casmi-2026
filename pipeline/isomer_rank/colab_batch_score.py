"""Reusable Colab GPU & local batch neural scorer for bulk novel/generated candidates (`colab_batch_score/v1`).

Scores arbitrary `(molecule_id, key, smiles)` candidate tables (such as Track 2 generated regioisomers or
virtual natural products with 10k–100k+ novel SMILES) through the active `wave_d_s4` neural stack on
Google Colab GPU (`L4` preferred, `T4,A100` fallback) OR locally (`--device cpu/cuda`), with exact
CPU/GPU FP32 numerical parity (`allow_tf32=False`, `bf16=False`, `strip_stereo=False`).

Selectable neural scorers (`--scorers`):
  - `ens4`       4-checkpoint contrastive ranker (`A_ema`, `B_ema`, `sim67`, `final30B`; `formate_equal`, `zscore_mean`)
  - `glacier_v2` timsTOF pos+neg routed GLACIER v2 (`hybrid`, scope `all`, `entropy_weight=0.5`, `merge204060`/`35ev`)
  - `flare_v1`   FLARE v1 MaxSim (`combined`, `legacy` adduct weights, `strip_stereo=False`)
  - `flare_v2`   FLARE v2 EMA MaxSim (`combined`, `formate_equal` adduct weights, `strip_stereo=False`)
  - `iceberg`    ICEBERG 2.1 timsTOF backfill (`hybrid`, `entropy_weight=0.5`, Na/K-only backfill by default)

Modes (`--mode`):
  - `plan`   0-CU local dry run (NEVER invokes `colab` CLI): validates inputs, CASMI lock, checkpoints,
             chunked upload sizes, CU budget across primary + all fallback GPUs, and prints JSON plan.
  - `local`  Runs the exact scoring worker locally on CPU or CUDA with `configure_worker_threads`.
  - `colab`  Coordinator-only GPU run: checks `colab usage` (>800 CU guard) & `colab sessions`,
             enforces `--max-cu-budget` across all fallback GPUs and hard timeout <= 3300s, uploads via
             4-way parallel 24 MB chunks with SHA-256 checks, runs detached with `nvidia-smi` heartbeats
             and stall detection, downloads verified `<out>/scores.parquet` + `<out>/scores.record.json`,
             appends `cu_ledger.jsonl`, and unconditionally executes `colab stop -s <session>` in `finally:`.

STRICT CASMI LOCK:
  Refuses any CASMI dataset or CASMI spectra path with `PermissionError` unless BOTH `--casmi-locked`
  AND a verified `--reviewer-pass-record` file with explicit `PASS` verdict are provided.

Zero imports from `pipeline.results.*` or `legacy-pipeline` — safe for offline Colab & Kaggle bundles.
"""
from __future__ import annotations

import argparse
import concurrent.futures
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import colab_client as CC  # noqa: E402
from pipeline import config as CFG  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.threading_guard import available_cpus, configure_worker_threads  # noqa: E402

SCHEMA_VERSION = "colab_batch_score/v1"
VALID_SCORERS: tuple[str, ...] = ("ens4", "glacier_v2", "flare_v1", "flare_v2", "iceberg")
DEFAULT_SCORERS: tuple[str, ...] = VALID_SCORERS
VALID_MODES: tuple[str, ...] = ("plan", "local", "colab")

COLAB_BIN = CC.COLAB_BIN
DEFAULT_PROFILE = "wave_d_s4"
DEFAULT_GPU = "L4"
DEFAULT_FALLBACK_GPU = "T4,A100"
DEFAULT_TIMEOUT_SECONDS = CC.DEFAULT_TIMEOUT_SECONDS
MAX_TIMEOUT_SECONDS = CC.MAX_TIMEOUT_SECONDS
DEFAULT_MAX_CU_BUDGET = 25.0
MIN_CU_BALANCE_GUARD = CC.MIN_CU_BALANCE_GUARD
DEFAULT_MAX_ACTIVE_SESSIONS = CC.DEFAULT_MAX_ACTIVE_SESSIONS
DEFAULT_CHUNK_MB = CC.DEFAULT_CHUNK_MB
DEFAULT_TRANSFER_WORKERS = CC.DEFAULT_TRANSFER_WORKERS
DEFAULT_STALL_TIMEOUT_SECONDS = CC.DEFAULT_STALL_TIMEOUT_SECONDS
DEFAULT_HEARTBEAT_IDLE_SECONDS = CC.DEFAULT_HEARTBEAT_IDLE_SECONDS
REMOTE_ROOT = "/content/batch_score"

T4_VRAM_THRESHOLD_GB = 18.0
T4_RAM_THRESHOLD_GB = 24.0
T4_MAX_GLACIER_BATCH = 24
T4_MAX_FLARE_BATCH = 128
T4_MAX_ICEBERG_BATCH = 16
T4_MAX_WORKERS = 2

APPROX_CU_PER_HR: dict[str, float] = CC.APPROX_CU_PER_HR

ENS4_COL_MAP: dict[str, str] = {
    "ranker_v2_v2_A_best_ema.pt": "cos_A_ema",
    "ranker_v2_v2_B_best_ema.pt": "cos_B_ema",
    "sim67.pt": "cos_sim67",
    "final30B.pt": "cos_final30B",
}

REQUIRED_CANDIDATE_COLS: tuple[str, ...] = ("molecule_id", "key", "smiles")

BUNDLE_INCLUDE_FILES: tuple[str, ...] = CC.BUNDLE_INCLUDE_FILES
BUNDLE_INCLUDE_DIRS: tuple[str, ...] = CC.BUNDLE_INCLUDE_DIRS
BUNDLE_SKIP_DIRS: frozenset[str] = CC.BUNDLE_SKIP_DIRS
BUNDLE_SKIP_SUFFIXES: frozenset[str] = CC.BUNDLE_SKIP_SUFFIXES

# Re-exported Colab primitives from pipeline.colab_client
sha256_file = CC.sha256_file
validate_timeout_seconds = CC.validate_timeout_seconds
validate_stall_timeout_seconds = CC.validate_stall_timeout_seconds
compute_cu_budget_check = CC.compute_cu_budget_check
enforce_cu_budget = CC.enforce_cu_budget
parse_colab_usage = CC.parse_colab_usage
enforce_min_cu_balance = CC.enforce_min_cu_balance
enforce_max_active_sessions = CC.enforce_max_active_sessions
_parse_poll_output = CC._parse_poll_output
_parse_gpu_util_pct = CC._parse_gpu_util_pct
append_cu_ledger = CC.append_cu_ledger
session_config_path = CC.session_config_path
build_colab_cmd = CC.build_colab_cmd
build_usage_cmd = CC.build_usage_cmd
build_sessions_cmd = CC.build_sessions_cmd
build_new_cmd = CC.build_new_cmd
build_upload_cmd = CC.build_upload_cmd
build_exec_file_cmd = CC.build_exec_file_cmd
build_download_cmd = CC.build_download_cmd
build_stop_cmd = CC.build_stop_cmd
split_file_chunks = CC.split_file_chunks
reassemble_chunks = CC.reassemble_chunks
_run_cmd = CC._run_cmd

_VERDICT_LINE_RE = re.compile(
    r"(?:verdict|status|result)[*_`\"']*\s*[:=]\s*[*_`\"']*\b(PASS|BLOCKED|FAIL)\b",
    re.IGNORECASE,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _atomic_write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_write_parquet(path: Path, df: Any) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), tmp, compression="zstd")
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _check_not_readonly_inputs(target: Path) -> None:
    if INPUTS.resolve() != OUT.resolve():
        try:
            target.resolve().relative_to(INPUTS.resolve())
        except ValueError:
            return
        raise PermissionError(f"refusing to write inside shared read-only INPUTS from worktree: {target}")


# --------------------------------------------------------------------------------------------- safety & parity guards


def parse_scorers(raw: str | Sequence[str]) -> tuple[str, ...]:
    """Validate and deduplicate requested scorer subset in canonical order."""
    items = [x.strip() for x in raw.split(",") if x.strip()] if isinstance(raw, str) else [str(x).strip() for x in raw if str(x).strip()]
    if not items:
        raise ValueError(f"--scorers must name at least one of {VALID_SCORERS}")
    unknown = [x for x in items if x not in VALID_SCORERS]
    if unknown:
        raise ValueError(f"unknown scorer(s) {unknown!r}; valid: {VALID_SCORERS}")
    seen: list[str] = []
    for s in items:
        if s not in seen:
            seen.append(s)
    return tuple(seen)


def enforce_casmi_lock(
    dataset: str | None = None,
    spectra_path: str | Path | None = None,
    candidates_path: str | Path | None = None,
    *,
    casmi_locked: bool = False,
    reviewer_pass_record: str | Path | None = None,
) -> None:
    """Hard CASMI lock: refuse any CASMI dataset, spectra, or candidates path without `--casmi-locked` + explicit PASS record."""
    hits: list[str] = []
    if dataset and "casmi" in str(dataset).lower():
        hits.append(str(dataset))
    for path_arg in (candidates_path, spectra_path):
        if path_arg is None:
            continue
        raw_s = str(path_arg)
        res_s = str(Path(path_arg).expanduser().resolve())
        if "casmi" in raw_s.lower():
            hits.append(raw_s)
        elif "casmi" in res_s.lower():
            hits.append(res_s)
    if not hits:
        return

    rec_path = Path(reviewer_pass_record) if reviewer_pass_record is not None else None
    try:
        from pipeline.evaluation.judge import enforce_casmi_guard

        enforce_casmi_guard(hits, casmi_locked=bool(casmi_locked), reviewer_pass_record=rec_path)
        return
    except ImportError:
        pass

    # Standalone fallback (exact parity with judge.enforce_casmi_guard)
    if not casmi_locked:
        raise PermissionError(
            "STRICT CASMI LOCK: refusing to score CASMI dataset/spectra/candidates without --casmi-locked "
            "AND --reviewer-pass-record <path>."
        )
    if rec_path is None or not rec_path.is_file():
        raise PermissionError(
            f"STRICT CASMI LOCK: --reviewer-pass-record must point to an existing file (got {rec_path!r})."
        )
    text = rec_path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        raise PermissionError(f"STRICT CASMI LOCK: --reviewer-pass-record {rec_path} is empty/whitespace.")
    verdicts = [m.group(1).upper() for m in _VERDICT_LINE_RE.finditer(text)]
    if verdicts:
        if verdicts[-1] != "PASS":
            raise PermissionError(
                f"STRICT CASMI LOCK: --reviewer-pass-record final verdict is {verdicts[-1]!r}, not 'PASS'."
            )
    elif not re.search(r"\bPASS\b", text) or re.search(r"\b(?:BLOCKED|FAIL)\b", text, re.IGNORECASE):
        raise PermissionError(
            f"STRICT CASMI LOCK: --reviewer-pass-record {rec_path} must contain an explicit PASS verdict."
        )


def disable_tf32() -> dict[str, bool]:
    """Explicitly disable CUDA matmul and cuDNN TF32 for exact CPU/GPU FP32 parity (COLAB_OPERATIONS.md §4.5)."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return {
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
    }


def _detect_host_ram_gb() -> float | None:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    try:
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                return round(kb / (1024.0 * 1024.0), 2)
    except Exception:
        return None
    return None


def _detect_gpu_info(device: str = "auto") -> dict[str, Any]:
    info: dict[str, Any] = {
        "cuda_available": False,
        "device_count": 0,
        "device_name": None,
        "vram_gb": None,
        "host_ram_gb": _detect_host_ram_gb(),
        "requested_device": str(device),
    }
    try:
        import torch
    except ImportError:
        return info
    if torch.cuda.is_available() and device != "cpu":
        idx = 0
        if str(device).startswith("cuda:"):
            try:
                idx = int(str(device).split(":", 1)[1])
            except ValueError:
                idx = 0
        props = torch.cuda.get_device_properties(idx)
        info["cuda_available"] = True
        info["device_count"] = int(torch.cuda.device_count())
        info["device_name"] = str(props.name)
        info["vram_gb"] = round(float(props.total_memory) / (1024.0**3), 2)
    return info


def detect_and_clamp_runtime_limits(
    *,
    glacier_batch_size: int = 64,
    flare_mol_batch_size: int = 256,
    iceberg_batch_size: int | None = None,
    processes: int | None = None,
    gpu_vram_gb: float | None = None,
    host_ram_gb: float | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    """Clamp batch sizes & workers on T4 / low-RAM VMs (`< 18 GB VRAM` or `< 24 GB RAM`) and enforce bf16=False, TF32=False."""
    gpu_info = _detect_gpu_info(device=device) if (gpu_vram_gb is None or host_ram_gb is None) else {}
    vram = float(gpu_vram_gb) if gpu_vram_gb is not None else gpu_info.get("vram_gb")
    ram = float(host_ram_gb) if host_ram_gb is not None else gpu_info.get("host_ram_gb")
    eff_procs = int(processes) if (processes is not None and int(processes) >= 1) else min(8, available_cpus())
    eff_gl_bs = max(1, int(glacier_batch_size))
    eff_fl_bs = max(1, int(flare_mol_batch_size))
    eff_ic_bs = max(1, int(iceberg_batch_size)) if iceberg_batch_size is not None else 32

    low_vram = (vram is not None) and (float(vram) < T4_VRAM_THRESHOLD_GB)
    low_ram = (ram is not None) and (float(ram) < T4_RAM_THRESHOLD_GB)
    clamped_for_t4 = bool(low_vram or low_ram)

    if clamped_for_t4:
        eff_gl_bs = min(eff_gl_bs, T4_MAX_GLACIER_BATCH)
        eff_fl_bs = min(eff_fl_bs, T4_MAX_FLARE_BATCH)
        eff_ic_bs = min(eff_ic_bs, T4_MAX_ICEBERG_BATCH)
        eff_procs = min(eff_procs, T4_MAX_WORKERS)

    return {
        "gpu_vram_gb": vram,
        "host_ram_gb": ram,
        "clamped_for_t4": clamped_for_t4,
        "glacier_batch_size": eff_gl_bs,
        "flare_mol_batch_size": eff_fl_bs,
        "iceberg_batch_size": eff_ic_bs,
        "processes": max(1, eff_procs),
        "bf16_enabled": False,
        "allow_tf32": False,
    }


# --------------------------------------------------------------------------------------------- Colab CLI & chunked I/O (via colab_client)


def build_code_bundle(bundle_path: Path) -> Path:
    """Create a self-contained minimal tar.gz containing ONLY `clean/` + core `pipeline/` runtime modules."""
    return CC.build_code_tarball(
        bundle_path,
        root=ROOT,
        include_files=BUNDLE_INCLUDE_FILES,
        include_dirs=BUNDLE_INCLUDE_DIRS,
        skip_dirs=BUNDLE_SKIP_DIRS,
        skip_suffixes=BUNDLE_SKIP_SUFFIXES,
    )


def _run_cmd_retry(
    cmd: list[str],
    *,
    timeout: int = 300,
    retries: int = 3,
    backoff_s: float = 4.0,
) -> subprocess.CompletedProcess[str]:
    return CC._run_cmd_retry(cmd, timeout=timeout, retries=retries, backoff_s=backoff_s, run_cmd=_run_cmd, sleep_fn=time.sleep, log=log)


def _exec_python(
    session: str,
    code: str,
    config: Path,
    *,
    remote_timeout: int = 90,
    local_timeout: int = 120,
    retries: int = 3,
    backoff_s: float = 10.0,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Execute Python code on Colab via `colab --config <cfg> exec -s <session> -f <tmp.py>` with 3-attempt retry."""
    return CC.exec_python(
        session,
        code,
        config,
        remote_timeout=remote_timeout,
        local_timeout=local_timeout,
        retries=retries,
        backoff_s=backoff_s,
        check=check,
        run_cmd=_run_cmd,
        sleep_fn=time.sleep,
        log=log,
    )


def upload_file_chunked(
    session: str,
    local_path: Path,
    remote_path: str,
    config: Path,
    *,
    chunk_mb: int = DEFAULT_CHUNK_MB,
    retries: int = 3,
    workers: int = DEFAULT_TRANSFER_WORKERS,
) -> None:
    """Upload `local_path` to `remote_path` via 4-way parallel <= `chunk_mb` MB chunks + remote SHA-256 verification."""
    CC.upload_file_chunked(
        session,
        local_path,
        remote_path,
        config,
        chunk_mb=chunk_mb,
        retries=retries,
        workers=workers,
        run_cmd=_run_cmd,
        exec_fn=_exec_python,
        sleep_fn=time.sleep,
        log=log,
    )


def download_file_chunked(
    session: str,
    remote_path: str,
    local_path: Path,
    config: Path,
    *,
    chunk_mb: int = DEFAULT_CHUNK_MB,
    retries: int = 3,
    workers: int = DEFAULT_TRANSFER_WORKERS,
) -> str:
    """Download `remote_path` to `local_path` via 4-way parallel <= `chunk_mb` MB chunks + local SHA-256 verification."""
    return CC.download_file_chunked(
        session,
        remote_path,
        local_path,
        config,
        chunk_mb=chunk_mb,
        retries=retries,
        workers=workers,
        run_cmd=_run_cmd,
        exec_fn=_exec_python,
        sleep_fn=time.sleep,
        log=log,
    )


# --------------------------------------------------------------------------------------------- asset resolution


def resolve_spectra_path(
    spectra: str | Path | None = None,
    dataset: str | None = None,
    *,
    view: str = "up_to_3_spectra",
    casmi_locked: bool = False,
    reviewer_pass_record: str | Path | None = None,
) -> Path:
    """Resolve input spectra parquet path from explicit `--spectra` or `--dataset` (strictly enforcing CASMI lock!)."""
    if spectra is not None and dataset is not None:
        raise ValueError("pass either --spectra or --dataset, not both")
    if spectra is None and dataset is None:
        raise ValueError("one of --spectra or --dataset is required")

    enforce_casmi_lock(
        dataset=dataset,
        spectra_path=spectra,
        casmi_locked=casmi_locked,
        reviewer_pass_record=reviewer_pass_record,
    )

    if spectra is not None:
        p = Path(spectra).expanduser().resolve()
        enforce_casmi_lock(
            dataset=None,
            spectra_path=p,
            casmi_locked=casmi_locked,
            reviewer_pass_record=reviewer_pass_record,
        )
        if not p.is_file():
            raise FileNotFoundError(f"spectra parquet not found: {p}")
        return p

    assert dataset is not None
    # Prefer cleaned evaluation_runs spectra (exact parity with dev04_cube & live runs), else catalog query file
    cleaned = INPUTS / "evaluation_runs" / dataset / view / "spectra" / "spectra.parquet"
    if cleaned.is_file():
        enforce_casmi_lock(
            dataset=dataset,
            spectra_path=cleaned,
            casmi_locked=casmi_locked,
            reviewer_pass_record=reviewer_pass_record,
        )
        return cleaned
    from pipeline.evaluation import catalog

    q = catalog.query_path(dataset, view=view)
    enforce_casmi_lock(
        dataset=dataset,
        spectra_path=q,
        casmi_locked=casmi_locked,
        reviewer_pass_record=reviewer_pass_record,
    )
    if not q.is_file():
        raise FileNotFoundError(f"spectra parquet for dataset {dataset!r} not found: {q}")
    return q


def _remote_ckpt_path(role_key: str, local_path: Path) -> str:
    return f"{REMOTE_ROOT}/checkpoints/{role_key}/{Path(local_path).name}"


def resolve_stack_assets(
    profile_name: str = DEFAULT_PROFILE,
    scorers_sel: Sequence[str] = DEFAULT_SCORERS,
    *,
    ranker_ckpts: Sequence[str | Path] | None = None,
    ranker_dir: str | Path | None = None,
    glacier_pos_ckpt: str | Path | None = None,
    glacier_neg_ckpt: str | Path | None = None,
    flare_v1_ckpt: str | Path | None = None,
    flare_v2_ckpt: str | Path | None = None,
    iceberg_ckpt: str | Path | None = None,
    iceberg_mode: str | None = None,
) -> dict[str, Any]:
    """Resolve profile options and checkpoint paths for the requested neural scorer subset."""
    from pipeline.isomer_rank import combiner, scorers as rk_scorers, weights as rk_weights

    pcfg = CFG.PipelineConfig.from_profile(profile_name)
    sel = set(parse_scorers(scorers_sel))
    checkpoints: dict[str, Path] = {}
    remote_checkpoints: dict[str, str] = {}

    # Always resolve the profile's weight set (even when explicit --ranker-ckpts are supplied,
    # e.g. in remote Colab execution) so adduct_weights, pooling, ranker_combine, and overrides stay exact!
    w_choice = pcfg.weights if pcfg.weights is not None else rk_weights.DEFAULT
    w_dict: dict[str, Any] = {}
    if w_choice and not combiner.is_file(w_choice):
        w_dict = combiner.resolve(w_choice)

    if pcfg.adduct_weights is not None:
        ens_adduct_weights: Any = str(pcfg.adduct_weights)
    elif w_dict.get("adduct_weights_table") is not None:
        ens_adduct_weights = w_dict["adduct_weights_table"]
    else:
        ens_adduct_weights = str(w_dict.get("adduct_weights") or "legacy")

    ens_pooling = rk_scorers.check_pooling(
        str(pcfg.pooling) if pcfg.pooling is not None else str(w_dict.get("pooling") or rk_scorers.POOLING_BEFORE)
    )
    ens_combine = rk_scorers.check_ranker_combine(
        str(pcfg.ranker_combine) if pcfg.ranker_combine is not None else str(w_dict.get("ranker_combine") or "mean")
    )
    raw_rk_ov = (
        pcfg.ranker_instrument_override
        if pcfg.ranker_instrument_override is not None
        else w_dict.get("ranker_instrument_override")
    )
    ens_instrument_override = str(raw_rk_ov).strip() if raw_rk_ov else None
    if ens_instrument_override is not None and ens_instrument_override not in CFG.INSTRUMENT_OVERRIDES:
        raise ValueError(
            f"profile {profile_name!r}: ranker_instrument_override {ens_instrument_override!r} must be one of {CFG.INSTRUMENT_OVERRIDES}"
        )

    # 1. Contrastive ranker ensemble (`ens4`)
    ens_files: list[Path] = []
    if "ens4" in sel:
        if ens_combine not in ("mean", "zscore_mean"):
            raise ValueError(
                f"profile {profile_name!r} uses ranker_combine={ens_combine!r}, which colab_batch_score does not "
                "support (supported: ('mean', 'zscore_mean')); refusing upfront before scoring or GPU allocation."
            )
        if ranker_ckpts:
            ens_files = [Path(p).expanduser().resolve() for p in ranker_ckpts]
        else:
            r_files = list(w_dict.get("ranker_files") or ())
            if not r_files and w_dict.get("ranker_file"):
                r_files = [str(w_dict["ranker_file"])]
            if not r_files:
                raise ValueError(f"profile {profile_name!r} weight set {w_choice!r} does not define ranker_files")
            folder = Path(ranker_dir).expanduser().resolve() if ranker_dir is not None else None
            ens_files = [rk_scorers.resolve_ranker_checkpoint(fn, folder=folder).resolve() for fn in r_files]
        for idx, fp in enumerate(ens_files):
            if not fp.is_file():
                raise FileNotFoundError(f"ranker checkpoint missing: {fp}")
            role_key = f"ens4_{idx}"
            checkpoints[role_key] = fp
            remote_checkpoints[role_key] = _remote_ckpt_path(role_key, fp)

    # 2. GLACIER v2 pos + neg
    g_pos: Path | None = None
    g_neg: Path | None = None
    if "glacier_v2" in sel:
        if str(pcfg.glacier_pos_mode) != "mh":
            raise ValueError(
                f"profile {profile_name!r} uses glacier_pos_mode={pcfg.glacier_pos_mode!r}; "
                "colab_batch_score currently supports glacier_pos_mode='mh' (refusing upfront before GPU allocation)."
            )
        g_pos_raw = glacier_pos_ckpt or pcfg.glacier_pos_checkpoint
        g_neg_raw = glacier_neg_ckpt or pcfg.glacier_neg_checkpoint
        if not g_pos_raw or not g_neg_raw:
            raise ValueError("glacier_v2 scorer requires both glacier_pos_checkpoint and glacier_neg_checkpoint")
        g_pos = Path(g_pos_raw).expanduser().resolve()
        g_neg = Path(g_neg_raw).expanduser().resolve()
        for lbl, fp in (("glacier_v2_pos", g_pos), ("glacier_v2_neg", g_neg)):
            if not fp.is_file():
                raise FileNotFoundError(f"{lbl} checkpoint missing: {fp}")
            checkpoints[lbl] = fp
            remote_checkpoints[lbl] = _remote_ckpt_path(lbl, fp)

    # 3. FLARE v1 & FLARE v2
    fl1: Path | None = None
    fl2: Path | None = None
    if "flare_v1" in sel:
        fl1_raw = flare_v1_ckpt or pcfg.flare_checkpoint
        if not fl1_raw:
            raise ValueError("flare_v1 scorer requires flare_checkpoint")
        fl1 = Path(fl1_raw).expanduser().resolve()
        if not fl1.is_file():
            raise FileNotFoundError(f"flare_v1 checkpoint missing: {fl1}")
        checkpoints["flare_v1"] = fl1
        remote_checkpoints["flare_v1"] = _remote_ckpt_path("flare_v1", fl1)
    if "flare_v2" in sel:
        fl2_raw = flare_v2_ckpt or pcfg.flare_v2_checkpoint
        if not fl2_raw:
            raise ValueError("flare_v2 scorer requires flare_v2_checkpoint")
        fl2 = Path(fl2_raw).expanduser().resolve()
        if not fl2.is_file():
            raise FileNotFoundError(f"flare_v2 checkpoint missing: {fl2}")
        checkpoints["flare_v2"] = fl2
        remote_checkpoints["flare_v2"] = _remote_ckpt_path("flare_v2", fl2)

    from pipeline.isomer_rank.contrastive import lse_v1_params

    mp = lse_v1_params(getattr(pcfg, "multispec_pool_mode", "linear"))
    fl1_aw = mp["adduct_weights"] if mp["active"] else (
        pcfg.flare_adduct_weights if pcfg.flare_adduct_weights is not None else ens_adduct_weights
    )
    fl2_aw = mp["adduct_weights"] if mp["active"] else (
        pcfg.flare_v2_adduct_weights if pcfg.flare_v2_adduct_weights is not None else fl1_aw
    )
    if mp["active"]:
        ens_adduct_weights = mp["adduct_weights"]
    fl_inst_ov = str(pcfg.flare_instrument_override).strip() if pcfg.flare_instrument_override else None
    if fl_inst_ov is not None and fl_inst_ov not in CFG.FLARE_INSTRUMENTS:
        raise ValueError(
            f"profile {profile_name!r}: flare_instrument_override {fl_inst_ov!r} must be one of {CFG.FLARE_INSTRUMENTS}"
        )

    # 4. ICEBERG 2.1 timsTOF
    ice: Path | None = None
    if "iceberg" in sel:
        ice_raw = iceberg_ckpt or pcfg.iceberg_checkpoint
        if not ice_raw:
            raise ValueError("iceberg scorer requires iceberg_checkpoint")
        ice = Path(ice_raw).expanduser().resolve()
        if not ice.is_file():
            raise FileNotFoundError(f"iceberg checkpoint missing: {ice}")
        checkpoints["iceberg"] = ice
        remote_checkpoints["iceberg"] = _remote_ckpt_path("iceberg", ice)

    return {
        "profile": profile_name,
        "pcfg": pcfg,
        "scorers": parse_scorers(scorers_sel),
        "checkpoints": checkpoints,
        "remote_checkpoints": remote_checkpoints,
        "ens4": {
            "files": ens_files,
            "adduct_weights": ens_adduct_weights,
            "pooling": ens_pooling,
            "lse_tau": mp["ens4_tau"],
            "ranker_combine": ens_combine,
            "instrument_override": ens_instrument_override,
            "strip_stereo": False,
        },
        "glacier_v2": {
            "pos_checkpoint": g_pos,
            "pos_instrument": str(pcfg.glacier_pos_instrument),
            "pos_mode": str(pcfg.glacier_pos_mode),
            "neg_checkpoint": g_neg,
            "neg_instrument": str(pcfg.glacier_neg_instrument),
            "neg_mode": str(pcfg.glacier_neg_mode),
            "neg_null_energy": str(pcfg.glacier_neg_null_energy),
            "energy_match": bool(pcfg.glacier_energy_match),
            "null_energy": str(pcfg.glacier_null_energy),
            "merge_mode": str(pcfg.glacier_merge_mode),
            "metric": str(pcfg.glacier_metric),
            "metric_scope": str(pcfg.glacier_metric_scope),
            "entropy_weight": float(pcfg.glacier_entropy_weight),
            "batch_size": int(pcfg.glacier_batch_size or 64),
            "ion_loss_mode": str(pcfg.glacier_ion_loss_mode),
        },
        "flare": {
            "v1_checkpoint": fl1,
            "v1_adduct_weights": fl1_aw,
            "v1_lse_tau": mp["flare_v1_tau"],
            "v2_checkpoint": fl2,
            "v2_adduct_weights": fl2_aw,
            "v2_lse_tau": mp["flare_v2_tau"],
            "pooling": ens_pooling,
            "mode": str(pcfg.flare_mode or "combined"),
            "strip_stereo": bool(pcfg.flare_strip_stereo),
            "instrument_override": fl_inst_ov,
        },
        "iceberg": {
            "checkpoint": ice,
            "mode": str(iceberg_mode or pcfg.iceberg_mode or "backfill"),
            "instrument": str(pcfg.iceberg_instrument or "timsTOF"),
            "metric": str(pcfg.iceberg_metric or "hybrid"),
            "entropy_weight": float(pcfg.iceberg_entropy_weight),
            "energy_match": bool(pcfg.iceberg_energy_match),
            "null_energy": str(pcfg.iceberg_null_energy or "merge204060"),
            "max_nodes": int(pcfg.iceberg_max_nodes or 100),
        },
    }


def _read_candidates_table(candidates_path: Path):
    import pyarrow.parquet as pq

    if not candidates_path.is_file():
        raise FileNotFoundError(f"candidates parquet not found: {candidates_path}")
    schema_names = set(pq.read_schema(candidates_path).names)
    missing = [c for c in REQUIRED_CANDIDATE_COLS if c not in schema_names]
    if missing:
        raise ValueError(f"{candidates_path}: missing required candidate column(s): {missing}")
    df = pq.read_table(candidates_path, columns=list(REQUIRED_CANDIDATE_COLS)).to_pandas()
    if len(df) == 0:
        raise ValueError(f"{candidates_path}: candidates table is empty")
    df["molecule_id"] = df["molecule_id"].astype(str)
    df["key"] = df["key"].astype(str)
    df["smiles"] = df["smiles"].fillna("").astype(str)
    return df


# --------------------------------------------------------------------------------------------- local / remote scoring worker


def _score_glacier_v2_in_memory(
    g_cfg: Mapping[str, Any],
    spectra_path: Path,
    molecules: list[str],
    mol_arr: Any,
    smiles_arr: Any,
    *,
    device: str,
    threads: int,
    processes: int,
    batch_size: int,
    use_local_stores: bool,
) -> tuple[Any, dict[str, Any]]:
    """Run exact `wave_d_s4` polarity-routed timsTOF GLACIER v2 scoring directly from in-memory SMILES."""
    import numpy as np
    from pipeline.isomer_rank import scorers as rk_scorers
    from pipeline.isomer_rank import simulated

    t0 = time.monotonic()
    pos_ckpt = Path(g_cfg["pos_checkpoint"])
    neg_ckpt = Path(g_cfg["neg_checkpoint"])
    pos_sha = sha256_file(pos_ckpt)
    neg_sha = sha256_file(neg_ckpt)
    pos_inst = str(g_cfg["pos_instrument"])
    neg_inst = str(g_cfg["neg_instrument"])
    if str(g_cfg["pos_mode"]) != "mh":
        raise ValueError(f"colab_batch_score currently supports glacier pos_mode='mh' (wave_d_s4), got {g_cfg['pos_mode']!r}")

    q_spec, spec_counts = simulated.query_spectra_routed(
        spectra_path,
        molecules,
        null_policy=str(g_cfg["null_energy"]),
        merge_mode=str(g_cfg["merge_mode"]),
        energy_match=bool(g_cfg["energy_match"]),
        neg_mode=str(g_cfg["neg_mode"]),
        neg_instrument=neg_inst,
        pos_mode=str(g_cfg["pos_mode"]),
        neg_null_policy=str(g_cfg["neg_null_energy"]) if str(g_cfg["neg_mode"]) == "adduct_energy" else None,
        ion_loss_mode=str(g_cfg["ion_loss_mode"]),
    )

    n_rows = len(mol_arr)
    out = np.full(n_rows, np.nan, dtype=np.float64)
    has = np.zeros(len(molecules), dtype=bool)
    has[list(q_spec)] = True
    sel = np.flatnonzero(has[mol_arr])
    if len(sel) == 0:
        return out, {
            "rows_scored": 0,
            "molecules_covered": 0,
            "n_failed": 0,
            "n_unsimulable": 0,
            "seconds": round(time.monotonic() - t0, 2),
        }

    sel_mol = mol_arr[sel]
    sel_sm = np.asarray([str(smiles_arr[i]) for i in sel], dtype=object)

    pos_need: dict[float, set[str]] = {}
    neg_need: dict[tuple[str, float, str], set[str]] = {}
    for m_code, smi in zip(sel_mol.tolist(), sel_sm.tolist()):
        for entry in q_spec[m_code]:
            fam, plan = entry[4], entry[5]
            if fam == "N":
                neg_ad, neg_inst_val = entry[6], entry[7]
                for ev, _ in plan:
                    neg_need.setdefault((neg_ad, float(ev), neg_inst_val), set()).add(smi)
            else:
                for ev, _ in plan:
                    pos_need.setdefault(float(ev), set()).add(smi)

    pos_stores = simulated.default_pos_stores() if use_local_stores else []
    neg_stores = simulated.default_neg_stores() if use_local_stores else []
    g_workers = max(1, int(processes) // simulated.THREADS) if device == "cpu" else 1

    # Negative native simulations
    neg_held: dict[tuple[str, float, str], dict] = {}
    neg_miss: dict[tuple[str, float, str], list[str]] = {}
    for (neg_ad, ev, n_inst), want_set in sorted(neg_need.items()):
        atag = rk_scorers._adduct_tag(neg_ad)
        etag = f"e{int(round(ev))}"
        exp_dirs = []
        for d in neg_stores:
            for sub in (d / atag / n_inst / etag, d / n_inst / atag / etag, d / atag / etag, d / n_inst / etag, d / etag, d):
                if sub.is_dir():
                    exp_dirs.append(sub)
        held = simulated.store_lookup(
            list(dict.fromkeys(exp_dirs)),
            want_set,
            glacier_sha256=neg_sha,
            log=lambda *a: None,
            adduct=neg_ad,
            energy=ev,
            instrument=n_inst,
            require_sha256=True,
        )
        neg_held[(neg_ad, ev, n_inst)] = held
        neg_miss[(neg_ad, ev, n_inst)] = sorted(want_set - set(held))

    neg_raised = 0
    neg_empty = 0
    neg_made: dict[tuple[str, float, str], dict] = {k: {} for k in neg_held}
    neg_miss_nonempty = {k: v for k, v in neg_miss.items() if v}
    if neg_miss_nonempty:
        made_n, n_counts = simulated.simulate_missing_multi(
            neg_miss_nonempty,
            neg_ckpt,
            neg_sha,
            processes=g_workers,
            threads=min(int(threads), simulated.THREADS),
            log=log,
            of_by_setting={k: len(neg_need[k]) for k in neg_miss_nonempty},
            device=device,
            batch_size=int(batch_size),
        )
        neg_made.update(made_n)
        neg_raised = int(n_counts.get("raised", 0))
        neg_empty = int(n_counts.get("empty", 0))
    neg_sims_by_key = {k: {**neg_held[k], **neg_made.get(k, {})} for k in neg_held}

    # Positive timsTOF simulations
    pos_held: dict[float, dict] = {}
    pos_miss: dict[tuple[str, float, str], list[str]] = {}
    for ev, want_set in sorted(pos_need.items()):
        etag = f"e{int(round(ev))}"
        exp_dirs = []
        for d in pos_stores:
            for sub in (d / etag, d / pos_inst / etag, d / pos_inst, d):
                if sub.is_dir():
                    exp_dirs.append(sub)
        held = simulated.store_lookup(
            list(dict.fromkeys(exp_dirs)),
            want_set,
            glacier_sha256=pos_sha,
            log=lambda *a: None,
            adduct="[M+H]+",
            energy=ev,
            instrument=pos_inst,
            require_sha256=True,
        )
        pos_held[ev] = held
        miss_e = sorted(want_set - set(held))
        if miss_e:
            pos_miss[("[M+H]+", ev, pos_inst)] = miss_e

    pos_raised = 0
    pos_empty = 0
    pos_made: dict[float, dict] = {ev: {} for ev in pos_held}
    if pos_miss:
        made_p, p_counts = simulated.simulate_missing_multi(
            pos_miss,
            pos_ckpt,
            pos_sha,
            processes=g_workers,
            threads=min(int(threads), simulated.THREADS),
            log=log,
            of_by_setting={k: len(pos_need[k[1]]) for k in pos_miss},
            device=device,
            batch_size=int(batch_size),
        )
        for (_, ev, _), sim_map in made_p.items():
            pos_made[ev] = sim_map
        pos_raised = int(p_counts.get("raised", 0))
        pos_empty = int(p_counts.get("empty", 0))
    pos_sims_by_energy = {ev: {**pos_held[ev], **pos_made.get(ev, {})} for ev in pos_held}

    cos = simulated.routed_cosines(
        sel_mol,
        sel_sm,
        q_spec,
        pos_sims_by_energy,
        {},
        processes=max(1, int(processes)),
        metric=str(g_cfg["metric"]),
        metric_scope=str(g_cfg["metric_scope"]),
        entropy_weight=float(g_cfg["entropy_weight"]),
        neg_sims_by_key=neg_sims_by_key,
    )
    out[sel] = cos
    info = {
        "rows_scored": int(np.isfinite(out).sum()),
        "molecules_covered": int(len(np.unique(sel_mol))),
        "spectra_counts": spec_counts,
        "pos_from_stores": sum(len(v) for v in pos_held.values()),
        "pos_simulated": sum(len(v) for v in pos_miss.values()),
        "neg_from_stores": sum(len(v) for v in neg_held.values()),
        "neg_simulated": sum(len(v) for v in neg_miss_nonempty.values()),
        "n_failed": pos_raised + neg_raised,
        "n_unsimulable": pos_empty + neg_empty,
        "seconds": round(time.monotonic() - t0, 2),
    }
    return out, info


def score_candidates_local(
    candidates_path: str | Path,
    out_dir: str | Path,
    *,
    spectra_path: str | Path | None = None,
    dataset: str | None = None,
    view: str = "up_to_3_spectra",
    profile: str = DEFAULT_PROFILE,
    scorers_sel: Sequence[str] = DEFAULT_SCORERS,
    device: str = "auto",
    threads: int | None = None,
    processes: int | None = None,
    use_local_stores: bool = True,
    casmi_locked: bool = False,
    reviewer_pass_record: str | Path | None = None,
    ranker_ckpts: Sequence[str | Path] | None = None,
    ranker_dir: str | Path | None = None,
    glacier_pos_ckpt: str | Path | None = None,
    glacier_neg_ckpt: str | Path | None = None,
    flare_v1_ckpt: str | Path | None = None,
    flare_v2_ckpt: str | Path | None = None,
    iceberg_ckpt: str | Path | None = None,
    iceberg_mode: str | None = None,
    glacier_batch_size: int | None = None,
    flare_mol_batch_size: int = 256,
    iceberg_batch_size: int | None = None,
) -> dict[str, Any]:
    """Run selected `wave_d_s4` neural scorers on `(molecule_id, key, smiles)` locally (CPU or CUDA) and save outputs."""
    t_total = time.monotonic()
    # Enforce strict CASMI lock on candidates, spectra, and dataset BEFORE creating dirs or reading any input!
    enforce_casmi_lock(
        dataset=dataset,
        spectra_path=spectra_path,
        candidates_path=candidates_path,
        casmi_locked=casmi_locked,
        reviewer_pass_record=reviewer_pass_record,
    )
    cand_p = Path(candidates_path).expanduser().resolve()
    out_d = Path(out_dir).expanduser().resolve()
    _check_not_readonly_inputs(out_d)
    out_d.mkdir(parents=True, exist_ok=True)

    spec_p = resolve_spectra_path(
        spectra=spectra_path,
        dataset=dataset,
        view=view,
        casmi_locked=casmi_locked,
        reviewer_pass_record=reviewer_pass_record,
    )
    assets = resolve_stack_assets(
        profile_name=profile,
        scorers_sel=scorers_sel,
        ranker_ckpts=ranker_ckpts,
        ranker_dir=ranker_dir,
        glacier_pos_ckpt=glacier_pos_ckpt,
        glacier_neg_ckpt=glacier_neg_ckpt,
        flare_v1_ckpt=flare_v1_ckpt,
        flare_v2_ckpt=flare_v2_ckpt,
        iceberg_ckpt=iceberg_ckpt,
        iceberg_mode=iceberg_mode,
    )
    sel_scorers: tuple[str, ...] = assets["scorers"]

    # Configure CPU threads & explicitly disable TF32 BEFORE loading any PyTorch model
    eff_threads = int(threads) if (threads is not None and int(threads) >= 1) else min(8, available_cpus())
    configure_worker_threads(eff_threads, set_env=True, set_torch=True, set_numba=True)
    tf32_state = disable_tf32()

    import numpy as np
    import torch

    eff_device = "cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else str(device))
    if eff_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device={eff_device!r} but CUDA is not available")
    gpu_info = _detect_gpu_info(device=eff_device)
    limits = detect_and_clamp_runtime_limits(
        glacier_batch_size=int(glacier_batch_size or assets["glacier_v2"]["batch_size"]),
        flare_mol_batch_size=int(flare_mol_batch_size),
        iceberg_batch_size=iceberg_batch_size,
        processes=processes,
        gpu_vram_gb=gpu_info.get("vram_gb"),
        host_ram_gb=gpu_info.get("host_ram_gb"),
        device=eff_device,
    )
    eff_procs = int(limits["processes"])

    cand_df = _read_candidates_table(cand_p)
    n_rows = int(len(cand_df))
    molecules = sorted(cand_df["molecule_id"].unique().tolist())
    n_mol = len(molecules)
    mol_to_idx = {m: i for i, m in enumerate(molecules)}
    mol_arr = cand_df["molecule_id"].map(mol_to_idx).to_numpy(np.int64)
    smiles_list = cand_df["smiles"].tolist()
    uniq_smis = sorted(set(smiles_list))
    n_uniq_smis = len(uniq_smis)

    log(
        f"[batch_score] scoring {n_rows:,} rows ({n_mol:,} mols, {n_uniq_smis:,} uniq SMILES) "
        f"on {eff_device} | scorers={list(sel_scorers)} | tf32={tf32_state} | t4_clamped={limits['clamped_for_t4']}"
    )

    out_df = cand_df[["molecule_id", "key", "smiles"]].copy()
    per_scorer_counts: dict[str, Any] = {}
    timing_s: dict[str, float] = {}
    ckpt_meta: dict[str, dict[str, Any]] = {}
    for cname, cp in assets["checkpoints"].items():
        ckpt_meta[cname] = {
            "path": str(cp),
            "sha256": sha256_file(cp),
            "bytes": int(cp.stat().st_size),
        }

    # Shared cleaned spectra (needed for ens4, flare_v1, flare_v2)
    ranker_spectra = None
    if any(s in sel_scorers for s in ("ens4", "flare_v1", "flare_v2")):
        from pipeline.isomer_rank.stage import read_spectra

        ranker_spectra = read_spectra(spec_p, molecules, ranker_columns=True)

    # 1. ens4 contrastive ranker ensemble
    if "ens4" in sel_scorers:
        t0 = time.monotonic()
        from pipeline.isomer_rank import contrastive, scorers as rk_scorers

        ens_cfg = assets["ens4"]
        smi_to_code = {s: i for i, s in enumerate(uniq_smis)}
        key_codes = np.fromiter((smi_to_code[s] for s in smiles_list), dtype=np.int64, count=n_rows)
        uniq_arr = np.asarray(uniq_smis, dtype=object)

        rankers = [
            contrastive.Ranker(fp, threads=eff_threads, log=log, device=eff_device)
            for fp in ens_cfg["files"]
        ]
        try:
            res_list = contrastive.cosines_of_several(
                rankers,
                mol_arr,
                key_codes,
                lambda codes: uniq_arr[codes].tolist(),
                ranker_spectra,
                n_mol,
                weights=ens_cfg["adduct_weights"],
                processes=eff_procs,
                log=log,
                pooling=ens_cfg["pooling"],
                strip_stereo=False,
                instrument_override=ens_cfg["instrument_override"],
                lse_tau=ens_cfg.get("lse_tau"),
            )
        finally:
            del rankers
            if eff_device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()

        parts: list[np.ndarray] = []
        n_no_fp = 0
        for idx_r, (fp, res_r) in enumerate(zip(ens_cfg["files"], res_list)):
            arr = np.asarray(res_r["cosine"], dtype=np.float64)
            parts.append(arr)
            col_name = ENS4_COL_MAP.get(fp.name, f"cos_ranker_{idx_r}_{fp.stem}")
            if col_name in out_df.columns:
                col_name = f"cos_ranker_{idx_r}_{fp.stem}"
            out_df[col_name] = arr
            n_no_fp = max(n_no_fp, int(res_r["counts"].get("no_fingerprint", 0)))

        cos_mean = rk_scorers.combine_checkpoint_cosines(parts, mol_arr, mode="mean")
        cos_zmean = rk_scorers.combine_checkpoint_cosines(parts, mol_arr, mode="zscore_mean")
        cos_combined = cos_zmean if str(ens_cfg["ranker_combine"]) == "zscore_mean" else cos_mean
        out_df["cos_ens4_mean"] = cos_mean
        out_df["cos_ens4_zscore_mean"] = cos_zmean
        out_df["cos_ens4_combined"] = cos_combined
        dt = round(time.monotonic() - t0, 2)
        timing_s["ens4"] = dt
        per_scorer_counts["ens4"] = {
            "rows_scored": int(np.isfinite(cos_combined).sum()),
            "n_failed": 0,
            "n_unsimulable": n_no_fp,
            "seconds": dt,
        }

    # 2. GLACIER v2 (timsTOF pos+neg routed)
    glacier_vals = None
    if "glacier_v2" in sel_scorers:
        glacier_vals, g_info = _score_glacier_v2_in_memory(
            assets["glacier_v2"],
            spec_p,
            molecules,
            mol_arr,
            smiles_list,
            device=eff_device,
            threads=eff_threads,
            processes=eff_procs,
            batch_size=int(limits["glacier_batch_size"]),
            use_local_stores=use_local_stores,
        )
        out_df["glacier_v2_hybrid"] = glacier_vals
        timing_s["glacier_v2"] = float(g_info["seconds"])
        per_scorer_counts["glacier_v2"] = g_info

    # 3. FLARE v1 & FLARE v2 (shared featurization pass when both selected!)
    want_fl1 = "flare_v1" in sel_scorers
    want_fl2 = "flare_v2" in sel_scorers
    if want_fl1 or want_fl2:
        t0 = time.monotonic()
        from pipeline.flare import scorer as flare_scorer

        fl_cfg = assets["flare"]
        fl_ckpts: list[Path] = []
        fl_aws: list[Any] = []
        fl_lse_taus: list[float | None] = []
        fl_tags: list[tuple[str, str]] = []
        if want_fl1:
            fl_ckpts.append(Path(fl_cfg["v1_checkpoint"]))
            fl_aws.append(fl_cfg["v1_adduct_weights"])
            fl_lse_taus.append(fl_cfg.get("v1_lse_tau"))
            fl_tags.append(("flare_v1", "flare_v1_score"))
        if want_fl2:
            fl_ckpts.append(Path(fl_cfg["v2_checkpoint"]))
            fl_aws.append(fl_cfg["v2_adduct_weights"])
            fl_lse_taus.append(fl_cfg.get("v2_lse_tau"))
            fl_tags.append(("flare_v2", "flare_v2_score"))

        short_all = np.arange(n_rows, dtype=np.int64)
        fl_results = flare_scorer.score_shortlist_multi(
            fl_ckpts,
            mol_arr,
            short_all,
            smiles_list,
            ranker_spectra,
            n_mol,
            adduct_weights_tables=fl_aws,
            pooling=str(fl_cfg["pooling"]),
            lse_taus=fl_lse_taus,
            flare_mode=str(fl_cfg["mode"]),
            strip_stereo=bool(fl_cfg["strip_stereo"]),
            instrument_override=fl_cfg["instrument_override"],
            device=eff_device,
            threads=eff_threads,
            processes=eff_procs,
            mol_batch_size=int(limits["flare_mol_batch_size"]),
            molecules=molecules,
            spectra_path=spec_p,
            cache_dir=False,
            log=log,
        )
        for (tag, col_name), res_fl in zip(fl_tags, fl_results):
            active_k = "flare_score" if fl_cfg["mode"] == "combined" else "flare_maxsim"
            vals = np.asarray(res_fl[active_k], dtype=np.float64)
            out_df[col_name] = vals
            f_cnt = res_fl["info"]["counts"]
            sec_fl = float(res_fl["info"].get("seconds", round(time.monotonic() - t0, 2)))
            timing_s[tag] = sec_fl
            per_scorer_counts[tag] = {
                "rows_scored": int(f_cnt.get("rows_scored", int(np.isfinite(vals).sum()))),
                "n_failed": 0,
                "n_unsimulable": int(f_cnt.get("rows_unsimulable", 0)),
                "seconds": sec_fl,
            }

    # 4. ICEBERG 2.1 timsTOF (backfill on Na/K-only molecules by default!)
    if "iceberg" in sel_scorers:
        t0 = time.monotonic()
        from pipeline.iceberg import scorer as iceberg_scorer
        from pipeline.isomer_rank import simulated

        ic_cfg = assets["iceberg"]
        short_all = np.arange(n_rows, dtype=np.int64)
        glacier_for_backfill = glacier_vals
        if str(ic_cfg["mode"]) == "backfill" and glacier_for_backfill is None:
            # Determine exact GLACIER coverage from spectra alone (zero GLACIER model load!)
            g_cfg = assets["glacier_v2"]
            q_g, _ = simulated.query_spectra_routed(
                spec_p,
                molecules,
                null_policy=str(g_cfg["null_energy"]),
                merge_mode=str(g_cfg["merge_mode"]),
                energy_match=bool(g_cfg["energy_match"]),
                neg_mode=str(g_cfg["neg_mode"]),
                neg_instrument=str(g_cfg["neg_instrument"]),
                pos_mode=str(g_cfg["pos_mode"]),
                neg_null_policy=str(g_cfg["neg_null_energy"]) if str(g_cfg["neg_mode"]) == "adduct_energy" else None,
                ion_loss_mode=str(g_cfg["ion_loss_mode"]),
            )
            has_g = np.zeros(n_mol, dtype=bool)
            has_g[list(q_g)] = True
            glacier_for_backfill = np.where(has_g[mol_arr], 0.0, np.nan).astype(np.float64)

        ic_scores, ic_info = iceberg_scorer.score_shortlist(
            Path(ic_cfg["checkpoint"]),
            spec_p,
            molecules,
            mol_arr,
            short_all,
            smiles_list,
            mode=str(ic_cfg["mode"]),
            glacier_scores=glacier_for_backfill,
            instrument=str(ic_cfg["instrument"]),
            metric=str(ic_cfg["metric"]),
            entropy_weight=float(ic_cfg["entropy_weight"]),
            energy_match=bool(ic_cfg["energy_match"]),
            null_energy=str(ic_cfg["null_energy"]),
            max_nodes=int(ic_cfg["max_nodes"]),
            simulations=None if use_local_stores else [],
            cache=None,
            device=eff_device,
            threads=eff_threads,
            processes=eff_procs,
            batch_size=int(limits["iceberg_batch_size"]),
            log=log,
        )
        out_df["iceberg_hybrid"] = np.asarray(ic_scores, dtype=np.float64)
        sim_c = ic_info.get("sim_counts") or {}
        dt_ic = round(time.monotonic() - t0, 2)
        timing_s["iceberg"] = dt_ic
        per_scorer_counts["iceberg"] = {
            "rows_scored": int(ic_info.get("rows_scored", int(np.isfinite(ic_scores).sum()))),
            "molecules_scored": int(ic_info.get("molecules_scored", 0)),
            "mode": str(ic_cfg["mode"]),
            "n_failed": int(sim_c.get("raised", 0)),
            "n_unsimulable": int(sim_c.get("empty", 0)),
            "seconds": dt_ic,
        }

    # Write output parquet + record atomically
    scores_path = out_d / "scores.parquet"
    record_path = out_d / "scores.record.json"
    _atomic_write_parquet(scores_path, out_df)

    total_failed = sum(int(c.get("n_failed", 0)) for c in per_scorer_counts.values())
    total_unsim = sum(int(c.get("n_unsimulable", 0)) for c in per_scorer_counts.values())
    total_s = round(time.monotonic() - t_total, 2)
    timing_s["total"] = total_s

    record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "built_utc": _utc_now(),
        "mode": "local",
        "profile": profile,
        "scorers": list(sel_scorers),
        "device": eff_device,
        "gpu_info": gpu_info,
        "runtime_limits": limits,
        "parity_config": {
            "tf32_disabled": bool((not tf32_state["cuda_matmul_allow_tf32"]) and (not tf32_state["cudnn_allow_tf32"])),
            **tf32_state,
            "bf16_enabled": False,
            "strip_stereo": bool(assets["flare"]["strip_stereo"]),
            "ens4_strip_stereo": False,
            "ens4_adduct_weights": assets["ens4"]["adduct_weights"],
            "ens4_pooling": assets["ens4"]["pooling"],
            "ens4_ranker_combine": assets["ens4"]["ranker_combine"],
            "ens4_instrument_override": assets["ens4"]["instrument_override"],
            "glacier_metric": assets["glacier_v2"]["metric"],
            "glacier_metric_scope": assets["glacier_v2"]["metric_scope"],
            "glacier_pos_mode": assets["glacier_v2"]["pos_mode"],
            "glacier_neg_mode": assets["glacier_v2"]["neg_mode"],
            "flare_v1_adduct_weights": assets["flare"]["v1_adduct_weights"],
            "flare_v2_adduct_weights": assets["flare"]["v2_adduct_weights"],
            "flare_pooling": assets["flare"]["pooling"],
            "flare_strip_stereo": bool(assets["flare"]["strip_stereo"]),
            "flare_instrument_override": assets["flare"]["instrument_override"],
            "iceberg_mode": assets["iceberg"]["mode"],
        },
        "inputs": {
            "candidates_path": str(cand_p),
            "candidates_sha256": sha256_file(cand_p),
            "spectra_path": str(spec_p),
            "spectra_sha256": sha256_file(spec_p),
            "dataset": dataset,
        },
        "checkpoints": ckpt_meta,
        "output": {
            "scores_parquet": str(scores_path),
            "scores_sha256": sha256_file(scores_path),
            "bytes": int(scores_path.stat().st_size),
            "columns": list(out_df.columns),
            "n_rows": n_rows,
            "n_molecules": n_mol,
            "n_unique_smiles": n_uniq_smis,
        },
        "counts": {
            "n_failed": total_failed,
            "n_unsimulable": total_unsim,
            "per_scorer": per_scorer_counts,
        },
        "timing_s": timing_s,
    }
    _atomic_write_json(record_path, record)
    log(
        f"[batch_score] wrote {scores_path} ({n_rows:,} rows, sha256={record['output']['scores_sha256'][:12]}...) "
        f"in {total_s} s (failed={total_failed}, unsimulable={total_unsim})"
    )
    return record


# --------------------------------------------------------------------------------------------- plan & colab orchestrator


def build_remote_score_cmd(
    *,
    scorers_sel: Sequence[str],
    profile: str,
    timeout_seconds: int,
    assets: Mapping[str, Any],
    iceberg_mode: str | None = None,
    glacier_batch_size: int | None = None,
    flare_mol_batch_size: int = 256,
    iceberg_batch_size: int | None = None,
    casmi_locked: bool = False,
) -> str:
    """Build exact remote scoring command wrapped in hard `timeout -k 30 <sec>` (<= 3300s)."""
    t_sec = validate_timeout_seconds(int(timeout_seconds))
    py_cmd = [
        "python3",
        "-u",
        f"{REMOTE_ROOT}/code/pipeline/isomer_rank/colab_batch_score.py",
        "--mode",
        "local",
        "--candidates",
        f"{REMOTE_ROOT}/inputs/candidates.parquet",
        "--spectra",
        f"{REMOTE_ROOT}/inputs/spectra.parquet",
        "--out",
        f"{REMOTE_ROOT}/out",
        "--profile",
        str(profile),
        "--scorers",
        ",".join(scorers_sel),
        "--device",
        "cuda",
        "--no-local-stores",
        "--flare-mol-batch-size",
        str(int(flare_mol_batch_size)),
    ]
    if glacier_batch_size is not None:
        py_cmd.extend(["--glacier-batch-size", str(int(glacier_batch_size))])
    if iceberg_batch_size is not None:
        py_cmd.extend(["--iceberg-batch-size", str(int(iceberg_batch_size))])
    if iceberg_mode is not None:
        py_cmd.extend(["--iceberg-mode", str(iceberg_mode)])
    if casmi_locked:
        py_cmd.extend(["--casmi-locked", "--reviewer-pass-record", f"{REMOTE_ROOT}/inputs/reviewer_pass_record.txt"])

    sel = set(scorers_sel)
    remote_ckpts = assets.get("remote_checkpoints") or {}
    if "ens4" in sel:
        remote_rk = [
            remote_ckpts.get(f"ens4_{idx}") or _remote_ckpt_path(f"ens4_{idx}", fp)
            for idx, fp in enumerate(assets["ens4"]["files"])
        ]
        py_cmd.extend(["--ranker-ckpts", ",".join(remote_rk)])
    if "glacier_v2" in sel:
        py_cmd.extend([
            "--glacier-pos-ckpt",
            remote_ckpts.get("glacier_v2_pos") or _remote_ckpt_path("glacier_v2_pos", Path(assets["glacier_v2"]["pos_checkpoint"])),
            "--glacier-neg-ckpt",
            remote_ckpts.get("glacier_v2_neg") or _remote_ckpt_path("glacier_v2_neg", Path(assets["glacier_v2"]["neg_checkpoint"])),
        ])
    if "flare_v1" in sel:
        py_cmd.extend([
            "--flare-v1-ckpt",
            remote_ckpts.get("flare_v1") or _remote_ckpt_path("flare_v1", Path(assets["flare"]["v1_checkpoint"])),
        ])
    if "flare_v2" in sel:
        py_cmd.extend([
            "--flare-v2-ckpt",
            remote_ckpts.get("flare_v2") or _remote_ckpt_path("flare_v2", Path(assets["flare"]["v2_checkpoint"])),
        ])
    if "iceberg" in sel:
        py_cmd.extend([
            "--iceberg-ckpt",
            remote_ckpts.get("iceberg") or _remote_ckpt_path("iceberg", Path(assets["iceberg"]["checkpoint"])),
        ])

    inner = " ".join(shlex.quote(x) for x in py_cmd)
    return f"PYTHONPATH={REMOTE_ROOT}/code timeout -k 30 {t_sec} {inner}"


def build_plan(
    candidates_path: str | Path,
    out_dir: str | Path,
    *,
    spectra_path: str | Path | None = None,
    dataset: str | None = None,
    view: str = "up_to_3_spectra",
    profile: str = DEFAULT_PROFILE,
    scorers_sel: Sequence[str] = DEFAULT_SCORERS,
    session: str = "batch-score-1",
    gpu: str = DEFAULT_GPU,
    fallback_gpu: str = DEFAULT_FALLBACK_GPU,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    max_cu_budget: float = DEFAULT_MAX_CU_BUDGET,
    max_active_sessions: int = DEFAULT_MAX_ACTIVE_SESSIONS,
    stall_timeout_seconds: int = DEFAULT_STALL_TIMEOUT_SECONDS,
    chunk_mb: int = DEFAULT_CHUNK_MB,
    casmi_locked: bool = False,
    reviewer_pass_record: str | Path | None = None,
    ranker_ckpts: Sequence[str | Path] | None = None,
    ranker_dir: str | Path | None = None,
    glacier_pos_ckpt: str | Path | None = None,
    glacier_neg_ckpt: str | Path | None = None,
    flare_v1_ckpt: str | Path | None = None,
    flare_v2_ckpt: str | Path | None = None,
    iceberg_ckpt: str | Path | None = None,
    iceberg_mode: str | None = None,
    glacier_batch_size: int | None = None,
    flare_mol_batch_size: int = 256,
    iceberg_batch_size: int | None = None,
) -> dict[str, Any]:
    """0-CU local dry run: validate inputs, CASMI lock, checkpoints, upload chunks, CU budget, and remote command.

    NEVER invokes the `colab` CLI or allocates any GPU.
    """
    enforce_casmi_lock(
        dataset=dataset,
        spectra_path=spectra_path,
        candidates_path=candidates_path,
        casmi_locked=casmi_locked,
        reviewer_pass_record=reviewer_pass_record,
    )
    stall_s = validate_stall_timeout_seconds(int(stall_timeout_seconds))
    if isinstance(max_active_sessions, bool) or not isinstance(max_active_sessions, int) or max_active_sessions < 1:
        raise ValueError(f"max_active_sessions must be a positive integer, got {max_active_sessions!r}")

    cand_p = Path(candidates_path).expanduser().resolve()
    out_d = Path(out_dir).expanduser().resolve()
    spec_p = resolve_spectra_path(
        spectra=spectra_path,
        dataset=dataset,
        view=view,
        casmi_locked=casmi_locked,
        reviewer_pass_record=reviewer_pass_record,
    )
    cand_df = _read_candidates_table(cand_p)
    sel_scorers = parse_scorers(scorers_sel)
    assets = resolve_stack_assets(
        profile_name=profile,
        scorers_sel=sel_scorers,
        ranker_ckpts=ranker_ckpts,
        ranker_dir=ranker_dir,
        glacier_pos_ckpt=glacier_pos_ckpt,
        glacier_neg_ckpt=glacier_neg_ckpt,
        flare_v1_ckpt=flare_v1_ckpt,
        flare_v2_ckpt=flare_v2_ckpt,
        iceberg_ckpt=iceberg_ckpt,
        iceberg_mode=iceberg_mode,
    )
    budget_chk = enforce_cu_budget(gpu, fallback_gpu, timeout_seconds, max_cu_budget)
    chunk_bytes = max(1, int(chunk_mb)) * 1024 * 1024

    upload_items: list[dict[str, Any]] = []
    seen_remote: set[str] = set()
    plan_entries: list[tuple[str, Path, str]] = [
        ("candidates.parquet", cand_p, f"{REMOTE_ROOT}/inputs/candidates.parquet"),
        ("spectra.parquet", spec_p, f"{REMOTE_ROOT}/inputs/spectra.parquet"),
        *[
            (f"ckpt:{role_key}", cp, assets["remote_checkpoints"][role_key])
            for role_key, cp in assets["checkpoints"].items()
        ],
    ]
    for label, p, remote_p in plan_entries:
        if remote_p in seen_remote:
            continue
        seen_remote.add(remote_p)
        sz = int(p.stat().st_size)
        upload_items.append({
            "label": label,
            "path": str(p),
            "remote_path": remote_p,
            "bytes": sz,
            "mb": round(sz / (1024.0 * 1024.0), 2),
            "chunks": max(1, (sz + chunk_bytes - 1) // chunk_bytes),
        })

    total_upload_bytes = sum(int(x["bytes"]) for x in upload_items)
    cfg_path = (out_d / "colab" / f"sessions_{''.join(ch if ch.isalnum() or ch in ('-', '_') else '_' for ch in session)}.json")
    remote_cmd = build_remote_score_cmd(
        scorers_sel=sel_scorers,
        profile=profile,
        timeout_seconds=budget_chk["timeout_seconds"],
        assets=assets,
        iceberg_mode=iceberg_mode,
        glacier_batch_size=glacier_batch_size,
        flare_mol_batch_size=flare_mol_batch_size,
        iceberg_batch_size=iceberg_batch_size,
        casmi_locked=casmi_locked,
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "plan",
        "zero_cu_dry_run": True,
        "profile": profile,
        "scorers": list(sel_scorers),
        "session": session,
        "config_path": str(cfg_path),
        "gpu": gpu,
        "fallback_gpu": fallback_gpu,
        "cu_budget": budget_chk,
        "min_cu_balance_guard": MIN_CU_BALANCE_GUARD,
        "max_active_sessions": int(max_active_sessions),
        "stall_timeout_seconds": stall_s,
        "chunk_mb": int(chunk_mb),
        "transfer_workers": DEFAULT_TRANSFER_WORKERS,
        "n_rows": int(len(cand_df)),
        "n_molecules": int(cand_df["molecule_id"].nunique()),
        "n_unique_smiles": int(cand_df["smiles"].nunique()),
        "total_upload_mb": round(total_upload_bytes / (1024.0 * 1024.0), 2),
        "upload_files": upload_items,
        "remote_cmd": remote_cmd,
    }


def _slice_spectra_for_molecules(spectra_path: Path, molecules: Sequence[str], dst_path: Path) -> Path:
    import pyarrow.parquet as pq

    tbl = pq.read_table(spectra_path, filters=[("molecule_id", "in", list(molecules))])
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_path.with_name(f".{dst_path.name}.tmp")
    try:
        pq.write_table(tbl, tmp, compression="zstd")
        os.chmod(tmp, 0o644)
        os.replace(tmp, dst_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return dst_path


def run_colab_mode(
    candidates_path: str | Path,
    out_dir: str | Path,
    *,
    spectra_path: str | Path | None = None,
    dataset: str | None = None,
    view: str = "up_to_3_spectra",
    profile: str = DEFAULT_PROFILE,
    scorers_sel: Sequence[str] = DEFAULT_SCORERS,
    session: str = "batch-score-1",
    gpu: str = DEFAULT_GPU,
    fallback_gpu: str = DEFAULT_FALLBACK_GPU,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    max_cu_budget: float = DEFAULT_MAX_CU_BUDGET,
    max_active_sessions: int = DEFAULT_MAX_ACTIVE_SESSIONS,
    allow_low_cu: bool = False,
    chunk_mb: int = DEFAULT_CHUNK_MB,
    transfer_workers: int = DEFAULT_TRANSFER_WORKERS,
    stall_timeout_seconds: int = DEFAULT_STALL_TIMEOUT_SECONDS,
    casmi_locked: bool = False,
    reviewer_pass_record: str | Path | None = None,
    ranker_ckpts: Sequence[str | Path] | None = None,
    ranker_dir: str | Path | None = None,
    glacier_pos_ckpt: str | Path | None = None,
    glacier_neg_ckpt: str | Path | None = None,
    flare_v1_ckpt: str | Path | None = None,
    flare_v2_ckpt: str | Path | None = None,
    iceberg_ckpt: str | Path | None = None,
    iceberg_mode: str | None = None,
    glacier_batch_size: int | None = None,
    flare_mol_batch_size: int = 256,
    iceberg_batch_size: int | None = None,
) -> dict[str, Any]:
    """Coordinator-only Colab GPU batch scoring lifecycle with strict budget, >800 CU, 6-GPU cap, and `finally:` stop guards."""
    enforce_casmi_lock(
        dataset=dataset,
        spectra_path=spectra_path,
        candidates_path=candidates_path,
        casmi_locked=casmi_locked,
        reviewer_pass_record=reviewer_pass_record,
    )
    stall_s = validate_stall_timeout_seconds(int(stall_timeout_seconds))
    out_d = Path(out_dir).expanduser().resolve()
    _check_not_readonly_inputs(out_d)
    out_d.mkdir(parents=True, exist_ok=True)

    plan = build_plan(
        candidates_path=candidates_path,
        out_dir=out_d,
        spectra_path=spectra_path,
        dataset=dataset,
        view=view,
        profile=profile,
        scorers_sel=scorers_sel,
        session=session,
        gpu=gpu,
        fallback_gpu=fallback_gpu,
        timeout_seconds=timeout_seconds,
        max_cu_budget=max_cu_budget,
        max_active_sessions=max_active_sessions,
        stall_timeout_seconds=stall_s,
        chunk_mb=chunk_mb,
        casmi_locked=casmi_locked,
        reviewer_pass_record=reviewer_pass_record,
        ranker_ckpts=ranker_ckpts,
        ranker_dir=ranker_dir,
        glacier_pos_ckpt=glacier_pos_ckpt,
        glacier_neg_ckpt=glacier_neg_ckpt,
        flare_v1_ckpt=flare_v1_ckpt,
        flare_v2_ckpt=flare_v2_ckpt,
        iceberg_ckpt=iceberg_ckpt,
        iceberg_mode=iceberg_mode,
        glacier_batch_size=glacier_batch_size,
        flare_mol_batch_size=flare_mol_batch_size,
        iceberg_batch_size=iceberg_batch_size,
    )

    ledger_path = out_d / "colab" / "cu_ledger.jsonl"

    cand_p = Path(candidates_path).expanduser().resolve()
    spec_p = resolve_spectra_path(
        spectra=spectra_path,
        dataset=dataset,
        view=view,
        casmi_locked=casmi_locked,
        reviewer_pass_record=reviewer_pass_record,
    )
    cand_df = _read_candidates_table(cand_p)
    uniq_mols = sorted(cand_df["molecule_id"].unique().tolist())
    spec_subset = _slice_spectra_for_molecules(spec_p, uniq_mols, out_d / "colab" / "spectra_subset.parquet")
    code_bundle = build_code_bundle(out_d / "colab" / "code_bundle.tar.gz")
    assets = resolve_stack_assets(
        profile_name=profile,
        scorers_sel=scorers_sel,
        ranker_ckpts=ranker_ckpts,
        ranker_dir=ranker_dir,
        glacier_pos_ckpt=glacier_pos_ckpt,
        glacier_neg_ckpt=glacier_neg_ckpt,
        flare_v1_ckpt=flare_v1_ckpt,
        flare_v2_ckpt=flare_v2_ckpt,
        iceberg_ckpt=iceberg_ckpt,
        iceberg_mode=iceberg_mode,
    )

    cand_gpus = plan["cu_budget"]["candidate_gpus"]
    with CC.ColabSession(
        session,
        out_d,
        gpus=cand_gpus,
        min_cu=MIN_CU_BALANCE_GUARD,
        max_active_sessions=max_active_sessions,
        allow_low_cu=allow_low_cu,
        ledger_path=ledger_path,
        ledger_extra={
            "estimated_worst_cu": plan["cu_budget"]["worst_case_cu"],
            "scorers": list(plan["scorers"]),
            "n_unique_smiles": plan["n_unique_smiles"],
        },
        run_cmd=_run_cmd,
        exec_fn=_exec_python,
        sleep_fn=time.sleep,
        monotonic_fn=time.monotonic,
        log=log,
    ) as cs:
        cfg_path = cs.config_path
        allocated_gpu = cs.allocated_gpu

        log(f"Allocated {allocated_gpu}; preparing remote environment and uploading bundle + inputs + checkpoints...")
        remote_dirs = sorted({
            f"{REMOTE_ROOT}/code",
            f"{REMOTE_ROOT}/inputs",
            f"{REMOTE_ROOT}/checkpoints",
            f"{REMOTE_ROOT}/out",
            *[os.path.dirname(rp) for rp in assets["remote_checkpoints"].values()],
        })
        _exec_python(
            session,
            (
                "import importlib, os, subprocess, sys\n"
                f"for d in {remote_dirs!r}:\n"
                "    os.makedirs(d, exist_ok=True)\n"
                "need = []\n"
                "for mod, pkg in [('rdkit', 'rdkit'), ('numba', 'numba'), ('pyarrow', 'pyarrow')]:\n"
                "    try:\n"
                "        importlib.import_module(mod)\n"
                "    except ImportError:\n"
                "        need.append(pkg)\n"
                "if need:\n"
                "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '--no-cache-dir', *need])\n"
                "import torch\n"
                "print('REMOTE_ENV_OK', torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')\n"
            ),
            cfg_path,
            remote_timeout=240,
            local_timeout=300,
        )

        upload_file_chunked(session, code_bundle, f"{REMOTE_ROOT}/code_bundle.tar.gz", cfg_path, chunk_mb=chunk_mb, workers=transfer_workers)
        _exec_python(
            session,
            (
                "import sys, tarfile\n"
                f"with tarfile.open({REMOTE_ROOT!r}+'/code_bundle.tar.gz', 'r:gz') as tf:\n"
                f"    kw = {{'filter': 'data'}} if sys.version_info >= (3, 12) else {{}}\n"
                f"    tf.extractall({REMOTE_ROOT!r}+'/code', **kw)\n"
                "print('EXTRACT_OK')\n"
            ),
            cfg_path,
        )
        upload_file_chunked(session, cand_p, f"{REMOTE_ROOT}/inputs/candidates.parquet", cfg_path, chunk_mb=chunk_mb, workers=transfer_workers)
        upload_file_chunked(session, spec_subset, f"{REMOTE_ROOT}/inputs/spectra.parquet", cfg_path, chunk_mb=chunk_mb, workers=transfer_workers)
        if casmi_locked and reviewer_pass_record is not None:
            upload_file_chunked(
                session,
                Path(reviewer_pass_record),
                f"{REMOTE_ROOT}/inputs/reviewer_pass_record.txt",
                cfg_path,
                chunk_mb=chunk_mb,
                workers=transfer_workers,
            )

        uploaded_remote: set[str] = set()
        for role_key, cp in assets["checkpoints"].items():
            remote_p = assets["remote_checkpoints"][role_key]
            if remote_p in uploaded_remote:
                continue
            upload_file_chunked(
                session,
                cp,
                remote_p,
                cfg_path,
                chunk_mb=chunk_mb,
                workers=transfer_workers,
            )
            uploaded_remote.add(remote_p)

        log("Launching detached remote batch scoring job...")
        launch_out = CC.launch_detached_job(
            session,
            plan["remote_cmd"],
            cfg_path,
            job_prefix=f"{REMOTE_ROOT}/score",
            exec_fn=_exec_python,
            run_cmd=_run_cmd,
            sleep_fn=time.sleep,
            log=log,
        )
        if launch_out:
            log(launch_out)

        CC.poll_remote_job(
            session,
            cfg_path,
            job_prefix=f"{REMOTE_ROOT}/score",
            timeout_seconds=int(plan["cu_budget"]["timeout_seconds"]),
            stall_timeout_seconds=stall_s,
            exec_fn=_exec_python,
            run_cmd=_run_cmd,
            sleep_fn=time.sleep,
            monotonic_fn=time.monotonic,
            log=log,
        )

        log("Downloading scores.parquet and scores.record.json with SHA-256 verification...")
        scores_local = out_d / "scores.parquet"
        record_local = out_d / "scores.record.json"
        got_scores_sha = download_file_chunked(
            session, f"{REMOTE_ROOT}/out/scores.parquet", scores_local, cfg_path, chunk_mb=chunk_mb, workers=transfer_workers
        )
        download_file_chunked(
            session, f"{REMOTE_ROOT}/out/scores.record.json", record_local, cfg_path, chunk_mb=chunk_mb, workers=transfer_workers
        )

        rec_local = json.loads(record_local.read_text(encoding="utf-8"))
        if got_scores_sha != rec_local["output"]["scores_sha256"]:
            raise RuntimeError(
                f"Downloaded scores.parquet SHA-256 mismatch: {got_scores_sha} != {rec_local['output']['scores_sha256']}"
            )
        rec_local["mode"] = "colab"
        rec_local["colab"] = {
            "session": session,
            "allocated_gpu": allocated_gpu,
            "config_path": str(cfg_path),
            "original_spectra_path": str(spec_p),
            "original_spectra_sha256": sha256_file(spec_p),
        }
        rec_local["output"]["scores_parquet"] = str(scores_local)
        _atomic_write_json(record_local, rec_local)
        return rec_local


# --------------------------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Reusable Colab GPU & local batch scorer for bulk novel/generated candidates.")
    p.add_argument("--mode", choices=VALID_MODES, default="plan", help="Execution mode: plan (0-CU dry run), local, or colab")
    p.add_argument("--candidates", type=Path, required=True, help="Parquet table with columns (molecule_id, key, smiles)")
    p.add_argument("--spectra", type=Path, default=None, help="Spectra parquet path (mutually exclusive with --dataset)")
    p.add_argument("--dataset", default=None, help="Dataset name from catalog.py (mutually exclusive with --spectra)")
    p.add_argument("--view", default="up_to_3_spectra", help="Catalog view name when using --dataset")
    p.add_argument("--out", type=Path, required=True, help="Output directory for scores.parquet and scores.record.json")
    p.add_argument("--profile", default=DEFAULT_PROFILE, help="Pipeline profile name (default: wave_d_s4)")
    p.add_argument("--scorers", default=",".join(DEFAULT_SCORERS), help=f"Comma-separated subset of {VALID_SCORERS}")

    # Explicit checkpoint & scoring overrides
    p.add_argument("--ranker-ckpts", default=None, help="Comma-separated explicit ranker checkpoint paths")
    p.add_argument("--ranker-dir", type=Path, default=None, help="Directory holding ranker checkpoints")
    p.add_argument("--glacier-pos-ckpt", type=Path, default=None)
    p.add_argument("--glacier-neg-ckpt", type=Path, default=None)
    p.add_argument("--flare-v1-ckpt", type=Path, default=None)
    p.add_argument("--flare-v2-ckpt", type=Path, default=None)
    p.add_argument("--iceberg-ckpt", type=Path, default=None)
    p.add_argument("--iceberg-mode", choices=("backfill", "ensemble", "replace"), default=None)
    p.add_argument("--glacier-batch-size", type=int, default=None)
    p.add_argument("--flare-mol-batch-size", type=int, default=256)
    p.add_argument("--iceberg-batch-size", type=int, default=None)

    # Local execution options
    p.add_argument("--device", default="auto", help="Device for --mode local: auto, cpu, or cuda")
    p.add_argument("--threads", type=int, default=None, help="CPU threads for --mode local")
    p.add_argument("--processes", type=int, default=None, help="CPU worker processes for --mode local")
    p.add_argument("--no-local-stores", action="store_true", help="Disable shared local GLACIER/ICEBERG stores")

    # Colab execution options
    p.add_argument("--session", "-s", default="batch-score-1", help="Explicit Colab session name")
    p.add_argument("--gpu", default=DEFAULT_GPU, help="Preferred Colab GPU (default: L4)")
    p.add_argument("--fallback-gpu", default=DEFAULT_FALLBACK_GPU, help="Comma-separated fallback GPUs (default: T4,A100)")
    p.add_argument("--timeout-seconds", type=int, default=DEFAULT_TIMEOUT_SECONDS, help=f"Hard remote timeout <= {MAX_TIMEOUT_SECONDS}s")
    p.add_argument("--stall-timeout-seconds", type=int, default=DEFAULT_STALL_TIMEOUT_SECONDS, help="Kill remote run if idle (no log or GPU activity) for > N seconds (default: 600)")
    p.add_argument("--max-cu-budget", type=float, default=DEFAULT_MAX_CU_BUDGET, help="Max worst-case CU budget across all candidate GPUs")
    p.add_argument("--max-active-sessions", type=int, default=DEFAULT_MAX_ACTIVE_SESSIONS, help="Max active Colab assignments allowed before refusing allocation (default: 6)")
    p.add_argument("--allow-low-cu", action="store_true", help="Override >800 CU guard (requires explicit user authorization)")
    p.add_argument("--chunk-mb", type=int, default=DEFAULT_CHUNK_MB, help="Chunk size in MB for parallel Colab transfers (default: 24)")
    p.add_argument("--transfer-workers", type=int, default=DEFAULT_TRANSFER_WORKERS, help="Parallel chunk transfer workers (default: 4)")

    # Strict CASMI lock
    p.add_argument("--casmi-locked", action="store_true", help="Required alongside --reviewer-pass-record for CASMI datasets")
    p.add_argument("--reviewer-pass-record", type=Path, default=None, help="Reviewer PASS verdict file (required for CASMI)")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    scorers_sel = parse_scorers(args.scorers)
    rk_ckpts = [Path(x.strip()) for x in args.ranker_ckpts.split(",") if x.strip()] if args.ranker_ckpts else None

    if args.mode == "plan":
        plan = build_plan(
            candidates_path=args.candidates,
            out_dir=args.out,
            spectra_path=args.spectra,
            dataset=args.dataset,
            view=args.view,
            profile=args.profile,
            scorers_sel=scorers_sel,
            session=args.session,
            gpu=args.gpu,
            fallback_gpu=args.fallback_gpu,
            timeout_seconds=args.timeout_seconds,
            max_cu_budget=args.max_cu_budget,
            max_active_sessions=args.max_active_sessions,
            stall_timeout_seconds=args.stall_timeout_seconds,
            chunk_mb=args.chunk_mb,
            casmi_locked=args.casmi_locked,
            reviewer_pass_record=args.reviewer_pass_record,
            ranker_ckpts=rk_ckpts,
            ranker_dir=args.ranker_dir,
            glacier_pos_ckpt=args.glacier_pos_ckpt,
            glacier_neg_ckpt=args.glacier_neg_ckpt,
            flare_v1_ckpt=args.flare_v1_ckpt,
            flare_v2_ckpt=args.flare_v2_ckpt,
            iceberg_ckpt=args.iceberg_ckpt,
            iceberg_mode=args.iceberg_mode,
            glacier_batch_size=args.glacier_batch_size,
            flare_mol_batch_size=args.flare_mol_batch_size,
            iceberg_batch_size=args.iceberg_batch_size,
        )
        print(json.dumps(plan, indent=2))
        return 0

    if args.mode == "local":
        rec = score_candidates_local(
            candidates_path=args.candidates,
            out_dir=args.out,
            spectra_path=args.spectra,
            dataset=args.dataset,
            view=args.view,
            profile=args.profile,
            scorers_sel=scorers_sel,
            device=args.device,
            threads=args.threads,
            processes=args.processes,
            use_local_stores=not args.no_local_stores,
            casmi_locked=args.casmi_locked,
            reviewer_pass_record=args.reviewer_pass_record,
            ranker_ckpts=rk_ckpts,
            ranker_dir=args.ranker_dir,
            glacier_pos_ckpt=args.glacier_pos_ckpt,
            glacier_neg_ckpt=args.glacier_neg_ckpt,
            flare_v1_ckpt=args.flare_v1_ckpt,
            flare_v2_ckpt=args.flare_v2_ckpt,
            iceberg_ckpt=args.iceberg_ckpt,
            iceberg_mode=args.iceberg_mode,
            glacier_batch_size=args.glacier_batch_size,
            flare_mol_batch_size=args.flare_mol_batch_size,
            iceberg_batch_size=args.iceberg_batch_size,
        )
        print(json.dumps(rec, indent=2))
        return 0

    if args.mode == "colab":
        rec = run_colab_mode(
            candidates_path=args.candidates,
            out_dir=args.out,
            spectra_path=args.spectra,
            dataset=args.dataset,
            view=args.view,
            profile=args.profile,
            scorers_sel=scorers_sel,
            session=args.session,
            gpu=args.gpu,
            fallback_gpu=args.fallback_gpu,
            timeout_seconds=args.timeout_seconds,
            max_cu_budget=args.max_cu_budget,
            max_active_sessions=args.max_active_sessions,
            allow_low_cu=args.allow_low_cu,
            chunk_mb=args.chunk_mb,
            transfer_workers=args.transfer_workers,
            stall_timeout_seconds=args.stall_timeout_seconds,
            casmi_locked=args.casmi_locked,
            reviewer_pass_record=args.reviewer_pass_record,
            ranker_ckpts=rk_ckpts,
            ranker_dir=args.ranker_dir,
            glacier_pos_ckpt=args.glacier_pos_ckpt,
            glacier_neg_ckpt=args.glacier_neg_ckpt,
            flare_v1_ckpt=args.flare_v1_ckpt,
            flare_v2_ckpt=args.flare_v2_ckpt,
            iceberg_ckpt=args.iceberg_ckpt,
            iceberg_mode=args.iceberg_mode,
            glacier_batch_size=args.glacier_batch_size,
            flare_mol_batch_size=args.flare_mol_batch_size,
            iceberg_batch_size=args.iceberg_batch_size,
        )
        print(json.dumps(rec, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
