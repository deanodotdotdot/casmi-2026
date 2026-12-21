"""Google Colab orchestrator for FLARE v3 (`A100` / `L4` / `H100` / `G4`).

Operational safety & repo Colab rules (`COLAB_OPERATIONS.md §4.3`):
  - Strict `0 CU` `plan` dry-run mode (NEVER invokes `colab` CLI; verifies all local inputs, zero-leakage prep
    files, multi-simulator manifests, code tarball, VRAM-scaled commands, auto wall-time, and CU estimates).
  - Hard `--confirm-gpu-spend` gate on `bench` / `train` so no GPU VM is ever allocated without explicit approval.
  - Delivers full `k_eff = 16` exact-formula hard negatives per positive:
      * `A100 / H100 / G4` (>= 36 GB): `batch_size=128, grad_accum=2` (eff `B=256`), `max_neg_per_batch=2048`, `neg_encode_chunk=1024`, `checkpoint_neg_graphs=0`.
      * `L4` (22 GB): `batch_size=64, grad_accum=4` (eff `B=256`), `max_neg_per_batch=1024`, `neg_encode_chunk=1024`, `checkpoint_neg_graphs=0`.
  - Auto-scales `--max-wall-seconds` to the allocated GPU's estimated duration (+ upload/prep cushion x 1.35) so
    L4 fallback runs are never prematurely terminated.
  - Periodic mid-run sync via `download_chunked_parallel` (SHA-256 verified + atomic `.tmp` rename) pulling `metrics.jsonl`,
    `<run_name>.json`, `best_ema.pt`, `best_ema.record.json`, and `resume_state.pt` every ~20-30 min so preemption
    never loses progress; final download fails fast on missing required artifacts.
  - Full `attach` subcommand + `--resume` forwarding, explicit `-s <name>`, isolated per-session `--config`,
    `colab usage` + `colab sessions` before/after, `cu_ledger.jsonl`, and unconditional `colab stop -s <name>` in `finally:`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
import threading
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SIM_SCRIPTS = ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"
if str(SIM_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SIM_SCRIPTS))

from pipeline.flare.data import (  # noqa: E402
    read_key_file,
    resolve_simulated_manifests,
    verify_banned_keys_cover_holdouts,
)
from pipeline.paths import INPUTS, OUT  # noqa: E402

FV3_BUILD = OUT / "flare_v3"
COLAB_DIR = FV3_BUILD / "colab"
CU_LEDGER = COLAB_DIR / "cu_ledger.jsonl"

DEFAULT_RANKER_INIT = INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_B_best.pt"
DEFAULT_GLACIER_INIT = INPUTS / "glacier" / "s3_arm3_v2.pt"
DEFAULT_COMBINED = INPUTS / "clean" / "combined.parquet"
DEFAULT_SIM_FACTORY = Path("/home/dean/mass-spec-exp-sim-factory/build/sim_factory/factory_manifest.json")
DEFAULT_SIM_FACTORY_V2 = Path("/home/dean/mass-spec-exp-sim-factory-v2/build/sim_factory_v2/factory_v2_manifest.json")
DEFAULT_PREP_DIR = Path("/home/dean/mass-spec-exp-flare-v2/build/flare_v2/prep")
DEFAULT_BANNED = DEFAULT_PREP_DIR / "banned_keys_flare_v2.txt"
DEFAULT_BANNED_KEYS_SHA256 = "d99f8d88932322ddc79a0861e7034cd32f7e36ba700787b079e3aa2adb0f44bb"
DEFAULT_EXACT_NEG = DEFAULT_PREP_DIR / "exact_formula_negatives_clean.parquet"
DEFAULT_VAL_PANEL = DEFAULT_PREP_DIR / "val_exact_formula_panel.parquet"
DEFAULT_TMF = Path("/home/dean/mass-spec-exp-ranker-2b/build/ranker_2b/negatives/train_molecule_formulas.parquet")

# Conservative empirical Colab CU/hr rates & per-epoch FLARE v3.1 runtime estimates
# (measured on FLARE v3 d_int=256, k_eff=16, eff_bs=256: A100 ~55 min/ep, L4 ~65 min/ep)
APPROX_CU_PER_HR: dict[str, float] = {"H100": 18.0, "G4": 5.0, "A100": 12.0, "L4": 2.33}
EST_HOURS_PER_EPOCH: dict[str, float] = {"H100": 0.55, "G4": 0.70, "A100": 0.95, "L4": 1.15}
EST_HOURS_36EP: dict[str, float] = {g: round(h * 36.0, 2) for g, h in EST_HOURS_PER_EPOCH.items()}
MAX_AUTO_WALL_SECONDS: float = 22.0 * 3600.0  # Leave >= 2 h margin before Colab's ~24 h hard VM cutoff
CLOBBER_GUARD_FILES: tuple[str, ...] = ("best_ema.pt", "best.pt", "metrics.jsonl")


def sess_cfg(session: str, *, mkdir: bool = True) -> Path:
    if mkdir:
        COLAB_DIR.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in session)
    return COLAB_DIR / f"sessions_{safe}.json"


def _parse_cu_balance(stdout: str) -> float | None:
    for line in stdout.splitlines():
        if "Current balance:" in line:
            try:
                return float(line.split("Current balance:")[1].strip().split()[0])
            except Exception:
                return None
    return None


def _append_cu_ledger(entry: dict[str, Any]) -> None:
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    with open(CU_LEDGER, "a") as f:
        f.write(json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), **entry}) + "\n")


def estimate_run_cu(gpu: str, epochs: int) -> tuple[float, float]:
    g = str(gpu).upper()
    rate = APPROX_CU_PER_HR.get(g, 12.0)
    hrs = EST_HOURS_PER_EPOCH.get(g, 0.95) * max(int(epochs), 1) + 0.45
    return round(hrs, 2), round(rate * hrs, 2)


def resolve_wall_seconds(gpu: str, epochs: int, requested_wall_seconds: float) -> float:
    """Auto-scale wall-time budget to the allocated GPU, capped at <= 22.0 h so VM exits & syncs before ~24 h cutoff."""
    if requested_wall_seconds > 0:
        return float(requested_wall_seconds)
    est_hrs, _ = estimate_run_cu(gpu, epochs)
    raw_wall_s = float(int(round((est_hrs * 1.35 + 1.0) * 3600.0)))
    return min(raw_wall_s, MAX_AUTO_WALL_SECONDS)


def resolve_vram_profile(
    gpu: str,
    requested_batch: int,
    requested_grad_accum: int,
    requested_max_neg: int,
    k_negatives: int = 16,
    requested_checkpoint_neg_graphs: int = -1,
    requested_workers: int = 0,
    requested_worker_cache_size: int = 0,
    requested_prefetch_depth: int = 0,
) -> dict[str, int | float]:
    """Select VRAM- and RAM-safe profile delivering identical `eff_bs=256` & `k_eff=k_negatives` across A100 and L4.

    Clamps CPU worker pool & LRU graph cache on L4 (53 GB host RAM container) to prevent OOM kills:
      - `L4`: `workers=4, worker_cache_size=15000, prefetch_depth=6`
      - `A100/H100/G4`: `workers=0` (auto), `worker_cache_size=80000, prefetch_depth=16`
    """
    g = str(gpu).upper()
    high_vram = g in ("H100", "G4", "A100")
    bs = (128 if high_vram else 64) if requested_batch <= 0 else int(requested_batch)
    grad_accum = (2 if high_vram else 4) if requested_grad_accum <= 0 else int(requested_grad_accum)
    eff_bs = bs * grad_accum
    max_neg = (bs * max(int(k_negatives), 1)) if requested_max_neg <= 0 else int(requested_max_neg)
    neg_chunk = 1024
    ckpt_neg = 0 if int(requested_checkpoint_neg_graphs) < 0 else (1 if int(requested_checkpoint_neg_graphs) else 0)
    workers = (0 if high_vram else 4) if int(requested_workers) <= 0 else int(requested_workers)
    cache_sz = (80000 if high_vram else 15000) if int(requested_worker_cache_size) <= 0 else int(requested_worker_cache_size)
    prefetch = (16 if high_vram else 6) if int(requested_prefetch_depth) <= 0 else int(requested_prefetch_depth)
    scale = (eff_bs / 256.0) ** 0.5
    return {
        "batch_size": bs,
        "grad_accum": grad_accum,
        "effective_batch_size": eff_bs,
        "max_neg_per_batch": max_neg,
        "neg_encode_chunk": neg_chunk,
        "checkpoint_neg_graphs": ckpt_neg,
        "workers": workers,
        "worker_cache_size": cache_sz,
        "prefetch_depth": prefetch,
        "lr_dreams_top": float(f"{8e-5 * scale:.6g}"),
        "lr_graphormer": float(f"{8e-5 * scale:.6g}"),
        "lr_mol_cond": float(f"{4e-4 * scale:.6g}"),
        "lr_heads": float(f"{6e-4 * scale:.6g}"),
    }


def verify_local_banned_keys(banned_path: str | Path) -> dict[str, Any]:
    """Fail-closed verification that `--banned-keys` exists, matches pinned SHA-256 (if default), and covers all holdouts."""
    p = Path(banned_path)
    banned = read_key_file(p, required=True)
    if not banned:
        raise RuntimeError(f"--banned-keys file is empty: {p}")
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    default_pin_verified = False
    if p.resolve() == DEFAULT_BANNED.resolve():
        if sha != DEFAULT_BANNED_KEYS_SHA256:
            raise RuntimeError(
                f"Default banned-keys SHA-256 mismatch for {p}: "
                f"got {sha}, expected {DEFAULT_BANNED_KEYS_SHA256}. "
                f"Refusing to run because unseen holdout/Public-NP/GNPS keys may have been altered."
            )
        default_pin_verified = True
    frozen_dir = INPUTS.parent / "legacy-pipeline" / "benchmark" / "frozen"
    eval_index = INPUTS / "evaluation" / "index.json"
    if not eval_index.is_file():
        raise FileNotFoundError(f"Required evaluation catalog index not found: {eval_index}")
    cov = verify_banned_keys_cover_holdouts(banned, frozen_dir=frozen_dir)
    return {
        "path": str(p),
        "n_keys": len(banned),
        "sha256": sha,
        "default_sha256_verified": default_pin_verified,
        "holdouts_verified": True,
        **cov,
    }


def check_no_silent_clobber(
    out_local: Path,
    local_resume: Path | None,
    *,
    overwrite: bool,
    kind: str,
) -> None:
    """Refuse to start a fresh training run over existing best checkpoints/metrics without `--overwrite`."""
    if kind != "train" or local_resume is not None or overwrite:
        return
    if not out_local.is_dir():
        return
    existing = [fn for fn in CLOBBER_GUARD_FILES if (out_local / fn).is_file()]
    if existing:
        raise FileExistsError(
            f"Refusing to start a fresh training run in {out_local}: found existing {existing} "
            f"without resume_state.pt. Pass --overwrite to replace them, provide --resume <path>, "
            f"or choose a new --run-name."
        )


RESUME_CARRY_FILES: tuple[str, ...] = (
    "best_ema.pt",
    "best_ema.record.json",
    "best.pt",
    "best.record.json",
    "metrics.jsonl",
    "train.log",
)
RESUME_SYNC_INTERVAL_S: float = 7200.0  # 120 min (~every 2 epochs on L4/A100)


def _collect_resume_carry_uploads(local_resume: Path, out_local: Path, run_name: str) -> list[tuple[Path, str]]:
    """Stage existing best checkpoints & logs alongside `resume_state.pt` so resumed runs never lose best_ema.pt or metrics.jsonl."""
    rem_out = f"/content/work/out/{run_name}"
    search_dirs = [local_resume.parent]
    if out_local.resolve() != local_resume.parent.resolve():
        search_dirs.append(out_local)
    uploads: list[tuple[Path, str]] = []
    for fn in RESUME_CARRY_FILES:
        for d in search_dirs:
            cand = d / fn
            if cand.is_file():
                uploads.append((cand, f"{rem_out}/{fn}"))
                break
    return uploads


def _quarantine_local_if_health_gate_failed(
    out_local: Path,
    run_name: str,
    *,
    strict_health_gate: bool = True,
) -> list[str]:
    """Quarantine any mid-run-synced local `best*.pt` if `<run_name>.json` reports an enforced health-gate failure."""
    if not strict_health_gate:
        return []
    rec_p = out_local / f"{run_name}.json"
    if not rec_p.is_file():
        return []
    try:
        rec = json.loads(rec_p.read_text())
    except Exception:
        return []
    hg = rec.get("health_gate") or {}
    terminal_fail = bool(rec.get("health_gate_terminal_failure", False))
    enforced = bool(hg.get("enforced", False))
    passed = bool(rec.get("health_gate_passed", hg.get("health_gate_passed", True)))
    if not (terminal_fail or (enforced and not passed)):
        return []
    quarantined: list[str] = []
    for stem in ("best", "best_ema"):
        pt_p = out_local / f"{stem}.pt"
        if pt_p.is_file():
            dst = out_local / f"{stem}.FAILED_HEALTH_GATE.pt"
            if dst.is_file():
                # Preserve freshly synced remote forensic checkpoint; remove stale mid-run best*.pt
                pt_p.unlink()
            else:
                os.replace(pt_p, dst)
            quarantined.append(f"{stem}.pt")
    return quarantined


def check_cu_budget(gpu: str, fallback_gpus: list[str], epochs: int, max_cu_budget: float, kind: str = "train") -> dict[str, float]:
    if max_cu_budget <= 0:
        raise RuntimeError(f"--max-cu-budget must be positive, got {max_cu_budget}")
    pool = [gpu.upper()] + [g.upper() for g in fallback_gpus if g.upper() != gpu.upper()]
    est: dict[str, float] = {}
    for g in pool:
        if kind == "bench":
            est[g] = round(0.25 * APPROX_CU_PER_HR.get(g, 12.0), 2)
        else:
            _, est[g] = estimate_run_cu(g, epochs)
    worst_g, worst_cu = max(est.items(), key=lambda kv: kv[1])
    if worst_cu > max_cu_budget:
        raise RuntimeError(
            f"Refusing to allocate VM: worst-case {kind} spend ({worst_cu:.2f} CU on {worst_g}, pool={est}) "
            f"exceeds --max-cu-budget={max_cu_budget:.2f} CU"
        )
    return est


def build_code_tarball(out_path: Path) -> Path:
    """Package self-contained code tree needed on Colab (zero build/data/legacy-pipeline)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    include_dirs = ("clean", "pipeline/flare", "pipeline/glacier", "pipeline/isomer_rank")
    include_files = (
        "pipeline/__init__.py",
        "pipeline/paths.py",
        "pipeline/results/flare_v3/scripts/train_flare_v3.py",
    )
    try:
        with tarfile.open(tmp, "w:gz") as tf:
            for rel in include_files:
                p = ROOT / rel
                if not p.is_file():
                    raise FileNotFoundError(f"missing required file: {p}")
                tf.add(p, arcname=rel)
            for rel_d in include_dirs:
                for p in sorted((ROOT / rel_d).rglob("*")):
                    if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo", ".tmp") or p.is_dir():
                        continue
                    tf.add(p, arcname=str(p.relative_to(ROOT)))
        os.replace(tmp, out_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return out_path


def _build_slim_library_from(src_library: Path, dst: Path, banned_path: Path) -> Path:
    """Write temporary slim float32 banned-filtered copy of `src_library` (respecting `--library` override!)."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    cols = [
        "molecule_key", "normalized_smiles", "exact_mass", "adduct", "instrument_class",
        "collision_energy_ev", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities",
    ]
    dst.parent.mkdir(parents=True, exist_ok=True)
    banned = {l.strip() for l in banned_path.read_text().splitlines() if l.strip()}
    banned14 = {k[:14] for k in banned}
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    pf = pq.ParquetFile(src_library)
    avail = set(pf.schema_arrow.names)
    out_cols = [c for c in cols if c in avail] + (["ingest_lib"] if "ingest_lib" in avail else [])
    has_ik14 = "inchikey14" in avail
    read_cols = out_cols + (["inchikey14"] if has_ik14 else [])
    f32_list = pa.list_(pa.float32())
    writer = None
    try:
        for g in range(pf.metadata.num_row_groups):
            tbl = pf.read_row_group(g, columns=read_cols)
            ks_g = tbl.column("molecule_key").to_pylist()
            if has_ik14:
                iks_g = tbl.column("inchikey14").to_pylist()
                m = np.fromiter(
                    (
                        k not in banned and k[:14] not in banned14 and (not ik or str(ik)[:14] not in banned14)
                        for k, ik in zip(ks_g, iks_g)
                    ),
                    bool,
                    tbl.num_rows,
                )
            else:
                m = np.fromiter((k not in banned and k[:14] not in banned14 for k in ks_g), bool, tbl.num_rows)
            if not m.any():
                continue
            if not m.all():
                tbl = tbl.filter(pa.array(m))
            tbl = tbl.set_column(tbl.schema.get_field_index("ms2_mzs"), "ms2_mzs", pc.cast(tbl.column("ms2_mzs"), f32_list))
            tbl = tbl.set_column(
                tbl.schema.get_field_index("ms2_normalized_intensities"),
                "ms2_normalized_intensities",
                pc.cast(tbl.column("ms2_normalized_intensities"), f32_list),
            )
            if writer is None:
                writer = pq.ParquetWriter(tmp, tbl.schema, compression="zstd")
            writer.write_table(tbl)
        assert writer is not None, f"no clean rows found in {src_library}"
        writer.close()
        os.replace(tmp, dst)
    except BaseException:
        if writer is not None:
            writer.close()
        tmp.unlink(missing_ok=True)
        raise
    return dst


def get_or_build_slim_library(src_library: Path, banned_path: Path, cache_dir: Path) -> Path:
    """Return cached slim float32 banned-filtered library keyed by `(size, mtime_ns, sha256(banned)[:16])`.

    Uses a blocking exclusive lockfile plus atomic `.tmp` -> `os.replace` inside `_build_slim_library_from` so
    concurrent runs share one entry safely without clobbering each other. Callers must NEVER delete the returned path.
    """
    import fcntl

    src_library = Path(src_library)
    banned_path = Path(banned_path)
    cache_dir = Path(cache_dir)
    st = src_library.stat()
    banned_sha16 = hashlib.sha256(banned_path.read_bytes()).hexdigest()[:16]
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = cache_dir / f"combined_slim_v2_{st.st_size}_{st.st_mtime_ns}_{banned_sha16}.parquet"
    if cached.is_file() and cached.stat().st_size > 0:
        return cached
    lock_path = cache_dir / f".{cached.name}.lock"
    with open(lock_path, "a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            if cached.is_file() and cached.stat().st_size > 0:
                return cached
            _build_slim_library_from(src_library, cached, banned_path)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    return cached


def resolve_local_resume_path(resume_arg: str, out_local: Path) -> Path | None:
    """Resolve local `resume_state.pt` for staging to a fresh Colab VM (fails fast on missing explicit path)."""
    spec = (resume_arg or "").strip()
    if not spec:
        return None
    if spec == "auto":
        cand = out_local / "resume_state.pt"
        return cand if cand.is_file() else None
    p = Path(spec)
    if not p.is_file():
        raise FileNotFoundError(f"--resume checkpoint not found locally: {p}")
    return p


def build_remote_train_cmd(
    args: argparse.Namespace,
    profile: dict[str, int | float],
    remote_manifests: str,
    *,
    wall_seconds: float,
    remote_resume: str = "",
    epochs_override: int | None = None,
    max_steps_override: int | None = None,
    profile_sync_override: bool | None = None,
    log_every_override: int | None = None,
) -> list[str]:
    epochs = int(epochs_override if epochs_override is not None else args.epochs)
    ckpt_neg = (
        int(profile["checkpoint_neg_graphs"])
        if "checkpoint_neg_graphs" in profile
        else (0 if int(getattr(args, "checkpoint_neg_graphs", -1)) < 0 else (1 if int(args.checkpoint_neg_graphs) else 0))
    )
    cmd = [
        "python3", "-I", "/content/work/pipeline/results/flare_v3/scripts/train_flare_v3.py",
        "--run-name", args.run_name,
        "--ranker-init", "/content/data/ranker_init.pt",
        "--glacier-init", "/content/data/glacier_init.pt",
        "--library", "/content/data/combined_slim.parquet",
        "--banned-keys", "/content/data/banned_keys.txt",
        "--out-dir", f"/content/work/out/{args.run_name}",
        "--attention-mask-mode", "key",
        "--use-instrument-token", "1",
        "--use-simulated-inst-token", str(int(getattr(args, "use_simulated_inst_token", 1))),
        "--strip-stereo", str(int(getattr(args, "strip_stereo", 1))),
        "--strict-health-gate", str(int(getattr(args, "strict_health_gate", 1))),
        "--d-int", str(args.d_int),
        "--proj-kind", args.proj_kind,
        "--condition-molecule", "1",
        "--max-scale", str(args.max_scale),
        "--epochs", str(epochs),
        "--batch-size", str(profile["batch_size"]),
        "--grad-accum", str(profile["grad_accum"]),
        "--k-negatives", str(args.k_negatives),
        "--max-neg-per-batch", str(profile["max_neg_per_batch"]),
        "--neg-encode-chunk", str(profile["neg_encode_chunk"]),
        "--checkpoint-neg-graphs", str(ckpt_neg),
        "--curriculum-final-share", str(args.curriculum_final_share),
        "--condition-dropout", str(args.condition_dropout),
        "--energy-dropout", "0.50",
        "--unfreeze-top-layers", str(args.unfreeze_top_layers),
        "--lr-dreams-top", str(profile["lr_dreams_top"]),
        "--dreams-layer-decay", str(args.dreams_layer_decay),
        "--lr-graphormer", str(profile["lr_graphormer"]),
        "--lr-mol-cond", str(profile["lr_mol_cond"]),
        "--lr-heads", str(profile["lr_heads"]),
        "--hard-isomer-weight", str(args.hard_isomer_weight),
        "--mask-mismatched-conditions", "1",
        "--min-same-cond-negs", "1",
        "--val-exact-formula-panel", "/content/data/val_exact_formula_panel.parquet",
        "--exact-formula-negatives", "/content/data/exact_formula_negatives_clean.parquet",
        "--train-molecule-formulas", "/content/data/train_molecule_formulas.parquet",
        "--val-in-neg-pool-frac", str(float(getattr(args, "val_in_neg_pool_frac", 0.5))),
        "--val-select-metric", str(getattr(args, "val_select_metric", "in_neg_pool")),
        "--workers", str(int(profile.get("workers", 0))),
        "--worker-cache-size", str(int(profile.get("worker_cache_size", 80000))),
        "--prefetch-depth", str(int(profile.get("prefetch_depth", 16))),
        "--max-wall-seconds", str(wall_seconds),
    ]
    if remote_manifests:
        cmd += ["--simulated-manifests", remote_manifests]
    if args.simulated_adduct_weights:
        cmd += ["--simulated-adduct-weights", args.simulated_adduct_weights]
    if remote_resume:
        cmd += ["--resume", remote_resume]
    max_steps = max_steps_override if max_steps_override is not None else args.max_steps_per_epoch
    if max_steps:
        cmd += ["--max-steps-per-epoch", str(max_steps)]
    prof_sync = bool(profile_sync_override) if profile_sync_override is not None else bool(getattr(args, "profile_sync", 0))
    if prof_sync:
        cmd += ["--profile-sync", "1"]
    log_ev = log_every_override if log_every_override is not None else getattr(args, "log_every", 50)
    if log_ev and int(log_ev) != 50:
        cmd += ["--log-every", str(int(log_ev))]
    seed = int(getattr(args, "seed", 0))
    if seed != 0:
        cmd += ["--seed", str(seed)]
    return cmd


def cmd_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Strict 0-CU dry-run verifying local inputs, zero-leakage prep, multi-manifests, code tarball, and CU budget."""
    fb = [g.strip().upper() for g in str(args.fallback_gpu or "").split(",") if g.strip()]
    est_cu = check_cu_budget(args.gpu, fb, args.epochs, args.max_cu_budget, kind="train")
    profile = resolve_vram_profile(
        args.gpu, args.batch_size, args.grad_accum, args.max_neg_per_batch, args.k_negatives,
        requested_checkpoint_neg_graphs=args.checkpoint_neg_graphs,
        requested_workers=getattr(args, "workers", 0),
        requested_worker_cache_size=getattr(args, "worker_cache_size", 0),
        requested_prefetch_depth=getattr(args, "prefetch_depth", 0),
    )
    wall_by_gpu = {
        g: resolve_wall_seconds(g, args.epochs, args.max_wall_seconds)
        for g in ([args.gpu.upper()] + [x for x in fb if x != args.gpu.upper()])
    }
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        tar_p = Path(td) / f"flare_v3_code_{args.run_name}.tar.gz"
        build_code_tarball(tar_p)
        tar_mb = round(tar_p.stat().st_size / 1e6, 3)
        tar_sha = hashlib.sha256(tar_p.read_bytes()).hexdigest()

    manifests = args.simulated_manifests
    resolved_sources: list[dict[str, Any]] = []
    mol_info: list[dict[str, Any]] = []
    if manifests:
        sources, mol_paths = resolve_simulated_manifests(manifests)
        for sname, spath in sources:
            resolved_sources.append({
                "source": sname,
                "path": str(spath),
                "exists": spath.is_file(),
                "mb": round(spath.stat().st_size / 1e6, 1) if spath.is_file() else 0.0,
            })
        mol_info = [
            {"path": str(mp), "exists": mp.is_file(), "mb": round(mp.stat().st_size / 1e6, 1) if mp.is_file() else 0.0}
            for mp in mol_paths
        ]

    prep_checks = {
        "ranker_init": Path(args.ranker_init).is_file(),
        "glacier_init": Path(args.glacier_init).is_file(),
        "combined_library": Path(args.library).is_file(),
        "banned_keys": Path(args.banned_keys).is_file(),
        "val_exact_formula_panel": Path(args.val_exact_formula_panel).is_file(),
        "exact_formula_negatives": Path(args.exact_formula_negatives).is_file(),
        "train_molecule_formulas": Path(args.train_molecule_formulas).is_file(),
    }
    local_resume = resolve_local_resume_path(args.resume, FV3_BUILD / args.run_name)
    banned_check = verify_local_banned_keys(args.banned_keys) if Path(args.banned_keys).is_file() else {"path": str(args.banned_keys), "n_keys": 0, "holdouts_verified": False}
    remote_resume = "/content/data/resume_state.pt" if local_resume is not None else ""
    remote_m = ",".join(f"/content/data/sim_{i}.json" for i in range(len([x for x in manifests.split(",") if x.strip()])))
    plan = {
        "mode": "plan_0cu",
        "run_name": args.run_name,
        "session_name": args.session,
        "session_config": str(sess_cfg(args.session, mkdir=False)),
        "gpu_primary": args.gpu.upper(),
        "gpu_fallbacks": fb,
        "est_cu_by_gpu": est_cu,
        "est_hours_primary": estimate_run_cu(args.gpu, args.epochs)[0],
        "wall_seconds_by_gpu": wall_by_gpu,
        "max_cu_budget": args.max_cu_budget,
        "vram_profile_primary": profile,
        "strip_stereo": bool(getattr(args, "strip_stereo", 1)),
        "use_simulated_inst_token": bool(getattr(args, "use_simulated_inst_token", 1)),
        "strict_health_gate": bool(getattr(args, "strict_health_gate", 1)),
        "val_in_neg_pool_frac": float(getattr(args, "val_in_neg_pool_frac", 0.5)),
        "val_select_metric": str(getattr(args, "val_select_metric", "in_neg_pool")),
        "code_tarball_mb": tar_mb,
        "code_tarball_sha256": tar_sha[:16],
        "local_resume_state": (str(local_resume) if local_resume is not None else None),
        "inputs_verified": prep_checks,
        "banned_keys_audit": banned_check,
        "all_inputs_ready": all(prep_checks.values()) and all(s["exists"] for s in resolved_sources) and all(m["exists"] for m in mol_info),
        "simulated_sources": resolved_sources,
        "simulated_mol_tables": mol_info,
        "remote_train_cmd": " ".join(
            build_remote_train_cmd(args, profile, remote_m, wall_seconds=wall_by_gpu[args.gpu.upper()], remote_resume=remote_resume)
        ),
    }
    print(json.dumps(plan, indent=2))
    return plan


def _remote_exists(session: str, cfg_path: Path, remote_path: str) -> bool:
    import colab_ops

    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    sf = COLAB_DIR / f"_exists_{session}_{os.getpid()}.py"
    sf.write_text(f"import os; print('EX:' + ('1' if os.path.isfile({remote_path!r}) else '0'), flush=True)\n")
    try:
        res = colab_ops.exec_with_retry(session, sf, remote_timeout=45, local_timeout=60.0, retries=2, sentinel="EX:", config=cfg_path)
        return "EX:1" in res.stdout
    finally:
        sf.unlink(missing_ok=True)


def _remote_existing_files(session: str, cfg_path: Path, rem_dir: str, names: list[str]) -> set[str]:
    import colab_ops

    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    sf = COLAB_DIR / f"_exists_batch_{session}_{os.getpid()}.py"
    sf.write_text(
        "import json, os\n"
        f"base = {rem_dir!r}\n"
        f"names = {list(names)!r}\n"
        "found = [n for n in names if os.path.isfile(os.path.join(base, n))]\n"
        "print('EX_BATCH:' + json.dumps(found), flush=True)\n"
    )
    try:
        res = colab_ops.exec_with_retry(
            session, sf, remote_timeout=45, local_timeout=60.0, retries=2, sentinel="EX_BATCH:", config=cfg_path
        )
        for line in res.stdout.splitlines():
            if line.startswith("EX_BATCH:"):
                return set(json.loads(line[len("EX_BATCH:"):]))
        return set()
    finally:
        sf.unlink(missing_ok=True)


def _sync_remote_outputs(
    session: str,
    cfg_path: Path,
    run_name: str,
    out_local: Path,
    *,
    include_ckpt: bool,
    include_resume: bool = False,
    require_final: bool,
    include_failed_quarantine: bool = False,
) -> None:
    """Download outputs via SHA-256-verified atomic `_fv2.download_chunked_parallel` (`COLAB_OPERATIONS.md §4.3`)."""
    import colab_ops
    from pipeline.results.flare_v2.scripts import colab_flare_v2 as _fv2

    colab_ops.C.COLAB_DIR = COLAB_DIR
    _fv2.COLAB_DIR = COLAB_DIR
    out_local.mkdir(parents=True, exist_ok=True)
    rem_dir = f"/content/work/out/{run_name}"
    required_files = [
        "best_ema.pt",
        "best_ema.record.json",
        "metrics.jsonl",
        f"{run_name}.json",
    ]
    optional_files = [
        "best.pt",
        "best.record.json",
        "last.pt",
        "last.record.json",
        *(["resume_state.pt"] if include_resume else []),
        "train.log",
    ]
    if require_final:
        existing = _remote_existing_files(session, cfg_path, rem_dir, required_files + optional_files)
        for fn in required_files:
            if fn not in existing:
                raise RuntimeError(f"Required final artifact missing on remote VM: {rem_dir}/{fn}")
        for fn in required_files:
            _fv2.download_chunked_parallel(
                session, f"{rem_dir}/{fn}", out_local / fn, chunk_mb=25, max_workers=8, retries=3, config=cfg_path
            )
        for fn in optional_files:
            if fn in existing:
                _fv2.download_chunked_parallel(
                    session, f"{rem_dir}/{fn}", out_local / fn, chunk_mb=25, max_workers=8, retries=3, config=cfg_path
                )
        return

    # Mid-run periodic sync: terminal status JSON first, logs/records always, best_ema.pt every ~30m, heavy resume_state.pt every ~120m
    targets = [f"{run_name}.json", "metrics.jsonl", "best_ema.record.json"]
    if include_ckpt:
        targets.append("best_ema.pt")
    if include_failed_quarantine:
        targets.extend(["best_ema.FAILED_HEALTH_GATE.pt", "best.FAILED_HEALTH_GATE.pt", "train.log"])
    if include_resume:
        targets.append("resume_state.pt")
    existing = _remote_existing_files(session, cfg_path, rem_dir, targets)
    for fn in targets:
        if fn in existing:
            _fv2.download_chunked_parallel(
                session, f"{rem_dir}/{fn}", out_local / fn, chunk_mb=25, max_workers=8, retries=3, config=cfg_path
            )


def _stage_and_run_colab(args: argparse.Namespace, kind: str) -> None:
    if not getattr(args, "confirm_gpu_spend", False):
        raise SystemExit(
            f"Refusing to run {kind!r} without --confirm-gpu-spend (explicit user authorization required before allocating any Colab GPU VM)."
        )
    out_local = FV3_BUILD / args.run_name
    # Fail fast locally BEFORE allocating any VM if --resume, existing run clobber, or --banned-keys fails!
    local_resume = resolve_local_resume_path(args.resume, out_local) if kind == "train" else None
    check_no_silent_clobber(
        out_local,
        local_resume,
        overwrite=bool(getattr(args, "overwrite", False)),
        kind=kind,
    )
    verify_local_banned_keys(args.banned_keys)
    fb = [g.strip().upper() for g in str(args.fallback_gpu or "").split(",") if g.strip()]
    est_cu = check_cu_budget(args.gpu, fb, args.epochs if kind == "train" else 1, args.max_cu_budget, kind=kind)

    import colab_ops
    from pipeline.results.flare_v2.scripts import colab_flare_v2 as _fv2

    colab_ops.C.COLAB_DIR = COLAB_DIR
    _fv2.COLAB_DIR = COLAB_DIR
    cfg_path = sess_cfg(args.session)
    u0 = colab_ops.run_colab("usage", timeout=60.0, config=cfg_path)
    colab_ops.run_colab("sessions", timeout=60.0, config=cfg_path)
    cu_before = _parse_cu_balance(u0.stdout)

    allocated_gpu: str | None = None
    t0 = time.monotonic()
    tar_p = COLAB_DIR / f"flare_v3_code_{args.run_name}.tar.gz"
    slim_cache_dir = (OUT / "colab_cache") if COLAB_DIR == (OUT / "flare_v3" / "colab") else (COLAB_DIR / "cache")
    tmp_manifests: list[Path] = []
    out_local.mkdir(parents=True, exist_ok=True)
    pulled_ok = False
    try:
        build_code_tarball(tar_p)
        slim_p = get_or_build_slim_library(Path(args.library), Path(args.banned_keys), slim_cache_dir)

        allocated_gpu = colab_ops.allocate_session(
            args.session, args.gpu, high_mem=True, fallback_gpu=",".join(fb), config=cfg_path,
        )
        profile = resolve_vram_profile(
            allocated_gpu, args.batch_size, args.grad_accum, args.max_neg_per_batch, args.k_negatives,
            requested_checkpoint_neg_graphs=args.checkpoint_neg_graphs,
            requested_workers=getattr(args, "workers", 0),
            requested_worker_cache_size=getattr(args, "worker_cache_size", 0),
            requested_prefetch_depth=getattr(args, "prefetch_depth", 0),
        )
        wall_s = resolve_wall_seconds(allocated_gpu, 1 if kind == "bench" else args.epochs, args.max_wall_seconds)

        _fv2.upload_chunked_parallel(args.session, tar_p, "/content/code.tar.gz", config=cfg_path)
        setup_py = COLAB_DIR / f"_setup_{args.session}.py"
        rem_out_dir = f"/content/work/out/{args.run_name}"
        setup_py.write_text(
            "import os, subprocess, sys, tarfile\n"
            f"os.makedirs('/content/work', exist_ok=True); os.makedirs('/content/data', exist_ok=True); os.makedirs({rem_out_dir!r}, exist_ok=True)\n"
            "with tarfile.open('/content/code.tar.gz', 'r:gz') as tf: tf.extractall('/content/work')\n"
            "for pkg in ('rdkit', 'pyarrow', 'numba'):\n"
            "    try: __import__(pkg)\n"
            "    except ImportError: subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pkg])\n"
            "print('SETUP_OK', flush=True)\n"
        )
        try:
            colab_ops.exec_with_retry(args.session, setup_py, remote_timeout=300, local_timeout=330.0, sentinel="SETUP_OK", config=cfg_path)
        finally:
            setup_py.unlink(missing_ok=True)

        all_uploads: list[tuple[Path, str]] = [
            (Path(args.ranker_init), "/content/data/ranker_init.pt"),
            (Path(args.glacier_init), "/content/data/glacier_init.pt"),
            (Path(args.banned_keys), "/content/data/banned_keys.txt"),
            (Path(args.val_exact_formula_panel), "/content/data/val_exact_formula_panel.parquet"),
            (Path(args.exact_formula_negatives), "/content/data/exact_formula_negatives_clean.parquet"),
            (Path(args.train_molecule_formulas), "/content/data/train_molecule_formulas.parquet"),
            (slim_p, "/content/data/combined_slim.parquet"),
        ]
        remote_resume = ""
        if local_resume is not None:
            all_uploads.append((local_resume, "/content/data/resume_state.pt"))
            all_uploads.extend(_collect_resume_carry_uploads(local_resume, out_local, args.run_name))
            remote_resume = "/content/data/resume_state.pt"

        remote_manifest_paths: list[str] = []
        if args.simulated_manifests:
            raw_items = [Path(x.strip()) for x in args.simulated_manifests.split(",") if x.strip()]
            uploaded_files: dict[str, str] = {}
            for mi, mp in enumerate(raw_items):
                sources_i, mpaths_i = resolve_simulated_manifests(str(mp))
                mol_local = mpaths_i[0]
                mol_key = str(mol_local.resolve())
                if mol_key not in uploaded_files:
                    mol_rem = f"/content/data/sim_mols_{mi}.parquet"
                    all_uploads.append((mol_local, mol_rem))
                    uploaded_files[mol_key] = mol_rem
                rem_datasets: dict[str, dict[str, str]] = {}
                for sname, spath in sources_i:
                    skey = str(spath.resolve())
                    if skey not in uploaded_files:
                        s_rem = f"/content/data/sim_{mi}_{sname}.parquet"
                        all_uploads.append((spath, s_rem))
                        uploaded_files[skey] = s_rem
                    rem_datasets[sname] = {"path": uploaded_files[skey]}
                loc_m = COLAB_DIR / f"_tmp_sim_manifest_{args.run_name}_{mi}.json"
                loc_m.write_text(json.dumps({"molecules_table": {"path": uploaded_files[mol_key]}, "datasets": rem_datasets}, indent=2))
                tmp_manifests.append(loc_m)
                rem_m = f"/content/data/sim_{mi}.json"
                all_uploads.append((loc_m, rem_m))
                remote_manifest_paths.append(rem_m)

        _fv2.upload_batch_parallel(args.session, all_uploads, chunk_mb=35, max_workers=12, config=cfg_path)

        # 30 optimizer steps (= 30 * grad_accum micro-steps, e.g. 60 on A100): head_warmup=15 + 15 unfrozen steady-state steps
        bench_steps = (30 * int(profile["grad_accum"])) if not args.max_steps_per_epoch else args.max_steps_per_epoch
        cmd = build_remote_train_cmd(
            args,
            profile,
            ",".join(remote_manifest_paths),
            wall_seconds=wall_s,
            remote_resume=remote_resume,
            epochs_override=(1 if kind == "bench" else None),
            max_steps_override=(bench_steps if kind == "bench" else None),
            profile_sync_override=(True if kind == "bench" else None),
            log_every_override=(5 if kind == "bench" and args.log_every == 50 else None),
        )
        t_last_resume_sync = [time.monotonic()]

        def _midrun_sync(include_ckpt: bool = False) -> None:
            now_m = time.monotonic()
            do_res = bool(include_ckpt and (now_m - t_last_resume_sync[0]) >= RESUME_SYNC_INTERVAL_S)
            _sync_remote_outputs(
                args.session, cfg_path, args.run_name, out_local,
                include_ckpt=include_ckpt, include_resume=do_res, require_final=False,
            )
            if do_res:
                t_last_resume_sync[0] = time.monotonic()

        _fv2._run_bg_to_file(
            args.session,
            cfg_path,
            f"{args.run_name}_{kind}",
            cmd,
            out_local / f"driver_{kind}.log",
            poll_sec=45,
            max_seconds=wall_s + 1800.0,
            max_idle_seconds=1200.0,
            sync_cb=(_midrun_sync if kind == "train" else None),
            sync_interval_s=1200.0,
            min_sync_gap_s=300.0,
            ckpt_sync_interval_s=1800.0,
        )
        _sync_remote_outputs(
            args.session, cfg_path, args.run_name, out_local,
            include_ckpt=True, include_resume=(kind == "train"), require_final=True,
        )
        pulled_ok = True
        from pipeline.flare.model import FlareMaxSimModel
        FlareMaxSimModel.load(out_local / "best_ema.pt", device="cpu")
    finally:
        tar_p.unlink(missing_ok=True)
        for tm in tmp_manifests:
            tm.unlink(missing_ok=True)
        if allocated_gpu is not None:
            if not pulled_ok:
                try:
                    _sync_remote_outputs(
                        args.session, cfg_path, args.run_name, out_local,
                        include_ckpt=True, include_resume=(kind == "train"), require_final=False,
                        include_failed_quarantine=True,
                    )
                except BaseException:
                    pass
                _quarantine_local_if_health_gate_failed(
                    out_local, args.run_name, strict_health_gate=bool(getattr(args, "strict_health_gate", 1))
                )
            colab_ops.run_colab("stop", "-s", args.session, timeout=120.0, check=False, config=cfg_path)
            u1 = colab_ops.run_colab("usage", timeout=60.0, check=False, config=cfg_path)
            colab_ops.run_colab("sessions", timeout=60.0, check=False, config=cfg_path)
            cu_after = _parse_cu_balance(u1.stdout)
            _append_cu_ledger({
                "run_name": args.run_name,
                "action": kind,
                "session": args.session,
                "gpu": allocated_gpu,
                "est_cu": est_cu,
                "cu_before": cu_before,
                "cu_after": cu_after,
                "cu_spent": round(cu_before - cu_after, 3) if (cu_before is not None and cu_after is not None) else None,
                "elapsed_s": round(time.monotonic() - t0, 1),
            })


def cmd_attach(args: argparse.Namespace) -> None:
    """Attach cleanly to an already-running remote FLARE v3 session, sync periodically, download verified outputs, and stop."""
    import colab_ops
    from pipeline.results.flare_v2.scripts import colab_flare_v2 as _fv2

    colab_ops.C.COLAB_DIR = COLAB_DIR
    _fv2.COLAB_DIR = COLAB_DIR
    cfg_path = sess_cfg(args.session, mkdir=False)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"missing session config for attach: {cfg_path}")
    out_local = FV3_BUILD / args.run_name
    out_local.mkdir(parents=True, exist_ok=True)
    driver_log = out_local / "driver_train.log"
    off_file = driver_log.with_suffix(".offset")
    init_off = int(off_file.read_text().strip() or "0") if off_file.is_file() else (driver_log.stat().st_size if driver_log.is_file() else 0)
    wall_s = resolve_wall_seconds(args.gpu, args.epochs, args.max_wall_seconds)
    t_last_resume_sync = [time.monotonic()]

    def _attach_sync(include_ckpt: bool = False) -> None:
        now_m = time.monotonic()
        do_res = bool(include_ckpt and (now_m - t_last_resume_sync[0]) >= RESUME_SYNC_INTERVAL_S)
        _sync_remote_outputs(
            args.session, cfg_path, args.run_name, out_local,
            include_ckpt=include_ckpt, include_resume=do_res, require_final=False,
        )
        if do_res:
            t_last_resume_sync[0] = time.monotonic()

    pulled_ok = False
    try:
        _fv2._poll_bg_to_file(
            args.session,
            cfg_path,
            f"{args.run_name}_train",
            driver_log,
            poll_sec=45,
            max_seconds=wall_s + 1800.0,
            max_idle_seconds=1200.0,
            initial_offset=init_off,
            offset_file=off_file,
            sync_cb=_attach_sync,
            sync_interval_s=1200.0,
            min_sync_gap_s=300.0,
            ckpt_sync_interval_s=1800.0,
        )
        _sync_remote_outputs(args.session, cfg_path, args.run_name, out_local, include_ckpt=True, include_resume=True, require_final=True)
        pulled_ok = True
        from pipeline.flare.model import FlareMaxSimModel
        FlareMaxSimModel.load(out_local / "best_ema.pt", device="cpu")
    finally:
        if not pulled_ok:
            try:
                _sync_remote_outputs(
                    args.session, cfg_path, args.run_name, out_local,
                    include_ckpt=True, include_resume=True, require_final=False,
                    include_failed_quarantine=True,
                )
            except BaseException:
                pass
            _quarantine_local_if_health_gate_failed(
                out_local, args.run_name, strict_health_gate=bool(getattr(args, "strict_health_gate", 1))
            )
        colab_ops.run_colab("stop", "-s", args.session, timeout=120.0, check=False, config=cfg_path)
        u1 = colab_ops.run_colab("usage", timeout=60.0, check=False, config=cfg_path)
        colab_ops.run_colab("sessions", timeout=60.0, check=False, config=cfg_path)
        _append_cu_ledger({"run_name": args.run_name, "action": "attach", "session": args.session, "cu_after": _parse_cu_balance(u1.stdout)})


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="FLARE v3 Colab A100/L4/H100 Launcher")
    ap.add_argument("action", choices=("plan", "bench", "train", "attach"))
    ap.add_argument("--run-name", default="flare_v3_a100")
    ap.add_argument("-s", "--session", default="flare-v3-train")
    ap.add_argument("--gpu", default="A100", choices=("H100", "G4", "A100", "L4"))
    ap.add_argument("--fallback-gpu", default="L4")
    ap.add_argument("--max-cu-budget", type=float, default=180.0)
    ap.add_argument("--confirm-gpu-spend", action="store_true", help="Required for bench/train to prevent unapproved GPU allocation.")
    ap.add_argument("--epochs", type=int, default=14, help="14 epochs completes full cosine LR schedule cleanly under Colab 24h cap (~16.6h / 38.6 CU on L4; pass 16 on A100)")
    ap.add_argument("--batch-size", type=int, default=0, help="0 = VRAM-auto (128 on A100/H100/G4, 64 on L4)")
    ap.add_argument("--grad-accum", type=int, default=0, help="0 = VRAM-auto (2 on A100/H100/G4, 4 on L4 -> eff B=256)")
    ap.add_argument("--strip-stereo", type=int, default=1, help="1 (default v3.1): canonical stereo stripping; 0: legacy")
    ap.add_argument("--use-simulated-inst-token", type=int, default=1, help="1 (default v3.1): separate simulated_timsTOF token (idx 7)")
    ap.add_argument("--strict-health-gate", type=int, default=1, help="1 (default v3.1): fail closed & exit non-zero on health gate failure")
    ap.add_argument("--val-in-neg-pool-frac", type=float, default=0.5, help="Fraction of internal val mols left in exact-formula neg pool as honest hidden-test proxy (0.0 = legacy)")
    ap.add_argument("--val-select-metric", default="in_neg_pool", choices=("in_neg_pool", "all"))
    ap.add_argument("--workers", type=int, default=0, help="0 = RAM-safe auto (4 on L4, auto on A100+)")
    ap.add_argument("--worker-cache-size", type=int, default=0, help="0 = RAM-safe auto (15000 on L4, 80000 on A100+)")
    ap.add_argument("--prefetch-depth", type=int, default=0, help="0 = RAM-safe auto (6 on L4, 16 on A100+)")
    ap.add_argument("--d-int", type=int, default=256)
    ap.add_argument("--proj-kind", default="res_ln", choices=("linear", "res_ln"))
    ap.add_argument("--max-scale", type=float, default=400.0)
    ap.add_argument("--k-negatives", type=int, default=16)
    ap.add_argument("--max-neg-per-batch", type=int, default=0, help="0 = VRAM-auto (batch_size * k_negatives: 2048 on A100+, 1024 on L4)")
    ap.add_argument("--checkpoint-neg-graphs", type=int, default=-1, choices=(-1, 0, 1), help="-1 = profile auto (0 on L4/A100/H100/G4), 0/1 = explicit override")
    ap.add_argument("--curriculum-final-share", type=float, default=1.0)
    ap.add_argument("--condition-dropout", type=float, default=0.10)
    ap.add_argument("--unfreeze-top-layers", type=int, default=-1, help="-1 = unfreeze all DreaMS transformer layers (matches v3/v3.1 runs)")
    ap.add_argument("--dreams-layer-decay", type=float, default=0.75)
    ap.add_argument("--hard-isomer-weight", type=float, default=0.30)
    ap.add_argument("--ranker-init", default=str(DEFAULT_RANKER_INIT))
    ap.add_argument("--glacier-init", default=str(DEFAULT_GLACIER_INIT))
    ap.add_argument("--library", default=str(DEFAULT_COMBINED))
    ap.add_argument("--banned-keys", default=str(DEFAULT_BANNED))
    ap.add_argument("--val-exact-formula-panel", default=str(DEFAULT_VAL_PANEL))
    ap.add_argument("--exact-formula-negatives", default=str(DEFAULT_EXACT_NEG))
    ap.add_argument("--train-molecule-formulas", default=str(DEFAULT_TMF))
    default_manifests = ",".join(
        str(p) for p in (DEFAULT_SIM_FACTORY, DEFAULT_SIM_FACTORY_V2) if p.is_file()
    )
    ap.add_argument("--simulated-manifests", default=default_manifests)
    ap.add_argument(
        "--simulated-adduct-weights",
        default="[M+H]+:40,[M-H]-:25,[M+CH2O2-H]-:15,[M+NH4]+:7,[M+Na]+:7,[M-H2O+H]+:6",
    )
    ap.add_argument("--resume", default="")
    ap.add_argument("--overwrite", action="store_true", help="Allow starting a fresh training run over existing best_ema.pt / best.pt / metrics.jsonl in out_local.")
    ap.add_argument("--max-steps-per-epoch", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--profile-sync", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-wall-seconds", type=float, default=0.0, help="0 = auto-scale per allocated GPU (capped at <= 22h)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.action == "plan":
        cmd_plan(args)
        return
    if args.action in ("bench", "train"):
        _stage_and_run_colab(args, args.action)
        return
    cmd_attach(args)


if __name__ == "__main__":
    main()
