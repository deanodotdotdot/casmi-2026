"""Google Colab orchestrator for Ranker v3 (`A100` / `L4` / `H100` / `G4`).

Operational safety & repo Colab rules (`COLAB_OPERATIONS.md §4.3`):
  - Strict `0 CU` `plan` dry-run mode (NEVER invokes `colab` CLI; verifies all local inputs, zero-leakage prep,
    multi-simulator manifests, code tarball, VRAM-scaled commands, auto wall-time, and CU estimates).
  - Hard `--confirm-gpu-spend` gate on `bench` / `train` so no GPU VM is ever allocated without explicit approval.
  - Delivers full `k_eff = 16` exact-formula hard negatives per positive:
      * `A100 / H100 / G4`: `batch_size=512, max_neg_per_batch=8192` (`512 * 16 = 8192`).
      * `L4`: `batch_size=256, max_neg_per_batch=4096` (`256 * 16 = 4096`).
  - Auto-scales `--max-wall-seconds` to the allocated GPU's estimated duration (+ ~4 GB upload & ~15 min CPU
    hybrid featurization cushion x 1.35) so L4 fallback runs are never prematurely terminated.
  - Periodic mid-run sync via `download_chunked_parallel` (SHA-256 verified + atomic `.tmp` rename) pulling `metrics.jsonl`,
    `<run_name>.json`, `best_ema.pt`, `best_ema.record.json`, and `resume_state.pt` every ~20-30 min; final download
    fails fast on missing required artifacts.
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
from pipeline.isomer_rank.hybrid_cache import read_hybrid_cache_header  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.flare_v3.scripts.colab_flare_v3 import (  # noqa: E402
    DEFAULT_BANNED_KEYS_SHA256,
    MAX_AUTO_WALL_SECONDS,
    _build_slim_library_from,
    _collect_resume_carry_uploads,
    _quarantine_local_if_health_gate_failed,
    check_no_silent_clobber,
    get_or_build_slim_library,
    resolve_local_resume_path,
)

RV3_BUILD = OUT / "ranker_v3"
COLAB_DIR = RV3_BUILD / "colab"
CU_LEDGER = COLAB_DIR / "cu_ledger.jsonl"

DREAMS_URL = "https://zenodo.org/records/10997887/files/ssl_model.ckpt?download=1"
DREAMS_SHA256 = "4b73da583a4b4e4abef4bb3ab496dc12f716ed484ea0e4066ad45d6952856fef"

DEFAULT_SIM_FACTORY = Path("/home/dean/mass-spec-exp-sim-factory/build/sim_factory/factory_manifest.json")
DEFAULT_SIM_FACTORY_V2 = Path("/home/dean/mass-spec-exp-sim-factory-v2/build/sim_factory_v2/factory_v2_manifest.json")
DEFAULT_COMBINED = INPUTS / "clean" / "combined.parquet"
DEFAULT_PREP_DIR = Path("/home/dean/mass-spec-exp-flare-v2/build/flare_v2/prep")
DEFAULT_BANNED = DEFAULT_PREP_DIR / "banned_keys_flare_v2.txt"
DEFAULT_EXACT_NEG = DEFAULT_PREP_DIR / "exact_formula_negatives_clean.parquet"
DEFAULT_VAL_PANEL = DEFAULT_PREP_DIR / "val_exact_formula_panel.parquet"
DEFAULT_TMF = Path("/home/dean/mass-spec-exp-ranker-2b/build/ranker_2b/negatives/train_molecule_formulas.parquet")

APPROX_CU_PER_HR: dict[str, float] = {"H100": 18.0, "G4": 5.0, "A100": 12.0, "L4": 2.33}
# Empirically calibrated from Ranker v3 30ep runs with hybrid_cache: A100 ~1.7h, L4 ~6.1h (+ cushion)
EST_HOURS_30EP: dict[str, float] = {"H100": 1.5, "G4": 1.8, "A100": 2.2, "L4": 6.5}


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
    hrs = EST_HOURS_30EP.get(g, 2.75) * (max(int(epochs), 1) / 30.0) + 0.35
    return round(hrs, 2), round(rate * hrs, 2)


def resolve_wall_seconds(gpu: str, epochs: int, requested_wall_seconds: float) -> float:
    """Auto-scale wall-time budget per GPU (+ 1.25 h cushion x 1.35), capped at <= 22.0 h before ~24 h VM cutoff."""
    if requested_wall_seconds > 0:
        return float(requested_wall_seconds)
    est_hrs, _ = estimate_run_cu(gpu, epochs)
    return min(float(int(round((est_hrs * 1.35 + 1.25) * 3600.0))), MAX_AUTO_WALL_SECONDS)


def resolve_vram_profile(
    gpu: str,
    requested_batch: int,
    requested_max_neg: int = 0,
    k_negatives: int = 16,
    requested_grad_accum: int = 0,
) -> dict[str, int | float]:
    """VRAM-aware profile preserving matched `eff_bs=512` & matched LRs across A100 and L4 replicates."""
    g = str(gpu).upper()
    high_vram = g in ("H100", "G4", "A100")
    bs = (512 if high_vram else 256) if requested_batch <= 0 else int(requested_batch)
    ga = max(1, 512 // bs) if requested_grad_accum <= 0 else int(requested_grad_accum)
    eff_bs = bs * ga
    max_neg = (bs * max(int(k_negatives), 1)) if requested_max_neg <= 0 else int(requested_max_neg)
    scale = (eff_bs / 512.0) ** 0.5
    return {
        "batch_size": bs,
        "grad_accum": ga,
        "eff_batch_size": eff_bs,
        "max_neg_per_batch": max_neg,
        "neg_encode_chunk": 2048,
        "lr_pretrained_top": float(f"{8e-5 * scale:.6g}"),
        "lr_cond_tokens": float(f"{4e-4 * scale:.6g}"),
        "lr_fourier_ext": float(f"{1e-4 * scale:.6g}"),
        "lr_new": float(f"{1e-3 * scale:.6g}"),
    }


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
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    include_dirs = ("clean", "pipeline/isomer_rank", "pipeline/flare", "pipeline/glacier")
    include_files = (
        "pipeline/__init__.py",
        "pipeline/paths.py",
        "pipeline/results/ranker_v3/scripts/train_ranker_v3.py",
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


def build_remote_train_cmd(
    args: argparse.Namespace,
    profile: dict[str, int | float],
    remote_manifests: str,
    *,
    wall_seconds: float,
    remote_resume: str = "",
    remote_hybrid_cache: str = "",
    epochs_override: int | None = None,
    max_steps_override: int | None = None,
    profile_sync_override: bool | None = None,
    log_every_override: int | None = None,
) -> list[str]:
    epochs = int(epochs_override if epochs_override is not None else args.epochs)
    cmd = [
        "python3", "-I", "/content/work/pipeline/results/ranker_v3/scripts/train_ranker_v3.py",
        "--run-name", args.run_name,
        "--dreams-checkpoint", "/content/data/ssl_model.ckpt",
        "--library", "/content/data/combined_slim.parquet",
        "--banned-keys", "/content/data/banned_keys.txt",
        "--out-dir", f"/content/work/out/{args.run_name}",
        "--attention-mask-mode", "key",
        "--use-instrument-token", "1",
        "--use-simulated-inst-token", str(int(getattr(args, "use_simulated_inst_token", 1))),
        "--strip-stereo", str(int(getattr(args, "strip_stereo", 1))),
        "--strict-health-gate", str(int(getattr(args, "strict_health_gate", 1))),
        "--structure-encoder", args.structure_encoder,
        "--temperature", str(args.temperature),
        "--learn-temperature", str(args.learn_temperature),
        "--min-temp", str(args.min_temp),
        "--epochs", str(epochs),
        "--batch-size", str(profile["batch_size"]),
        "--grad-accum", str(profile.get("grad_accum", 1)),
        "--condition-dropout", str(args.condition_dropout),
        "--energy-dropout", "0.50",
        "--k-negatives", str(args.k_negatives),
        "--max-neg-per-batch", str(profile["max_neg_per_batch"]),
        "--neg-encode-chunk", str(profile["neg_encode_chunk"]),
        "--unfreeze-top-layers", str(args.unfreeze_top_layers),
        "--lr-pretrained-top", str(profile["lr_pretrained_top"]),
        "--dreams-layer-decay", str(args.dreams_layer_decay),
        "--lr-cond-tokens", str(profile["lr_cond_tokens"]),
        "--lr-fourier-ext", str(profile["lr_fourier_ext"]),
        "--lr-new", str(profile["lr_new"]),
        "--val-exact-formula-panel", "/content/data/val_exact_formula_panel.parquet",
        "--exact-formula-negatives", "/content/data/exact_formula_negatives_clean.parquet",
        "--train-molecule-formulas", "/content/data/train_molecule_formulas.parquet",
        "--val-in-neg-pool-frac", str(float(getattr(args, "val_in_neg_pool_frac", 0.5))),
        "--val-select-metric", str(getattr(args, "val_select_metric", "in_neg_pool")),
        "--max-wall-seconds", str(wall_seconds),
    ]
    if remote_manifests:
        cmd += ["--simulated-manifests", remote_manifests]
    if args.simulated_adduct_weights:
        cmd += ["--simulated-adduct-weights", args.simulated_adduct_weights]
    if remote_resume:
        cmd += ["--resume", remote_resume]
    if remote_hybrid_cache:
        cmd += ["--hybrid-cache", remote_hybrid_cache]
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


def resolve_local_dreams_checkpoint(dreams_arg: str) -> Path | None:
    """Resolve optional local DreaMS checkpoint path (fails fast on missing explicit path)."""
    spec = (dreams_arg or "").strip()
    if not spec:
        return None
    p = Path(spec)
    if not p.is_file():
        raise FileNotFoundError(f"--dreams-checkpoint not found locally: {p}")
    return p


def resolve_local_hybrid_cache(
    path_arg: str,
    *,
    expected_strip_stereo: bool | None = None,
) -> Path | None:
    """Resolve & header-validate optional local HybridFeatureCache path (fails fast on missing or stereo mismatch)."""
    spec = (path_arg or "").strip()
    if not spec:
        return None
    p = Path(spec)
    if not p.is_file():
        raise FileNotFoundError(f"--hybrid-cache not found locally: {p}")
    hdr = read_hybrid_cache_header(p)
    if expected_strip_stereo is not None:
        cache_ss = bool(hdr.get("strip_stereo", False))
        if cache_ss != bool(expected_strip_stereo):
            raise ValueError(
                f"--hybrid-cache stereo-stripping mismatch for {p}: cache has strip_stereo={cache_ss}, "
                f"but run requires --strip-stereo {1 if expected_strip_stereo else 0}. "
                f"Rebuild cache with build_hybrid_cache.py --strip-stereo {1 if expected_strip_stereo else 0}."
            )
    return p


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


def _build_setup_source(download_dreams: bool, run_name: str = "") -> str:
    """Build remote Colab setup script; when `download_dreams=True`, stream Zenodo ckpt with 64 MB progress + SHA-256."""
    mk_out = f"; os.makedirs({f'/content/work/out/{run_name}'!r}, exist_ok=True)" if run_name else ""
    base = (
        "import os, subprocess, sys, tarfile\n"
        f"os.makedirs('/content/work', exist_ok=True); os.makedirs('/content/data', exist_ok=True){mk_out}\n"
        "with tarfile.open('/content/code.tar.gz', 'r:gz') as tf: tf.extractall('/content/work')\n"
        "for pkg in ('rdkit', 'pyarrow'):\n"
        "    try: __import__(pkg)\n"
        "    except ImportError: subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pkg])\n"
    )
    if not download_dreams:
        src = base + "print('SETUP_OK', flush=True)\n"
        compile(src, "<setup_nodl>", "exec")
        return src
    src = (
        "import hashlib, os, subprocess, sys, tarfile, urllib.request\n"
        f"os.makedirs('/content/work', exist_ok=True); os.makedirs('/content/data', exist_ok=True){mk_out}\n"
        "with tarfile.open('/content/code.tar.gz', 'r:gz') as tf: tf.extractall('/content/work')\n"
        "for pkg in ('rdkit', 'pyarrow'):\n"
        "    try: __import__(pkg)\n"
        "    except ImportError: subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pkg])\n"
        "dst = '/content/data/ssl_model.ckpt'\n"
        f"expected = {DREAMS_SHA256!r}\n"
        "def _sha(p):\n"
        "    h = hashlib.sha256()\n"
        "    with open(p, 'rb') as f:\n"
        "        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):\n"
        "            h.update(b)\n"
        "    return h.hexdigest()\n"
        "need_dl = True\n"
        "if os.path.isfile(dst):\n"
        "    if _sha(dst) == expected:\n"
        "        need_dl = False\n"
        "        print(f'DreaMS checkpoint already verified: {dst}', flush=True)\n"
        "    else:\n"
        "        os.remove(dst)\n"
        "if need_dl:\n"
        "    tmp = dst + '.tmp'\n"
        "    chunk_sz = 4 * 1024 * 1024\n"
        "    report_step = 64 * 1024 * 1024\n"
        "    next_report = report_step\n"
        "    total_b = 0\n"
        "    h = hashlib.sha256()\n"
        "    try:\n"
        f"        with urllib.request.urlopen({DREAMS_URL!r}, timeout=120) as resp, open(tmp, 'wb') as out:\n"
        "            cl = resp.headers.get('Content-Length')\n"
        "            total_mb = (int(cl) / (1024 * 1024)) if (cl and cl.isdigit()) else 0.0\n"
        "            while True:\n"
        "                buf = resp.read(chunk_sz)\n"
        "                if not buf:\n"
        "                    break\n"
        "                out.write(buf)\n"
        "                h.update(buf)\n"
        "                total_b += len(buf)\n"
        "                if total_b >= next_report:\n"
        "                    mb = total_b / (1024 * 1024)\n"
        "                    if total_mb > 0:\n"
        "                        print(f'DreaMS download: {mb:.1f} / {total_mb:.1f} MB ({100.0 * mb / total_mb:.1f}%)', flush=True)\n"
        "                    else:\n"
        "                        print(f'DreaMS download: {mb:.1f} MB', flush=True)\n"
        "                    next_report += report_step\n"
        "        got = h.hexdigest()\n"
        "        assert got == expected, f'DreaMS SHA-256 mismatch: {got} != {expected}'\n"
        "        os.replace(tmp, dst)\n"
        "        print(f'DreaMS checkpoint verified ({total_b:,} bytes, sha256={got[:12]}...)', flush=True)\n"
        "    except BaseException:\n"
        "        if os.path.exists(tmp):\n"
        "            os.remove(tmp)\n"
        "        raise\n"
        "print('SETUP_OK', flush=True)\n"
    )
    compile(src, "<setup_zenodo>", "exec")
    return src


def cmd_plan(args: argparse.Namespace) -> dict[str, Any]:
    fb = [g.strip().upper() for g in str(args.fallback_gpu or "").split(",") if g.strip()]
    est_cu = check_cu_budget(args.gpu, fb, args.epochs, args.max_cu_budget, kind="train")
    profile = resolve_vram_profile(
        args.gpu, args.batch_size, args.max_neg_per_batch, args.k_negatives, getattr(args, "grad_accum", 0)
    )
    wall_by_gpu = {
        g: resolve_wall_seconds(g, args.epochs, args.max_wall_seconds)
        for g in ([args.gpu.upper()] + [x for x in fb if x != args.gpu.upper()])
    }
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        tar_p = Path(td) / f"ranker_v3_code_{args.run_name}.tar.gz"
        build_code_tarball(tar_p)
        tar_mb = round(tar_p.stat().st_size / 1e6, 3)
        tar_sha = hashlib.sha256(tar_p.read_bytes()).hexdigest()

    manifests = args.simulated_manifests
    resolved_sources: list[dict[str, Any]] = []
    if manifests:
        sources, _ = resolve_simulated_manifests(manifests)
        for sname, spath in sources:
            resolved_sources.append({
                "source": sname,
                "path": str(spath),
                "exists": spath.is_file(),
                "mb": round(spath.stat().st_size / 1e6, 1) if spath.is_file() else 0.0,
            })

    prep_checks = {
        "combined_library": Path(args.library).is_file(),
        "banned_keys": Path(args.banned_keys).is_file(),
        "val_exact_formula_panel": Path(args.val_exact_formula_panel).is_file(),
        "exact_formula_negatives": Path(args.exact_formula_negatives).is_file(),
        "train_molecule_formulas": Path(args.train_molecule_formulas).is_file(),
    }
    local_resume = resolve_local_resume_path(args.resume, RV3_BUILD / args.run_name)
    local_dreams = resolve_local_dreams_checkpoint(args.dreams_checkpoint)
    local_hybrid_cache = resolve_local_hybrid_cache(
        args.hybrid_cache,
        expected_strip_stereo=bool(getattr(args, "strip_stereo", 1)),
    )
    banned_check = verify_local_banned_keys(args.banned_keys) if Path(args.banned_keys).is_file() else {"path": str(args.banned_keys), "n_keys": 0, "holdouts_verified": False}
    remote_resume = "/content/data/resume_state.pt" if local_resume is not None else ""
    remote_hybrid_cache = "/content/data/hybrid_cache.v1.zst" if local_hybrid_cache is not None else ""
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
        "code_tarball_mb": tar_mb,
        "code_tarball_sha256": tar_sha[:16],
        "local_dreams_checkpoint": (str(local_dreams) if local_dreams is not None else None),
        "local_hybrid_cache": (str(local_hybrid_cache) if local_hybrid_cache is not None else None),
        "local_resume_state": (str(local_resume) if local_resume is not None else None),
        "inputs_verified": prep_checks,
        "banned_keys_audit": banned_check,
        "strip_stereo": bool(getattr(args, "strip_stereo", 1)),
        "use_simulated_inst_token": bool(getattr(args, "use_simulated_inst_token", 1)),
        "strict_health_gate": bool(getattr(args, "strict_health_gate", 1)),
        "val_in_neg_pool_frac": float(getattr(args, "val_in_neg_pool_frac", 0.5)),
        "val_select_metric": str(getattr(args, "val_select_metric", "in_neg_pool")),
        "all_inputs_ready": all(prep_checks.values()) and all(s["exists"] for s in resolved_sources),
        "simulated_sources": resolved_sources,
        "remote_train_cmd": " ".join(
            build_remote_train_cmd(
                args,
                profile,
                remote_m,
                wall_seconds=wall_by_gpu[args.gpu.upper()],
                remote_resume=remote_resume,
                remote_hybrid_cache=remote_hybrid_cache,
            )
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

    # Mid-run periodic sync: terminal status JSON first, logs/records always, best_ema.pt every ~30m, heavy resume_state.pt every ~60m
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
    out_local = RV3_BUILD / args.run_name
    # Fail fast locally BEFORE allocating any VM if --resume, existing run clobber, --dreams-checkpoint, --hybrid-cache, or --banned-keys fails!
    local_resume = resolve_local_resume_path(args.resume, out_local) if kind == "train" else None
    check_no_silent_clobber(
        out_local,
        local_resume,
        overwrite=bool(getattr(args, "overwrite", False)),
        kind=kind,
    )
    local_dreams = resolve_local_dreams_checkpoint(args.dreams_checkpoint)
    local_hybrid_cache = resolve_local_hybrid_cache(
        args.hybrid_cache,
        expected_strip_stereo=bool(getattr(args, "strip_stereo", 1)),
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
    tar_p = COLAB_DIR / f"ranker_v3_code_{args.run_name}.tar.gz"
    slim_cache_dir = (OUT / "colab_cache") if COLAB_DIR == (OUT / "ranker_v3" / "colab") else (COLAB_DIR / "cache")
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
            allocated_gpu, args.batch_size, args.max_neg_per_batch, args.k_negatives, getattr(args, "grad_accum", 0)
        )
        wall_s = resolve_wall_seconds(allocated_gpu, 1 if kind == "bench" else args.epochs, args.max_wall_seconds)

        _fv2.upload_chunked_parallel(args.session, tar_p, "/content/code.tar.gz", config=cfg_path)
        setup_py = COLAB_DIR / f"_setup_{args.session}.py"
        download_dreams = local_dreams is None
        setup_py.write_text(_build_setup_source(download_dreams=download_dreams, run_name=args.run_name))
        try:
            colab_ops.exec_with_retry(
                args.session,
                setup_py,
                remote_timeout=300,
                local_timeout=(1800.0 if download_dreams else 330.0),
                sentinel="SETUP_OK",
                stream=download_dreams,
                config=cfg_path,
            )
        finally:
            setup_py.unlink(missing_ok=True)

        all_uploads: list[tuple[Path, str]] = [
            (Path(args.banned_keys), "/content/data/banned_keys.txt"),
            (Path(args.val_exact_formula_panel), "/content/data/val_exact_formula_panel.parquet"),
            (Path(args.exact_formula_negatives), "/content/data/exact_formula_negatives_clean.parquet"),
            (Path(args.train_molecule_formulas), "/content/data/train_molecule_formulas.parquet"),
            (slim_p, "/content/data/combined_slim.parquet"),
        ]
        if local_dreams is not None:
            all_uploads.append((local_dreams, "/content/data/ssl_model.ckpt"))
        remote_hybrid_cache = ""
        if local_hybrid_cache is not None:
            all_uploads.append((local_hybrid_cache, "/content/data/hybrid_cache.v1.zst"))
            remote_hybrid_cache = "/content/data/hybrid_cache.v1.zst"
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

        bench_steps = 30 if not args.max_steps_per_epoch else args.max_steps_per_epoch
        cmd = build_remote_train_cmd(
            args,
            profile,
            ",".join(remote_manifest_paths),
            wall_seconds=wall_s,
            remote_resume=remote_resume,
            remote_hybrid_cache=remote_hybrid_cache,
            epochs_override=(1 if kind == "bench" else None),
            max_steps_override=(bench_steps if kind == "bench" else None),
            profile_sync_override=(True if kind == "bench" else None),
            log_every_override=(5 if kind == "bench" and args.log_every == 50 else None),
        )
        t_last_resume_sync = [time.monotonic()]

        def _midrun_sync(include_ckpt: bool = False) -> None:
            now_m = time.monotonic()
            do_res = bool(include_ckpt and (now_m - t_last_resume_sync[0]) >= 3600.0)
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
        from pipeline.isomer_rank.model import PairModel
        PairModel.load(out_local / "best_ema.pt", device="cpu")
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
    """Attach cleanly to an already-running remote Ranker v3 session, sync periodically, download verified outputs, and stop."""
    import colab_ops
    from pipeline.results.flare_v2.scripts import colab_flare_v2 as _fv2

    colab_ops.C.COLAB_DIR = COLAB_DIR
    _fv2.COLAB_DIR = COLAB_DIR
    cfg_path = sess_cfg(args.session, mkdir=False)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"missing session config for attach: {cfg_path}")
    out_local = RV3_BUILD / args.run_name
    out_local.mkdir(parents=True, exist_ok=True)
    driver_log = out_local / "driver_train.log"
    off_file = driver_log.with_suffix(".offset")
    init_off = int(off_file.read_text().strip() or "0") if off_file.is_file() else (driver_log.stat().st_size if driver_log.is_file() else 0)
    wall_s = resolve_wall_seconds(args.gpu, args.epochs, args.max_wall_seconds)
    t_last_resume_sync = [time.monotonic()]

    def _attach_sync(include_ckpt: bool = False) -> None:
        now_m = time.monotonic()
        do_res = bool(include_ckpt and (now_m - t_last_resume_sync[0]) >= 3600.0)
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
        from pipeline.isomer_rank.model import PairModel
        PairModel.load(out_local / "best_ema.pt", device="cpu")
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
    ap = argparse.ArgumentParser(description="Ranker v3 Colab A100/L4/H100 Launcher")
    ap.add_argument("action", choices=("plan", "bench", "train", "attach"))
    ap.add_argument("--run-name", default="ranker_v3_hybrid_a100")
    ap.add_argument("-s", "--session", default="ranker-v3-train")
    ap.add_argument("--gpu", default="A100", choices=("H100", "G4", "A100", "L4"))
    ap.add_argument("--fallback-gpu", default="L4")
    ap.add_argument("--max-cu-budget", type=float, default=36.0)
    ap.add_argument("--confirm-gpu-spend", action="store_true", help="Required for bench/train to prevent unapproved GPU allocation.")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=0, help="0 = VRAM-auto (512 on A100+, 256 on L4)")
    ap.add_argument("--grad-accum", type=int, default=0, help="0 = auto for matched eff_bs=512 (1 on A100+, 2 on L4)")
    ap.add_argument("--strip-stereo", type=int, default=1, help="1 (default v3.1): canonical stereo stripping; 0: legacy")
    ap.add_argument("--use-simulated-inst-token", type=int, default=1, help="1 (default v3.1): separate simulated_timsTOF token (idx 7)")
    ap.add_argument("--strict-health-gate", type=int, default=1, help="1 (default v3.1): fail closed & exit non-zero on health gate failure")
    ap.add_argument("--val-in-neg-pool-frac", type=float, default=0.5, help="Fraction of internal val mols left in exact-formula neg pool as honest hidden-test proxy (0.0 = legacy)")
    ap.add_argument("--val-select-metric", default="in_neg_pool", choices=("in_neg_pool", "all"))
    ap.add_argument("--structure-encoder", default="hybrid", choices=("hybrid", "fingerprint"))
    ap.add_argument("--temperature", type=float, default=0.028)
    ap.add_argument("--learn-temperature", type=int, default=1)
    ap.add_argument("--min-temp", type=float, default=0.003)
    ap.add_argument("--condition-dropout", type=float, default=0.10)
    ap.add_argument("--k-negatives", type=int, default=16)
    ap.add_argument("--max-neg-per-batch", type=int, default=0, help="0 = VRAM-auto (batch_size * k_negatives: 8192 on A100+, 4096 on L4)")
    ap.add_argument("--unfreeze-top-layers", type=int, default=-1, help="-1 = unfreeze all DreaMS transformer layers (matches v3/v3.1 runs)")
    ap.add_argument("--dreams-layer-decay", type=float, default=0.75)
    ap.add_argument("--dreams-checkpoint", default="", help="Optional local path to ssl_model.ckpt (uploaded in batch instead of downloading from Zenodo)")
    ap.add_argument("--hybrid-cache", default="", help="Optional local pre-computed HybridFeatureCache (.v1.zst) uploaded in batch to /content/data/hybrid_cache.v1.zst")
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
