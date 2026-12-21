"""Colab GPU orchestrator for GLACIER v3 (Positive + Negative) compliant with `COLAB_OPERATIONS.md`.

Safety & operational invariants:
  - Default GPU preference: `L4` before `A100`/`T4` (`--gpu L4 --fallback-gpu A100,T4`; or `--gpu A100 --fallback-gpu L4,T4`).
  - Explicit session names (`-s v3-pos`, `-s v3-neg`) and isolated per-session `--config build/glacier_v3/colab/sessions_v3_<tag>.json`.
  - Never runs interactive TTY commands (`colab repl`, bare `colab ssh`, `colab auth`, `colab drivemount`).
  - Detached remote execution (`run_remote_bg`) with hard wall-clock timeouts and `nvidia-smi` heartbeats.
  - Chunked `--stop-step` / `--resume` with atomic checkpoint sync (`step_0.pt`, `best.pt`, `best_ema.pt`, `last.pt`,
    `last_ema.pt`, `train_state.pt`, `log.jsonl`, `config.json`, `top_k_checkpoints.json`, `top_step_*.pt`).
  - Thread-safe CU ledger (`build/glacier_v3/colab/cu_ledger.jsonl`) and UNCONDITIONAL `colab stop -s <session>`
    in `finally:`, armed BEFORE `allocate_session`.
  - `plan` subcommand is a pure local 0-CU dry-run (NEVER allocates any Colab VM or spends CU!).

Subcommands:
  plan            0-CU dry-run: verify code bundle, data/leakage status, CU & wall-clock budget, exact commands.
  train-pos       Run Positive GLACIER v3 (`glacier_v3_pos`) on 1 Colab GPU VM.
  train-neg       Run Negative GLACIER v3 (`glacier_v3_neg`) on 1 Colab GPU VM.
  train-parallel  Run `train-pos` and `train-neg` concurrently on TWO isolated Colab GPU VMs.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import json
import os
import re
import sys
import tarfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"))

import colab_ops as CO  # noqa: E402
import v3_common as V3  # noqa: E402
from pipeline.paths import lock  # noqa: E402

CO.C.COLAB_DIR = V3.COLAB_DIR
CO.COLAB_CONFIG = V3.COLAB_DIR / "sessions.json"

_CU_LOCK = threading.Lock()

V3_CODE_INCLUDE = (
    "clean",
    "pipeline/__init__.py",
    "pipeline/paths.py",
    "pipeline/glacier",
    "pipeline/isomer_rank/__init__.py",
    "pipeline/isomer_rank/simulated.py",
    "pipeline/results/simulator_timstof/scripts/common.py",
    "pipeline/results/simulator_timstof/scripts/train.py",
    "pipeline/results/simulator_timstof/scripts/stage2_train.py",
    "pipeline/results/glacier_stage3/scripts/stage3_train.py",
    "pipeline/results/glacier_neg/scripts/neg_common.py",
    "pipeline/results/glacier_v3/locked_holdout_formulas.json",
    "pipeline/results/glacier_v3/scripts",
)

V3_SYNC_FILES = (
    "step_0.pt",
    "step_0.record.json",
    "best.pt",
    "best.record.json",
    "best_ema.pt",
    "best_ema.record.json",
    "last.pt",
    "last.record.json",
    "last_ema.pt",
    "last_ema.record.json",
    "health_summary.json",
    "train_state.pt",
    "log.jsonl",
    "config.json",
    "top_k_checkpoints.json",
)

# Measured empirical Colab rates (from COLAB_OPERATIONS.md & v2 runs):
#   L4  (~4.8 CU/hr): ~0.75 s/step at eff_groups=16 (unfrozen top-2 + pos proposals_with_logits)
#   A100 (~11.8 CU/hr): ~0.35 s/step at eff_groups=16
GPU_BENCHMARK_RATES = {
    "L4": {"sec_per_step": 0.75, "cu_per_hour": 4.8},
    "A100": {"sec_per_step": 0.35, "cu_per_hour": 11.8},
    "T4": {"sec_per_step": 1.65, "cu_per_hour": 1.9},
}


def v3_session_config(tag: str) -> tuple[str, Path]:
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in tag)
    session = f"v3-{safe}"
    cfg = V3.COLAB_DIR / f"sessions_v3_{safe}.json"
    return session, cfg


def build_v3_code_tarball(out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tar.gz.tmp")
    with tarfile.open(tmp, "w:gz") as tf:
        for rel in V3_CODE_INCLUDE:
            src = ROOT / rel
            if not src.exists():
                raise FileNotFoundError(f"missing code path for v3 bundle: {src}")
            if src.is_file():
                tf.add(src, arcname=rel)
            else:
                for p in sorted(src.rglob("*")):
                    if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo", ".tmp"):
                        continue
                    tf.add(p, arcname=str(p.relative_to(ROOT)))
    tmp.rename(out_path)
    return out_path


def query_cu_balance(cfg: Path) -> float | None:
    try:
        res = CO.run_colab("usage", timeout=60.0, check=False, config=cfg)
        m = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", res.stdout)
        return float(m.group(1)) if m else None
    except Exception:  # noqa: BLE001
        return None


def record_cu_event(event: str, session: str, gpu: str, cu_before: float | None, cu_after: float | None, wall_s: float) -> None:
    V3.COLAB_DIR.mkdir(parents=True, exist_ok=True)
    rec = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "event": event,
        "session": session,
        "gpu": gpu,
        "cu_before": cu_before,
        "cu_after": cu_after,
        "cu_delta": round(cu_before - cu_after, 4) if (cu_before is not None and cu_after is not None) else None,
        "wall_seconds": round(wall_s, 1),
    }
    with _CU_LOCK:
        with (V3.COLAB_DIR / "cu_ledger.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
    V3.log(f"CU ledger: {json.dumps(rec)}")


def _verify_leakage_record(rivals_dir: Path) -> None:
    p = rivals_dir / "mine_record.json"
    if not p.exists():
        raise FileNotFoundError(f"Refusing to launch Colab without zero-leakage audit record: {p}")
    doc = json.loads(p.read_text())
    audit = doc.get("zero_leakage_audit", {})
    if not audit or any(v != 0 for v in audit.values()):
        raise RuntimeError(f"Refusing to launch Colab: leakage audit failed in {p}: {audit}")


def _safe_unlink(path: Path | None) -> None:
    if path is not None and path.exists():
        try:
            path.unlink()
        except OSError:
            pass


def resolve_batch_groups(gpu: str, requested_batch_groups: int, effective_groups: int = 16) -> int:
    """Resolve micro-batch groups: explicit `> 0` wins; `<= 0` auto-selects 16 on L4/A100/H100/G4, 8 on T4."""
    if int(requested_batch_groups) > 0:
        return int(requested_batch_groups)
    g = str(gpu).upper()
    auto_bg = 16 if g in ("L4", "A100", "H100", "G4") else 8
    return min(auto_bg, max(1, int(effective_groups)))


def _get_fv2():
    from pipeline.results.flare_v2.scripts import colab_flare_v2 as _fv2

    if _fv2.COLAB_DIR != V3.COLAB_DIR:
        _fv2.COLAB_DIR = V3.COLAB_DIR
    if _fv2.colab_ops.C.COLAB_DIR != V3.COLAB_DIR:
        _fv2.colab_ops.C.COLAB_DIR = V3.COLAB_DIR
    return _fv2


def _remote_existing_files(session: str, remote_dir: str, filenames: tuple[str, ...] | list[str], cfg: Path) -> set[str]:
    names = list(filenames)
    if not names:
        return set()
    V3.COLAB_DIR.mkdir(parents=True, exist_ok=True)
    cf = V3.COLAB_DIR / f"_chk_batch_{session}_{os.getpid()}_{threading.get_ident()}.py"
    cf.write_text(
        "import json, os\n"
        f"base = {remote_dir!r}\n"
        f"names = {names!r}\n"
        "found = [n for n in names if os.path.isfile(os.path.join(base, n))]\n"
        "print('EX_BATCH:' + json.dumps(found), flush=True)\n"
    )
    try:
        res = CO.exec_with_retry(
            session, cf, remote_timeout=60, local_timeout=90.0, retries=3,
            sentinel="EX_BATCH:", restart_on_fail=True, config=cfg,
        )
        for line in res.stdout.splitlines():
            if line.startswith("EX_BATCH:"):
                return set(json.loads(line[len("EX_BATCH:"):]))
        return set()
    finally:
        _safe_unlink(cf)


def _sync_if_exists(session: str, remote_dir: str, local_dir: Path, filenames: tuple[str, ...], cfg: Path) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    existing = _remote_existing_files(session, remote_dir, filenames, cfg)
    if not existing:
        return
    fv2 = _get_fv2()
    for fn in filenames:
        if fn in existing:
            fv2.download_chunked_parallel(
                session, f"{remote_dir}/{fn}", local_dir / fn,
                chunk_mb=25, max_workers=8, retries=3, config=cfg,
            )


def _top_k_filenames(local_dir: Path) -> list[str]:
    tk_path = local_dir / "top_k_checkpoints.json"
    if not tk_path.exists():
        return []
    try:
        doc = json.loads(tk_path.read_text())
    except (OSError, ValueError):
        return []
    names: list[str] = []
    for entry in doc.get("checkpoints", []):
        name = Path(str(entry.get("path", ""))).name
        if name.startswith("top_step_") and name.endswith(".pt") and name not in names:
            names.append(name)
    return names


def _upload_local_resume_state(session: str, local_run_dir: Path, remote_run_dir: str, cfg: Path) -> int | None:
    state_p = local_run_dir / "train_state.pt"
    last_p = local_run_dir / "last.pt"
    if not (state_p.exists() and last_p.exists()):
        return None
    import torch

    st = torch.load(state_p, map_location="cpu", weights_only=False)
    saved_step = int(st["step"])
    mf = V3.COLAB_DIR / f"_mk_{session}_{Path(remote_run_dir).name}_{os.getpid()}_{threading.get_ident()}.py"
    mf.write_text(f"import os; os.makedirs({remote_run_dir!r}, exist_ok=True); print('MKDIR_OK', flush=True)\n")
    try:
        CO.exec_with_retry(session, mf, remote_timeout=45, local_timeout=60.0, retries=2, sentinel="MKDIR_OK", config=cfg)
    finally:
        _safe_unlink(mf)
    resume_uploads: list[tuple[Path, str]] = [
        (local_run_dir / fn, f"{remote_run_dir}/{fn}")
        for fn in (*V3_SYNC_FILES, *_top_k_filenames(local_run_dir))
        if (local_run_dir / fn).exists()
    ]
    if resume_uploads:
        fv2 = _get_fv2()
        fv2.upload_batch_parallel(session, resume_uploads, chunk_mb=35, max_workers=12, config=cfg)
    V3.log(f"[{session}] Uploaded local resume state (step {saved_step}) -> {remote_run_dir}")
    return saved_step


def _run_v3_polarity_vm(polarity: str, args: argparse.Namespace) -> dict:
    is_pos = polarity == "positive"
    tag = args.pos_session if is_pos else args.neg_session
    session, cfg = v3_session_config(tag)
    V3.COLAB_DIR.mkdir(parents=True, exist_ok=True)

    table_dir = Path(args.pos_table if is_pos else args.neg_table).resolve()
    rivals_dir = Path(args.pos_rivals if is_pos else args.neg_rivals).resolve()
    init_ckpt = Path(args.pos_init if is_pos else args.neg_init).resolve()
    run_name = args.pos_name if is_pos else args.neg_name
    total_steps = int(args.pos_steps if is_pos else args.neg_steps)
    local_dir = (V3.POS_TRAIN_DIR if is_pos else V3.NEG_TRAIN_DIR) / run_name
    local_dir.mkdir(parents=True, exist_ok=True)

    _verify_leakage_record(rivals_dir)
    table_files = ("spectra.parquet", "peaks_mz.npy", "peaks_it.npy", "offsets.npy")
    rivals_files = ("rival_pool.parquet", "train_rivals.parquet", "val_rivals.parquet", "mine_record.json")
    required_inputs = [
        init_ckpt,
        *(table_dir / fn for fn in table_files),
        *(rivals_dir / fn for fn in rivals_files),
    ]
    for p in required_inputs:
        if not p.exists():
            raise FileNotFoundError(f"missing {polarity} input: {p}")

    code_tar = None
    started = False
    chosen_gpu = args.gpu
    t_vm0 = time.time()
    cu_before = None

    with lock(local_dir):
        max_attempts = max(1, int(args.max_vm_retries))
        last_err: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            code_tar = None
            started = False
            chosen_gpu = args.gpu
            t_vm0 = time.time()
            cu_before = None
            try:
                code_tar = build_v3_code_tarball(V3.COLAB_DIR / f"code_{session}.tar.gz")

                cu_before = query_cu_balance(cfg)
                CO.check_status(cfg)
                started = True  # Arm unconditional `colab stop` BEFORE allocation
                try:
                    chosen_gpu = CO.allocate_session(
                        session, args.gpu, high_mem=bool(args.high_mem), fallback_gpu=args.fallback_gpu, config=cfg
                    )
                except Exception:
                    # Per COLAB_OPERATIONS.md: if high-RAM allocation fails (e.g. T4 fallback), retry once without --high-mem
                    if args.high_mem:
                        V3.log(f"[{session}] high-mem allocation failed on attempt {attempt}; retrying with high_mem=False")
                        chosen_gpu = CO.allocate_session(
                            session, args.gpu, high_mem=False, fallback_gpu=args.fallback_gpu, config=cfg
                        )
                    else:
                        raise

                fv2 = _get_fv2()
                fv2.upload_chunked_parallel(session, code_tar, "/content/code.tar.gz", config=cfg)
                _safe_unlink(code_tar)
                CO.ensure_remote_env(session, cfg)

                mkf = V3.COLAB_DIR / f"_mkstage_{session}_{os.getpid()}_{threading.get_ident()}.py"
                mkf.write_text(
                    "import os\n"
                    "for d in ('/content/v3_table', '/content/v3_rivals', '/content/runs/v3'):\n"
                    "    os.makedirs(d, exist_ok=True)\n"
                    "print('STAGE_DIRS_OK', flush=True)\n"
                )
                try:
                    CO.exec_with_retry(
                        session, mkf, remote_timeout=60, local_timeout=90.0, retries=3,
                        sentinel="STAGE_DIRS_OK", restart_on_fail=True, config=cfg,
                    )
                finally:
                    _safe_unlink(mkf)

                stage_uploads: list[tuple[Path, str]] = [
                    (init_ckpt, "/content/v3_init.pt"),
                    *((table_dir / fn, f"/content/v3_table/{fn}") for fn in table_files),
                    *((rivals_dir / fn, f"/content/v3_rivals/{fn}") for fn in rivals_files),
                ]
                fv2.upload_batch_parallel(session, stage_uploads, chunk_mb=35, max_workers=12, config=cfg)

                resolved_bg = resolve_batch_groups(chosen_gpu, args.batch_groups, args.effective_groups)
                remote_run = f"/content/runs/v3/{run_name}"
                base_cmd = [
                    "python3", "-I", "/content/work/pipeline/results/glacier_v3/scripts/train_glacier_v3.py",
                    "--polarity", polarity, "--name", run_name,
                    "--init", "/content/v3_init.pt", "--anchor-ckpt", "/content/v3_init.pt",
                    "--table", "/content/v3_table", "--rivals", "/content/v3_rivals",
                    "--out-root", "/content/runs/v3",
                    "--steps", str(total_steps),
                    "--warmup", str(args.warmup),
                    "--effective-groups", str(args.effective_groups),
                    "--batch-groups", str(resolved_bg),
                    "--unfreeze-top-layers", str(args.unfreeze_top_layers),
                    *(["--unfreeze-all-encoders"] if args.unfreeze_all_encoders else []),
                    "--lr-head", str(args.lr_head),
                    "--lr-cond-mult", str(args.lr_cond_mult),
                    "--lr-backbone-mult", str(args.lr_backbone_mult),
                    "--lr-gate", str(args.lr_gate),
                    "--tau", str(args.tau),
                    "--lambda-full-recon", str(args.lambda_full_recon),
                    "--lambda-anchor", str(args.lambda_anchor),
                    "--lambda-anchor-rival", str(args.lambda_anchor_rival),
                    "--frag-weight", str(args.frag_weight),
                    "--ema-decay", str(args.ema_decay),
                    "--movement-every", str(args.movement_every),
                    "--eval-every", str(args.eval_every),
                    *(["--log-every", str(args.log_every)] if args.log_every != 50 else []),
                    *(["--profile-sync"] if args.profile_sync else []),
                    "--workers", str(args.workers),
                    "--amp-dtype", args.amp_dtype,
                    "--device", "cuda", "--seed", str(args.seed),
                ]

                step_inc = args.sync_every if args.sync_every > 0 else total_steps
                targets = list(range(step_inc, total_steps + 1, step_inc))
                if not targets or targets[-1] != total_steps:
                    targets.append(total_steps)

                resumed_local = False
                if args.resume or attempt > 1:
                    saved = _upload_local_resume_state(session, local_dir, remote_run, cfg)
                    if saved is not None:
                        if saved >= total_steps:
                            return {"session": session, "gpu": chosen_gpu, "local_dir": str(local_dir), "skipped": True}
                        targets = [t for t in targets if t > saved] or [total_steps]
                        resumed_local = True

                for idx, tgt in enumerate(targets):
                    rflags = ["--resume", remote_run] if (idx > 0 or resumed_local) else []
                    CO.run_remote_bg(
                        session, f"v3_{polarity}_{tgt}", [*base_cmd, "--stop-step", str(tgt), *rflags],
                        poll_sec=45, max_seconds=args.stage_timeout_s, max_idle_seconds=900.0, config=cfg,
                    )
                    _sync_if_exists(session, remote_run, local_dir, V3_SYNC_FILES, cfg)
                    missing_tk = [fn for fn in _top_k_filenames(local_dir) if not (local_dir / fn).exists()]
                    if missing_tk:
                        _sync_if_exists(session, remote_run, local_dir, tuple(missing_tk), cfg)
                    V3.log(f"[{session}] Synced {polarity} v3 through step {tgt}/{total_steps} -> {local_dir}")

                return {"session": session, "gpu": chosen_gpu, "local_dir": str(local_dir), "attempts": attempt}
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                V3.log(f"[{session}] VM attempt {attempt}/{max_attempts} failed ({type(exc).__name__}: {exc})")
                if attempt >= max_attempts:
                    raise
            finally:
                if started:
                    try:
                        CO.run_colab("stop", "-s", session, timeout=180.0, check=False, config=cfg)
                    finally:
                        cu_after = query_cu_balance(cfg)
                        CO.run_colab("sessions", timeout=60.0, check=False, config=cfg)
                        record_cu_event(f"train-{polarity}", session, chosen_gpu, cu_before, cu_after, time.time() - t_vm0)
                _safe_unlink(code_tar)
            time.sleep(30.0)
        assert last_err is not None
        raise last_err


def estimate_budget(pos_steps: int, neg_steps: int) -> dict:
    out = {}
    for gpu, r in GPU_BENCHMARK_RATES.items():
        pos_h = (pos_steps * r["sec_per_step"]) / 3600.0
        neg_h = (neg_steps * r["sec_per_step"]) / 3600.0
        par_wall_h = max(pos_h, neg_h) + 0.25  # +15 min upload/eval overhead
        tot_cu = (pos_h + neg_h + 0.5) * r["cu_per_hour"]
        out[gpu] = {
            "pos_hours": round(pos_h, 2),
            "neg_hours": round(neg_h, 2),
            "parallel_wall_hours": round(par_wall_h, 2),
            "total_cu_estimate": round(tot_cu, 1),
        }
    return out


def cmd_plan(args: argparse.Namespace) -> dict:
    """Pure 0-CU local dry-run: verifies code bundle, input readiness, budget estimates, and exact launch commands."""
    V3.COLAB_DIR.mkdir(parents=True, exist_ok=True)
    code_tar = build_v3_code_tarball(V3.COLAB_DIR / "_plan_code_v3.tar.gz")
    code_mb = round(code_tar.stat().st_size / (1024 * 1024), 2)
    _safe_unlink(code_tar)

    resolved_bg = resolve_batch_groups(args.gpu, args.batch_groups, args.effective_groups)
    report = {
        "dry_run_cu_spent": 0.0,
        "code_bundle_mb": code_mb,
        "resolved_batch_groups": resolved_bg,
        "pos_init_exists": Path(args.pos_init).exists(),
        "neg_init_exists": Path(args.neg_init).exists(),
        "pos_table_exists": (Path(args.pos_table) / "spectra.parquet").exists(),
        "neg_table_exists": (Path(args.neg_table) / "spectra.parquet").exists(),
        "pos_rivals_audited": (Path(args.pos_rivals) / "mine_record.json").exists(),
        "neg_rivals_audited": (Path(args.neg_rivals) / "mine_record.json").exists(),
        "budget_estimates": estimate_budget(args.pos_steps, args.neg_steps),
        "phase2_prep_commands": [
            ".venv/bin/python -I pipeline/results/glacier_v3/scripts/build_v3_tables.py --polarity both --processes 24",
            ".venv/bin/python -I pipeline/results/glacier_v3/scripts/mine_v3_rivals.py --polarity both --processes 24",
        ],
        "phase2_colab_commands": [
            f".venv/bin/python -I pipeline/results/glacier_v3/scripts/colab_glacier_v3.py train-parallel "
            f"--gpu {args.gpu} --fallback-gpu {args.fallback_gpu} --pos-steps {args.pos_steps} --neg-steps {args.neg_steps}",
        ],
    }
    print(json.dumps(report, indent=2))
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="GLACIER v3 Colab GPU orchestrator.")
    ap.add_argument("cmd", choices=("plan", "train-pos", "train-neg", "train-parallel"))
    ap.add_argument("--gpu", default="L4", help="Preferred GPU (default L4; COLAB_OPERATIONS.md: L4 before A100/T4)")
    ap.add_argument("--fallback-gpu", default="A100,T4")
    ap.add_argument("--high-mem", action=argparse.BooleanOptionalAction, default=True, help="Request high-RAM VM (auto-falls back to False if unavailable)")
    ap.add_argument("--max-vm-retries", type=int, default=3, help="Automatic VM preemption/disconnect retry count (default %(default)s)")
    ap.add_argument("--pos-session", default="pos")
    ap.add_argument("--neg-session", default="neg")
    ap.add_argument("--pos-name", default="glacier_v3_pos")
    ap.add_argument("--neg-name", default="glacier_v3_neg")
    ap.add_argument("--pos-init", default=str(V3.SHIPPED_POS_CKPT))
    ap.add_argument("--neg-init", default=str(V3.SHIPPED_NEG_CKPT))
    ap.add_argument("--pos-table", default=str(V3.POS_TABLE_DIR))
    ap.add_argument("--neg-table", default=str(V3.NEG_TABLE_DIR))
    ap.add_argument("--pos-rivals", default=str(V3.POS_RIVALS_DIR))
    ap.add_argument("--neg-rivals", default=str(V3.NEG_RIVALS_DIR))
    ap.add_argument("--pos-steps", type=int, default=30000)
    ap.add_argument("--neg-steps", type=int, default=25000)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--effective-groups", type=int, default=16)
    ap.add_argument("--batch-groups", type=int, default=0, help="0 = GPU-auto (16 on L4/A100/H100/G4 -> grad_accum=1; 8 on T4 -> grad_accum=2)")
    ap.add_argument("--unfreeze-top-layers", type=int, default=2)
    ap.add_argument("--unfreeze-all-encoders", action="store_true")
    ap.add_argument("--lr-head", type=float, default=1e-4)
    ap.add_argument("--lr-cond-mult", type=float, default=1.0)
    ap.add_argument("--lr-backbone-mult", type=float, default=0.2)
    ap.add_argument("--lr-gate", type=float, default=5e-3)
    ap.add_argument("--tau", type=float, default=0.06)
    ap.add_argument("--lambda-full-recon", type=float, default=0.25)
    ap.add_argument("--lambda-anchor", type=float, default=0.08)
    ap.add_argument("--lambda-anchor-rival", type=float, default=0.03)
    ap.add_argument("--frag-weight", type=float, default=0.15)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--movement-every", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--profile-sync", action="store_true", help="Pass --profile-sync to train_glacier_v3.py for CUDA-synced phase profiling")
    ap.add_argument("--sync-every", type=int, default=5000)
    ap.add_argument("--stage-timeout-s", type=float, default=18000.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--amp-dtype", choices=("auto", "bf16", "none"), default="auto")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.cmd == "plan":
        cmd_plan(args)
    elif args.cmd == "train-pos":
        print(json.dumps(_run_v3_polarity_vm("positive", args), indent=2))
    elif args.cmd == "train-neg":
        print(json.dumps(_run_v3_polarity_vm("negative", args), indent=2))
    elif args.cmd == "train-parallel":
        _get_fv2()  # pre-import and initialize COLAB_DIR on main thread before spawning worker threads
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f_pos = ex.submit(_run_v3_polarity_vm, "positive", args)
            f_neg = ex.submit(_run_v3_polarity_vm, "negative", args)
            res = {"positive": f_pos.result(), "negative": f_neg.result()}
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
