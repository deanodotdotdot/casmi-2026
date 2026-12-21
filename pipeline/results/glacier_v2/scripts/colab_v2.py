"""High-power parallel Colab orchestrator for Wave A GLACIER v2 (`H100` / `G4` Blackwell 96 GB / `A100` -> `L4`).

Operational & safety invariants (AGENTS.md & `colab skill`):
  - Preferred high-power GPU fallback chain: `H100 -> G4 -> A100 -> L4` (configurable via `--gpu` & `--fallback-gpu`).
  - Supports parallel positive + negative VMs (`train-parallel`, `max_workers=2`) where EVERY VM gets its own
    explicit non-private session name (`-s v2-pos`, `-s v2-neg`) and isolated `--config build/glacier_v2/colab/sessions_<name>.json`.
  - Never runs interactive TTY commands (`colab repl`, bare `colab ssh`, `colab auth`, `colab drivemount`).
  - Detached remote execution (`run_remote_bg`) with hard wall-clock timeouts and `nvidia-smi` heartbeats.
  - Periodic atomic checkpoint syncs (`step_0.pt`, `best*.pt`, `last.pt`, `train_state.pt`, `top_k_checkpoints.json`,
    and all `top_step_*.pt` files) + explicit `--resume` preemption recovery + immediate local tarball deletion
    after upload (and in `finally:`) so disk footprint stays well below 2.5 GB.
  - Thread-safe CU ledger (`build/glacier_v2/colab/cu_ledger.jsonl`) + UNCONDITIONAL `colab stop -s <name>` in `finally:`
    (armed BEFORE `allocate_session` so mid-provisioning timeouts never leak a VM).
  - Locks all stage output directories written (`POS_STAGE2_DIR`, `POS_STAGE3_DIR`, `NEG_STAGE1_DIR`, `NEG_STAGE2_DIR`, `NEG_STAGE3_DIR`).
  - `plan` subcommand is a pure local 0-CU dry-run (never allocates a VM or spends CU!).

Subcommands:
  plan            0-CU local dry-run: audit upload sizes, verify code tarball & leakage records, print Phase-3 commands.
  train-pos       Run Positive v2 (Stage 2 `s2_arm3_v2` -> Stage 3 `s3_arm3_v2`) on 1 high-power GPU VM.
  train-neg       Run Negative v2 (Stage 1 `s1_neg_v2` -> Stage 2 `s2_neg_v2` -> Stage 3 `s3_neg_v2`) on 1 high-power GPU VM.
  train-parallel  Run `train-pos` and `train-neg` concurrently on TWO isolated high-power GPU VMs.
  eval-gate-pos   Run locked Positive Gate simulation (strict FP32, TF32 OFF) on 1 GPU VM.
  eval-gate-neg   Run locked Negative Gate simulation (strict FP32, TF32 OFF) on 1 GPU VM.
  downstream-sim  Run strict FP32 non-TF32 GPU simulation on a prepared downstream manifest.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import json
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
import v2_common as V2  # noqa: E402
from pipeline.paths import lock  # noqa: E402

# Keep all colab_ops temp files strictly inside this worktree's build/glacier_v2/colab
CO.C.COLAB_DIR = V2.COLAB_DIR
CO.COLAB_CONFIG = V2.COLAB_DIR / "sessions.json"

_CU_LOCK = threading.Lock()

V2_CODE_INCLUDE = (
    "clean",
    "pipeline/__init__.py",
    "pipeline/paths.py",
    "pipeline/glacier",
    "pipeline/isomer_rank/__init__.py",
    "pipeline/isomer_rank/simulated.py",
    "pipeline/results/simulator_timstof/scripts/common.py",
    "pipeline/results/simulator_timstof/scripts/train.py",
    "pipeline/results/simulator_timstof/scripts/stage2_train.py",
    "pipeline/results/simulator_timstof/scripts/simulate_gpu.py",
    "pipeline/results/glacier_stage3/scripts/stage3_train.py",
    "pipeline/results/glacier_neg/scripts/neg_common.py",
    "pipeline/results/glacier_neg/scripts/train_neg.py",
    "pipeline/results/glacier_neg/scripts/stage2_neg_train.py",
    "pipeline/results/glacier_neg/scripts/simulate_neg_gpu.py",
    "pipeline/results/glacier_v2/scripts",
)

POS_S2_SYNC_FILES = (
    "step_0.pt",
    "best.pt",
    "best_overall.pt",
    "last.pt",
    "train_state.pt",
    "log.jsonl",
    "config.json",
    "top_k_checkpoints.json",
)
POS_S3_SYNC_FILES = (
    "step_0.pt",
    "best.pt",
    "best_unconstrained.pt",
    "last.pt",
    "train_state.pt",
    "log.jsonl",
    "config.json",
    "top_k_checkpoints.json",
)
NEG_S12_SYNC_FILES = POS_S2_SYNC_FILES
NEG_S3_SYNC_FILES = POS_S3_SYNC_FILES


def v2_session_config(tag: str) -> tuple[str, Path]:
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in tag)
    session = f"v2-{safe}"
    cfg = V2.COLAB_DIR / f"sessions_v2_{safe}.json"
    return session, cfg


def build_v2_code_tarball(out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tar.gz.tmp")
    with tarfile.open(tmp, "w:gz") as tf:
        for rel in V2_CODE_INCLUDE:
            src = ROOT / rel
            if not src.exists():
                raise FileNotFoundError(f"missing code path for v2 bundle: {src}")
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
    V2.COLAB_DIR.mkdir(parents=True, exist_ok=True)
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
        with (V2.COLAB_DIR / "cu_ledger.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
    V2.log(f"CU ledger: {json.dumps(rec)}")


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


def _sync_if_exists(session: str, remote_dir: str, local_dir: Path, filenames: tuple[str, ...], cfg: Path) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    for fn in filenames:
        rp = f"{remote_dir}/{fn}"
        check_py = f"import os; print('EXISTS' if os.path.exists({rp!r}) else 'MISSING', flush=True)"
        cf = V2.COLAB_DIR / f"_chk_{session}_{fn.replace('.', '_')}.py"
        cf.write_text(check_py)
        try:
            res = CO.exec_with_retry(session, cf, remote_timeout=60, local_timeout=90.0, retries=3, restart_on_fail=True, config=cfg)
            if "EXISTS" in res.stdout:
                CO.download_chunked(session, rp, local_dir / fn, config=cfg)
        finally:
            _safe_unlink(cf)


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


def _sync_top_k_checkpoints(session: str, remote_dir: str, local_dir: Path, cfg: Path) -> None:
    """Download every `top_step_*.pt` referenced in `top_k_checkpoints.json` that is not already synced locally."""
    missing = [fn for fn in _top_k_filenames(local_dir) if not (local_dir / fn).exists()]
    if missing:
        _sync_if_exists(session, remote_dir, local_dir, tuple(missing), cfg)


def _upload_local_resume_state(
    session: str,
    local_run_dir: Path,
    remote_run_dir: str,
    cfg: Path,
) -> int | None:
    """Re-upload locally synced `last.pt` + `train_state.pt` (and companion artifacts) to a fresh VM for `--resume`.

    Returns the saved optimizer step if local resume state was found and uploaded, else `None`.
    """
    state_p = local_run_dir / "train_state.pt"
    last_p = local_run_dir / "last.pt"
    if not (state_p.exists() and last_p.exists()):
        return None
    import torch

    st = torch.load(state_p, map_location="cpu", weights_only=False)
    saved_step = int(st["step"])

    mkdir_py = f"import os; os.makedirs({remote_run_dir!r}, exist_ok=True); print('MKDIR_OK', flush=True)"
    mf = V2.COLAB_DIR / f"_mk_{session}_{Path(remote_run_dir).name}.py"
    mf.write_text(mkdir_py)
    try:
        CO.exec_with_retry(session, mf, remote_timeout=45, local_timeout=60.0, retries=2, sentinel="MKDIR_OK", config=cfg)
    finally:
        _safe_unlink(mf)

    to_upload = [
        "last.pt",
        "train_state.pt",
        "step_0.pt",
        "best.pt",
        "best_overall.pt",
        "best_unconstrained.pt",
        "log.jsonl",
        "config.json",
        "top_k_checkpoints.json",
        *_top_k_filenames(local_run_dir),
    ]
    seen: set[str] = set()
    for fn in to_upload:
        if fn in seen:
            continue
        seen.add(fn)
        lp = local_run_dir / fn
        if lp.exists():
            CO.upload_chunked(session, lp, f"{remote_run_dir}/{fn}", config=cfg)
    V2.log(f"[{session}] Uploaded local resume state (step {saved_step}) from {local_run_dir} -> {remote_run_dir}")
    return saved_step


def _run_chunked_remote_stage(
    session: str,
    job_prefix: str,
    base_cmd: list[str],
    remote_run_dir: str,
    local_run_dir: Path,
    total_steps: int,
    sync_every: int,
    sync_files: tuple[str, ...],
    stage_timeout_s: float,
    cfg: Path,
    resume_local: bool = False,
) -> None:
    """Run a remote training stage in `--stop-step` chunks with atomic checkpoint syncs after each chunk."""
    step_inc = sync_every if sync_every > 0 else total_steps
    targets = list(range(step_inc, total_steps + 1, step_inc))
    if not targets or targets[-1] != total_steps:
        targets.append(total_steps)

    resumed_from_local = False
    if resume_local:
        saved_step = _upload_local_resume_state(session, local_run_dir, remote_run_dir, cfg)
        if saved_step is not None:
            if saved_step >= total_steps:
                V2.log(
                    f"[{session}] {job_prefix} already at step {saved_step}/{total_steps} locally; "
                    "skipping remote training (state uploaded for downstream stages)"
                )
                return
            targets = [t for t in targets if t > saved_step]
            if not targets or targets[-1] != total_steps:
                targets.append(total_steps)
            resumed_from_local = True

    for idx, tgt in enumerate(targets):
        resume_flags = ["--resume", remote_run_dir] if (idx > 0 or resumed_from_local) else []
        cmd = [*base_cmd, "--stop-step", str(tgt), *resume_flags]
        CO.run_remote_bg(
            session, f"{job_prefix}_{tgt}", cmd,
            poll_sec=45, max_seconds=stage_timeout_s, max_idle_seconds=900.0, config=cfg,
        )
        _sync_if_exists(session, remote_run_dir, local_run_dir, sync_files, cfg)
        _sync_top_k_checkpoints(session, remote_run_dir, local_run_dir, cfg)
        V2.log(f"[{session}] Synced {job_prefix} through step {tgt}/{total_steps} -> {local_run_dir}")


def _run_pos_pipeline(args: argparse.Namespace) -> dict:
    """Run Positive GLACIER v2 (Stage 2 s2_arm3_v2 -> Stage 3 s3_arm3_v2) on 1 high-power Colab VM."""
    session, cfg = v2_session_config(args.pos_session)
    V2.COLAB_DIR.mkdir(parents=True, exist_ok=True)

    table_dir = Path(args.pos_table).resolve()
    labels_pq = Path(args.pos_labels).resolve()
    rivals_dir = Path(args.pos_rivals).resolve()
    init_ckpt = Path(args.pos_init).resolve()
    _verify_leakage_record(rivals_dir)
    for p in (table_dir / "spectra.parquet", labels_pq, rivals_dir / "rival_pool.parquet", init_ckpt):
        if not p.exists():
            raise FileNotFoundError(f"missing positive input: {p}")

    s2_local = V2.POS_STAGE2_DIR / args.pos_s2_name
    s3_local = V2.POS_STAGE3_DIR / args.pos_s3_name
    if args.pos_s2_steps > 0:
        s2_local.mkdir(parents=True, exist_ok=True)
    if args.pos_s3_steps > 0:
        s3_local.mkdir(parents=True, exist_ok=True)

    code_tar = table_tar = rivals_tar = None
    started = False
    chosen_gpu = args.gpu
    t_vm0 = time.time()
    cu_before = None

    with contextlib.ExitStack() as stack:
        if args.pos_s2_steps > 0:
            stack.enter_context(lock(s2_local))
        if args.pos_s3_steps > 0:
            stack.enter_context(lock(s3_local))
        try:
            code_tar = build_v2_code_tarball(V2.COLAB_DIR / f"code_{session}.tar.gz")
            table_tar = CO.build_data_tarball(
                table_dir, ["spectra.parquet", "peaks_mz.npy", "peaks_it.npy", "offsets.npy"],
                V2.COLAB_DIR / f"pos_table_{session}.tar",
            )
            rivals_tar = CO.build_data_tarball(
                rivals_dir, ["rival_pool.parquet", "train_rivals.parquet", "val_rivals.parquet", "mine_record.json"],
                V2.COLAB_DIR / f"pos_rivals_{session}.tar",
            )

            cu_before = query_cu_balance(cfg)
            CO.check_status(cfg)
            started = True  # Arm unconditional `colab stop` BEFORE allocation in case provisioning times out
            chosen_gpu = CO.allocate_session(session, args.gpu, high_mem=args.high_mem, fallback_gpu=args.fallback_gpu, config=cfg)

            CO.upload_chunked(session, code_tar, "/content/code.tar.gz", config=cfg)
            _safe_unlink(code_tar)
            CO.ensure_remote_env(session, cfg)

            CO.upload_chunked(session, init_ckpt, "/content/pos_init.pt", config=cfg)
            CO.upload_chunked(session, table_tar, "/content/pos_table.tar", config=cfg)
            _safe_unlink(table_tar)
            CO.upload_chunked(session, labels_pq, "/content/pos_labels.parquet", config=cfg)
            CO.upload_chunked(session, rivals_tar, "/content/pos_rivals.tar", config=cfg)
            _safe_unlink(rivals_tar)

            unpack_py = (
                "import os, tarfile\n"
                "for src, dst in [('/content/pos_table.tar', '/content/pos_table'), ('/content/pos_rivals.tar', '/content/pos_rivals')]:\n"
                "    os.makedirs(dst, exist_ok=True)\n"
                "    with tarfile.open(src, 'r') as tf: tf.extractall(dst)\n"
                "    os.remove(src)\n"
                "os.makedirs('/content/runs/pos_s2', exist_ok=True)\n"
                "os.makedirs('/content/runs/pos_s3', exist_ok=True)\n"
                "print('UNPACKED_POS_V2', flush=True)\n"
            )
            uf = V2.COLAB_DIR / f"_unpack_{session}.py"
            uf.write_text(unpack_py)
            try:
                CO.exec_with_retry(session, uf, remote_timeout=180, local_timeout=210.0, retries=3, sentinel="UNPACKED_POS_V2", restart_on_fail=True, config=cfg)
            finally:
                _safe_unlink(uf)

            # 1) Positive Stage 2 (upgrade s2_arm3 -> softplus + all 4 H-family adducts + blind-spot weighting)
            if args.pos_s2_steps > 0:
                s2_cmd = [
                    "python3", "-I", "/content/work/pipeline/results/glacier_v2/scripts/stage12_v2_train.py",
                    "--polarity", "positive", "--stage", "2", "--name", args.pos_s2_name,
                    "--table", "/content/pos_table", "--labels", "/content/pos_labels.parquet",
                    "--out-root", "/content/runs/pos_s2",
                    "--upgrade-from-ckpt", "/content/pos_init.pt", "--gate-type", "softplus",
                    "--steps", str(args.pos_s2_steps), "--effective-batch", str(args.effective_batch),
                    "--batch", str(args.s2_batch), "--amp-dtype", args.amp_dtype,
                    "--eval-every", str(args.s2_eval_every), "--workers", str(args.workers),
                    "--device", "cuda", "--seed", str(args.seed),
                ]
                _run_chunked_remote_stage(
                    session, f"pos_s2_{args.pos_s2_name}", s2_cmd,
                    f"/content/runs/pos_s2/{args.pos_s2_name}", s2_local,
                    args.pos_s2_steps, args.sync_every,
                    POS_S2_SYNC_FILES,
                    args.stage_timeout_s, cfg,
                    resume_local=args.resume,
                )
                s3_init_remote = f"/content/runs/pos_s2/{args.pos_s2_name}/best.pt"
            else:
                s3_init_remote = "/content/pos_init.pt"

            # 2) Positive Stage 3 contrastive fine-tuning across all 4 H-family adducts
            if args.pos_s3_steps > 0:
                s3_extra = _s3_override_flags(args)
                s3_cmd = [
                    "python3", "-I", "/content/work/pipeline/results/glacier_v2/scripts/stage3_v2_train.py",
                    "--polarity", "positive", "--name", args.pos_s3_name,
                    "--table", "/content/pos_table", "--rivals", "/content/pos_rivals",
                    "--out-root", "/content/runs/pos_s3",
                    "--init", s3_init_remote, "--anchor-ckpt", s3_init_remote,
                    "--steps", str(args.pos_s3_steps), "--effective-groups", str(args.effective_groups),
                    "--batch-groups", str(args.s3_batch_groups), "--amp-dtype", args.amp_dtype,
                    "--eval-every", str(args.s3_eval_every), "--workers", str(args.workers),
                    "--device", "cuda", "--seed", str(args.seed),
                    *s3_extra,
                ]
                _run_chunked_remote_stage(
                    session, f"pos_s3_{args.pos_s3_name}", s3_cmd,
                    f"/content/runs/pos_s3/{args.pos_s3_name}", s3_local,
                    args.pos_s3_steps, args.sync_every,
                    POS_S3_SYNC_FILES,
                    args.stage_timeout_s, cfg,
                    resume_local=args.resume,
                )

            return {"session": session, "gpu": chosen_gpu, "s2_dir": str(s2_local), "s3_dir": str(s3_local)}
        finally:
            if started:
                try:
                    CO.run_colab("stop", "-s", session, timeout=180.0, check=False, config=cfg)
                finally:
                    cu_after = query_cu_balance(cfg)
                    CO.run_colab("sessions", timeout=60.0, check=False, config=cfg)
                    record_cu_event("train-pos", session, chosen_gpu, cu_before, cu_after, time.time() - t_vm0)
            for p in (code_tar, table_tar, rivals_tar):
                _safe_unlink(p)


def _run_neg_pipeline(args: argparse.Namespace) -> dict:
    """Run Negative GLACIER v2 (Stage 1 s1_neg_v2 -> Stage 2 s2_neg_v2 -> Stage 3 s3_neg_v2) on 1 high-power Colab VM."""
    session, cfg = v2_session_config(args.neg_session)
    V2.COLAB_DIR.mkdir(parents=True, exist_ok=True)

    table_dir = Path(args.neg_table).resolve()
    labels_pq = Path(args.neg_labels).resolve()
    rivals_dir = Path(args.neg_rivals).resolve()
    release_ckpt = Path(args.release_ckpt).resolve()
    _verify_leakage_record(rivals_dir)
    for p in (table_dir / "spectra.parquet", labels_pq, rivals_dir / "rival_pool.parquet", release_ckpt):
        if not p.exists():
            raise FileNotFoundError(f"missing negative input: {p}")

    s1_local = V2.NEG_STAGE1_DIR / args.neg_s1_name
    s2_local = V2.NEG_STAGE2_DIR / args.neg_s2_name
    s3_local = V2.NEG_STAGE3_DIR / args.neg_s3_name
    for d in (s1_local, s2_local, s3_local):
        d.mkdir(parents=True, exist_ok=True)

    # Validate stage init checkpoints locally (0 CU) when running partial negative pipelines
    neg_s1_init_local = Path(args.neg_s1_init).resolve() if args.neg_s1_init else None
    neg_s2_init_local = Path(args.neg_s2_init).resolve() if args.neg_s2_init else None
    neg_s3_init_local = Path(args.neg_s3_init).resolve() if args.neg_s3_init else None
    if neg_s1_init_local is not None and not neg_s1_init_local.exists():
        raise FileNotFoundError(f"missing --neg-s1-init: {neg_s1_init_local}")
    if args.neg_s2_steps > 0 and args.neg_s1_steps <= 0:
        if neg_s2_init_local is None:
            cand = s1_local / "best.pt"
            if cand.exists():
                neg_s2_init_local = cand
            else:
                raise FileNotFoundError(f"--neg-s1-steps=0 with --neg-s2-steps>0 requires --neg-s2-init or {cand}")
        elif not neg_s2_init_local.exists():
            raise FileNotFoundError(f"missing --neg-s2-init: {neg_s2_init_local}")
    if args.neg_s3_steps > 0 and args.neg_s2_steps <= 0:
        if neg_s3_init_local is None:
            cand = s2_local / "best.pt"
            if cand.exists():
                neg_s3_init_local = cand
            else:
                raise FileNotFoundError(f"--neg-s2-steps=0 with --neg-s3-steps>0 requires --neg-s3-init or {cand}")
        elif not neg_s3_init_local.exists():
            raise FileNotFoundError(f"missing --neg-s3-init: {neg_s3_init_local}")

    code_tar = table_tar = rivals_tar = None
    started = False
    chosen_gpu = args.gpu
    t_vm0 = time.time()
    cu_before = None

    with contextlib.ExitStack() as stack:
        stack.enter_context(lock(V2.NEG_STAGE1_DIR))
        stack.enter_context(lock(V2.NEG_STAGE2_DIR))
        stack.enter_context(lock(V2.NEG_STAGE3_DIR))
        try:
            code_tar = build_v2_code_tarball(V2.COLAB_DIR / f"code_{session}.tar.gz")
            table_tar = CO.build_data_tarball(
                table_dir, ["spectra.parquet", "peaks_mz.npy", "peaks_it.npy", "offsets.npy"],
                V2.COLAB_DIR / f"neg_table_{session}.tar",
            )
            rivals_tar = CO.build_data_tarball(
                rivals_dir, ["rival_pool.parquet", "train_rivals.parquet", "val_rivals.parquet", "mine_record.json"],
                V2.COLAB_DIR / f"neg_rivals_{session}.tar",
            )

            cu_before = query_cu_balance(cfg)
            CO.check_status(cfg)
            started = True  # Arm unconditional `colab stop` BEFORE allocation in case provisioning times out
            chosen_gpu = CO.allocate_session(session, args.gpu, high_mem=args.high_mem, fallback_gpu=args.fallback_gpu, config=cfg)

            CO.upload_chunked(session, code_tar, "/content/code.tar.gz", config=cfg)
            _safe_unlink(code_tar)
            CO.ensure_remote_env(session, cfg)

            if args.neg_s1_steps > 0 and neg_s1_init_local is None:
                CO.upload_chunked(session, release_ckpt, "/content/glacier_msg.ckpt", config=cfg)
            if neg_s1_init_local is not None:
                CO.upload_chunked(session, neg_s1_init_local, "/content/neg_s1_init.pt", config=cfg)
            if neg_s2_init_local is not None:
                CO.upload_chunked(session, neg_s2_init_local, "/content/neg_s2_init.pt", config=cfg)
            if neg_s3_init_local is not None:
                CO.upload_chunked(session, neg_s3_init_local, "/content/neg_s3_init.pt", config=cfg)
            CO.upload_chunked(session, table_tar, "/content/neg_table.tar", config=cfg)
            _safe_unlink(table_tar)
            if args.neg_s2_steps > 0:
                CO.upload_chunked(session, labels_pq, "/content/neg_labels.parquet", config=cfg)
            if args.neg_s3_steps > 0:
                CO.upload_chunked(session, rivals_tar, "/content/neg_rivals.tar", config=cfg)
            _safe_unlink(rivals_tar)

            unpack_py = (
                "import os, tarfile\n"
                "for src, dst in [('/content/neg_table.tar', '/content/neg_table'), ('/content/neg_rivals.tar', '/content/neg_rivals')]:\n"
                "    if os.path.exists(src):\n"
                "        os.makedirs(dst, exist_ok=True)\n"
                "        with tarfile.open(src, 'r') as tf: tf.extractall(dst)\n"
                "        os.remove(src)\n"
                "for d in ('/content/runs/neg_s1', '/content/runs/neg_s2', '/content/runs/neg_s3'):\n"
                "    os.makedirs(d, exist_ok=True)\n"
                "print('UNPACKED_NEG_V2', flush=True)\n"
            )
            uf = V2.COLAB_DIR / f"_unpack_{session}.py"
            uf.write_text(unpack_py)
            try:
                CO.exec_with_retry(session, uf, remote_timeout=180, local_timeout=210.0, retries=3, sentinel="UNPACKED_NEG_V2", restart_on_fail=True, config=cfg)
            finally:
                _safe_unlink(uf)

            # 1) Negative Stage 1 (softplus + adduct_ion_channels + cl_fragment_channel + precursor_weight=0.25)
            if args.neg_s1_steps > 0:
                s1_init_flags = (
                    ["--init", "/content/neg_s1_init.pt"]
                    if neg_s1_init_local is not None
                    else ["--release-ckpt", "/content/glacier_msg.ckpt", "--gate-type", "softplus", "--adduct-ion-channels", "--cl-fragment-channel"]
                )
                s1_cmd = [
                    "python3", "-I", "/content/work/pipeline/results/glacier_v2/scripts/stage12_v2_train.py",
                    "--polarity", "negative", "--stage", "1", "--name", args.neg_s1_name,
                    "--table", "/content/neg_table", "--out-root", "/content/runs/neg_s1",
                    *s1_init_flags,
                    "--precursor-weight", "0.25", "--timstof-cl-weight", "3.5",
                    "--steps", str(args.neg_s1_steps), "--effective-batch", str(args.effective_batch),
                    "--batch", str(args.s1_batch), "--amp-dtype", args.amp_dtype,
                    "--eval-every", str(args.s2_eval_every), "--workers", str(args.workers),
                    "--device", "cuda", "--seed", str(args.seed),
                ]
                _run_chunked_remote_stage(
                    session, f"neg_s1_{args.neg_s1_name}", s1_cmd,
                    f"/content/runs/neg_s1/{args.neg_s1_name}", s1_local,
                    args.neg_s1_steps, args.sync_every,
                    NEG_S12_SYNC_FILES,
                    args.stage_timeout_s, cfg,
                    resume_local=args.resume,
                )

            # 2) Negative Stage 2 joint (exact depth-<=3 MAGMa negative labels + disjoint grad clip + anchor_eval_mode)
            if args.neg_s2_steps > 0:
                s2_init_remote = (
                    "/content/neg_s2_init.pt"
                    if neg_s2_init_local is not None
                    else f"/content/runs/neg_s1/{args.neg_s1_name}/best.pt"
                )
                s2_cmd = [
                    "python3", "-I", "/content/work/pipeline/results/glacier_v2/scripts/stage12_v2_train.py",
                    "--polarity", "negative", "--stage", "2", "--name", args.neg_s2_name,
                    "--table", "/content/neg_table", "--labels", "/content/neg_labels.parquet",
                    "--out-root", "/content/runs/neg_s2", "--init", s2_init_remote,
                    "--precursor-weight", "0.25", "--timstof-cl-weight", "3.5",
                    "--steps", str(args.neg_s2_steps), "--effective-batch", str(args.effective_batch),
                    "--batch", str(args.s2_batch), "--amp-dtype", args.amp_dtype,
                    "--eval-every", str(args.s2_eval_every), "--workers", str(args.workers),
                    "--device", "cuda", "--seed", str(args.seed),
                ]
                _run_chunked_remote_stage(
                    session, f"neg_s2_{args.neg_s2_name}", s2_cmd,
                    f"/content/runs/neg_s2/{args.neg_s2_name}", s2_local,
                    args.neg_s2_steps, args.sync_every,
                    NEG_S12_SYNC_FILES,
                    args.stage_timeout_s, cfg,
                    resume_local=args.resume,
                )

            # 3) Negative Stage 3 contrastive fine-tuning (NEW in v2!)
            if args.neg_s3_steps > 0:
                s3_init_remote = (
                    "/content/neg_s3_init.pt"
                    if neg_s3_init_local is not None
                    else f"/content/runs/neg_s2/{args.neg_s2_name}/best.pt"
                )
                s3_extra = _s3_override_flags(args)
                s3_cmd = [
                    "python3", "-I", "/content/work/pipeline/results/glacier_v2/scripts/stage3_v2_train.py",
                    "--polarity", "negative", "--name", args.neg_s3_name,
                    "--table", "/content/neg_table", "--rivals", "/content/neg_rivals",
                    "--out-root", "/content/runs/neg_s3",
                    "--init", s3_init_remote, "--anchor-ckpt", s3_init_remote,
                    "--steps", str(args.neg_s3_steps), "--effective-groups", str(args.effective_groups),
                    "--batch-groups", str(args.s3_batch_groups), "--amp-dtype", args.amp_dtype,
                    "--eval-every", str(args.s3_eval_every), "--workers", str(args.workers),
                    "--device", "cuda", "--seed", str(args.seed),
                    *s3_extra,
                ]
                _run_chunked_remote_stage(
                    session, f"neg_s3_{args.neg_s3_name}", s3_cmd,
                    f"/content/runs/neg_s3/{args.neg_s3_name}", s3_local,
                    args.neg_s3_steps, args.sync_every,
                    NEG_S3_SYNC_FILES,
                    args.stage_timeout_s, cfg,
                    resume_local=args.resume,
                )

            return {"session": session, "gpu": chosen_gpu, "s1_dir": str(s1_local), "s2_dir": str(s2_local), "s3_dir": str(s3_local)}
        finally:
            if started:
                try:
                    CO.run_colab("stop", "-s", session, timeout=180.0, check=False, config=cfg)
                finally:
                    cu_after = query_cu_balance(cfg)
                    CO.run_colab("sessions", timeout=60.0, check=False, config=cfg)
                    record_cu_event("train-neg", session, chosen_gpu, cu_before, cu_after, time.time() - t_vm0)
            for p in (code_tar, table_tar, rivals_tar):
                _safe_unlink(p)


def cmd_plan(args: argparse.Namespace) -> None:
    """0-CU local dry-run: audit code bundle, dataset sizes, zero-leakage records, and Phase-3 launch commands."""
    V2.COLAB_DIR.mkdir(parents=True, exist_ok=True)
    code_tar = build_v2_code_tarball(V2.COLAB_DIR / "_plan_code.tar.gz")
    try:
        code_mb = code_tar.stat().st_size / 1e6
        with tarfile.open(code_tar, "r:gz") as tf:
            n_files = len(tf.getnames())
    finally:
        _safe_unlink(code_tar)

    V2.log(f"GLACIER v2 Phase-3 Dry-Run Plan (0 CU spent): code bundle = {code_mb:.2f} MB ({n_files} files)")
    totals = {"pos_mb": 0.0, "neg_mb": 0.0}
    for group, items in (
        ("pos_mb", [
            ("pos_init", Path(args.pos_init)),
            ("pos_table/spectra.parquet", Path(args.pos_table) / "spectra.parquet"),
            ("pos_table/peaks_mz.npy", Path(args.pos_table) / "peaks_mz.npy"),
            ("pos_table/peaks_it.npy", Path(args.pos_table) / "peaks_it.npy"),
            ("pos_table/offsets.npy", Path(args.pos_table) / "offsets.npy"),
            ("pos_labels/labels.parquet", Path(args.pos_labels)),
            ("pos_rivals/rival_pool.parquet", Path(args.pos_rivals) / "rival_pool.parquet"),
            ("pos_rivals/train_rivals.parquet", Path(args.pos_rivals) / "train_rivals.parquet"),
            ("pos_rivals/val_rivals.parquet", Path(args.pos_rivals) / "val_rivals.parquet"),
        ]),
        ("neg_mb", [
            ("release_ckpt", Path(args.release_ckpt)),
            ("neg_table/spectra.parquet", Path(args.neg_table) / "spectra.parquet"),
            ("neg_table/peaks_mz.npy", Path(args.neg_table) / "peaks_mz.npy"),
            ("neg_table/peaks_it.npy", Path(args.neg_table) / "peaks_it.npy"),
            ("neg_table/offsets.npy", Path(args.neg_table) / "offsets.npy"),
            ("neg_labels/labels.parquet", Path(args.neg_labels)),
            ("neg_rivals/rival_pool.parquet", Path(args.neg_rivals) / "rival_pool.parquet"),
            ("neg_rivals/train_rivals.parquet", Path(args.neg_rivals) / "train_rivals.parquet"),
            ("neg_rivals/val_rivals.parquet", Path(args.neg_rivals) / "val_rivals.parquet"),
        ]),
    ):
        for label, p in items:
            if p.exists():
                mb = p.stat().st_size / 1e6
                totals[group] += mb
                V2.log(f"  [{group[:3]}] {label:32s}: {mb:8.2f} MB")
            else:
                V2.log(f"  [{group[:3]}] {label:32s}: (not built yet)")

    for label, rdir in (("pos_rivals", Path(args.pos_rivals)), ("neg_rivals", Path(args.neg_rivals))):
        mr = rdir / "mine_record.json"
        if mr.exists():
            doc = json.loads(mr.read_text())
            aud = doc.get("zero_leakage_audit", {})
            ok = bool(aud) and all(v == 0 for v in aud.values())
            V2.log(
                f"  [audit] {label:12s}: PASS={ok} hard_mean={doc.get('train_realized_hard_mean')} "
                f"div_mean={doc.get('train_realized_diverse_mean')} {aud}"
            )
        else:
            V2.log(f"  [audit] {label:12s}: (mine_record.json not built yet)")

    V2.log(f"Upload totals: positive={totals['pos_mb']:.1f} MB, negative={totals['neg_mb']:.1f} MB")
    if args.check_colab:
        CO.check_status(CO.COLAB_CONFIG)


def cmd_train_parallel(args: argparse.Namespace) -> None:
    """Launch Positive v2 and Negative v2 concurrently on two isolated high-power GPU VMs."""
    V2.log(f"Launching parallel Pos + Neg GLACIER v2 training (gpu={args.gpu}, fallback={args.fallback_gpu})...")
    results = {}
    errors = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        fut_pos = ex.submit(_run_pos_pipeline, args)
        fut_neg = ex.submit(_run_neg_pipeline, args)
        for label, fut in (("positive", fut_pos), ("negative", fut_neg)):
            try:
                results[label] = fut.result()
            except Exception as e:  # noqa: BLE001
                errors[label] = repr(e)
    V2.log(f"Parallel training summary: results={results}, errors={errors}")
    if errors:
        raise RuntimeError(f"One or more parallel VMs failed: {errors}")


def _run_gate_shard(
    args: argparse.Namespace,
    polarity: str,
    gate_dir: Path,
    ckpt: Path,
    out_dir: Path,
    gate_files: list[str],
    sync_gate_files: tuple[str, ...],
    shard_id: int | None = None,
    num_shards: int = 1,
) -> None:
    """Run one Gate VM (either full single-VM or formula-partitioned shard `shard_id/num_shards`)."""
    suffix = f"-s{shard_id}" if shard_id is not None else ""
    session, cfg = v2_session_config((args.session or f"gate-{polarity[:3]}-{args.name}") + suffix)
    target_dir = (out_dir / f"shard_{shard_id}") if shard_id is not None else out_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    ckpt_sha = V2.sha256_file(ckpt)

    if shard_id is not None:
        rp = target_dir / "sim_record.json"
        if rp.exists():
            try:
                rec = json.loads(rp.read_text())
                if (
                    rec.get("checkpoint_sha256") == ckpt_sha
                    and int(rec.get("shard_id", -1)) == shard_id
                    and int(rec.get("num_shards", -1)) == num_shards
                    and all((target_dir / fn).exists() for fn in sync_gate_files)
                ):
                    V2.log(f"[{args.name}] Shard {shard_id}/{num_shards} already complete (matching SHA-256); skipping.")
                    return
            except (OSError, ValueError):
                pass

    code_tar = gate_tar = None
    started = False
    chosen_gpu = args.gpu
    t_vm0 = time.time()
    cu_before = None
    try:
        code_tar = build_v2_code_tarball(V2.COLAB_DIR / f"code_{session}.tar.gz")
        gate_tar = CO.build_data_tarball(gate_dir, gate_files, V2.COLAB_DIR / f"gate_{session}.tar")
        cu_before = query_cu_balance(cfg)
        CO.check_status(cfg)
        started = True  # Arm unconditional `colab stop` BEFORE allocation in case provisioning times out
        chosen_gpu = CO.allocate_session(session, args.gpu, high_mem=args.high_mem, fallback_gpu=args.fallback_gpu, config=cfg)
        CO.upload_chunked(session, code_tar, "/content/code.tar.gz", config=cfg)
        _safe_unlink(code_tar)
        CO.ensure_remote_env(session, cfg)
        CO.upload_chunked(session, ckpt, "/content/eval_ckpt.pt", config=cfg)
        CO.upload_chunked(session, gate_tar, "/content/gate.tar", config=cfg)
        _safe_unlink(gate_tar)

        pre_py = (
            "import os, tarfile\n"
            "os.makedirs('/content/gate', exist_ok=True)\n"
            "with tarfile.open('/content/gate.tar', 'r') as tf: tf.extractall('/content/gate')\n"
            "os.remove('/content/gate.tar')\n"
            "os.makedirs('/content/eval_out', exist_ok=True)\n"
        )
        shard_flags = ["--shard-id", str(shard_id), "--num-shards", str(num_shards)] if shard_id is not None else []
        if polarity == "positive":
            cmd = [
                "python3", "-I", "/content/work/pipeline/results/simulator_timstof/scripts/simulate_gpu.py",
                "simulate", "--ckpt", "/content/eval_ckpt.pt", "--mode", args.mode,
                "--gate", "/content/gate", "--out", "/content/eval_out",
                "--device", "cuda", "--batch", str(args.sim_batch), "--workers", str(args.workers),
                "--score-workers", str(args.score_workers), "--gpu-procs", str(args.gpu_procs),
                *shard_flags,
            ]
        else:
            cmd = [
                "python3", "-I", "/content/work/pipeline/results/glacier_neg/scripts/simulate_neg_gpu.py",
                "simulate", "--ckpt", "/content/eval_ckpt.pt", "--mode", args.mode,
                "--gate", "/content/gate", "--out", "/content/eval_out",
                "--device", "cuda", "--batch", str(args.sim_batch), "--workers", str(args.workers),
                "--score-workers", str(args.score_workers), "--gpu-procs", str(args.gpu_procs),
            ]
        CO.run_remote_bg(
            session, f"gate_{polarity[:3]}_{args.name}{suffix}", cmd, pre_python=pre_py,
            poll_sec=45, max_seconds=10800.0, max_idle_seconds=900.0, config=cfg,
        )
        _sync_if_exists(session, "/content/eval_out", target_dir, sync_gate_files, cfg)
    finally:
        if started:
            try:
                CO.run_colab("stop", "-s", session, timeout=180.0, check=False, config=cfg)
            finally:
                cu_after = query_cu_balance(cfg)
                CO.run_colab("sessions", timeout=60.0, check=False, config=cfg)
                record_cu_event(args.cmd, session, chosen_gpu, cu_before, cu_after, time.time() - t_vm0)
        for p in (code_tar, gate_tar):
            _safe_unlink(p)


def cmd_eval_gate(args: argparse.Namespace) -> None:
    """Run locked Positive or Negative Gate simulation (strict FP32, TF32 OFF) on 1 or K formula-sharded Colab VMs."""
    import subprocess

    polarity = "positive" if args.cmd == "eval-gate-pos" else "negative"
    V2.COLAB_DIR.mkdir(parents=True, exist_ok=True)
    gate_dir = Path(args.gate).resolve()
    ckpt = Path(args.ckpt).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in (gate_dir / "sim_manifest.parquet", ckpt):
        if not p.exists():
            raise FileNotFoundError(f"missing input for {args.cmd}: {p}")

    gate_files = (
        ["molecules.parquet", "spectra_mh.parquet", "spectra_proxy.parquet", "rivals_index.parquet",
         "rivals_shortlist.parquet", "sim_manifest.parquet", "parity_sample.parquet"]
        if polarity == "positive"
        else ["molecules.parquet", "spectra_neg.parquet", "rivals_index.parquet",
              "rivals_shortlist.parquet", "sim_manifest.parquet", "parity_sample.parquet"]
    )
    sync_gate_files = (
        ("scores_spectra.parquet", "scores_molecules.parquet", "scores_proxy.parquet", "parity_gpu.parquet", "answer_sims.parquet", "sim_record.json")
        if polarity == "positive"
        else ("scores_spectra.parquet", "scores_molecules.parquet", "parity_gpu.parquet", "answer_sims.parquet", "sim_record.json")
    )
    num_shards = int(getattr(args, "num_shards", 1))
    if num_shards > 1 and polarity != "positive":
        raise ValueError("--num-shards > 1 is only supported for eval-gate-pos")
    raw_shard_ids = getattr(args, "shard_ids", None)
    run_shards = [int(k) for k in raw_shard_ids] if raw_shard_ids else list(range(num_shards))
    do_merge = (num_shards > 1) and (not raw_shard_ids)

    with lock(out_dir):
        if num_shards <= 1:
            _run_gate_shard(args, polarity, gate_dir, ckpt, out_dir, gate_files, sync_gate_files, shard_id=None, num_shards=1)
        else:
            max_par = max(1, min(int(getattr(args, "max_parallel", len(run_shards))), len(run_shards)))
            V2.log(f"Launching Positive Gate shards {run_shards} of {num_shards} for {args.name} (max_parallel={max_par})...")
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_par) as ex:
                futs = [
                    ex.submit(
                        _run_gate_shard, args, polarity, gate_dir, ckpt, out_dir,
                        gate_files, sync_gate_files, k, num_shards,
                    )
                    for k in run_shards
                ]
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()

    if do_merge:
        shard_dirs = [str(out_dir / f"shard_{k}") for k in range(num_shards)]
        merge_cmd = [
            sys.executable, "-I", str(ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts" / "simulate_gpu.py"),
            "merge-shards", "--shards", *shard_dirs, "--out", str(out_dir),
        ]
        V2.log(f"Merging {num_shards} Positive Gate shards locally -> {out_dir}...")
        res = subprocess.run(merge_cmd, text=True, capture_output=True)
        if res.stdout:
            print(res.stdout.rstrip(), flush=True)
        if res.returncode != 0:
            raise RuntimeError(f"merge-shards failed ({res.returncode}): {res.stderr}")


def cmd_downstream_sim(args: argparse.Namespace) -> None:
    """Run strict FP32 non-TF32 downstream simulation on 1 high-power Colab GPU VM."""
    session, cfg = v2_session_config(args.session)
    V2.COLAB_DIR.mkdir(parents=True, exist_ok=True)
    manifest = Path(args.manifest).resolve()
    out_pq = Path(args.out).resolve()
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    ckpt = Path(args.ckpt).resolve()
    for p in (manifest, ckpt):
        if not p.exists():
            raise FileNotFoundError(f"missing input for downstream-sim: {p}")

    code_tar = None
    started = False
    chosen_gpu = args.gpu
    t_vm0 = time.time()
    cu_before = None
    with lock(out_pq.parent):
        try:
            code_tar = build_v2_code_tarball(V2.COLAB_DIR / f"code_{session}.tar.gz")
            cu_before = query_cu_balance(cfg)
            CO.check_status(cfg)
            started = True  # Arm unconditional `colab stop` BEFORE allocation in case provisioning times out
            chosen_gpu = CO.allocate_session(session, args.gpu, high_mem=args.high_mem, fallback_gpu=args.fallback_gpu, config=cfg)
            CO.upload_chunked(session, code_tar, "/content/code.tar.gz", config=cfg)
            _safe_unlink(code_tar)
            CO.ensure_remote_env(session, cfg)
            CO.upload_chunked(session, ckpt, "/content/model.pt", config=cfg)
            CO.upload_chunked(session, manifest, "/content/manifest.parquet", config=cfg)

            cmd = [
                "python3", "-I", "/content/work/pipeline/results/glacier_v2/scripts/eval_v2_downstream.py",
                "simulate", "--ckpt", "/content/model.pt", "--manifest", "/content/manifest.parquet",
                "--out", "/content/sims.parquet", "--device", "cuda",
                "--batch", str(args.sim_batch), "--workers", str(args.workers),
                "--parity-n", str(args.parity_n),
            ]
            CO.run_remote_bg(session, f"sim_{session}", cmd, poll_sec=30, max_seconds=7200.0, max_idle_seconds=600.0, config=cfg)
            CO.download_chunked(session, "/content/sims.parquet", out_pq, config=cfg)
            _sync_if_exists(session, "/content", out_pq.parent, ("sims.record.json",), cfg)
            if (out_pq.parent / "sims.record.json").exists():
                (out_pq.parent / "sims.record.json").rename(out_pq.with_suffix(".record.json"))
        finally:
            if started:
                try:
                    CO.run_colab("stop", "-s", session, timeout=180.0, check=False, config=cfg)
                finally:
                    cu_after = query_cu_balance(cfg)
                    CO.run_colab("sessions", timeout=60.0, check=False, config=cfg)
                    record_cu_event("downstream-sim", session, chosen_gpu, cu_before, cu_after, time.time() - t_vm0)
            _safe_unlink(code_tar)


def _s3_override_flags(args: argparse.Namespace) -> list[str]:
    flags: list[str] = []
    for attr, cli in (
        ("s3_tau", "--tau"),
        ("s3_lambda_rank", "--lambda-rank"),
        ("s3_lambda_anchor", "--lambda-anchor"),
        ("s3_lambda_anchor_rival", "--lambda-anchor-rival"),
        ("s3_energy_dropout_mode", "--energy-dropout-mode"),
        ("s3_energy_dropout_35", "--energy-dropout-35"),
    ):
        val = getattr(args, attr, None)
        if val is not None:
            flags.extend([cli, str(val)])
    return flags


def add_common_train_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--gpu", default="H100")
    p.add_argument("--fallback-gpu", default="G4,A100,L4")
    p.add_argument("--high-mem", action="store_true", default=False)
    p.add_argument("--amp-dtype", choices=("bf16", "none", "auto"), default="bf16")
    p.add_argument("--effective-batch", type=int, default=128)
    p.add_argument("--s1-batch", type=int, default=128)
    p.add_argument("--s2-batch", type=int, default=96)
    p.add_argument("--effective-groups", type=int, default=32)
    p.add_argument("--s3-batch-groups", type=int, default=16)
    p.add_argument("--s2-eval-every", type=int, default=1500)
    p.add_argument("--s3-eval-every", type=int, default=1500)
    p.add_argument("--sync-every", type=int, default=4500, help="atomic checkpoint sync interval in optimizer steps (multiple of eval-every)")
    p.add_argument("--resume", action="store_true", default=False, help="re-upload locally synced last.pt + train_state.pt to continue after preemption")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--stage-timeout-s", type=float, default=14400.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--release-ckpt", default=str(V2.GLACIER_CKPT))
    p.add_argument("--pos-init", default=str(V2.default_pos_s2_init()))
    p.add_argument("--pos-table", default=str(V2.POS_TABLE_DIR))
    p.add_argument("--pos-labels", default=str(V2.POS_LABELS_DIR / "labels.parquet"))
    p.add_argument("--pos-rivals", default=str(V2.POS_RIVALS_DIR))
    p.add_argument("--pos-session", default="pos")
    p.add_argument("--pos-s2-name", default="s2_arm3_v2")
    p.add_argument("--pos-s3-name", default="s3_arm3_v2")
    p.add_argument("--pos-s2-steps", type=int, default=10000)
    p.add_argument("--pos-s3-steps", type=int, default=10000)
    p.add_argument("--neg-table", default=str(V2.NEG_TABLE_DIR))
    p.add_argument("--neg-labels", default=str(V2.NEG_LABELS_DIR / "labels.parquet"))
    p.add_argument("--neg-rivals", default=str(V2.NEG_RIVALS_DIR))
    p.add_argument("--neg-session", default="neg")
    p.add_argument("--neg-s1-name", default="s1_neg_v2")
    p.add_argument("--neg-s2-name", default="s2_neg_v2")
    p.add_argument("--neg-s3-name", default="s3_neg_v2")
    p.add_argument("--neg-s1-steps", type=int, default=10000)
    p.add_argument("--neg-s2-steps", type=int, default=10000)
    p.add_argument("--neg-s3-steps", type=int, default=8000)
    p.add_argument("--neg-s1-init", default=None, help="optional existing checkpoint to warm-start Negative Stage 1")
    p.add_argument("--neg-s2-init", default=None, help="optional existing checkpoint to init Negative Stage 2 when --neg-s1-steps=0")
    p.add_argument("--neg-s3-init", default=None, help="optional existing checkpoint to init Negative Stage 3 when --neg-s2-steps=0")
    p.add_argument("--s3-tau", type=float, default=None, help="optional Stage 3 InfoNCE temperature override")
    p.add_argument("--s3-lambda-rank", type=float, default=None, help="optional Stage 3 ranking loss weight override")
    p.add_argument("--s3-lambda-anchor", type=float, default=None, help="optional Stage 3 positive anchor weight override")
    p.add_argument("--s3-lambda-anchor-rival", type=float, default=None, help="optional Stage 3 rival anchor weight override")
    p.add_argument("--s3-energy-dropout-mode", default=None, help="optional Stage 3 energy_dropout_mode override")
    p.add_argument("--s3-energy-dropout-35", type=float, default=None, help="optional Stage 3 energy_dropout_35 probability override")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="0-CU offline dry-run verifying code bundle, upload sizes, and leakage records")
    add_common_train_args(p_plan)
    p_plan.add_argument("--check-colab", action="store_true", default=False, help="also query read-only colab usage/sessions")

    p_pos = sub.add_parser("train-pos", help="Run Positive v2 Stage 2 -> Stage 3 on 1 high-power GPU VM")
    add_common_train_args(p_pos)

    p_neg = sub.add_parser("train-neg", help="Run Negative v2 Stage 1 -> Stage 2 -> Stage 3 on 1 high-power GPU VM")
    add_common_train_args(p_neg)

    p_par = sub.add_parser("train-parallel", help="Run Positive v2 & Negative v2 concurrently on 2 isolated GPU VMs")
    add_common_train_args(p_par)

    for gcmd, def_gate, mode_choices in (
        ("eval-gate-pos", V2.default_pos_gate_dir(), ("baseline", "candidate")),
        ("eval-gate-neg", V2.default_neg_gate_dir(), ("base_shift", "base_neg", "candidate")),
    ):
        pg = sub.add_parser(gcmd, help=f"Run locked Gate simulation ({gcmd}, strict FP32 TF32 OFF)")
        pg.add_argument("--name", required=True)
        pg.add_argument("--session", default=None)
        pg.add_argument("--ckpt", required=True)
        pg.add_argument("--gate", default=str(def_gate) if def_gate is not None else "")
        pg.add_argument("--out", required=True)
        pg.add_argument("--mode", choices=mode_choices, default="candidate")
        pg.add_argument("--gpu", default="H100")
        pg.add_argument("--fallback-gpu", default="G4,A100,L4")
        pg.add_argument("--high-mem", action="store_true", default=False)
        pg.add_argument("--sim-batch", type=int, default=96)
        pg.add_argument("--workers", type=int, default=4)
        pg.add_argument("--score-workers", type=int, default=4)
        pg.add_argument("--gpu-procs", type=int, default=2)
        pg.add_argument("--num-shards", type=int, default=1)
        pg.add_argument("--max-parallel", type=int, default=1)
        pg.add_argument("--shard-ids", nargs="*", type=int, default=None, help="optional subset of shard IDs to run without merging")

    p_sim = sub.add_parser("downstream-sim", help="Run strict FP32 non-TF32 downstream simulation on 1 GPU VM")
    p_sim.add_argument("--session", default="sim")
    p_sim.add_argument("--ckpt", required=True)
    p_sim.add_argument("--manifest", required=True)
    p_sim.add_argument("--out", required=True)
    p_sim.add_argument("--gpu", default="H100")
    p_sim.add_argument("--fallback-gpu", default="G4,A100,L4")
    p_sim.add_argument("--high-mem", action="store_true", default=False)
    p_sim.add_argument("--sim-batch", type=int, default=96)
    p_sim.add_argument("--workers", type=int, default=4)
    p_sim.add_argument("--parity-n", type=int, default=200)

    args = ap.parse_args(argv)
    if args.cmd == "plan":
        cmd_plan(args)
    elif args.cmd == "train-pos":
        _run_pos_pipeline(args)
    elif args.cmd == "train-neg":
        _run_neg_pipeline(args)
    elif args.cmd == "train-parallel":
        cmd_train_parallel(args)
    elif args.cmd in ("eval-gate-pos", "eval-gate-neg"):
        cmd_eval_gate(args)
    elif args.cmd == "downstream-sim":
        cmd_downstream_sim(args)


if __name__ == "__main__":
    main()
