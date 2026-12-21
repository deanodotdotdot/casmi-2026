"""Safe, 1-GPU-at-a-time Google Colab launcher for Experiment 1 (Stage 3 Contrastive Hard-Isomer Fine-Tuning).

Strictly enforces all concurrency, isolation, budget, and reliability rules:
- AT MOST 1 CONCURRENT COLAB GPU VM at any time (never launches parallel VMs).
- Explicit session name `-s e1-<step>` and isolated `--config build/glacier_stage3/colab/sessions_e1_<step>.json`.
- Prefers `--gpu L4 --fallback-gpu A100,T4`.
- Detached remote execution (`run_remote_bg`) with non-blocking timeouts and `nvidia-smi` heartbeats.
- Atomic checkpoint syncs every `sync-every` steps (default 2,500) + automatic VM retry on preemption.
- Always calls `colab stop -s <name> --config <cfg>` inside `finally:` and logs CU before & after.

Subcommands:
  - `smoke`: 200-step L4 smoke test (checks VRAM, step/s, loss convergence, zero NaNs, val step 0 -> 200).
  - `train`: full Stage 3 contrastive fine-tuning (`15,000-20,000` steps) on 1x L4 with periodic atomic syncs.
  - `eval-gate`: full locked Stage 0-2 Gate simulation on 1x L4 (`--gpu-procs 2`, TF32 OFF) + downloads compact scores.

Usage:
  .venv/bin/python -I pipeline/results/glacier_stage3/scripts/colab_stage3.py smoke --name s3_smoke
  .venv/bin/python -I pipeline/results/glacier_stage3/scripts/colab_stage3.py train --name s3_arm3 --steps 15000
  .venv/bin/python -I pipeline/results/glacier_stage3/scripts/colab_stage3.py eval-gate --name s3_arm3 --ckpt ...
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"))

import colab_ops as CO  # noqa: E402
import common as C  # noqa: E402
from pipeline.paths import INPUTS, OUT, lock  # noqa: E402


def _default_sim_path(*parts: str) -> Path:
    shared = INPUTS.joinpath("simulator_timstof", *parts)
    if shared.exists():
        return shared
    sibling = ROOT.parent.joinpath("mass-spec-exp-simulator-timstof", "build", "simulator_timstof", *parts)
    if sibling.exists():
        return sibling
    return shared


STAGE3_BUILD = OUT / "glacier_stage3"
COLAB_DIR = STAGE3_BUILD / "colab"
DEFAULT_TABLE = _default_sim_path("table")
DEFAULT_GATE = _default_sim_path("gate")
DEFAULT_INIT = _default_sim_path("stage2", "s2_arm3", "best.pt")
DEFAULT_RIVALS = STAGE3_BUILD / "rivals"

# Redirect colab_ops scratch files into our isolated Stage 3 colab directory
CO.C.COLAB_DIR = COLAB_DIR
CO.COLAB_CONFIG = COLAB_DIR / "sessions.json"

STAGE3_CODE_INCLUDE = (
    "clean",
    "pipeline/__init__.py",
    "pipeline/paths.py",
    "pipeline/glacier",
    "pipeline/isomer_rank/__init__.py",
    "pipeline/isomer_rank/simulated.py",
    "pipeline/results/simulator_timstof/scripts",
    "pipeline/results/glacier_stage3/scripts",
)


def stage3_session_config(step_tag: str) -> tuple[str, Path]:
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in step_tag)
    session = f"e1-{safe}"
    cfg = COLAB_DIR / f"sessions_e1_{safe}.json"
    return session, cfg


def build_stage3_code_tarball(out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tar.gz.tmp")
    with tarfile.open(tmp, "w:gz") as tf:
        for rel in STAGE3_CODE_INCLUDE:
            src = ROOT / rel
            if not src.exists():
                raise FileNotFoundError(f"missing code path for bundle: {src}")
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
        m = re.search(r"Current balance:\s*([0-9.]+)", res.stdout)
        return float(m.group(1)) if m else None
    except Exception:
        return None


def record_cu_event(event: str, session: str, cu_before: float | None, cu_after: float | None, wall_s: float) -> None:
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    p = COLAB_DIR / "cu_ledger.jsonl"
    rec = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "event": event,
        "session": session,
        "cu_before": cu_before,
        "cu_after": cu_after,
        "cu_delta": round(cu_before - cu_after, 4) if (cu_before is not None and cu_after is not None) else None,
        "wall_seconds": round(wall_s, 1),
    }
    with p.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    C.log(f"CU ledger: {json.dumps(rec)}")


def _run_stage3_training(args, is_smoke: bool) -> None:
    step_tag = args.step_tag or ("smoke" if is_smoke else args.name)
    session, cfg = stage3_session_config(step_tag)
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    run_local = STAGE3_BUILD / args.name
    run_local.mkdir(parents=True, exist_ok=True)

    table_dir = Path(args.table).resolve()
    rivals_dir = Path(args.rivals).resolve()
    init_ckpt = Path(args.init).resolve()
    for p in (table_dir / "spectra.parquet", rivals_dir / "train_rivals.parquet", rivals_dir / "val_rivals.parquet", rivals_dir / "rival_pool.parquet", init_ckpt):
        if not p.exists():
            raise FileNotFoundError(f"missing required input: {p}")

    # Verify mine_record.json zero-leakage audit locally BEFORE allocating any GPU
    mrec = json.loads((rivals_dir / "mine_record.json").read_text())
    audit = mrec.get("zero_leakage_audit", {})
    if not audit or any(v != 0 for v in audit.values()):
        raise RuntimeError(f"Aborting before Colab allocation: rival leakage audit failed: {audit}")

    with lock(run_local):
        code_tar = build_stage3_code_tarball(COLAB_DIR / f"code_{session}.tar.gz")
        table_tar = CO.build_data_tarball(
            table_dir,
            ["spectra.parquet", "peaks_mz.npy", "peaks_it.npy", "offsets.npy"],
            COLAB_DIR / f"table_{session}.tar",
        )
        rivals_tar = CO.build_data_tarball(
            rivals_dir,
            ["rival_pool.parquet", "train_rivals.parquet", "val_rivals.parquet", "mine_record.json"],
            COLAB_DIR / f"rivals_{session}.tar",
        )

        sync_every = args.sync_every if args.sync_every > 0 else args.steps
        all_targets = list(range(sync_every, args.steps + 1, sync_every))
        if not all_targets or all_targets[-1] != args.steps:
            all_targets.append(args.steps)

        try:
            for vm_attempt in range(1, args.max_vm_retries + 2):
                resumed_from_local = False
                chunk_targets = list(all_targets)
                if (args.resume_local or vm_attempt > 1) and (run_local / "train_state.pt").exists():
                    import torch
                    st = torch.load(run_local / "train_state.pt", map_location="cpu", weights_only=False)
                    resume_step = int(st["step"])
                    chunk_targets = [t for t in all_targets if t > resume_step]
                    resumed_from_local = True
                    C.log(f"Stage 3 {args.name} (VM attempt {vm_attempt}): resuming from local step {resume_step}, remaining={chunk_targets}")
                    if not chunk_targets:
                        C.log(f"Stage 3 {args.name} already completed step {resume_step} >= {args.steps}.")
                        return

                started = False
                scratch_files: list[Path] = []
                should_retry = False
                t_vm0 = time.time()
                cu_before = query_cu_balance(cfg)
                try:
                    CO.check_status(cfg)
                    CO.allocate_session(session, args.gpu, args.high_mem, fallback_gpu=args.fallback_gpu, config=cfg)
                    started = True

                    CO.upload_chunked(session, code_tar, "/content/code.tar.gz", config=cfg)
                    CO.ensure_remote_env(session, cfg)
                    CO.upload_chunked(session, init_ckpt, "/content/s2_anchor.pt", config=cfg)
                    CO.upload_chunked(session, table_tar, "/content/table_bundle.tar", config=cfg)
                    CO.upload_chunked(session, rivals_tar, "/content/rivals_bundle.tar", config=cfg)

                    unpack_py = (
                        f"import os, tarfile\n"
                        f"for src, dst in [('/content/table_bundle.tar', '/content/table'), ('/content/rivals_bundle.tar', '/content/rivals')]:\n"
                        f"    os.makedirs(dst, exist_ok=True)\n"
                        f"    with tarfile.open(src, 'r') as tf: tf.extractall(dst)\n"
                        f"    os.remove(src)\n"
                        f"os.makedirs('/content/runs/{args.name}', exist_ok=True)\n"
                        f"print('UNPACKED_S3', flush=True)\n"
                    )
                    uf = COLAB_DIR / f"_unpack_{session}.py"
                    uf.write_text(unpack_py)
                    scratch_files.append(uf)
                    CO.exec_with_retry(
                        session, uf, remote_timeout=180, local_timeout=210.0, retries=3,
                        sentinel="UNPACKED_S3", restart_on_fail=True, config=cfg,
                    )

                    if resumed_from_local:
                        for fname in ("last.pt", "train_state.pt", "log.jsonl", "best.pt", "best_unconstrained.pt"):
                            lp = run_local / fname
                            if lp.exists():
                                CO.upload_chunked(session, lp, f"/content/runs/{args.name}/{fname}", config=cfg)

                    for idx, target_step in enumerate(chunk_targets):
                        resume_flags = ["--resume", f"/content/runs/{args.name}"] if (idx > 0 or resumed_from_local) else []
                        cmd_list = [
                            "python3", "-I", "/content/work/pipeline/results/glacier_stage3/scripts/stage3_train.py",
                            "--name", args.name,
                            "--table", "/content/table",
                            "--rivals", "/content/rivals",
                            "--out-root", "/content/runs",
                            "--init", "/content/s2_anchor.pt",
                            "--anchor-ckpt", "/content/s2_anchor.pt",
                            "--steps", str(args.steps),
                            "--stop-step", str(target_step),
                            "--batch-groups", str(args.batch_groups),
                            "--grad-accum", str(args.grad_accum),
                            "--num-rivals", str(args.num_rivals),
                            "--hard-rivals", str(args.hard_rivals),
                            "--tau", str(args.tau),
                            "--lambda-rank", str(args.lambda_rank),
                            "--lambda-recon", str(args.lambda_recon),
                            "--lambda-anchor", str(args.lambda_anchor),
                            "--lambda-anchor-rival", str(args.lambda_anchor_rival),
                            "--energy-dropout-35", str(args.energy_dropout_35),
                            "--inten-enc-lr", str(args.inten_enc_lr),
                            "--inten-dec-lr", str(args.inten_dec_lr),
                            "--gate-lr", str(args.gate_lr),
                            "--weight-decay", str(args.weight_decay),
                            "--warmup", str(args.warmup),
                            "--timstof-share", str(args.timstof_share),
                            "--cho-weight", str(args.cho_weight),
                            "--large-weight", str(args.large_weight),
                            "--np-weight", str(args.np_weight),
                            "--workers", str(args.workers),
                            "--eval-every", str(args.eval_every),
                            "--log-every", str(args.log_every),
                            "--val-rank-limit", str(args.val_rank_limit),
                            "--val-batch", str(args.val_batch),
                            "--device", "cuda",
                            "--seed", str(args.seed),
                            *resume_flags,
                        ]
                        CO.run_remote_bg(
                            session, f"s3_{args.name}_{target_step}", cmd_list,
                            poll_sec=30 if is_smoke else 45,
                            max_seconds=3600.0 if is_smoke else 14400.0,
                            max_idle_seconds=600.0,
                            config=cfg,
                        )
                        sync_files = ("best.pt", "best_unconstrained.pt", "last.pt", "train_state.pt", "log.jsonl", "config.json")
                        for fname in sync_files:
                            CO.download_chunked(session, f"/content/runs/{args.name}/{fname}", run_local / fname, config=cfg)
                        C.log(f"Synced Stage 3 {args.name} through step {target_step}.")
                    return
                except Exception as e:
                    C.log(f"Stage 3 {args.name} VM attempt {vm_attempt}/{args.max_vm_retries + 1} failed: {e}")
                    if vm_attempt > args.max_vm_retries:
                        raise
                    should_retry = True
                finally:
                    if started:
                        try:
                            CO.run_colab("stop", "-s", session, timeout=180.0, check=False, config=cfg)
                        finally:
                            cu_after = query_cu_balance(cfg)
                            CO.run_colab("sessions", timeout=60.0, check=False, config=cfg)
                            record_cu_event("smoke" if is_smoke else "train", session, cu_before, cu_after, time.time() - t_vm0)
                    for tmp_p in scratch_files:
                        if tmp_p.exists():
                            tmp_p.unlink()
                if should_retry:
                    C.log("Stopped broken VM; recovering on fresh Colab VM in 20s...")
                    time.sleep(20)
        finally:
            for tmp_p in (code_tar, table_tar, rivals_tar):
                if tmp_p.exists():
                    tmp_p.unlink()


def cmd_eval_gate(args) -> None:
    """Run full locked Stage 0-2 Gate simulation on 1x L4 (`--gpu-procs 2`, TF32 OFF) -> download compact scores."""
    step_tag = args.step_tag or f"eval-{args.name}"
    session, cfg = stage3_session_config(step_tag)
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(args.ckpt).resolve()
    gate_dir = Path(args.gate).resolve()

    with lock(out_dir):
        code_tar = build_stage3_code_tarball(COLAB_DIR / f"code_{session}.tar.gz")
        gate_files = [
            "molecules.parquet", "spectra_mh.parquet", "spectra_proxy.parquet",
            "rivals_index.parquet", "rivals_shortlist.parquet", "sim_manifest.parquet", "parity_sample.parquet",
        ]
        gate_tar = CO.build_data_tarball(gate_dir, gate_files, COLAB_DIR / f"gate_{session}.tar")

        try:
            for attempt in range(1, 3):
                started = False
                t_vm0 = time.time()
                cu_before = query_cu_balance(cfg)
                try:
                    CO.check_status(cfg)
                    CO.allocate_session(session, args.gpu, args.high_mem, fallback_gpu=args.fallback_gpu, config=cfg)
                    started = True

                    CO.upload_chunked(session, code_tar, "/content/code.tar.gz", config=cfg)
                    CO.ensure_remote_env(session, cfg)
                    CO.upload_chunked(session, ckpt_path, "/content/candidate.pt", config=cfg)
                    CO.upload_chunked(session, gate_tar, "/content/gate_bundle.tar", config=cfg)

                    pre_py = (
                        "import os, tarfile\n"
                        "os.makedirs('/content/gate', exist_ok=True)\n"
                        "with tarfile.open('/content/gate_bundle.tar', 'r') as tf: tf.extractall('/content/gate')\n"
                        "os.remove('/content/gate_bundle.tar')\n"
                        "os.makedirs('/content/out_eval', exist_ok=True)\n"
                    )
                    eval_cmd = [
                        "python3", "-I", "/content/work/pipeline/results/simulator_timstof/scripts/simulate_gpu.py",
                        "simulate", "--ckpt", "/content/candidate.pt", "--mode", "candidate",
                        "--gate", "/content/gate", "--out", "/content/out_eval",
                        "--device", "cuda", "--batch", str(args.sim_batch), "--workers", str(args.workers),
                        "--score-workers", str(args.score_workers),
                        "--gpu-procs", str(args.gpu_procs),
                    ]
                    CO.run_remote_bg(
                        session, f"gate_{args.name}", eval_cmd, pre_python=pre_py,
                        poll_sec=45, max_seconds=14400.0, max_idle_seconds=600.0, config=cfg,
                    )
                    for fname in (
                        "scores_spectra.parquet", "scores_molecules.parquet", "scores_proxy.parquet",
                        "parity_gpu.parquet", "answer_sims.parquet", "sim_record.json",
                    ):
                        CO.download_chunked(session, f"/content/out_eval/{fname}", out_dir / fname, config=cfg)
                    C.log(f"Full Gate evaluation downloaded to {out_dir}.")
                    return
                except Exception as e:
                    C.log(f"Gate eval attempt {attempt}/2 failed: {e}")
                    if attempt >= 2:
                        raise
                    time.sleep(20)
                finally:
                    if started:
                        try:
                            CO.run_colab("stop", "-s", session, timeout=180.0, check=False, config=cfg)
                        finally:
                            cu_after = query_cu_balance(cfg)
                            CO.run_colab("sessions", timeout=60.0, check=False, config=cfg)
                            record_cu_event("eval-gate", session, cu_before, cu_after, time.time() - t_vm0)
        finally:
            for tmp_p in (code_tar, gate_tar):
                if tmp_p.exists():
                    tmp_p.unlink()


def _add_train_args(p: argparse.ArgumentParser, default_steps: int, default_eval: int, default_sync: int, default_log: int) -> None:
    p.add_argument("--name", required=True)
    p.add_argument("--step-tag", default=None)
    p.add_argument("--table", default=str(DEFAULT_TABLE))
    p.add_argument("--rivals", default=str(DEFAULT_RIVALS))
    p.add_argument("--init", default=str(DEFAULT_INIT))
    p.add_argument("--gpu", default="L4")
    p.add_argument("--fallback-gpu", default="A100,T4")
    p.add_argument("--high-mem", action="store_true")
    p.add_argument("--steps", type=int, default=default_steps)
    p.add_argument("--batch-groups", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--num-rivals", type=int, default=7)
    p.add_argument("--hard-rivals", type=int, default=4)
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--lambda-rank", type=float, default=1.0)
    p.add_argument("--lambda-recon", type=float, default=1.0)
    p.add_argument("--lambda-anchor", type=float, default=0.25)
    p.add_argument("--lambda-anchor-rival", type=float, default=0.10)
    p.add_argument("--energy-dropout-35", type=float, default=0.15)
    p.add_argument("--inten-enc-lr", type=float, default=5e-6)
    p.add_argument("--inten-dec-lr", type=float, default=1.5e-5)
    p.add_argument("--gate-lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--timstof-share", type=float, default=0.35)
    p.add_argument("--cho-weight", type=float, default=5.0)
    p.add_argument("--large-weight", type=float, default=2.0)
    p.add_argument("--np-weight", type=float, default=1.5)
    p.add_argument("--eval-every", type=int, default=default_eval)
    p.add_argument("--sync-every", type=int, default=default_sync)
    p.add_argument("--log-every", type=int, default=default_log)
    p.add_argument("--val-rank-limit", type=int, default=500)
    p.add_argument("--val-batch", type=int, default=48)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-vm-retries", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume-local", action="store_true")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    sm = sub.add_parser("smoke")
    _add_train_args(sm, default_steps=200, default_eval=200, default_sync=200, default_log=25)

    tr = sub.add_parser("train")
    _add_train_args(tr, default_steps=15000, default_eval=2000, default_sync=2500, default_log=50)

    ev = sub.add_parser("eval-gate")
    ev.add_argument("--name", required=True)
    ev.add_argument("--step-tag", default=None)
    ev.add_argument("--ckpt", required=True)
    ev.add_argument("--gate", default=str(DEFAULT_GATE))
    ev.add_argument("--out", required=True)
    ev.add_argument("--gpu", default="L4")
    ev.add_argument("--fallback-gpu", default="A100,T4")
    ev.add_argument("--high-mem", action="store_true")
    ev.add_argument("--sim-batch", type=int, default=64)
    ev.add_argument("--workers", type=int, default=4)
    ev.add_argument("--score-workers", type=int, default=8)
    ev.add_argument("--gpu-procs", type=int, default=2)

    args = ap.parse_args()
    if args.cmd == "smoke":
        _run_stage3_training(args, is_smoke=True)
    elif args.cmd == "train":
        _run_stage3_training(args, is_smoke=False)
    else:
        cmd_eval_gate(args)


if __name__ == "__main__":
    main()
