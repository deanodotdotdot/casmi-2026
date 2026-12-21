"""Safe, 1-VM-max Google Colab GPU orchestrator for Experiment 3 (`exp-glacier-neg`).

Strictly enforces ALL concurrency, budget, and reliability rules:
  - AT MOST 1 CONCURRENT COLAB GPU VM at any moment (sequential steps only!).
  - Explicit session name `-s e3-<step>` and isolated `--config build/glacier_neg/colab/sessions_e3_<step>.json`.
  - Preferred GPU order: `--gpu L4 --fallback-gpu A100,T4`.
  - Detached remote execution (`run_remote_bg`) with `nvidia-smi` heartbeats and non-blocking timeouts.
  - Atomic checkpoint syncs every 5,000 steps + automatic VM recovery (`--max-vm-retries 2`).
  - Guaranteed `colab stop -s <name> --config <path>` inside `finally:` + CU ledger recording before/after every run!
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"))

import colab_ops as POS_OPS  # noqa: E402
import neg_common as C  # noqa: E402
from pipeline.paths import lock  # noqa: E402

# Redirect POS_OPS.C.COLAB_DIR to our worktree's build/glacier_neg/colab so all temp scripts stay inside our worktree!
POS_OPS.C.COLAB_DIR = C.COLAB_DIR

NEG_CODE_INCLUDE = (
    "clean",
    "pipeline/__init__.py",
    "pipeline/paths.py",
    "pipeline/glacier",
    "pipeline/isomer_rank/__init__.py",
    "pipeline/isomer_rank/simulated.py",
    "pipeline/results/simulator_timstof/scripts/common.py",
    "pipeline/results/simulator_timstof/scripts/train.py",
    "pipeline/results/simulator_timstof/scripts/stage2_train.py",
    "pipeline/results/glacier_neg/scripts",
)


def e3_session_config(step_name: str) -> tuple[str, Path]:
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in step_name)
    session = f"e3-{safe}"
    cfg = C.COLAB_DIR / f"sessions_e3_{safe}.json"
    return session, cfg


def parse_cu_balance(stdout: str) -> float | None:
    m = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", stdout)
    return float(m.group(1)) if m else None


def check_usage_cu(cfg: Path) -> float | None:
    res = POS_OPS.run_colab("usage", timeout=60.0, config=cfg)
    POS_OPS.run_colab("sessions", timeout=60.0, config=cfg)
    return parse_cu_balance(res.stdout)


def record_cu(step: str, cu_before: float | None, cu_after: float | None, wall_s: float) -> None:
    C.COLAB_DIR.mkdir(parents=True, exist_ok=True)
    spent = round(cu_before - cu_after, 3) if (cu_before is not None and cu_after is not None) else None
    rec = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "step": step,
        "cu_before": cu_before,
        "cu_after": cu_after,
        "cu_spent_delta": spent,
        "wall_seconds": round(wall_s, 1),
    }
    with (C.COLAB_DIR / "cu_ledger.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")
    C.log(f"CU ledger [{step}]: before={cu_before}, after={cu_after}, delta={spent} CU, wall={wall_s:.1f}s")


def build_neg_code_tarball(out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tar.gz.tmp")
    with tarfile.open(tmp, "w:gz") as tf:
        for rel in NEG_CODE_INCLUDE:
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


def cmd_stage0(args) -> None:
    """Run BOTH Stage 0 baselines (base_shift AND base_neg) sequentially on ONE 1x L4 VM."""
    session, cfg = e3_session_config("stage0")
    C.COLAB_DIR.mkdir(parents=True, exist_ok=True)
    out_shift = C.STAGE0_DIR / "base_shift"
    out_neg = C.STAGE0_DIR / "base_neg"
    out_shift.mkdir(parents=True, exist_ok=True)
    out_neg.mkdir(parents=True, exist_ok=True)

    with lock(C.STAGE0_DIR):
        code_tar = build_neg_code_tarball(C.COLAB_DIR / f"code_{session}.tar.gz")
        gate_files = ["molecules.parquet", "spectra_neg.parquet", "rivals_index.parquet", "rivals_shortlist.parquet", "sim_manifest.parquet", "parity_sample.parquet"]
        gate_tar = POS_OPS.build_data_tarball(C.GATE_DIR, gate_files, C.COLAB_DIR / f"gate_{session}.tar")

        t0 = time.time()
        cu_before = check_usage_cu(cfg)
        started = False
        try:
            POS_OPS.allocate_session(session, args.gpu, fallback_gpu=args.fallback_gpu, config=cfg)
            started = True
            POS_OPS.upload_chunked(session, code_tar, "/content/code.tar.gz", config=cfg)
            POS_OPS.ensure_remote_env(session, cfg)
            POS_OPS.upload_chunked(session, C.GLACIER_CKPT, "/content/glacier_msg.ckpt", config=cfg)
            POS_OPS.upload_chunked(session, gate_tar, "/content/gate_bundle.tar", config=cfg)

            pre_py = (
                "import os, tarfile\n"
                "os.makedirs('/content/gate', exist_ok=True)\n"
                "tarfile.open('/content/gate_bundle.tar').extractall('/content/gate')\n"
                "os.makedirs('/content/out_shift', exist_ok=True)\n"
                "os.makedirs('/content/out_neg', exist_ok=True)\n"
            )
            # 1. Production -2 H+ shift baseline ([M+H]+ -> shift -2 H+)
            cmd_shift = [
                "python3", "-I", "/content/work/pipeline/results/glacier_neg/scripts/simulate_neg_gpu.py",
                "simulate", "--ckpt", "/content/glacier_msg.ckpt", "--mode", "base_shift",
                "--gate", "/content/gate", "--out", "/content/out_shift",
                "--device", "cuda", "--batch", str(args.sim_batch), "--workers", str(args.workers),
                "--score-workers", str(args.score_workers), "--gpu-procs", str(args.gpu_procs),
            ]
            POS_OPS.run_remote_bg(session, "e3_s0_shift", cmd_shift, pre_python=pre_py, poll_sec=45, max_seconds=7200.0, max_idle_seconds=600.0, config=cfg)
            for fname in ("scores_spectra.parquet", "scores_molecules.parquet", "parity_gpu.parquet", "answer_sims.parquet", "sim_record.json"):
                POS_OPS.download_chunked(session, f"/content/out_shift/{fname}", out_shift / fname, config=cfg)

            # 2. Direct untrained [M-H]- baseline
            cmd_neg = [
                "python3", "-I", "/content/work/pipeline/results/glacier_neg/scripts/simulate_neg_gpu.py",
                "simulate", "--ckpt", "/content/glacier_msg.ckpt", "--mode", "base_neg",
                "--gate", "/content/gate", "--out", "/content/out_neg",
                "--device", "cuda", "--batch", str(args.sim_batch), "--workers", str(args.workers),
                "--score-workers", str(args.score_workers), "--gpu-procs", str(args.gpu_procs),
            ]
            POS_OPS.run_remote_bg(session, "e3_s0_neg", cmd_neg, poll_sec=45, max_seconds=7200.0, max_idle_seconds=600.0, config=cfg)
            for fname in ("scores_spectra.parquet", "scores_molecules.parquet", "parity_gpu.parquet", "answer_sims.parquet", "sim_record.json"):
                POS_OPS.download_chunked(session, f"/content/out_neg/{fname}", out_neg / fname, config=cfg)
        finally:
            if started:
                POS_OPS.run_colab("stop", "-s", session, timeout=180.0, check=False, config=cfg)
            cu_after = check_usage_cu(cfg)
            record_cu("stage0", cu_before, cu_after, time.time() - t0)
            for p in (code_tar, gate_tar):
                if p.exists():
                    p.unlink()


def cmd_stage1_train(args) -> None:
    """Train Stage 1 negative intensity model (`s1_neg`) on ONE 1x L4 VM with 5,000-step atomic syncs and VM auto-recovery."""
    session, cfg = e3_session_config(f"s1_{args.name}")
    C.COLAB_DIR.mkdir(parents=True, exist_ok=True)
    run_local = C.STAGE1_DIR / args.name
    run_local.mkdir(parents=True, exist_ok=True)

    with lock(run_local):
        code_tar = build_neg_code_tarball(C.COLAB_DIR / f"code_{session}.tar.gz")
        table_tar = POS_OPS.build_data_tarball(C.TABLE_DIR, ["spectra.parquet", "peaks_mz.npy", "peaks_it.npy", "offsets.npy"], C.COLAB_DIR / f"table_{session}.tar")

        sync_every = args.sync_every if args.sync_every > 0 else args.steps
        all_targets = list(range(sync_every, args.steps + 1, sync_every))
        if not all_targets or all_targets[-1] != args.steps:
            all_targets.append(args.steps)

        t0 = time.time()
        cu_before = check_usage_cu(cfg)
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
                    C.log(f"Stage 1 {args.name} (VM attempt {vm_attempt}): resuming from local step {resume_step}, remaining={chunk_targets}")
                    if not chunk_targets:
                        return

                started = False
                should_retry = False
                try:
                    POS_OPS.allocate_session(session, args.gpu, fallback_gpu=args.fallback_gpu, config=cfg)
                    started = True
                    POS_OPS.upload_chunked(session, code_tar, "/content/code.tar.gz", config=cfg)
                    POS_OPS.ensure_remote_env(session, cfg)
                    POS_OPS.upload_chunked(session, C.GLACIER_CKPT, "/content/glacier_msg.ckpt", config=cfg)
                    POS_OPS.upload_chunked(session, table_tar, "/content/table_bundle.tar", config=cfg)

                    uf = C.COLAB_DIR / f"_unpack_{session}.py"
                    uf.write_text(
                        f"import os, tarfile\n"
                        f"os.makedirs('/content/table', exist_ok=True)\n"
                        f"os.makedirs('/content/runs/{args.name}', exist_ok=True)\n"
                        f"tarfile.open('/content/table_bundle.tar').extractall('/content/table')\n"
                        f"print('UNPACKED', flush=True)\n"
                    )
                    try:
                        POS_OPS.exec_with_retry(session, uf, remote_timeout=180, local_timeout=210.0, retries=3, sentinel="UNPACKED", restart_on_fail=True, config=cfg)
                    finally:
                        if uf.exists():
                            uf.unlink()

                    if resumed_from_local:
                        for fname in ("last.pt", "train_state.pt", "log.jsonl", "best.pt", "best_overall.pt"):
                            lp = run_local / fname
                            if lp.exists():
                                POS_OPS.upload_chunked(session, lp, f"/content/runs/{args.name}/{fname}", config=cfg)

                    for idx, target_step in enumerate(chunk_targets):
                        resume_flags = ["--resume", f"/content/runs/{args.name}"] if (idx > 0 or resumed_from_local) else []
                        cmd_list = [
                            "python3", "-I", "/content/work/pipeline/results/glacier_neg/scripts/train_neg.py",
                            "--name", args.name, "--table", "/content/table", "--out-root", "/content/runs",
                            "--release-ckpt", "/content/glacier_msg.ckpt",
                            "--losses", *args.losses, "--own-encoder",
                            "--steps", str(args.steps), "--stop-step", str(target_step), "--batch", str(args.batch),
                            "--lr", str(args.lr), "--encoder-lr", str(args.encoder_lr), "--gate-lr", str(args.gate_lr),
                            "--weight-decay", str(args.weight_decay), "--warmup", str(args.warmup),
                            "--timstof-share", str(args.timstof_share), "--cho-weight", str(args.cho_weight),
                            "--large-weight", str(args.large_weight), "--np-weight", str(args.np_weight),
                            "--workers", str(args.workers), "--eval-every", str(args.eval_every),
                            "--device", "cuda", "--seed", str(args.seed), *resume_flags,
                        ]
                        POS_OPS.run_remote_bg(session, f"e3_s1_{target_step}", cmd_list, poll_sec=45, max_seconds=10800.0, max_idle_seconds=600.0, config=cfg)
                        for fname in ("best.pt", "best_overall.pt", "last.pt", "train_state.pt", "log.jsonl", "config.json"):
                            POS_OPS.download_chunked(session, f"/content/runs/{args.name}/{fname}", run_local / fname, config=cfg)
                        C.log(f"Synced Stage 1 {args.name} through step {target_step}.")
                    return
                except Exception as e:
                    C.log(f"Stage 1 {args.name} VM attempt {vm_attempt} failed: {e}")
                    if vm_attempt > args.max_vm_retries:
                        raise
                    should_retry = True
                finally:
                    if started:
                        POS_OPS.run_colab("stop", "-s", session, timeout=180.0, check=False, config=cfg)
                if should_retry:
                    time.sleep(20)
        finally:
            cu_after = check_usage_cu(cfg)
            record_cu(f"stage1_{args.name}", cu_before, cu_after, time.time() - t0)
            for p in (code_tar, table_tar):
                if p.exists():
                    p.unlink()


def cmd_stage2_train(args) -> None:
    """Train Stage 2 joint negative fragment+intensity model (`s2_neg`) on ONE 1x L4 VM with 5,000-step atomic syncs."""
    session, cfg = e3_session_config(f"s2_{args.name}")
    C.COLAB_DIR.mkdir(parents=True, exist_ok=True)
    run_local = C.STAGE2_DIR / args.name
    run_local.mkdir(parents=True, exist_ok=True)

    init_ckpt = Path(args.init).resolve()
    labels_pq = Path(args.labels).resolve()
    if not init_ckpt.exists():
        raise FileNotFoundError(f"missing --init checkpoint: {init_ckpt}")
    if not labels_pq.exists():
        raise FileNotFoundError(f"missing --labels parquet: {labels_pq}")

    with lock(run_local):
        code_tar = build_neg_code_tarball(C.COLAB_DIR / f"code_{session}.tar.gz")
        table_tar = POS_OPS.build_data_tarball(C.TABLE_DIR, ["spectra.parquet", "peaks_mz.npy", "peaks_it.npy", "offsets.npy"], C.COLAB_DIR / f"table_{session}.tar")

        sync_every = args.sync_every if args.sync_every > 0 else args.steps
        all_targets = list(range(sync_every, args.steps + 1, sync_every))
        if not all_targets or all_targets[-1] != args.steps:
            all_targets.append(args.steps)

        t0 = time.time()
        cu_before = check_usage_cu(cfg)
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
                    C.log(f"Stage 2 {args.name} (VM attempt {vm_attempt}): resuming from local step {resume_step}, remaining={chunk_targets}")
                    if not chunk_targets:
                        return

                started = False
                should_retry = False
                try:
                    POS_OPS.allocate_session(session, args.gpu, fallback_gpu=args.fallback_gpu, config=cfg)
                    started = True
                    POS_OPS.upload_chunked(session, code_tar, "/content/code.tar.gz", config=cfg)
                    POS_OPS.ensure_remote_env(session, cfg)
                    POS_OPS.upload_chunked(session, init_ckpt, "/content/init_teacher.pt", config=cfg)
                    POS_OPS.upload_chunked(session, labels_pq, "/content/stage2_labels.parquet", config=cfg)
                    POS_OPS.upload_chunked(session, table_tar, "/content/table_bundle.tar", config=cfg)

                    uf = C.COLAB_DIR / f"_unpack_{session}.py"
                    uf.write_text(
                        f"import os, tarfile\n"
                        f"os.makedirs('/content/table', exist_ok=True)\n"
                        f"os.makedirs('/content/runs/{args.name}', exist_ok=True)\n"
                        f"tarfile.open('/content/table_bundle.tar').extractall('/content/table')\n"
                        f"print('UNPACKED', flush=True)\n"
                    )
                    try:
                        POS_OPS.exec_with_retry(session, uf, remote_timeout=180, local_timeout=210.0, retries=3, sentinel="UNPACKED", restart_on_fail=True, config=cfg)
                    finally:
                        if uf.exists():
                            uf.unlink()

                    if resumed_from_local:
                        for fname in ("last.pt", "train_state.pt", "log.jsonl", "best.pt", "best_overall.pt"):
                            lp = run_local / fname
                            if lp.exists():
                                POS_OPS.upload_chunked(session, lp, f"/content/runs/{args.name}/{fname}", config=cfg)

                    for idx, target_step in enumerate(chunk_targets):
                        resume_flags = ["--resume", f"/content/runs/{args.name}"] if (idx > 0 or resumed_from_local) else []
                        cmd_list = [
                            "python3", "-I", "/content/work/pipeline/results/glacier_neg/scripts/stage2_neg_train.py",
                            "--name", args.name, "--table", "/content/table", "--labels", "/content/stage2_labels.parquet",
                            "--out-root", "/content/runs", "--init", "/content/init_teacher.pt", "--teacher-ckpt", "/content/init_teacher.pt",
                            "--steps", str(args.steps), "--stop-step", str(target_step), "--batch", str(args.batch),
                            "--frag-enc-lr", str(args.frag_enc_lr), "--frag-dec-lr", str(args.frag_dec_lr),
                            "--inten-enc-lr", str(args.inten_enc_lr), "--inten-dec-lr", str(args.inten_dec_lr),
                            "--gate-lr", str(args.gate_lr), "--frag-weight", str(args.frag_weight),
                            "--distill-weight", str(args.distill_weight), "--weight-decay", str(args.weight_decay),
                            "--warmup", str(args.warmup), "--timstof-share", str(args.timstof_share),
                            "--cho-weight", str(args.cho_weight), "--large-weight", str(args.large_weight),
                            "--np-weight", str(args.np_weight), "--workers", str(args.workers),
                            "--eval-every", str(args.eval_every), "--device", "cuda", "--seed", str(args.seed), *resume_flags,
                        ]
                        POS_OPS.run_remote_bg(session, f"e3_s2_{target_step}", cmd_list, poll_sec=45, max_seconds=10800.0, max_idle_seconds=600.0, config=cfg)
                        for fname in ("best.pt", "best_overall.pt", "last.pt", "train_state.pt", "log.jsonl", "config.json"):
                            POS_OPS.download_chunked(session, f"/content/runs/{args.name}/{fname}", run_local / fname, config=cfg)
                        C.log(f"Synced Stage 2 {args.name} through step {target_step}.")
                    return
                except Exception as e:
                    C.log(f"Stage 2 {args.name} VM attempt {vm_attempt} failed: {e}")
                    if vm_attempt > args.max_vm_retries:
                        raise
                    should_retry = True
                finally:
                    if started:
                        POS_OPS.run_colab("stop", "-s", session, timeout=180.0, check=False, config=cfg)
                if should_retry:
                    time.sleep(20)
        finally:
            cu_after = check_usage_cu(cfg)
            record_cu(f"stage2_{args.name}", cu_before, cu_after, time.time() - t0)
            for p in (code_tar, table_tar):
                if p.exists():
                    p.unlink()


def cmd_gate_eval(args) -> None:
    """Run candidate Negative Gate evaluation on ONE 1x L4 VM (TF32 off, --gpu-procs 2)."""
    session, cfg = e3_session_config(f"eval_{args.name}")
    C.COLAB_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(args.ckpt).resolve()

    with lock(out_dir):
        code_tar = build_neg_code_tarball(C.COLAB_DIR / f"code_{session}.tar.gz")
        gate_files = ["molecules.parquet", "spectra_neg.parquet", "rivals_index.parquet", "rivals_shortlist.parquet", "sim_manifest.parquet", "parity_sample.parquet"]
        gate_tar = POS_OPS.build_data_tarball(C.GATE_DIR, gate_files, C.COLAB_DIR / f"gate_{session}.tar")

        t0 = time.time()
        cu_before = check_usage_cu(cfg)
        started = False
        try:
            POS_OPS.allocate_session(session, args.gpu, fallback_gpu=args.fallback_gpu, config=cfg)
            started = True
            POS_OPS.upload_chunked(session, code_tar, "/content/code.tar.gz", config=cfg)
            POS_OPS.ensure_remote_env(session, cfg)
            POS_OPS.upload_chunked(session, ckpt_path, "/content/candidate.pt", config=cfg)
            POS_OPS.upload_chunked(session, gate_tar, "/content/gate_bundle.tar", config=cfg)

            pre_py = (
                "import os, tarfile\n"
                "os.makedirs('/content/gate', exist_ok=True)\n"
                "tarfile.open('/content/gate_bundle.tar').extractall('/content/gate')\n"
                "os.makedirs('/content/out_eval', exist_ok=True)\n"
            )
            cmd_eval = [
                "python3", "-I", "/content/work/pipeline/results/glacier_neg/scripts/simulate_neg_gpu.py",
                "simulate", "--ckpt", "/content/candidate.pt", "--mode", "candidate",
                "--gate", "/content/gate", "--out", "/content/out_eval",
                "--device", "cuda", "--batch", str(args.sim_batch), "--workers", str(args.workers),
                "--score-workers", str(args.score_workers), "--gpu-procs", str(args.gpu_procs),
            ]
            POS_OPS.run_remote_bg(session, f"e3_ev_{args.name}", cmd_eval, pre_python=pre_py, poll_sec=45, max_seconds=10800.0, max_idle_seconds=600.0, config=cfg)
            for fname in ("scores_spectra.parquet", "scores_molecules.parquet", "parity_gpu.parquet", "answer_sims.parquet", "sim_record.json"):
                POS_OPS.download_chunked(session, f"/content/out_eval/{fname}", out_dir / fname, config=cfg)
        finally:
            if started:
                POS_OPS.run_colab("stop", "-s", session, timeout=180.0, check=False, config=cfg)
            cu_after = check_usage_cu(cfg)
            record_cu(f"eval_{args.name}", cu_before, cu_after, time.time() - t0)
            for p in (code_tar, gate_tar):
                if p.exists():
                    p.unlink()


def cmd_downstream_sim(args) -> None:
    """Run downstream shortlisted negative candidate simulations on ONE 1x L4 VM (TF32 off, --gpu-procs 2)."""
    session, cfg = e3_session_config(f"dsim_{args.name}")
    C.COLAB_DIR.mkdir(parents=True, exist_ok=True)
    out_p = Path(args.out).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    ckpt_p = Path(args.ckpt).resolve()
    man_p = Path(args.manifest).resolve()

    code_tar = build_neg_code_tarball(C.COLAB_DIR / f"code_{session}.tar.gz")
    t0 = time.time()
    cu_before = check_usage_cu(cfg)
    started = False
    try:
        POS_OPS.allocate_session(session, args.gpu, fallback_gpu=args.fallback_gpu, config=cfg)
        started = True
        POS_OPS.upload_chunked(session, code_tar, "/content/code.tar.gz", config=cfg)
        POS_OPS.ensure_remote_env(session, cfg)
        POS_OPS.upload_chunked(session, ckpt_p, "/content/candidate.pt", config=cfg)
        POS_OPS.upload_chunked(session, man_p, "/content/manifest.parquet", config=cfg)

        cmd_sim = [
            "python3", "-I", "/content/work/pipeline/results/glacier_neg/scripts/downstream_neg_sim.py",
            "--ckpt", "/content/candidate.pt", "--manifest", "/content/manifest.parquet",
            "--out", "/content/downstream_sims.parquet",
            "--device", "cuda", "--batch", str(args.sim_batch), "--workers", str(args.workers),
            "--gpu-procs", str(args.gpu_procs),
        ]
        POS_OPS.run_remote_bg(session, f"e3_dsim_{args.name}", cmd_sim, poll_sec=30, max_seconds=3600.0, max_idle_seconds=600.0, config=cfg)
        POS_OPS.download_chunked(session, "/content/downstream_sims.parquet", out_p, config=cfg)
        POS_OPS.download_chunked(session, "/content/downstream_sims.record.json", out_p.with_suffix(".record.json"), config=cfg)
    finally:
        if started:
            POS_OPS.run_colab("stop", "-s", session, timeout=180.0, check=False, config=cfg)
        cu_after = check_usage_cu(cfg)
        record_cu(f"dsim_{args.name}", cu_before, cu_after, time.time() - t0)
        if code_tar.exists():
            code_tar.unlink()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    s0 = sub.add_parser("stage0")
    s0.add_argument("--gpu", default="L4")
    s0.add_argument("--fallback-gpu", default="A100,T4")
    s0.add_argument("--sim-batch", type=int, default=64)
    s0.add_argument("--workers", type=int, default=4)
    s0.add_argument("--score-workers", type=int, default=8)
    s0.add_argument("--gpu-procs", type=int, default=2)

    s1 = sub.add_parser("stage1-train")
    s1.add_argument("--name", default="s1_neg")
    s1.add_argument("--gpu", default="L4")
    s1.add_argument("--fallback-gpu", default="A100,T4")
    s1.add_argument("--losses", nargs="*", default=list(C.NEG_LOSSES))
    s1.add_argument("--steps", type=int, default=25000)
    s1.add_argument("--batch", type=int, default=32)
    s1.add_argument("--lr", type=float, default=1.5e-4)
    s1.add_argument("--encoder-lr", type=float, default=5e-5)
    s1.add_argument("--gate-lr", type=float, default=5e-2)
    s1.add_argument("--weight-decay", type=float, default=1e-4)
    s1.add_argument("--warmup", type=int, default=500)
    s1.add_argument("--timstof-share", type=float, default=0.35)
    s1.add_argument("--cho-weight", type=float, default=5.0)
    s1.add_argument("--large-weight", type=float, default=2.0)
    s1.add_argument("--np-weight", type=float, default=1.5)
    s1.add_argument("--eval-every", type=int, default=1000)
    s1.add_argument("--sync-every", type=int, default=5000)
    s1.add_argument("--max-vm-retries", type=int, default=2)
    s1.add_argument("--workers", type=int, default=4)
    s1.add_argument("--seed", type=int, default=0)
    s1.add_argument("--resume-local", action="store_true")

    s2 = sub.add_parser("stage2-train")
    s2.add_argument("--name", default="s2_neg")
    s2.add_argument("--init", required=True)
    s2.add_argument("--labels", default=str(C.STAGE2_DIR / "labels" / "labels.parquet"))
    s2.add_argument("--gpu", default="L4")
    s2.add_argument("--fallback-gpu", default="A100,T4")
    s2.add_argument("--steps", type=int, default=25000)
    s2.add_argument("--batch", type=int, default=32)
    s2.add_argument("--frag-enc-lr", type=float, default=2e-5)
    s2.add_argument("--frag-dec-lr", type=float, default=5e-5)
    s2.add_argument("--inten-enc-lr", type=float, default=1.5e-5)
    s2.add_argument("--inten-dec-lr", type=float, default=3e-5)
    s2.add_argument("--gate-lr", type=float, default=2e-3)
    s2.add_argument("--frag-weight", type=float, default=0.15)
    s2.add_argument("--distill-weight", type=float, default=0.10)
    s2.add_argument("--weight-decay", type=float, default=1e-4)
    s2.add_argument("--warmup", type=int, default=500)
    s2.add_argument("--timstof-share", type=float, default=0.35)
    s2.add_argument("--cho-weight", type=float, default=5.0)
    s2.add_argument("--large-weight", type=float, default=2.0)
    s2.add_argument("--np-weight", type=float, default=1.5)
    s2.add_argument("--eval-every", type=int, default=1000)
    s2.add_argument("--sync-every", type=int, default=5000)
    s2.add_argument("--max-vm-retries", type=int, default=2)
    s2.add_argument("--workers", type=int, default=4)
    s2.add_argument("--seed", type=int, default=0)
    s2.add_argument("--resume-local", action="store_true")

    ev = sub.add_parser("gate-eval")
    ev.add_argument("--name", required=True)
    ev.add_argument("--ckpt", required=True)
    ev.add_argument("--out", required=True)
    ev.add_argument("--gpu", default="L4")
    ev.add_argument("--fallback-gpu", default="A100,T4")
    ev.add_argument("--sim-batch", type=int, default=64)
    ev.add_argument("--workers", type=int, default=4)
    ev.add_argument("--score-workers", type=int, default=8)
    ev.add_argument("--gpu-procs", type=int, default=2)

    ds = sub.add_parser("downstream-sim")
    ds.add_argument("--name", required=True)
    ds.add_argument("--ckpt", required=True)
    ds.add_argument("--manifest", required=True)
    ds.add_argument("--out", required=True)
    ds.add_argument("--gpu", default="L4")
    ds.add_argument("--fallback-gpu", default="A100,T4")
    ds.add_argument("--sim-batch", type=int, default=64)
    ds.add_argument("--workers", type=int, default=4)
    ds.add_argument("--gpu-procs", type=int, default=2)

    args = ap.parse_args()
    {
        "stage0": cmd_stage0,
        "stage1-train": cmd_stage1_train,
        "stage2-train": cmd_stage2_train,
        "gate-eval": cmd_gate_eval,
        "downstream-sim": cmd_downstream_sim,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
