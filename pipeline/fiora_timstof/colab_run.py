"""Autonomous Colab GPU runner for FIORA-timsTOF v2 (Phase 0 Kill-Gate -> Full 30-Epoch Train & Score).

Uses `pipeline/colab_client.py` (parallel chunked SHA-256 upload/download, detached job polling
with stall watchdog, isolated `--config`, and guaranteed `colab stop` in `finally`).

Supports both fresh launch and `--attach-phase0` (attaching cleanly to an already-running
session's Phase 0 job with guaranteed stop-on-exit cleanup).

Strict locks:
  - Session name: `-s w18b-c2a-fiora-v2`
  - GPU budget: `<= 22 CU` total (`Phase 0 <= 4.5 CU` on L4 / `<= 4 CU` on A100; hard kill-gate
    stops VM immediately if `ep06` Enveda MRR < 0.39!)
  - ZERO CASMI / `sealed_1_3` files uploaded or read.
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.colab_client import (  # noqa: E402
    ColabSession,
    append_cu_ledger,
    build_sessions_cmd,
    build_stop_cmd,
    build_usage_cmd,
    download_file_chunked,
    exec_python,
    launch_detached_job,
    parse_colab_usage,
    poll_remote_job,
    session_config_path,
    upload_file_chunked,
    _run_cmd,
    _utc_now,
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _make_tar(src_dir: Path, tar_path: Path) -> Path:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w") as tf:
        for p in sorted(src_dir.iterdir()):
            if p.is_file():
                tf.add(p, arcname=p.name)
    _log(f"Tarred {src_dir.name} -> {tar_path.name} ({tar_path.stat().st_size / 1e6:.1f} MB)")
    return tar_path


def _check_phase0_gate(report: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Evaluate Phase-0 Kill-Gate on `ep06` Enveda + TIMS Bench + Public NP diagnostics."""
    by_ds = report["diagnostics_native_inst"]["by_dataset"]
    env = by_ds["enveda_natural_products"]
    tims = by_ds["timsbench_plant_standards"]
    pub = by_ds["public_natural_products"]

    env_hyb = float(env["fiora_hybrid"]["mrr25"])
    env_ent = float(env["fiora_entropy"]["mrr25"])
    env_best = max(env_hyb, env_ent)
    env_blend_all_hyb = float(env["all_cand_blend_hybrid"]["blend_75g_25f_gain"])
    env_blend_all_ent = float(env["all_cand_blend_entropy"]["blend_75g_25f_gain"])
    env_blend_sf = float(env["same_formula"]["blend_gain_over_glacier_sf_mrr"])
    env_best_blend = max(env_blend_all_hyb, env_blend_all_ent, env_blend_sf)

    # Hard kill-gate:
    # - STOP immediately if Enveda MRR < 0.39 at ep06 (saves ~11-16 CU).
    # - Require meaningful positive 75/25 blend gain (>= +0.008) unless standalone >= 0.44.
    go = (env_best >= 0.39) and (env_best_blend >= 0.008 or env_best >= 0.44)
    summary = {
        "go": go,
        "enveda_hybrid_mrr25": env_hyb,
        "enveda_entropy_mrr25": env_ent,
        "enveda_best_mrr25": env_best,
        "enveda_glacier_mrr25": float(env["glacier_v2_bf"]["mrr25"]),
        "enveda_blend75_25_all_hyb_gain": env_blend_all_hyb,
        "enveda_blend75_25_all_ent_gain": env_blend_all_ent,
        "enveda_blend75_25_sf_gain": env_blend_sf,
        "timsbench_hybrid_mrr25": float(tims["fiora_hybrid"]["mrr25"]),
        "timsbench_glacier_mrr25": float(tims["glacier_v2_bf"]["mrr25"]),
        "public_np_hybrid_mrr25": float(pub["fiora_hybrid"]["mrr25"]),
        "public_np_glacier_mrr25": float(pub["glacier_v2_bf"]["mrr25"]),
        "p3_blind_max_abs": float(report.get("p3_blind_max_abs", -1.0)),
        "p3_stereo_max_abs_diff": float(report.get("p3_stereo_max_abs_diff", -1.0)),
    }
    return go, summary


def _poll_phase0_with_ckpt_progress(
    session: str,
    cfg: Path,
    *,
    remote_root: str,
    timeout_seconds: int = 7200,
    poll_interval_seconds: int = 45,
) -> dict[str, Any]:
    """Wait for `/content/fiora_v2/jobs/phase0.rc` while reporting epoch progress from `fiora_timstof_last.record.json`."""
    rc_p = f"{remote_root}/jobs/phase0.rc"
    pid_p = f"{remote_root}/jobs/phase0.pid"
    log_p = f"{remote_root}/jobs/phase0.log"
    rec_p = f"{remote_root}/ckpt/fiora_timstof_last.record.json"
    probe_py = f"""
import json, os, subprocess
rc_p, pid_p, log_p, rec_p = {rc_p!r}, {pid_p!r}, {log_p!r}, {rec_p!r}
status = "RUNNING"
if os.path.isfile(rc_p):
    raw = open(rc_p).read().strip()
    if raw:
        status = "DONE:" + raw
alive = False
if os.path.isfile(pid_p):
    try:
        os.kill(int(open(pid_p).read().strip()), 0)
        alive = True
    except Exception:
        alive = False
ep = 0
val_m = {{}}
if os.path.isfile(rec_p):
    try:
        r = json.load(open(rec_p))
        ep = int(r.get("epoch", 0))
        val_m = r.get("val_metrics", {{}})
    except Exception:
        pass
smi = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
tail = open(log_p, errors="replace").read().splitlines()[-3:] if os.path.isfile(log_p) else []
print("PROBE:" + json.dumps({{"status": status, "alive": alive, "epoch": ep, "val": val_m, "smi": smi, "tail": tail}}), flush=True)
"""
    t0 = time.monotonic()
    last_ep = -1
    idle_since = t0
    while True:
        st = exec_python(session, probe_py, cfg, remote_timeout=35, local_timeout=50, retries=2, check=False, log=_log)
        info = None
        for ln in (st.stdout or "").splitlines():
            if ln.startswith("PROBE:"):
                info = json.loads(ln[len("PROBE:") :])
        now = time.monotonic()
        if info is not None:
            ep = int(info["epoch"])
            if ep > last_ep:
                last_ep = ep
                idle_since = now
                vm = info["val"]
                if ep > 0:
                    _log(
                        f"  [phase0] epoch={ep} val_loss={vm.get('loss', 0):.4f} "
                        f"val_cos={vm.get('cos_sqrt_frag', 0):.4f} val_ent={vm.get('ent_frag', 0):.4f} | gpu=({info['smi']})"
                    )
            else:
                _log(
                    f"  [phase0] elapsed={int(now - t0)}s ep={ep} alive={info['alive']} gpu=({info['smi']})"
                )
            if info["alive"] and "%" in info["smi"] and not info["smi"].startswith("0 %"):
                idle_since = now
            status = str(info["status"])
            if status.startswith("DONE:"):
                rc = int(status.split(":", 1)[1])
                if rc != 0:
                    raise RuntimeError(f"Phase 0 job exited with rc={rc}; tail={info['tail']}")
                return {"rc": rc, "elapsed_s": round(now - t0, 1), "epoch": ep}
            if (not info["alive"]) and status == "RUNNING":
                raise RuntimeError(f"Phase 0 process died without writing rc! tail={info['tail']}")
        if now - t0 > timeout_seconds:
            raise RuntimeError(f"Phase 0 exceeded timeout {timeout_seconds}s")
        if now - idle_since > 900:
            raise RuntimeError("Phase 0 stalled >900s with zero GPU activity")
        time.sleep(poll_interval_seconds)


def _run_post_phase0_and_full(
    session: str,
    cfg: Path,
    *,
    is_a100: bool,
    args: argparse.Namespace,
    out_local: Path,
    remote_root: str,
) -> None:
    # Download Phase 0 artifacts immediately
    p0_local = out_local / "phase0"
    p0_local.mkdir(parents=True, exist_ok=True)
    for rpath, lpath in [
        (f"{remote_root}/eval/phase0/eval_phase0_report.json", p0_local / "eval_phase0_report.json"),
        (f"{remote_root}/eval/phase0/dev04_scores_phase0.parquet", p0_local / "dev04_scores_phase0.parquet"),
        (f"{remote_root}/ckpt/fiora_timstof_ep{args.phase0_epochs:02d}.record.json", p0_local / f"fiora_timstof_ep{args.phase0_epochs:02d}.record.json"),
        (f"{remote_root}/ckpt/train_summary.json", p0_local / "train_summary_phase0.json"),
    ]:
        download_file_chunked(session, rpath, lpath, cfg, log=_log)

    p0_report = json.loads((p0_local / "eval_phase0_report.json").read_text())
    go, gate_sum = _check_phase0_gate(p0_report)
    (p0_local / "phase0_gate_decision.json").write_text(json.dumps(gate_sum, indent=2, sort_keys=True) + "\n")
    _log("PHASE 0 GATE SUMMARY:\n" + json.dumps(gate_sum, indent=2, sort_keys=True))

    if (not go) or args.phase0_only:
        _log(f"Stopping after Phase 0 (go={go}, phase0_only={args.phase0_only}) — downloading ep{args.phase0_epochs:02d} ckpt and releasing VM!")
        download_file_chunked(
            session,
            f"{remote_root}/ckpt/fiora_timstof_ep{args.phase0_epochs:02d}.pt",
            p0_local / f"fiora_timstof_ep{args.phase0_epochs:02d}.pt",
            cfg,
            log=_log,
        )
        return

    # PHASE 0 PASSED -> Continue to full 30 epochs on the SAME warm GPU VM!
    # Split remaining 24 epochs into two clean 12-epoch stages (7..18, 19..30) so each stage
    # stays comfortably below wall-clock timeout and syncs intermediate checkpoints safely!
    eff_bs = args.batch_size if is_a100 else min(args.batch_size, 256)
    eff_lr = args.lr if is_a100 else min(args.lr, 6e-4)
    # On L4, cap each resumed epoch at 480k freshly sampled spectra (~9.5 min/epoch = 0.43 CU/epoch)
    # so 24 resumed epochs = ~3.8 hrs (~10.3 CU on L4; total run ~14.5 CU << 22 CU budget!).
    max_ep_flag = "" if is_a100 else "--max-epoch-samples 480000 "

    full_local = out_local / "full"
    full_local.mkdir(parents=True, exist_ok=True)
    rem_total = args.total_epochs - args.phase0_epochs
    stages = [rem_total] if (is_a100 or rem_total <= 12) else [rem_total // 2, rem_total - rem_total // 2]

    for s_idx, stage_eps in enumerate(stages, start=1):
        _log(f"PHASE 0 PASSED! Launching resumed training stage {s_idx}/{len(stages)} ({stage_eps} epochs, bs={eff_bs}, lr={eff_lr})...")
        stage_cmd = (
            "{ "
            f"cd {remote_root} && "
            f"python3 -u pipeline/fiora_timstof/train.py "
            f"--pack {remote_root}/pack "
            f"--out {remote_root}/ckpt "
            f"--resume {remote_root}/ckpt/fiora_timstof_resume.pt "
            f"--epochs {stage_eps} "
            f"--total-schedule-epochs {args.total_epochs} "
            f"--batch-size {eff_bs} "
            f"--lr {eff_lr} "
            f"--e180-frac {args.e180_frac} "
            f"{max_ep_flag}"
            f"--final-np-boost-epochs 6 "
            f"--save-every 6 "
            f"--n-proc 8 "
            f"&& python3 -u pipeline/model_health.py {remote_root}/ckpt/fiora_timstof_best.record.json "
            f"&& python3 -u pipeline/model_health.py {remote_root}/ckpt/fiora_timstof_last.record.json; "
            "}"
        )
        jp = f"{remote_root}/jobs/train_stage{s_idx}"
        launch_detached_job(session, stage_cmd, cfg, job_prefix=jp, log=_log)
        tr_poll = poll_remote_job(
            session,
            cfg,
            job_prefix=jp,
            timeout_seconds=(4500 if is_a100 else 10800),
            stall_timeout_seconds=900,
            poll_interval_seconds=45,
            allow_long_timeout=True,
            max_cu_budget=args.max_cu_budget,
            sync_checkpoints_during_poll=True,
            checkpoint_sync_interval_seconds=1200,
            checkpoint_sync_paths=[
                (f"{remote_root}/ckpt/fiora_timstof_best.pt", full_local / "fiora_timstof_best.pt"),
                (f"{remote_root}/ckpt/fiora_timstof_best.record.json", full_local / "fiora_timstof_best.record.json"),
                (f"{remote_root}/ckpt/train_summary.json", full_local / "train_summary.json"),
            ],
            log=_log,
        )
        _log(f"Training stage {s_idx}/{len(stages)} finished in {tr_poll['elapsed_s']:.1f}s!")

    # Score FULL dev04_cube (all 3,370 mols, up_to_3, up_to_16, P3 blind/stereo, S_sel P1 nulls)
    score_cmd = (
        "{ "
        f"cd {remote_root} && "
        f"python3 -u pipeline/fiora_timstof/eval_gpu.py score "
        f"--ckpt {remote_root}/ckpt/fiora_timstof_best.pt "
        f"--bundle {remote_root}/dev04_bundle "
        f"--out {remote_root}/eval/full_best "
        f"--mode full --device cuda --batch-size {eff_bs} --n-proc 8 "
        f"&& B_EP=$(python3 -c \"import json; print(json.load(open('{remote_root}/ckpt/fiora_timstof_best.record.json'))['epoch'])\") "
        f"&& L_EP=$(python3 -c \"import json; print(json.load(open('{remote_root}/ckpt/fiora_timstof_last.record.json'))['epoch'])\") "
        f"&& echo \"BEST_EPOCH=$B_EP LAST_EPOCH=$L_EP\" "
        f"&& if [ \"$B_EP\" != \"$L_EP\" ]; then "
        f"python3 -u pipeline/fiora_timstof/eval_gpu.py score "
        f"--ckpt {remote_root}/ckpt/fiora_timstof_last.pt "
        f"--bundle {remote_root}/dev04_bundle "
        f"--out {remote_root}/eval/full_last "
        f"--mode full --device cuda --batch-size {eff_bs} --n-proc 8; "
        f"fi; "
        "}"
    )
    _log("Launching full dev04_cube GPU scoring (up_to_3, up_to_16, P3 controls, S_sel P1 nulls)...")
    launch_detached_job(session, score_cmd, cfg, job_prefix=f"{remote_root}/jobs/score_full", log=_log)
    sc_poll = poll_remote_job(
        session,
        cfg,
        job_prefix=f"{remote_root}/jobs/score_full",
        timeout_seconds=(1800 if is_a100 else 3600),
        stall_timeout_seconds=900,
        poll_interval_seconds=30,
        allow_long_timeout=True,
        max_cu_budget=8.0,
        log=_log,
    )
    _log(f"Full dev04 GPU scoring finished in {sc_poll['elapsed_s']:.1f}s!")

    # Download all checkpoints, records, and full dev04 + P1 scores with SHA-256 verification
    for rpath, lpath in [
        (f"{remote_root}/ckpt/fiora_timstof_best.pt", full_local / "fiora_timstof_best.pt"),
        (f"{remote_root}/ckpt/fiora_timstof_best.record.json", full_local / "fiora_timstof_best.record.json"),
        (f"{remote_root}/ckpt/fiora_timstof_last.pt", full_local / "fiora_timstof_last.pt"),
        (f"{remote_root}/ckpt/fiora_timstof_last.record.json", full_local / "fiora_timstof_last.record.json"),
        (f"{remote_root}/ckpt/train_summary.json", full_local / "train_summary.json"),
        (f"{remote_root}/eval/full_best/dev04_scores_full.parquet", full_local / "dev04_scores_full_best.parquet"),
        (f"{remote_root}/eval/full_best/s_sel_p1_null_scores.parquet", full_local / "s_sel_p1_null_scores_best.parquet"),
        (f"{remote_root}/eval/full_best/eval_full_report.json", full_local / "eval_full_report_best.json"),
    ]:
        download_file_chunked(session, rpath, lpath, cfg, log=_log)

    chk_last = exec_python(
        session,
        f"import os; print('HAS_LAST:' + ('1' if os.path.isfile({remote_root + '/eval/full_last/eval_full_report.json'!r}) else '0'))",
        cfg,
        remote_timeout=30,
        local_timeout=45,
        log=_log,
    )
    if "HAS_LAST:1" in chk_last.stdout:
        for rpath, lpath in [
            (f"{remote_root}/eval/full_last/dev04_scores_full.parquet", full_local / "dev04_scores_full_last.parquet"),
            (f"{remote_root}/eval/full_last/s_sel_p1_null_scores.parquet", full_local / "s_sel_p1_null_scores_last.parquet"),
            (f"{remote_root}/eval/full_last/eval_full_report.json", full_local / "eval_full_report_last.json"),
        ]:
            download_file_chunked(session, rpath, lpath, cfg, log=_log)
    _log("ALL DOWNLOADS COMPLETE!")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Colab GPU Phase 0 + Full runner for FIORA-timsTOF v2.")
    ap.add_argument("--work-dir", type=Path, default=ROOT / "build" / "w18b_c2a_fiora_ik14_v2")
    ap.add_argument("--session", type=str, default="w18b-c2a-fiora-v2")
    ap.add_argument("--phase0-epochs", type=int, default=6)
    ap.add_argument("--total-epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--e180-frac", type=float, default=0.22)
    ap.add_argument("--max-cu-budget", type=float, default=22.0)
    ap.add_argument("--gpus", type=str, default="A100,L4")
    ap.add_argument("--phase0-only", action="store_true")
    ap.add_argument("--attach-phase0", action="store_true", help="Attach to already-running Phase 0 job on existing session.")
    args = ap.parse_args(argv)

    work = Path(args.work_dir)
    pack_dir = work / "pack"
    bundle_dir = work / "dev04_bundle"
    code_tar = work / "fiora_code.tar.gz"
    out_local = work / "colab_out"
    out_local.mkdir(parents=True, exist_ok=True)
    remote_root = "/content/fiora_v2"

    if args.attach_phase0:
        cfg = session_config_path(args.session, out_local / "colab_meta")
        assert cfg.is_file(), f"Missing existing session config {cfg}"
        u_before = parse_colab_usage(_run_cmd(build_usage_cmd(cfg), timeout=60, check=False).stdout)
        _log(f"Attaching to running session -s {args.session} (balance={u_before.get('balance_cu')} CU)...")
        t_start = time.monotonic()
        status = "ok"
        try:
            gpu_out = exec_python(
                args.session,
                "import torch; print('GPU_NAME:' + (torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'))",
                cfg,
                remote_timeout=30,
                local_timeout=45,
                log=_log,
            ).stdout
            is_a100 = ("A100" in gpu_out) or ("H100" in gpu_out)
            _log(f"Attached live GPU: {gpu_out.strip()} (is_a100={is_a100})")
            p0_res = _poll_phase0_with_ckpt_progress(
                args.session,
                cfg,
                remote_root=remote_root,
                timeout_seconds=7200,
                poll_interval_seconds=45,
            )
            _log(f"Phase 0 finished: {p0_res}")
            _run_post_phase0_and_full(
                args.session, cfg, is_a100=is_a100, args=args, out_local=out_local, remote_root=remote_root
            )
        except BaseException:
            status = "error"
            raise
        finally:
            _log(f"Stopping Colab session -s {args.session} ...")
            _run_cmd(build_stop_cmd(args.session, cfg), timeout=180, check=False)
            u_after = parse_colab_usage(_run_cmd(build_usage_cmd(cfg), timeout=60, check=False).stdout)
            _run_cmd(build_sessions_cmd(cfg), timeout=60, check=False)
            spent = None
            if u_before.get("balance_cu") is not None and u_after.get("balance_cu") is not None:
                spent = round(float(u_before["balance_cu"]) - float(u_after["balance_cu"]), 3)
            append_cu_ledger(
                out_local / "cu_ledger.jsonl",
                {
                    "timestamp_utc": _utc_now(),
                    "session": args.session,
                    "mode": "attach_phase0",
                    "status": status,
                    "elapsed_s": round(time.monotonic() - t_start, 1),
                    "balance_before_cu": u_before.get("balance_cu"),
                    "balance_after_cu": u_after.get("balance_cu"),
                    "spent_cu": spent,
                },
            )
            _log(f"Session stopped. Colab balance after={u_after.get('balance_cu')} CU (attach-phase spent={spent} CU)")
        return 0

    assert (pack_dir / "molecules.parquet").is_file(), f"Missing {pack_dir / 'molecules.parquet'}"
    assert (pack_dir / "spectra.npz").is_file(), f"Missing {pack_dir / 'spectra.npz'}"
    assert (bundle_dir / "candidates.parquet").is_file(), f"Missing {bundle_dir / 'candidates.parquet'}"
    assert code_tar.is_file(), f"Missing {code_tar}"

    bundle_tar = _make_tar(bundle_dir, work / "dev04_bundle.tar")
    gpu_list = tuple(g.strip() for g in args.gpus.split(",") if g.strip())

    with ColabSession(
        args.session,
        out_local / "colab_meta",
        gpus=gpu_list,
        alloc_timeout=300,
        max_cu_budget=args.max_cu_budget,
        ledger_path=out_local / "cu_ledger.jsonl",
        ledger_extra={"experiment": "w18b_c2a_fiora_ik14_v2"},
        log=_log,
    ) as sess:
        is_a100 = (sess.allocated_gpu or "").upper() in ("A100", "H100")
        eff_bs = args.batch_size if is_a100 else min(args.batch_size, 256)
        eff_lr = args.lr if is_a100 else min(args.lr, 6e-4)
        p0_timeout = 2100 if is_a100 else 7200
        _log(f"Allocated GPU={sess.allocated_gpu} on session -s {sess.session} (eff_bs={eff_bs}, eff_lr={eff_lr})")

        setup_py = f"""
import os, subprocess, sys, torch
for sub in ("pack", "dev04_bundle", "ckpt", "eval", "jobs"):
    os.makedirs({remote_root!r} + "/" + sub, exist_ok=True)
print("PY:", sys.version.split()[0], "TORCH:", torch.__version__, "CUDA:", torch.cuda.is_available(), "CPUS:", os.cpu_count(), flush=True)
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {{props.name}} ({{props.total_memory / 1e9:.1f}} GB), bf16={{torch.cuda.is_bf16_supported()}}", flush=True)
need = [pkg for pkg, imp in [("rdkit", "rdkit"), ("numba", "numba"), ("pyarrow", "pyarrow"), ("scipy", "scipy")] if __import__("importlib").util.find_spec(imp) is None]
if need:
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"pip install failed: {{r.stderr}}")
import rdkit, numba, pyarrow, scipy
print("DEPS_OK rdkit=", rdkit.__version__, "numba=", numba.__version__, flush=True)
"""
        r_setup = sess.exec_python(setup_py, remote_timeout=240, local_timeout=300)
        for ln in r_setup.stdout.splitlines():
            _log(f"[setup] {ln}")

        _log("Uploading code tarball, IK14-disjoint pack, and dev04_bundle...")
        sess.upload_file_chunked(code_tar, f"{remote_root}/fiora_code.tar.gz")
        sess.upload_file_chunked(pack_dir / "molecules.parquet", f"{remote_root}/pack/molecules.parquet")
        sess.upload_file_chunked(pack_dir / "spectra.npz", f"{remote_root}/pack/spectra.npz")
        sess.upload_file_chunked(bundle_tar, f"{remote_root}/dev04_bundle.tar")

        unpack_py = f"""
import tarfile, os
with tarfile.open({remote_root!r} + "/fiora_code.tar.gz", "r:gz") as tf:
    tf.extractall({remote_root!r})
with tarfile.open({remote_root!r} + "/dev04_bundle.tar", "r:") as tf:
    tf.extractall({remote_root!r} + "/dev04_bundle")
os.remove({remote_root!r} + "/dev04_bundle.tar")
print("UNPACK_OK", flush=True)
"""
        sess.exec_python(unpack_py, remote_timeout=90, local_timeout=120)

        p0_cmd = (
            "{ "
            f"cd {remote_root} && "
            f"python3 -u pipeline/fiora_timstof/train.py "
            f"--pack {remote_root}/pack "
            f"--out {remote_root}/ckpt "
            f"--epochs {args.phase0_epochs} "
            f"--total-schedule-epochs {args.total_epochs} "
            f"--batch-size {eff_bs} "
            f"--lr {eff_lr} "
            f"--e180-frac {args.e180_frac} "
            f"--final-np-boost-epochs 6 "
            f"--save-every {args.phase0_epochs} "
            f"--n-proc 8 "
            f"&& python3 -u pipeline/model_health.py {remote_root}/ckpt/fiora_timstof_ep{args.phase0_epochs:02d}.record.json "
            f"&& python3 -u pipeline/fiora_timstof/eval_gpu.py score "
            f"--ckpt {remote_root}/ckpt/fiora_timstof_ep{args.phase0_epochs:02d}.pt "
            f"--bundle {remote_root}/dev04_bundle "
            f"--out {remote_root}/eval/phase0 "
            f"--mode phase0 --device cuda --batch-size {eff_bs} --n-proc 8; "
            "}"
        )
        _log(f"Launching Phase 0 Kill-Gate ({args.phase0_epochs} epochs + model_health + phase0 eval)...")
        sess.launch_detached(p0_cmd, job_prefix=f"{remote_root}/jobs/phase0")
        p0_poll = sess.poll_remote_job(
            job_prefix=f"{remote_root}/jobs/phase0",
            timeout_seconds=p0_timeout,
            stall_timeout_seconds=900,
            poll_interval_seconds=30,
            allow_long_timeout=True,
            max_cu_budget=8.0,
        )
        _log(f"Phase 0 job finished in {p0_poll['elapsed_s']:.1f}s!")
        _run_post_phase0_and_full(
            sess.session, sess.config_path, is_a100=is_a100, args=args, out_local=out_local, remote_root=remote_root
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
