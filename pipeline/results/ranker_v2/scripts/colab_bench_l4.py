"""Single-L4 Google Colab orchestrator for the Ranker-v2 A/B speed & parity benchmark (`e2fast-*`).

Operational safety rules enforced:
  - AT MOST 1 Colab L4 VM (`--gpu L4 --fallback-gpu ""` — strictly L4, no fallback GPU, no Modal).
  - Session prefix `e2fast-*`, isolated `--config build/ranker_v2/colab/sessions_<session>.json`.
  - Downloads `ssl_model.ckpt` directly on the Colab VM (0 bytes local disk!).
  - Always prints `colab usage` and `colab sessions` BEFORE and AFTER.
  - Always calls `colab stop -s <session>` inside `finally:` and deletes temp code tarball immediately.
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"))

import colab_ops  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

RV2_BUILD = OUT / "ranker_v2"
COLAB_DIR = RV2_BUILD / "colab"
colab_ops.C.COLAB_DIR = COLAB_DIR


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sess_cfg(session: str) -> Path:
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in session)
    return COLAB_DIR / f"sessions_{safe}.json"


def build_bench_tarball(out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tar.gz.tmp")
    ranker_src = ROOT / "pipeline" / "results" / "ranker_v2" / "ranker"
    bench_script = ROOT / "pipeline" / "results" / "ranker_v2" / "scripts" / "bench_l4_remote.py"
    with tarfile.open(tmp, "w:gz") as tf:
        for src_root, arc_prefix in ((ranker_src, "ranker"), (ROOT / "clean", "clean")):
            for p in sorted(src_root.rglob("*")):
                if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo", ".tmp"):
                    continue
                tf.add(p, arcname=f"{arc_prefix}/{p.relative_to(src_root)}")
        tf.add(bench_script, arcname="scripts/bench_l4_remote.py")
    tmp.replace(out_path)
    return out_path


def parse_cu_balance(stdout: str) -> float | None:
    for line in stdout.splitlines():
        if "Current balance:" in line:
            try:
                return float(line.split("Current balance:")[1].strip().split()[0])
            except Exception:
                return None
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--timed-steps", type=int, default=50)
    ap.add_argument("--warmup-steps", type=int, default=10)
    ap.add_argument("--session-prefix", default="e2fast")
    ap.add_argument("--out", default=str(RV2_BUILD / "bench_l4_results.json"))
    args = ap.parse_args()

    session = f"{args.session_prefix}-{int(time.time()) % 100000}"
    cfg = sess_cfg(session)
    code_tar = build_bench_tarball(COLAB_DIR / f"bench_code_{session}.tar.gz")
    log(f"Built code tarball: {code_tar} ({code_tar.stat().st_size / 1e3:.1f} KB)")

    started = False
    t_vm_start = None
    t_vm_end = None
    cu_before = None
    cu_after = None
    try:
        log("=== Colab usage & sessions BEFORE starting ===")
        u0 = colab_ops.run_colab("usage", timeout=60.0, config=cfg)
        cu_before = parse_cu_balance(u0.stdout)
        colab_ops.run_colab("sessions", timeout=60.0, config=cfg)

        # Strictly 1x L4, NO fallback GPU!
        gpu_got = colab_ops.allocate_session(session, "L4", high_mem=False, fallback_gpu="", retries=2, config=cfg)
        started = True
        t_vm_start = time.monotonic()
        log(f"Allocated strictly {gpu_got} on session {session} (cfg={cfg})")

        colab_ops.upload_chunked(session, code_tar, "/content/code.tar.gz", chunk_mb=20, config=cfg)
        code_tar.unlink(missing_ok=True)

        # Unpack code (no need to install rdkit/numba for the GPU model benchmark — pyarrow/torch are preinstalled on Colab!)
        setup_py = (
            "import os, tarfile, torch\n"
            "os.makedirs('/content/work', exist_ok=True)\n"
            "with tarfile.open('/content/code.tar.gz', 'r:gz') as tf:\n"
            "    tf.extractall('/content/work')\n"
            "print('SETUP_OK', torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), flush=True)\n"
        )
        sf = COLAB_DIR / f"_setup_{session}.py"
        sf.write_text(setup_py)
        try:
            colab_ops.exec_with_retry(session, sf, remote_timeout=90, local_timeout=120.0, retries=3, sentinel="SETUP_OK", config=cfg)
        finally:
            sf.unlink(missing_ok=True)

        cmd = [
            "python3", "-I", "/content/work/scripts/bench_l4_remote.py",
            "--out", "/content/bench_l4_results.json",
            "--ckpt", "/content/ssl_model.ckpt",
            "--timed-steps", str(args.timed_steps),
            "--warmup-steps", str(args.warmup_steps),
        ]
        colab_ops.run_remote_bg(
            session,
            "bench_l4",
            cmd,
            poll_sec=20,
            max_seconds=1800.0,
            max_idle_seconds=600.0,
            config=cfg,
        )

        out_path = Path(args.out)
        colab_ops.download_chunked(session, "/content/bench_l4_results.json", out_path, chunk_mb=20, config=cfg)
        log(f"Downloaded benchmark report -> {out_path} ({out_path.stat().st_size:,} bytes)")
    finally:
        code_tar.unlink(missing_ok=True)
        if started:
            colab_ops.run_colab("stop", "-s", session, timeout=120.0, check=False, config=cfg)
            t_vm_end = time.monotonic()
        log("=== Colab usage & sessions AFTER stopping ===")
        u1 = colab_ops.run_colab("usage", timeout=60.0, check=False, config=cfg)
        cu_after = parse_cu_balance(u1.stdout)
        colab_ops.run_colab("sessions", timeout=60.0, check=False, config=cfg)
        vm_sec = round(t_vm_end - t_vm_start, 1) if (t_vm_start and t_vm_end) else 0.0
        vm_cu_est = round((vm_sec / 3600.0) * 2.33, 3)  # L4 rate = 2.33 CU/hr
        if cu_before is not None and cu_after is not None:
            cu_spent = round(cu_before - cu_after, 3)
            log(f"Account CU balance: before={cu_before:.2f}, after={cu_after:.2f}, account_delta={cu_spent:.3f} CU; this L4 VM: {vm_sec:.1f}s (~{vm_cu_est:.3f} CU @ 2.33 CU/hr)")
            out_path = Path(args.out)
            if out_path.is_file():
                data = json.loads(out_path.read_text())
                data["colab_cu"] = {
                    "before": cu_before,
                    "after": cu_after,
                    "account_delta_cu": cu_spent,
                    "vm_wall_s": vm_sec,
                    "vm_l4_cu_est": vm_cu_est,
                    "session": session,
                }
                out_path.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
