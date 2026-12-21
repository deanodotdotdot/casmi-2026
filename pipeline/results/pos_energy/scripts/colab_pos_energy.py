"""Single-VM Colab GPU orchestrator for Experiment 0 (`exp-pos-energy`).

Strictly enforces Experiment 0's Colab concurrency & hygiene rules:
  - AT MOST 1 CONCURRENT COLAB GPU VM at any moment (runs s2_arm3 then s2_arm2 sequentially on 1 VM)
  - Session name: `e0-sim`
  - Isolated config: `/home/dean/mass-spec-exp-pos-energy/build/pos_energy/colab/sessions_e0_sim.json`
  - Preferred GPU: `--gpu L4 --fallback-gpu A100,T4`, non-TF32 fp32, `--gpu-procs 2`
  - Detached remote execution (`run_remote_bg`) with timeouts and `nvidia-smi` heartbeats
  - Guaranteed `colab stop -s <session> --config <path>` inside `finally:`
  - Logs starting & ending Colab CU balance so exact CU spent is recorded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"))

import colab_ops  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

POS_BUILD = OUT / "pos_energy"
COLAB_DIR = POS_BUILD / "colab"
colab_ops.C.COLAB_DIR = COLAB_DIR

CKPT_ARM3 = Path("/home/dean/mass-spec-exp-simulator-timstof/build/simulator_timstof/stage2/s2_arm3/best.pt")
CKPT_ARM2 = Path("/home/dean/mass-spec-exp-simulator-timstof/build/simulator_timstof/stage2/s2_arm2/best.pt")

CODE_INCLUDE = (
    "clean",
    "pipeline/__init__.py",
    "pipeline/paths.py",
    "pipeline/glacier",
    "pipeline/isomer_rank/__init__.py",
    "pipeline/isomer_rank/simulated.py",
    "pipeline/results/timstof_downstream/scripts/simulate_downstream.py",
    "pipeline/results/pos_energy/scripts/simulate_multi_energy.py",
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def parse_cu_balance(cfg: Path) -> float | None:
    res = colab_ops.run_colab("usage", timeout=60.0, check=False, config=cfg)
    m = re.search(r"Current balance:\s*([0-9.]+)\s*compute units", res.stdout or "")
    return float(m.group(1)) if m else None


def build_code_tarball(out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tar.gz.tmp")
    with tarfile.open(tmp, "w:gz") as tf:
        for rel in CODE_INCLUDE:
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
    tmp.replace(out_path)
    return out_path


def _arm_complete(arm_out: Path, ckpt_sha: str) -> bool:
    rec_p = arm_out / "run_record.json"
    if not rec_p.exists():
        return False
    try:
        rec = json.loads(rec_p.read_text())
        if rec.get("checkpoint_sha256") != ckpt_sha:
            return False
        for rel in rec.get("stores", {}):
            if not (arm_out / rel / "part-00000.parquet").exists() or not (arm_out / rel / "record.json").exists():
                return False
        return True
    except Exception:
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", nargs="+", default=["s2_arm3", "s2_arm2"], choices=["s2_arm3", "s2_arm2"])
    ap.add_argument("--session", default="e0-sim")
    ap.add_argument("--gpu", default="L4")
    ap.add_argument("--fallback-gpu", default="A100,T4")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gpu-procs", type=int, default=2)
    args = ap.parse_args()

    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    stores_root = POS_BUILD / "stores"
    manifests_dir = POS_BUILD / "manifests"
    cfg = COLAB_DIR / f"sessions_{args.session.replace('-', '_')}.json"

    arm_specs = {
        "s2_arm3": (CKPT_ARM3, manifests_dir / "s2_arm3_manifest.parquet", stores_root / "s2_arm3"),
        "s2_arm2": (CKPT_ARM2, manifests_dir / "s2_arm2_manifest.parquet", stores_root / "s2_arm2"),
    }
    todo = []
    for arm in args.arms:
        ckpt, man, dst = arm_specs[arm]
        if not man.exists():
            raise FileNotFoundError(f"missing manifest {man}; run prepare_eval_packs.py first")
        sha = sha256_file(ckpt)
        if _arm_complete(dst, sha):
            log(f"[{arm}] already complete locally at {dst}, skipping")
        else:
            todo.append((arm, ckpt, sha, man, dst))
    if not todo:
        log("All requested arms already complete locally!")
        return

    code_tar = build_code_tarball(COLAB_DIR / "code_e0.tar.gz")
    cu_start = parse_cu_balance(cfg)
    colab_ops.run_colab("sessions", timeout=60.0, check=False, config=cfg)

    t0 = time.time()
    started = False
    gpu_got = None
    try:
        gpu_got = colab_ops.allocate_session(
            args.session, args.gpu, high_mem=False, fallback_gpu=args.fallback_gpu, retries=2, config=cfg
        )
        started = True
        log(f"[{args.session}] allocated {gpu_got}")

        colab_ops.upload_chunked(args.session, code_tar, "/content/code.tar.gz", chunk_mb=25, config=cfg)
        colab_ops.ensure_remote_env(args.session, cfg)

        for arm, ckpt, sha, man, dst in todo:
            dst.mkdir(parents=True, exist_ok=True)
            log(f"[{args.session}/{arm}] uploading checkpoint ({ckpt.stat().st_size / 1e6:.1f} MB) + manifest ({man.stat().st_size / 1e6:.1f} MB)...")
            colab_ops.upload_chunked(args.session, ckpt, f"/content/{arm}.pt", chunk_mb=25, config=cfg)
            colab_ops.upload_chunked(args.session, man, f"/content/{arm}_manifest.parquet", chunk_mb=25, config=cfg)

            rem_out = f"/content/out_{arm}"
            cmd = [
                "python3", "-I", "/content/work/pipeline/results/pos_energy/scripts/simulate_multi_energy.py",
                "--manifest", f"/content/{arm}_manifest.parquet",
                "--ckpt", f"/content/{arm}.pt",
                "--out", rem_out,
                "--device", "cuda",
                "--batch", str(args.batch),
                "--workers", str(args.workers),
                "--gpu-procs", str(args.gpu_procs),
            ]
            colab_ops.run_remote_bg(
                args.session,
                f"e0_{arm}",
                cmd,
                pre_python=f"import os, shutil; shutil.rmtree({rem_out!r}, ignore_errors=True); os.makedirs({rem_out!r}, exist_ok=True)",
                poll_sec=30,
                max_seconds=5400.0,
                max_idle_seconds=600.0,
                config=cfg,
            )

            # Download run_record + every energy store cleanly with SHA-256 verification
            rec_local = dst / "run_record.json"
            colab_ops.download_chunked(args.session, f"{rem_out}/run_record.json", rec_local, chunk_mb=25, config=cfg)
            rec = json.loads(rec_local.read_text())
            for rel in sorted(rec["stores"]):
                (dst / rel).mkdir(parents=True, exist_ok=True)
                colab_ops.download_chunked(args.session, f"{rem_out}/{rel}/record.json", dst / rel / "record.json", chunk_mb=25, config=cfg)
                colab_ops.download_chunked(args.session, f"{rem_out}/{rel}/part-00000.parquet", dst / rel / "part-00000.parquet", chunk_mb=25, config=cfg)
            log(f"[{args.session}/{arm}] downloaded {len(rec['stores'])} energy stores -> {dst}")

            # Clean remote files for this arm before running the next arm on the same VM
            clean_py = (
                f"import os, shutil\n"
                f"shutil.rmtree({rem_out!r}, ignore_errors=True)\n"
                f"for p in ({f'/content/{arm}.pt'!r}, {f'/content/{arm}_manifest.parquet'!r}):\n"
                f"    if os.path.exists(p): os.remove(p)\n"
                f"print('CLEAN_OK', flush=True)\n"
            )
            cf = COLAB_DIR / f"_clean_{arm}.py"
            cf.write_text(clean_py)
            try:
                colab_ops.exec_with_retry(args.session, cf, remote_timeout=60, local_timeout=90.0, retries=3, sentinel="CLEAN_OK", config=cfg)
            finally:
                cf.unlink(missing_ok=True)
    finally:
        if started:
            colab_ops.run_colab("stop", "-s", args.session, timeout=120.0, check=False, config=cfg)
        cu_end = parse_cu_balance(cfg)
        colab_ops.run_colab("sessions", timeout=60.0, check=False, config=cfg)
        cu_spent = round(cu_start - cu_end, 3) if (cu_start is not None and cu_end is not None) else None
        usage_rec = {
            "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            "session": args.session,
            "gpu": gpu_got,
            "arms": [x[0] for x in todo],
            "wall_seconds": round(time.time() - t0, 1),
            "cu_start": cu_start,
            "cu_end": cu_end,
            "cu_spent_delta_account": cu_spent,
        }
        (COLAB_DIR / f"usage_{args.session.replace('-', '_')}.json").write_text(json.dumps(usage_rec, indent=2) + "\n")
        log(f"[{args.session}] finished in {usage_rec['wall_seconds']} s; account CU {cu_start} -> {cu_end} (account delta={cu_spent})")


if __name__ == "__main__":
    main()
