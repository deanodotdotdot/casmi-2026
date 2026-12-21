#!/usr/bin/env python3
"""Phase 2-only Colab L4 launcher: 16-molecule live GPU stage.py smoke (4 arms) using prebuilt 694k index."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import colab_client as CC  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

WORK_DIR = OUT / "w18c_dreams_v2_kaggle_pack"
STAGE_DIR = WORK_DIR / "staging"
REC_DIR = ROOT / "pipeline" / "results" / "w18c_dreams_v2_kaggle_pack" / "records"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="w18c-dreams-v2-pack")
    ap.add_argument("--gpu", default="L4")
    ap.add_argument("--fallback-gpu", default="T4")
    ap.add_argument("--max-cu-budget", type=float, default=1.5)
    ap.add_argument("--timeout-seconds", type=int, default=1800)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    fallback_list = [g.strip() for g in args.fallback_gpu.split(",") if g.strip()]
    CC.enforce_cu_budget(args.gpu, fallback_list, args.timeout_seconds, args.max_cu_budget)
    gpus = [args.gpu] + [g for g in fallback_list if g != args.gpu]

    uploads = [
        (STAGE_DIR / "code_bundle.tar.gz", "/content/code_bundle.tar.gz"),
        (STAGE_DIR / "stage_ref_small_p2.tar.zst", "/content/stage_ref_small_p2.tar.zst"),
        (STAGE_DIR / "stage_models_p2.tar", "/content/stage_models_p2.tar"),
        (WORK_DIR / "dreams_ana_v2_index_694k.npz", "/content/pack_out/dreams_ana_v2_index_694k.npz"),
    ]
    for lp, _ in uploads:
        assert lp.is_file(), f"Missing upload file: {lp}"

    cu_ledger = WORK_DIR / "colab_cu_ledger.jsonl"

    with CC.ColabSession(
        session=args.session,
        out_dir=WORK_DIR,
        gpus=gpus,
        max_cu_budget=args.max_cu_budget,
        ledger_path=cu_ledger,
        ledger_extra={"experiment": "w18c_dreams_v2_kaggle_pack", "stage": "phase2_16mol_gpu_smoke"},
        log=log,
    ) as sess:
        log(f"Allocated Colab session {sess.session} on GPU={sess.allocated_gpu}")

        prep_env_py = """
import importlib.util, os, shutil, subprocess, sys
os.makedirs('/content/repo/build', exist_ok=True)
os.makedirs('/content/pack_out', exist_ok=True)
if importlib.util.find_spec('rdkit') is None:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'rdkit==2026.3.3'], check=True)
if shutil.which('zstd') is None:
    subprocess.run(['apt-get', '-qq', 'update'], check=False)
    subprocess.run(['apt-get', '-qq', 'install', '-y', 'zstd'], check=True)
import rdkit, torch, numba, pyarrow, scipy
print('ENV_OK', f'rdkit={rdkit.__version__}', f'torch={torch.__version__}', f'cuda={torch.cuda.is_available()}', f'gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}', flush=True)
"""
        log(sess.exec_python(prep_env_py, remote_timeout=300, local_timeout=360).stdout.strip())

        t_up = time.time()
        for lp, rp in uploads:
            is_small = lp.stat().st_size < 50 * 1024 * 1024
            sess.upload_file_chunked(
                lp,
                rp,
                workers=args.workers,
                chunk_mb=32,
                reassembly_remote_timeout=60 if is_small else None,
                reassembly_local_timeout=90 if is_small else None,
            )
        log(f"All Phase 2 uploads completed in {time.time() - t_up:.1f}s")

        extract_py = """
import os, shutil, subprocess, tarfile, time
t0 = time.time()
with tarfile.open('/content/code_bundle.tar.gz', 'r:gz') as tf:
    tf.extractall('/content/repo')
subprocess.run(['tar', '--zstd', '-xf', '/content/stage_ref_small_p2.tar.zst', '-C', '/content/repo/build'], check=True)
with tarfile.open('/content/stage_models_p2.tar', 'r') as tf:
    tf.extractall('/content/repo/build')
for fn in os.listdir('/content/repo/build/dreams_ana_pack'):
    shutil.move(f'/content/repo/build/dreams_ana_pack/{fn}', f'/content/pack_out/{fn}')
for p in ('/content/code_bundle.tar.gz', '/content/stage_ref_small_p2.tar.zst', '/content/stage_models_p2.tar'):
    if os.path.exists(p):
        os.remove(p)
print(f'EXTRACT_OK in {time.time()-t0:.1f}s', 'pack_out=', sorted(os.listdir('/content/pack_out')), flush=True)
"""
        log(sess.exec_python(extract_py, remote_timeout=300, local_timeout=360).stdout.strip())

        cmd_p2 = (
            "python3 -u /content/repo/colab_pack_and_smoke_worker.py "
            "--phase 2 "
            "--ab-pack /content/pack_out/dreams_ana_v2_index_694k.npz "
            "--pc-pack /content/pack_out/dreams_ana_v2_index_694k.npz "
            "--smoke-dir /content/repo/build/gpu_smoke_16mol "
            "--out-dir /content/pack_out "
            "--processes 8"
        )
        sess.launch_detached(cmd_p2, job_prefix="/content/job/w18c_phase2")
        poll_p2 = sess.poll_remote_job(
            job_prefix="/content/job/w18c_phase2",
            timeout_seconds=args.timeout_seconds,
            stall_timeout_seconds=600,
            poll_interval_seconds=20,
            max_cu_budget=args.max_cu_budget,
        )
        log(f"Phase 2 finished: {json.dumps(poll_p2)}")

        REC_DIR.mkdir(parents=True, exist_ok=True)
        sess.download_file_chunked(
            "/content/pack_out/gpu_stage_smoke_16mol.json",
            REC_DIR / "gpu_stage_smoke_16mol.json",
            workers=4,
            chunk_mb=32,
            prep_remote_timeout=60,
            prep_local_timeout=90,
        )
        log("Downloaded gpu_stage_smoke_16mol.json & stopping Colab VM cleanly!")


if __name__ == "__main__":
    main()
