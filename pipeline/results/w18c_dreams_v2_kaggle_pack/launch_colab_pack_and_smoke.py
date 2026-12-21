#!/usr/bin/env python3
"""Single-session Colab L4 launcher for Wave 18C Workstream B (`w18c-dreams-v2-pack`, budget <= 4.0 CU).

Uses `pipeline/colab_client.py` (`ColabSession` with isolated `--config`, hard `<= 4.0 CU` guard,
guaranteed `colab stop -s w18c-dreams-v2-pack` in `__exit__`, SHA-256-verified chunked transfers,
and stall watchdog).

Runs BOTH:
  1. Pool C embedding (`419,221` pos DreaMS + `419,221` neg MS2DeepScore 2 v4) -> full-dim `int8`
     single-file `dreams_ana_v2_index_694k.npz` WITH embedded `offline_scales` in `meta_json`,
  2. Live unmocked 16-molecule multi-scan GPU `stage.py` smoke (`0.494` vs `+Exp 4 LSE` vs
     `+Exp 4 LSE + Exp 6 DreaMS-Ana v2` vs `+Exp 8 IDF-ModCos-Ana`),
and downloads `dreams_ana_v2_index_694k.npz`, `dreams_ana_v2_config.json`, `pool_c_embed_record.json`,
and `gpu_stage_smoke_16mol.json` to `build/w18c_dreams_v2_kaggle_pack/` before stopping the VM cleanly!
"""
from __future__ import annotations

import argparse
import hashlib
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="w18c-dreams-v2-pack")
    ap.add_argument("--gpu", default="L4")
    ap.add_argument("--fallback-gpu", default="")
    ap.add_argument("--max-cu-budget", type=float, default=4.0)
    ap.add_argument("--timeout-seconds", type=int, default=3300)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    fallback_list = [g.strip() for g in args.fallback_gpu.split(",") if g.strip()]
    CC.enforce_cu_budget(args.gpu, fallback_list, args.timeout_seconds, args.max_cu_budget)
    gpus = [args.gpu] + [g for g in fallback_list if g != args.gpu]

    required_uploads = [
        (STAGE_DIR / "code_bundle.tar.gz", "/content/code_bundle.tar.gz"),
        (STAGE_DIR / "pool_ab_slim.npz", "/content/pack/pool_ab_slim.npz"),
        (STAGE_DIR / "pool_c_embed_pack.npz", "/content/pack/pool_c_embed_pack.npz"),
        (STAGE_DIR / "stage_ref_small.tar.zst", "/content/stage_ref_small.tar.zst"),
        (STAGE_DIR / "stage_models.tar", "/content/stage_models.tar"),
    ]
    for lp, _ in required_uploads:
        assert lp.is_file(), f"Missing local staging file (run prepare_local_pack.py first): {lp}"

    cu_ledger = WORK_DIR / "colab_cu_ledger.jsonl"

    with CC.ColabSession(
        session=args.session,
        out_dir=WORK_DIR,
        gpus=gpus,
        max_cu_budget=args.max_cu_budget,
        ledger_path=cu_ledger,
        ledger_extra={"experiment": "w18c_dreams_v2_kaggle_pack", "stage": "index_build_and_16mol_gpu_smoke"},
        log=log,
    ) as sess:
        log(f"Allocated Colab session {sess.session} on GPU={sess.allocated_gpu}")

        # 1. Install rdkit==2026.3.3 & zstd if missing (fast on Colab)
        prep_env_py = """
import importlib.util, os, shutil, subprocess, sys
os.makedirs('/content/repo/build', exist_ok=True)
os.makedirs('/content/pack', exist_ok=True)
os.makedirs('/content/pack_out', exist_ok=True)
if importlib.util.find_spec('rdkit') is None:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'rdkit==2026.3.3'], check=True)
if shutil.which('zstd') is None:
    subprocess.run(['apt-get', '-qq', 'update'], check=False)
    subprocess.run(['apt-get', '-qq', 'install', '-y', 'zstd'], check=True)
import rdkit, torch, numba, pyarrow, scipy
print('ENV_OK', f'rdkit={rdkit.__version__}', f'torch={torch.__version__}', f'cuda={torch.cuda.is_available()}', f'gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}', flush=True)
"""
        res_env = sess.exec_python(prep_env_py, remote_timeout=300, local_timeout=360)
        log(res_env.stdout.strip())

        # 2. Upload all pre-built packs with SHA-256 verification
        t_up = time.time()
        for lp, rp in required_uploads:
            is_small = lp.stat().st_size < 50 * 1024 * 1024
            sess.upload_file_chunked(
                lp,
                rp,
                workers=args.workers,
                chunk_mb=32,
                reassembly_remote_timeout=60 if is_small else None,
                reassembly_local_timeout=90 if is_small else None,
            )
        log(f"All uploads completed in {time.time() - t_up:.1f}s")

        # 3. Extract code + stage assets
        extract_py = """
import os, subprocess, tarfile, time
t0 = time.time()
with tarfile.open('/content/code_bundle.tar.gz', 'r:gz') as tf:
    tf.extractall('/content/repo')
subprocess.run(['tar', '--zstd', '-xf', '/content/stage_ref_small.tar.zst', '-C', '/content/repo/build'], check=True)
with tarfile.open('/content/stage_models.tar', 'r') as tf:
    tf.extractall('/content/repo/build')
for p in ('/content/code_bundle.tar.gz', '/content/stage_ref_small.tar.zst', '/content/stage_models.tar'):
    if os.path.exists(p):
        os.remove(p)
print(f'EXTRACT_OK in {time.time()-t0:.1f}s', sorted(os.listdir('/content/repo/build')), flush=True)
"""
        res_ex = sess.exec_python(extract_py, remote_timeout=300, local_timeout=360)
        log(res_ex.stdout.strip())

        # 4a. Phase 1: Pool C embedding + assemble single-file 694k index -> download IMMEDIATELY so Phase 1 is never lost!
        cmd_p1 = (
            "python3 -u /content/repo/colab_pack_and_smoke_worker.py "
            "--phase 1 "
            "--ab-pack /content/pack/pool_ab_slim.npz "
            "--pc-pack /content/pack/pool_c_embed_pack.npz "
            "--smoke-dir /content/repo/build/gpu_smoke_16mol "
            "--out-dir /content/pack_out "
            "--ckpt-dir /content/ckpts "
            "--processes 8"
        )
        sess.launch_detached(cmd_p1, job_prefix="/content/job/w18c_phase1")
        poll_p1 = sess.poll_remote_job(
            job_prefix="/content/job/w18c_phase1",
            timeout_seconds=1500,
            stall_timeout_seconds=600,
            poll_interval_seconds=20,
            max_cu_budget=args.max_cu_budget,
        )
        log(f"Phase 1 finished: {json.dumps(poll_p1)}")

        REC_DIR.mkdir(parents=True, exist_ok=True)
        t_dl1 = time.time()
        for rp, lp in (
            ("/content/pack_out/dreams_ana_v2_index_694k.npz", WORK_DIR / "dreams_ana_v2_index_694k.npz"),
            ("/content/pack_out/dreams_ana_v2_config.json", WORK_DIR / "dreams_ana_v2_config.json"),
            ("/content/pack_out/pool_c_embed_record.json", REC_DIR / "pool_c_embed_record.json"),
        ):
            sess.download_file_chunked(
                rp,
                lp,
                workers=args.workers,
                chunk_mb=32,
                prep_remote_timeout=240,
                prep_local_timeout=300,
            )
        log(f"Phase 1 artifacts downloaded in {time.time() - t_dl1:.1f}s")

        # 4b. Phase 2: Live 16-molecule GPU stage.py smoke (4 arms) -> download smoke JSON!
        cmd_p2 = (
            "python3 -u /content/repo/colab_pack_and_smoke_worker.py "
            "--phase 2 "
            "--ab-pack /content/pack/pool_ab_slim.npz "
            "--pc-pack /content/pack/pool_c_embed_pack.npz "
            "--smoke-dir /content/repo/build/gpu_smoke_16mol "
            "--out-dir /content/pack_out "
            "--ckpt-dir /content/ckpts "
            "--processes 8"
        )
        sess.launch_detached(cmd_p2, job_prefix="/content/job/w18c_phase2")
        poll_p2 = sess.poll_remote_job(
            job_prefix="/content/job/w18c_phase2",
            timeout_seconds=1800,
            stall_timeout_seconds=600,
            poll_interval_seconds=20,
            max_cu_budget=args.max_cu_budget,
        )
        log(f"Phase 2 finished: {json.dumps(poll_p2)}")

        sess.download_file_chunked(
            "/content/pack_out/gpu_stage_smoke_16mol.json",
            REC_DIR / "gpu_stage_smoke_16mol.json",
            workers=args.workers,
            chunk_mb=32,
            prep_remote_timeout=60,
            prep_local_timeout=90,
        )
        log("Phase 2 gpu_stage_smoke_16mol.json downloaded!")

    # Verify downloaded index SHA-256 matches pool_c_embed_record.json AFTER VM is stopped!
    p1_rec = json.loads((REC_DIR / "pool_c_embed_record.json").read_text(encoding="utf-8"))
    got_sha = sha256_file(WORK_DIR / "dreams_ana_v2_index_694k.npz")
    exp_sha = p1_rec["index_file"]["sha256"]
    assert got_sha == exp_sha, f"Downloaded index SHA-256 mismatch: {got_sha} != {exp_sha}"
    log(
        f"VERIFIED downloaded dreams_ana_v2_index_694k.npz "
        f"({p1_rec['index_file']['mb']} MB, sha256={got_sha[:16]}) & Colab VM stopped cleanly!"
    )


if __name__ == "__main__":
    main()
