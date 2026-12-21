#!/usr/bin/env python3
"""Colab L4 launcher for Wave 18B Class 2A Experiment 1 (DreaMS-Ana v2 delta embeddings).

Uses pipeline/colab_client.py (isolated session config, CU balance & <= 4.5 CU budget guard,
guaranteed `colab stop -s w18b-c2a-dreams-v2` in __exit__, SHA-256-verified chunked transfers,
and stall watchdog).
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import colab_client as CC  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

EXP1_EMB_DIR = Path("/home/dean/mass-spec-w18-c2a-dreams-ana/build/w18_c2a_dreams_ana/embeddings")
WORK_DIR = OUT / "w18b_c2a_dreams_ana_v2"
PACK_DIR = WORK_DIR / "pack"
OUT_DIR = WORK_DIR / "embeddings"
WORKER_SCRIPT = Path(__file__).resolve().with_name("colab_embed_delta_worker.py")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="w18b-c2a-dreams-v2")
    ap.add_argument("--gpu", default="L4")
    ap.add_argument("--fallback-gpu", default="T4")
    ap.add_argument("--max-cu-budget", type=float, default=4.5)
    ap.add_argument("--timeout-seconds", type=int, default=2400)
    args = ap.parse_args()

    fallback_list = [g.strip() for g in args.fallback_gpu.split(",") if g.strip()]
    CC.enforce_cu_budget(args.gpu, fallback_list, args.timeout_seconds, args.max_cu_budget)
    gpus = [args.gpu] + [g for g in fallback_list if g != args.gpu]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    code_tgz = WORK_DIR / "code_bundle.tar.gz"
    with tarfile.open(code_tgz, "w:gz") as tf:
        tf.add(ROOT / "pipeline" / "flare" / "_dreams.py", arcname="_dreams.py")
        tf.add(WORKER_SCRIPT, arcname="colab_embed_delta_worker.py")
    log(f"Built code bundle: {code_tgz} ({code_tgz.stat().st_size / 1024:.1f} KB)")

    pack_tar = WORK_DIR / "delta_input_pack.tar"
    if not pack_tar.is_file():
        t0 = time.time()
        with tarfile.open(pack_tar, "w") as tf:
            tf.add(PACK_DIR / "delta_spectra_pack.npz", arcname="delta_spectra_pack.npz")
            tf.add(PACK_DIR / "query_meta_v2.parquet", arcname="query_meta_v2.parquet")
            tf.add(EXP1_EMB_DIR / "dreams_emb_q_f16.npy", arcname="dreams_emb_q_f16.npy")
            tf.add(EXP1_EMB_DIR / "ms2ds_v4_q_f16.npy", arcname="ms2ds_v4_q_f16.npy")
        log(f"Built delta_input_pack.tar ({pack_tar.stat().st_size / (1024*1024):.1f} MB in {time.time()-t0:.1f}s)")

    cu_ledger = WORK_DIR / "colab_cu_ledger.jsonl"

    with CC.ColabSession(
        session=args.session,
        out_dir=WORK_DIR,
        gpus=gpus,
        max_cu_budget=args.max_cu_budget,
        ledger_path=cu_ledger,
        ledger_extra={"experiment": "w18b_c2a_dreams_ana_v2", "stage": "delta_embed"},
        log=log,
    ) as sess:
        log(f"Allocated Colab session {sess.session} on GPU={sess.allocated_gpu}")

        sess.upload_file_chunked(code_tgz, "/content/code_bundle.tar.gz")
        sess.upload_file_chunked(pack_tar, "/content/delta_input_pack.tar")

        setup_py = """
import os, tarfile
os.makedirs('/content/repo', exist_ok=True)
os.makedirs('/content/pack', exist_ok=True)
os.makedirs('/content/out', exist_ok=True)
with tarfile.open('/content/code_bundle.tar.gz', 'r:gz') as tf:
    tf.extractall('/content/repo')
with tarfile.open('/content/delta_input_pack.tar', 'r') as tf:
    tf.extractall('/content/pack')
print('SETUP_OK', sorted(os.listdir('/content/pack')), flush=True)
"""
        res_s = sess.exec_python(setup_py, remote_timeout=180, local_timeout=240)
        log(res_s.stdout.strip())

        cmd = (
            "python3 -u /content/repo/colab_embed_delta_worker.py "
            "--pack /content/pack/delta_spectra_pack.npz "
            "--query-meta /content/pack/query_meta_v2.parquet "
            "--q-dreams /content/pack/dreams_emb_q_f16.npy "
            "--q-ms2ds /content/pack/ms2ds_v4_q_f16.npy "
            "--out-dir /content/out "
            "--ckpt-dir /content/ckpts "
            "--topk 256"
        )
        sess.launch_detached(cmd, job_prefix="/content/job/delta_embed")
        poll_res = sess.poll_remote_job(
            job_prefix="/content/job/delta_embed",
            timeout_seconds=args.timeout_seconds,
            stall_timeout_seconds=600,
            poll_interval_seconds=20,
            max_cu_budget=args.max_cu_budget,
        )
        log(f"Remote job finished: {json.dumps(poll_res)}")

        tar_py = """
import os, tarfile
files = sorted(os.listdir('/content/out'))
out_tar = '/content/delta_embeddings_out.tar'
with tarfile.open(out_tar, 'w') as tf:
    for fn in files:
        tf.add(os.path.join('/content/out', fn), arcname=fn)
sz = os.path.getsize(out_tar)
print(f'TAR_READY {len(files)} {sz}', flush=True)
"""
        res_t = sess.exec_python(tar_py, remote_timeout=300, local_timeout=360)
        log(res_t.stdout.strip())

        local_tar = WORK_DIR / "delta_embeddings_out.tar"
        sess.download_file_chunked(
            "/content/delta_embeddings_out.tar",
            local_tar,
            prep_remote_timeout=180,
            prep_local_timeout=240,
        )

    # Extract locally AFTER Colab VM is stopped!
    t_ex = time.time()
    with tarfile.open(local_tar, "r") as tf:
        tf.extractall(OUT_DIR)
    local_tar.unlink(missing_ok=True)
    pack_tar.unlink(missing_ok=True)
    log(f"Extracted delta embeddings to {OUT_DIR} in {time.time()-t_ex:.1f}s")


if __name__ == "__main__":
    main()
