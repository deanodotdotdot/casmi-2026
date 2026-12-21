"""Single-VM 1x L4 Colab GPU orchestrator for Wave 1 stacked evaluation (`exp-wave1-stack`).

Strictly enforces Wave 1 Colab & disk constraints:
  - AT MOST 1x L4 VM (`--gpu L4 --fallback-gpu ""` — strictly L4, NO fallback!)
  - Session prefix `w1stack-*` (default `w1stack-sim`)
  - Isolated config: `/home/dean/mass-spec-exp-wave1-stack/build/wave1_stack/colab/sessions_<session>.json`
  - Runs `s3_arm3` positive multi-energy stores AND `s2_neg` missing delta sequentially on the same VM
  - Deletes temporary tarballs immediately after finish
  - Always calls `colab stop -s <session> --config <cfg>` inside `finally:` and logs exact CU balance delta.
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

W1_BUILD = OUT / "wave1_stack"
COLAB_DIR = W1_BUILD / "colab"
colab_ops.C.COLAB_DIR = COLAB_DIR

CKPT_S3_ARM3 = Path("/home/dean/mass-spec-exp-glacier-stage3/build/glacier_stage3/s3_arm3/best.pt")
CKPT_S2_NEG = Path("/home/dean/mass-spec-exp-glacier-neg/build/glacier_neg/stage2/s2_neg/best.pt")

CODE_INCLUDE = (
    "clean",
    "pipeline/__init__.py",
    "pipeline/paths.py",
    "pipeline/glacier",
    "pipeline/isomer_rank/__init__.py",
    "pipeline/isomer_rank/simulated.py",
    "pipeline/results/timstof_downstream/scripts/simulate_downstream.py",
    "pipeline/results/pos_energy/scripts/simulate_multi_energy.py",
    "pipeline/results/wave1_stack/scripts/simulate_neg_delta.py",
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
                raise FileNotFoundError(f"missing code path: {src}")
            if src.is_file():
                tf.add(src, arcname=rel)
            else:
                for p in sorted(src.rglob("*")):
                    if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo", ".tmp"):
                        continue
                    tf.add(p, arcname=str(p.relative_to(ROOT)))
    tmp.replace(out_path)
    return out_path


def _s3_complete(dst: Path, sha: str) -> bool:
    rec_p = dst / "run_record.json"
    if not rec_p.exists():
        return False
    try:
        rec = json.loads(rec_p.read_text())
        if rec.get("checkpoint_sha256") != sha:
            return False
        return all((dst / rel / "part-00000.parquet").exists() and (dst / rel / "record.json").exists() for rel in rec.get("stores", {}))
    except Exception:
        return False


def _neg_complete(dst: Path, sha: str) -> bool:
    rec_p = dst / "run_record.json"
    if not rec_p.exists() or not (dst / "s2_neg_delta_sims.parquet").exists():
        return False
    try:
        rec = json.loads(rec_p.read_text())
        return rec.get("checkpoint_sha256") == sha
    except Exception:
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--session", default="w1stack-sim")
    ap.add_argument("--gpu", default="L4")
    ap.add_argument("--fallback-gpu", default="")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gpu-procs", type=int, default=2)
    args = ap.parse_args()

    if not args.session.startswith("w1stack-"):
        raise SystemExit(f"session {args.session!r} must start with 'w1stack-'")
    if args.gpu != "L4" or args.fallback_gpu != "":
        raise SystemExit("Wave 1 stack strictly mandates --gpu L4 --fallback-gpu ''")

    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    cfg = COLAB_DIR / f"sessions_{args.session}.json"
    man_dir = W1_BUILD / "manifests"
    s3_man = man_dir / "s3_arm3_manifest.parquet"
    neg_man = man_dir / "s2_neg_delta_manifest.parquet"
    s3_dst = W1_BUILD / "stores" / "s3_arm3"
    neg_dst = W1_BUILD / "stores" / "s2_neg_delta"

    s3_sha = sha256_file(CKPT_S3_ARM3)
    neg_sha = sha256_file(CKPT_S2_NEG)
    need_s3 = not _s3_complete(s3_dst, s3_sha)
    need_neg = not _neg_complete(neg_dst, neg_sha)
    if not need_s3 and not need_neg:
        log("Both s3_arm3 and s2_neg_delta already complete locally!")
        return

    code_tar = build_code_tarball(COLAB_DIR / "code_w1.tar.gz")
    cu_start = parse_cu_balance(cfg)
    colab_ops.run_colab("sessions", timeout=60.0, check=False, config=cfg)

    t0 = time.time()
    started = False
    gpu_got = None
    try:
        gpu_got = colab_ops.allocate_session(
            args.session, args.gpu, high_mem=False, fallback_gpu=args.fallback_gpu, retries=3, config=cfg
        )
        started = True
        log(f"[{args.session}] allocated {gpu_got}")

        colab_ops.upload_chunked(args.session, code_tar, "/content/code.tar.gz", chunk_mb=25, config=cfg)
        colab_ops.ensure_remote_env(args.session, cfg)

        if need_s3:
            s3_dst.mkdir(parents=True, exist_ok=True)
            log(f"[{args.session}/s3_arm3] uploading checkpoint ({CKPT_S3_ARM3.stat().st_size / 1e6:.1f} MB) + manifest ({s3_man.stat().st_size / 1e6:.1f} MB)...")
            colab_ops.upload_chunked(args.session, CKPT_S3_ARM3, "/content/s3_arm3.pt", chunk_mb=25, config=cfg)
            colab_ops.upload_chunked(args.session, s3_man, "/content/s3_arm3_manifest.parquet", chunk_mb=25, config=cfg)
            rem_out = "/content/out_s3_arm3"
            cmd = [
                "python3", "-I", "/content/work/pipeline/results/pos_energy/scripts/simulate_multi_energy.py",
                "--manifest", "/content/s3_arm3_manifest.parquet",
                "--ckpt", "/content/s3_arm3.pt",
                "--out", rem_out,
                "--device", "cuda",
                "--batch", str(args.batch),
                "--workers", str(args.workers),
                "--gpu-procs", str(args.gpu_procs),
            ]
            colab_ops.run_remote_bg(
                args.session, "w1_s3_arm3", cmd,
                pre_python=f"import os, shutil; shutil.rmtree({rem_out!r}, ignore_errors=True); os.makedirs({rem_out!r}, exist_ok=True)",
                poll_sec=30, max_seconds=5400.0, max_idle_seconds=600.0, config=cfg,
            )
            rec_local = s3_dst / "run_record.json"
            colab_ops.download_chunked(args.session, f"{rem_out}/run_record.json", rec_local, chunk_mb=25, config=cfg)
            rec = json.loads(rec_local.read_text())
            for rel in sorted(rec["stores"]):
                (s3_dst / rel).mkdir(parents=True, exist_ok=True)
                colab_ops.download_chunked(args.session, f"{rem_out}/{rel}/record.json", s3_dst / rel / "record.json", chunk_mb=25, config=cfg)
                colab_ops.download_chunked(args.session, f"{rem_out}/{rel}/part-00000.parquet", s3_dst / rel / "part-00000.parquet", chunk_mb=25, config=cfg)
            log(f"[{args.session}/s3_arm3] downloaded {len(rec['stores'])} stores -> {s3_dst}")

            # Clean remote s3_arm3 files before starting s2_neg_delta
            cf = COLAB_DIR / "_clean_s3.py"
            cf.write_text(
                "import os, shutil\n"
                "shutil.rmtree('/content/out_s3_arm3', ignore_errors=True)\n"
                "for p in ('/content/s3_arm3.pt', '/content/s3_arm3_manifest.parquet'):\n"
                "    if os.path.exists(p): os.remove(p)\n"
                "print('CLEAN_OK', flush=True)\n"
            )
            try:
                colab_ops.exec_with_retry(args.session, cf, remote_timeout=60, local_timeout=90.0, retries=3, sentinel="CLEAN_OK", config=cfg)
            finally:
                cf.unlink(missing_ok=True)

        if need_neg:
            neg_dst.mkdir(parents=True, exist_ok=True)
            log(f"[{args.session}/s2_neg_delta] uploading checkpoint ({CKPT_S2_NEG.stat().st_size / 1e6:.1f} MB) + manifest ({neg_man.stat().st_size / 1e6:.1f} MB)...")
            colab_ops.upload_chunked(args.session, CKPT_S2_NEG, "/content/s2_neg.pt", chunk_mb=25, config=cfg)
            colab_ops.upload_chunked(args.session, neg_man, "/content/s2_neg_delta_manifest.parquet", chunk_mb=25, config=cfg)
            rem_neg = "/content/out_s2_neg_delta"
            cmd = [
                "python3", "-I", "/content/work/pipeline/results/wave1_stack/scripts/simulate_neg_delta.py",
                "--ckpt", "/content/s2_neg.pt",
                "--manifest", "/content/s2_neg_delta_manifest.parquet",
                "--out", f"{rem_neg}/s2_neg_delta_sims.parquet",
                "--device", "cuda",
                "--batch", str(args.batch),
                "--workers", str(args.workers),
                "--gpu-procs", str(args.gpu_procs),
            ]
            colab_ops.run_remote_bg(
                args.session, "w1_s2_neg_delta", cmd,
                pre_python=f"import os, shutil; shutil.rmtree({rem_neg!r}, ignore_errors=True); os.makedirs({rem_neg!r}, exist_ok=True)",
                poll_sec=30, max_seconds=3600.0, max_idle_seconds=600.0, config=cfg,
            )
            colab_ops.download_chunked(args.session, f"{rem_neg}/run_record.json", neg_dst / "run_record.json", chunk_mb=25, config=cfg)
            colab_ops.download_chunked(args.session, f"{rem_neg}/s2_neg_delta_sims.parquet", neg_dst / "s2_neg_delta_sims.parquet", chunk_mb=25, config=cfg)
            log(f"[{args.session}/s2_neg_delta] downloaded negative delta sims -> {neg_dst}")
    finally:
        if started:
            colab_ops.run_colab("stop", "-s", args.session, timeout=120.0, check=False, config=cfg)
        code_tar.unlink(missing_ok=True)
        cu_end = parse_cu_balance(cfg)
        colab_ops.run_colab("sessions", timeout=60.0, check=False, config=cfg)
        cu_delta = round(cu_start - cu_end, 3) if (cu_start is not None and cu_end is not None) else None
        wall_s = round(time.time() - t0, 1)
        est_own_cu = round((wall_s / 3600.0) * 1.94, 3)
        usage_rec = {
            "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            "session": args.session,
            "gpu": gpu_got,
            "wall_seconds": wall_s,
            "est_own_cu_l4": est_own_cu,
            "cu_start": cu_start,
            "cu_end": cu_end,
            "cu_delta_account": cu_delta,
        }
        (COLAB_DIR / f"usage_{args.session}.json").write_text(json.dumps(usage_rec, indent=2) + "\n")
        log(f"[{args.session}] finished in {wall_s} s (est own L4 CU={est_own_cu}, account CU {cu_start} -> {cu_end}, delta={cu_delta})")


if __name__ == "__main__":
    main()
