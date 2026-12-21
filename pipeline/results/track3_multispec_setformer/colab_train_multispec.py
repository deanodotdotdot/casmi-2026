"""Coordinator-only Colab GPU launcher for Wave 3-C (`exp-w3-multispec-setformer`).

Uses `pipeline.colab_client` (`colab_client/v1`) with:
  - Strict CU budget check (`enforce_cu_budget` across primary & fallback GPUs, default cap `1.5 CU`)
  - Live `colab usage` (`>= 1000 CU`) & `colab sessions` (`< 2` active sessions) guards
  - Isolated per-session `--config` and guaranteed `colab stop -s <name>` on exit
  - 4-way parallel chunked upload of code tarball, `train_pack`, and frozen Ranker-v2 checkpoints
    (`ranker_v2_v2_A_best_ema.pt`, `ranker_v2_v2_B_best_ema.pt`)
  - Detached training job + watchdog polling (`sess.poll_remote_job`)
  - **Immediate checkpoint download** (`multispec_setformer_best_ema.pt`, `.record.json`, `train_log.json`)
    BEFORE any optional scoring or VM shutdown!

Usage (coordinator ONLY, AFTER fresh read-only pre-run reviewer PASS):
  .venv/bin/python -I pipeline/results/track3_multispec_setformer/colab_train_multispec.py \
      --session-name w3-multispec-sf \
      --gpu L4 \
      --fallback-gpu T4 \
      --timeout-seconds 1800 \
      --max-cu-budget 1.5
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.colab_client import (  # noqa: E402
    BUNDLE_INCLUDE_FILES,
    ColabSession,
    build_code_tarball,
    enforce_cu_budget,
    sha256_file,
)
from pipeline.isomer_rank.multispec_setformer import DEFAULT_RANKER_FILES  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

TRAIN_SCRIPT_REL = "pipeline/results/track3_multispec_setformer/train_multispec.py"
REMOTE_ROOT = "/content/ms_setformer"
DOWNLOAD_FILES: tuple[str, ...] = (
    "multispec_setformer_best_ema.pt",
    "multispec_setformer_best_ema.record.json",
    "multispec_setformer_best.pt",
    "multispec_setformer_best.record.json",
    "train_log.json",
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_multispec_code_tarball(dst_tar: Path, *, root: Path = ROOT) -> Path:
    return build_code_tarball(
        dst_tar,
        root=root,
        include_files=tuple(BUNDLE_INCLUDE_FILES) + (TRAIN_SCRIPT_REL,),
    )


def make_pack_tarball(pack_dir: Path, dst_tar: Path) -> Path:
    with tarfile.open(dst_tar, "w:gz") as tf:
        for fname in (
            "banned_keys.txt",
            "molecules.parquet",
            "spectra.parquet",
            "structures.parquet",
            "isomer_pools.parquet",
            "val_panel.parquet",
            "leakage_audit.json",
        ):
            p = pack_dir / fname
            if not p.is_file():
                raise FileNotFoundError(f"Missing required pack file: {p}")
            tf.add(p, arcname=f"train_pack/{fname}")
    return dst_tar


def run_colab_training(
    args: argparse.Namespace,
    *,
    session_cls: Any = ColabSession,
    root: Path = ROOT,
) -> dict[str, Any]:
    """Execute Colab upload, detached training, watchdog poll, and immediate artifact download."""
    budget = enforce_cu_budget(args.gpu, args.fallback_gpu, args.timeout_seconds, args.max_cu_budget)
    log(f"CU budget check PASSED: {json.dumps(budget)}")

    for fn in DEFAULT_RANKER_FILES:
        rp = args.ranker_dir / fn
        if not rp.is_file():
            raise FileNotFoundError(f"Missing Ranker checkpoint: {rp}")
    if not (args.pack / "leakage_audit.json").is_file():
        raise FileNotFoundError(f"Missing train_pack leakage_audit.json under {args.pack}")

    if args.dry_run:
        log("Dry-run complete (0 CU spent, no Colab session allocated).")
        return {"dry_run": True, "budget": budget}

    args.out.mkdir(parents=True, exist_ok=True)
    downloaded: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="multispec_colab_") as td:
        tmp = Path(td)
        code_tar = build_multispec_code_tarball(tmp / "code.tar.gz", root=root)
        pack_tar = make_pack_tarball(args.pack, tmp / "pack.tar.gz")
        log(f"Prepared bundles: code={code_tar.stat().st_size / 1e6:.1f} MB, pack={pack_tar.stat().st_size / 1e6:.1f} MB")

        gpus = [args.gpu] + [g.strip() for g in args.fallback_gpu.split(",") if g.strip() and g.strip() != args.gpu]
        with session_cls(
            session=args.session_name,
            out_dir=args.out,
            gpus=tuple(gpus),
            log=log,
        ) as sess:
            mkdir_code = "\n".join(
                [
                    "import os",
                    f"for sub in ('rankers', 'out', 'job', 'repo'):",
                    f"    os.makedirs(f'{REMOTE_ROOT}/{{sub}}', exist_ok=True)",
                    "print('REMOTE_READY')",
                ]
            )
            res_mk = sess.exec_python(mkdir_code)
            if "REMOTE_READY" not in (res_mk.stdout or ""):
                raise RuntimeError(f"Remote mkdir check failed; stdout={res_mk.stdout!r}")

            sess.upload_file_chunked(code_tar, f"{REMOTE_ROOT}/code.tar.gz")
            sess.upload_file_chunked(pack_tar, f"{REMOTE_ROOT}/pack.tar.gz")
            for fn in DEFAULT_RANKER_FILES:
                sess.upload_file_chunked(args.ranker_dir / fn, f"{REMOTE_ROOT}/rankers/{fn}")

            unpack_code = "\n".join(
                [
                    "import subprocess, sys, tarfile",
                    f"with tarfile.open('{REMOTE_ROOT}/code.tar.gz') as tf:",
                    f"    tf.extractall('{REMOTE_ROOT}/repo')",
                    f"with tarfile.open('{REMOTE_ROOT}/pack.tar.gz') as tf:",
                    f"    tf.extractall('{REMOTE_ROOT}')",
                    "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'rdkit', 'pyarrow'], check=True)",
                    "print('UNPACK_AND_DEPS_OK')",
                ]
            )
            res_un = sess.exec_python(unpack_code, remote_timeout=180, local_timeout=240)
            if "UNPACK_AND_DEPS_OK" not in (res_un.stdout or ""):
                raise RuntimeError(f"Remote unpack/deps check failed; stdout={res_un.stdout!r}")

            train_cmd = (
                f"cd {REMOTE_ROOT}/repo && python3 -I {TRAIN_SCRIPT_REL} "
                f"--pack {REMOTE_ROOT}/train_pack "
                f"--ranker-dir {REMOTE_ROOT}/rankers "
                f"--out {REMOTE_ROOT}/out "
                f"--epochs {args.epochs} --batch-size {args.batch_size} --lr {args.lr} "
                f"--d-model {args.d_model} --n-layers {args.n_layers} --device cuda --processes 4"
            )
            job_prefix = f"{REMOTE_ROOT}/job/run"
            sess.launch_detached(train_cmd, job_prefix=job_prefix)
            poll_res = sess.poll_remote_job(
                job_prefix=job_prefix,
                timeout_seconds=args.timeout_seconds,
                stall_timeout_seconds=600,
            )
            if poll_res.get("rc") != 0:
                raise RuntimeError(f"Remote training failed: {poll_res}")

            # IMMEDIATE checkpoint + record download BEFORE any further work or VM teardown!
            for fname in DOWNLOAD_FILES:
                local_dst = args.out / fname
                sess.download_file_chunked(f"{REMOTE_ROOT}/out/{fname}", local_dst)
                digest = sha256_file(local_dst)
                downloaded[fname] = digest
                log(f"Downloaded {fname} (SHA-256 {digest[:12]}...)")

    log(f"Colab run complete; artifacts saved under {args.out}")
    return {"dry_run": False, "budget": budget, "downloaded": downloaded}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Colab GPU launcher for MultiSpecSetFormer (coordinator only).")
    ap.add_argument("--session-name", type=str, default="w3-multispec-sf")
    ap.add_argument("--gpu", type=str, default="L4")
    ap.add_argument("--fallback-gpu", type=str, default="T4")
    ap.add_argument("--timeout-seconds", type=int, default=2700)
    ap.add_argument("--max-cu-budget", type=float, default=2.0)
    ap.add_argument("--pack", type=Path, default=OUT / "track3_multispec_setformer" / "train_pack")
    ap.add_argument("--ranker-dir", type=Path, default=INPUTS / "isomer_rank" / "ranker")
    ap.add_argument("--out", type=Path, default=OUT / "track3_multispec_setformer" / "colab_run")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true", help="Validate CU budget & files without allocating Colab GPU")
    args = ap.parse_args(argv)
    run_colab_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
