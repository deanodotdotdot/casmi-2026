#!/usr/bin/env python3
"""Fail-closed Colab L4/A100 launcher for Wave 34A (`PeakFragCross`, `-s w34a-peak-frag-cross`).

Strict Safety & Budget Controls:
  - Session name: `-s w34a-peak-frag-cross` (isolated `--config`; NEVER touches any other VM!).
  - GPUs: `--gpus L4,A100`.
  - Phase-0 Fast Kill-Gate at Epoch 3 (`~18-24 min` / `~0.9 CU` on L4):
      * `model_health.py` PASS (fail-closed: missing `.record.json` FAILS gate!),
      * `P3 blind == 0.0` (GPU+CPU) AND `P3 stereo == 0.0` (bit-exact tensors + CPU FP32),
      * `gpu_cpu_parity` PASS (`r >= 0.999`),
      * `Enveda 168 u16_zmean MRR@25 >= 0.25`,
      * `Enveda` paired DiD exposure vs zero-exposure `glacier_v2_bf` `<= +0.08 z`,
      * Same-precursor shuffled-spectrum control `val_shuf_mrr16 <= 0.30` (chance `0.211`).
    Stops IMMEDIATELY and downloads Phase-0 checkpoint + reports if ANY gate fails!
  - Honest timeout-derived worst-case CU ceilings (including setup `300s` + upload `180s` + unpack `150s` = `630s`):
      * L4: `8.99 CU` worst-case (`<= 10.5 CU` cap)
      * A100: `26.10 CU` worst-case (`<= 28.0 CU` cap)
  - Supports `--dry-run` (`0.0 CU`, zero network calls, writes pinned `colab_launch_plan.json`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.colab_client import APPROX_CU_PER_HR, ColabSession  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

RES_DIR = ROOT / "pipeline" / "results" / "w34a_peak_frag_cross"
WORK_DIR = OUT / "w34a_peak_frag_cross"
DEFAULT_PACK_DIR = WORK_DIR / "pack"
DEFAULT_DEV04_TAR = INPUTS / "w18b_c2a_fiora_ik14_v2" / "dev04_bundle.tar"
DEFAULT_SESSION = "w34a-peak-frag-cross"
REMOTE_ROOT = "/content/w34a_pfc"

L4_TIMEOUTS: dict[str, int] = {
    "phase0_train": 2700,  # ~2-3 min one-time CSR cache on L4 vCPUs + 3 epochs (~19-24 min expected)
    "phase0_eval": 600,    # 185-mol Enveda+TIMS + MetaSci 499 + P3 + parity (<2 min expected)
    "train_full": 5400,    # remaining 9 epochs Ep 4..12 (~48-60 min expected, cached CSR!)
    "score_full": 1800,    # full 3,370-mol dev04 u16+u3 + MetaSci + P3 + parity (<6 min expected)
}
A100_TIMEOUTS: dict[str, int] = {
    "phase0_train": 1800,  # ~2-3 min CSR cache + 3 epochs (~11-14 min expected)
    "phase0_eval": 480,
    "train_full": 3000,    # remaining 9 epochs (~22-30 min expected)
    "score_full": 1200,
}
STAGE_GRACE_S = 180
SETUP_OVERHEAD_S = 300
UPLOAD_OVERHEAD_S = 180
UNPACK_OVERHEAD_S = 150
L4_MAX_CU_CAP = 10.5
A100_MAX_CU_CAP = 28.0

COLAB_CODE_FILES: tuple[str, ...] = (
    "pipeline/__init__.py",
    "pipeline/model_health.py",
    "pipeline/fiora_g3/__init__.py",
    "pipeline/fiora_g3/chemistry.py",
    "pipeline/fiora_g3/model.py",
    "pipeline/results/w34a_peak_frag_cross/__init__.py",
    "pipeline/results/w34a_peak_frag_cross/fragment_match.py",
    "pipeline/results/w34a_peak_frag_cross/model_peak_frag_cross.py",
    "pipeline/results/w34a_peak_frag_cross/train_peak_frag_cross.py",
    "pipeline/results/w34a_peak_frag_cross/eval_peak_frag_cross.py",
)

PACK_UPLOAD_FILES: tuple[str, ...] = (
    "molecules.parquet",
    "spectra.npz",
    "train_fk_csr.npz",
    "ext_decoys.parquet",
    "ext_fk_csr.npz",
    "val_slates.npz",
    "metasci_zs_candidates.parquet",
    "metasci_zs_spectra.parquet",
    "manifest.json",
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_worst_case_cu(timeouts: dict[str, int], cu_per_hr: float) -> dict[str, Any]:
    n_stages = len(timeouts)
    total_overhead = SETUP_OVERHEAD_S + UPLOAD_OVERHEAD_S + UNPACK_OVERHEAD_S
    total_s = int(sum(timeouts.values()) + n_stages * STAGE_GRACE_S + total_overhead)
    total_hr = total_s / 3600.0
    return {
        "stage_timeouts_s": dict(timeouts),
        "grace_per_stage_s": STAGE_GRACE_S,
        "setup_overhead_s": SETUP_OVERHEAD_S,
        "upload_overhead_s": UPLOAD_OVERHEAD_S,
        "unpack_overhead_s": UNPACK_OVERHEAD_S,
        "worst_case_total_seconds": total_s,
        "worst_case_total_hours": round(total_hr, 3),
        "cu_per_hr": cu_per_hr,
        "worst_case_cu": round(total_hr * cu_per_hr, 2),
    }


def build_code_tar(tar_path: Path) -> Path:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    # Ensure __init__.py exists in w34a results dir for clean package imports inside /content
    init_p = RES_DIR / "__init__.py"
    if not init_p.exists():
        init_p.write_text("", encoding="utf-8")
    with tarfile.open(tar_path, "w:gz") as tf:
        for rel in COLAB_CODE_FILES:
            p = ROOT / rel
            if not p.is_file():
                raise FileNotFoundError(f"Missing required Colab code file: {p}")
            tf.add(p, arcname=rel)
    return tar_path


def build_pack_tar(pack_dir: Path, tar_path: Path) -> Path:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w:gz") as tf:
        for fn in PACK_UPLOAD_FILES:
            p = pack_dir / fn
            if not p.is_file():
                raise FileNotFoundError(f"Missing pack file: {p}. Run build_w34a_train_pack.py first.")
            tf.add(p, arcname=fn)
    return tar_path


def _safe_download(sess: ColabSession, pairs: list[tuple[str, Path]]) -> list[str]:
    rpaths = [rp for rp, _ in pairs]
    chk = sess.exec_python(
        f"import json, os; print('EXISTS:' + json.dumps([p for p in {rpaths!r} if os.path.isfile(p)]))",
        remote_timeout=30, local_timeout=45, check=False,
    )
    existing: set[str] = set()
    for ln in (chk.stdout or "").splitlines():
        if ln.startswith("EXISTS:"):
            try:
                existing = set(json.loads(ln[7:]))
            except Exception:
                pass
    done: list[str] = []
    for rp, lp in pairs:
        if rp in existing:
            lp.parent.mkdir(parents=True, exist_ok=True)
            sess.download_file_chunked(rp, lp)
            done.append(lp.name)
    return done


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fail-closed Colab L4/A100 launcher for Wave 34A PeakFragCross.")
    ap.add_argument("--dry-run", action="store_true", help="Validate inputs, build tarballs, write pinned launch plan (0.0 CU).")
    ap.add_argument("--launch", action="store_true", help="Actually allocate Colab GPU and execute Phase-0 -> Full.")
    ap.add_argument("-s", "--session", default=DEFAULT_SESSION)
    ap.add_argument("--gpus", default="L4,A100")
    ap.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK_DIR)
    ap.add_argument("--dev04-tar", type=Path, default=DEFAULT_DEV04_TAR)
    ap.add_argument("--out-dir", type=Path, default=WORK_DIR / "colab_out")
    ap.add_argument("--phase0-epochs", type=int, default=3)
    ap.add_argument("--total-epochs", type=int, default=12)
    ap.add_argument("--epoch-slates", type=int, default=65536)
    ap.add_argument("--batch-slates", type=int, default=16)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--lambda-exp", type=float, default=0.05)
    ap.add_argument("--phase0-min-enveda-mrr", type=float, default=0.25)
    ap.add_argument("--phase0-max-rival-z", type=float, default=0.08)
    ap.add_argument("--phase0-max-shuf-mrr", type=float, default=0.30)
    args = ap.parse_args(argv)

    if not args.dry_run and not args.launch:
        ap.error("Specify either --dry-run (0.0 CU) or --launch.")

    # Verify pack manifest + dev04 tar exist and build code + compressed pack tarballs
    if not args.dev04_tar.is_file():
        raise FileNotFoundError(f"Missing dev04_bundle.tar: {args.dev04_tar}")
    pack_manifest_p = args.pack_dir / "manifest.json"
    if not pack_manifest_p.is_file():
        raise FileNotFoundError(f"Missing pack manifest: {pack_manifest_p}")
    pack_manifest = json.loads(pack_manifest_p.read_text(encoding="utf-8"))
    if pack_manifest.get("casmi_files_read", 1) != 0:
        raise RuntimeError("Pack manifest indicates non-zero CASMI reads!")
    for k, v in pack_manifest.get("anti_leakage", {}).items():
        if "overlap" in k and int(v) != 0:
            raise RuntimeError(f"Pack manifest anti_leakage failed: {k}={v}")

    code_tar = WORK_DIR / "w34a_pfc_code.tar.gz"
    pack_tar = WORK_DIR / "w34a_pfc_pack.tar.gz"
    build_code_tar(code_tar)
    if not pack_tar.is_file() or pack_tar.stat().st_mtime < pack_manifest_p.stat().st_mtime:
        _log(f"Compressing pack -> {pack_tar} ...")
        build_pack_tar(args.pack_dir, pack_tar)

    l4_budget = compute_worst_case_cu(L4_TIMEOUTS, float(APPROX_CU_PER_HR["L4"]))
    a100_budget = compute_worst_case_cu(A100_TIMEOUTS, float(APPROX_CU_PER_HR["A100"]))
    assert l4_budget["worst_case_cu"] <= L4_MAX_CU_CAP, f"L4 worst-case {l4_budget['worst_case_cu']} > {L4_MAX_CU_CAP}"
    assert a100_budget["worst_case_cu"] <= A100_MAX_CU_CAP, f"A100 worst-case {a100_budget['worst_case_cu']} > {A100_MAX_CU_CAP}"

    uploads = [
        {"local": str(code_tar), "remote": f"{REMOTE_ROOT}/code.tar.gz", "bytes": int(code_tar.stat().st_size), "sha256": _sha256_file(code_tar)},
        {"local": str(pack_tar), "remote": f"{REMOTE_ROOT}/pack.tar.gz", "bytes": int(pack_tar.stat().st_size), "sha256": _sha256_file(pack_tar)},
        {"local": str(args.dev04_tar), "remote": f"{REMOTE_ROOT}/dev04_bundle.tar", "bytes": int(args.dev04_tar.stat().st_size), "sha256": _sha256_file(args.dev04_tar)},
    ]
    total_upload_mb = round(sum(u["bytes"] for u in uploads) / (1024**2), 2)

    plan = {
        "schema_version": "w34a_colab_launch_plan/v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "session": args.session,
        "gpus": args.gpus,
        "dry_run": bool(args.dry_run),
        "casmi_files_read": 0,
        "pack_manifest_sha256": _sha256_file(pack_manifest_p),
        "uploads": uploads,
        "total_upload_mb": total_upload_mb,
        "training_hyperparams": {
            "phase0_epochs": args.phase0_epochs,
            "total_epochs": args.total_epochs,
            "epoch_slates": args.epoch_slates,
            "batch_slates": args.batch_slates,
            "lr": args.lr,
            "lambda_exp": args.lambda_exp,
        },
        "phase0_kill_gate": {
            "epoch": args.phase0_epochs,
            "primary_metric": "u16_zmean",
            "min_enveda_u16_zmean_mrr25": args.phase0_min_enveda_mrr,
            "max_enveda_did_vs_glacier_v2_z": args.phase0_max_rival_z,
            "max_val_shuf_mrr16": args.phase0_max_shuf_mrr,
            "require_p3_blind_zero": True,
            "require_p3_stereo_zero": True,
            "require_model_health_pass_fail_closed": True,
            "require_gpu_cpu_parity_pass": True,
        },
        "cu_budget": {
            "L4": {**l4_budget, "expected_phase0_cu": 0.85, "expected_full_cu": 3.8, "approved_cap_cu": L4_MAX_CU_CAP},
            "A100": {**a100_budget, "expected_phase0_cu": 2.4, "expected_full_cu": 8.5, "approved_cap_cu": A100_MAX_CU_CAP},
        },
        "colab_cu_spent": 0.0,
    }
    plan_p = RES_DIR / "colab_launch_plan.json"
    plan_p.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    _log(
        f"Wrote {plan_p.name} | upload={total_upload_mb} MB | "
        f"L4 worst-case={l4_budget['worst_case_cu']} CU (cap {L4_MAX_CU_CAP}) | "
        f"A100 worst-case={a100_budget['worst_case_cu']} CU (cap {A100_MAX_CU_CAP})"
    )
    if args.dry_run:
        _log("DRY-RUN COMPLETE (0.0 CU spent, zero network calls).")
        return 0

    # Real Colab launch (only when --launch explicitly passed after Opus Pre-GPU PASS!)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()]
    ledger_path = args.out_dir / "cu_ledger.jsonl"

    with ColabSession(
        session=args.session,
        out_dir=args.out_dir,
        gpus=gpu_list,
        max_cu_budget=A100_MAX_CU_CAP,
        ledger_path=ledger_path,
    ) as sess:
        is_a100 = (sess.allocated_gpu or "").upper() in ("A100", "H100")
        timeouts = A100_TIMEOUTS if is_a100 else L4_TIMEOUTS
        eff_cu_cap = A100_MAX_CU_CAP if is_a100 else L4_MAX_CU_CAP
        p0_cu_cap = round(0.40 * eff_cu_cap, 2)
        _log(f"Allocated GPU={sess.allocated_gpu} on -s {sess.session} (cap={eff_cu_cap} CU, p0_cap={p0_cu_cap} CU)")

        # 1. Setup remote directories, deps, and chunked SHA-256 uploads
        setup_py = f"""
import importlib.util, os, subprocess, sys, torch
for sub in ("pack", "dev04_bundle", "cache", "out", "jobs"):
    os.makedirs({REMOTE_ROOT!r} + "/" + sub, exist_ok=True)
print("PY:", sys.version.split()[0], "TORCH:", torch.__version__, "CUDA:", torch.cuda.is_available(), "CPUS:", os.cpu_count(), flush=True)
need = [pkg for pkg, imp in [("rdkit", "rdkit"), ("pyarrow", "pyarrow"), ("scipy", "scipy")] if importlib.util.find_spec(imp) is None]
if need:
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"pip install failed: {{r.stderr}}")
import rdkit, pyarrow, scipy
print("DEPS_OK rdkit=", rdkit.__version__, flush=True)
"""
        sess.exec_python(setup_py, remote_timeout=240, local_timeout=300)
        for u in uploads:
            sess.upload_file_chunked(Path(u["local"]), u["remote"])
        unpack_py = f"""
import os, tarfile
with tarfile.open({REMOTE_ROOT!r} + "/code.tar.gz", "r:gz") as tf:
    tf.extractall({REMOTE_ROOT!r})
with tarfile.open({REMOTE_ROOT!r} + "/pack.tar.gz", "r:gz") as tf:
    tf.extractall({REMOTE_ROOT!r} + "/pack")
with tarfile.open({REMOTE_ROOT!r} + "/dev04_bundle.tar", "r:") as tf:
    tf.extractall({REMOTE_ROOT!r} + "/dev04_bundle")
for fn in ("pack.tar.gz", "dev04_bundle.tar"):
    p = {REMOTE_ROOT!r} + "/" + fn
    if os.path.exists(p):
        os.remove(p)
print("UNPACK_OK", flush=True)
"""
        sess.exec_python(unpack_py, remote_timeout=120, local_timeout=150)

        try:
            # 2. Phase-0 Training (Epochs 1..phase0_epochs)
            p0_cmd = (
                "{ "
                f"cd {REMOTE_ROOT} && PYTHONPATH={REMOTE_ROOT} python3 -u "
                f"pipeline/results/w34a_peak_frag_cross/train_peak_frag_cross.py "
                f"--pack-dir {REMOTE_ROOT}/pack --cache-dir {REMOTE_ROOT}/cache --out-dir {REMOTE_ROOT}/out "
                f"--start-epoch 1 --epochs {args.phase0_epochs} --epoch-slates {args.epoch_slates} "
                f"--batch-slates {args.batch_slates} --lr {args.lr} --lambda-exp {args.lambda_exp} --workers 10 --use-amp; "
                "}"
            )
            sess.launch_detached(p0_cmd, job_prefix=f"{REMOTE_ROOT}/jobs/p0_train")
            sess.poll_remote_job(
                job_prefix=f"{REMOTE_ROOT}/jobs/p0_train",
                timeout_seconds=timeouts["phase0_train"],
                stall_timeout_seconds=900,
                poll_interval_seconds=30,
                allow_long_timeout=True,
                max_cu_budget=p0_cu_cap,
            )

            # Checkpoint-first download right after Phase-0 train!
            _safe_download(
                sess,
                [
                    (f"{REMOTE_ROOT}/out/peak_frag_cross_best.pt", args.out_dir / "phase0" / "peak_frag_cross_best.pt"),
                    (f"{REMOTE_ROOT}/out/peak_frag_cross_best.record.json", args.out_dir / "phase0" / "peak_frag_cross_best.record.json"),
                    (f"{REMOTE_ROOT}/out/train_summary.json", args.out_dir / "phase0" / "train_summary.json"),
                ],
            )

            # 3. Phase-0 Fast Gate Evaluation (Enveda 168 + TIMS 17 + MetaSci 499 + P3 + parity)
            p0_eval_cmd = (
                "{ "
                f"cd {REMOTE_ROOT} && PYTHONPATH={REMOTE_ROOT} python3 -u "
                f"pipeline/results/w34a_peak_frag_cross/eval_peak_frag_cross.py "
                f"--mode score-gpu --scope phase0 --ckpt {REMOTE_ROOT}/out/peak_frag_cross_best.pt "
                f"--dev04-dir {REMOTE_ROOT}/dev04_bundle --pack-dir {REMOTE_ROOT}/pack --out-dir {REMOTE_ROOT}/out "
                f"--workers 10 --batch-size 256 --use-amp "
                f"--phase0-min-enveda-mrr {args.phase0_min_enveda_mrr} "
                f"--phase0-max-rival-z {args.phase0_max_rival_z} "
                f"--phase0-max-shuf-mrr {args.phase0_max_shuf_mrr}; "
                "}"
            )
            sess.launch_detached(p0_eval_cmd, job_prefix=f"{REMOTE_ROOT}/jobs/p0_eval")
            sess.poll_remote_job(
                job_prefix=f"{REMOTE_ROOT}/jobs/p0_eval",
                timeout_seconds=timeouts["phase0_eval"],
                stall_timeout_seconds=600,
                poll_interval_seconds=20,
                allow_long_timeout=True,
                max_cu_budget=p0_cu_cap,
            )
            _safe_download(
                sess,
                [
                    (f"{REMOTE_ROOT}/out/eval_phase0_report.json", args.out_dir / "phase0" / "eval_phase0_report.json"),
                    (f"{REMOTE_ROOT}/out/dev04_scores_phase0.parquet", args.out_dir / "phase0" / "dev04_scores_phase0.parquet"),
                    (f"{REMOTE_ROOT}/out/metasci_scores_phase0.parquet", args.out_dir / "phase0" / "metasci_scores_phase0.parquet"),
                ],
            )

            p0_rep = json.loads((args.out_dir / "phase0" / "eval_phase0_report.json").read_text(encoding="utf-8"))
            if not p0_rep.get("phase0_gate", {}).get("passed", False):
                _log(f"PHASE-0 KILL-GATE FAILED -> stopping early to save CU! Report: {p0_rep.get('phase0_gate')}")
                return 0

            # 4. Full Training (Epochs phase0_epochs+1..total_epochs) resuming from cached CSR!
            full_cmd = (
                "{ "
                f"cd {REMOTE_ROOT} && PYTHONPATH={REMOTE_ROOT} python3 -u "
                f"pipeline/results/w34a_peak_frag_cross/train_peak_frag_cross.py "
                f"--pack-dir {REMOTE_ROOT}/pack --cache-dir {REMOTE_ROOT}/cache --out-dir {REMOTE_ROOT}/out "
                f"--resume {REMOTE_ROOT}/out/peak_frag_cross_last.pt "
                f"--start-epoch {args.phase0_epochs + 1} --epochs {args.total_epochs} --epoch-slates {args.epoch_slates} "
                f"--batch-slates {args.batch_slates} --lr {args.lr} --lambda-exp {args.lambda_exp} --workers 10 --use-amp; "
                "}"
            )
            sess.launch_detached(full_cmd, job_prefix=f"{REMOTE_ROOT}/jobs/train_full")
            sess.poll_remote_job(
                job_prefix=f"{REMOTE_ROOT}/jobs/train_full",
                timeout_seconds=timeouts["train_full"],
                stall_timeout_seconds=1200,
                poll_interval_seconds=30,
                allow_long_timeout=True,
                max_cu_budget=eff_cu_cap,
            )

            # Checkpoint-first download BEFORE full dev04 scoring!
            _safe_download(
                sess,
                [
                    (f"{REMOTE_ROOT}/out/peak_frag_cross_best.pt", args.out_dir / "full" / "peak_frag_cross_best.pt"),
                    (f"{REMOTE_ROOT}/out/peak_frag_cross_last.pt", args.out_dir / "full" / "peak_frag_cross_last.pt"),
                    (f"{REMOTE_ROOT}/out/peak_frag_cross_best.record.json", args.out_dir / "full" / "peak_frag_cross_best.record.json"),
                    (f"{REMOTE_ROOT}/out/train_summary.json", args.out_dir / "full" / "train_summary.json"),
                ],
            )

            # 5. Full dev04 (u16+u3) + MetaSci 499 + P3 + parity scoring
            full_eval_cmd = (
                "{ "
                f"cd {REMOTE_ROOT} && PYTHONPATH={REMOTE_ROOT} python3 -u "
                f"pipeline/results/w34a_peak_frag_cross/eval_peak_frag_cross.py "
                f"--mode score-gpu --scope full --ckpt {REMOTE_ROOT}/out/peak_frag_cross_best.pt "
                f"--dev04-dir {REMOTE_ROOT}/dev04_bundle --pack-dir {REMOTE_ROOT}/pack --out-dir {REMOTE_ROOT}/out "
                f"--workers 10 --batch-size 256 --use-amp; "
                "}"
            )
            sess.launch_detached(full_eval_cmd, job_prefix=f"{REMOTE_ROOT}/jobs/score_full")
            sess.poll_remote_job(
                job_prefix=f"{REMOTE_ROOT}/jobs/score_full",
                timeout_seconds=timeouts["score_full"],
                stall_timeout_seconds=900,
                poll_interval_seconds=20,
                allow_long_timeout=True,
                max_cu_budget=eff_cu_cap,
            )
            _safe_download(
                sess,
                [
                    (f"{REMOTE_ROOT}/out/eval_full_report.json", args.out_dir / "full" / "eval_full_report.json"),
                    (f"{REMOTE_ROOT}/out/dev04_scores_full.parquet", args.out_dir / "full" / "dev04_scores_full.parquet"),
                    (f"{REMOTE_ROOT}/out/metasci_scores_full.parquet", args.out_dir / "full" / "metasci_scores_full.parquet"),
                ],
            )
        finally:
            try:
                _safe_download(
                    sess,
                    [
                        (f"{REMOTE_ROOT}/out/peak_frag_cross_best.pt", args.out_dir / "salvage" / "peak_frag_cross_best.pt"),
                        (f"{REMOTE_ROOT}/out/peak_frag_cross_best.record.json", args.out_dir / "salvage" / "peak_frag_cross_best.record.json"),
                        (f"{REMOTE_ROOT}/out/train_summary.json", args.out_dir / "salvage" / "train_summary.json"),
                    ],
                )
            except Exception as exc:
                _log(f"[finally] Salvage skipped: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
