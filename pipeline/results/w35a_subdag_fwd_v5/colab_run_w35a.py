#!/usr/bin/env python3
"""Fail-closed Colab A100/L4 driver for Wave 35A (`SubDAG-512`, `-s w35a-subdag-v5`).

Strict Safety, Anti-Leakage & Budget Controls:
  - Named session `-s w35a-subdag-v5` with isolated `--config` (NEVER touches any other Colab VM!).
  - Fail-closed SHA-256 pin verification of ALL 3 inputs before upload (zero CASMI/NIST/truth):
      1. Verified 100% leak-free `w28a` Stage-1 pack (`260,388` mols / `1,401,088` real spectra,
         0 stored AND 0 recomputed RDKit IK14 overlap with `dev04`, `MetaSci ZS`, `final_slice_t1`).
      2. Verified `dev04_bundle` (`3,370` dev04 mols, `u16`, `u3`, `S_sel P1`).
      3. Verified `w30a` `phase2_pack` (`full_union_top25_pairs.parquet` + `up16_scans_dev23.parquet`).
  - Phase-0 Kill-Gate at Epoch 6 (`~22 min` A100 / `~60 min` L4):
      * `val_non_hyb >= 0.62`,
      * `Enveda 168 u16_hybrid MRR@25 >= 0.41`,
      * `P3 blind == 0.0` AND `P3 stereo == 0.0` (bit-exact tensors + deterministic CPU FP32),
      * `200`-row `GPU-vs-CPU parity r >= 0.9999`,
      * Official `pipeline/model_health.py` CLI `rc == 0` verified BOTH remotely AND locally!
    Stops IMMEDIATELY and releases VM if ANY gate fails!
  - If Phase-0 PASSES: resumes seamlessly with exact optimizer + `DeviceEMA` state for Ep 7..16 ->
    downloads Ep-16 checkpoint BEFORE scoring -> scores full `dev04_cube` (`u16 -> u3 -> S_sel P1`,
    `merge204060`, `sim_cache`) + `MetaSci 104` + `mass_vnp U3_B2_bio` (`37,089` pairs) -> downloads
    all outputs -> releases VM cleanly via `ColabSession.__exit__`!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import model_health as MH  # noqa: E402
from pipeline.colab_client import APPROX_CU_PER_HR, ColabSession  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

RES_DIR = ROOT / "pipeline" / "results" / "w35a_subdag_fwd_v5"
WORK_DIR = OUT / "w35a_subdag_fwd_v5"
DEFAULT_SESSION = "w35a-subdag-v5"
REMOTE_ROOT = "/content/w35a_subdag"

DEFAULT_STAGE1_PACK = Path("/home/dean/mass-spec-w28a-massformer-bidir-np/build/w28a_massformer_bidir_np/pack")
DEFAULT_DEV04_BUNDLE = Path("/home/dean/mass-spec-w18b-c2a-fiora-ik14-v2/build/w18b_c2a_fiora_ik14_v2/dev04_bundle")
DEFAULT_DEV04_TAR = Path("/home/dean/mass-spec/build/w18b_c2a_fiora_ik14_v2/dev04_bundle.tar")
DEFAULT_W30A_PACK = Path("/home/dean/mass-spec-w30a-u3-clean-np-rxns/build/w30a_u3_clean_np_rxns/phase2_pack")

# Pinned expected SHA-256 checksums for ALL 3 input packs (fail-closed pre-GPU verification!)
EXPECTED_STAGE1_PACK_SHA256S: dict[str, str] = {
    "molecules.parquet": "4864ae593800322361b2d6b5b710654b716c728ec93a1167f189d84cd2b0f6ce",
    "spectra.npz": "0affa18ef9cc0207fcaf4a8ea50900d33769cd598befdad04c7027b6c1cb0486",
    "metasci_zs.npz": "1758c9f0fa0145846cafbc76b2b01d6f53fe49469453f3e70f7db3dbd4208f80",
    "metasci_zs_molecules.parquet": "b582e48b9e385efbb753ee341b42a50c3f3d1d8c5f315448bf9312b6174a296f",
}
EXPECTED_DEV04_TAR_SHA256 = "824825dc8a25942417fd7c391e9a23a573f01fcb63003a203430da45b92484f7"
EXPECTED_W30A_PACK_SHA256S: dict[str, str] = {
    "full_union_top25_pairs.parquet": "88fe92e9ee785b2e354461953ec63c85d7ee1a122e2903e6d5c55e7d4d0d4c72",
    "up16_scans_dev23.parquet": "f11d79b3419ba73263220ee942f1b35b90d0f48d289268520835cb0120fb6aed",
}
EXPECTED_PHASE0_CKPT_SHA256 = "0d090e63e30ad09d083f8752c78db59624111dacef00b44b748fc4f068d4b31f"
RESUME_A100_TIMEOUTS: dict[str, int] = {
    "train_full": 5400,  # 276s CSR cache + 11 eps (Ep 6..16) x 364s (~71m expected on A100)
    "score_full": 3300,  # u16 -> mass_vnp -> u3 -> S_sel P1 -> MetaSci -> P3/parity (~25m expected, bs=96)
}
RESUME_L4_TIMEOUTS: dict[str, int] = {
    "train_full": 10800,
    "score_full": 5400,
}

COLAB_CODE_FILES: tuple[str, ...] = (
    "pipeline/__init__.py",
    "pipeline/model_health.py",
    "pipeline/fiora_g3/__init__.py",
    "pipeline/fiora_g3/chemistry.py",
    "pipeline/fiora_g3/model.py",
    "pipeline/fiora_g3/scoring.py",
    "pipeline/results/w35a_subdag_fwd_v5/__init__.py",
    "pipeline/results/w35a_subdag_fwd_v5/dag_chemistry.py",
    "pipeline/results/w35a_subdag_fwd_v5/model_subdag.py",
    "pipeline/results/w35a_subdag_fwd_v5/scoring_subdag.py",
    "pipeline/results/w35a_subdag_fwd_v5/train_subdag.py",
    "pipeline/results/w35a_subdag_fwd_v5/eval_subdag.py",
)

A100_TIMEOUTS: dict[str, int] = {
    "phase0_train": 2700,  # measured 276s CSR cache + 5 eps x ~330s (~32m expected on A100 at bs=160, 196k spec/ep)
    "phase0_eval": 600,    # 185-mol Enveda+TIMS + MetaSci 104 + 24s multi-threaded P3 + FP32/BF16 parity (~2.5m expected)
    "train_full": 3900,    # Ep 6..14 = 9 eps x ~330s (~50m expected on A100, cached CSR!)
    "score_full": 2500,    # u16 (1.44M sims) -> mass_vnp (+123k sims) -> u3 (0 sims) -> S_sel P1 -> P3 (~20-25m expected)
}
L4_TIMEOUTS: dict[str, int] = {
    "phase0_train": 5400,  # ~4m CSR cache + 5 eps (~55m expected on L4)
    "phase0_eval": 1200,   # ~5m expected on L4
    "train_full": 7200,    # Ep 6..14 = 9 eps (~85m expected on L4, cached CSR!)
    "score_full": 5400,    # ~45-55m expected on L4 with sparse-CSR parallel Numba merge + sim_cache!
}
STAGE_GRACE_S = 180
SETUP_OVERHEAD_S = 300
UPLOAD_OVERHEAD_S = 180
UNPACK_OVERHEAD_S = 150
DOWNLOAD_OVERHEAD_S = 240
A100_MAX_CU_CAP = 38.0  # worst-case 37.63 CU at conservative 12.0/hr (30.08 CU at 9.59/hr observed)
L4_MAX_CU_CAP = 18.0    # worst-case 15.77 CU at 2.73/hr


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_pinned_sha256s(base_dir: Path, expected: dict[str, str], label: str) -> dict[str, dict[str, Any]]:
    verified: dict[str, dict[str, Any]] = {}
    for fn, exp in expected.items():
        fp = base_dir / fn
        if not fp.is_file():
            raise FileNotFoundError(f"Missing pinned {label} file: {fp}")
        got = _sha256_file(fp)
        if got != exp:
            raise ValueError(f"Pinned SHA-256 mismatch for {label}/{fn}: got {got}, expected {exp}")
        verified[fn] = {"bytes": int(fp.stat().st_size), "sha256": got}
    return verified


def compute_worst_case_cu(timeouts: dict[str, int], cu_per_hr: float) -> dict[str, Any]:
    total_overhead = SETUP_OVERHEAD_S + UPLOAD_OVERHEAD_S + UNPACK_OVERHEAD_S + DOWNLOAD_OVERHEAD_S
    total_s = int(sum(timeouts.values()) + len(timeouts) * STAGE_GRACE_S + total_overhead)
    total_hr = total_s / 3600.0
    return {
        "stage_timeouts_s": dict(timeouts),
        "grace_per_stage_s": STAGE_GRACE_S,
        "setup_overhead_s": SETUP_OVERHEAD_S,
        "upload_overhead_s": UPLOAD_OVERHEAD_S,
        "unpack_overhead_s": UNPACK_OVERHEAD_S,
        "download_overhead_s": DOWNLOAD_OVERHEAD_S,
        "worst_case_total_seconds": total_s,
        "worst_case_total_hours": round(total_hr, 3),
        "cu_per_hr": cu_per_hr,
        "worst_case_cu": round(total_hr * cu_per_hr, 2),
    }


def run_local_model_health_cli(record_path: Path) -> int:
    if not record_path.is_file():
        return 1
    proc = subprocess.run(
        [sys.executable, "-I", str(ROOT / "pipeline" / "model_health.py"), str(record_path)],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        _log(f"Local model_health.py CLI FAILED on {record_path.name}: {(proc.stdout + ' ' + proc.stderr).strip()}")
        return int(proc.returncode)
    if MH.check_record(json.loads(record_path.read_text(encoding="utf-8"))):
        return 1
    return 0


def build_code_tar(tar_path: Path) -> Path:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w:gz") as tf:
        for rel in COLAB_CODE_FILES:
            p = ROOT / rel
            if not p.is_file():
                raise FileNotFoundError(f"Missing Colab code file: {p}")
            tf.add(p, arcname=rel)
    return tar_path


def build_pack_tar(pack_dir: Path, tar_path: Path) -> Path:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w:gz") as tf:
        for fn in EXPECTED_STAGE1_PACK_SHA256S:
            tf.add(pack_dir / fn, arcname=fn)
    return tar_path


def build_w30a_tar(w30a_dir: Path, tar_path: Path) -> Path:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w:gz") as tf:
        for fn in EXPECTED_W30A_PACK_SHA256S:
            tf.add(w30a_dir / fn, arcname=fn)
    return tar_path


def _safe_download(sess: ColabSession, pairs: list[tuple[str, Path]]) -> None:
    if not pairs:
        return
    remotes = [r for r, _ in pairs]
    existing: set[str] | None = None
    try:
        chk = f"import json, os; print(json.dumps([p for p in {remotes!r} if os.path.isfile(p)]))"
        out = sess.exec_python(chk, remote_timeout=20, local_timeout=30)
        for line in reversed((out or "").splitlines()):
            line = line.strip()
            if line.startswith("[") and line.endswith("]"):
                existing = set(json.loads(line))
                break
    except Exception:
        existing = None
    for remote, local in pairs:
        if existing is not None and remote not in existing:
            _log(f"[info] Remote file absent, skipping download: {remote}")
            continue
        local.parent.mkdir(parents=True, exist_ok=True)
        try:
            sess.download_file_chunked(remote, local)
        except Exception as exc:
            _log(f"[warn] Download skipped/failed for {remote}: {exc}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fail-closed Colab A100/L4 driver for Wave 35A SubDAG-512.")
    ap.add_argument("--dry-run", action="store_true", help="Verify pins, build tarballs, write launch plan (0.0 CU).")
    ap.add_argument("--launch", action="store_true", help="Allocate Colab GPU and run Phase-0 -> Full.")
    ap.add_argument("--resume-from-phase0", type=Path, default=None, help="Warm-start Ep 6..16 + full scoring from pinned local Phase-0 checkpoint.")
    ap.add_argument("--eval-batch-size", type=int, default=96)
    ap.add_argument("-s", "--session", default=DEFAULT_SESSION)
    ap.add_argument("--gpus", default="A100,L4")
    ap.add_argument("--pack-dir", type=Path, default=DEFAULT_STAGE1_PACK)
    ap.add_argument("--dev04-tar", type=Path, default=DEFAULT_DEV04_TAR)
    ap.add_argument("--w30a-dir", type=Path, default=DEFAULT_W30A_PACK)
    ap.add_argument("--out-dir", type=Path, default=WORK_DIR / "colab_out")
    ap.add_argument("--phase0-epochs", type=int, default=5)
    ap.add_argument("--total-epochs", type=int, default=14)
    ap.add_argument("--epoch-spectra", type=int, default=196608)
    ap.add_argument("--batch-size", type=int, default=160)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--na-k-weight", type=float, default=1.8)
    ap.add_argument("--gt500-weight", type=float, default=1.5)
    ap.add_argument("--phase0-min-val-non", type=float, default=0.62)
    ap.add_argument("--phase0-min-enveda-mrr", type=float, default=0.41)
    args = ap.parse_args(argv)

    if not args.dry_run and not args.launch:
        ap.error("Specify either --dry-run (0.0 CU) or --launch.")

    # Fail-closed SHA-256 verification of ALL 3 inputs before building tarballs
    s1_verified = verify_pinned_sha256s(args.pack_dir, EXPECTED_STAGE1_PACK_SHA256S, "stage1_pack")
    if not args.dev04_tar.is_file():
        raise FileNotFoundError(f"Missing dev04_bundle.tar: {args.dev04_tar}")
    got_dev_sha = _sha256_file(args.dev04_tar)
    if got_dev_sha != EXPECTED_DEV04_TAR_SHA256:
        raise ValueError(f"Pinned SHA-256 mismatch for dev04_bundle.tar: got {got_dev_sha}")
    w30a_verified = verify_pinned_sha256s(args.w30a_dir, EXPECTED_W30A_PACK_SHA256S, "w30a_phase2_pack")

    code_tar = WORK_DIR / "w35a_subdag_code.tar.gz"
    pack_tar = WORK_DIR / "w35a_subdag_s1_pack.tar.gz"
    w30a_tar = WORK_DIR / "w35a_subdag_w30a_pack.tar.gz"
    build_code_tar(code_tar)
    if not pack_tar.is_file():
        _log(f"Compressing Stage-1 pack -> {pack_tar} ...")
        build_pack_tar(args.pack_dir, pack_tar)
    if not w30a_tar.is_file():
        _log(f"Compressing w30a mass_vnp pack -> {w30a_tar} ...")
        build_w30a_tar(args.w30a_dir, w30a_tar)

    is_resume = args.resume_from_phase0 is not None
    p0_ckpt_info: dict[str, Any] | None = None
    if is_resume:
        assert args.resume_from_phase0 is not None
        if not args.resume_from_phase0.is_file():
            raise FileNotFoundError(f"Missing Phase-0 checkpoint: {args.resume_from_phase0}")
        got_p0_sha = _sha256_file(args.resume_from_phase0)
        if got_p0_sha != EXPECTED_PHASE0_CKPT_SHA256:
            raise ValueError(f"Pinned SHA-256 mismatch for Phase-0 ckpt: got {got_p0_sha}, expected {EXPECTED_PHASE0_CKPT_SHA256}")
        p0_ckpt_info = {"bytes": int(args.resume_from_phase0.stat().st_size), "sha256": got_p0_sha}

    a100_to = RESUME_A100_TIMEOUTS if is_resume else A100_TIMEOUTS
    l4_to = RESUME_L4_TIMEOUTS if is_resume else L4_TIMEOUTS
    a100_b = compute_worst_case_cu(a100_to, float(APPROX_CU_PER_HR["A100"]))
    l4_b = compute_worst_case_cu(l4_to, float(APPROX_CU_PER_HR["L4"]))
    assert a100_b["worst_case_cu"] <= A100_MAX_CU_CAP, f"A100 worst-case {a100_b['worst_case_cu']} > {A100_MAX_CU_CAP}"
    assert l4_b["worst_case_cu"] <= L4_MAX_CU_CAP, f"L4 worst-case {l4_b['worst_case_cu']} > {L4_MAX_CU_CAP}"

    uploads = [
        {"local": str(code_tar), "remote": f"{REMOTE_ROOT}/code.tar.gz", "bytes": int(code_tar.stat().st_size), "sha256": _sha256_file(code_tar)},
        {"local": str(pack_tar), "remote": f"{REMOTE_ROOT}/s1_pack.tar.gz", "bytes": int(pack_tar.stat().st_size), "sha256": _sha256_file(pack_tar)},
        {"local": str(args.dev04_tar), "remote": f"{REMOTE_ROOT}/dev04_bundle.tar", "bytes": int(args.dev04_tar.stat().st_size), "sha256": got_dev_sha},
        {"local": str(w30a_tar), "remote": f"{REMOTE_ROOT}/w30a_pack.tar.gz", "bytes": int(w30a_tar.stat().st_size), "sha256": _sha256_file(w30a_tar)},
    ]
    if is_resume and args.resume_from_phase0 is not None and p0_ckpt_info is not None:
        uploads.append({
            "local": str(args.resume_from_phase0),
            "remote": f"{REMOTE_ROOT}/phase0_init.pt",
            "bytes": p0_ckpt_info["bytes"],
            "sha256": p0_ckpt_info["sha256"],
        })
    total_upload_mb = round(sum(u["bytes"] for u in uploads) / (1024**2), 2)

    pinned_inputs: dict[str, Any] = {
        "stage1_pack": s1_verified,
        "dev04_bundle_tar": {"bytes": int(args.dev04_tar.stat().st_size), "sha256": got_dev_sha},
        "w30a_phase2_pack": w30a_verified,
    }
    if p0_ckpt_info is not None:
        pinned_inputs["phase0_ckpt"] = p0_ckpt_info

    plan = {
        "schema_version": "w35a_subdag_colab_launch_plan/v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "session": args.session,
        "gpus": args.gpus,
        "dry_run": bool(args.dry_run),
        "resume_from_phase0": is_resume,
        "casmi_files_read": 0,
        "pinned_inputs": pinned_inputs,
        "uploads": uploads,
        "total_upload_mb": total_upload_mb,
        "training_hyperparams": {
            "phase0_epochs": args.phase0_epochs,
            "total_epochs": args.total_epochs,
            "epoch_spectra": args.epoch_spectra,
            "batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
            "lr": args.lr,
            "e180_frac": 0.22,
            "na_k_weight": args.na_k_weight,
            "gt500_weight": args.gt500_weight,
            "null_ce_policy": "merge204060",
        },
        "phase0_kill_gate": {
            "epoch": args.phase0_epochs,
            "min_val_non_hyb": args.phase0_min_val_non,
            "min_enveda_u16_hybrid_mrr25": args.phase0_min_enveda_mrr,
            "require_p3_blind_zero": True,
            "require_p3_stereo_zero": True,
            "require_gpu_cpu_parity_r_ge_09999": True,
            "require_model_health_cli_pass_fail_closed": True,
        },
        "cu_budget": {
            "A100": {**a100_b, "observed_959_cu": round(a100_b["worst_case_total_hours"] * 9.59, 2), "expected_phase0_cu": 3.5, "expected_full_cu": 12.0, "approved_cap_cu": A100_MAX_CU_CAP},
            "L4": {**l4_b, "expected_phase0_cu": 2.8, "expected_full_cu": 8.5, "approved_cap_cu": L4_MAX_CU_CAP},
        },
        "colab_cu_spent": 0.0,
    }
    plan_p = RES_DIR / "colab_launch_plan.json"
    plan_p.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    _log(
        f"Wrote {plan_p.name} | upload={total_upload_mb} MB | "
        f"A100 worst-case={a100_b['worst_case_cu']} CU (cap {A100_MAX_CU_CAP}, obs959={plan['cu_budget']['A100']['observed_959_cu']}) | "
        f"L4 worst-case={l4_b['worst_case_cu']} CU (cap {L4_MAX_CU_CAP})"
    )
    if args.dry_run:
        _log("DRY-RUN COMPLETE (0.0 CU spent, zero network calls).")
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()]
    ledger_path = args.out_dir / "cu_ledger.jsonl"
    init_cap = A100_MAX_CU_CAP if any(g.upper() in ("A100", "H100") for g in gpu_list) else L4_MAX_CU_CAP

    with ColabSession(
        session=args.session,
        out_dir=args.out_dir,
        gpus=gpu_list,
        max_cu_budget=init_cap,
        ledger_path=ledger_path,
    ) as sess:
        is_a100 = (sess.allocated_gpu or "").upper() in ("A100", "H100")
        timeouts = a100_to if is_a100 else l4_to
        eff_cap = A100_MAX_CU_CAP if is_a100 else L4_MAX_CU_CAP
        sess.max_cu_budget = eff_cap
        p0_cap = round(0.45 * eff_cap, 2)
        _log(f"Allocated GPU={sess.allocated_gpu} on -s {sess.session} (resume={is_resume}, cap={eff_cap} CU)")

        setup_py = f"""
import importlib.util, os, subprocess, sys, torch
for sub in ("s1_pack", "dev04_bundle", "w30a_pack", "out", "jobs"):
    os.makedirs({REMOTE_ROOT!r} + "/" + sub, exist_ok=True)
print("PY:", sys.version.split()[0], "TORCH:", torch.__version__, "CUDA:", torch.cuda.is_available(), "CPUS:", os.cpu_count(), flush=True)
need = [pkg for pkg, imp in [("rdkit", "rdkit"), ("pyarrow", "pyarrow"), ("scipy", "scipy"), ("numba", "numba")] if importlib.util.find_spec(imp) is None]
if need:
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"pip install failed: {{r.stderr}}")
import rdkit, pyarrow, scipy, numba
print("DEPS_OK rdkit=", rdkit.__version__, "numba=", numba.__version__, flush=True)
"""
        sess.exec_python(setup_py, remote_timeout=240, local_timeout=300)
        for u in uploads:
            sess.upload_file_chunked(Path(u["local"]), u["remote"])
        unpack_py = f"""
import os, tarfile
with tarfile.open({REMOTE_ROOT!r} + "/code.tar.gz", "r:gz") as tf:
    tf.extractall({REMOTE_ROOT!r})
with tarfile.open({REMOTE_ROOT!r} + "/s1_pack.tar.gz", "r:gz") as tf:
    tf.extractall({REMOTE_ROOT!r} + "/s1_pack")
with tarfile.open({REMOTE_ROOT!r} + "/dev04_bundle.tar", "r:") as tf:
    tf.extractall({REMOTE_ROOT!r} + "/dev04_bundle")
with tarfile.open({REMOTE_ROOT!r} + "/w30a_pack.tar.gz", "r:gz") as tf:
    tf.extractall({REMOTE_ROOT!r} + "/w30a_pack")
for fn in ("s1_pack.tar.gz", "dev04_bundle.tar", "w30a_pack.tar.gz"):
    p = {REMOTE_ROOT!r} + "/" + fn
    if os.path.exists(p):
        os.remove(p)
req = [
    "pipeline/results/w35a_subdag_fwd_v5/train_subdag.py",
    "pipeline/results/w35a_subdag_fwd_v5/eval_subdag.py",
    "pipeline/model_health.py",
    "s1_pack/molecules.parquet",
    "s1_pack/spectra.npz",
    "dev04_bundle/molecules.parquet",
    "dev04_bundle/candidates.parquet",
    "dev04_bundle/queries_up_to_16_spectra.parquet",
    "w30a_pack/full_union_top25_pairs.parquet",
    "w30a_pack/up16_scans_dev23.parquet",
]
missing = [r for r in req if not os.path.isfile({REMOTE_ROOT!r} + "/" + r)]
if missing:
    raise FileNotFoundError(f"Unpack verification failed; missing: {{missing}}")
print("UNPACK_OK verified", len(req), "required files", flush=True)
"""
        sess.exec_python(unpack_py, remote_timeout=180, local_timeout=240)

        full_completed = False
        try:
            if not is_resume:
                # 1. Phase-0 Training (Ep 1..phase0_epochs, zero-pickle /tmp graph cache!)
                p0_cmd = (
                    "{ "
                    f"cd {REMOTE_ROOT} && PYTHONPATH={REMOTE_ROOT} python3 -u "
                    f"pipeline/results/w35a_subdag_fwd_v5/train_subdag.py "
                    f"--pack-dir {REMOTE_ROOT}/s1_pack --out-dir {REMOTE_ROOT}/out "
                    f"--graph-cache /tmp/subdag_s1_graphs.npz "
                    f"--start-epoch 1 --epochs {args.phase0_epochs} --total-epochs {args.total_epochs} "
                    f"--epoch-spectra {args.epoch_spectra} --batch-size {args.batch_size} "
                    f"--lr {args.lr} --na-k-weight {args.na_k_weight} --gt500-weight {args.gt500_weight} "
                    f"--workers 12 --use-amp; "
                    "}"
                )
                sess.launch_detached(p0_cmd, job_prefix=f"{REMOTE_ROOT}/jobs/p0_train")
                sess.poll_remote_job(
                    job_prefix=f"{REMOTE_ROOT}/jobs/p0_train",
                    timeout_seconds=timeouts["phase0_train"],
                    stall_timeout_seconds=1200,
                    poll_interval_seconds=30,
                    allow_long_timeout=True,
                    max_cu_budget=p0_cap,
                )

                # Checkpoint-first download right after Phase-0 train + local model_health CLI check!
                p0_dir = args.out_dir / "phase0"
                _safe_download(
                    sess,
                    [
                        (f"{REMOTE_ROOT}/out/subdag_best.pt", p0_dir / "subdag_best.pt"),
                        (f"{REMOTE_ROOT}/out/subdag_best.record.json", p0_dir / "subdag_best.record.json"),
                        (f"{REMOTE_ROOT}/out/train_summary.json", p0_dir / "train_summary.json"),
                    ],
                )
                local_p0_health_rc = run_local_model_health_cli(p0_dir / "subdag_best.record.json")

                # 2. Phase-0 Evaluation (Enveda 168 + TIMS Bench 17 + MetaSci 104 + P3 + 200-row parity)
                p0_eval_cmd = (
                    "{ "
                    f"cd {REMOTE_ROOT} && PYTHONPATH={REMOTE_ROOT} python3 -u "
                    f"pipeline/results/w35a_subdag_fwd_v5/eval_subdag.py "
                    f"--scope phase0 --ckpt {REMOTE_ROOT}/out/subdag_best.pt "
                    f"--dev04-dir {REMOTE_ROOT}/dev04_bundle --pack-dir {REMOTE_ROOT}/s1_pack "
                    f"--out-dir {REMOTE_ROOT}/out --workers 12 --batch-size {args.eval_batch_size} --use-amp "
                    f"--phase0-min-val-non {args.phase0_min_val_non} --phase0-min-enveda-mrr {args.phase0_min_enveda_mrr}; "
                    "}"
                )
                sess.launch_detached(p0_eval_cmd, job_prefix=f"{REMOTE_ROOT}/jobs/p0_eval")
                sess.poll_remote_job(
                    job_prefix=f"{REMOTE_ROOT}/jobs/p0_eval",
                    timeout_seconds=timeouts["phase0_eval"],
                    stall_timeout_seconds=600,
                    poll_interval_seconds=20,
                    allow_long_timeout=True,
                    max_cu_budget=p0_cap,
                )
                _safe_download(
                    sess,
                    [
                        (f"{REMOTE_ROOT}/out/eval_phase0_report.json", p0_dir / "eval_phase0_report.json"),
                        (f"{REMOTE_ROOT}/out/dev04_scores_phase0.parquet", p0_dir / "dev04_scores_phase0.parquet"),
                    ],
                )

                p0_rep = json.loads((p0_dir / "eval_phase0_report.json").read_text(encoding="utf-8"))
                gate_ok = bool(p0_rep.get("phase0_gate", {}).get("passed", False)) and (local_p0_health_rc == 0)
                if not gate_ok:
                    _log(f"PHASE-0 KILL-GATE FAILED (local_health_rc={local_p0_health_rc}) -> stopping early! Gate: {p0_rep.get('phase0_gate')}")
                    full_completed = True  # Phase-0 checkpoint & report already downloaded to p0_dir
                    return 0
                _log(f"PHASE-0 KILL-GATE PASSED -> continuing seamlessly to Ep {args.phase0_epochs+1}..{args.total_epochs}!")

            # 3. Full Training (Ep 6..16: warm-start from pinned Phase-0 EMA ckpt OR seamless resume!)
            resume_ckpt_remote = f"{REMOTE_ROOT}/phase0_init.pt" if is_resume else f"{REMOTE_ROOT}/out/subdag_last.pt"
            warm_flag = "--warm-start " if is_resume else ""
            full_cmd = (
                "{ "
                f"cd {REMOTE_ROOT} && PYTHONPATH={REMOTE_ROOT} python3 -u "
                f"pipeline/results/w35a_subdag_fwd_v5/train_subdag.py "
                f"--pack-dir {REMOTE_ROOT}/s1_pack --out-dir {REMOTE_ROOT}/out "
                f"--graph-cache /tmp/subdag_s1_graphs.npz "
                f"--resume {resume_ckpt_remote} {warm_flag}"
                f"--start-epoch {args.phase0_epochs + 1} --epochs {args.total_epochs} --total-epochs {args.total_epochs} "
                f"--epoch-spectra {args.epoch_spectra} --batch-size {args.batch_size} "
                f"--lr {args.lr} --na-k-weight {args.na_k_weight} --gt500-weight {args.gt500_weight} "
                f"--workers 12 --use-amp; "
                "}"
            )
            sess.launch_detached(full_cmd, job_prefix=f"{REMOTE_ROOT}/jobs/train_full")
            sess.poll_remote_job(
                job_prefix=f"{REMOTE_ROOT}/jobs/train_full",
                timeout_seconds=timeouts["train_full"],
                stall_timeout_seconds=1200,
                poll_interval_seconds=30,
                allow_long_timeout=True,
                max_cu_budget=eff_cap,
            )

            # Checkpoint-first download BEFORE full dev04 + mass_vnp scoring, plus FAIL-CLOSED health gate!
            full_dir = args.out_dir / "full"
            _safe_download(
                sess,
                [
                    (f"{REMOTE_ROOT}/out/subdag_best.pt", full_dir / "subdag_best.pt"),
                    (f"{REMOTE_ROOT}/out/subdag_last.pt", full_dir / "subdag_last.pt"),
                    (f"{REMOTE_ROOT}/out/subdag_best.record.json", full_dir / "subdag_best.record.json"),
                    (f"{REMOTE_ROOT}/out/train_summary.json", full_dir / "train_summary.json"),
                ],
            )
            local_full_health_rc = run_local_model_health_cli(full_dir / "subdag_best.record.json")
            if local_full_health_rc != 0:
                full_completed = True  # Ep-16 checkpoints already downloaded to full_dir
                raise RuntimeError(
                    f"FAIL-CLOSED: Ep-16 local pipeline/model_health.py CLI FAILED (rc={local_full_health_rc}); aborting score_full."
                )

            # 4. Full dev04_cube (u16 -> mass_vnp -> u3 -> S_sel P1) + MetaSci 104 + P3 + FP32/BF16 parity!
            full_eval_cmd = (
                "{ "
                f"cd {REMOTE_ROOT} && PYTHONPATH={REMOTE_ROOT} python3 -u "
                f"pipeline/results/w35a_subdag_fwd_v5/eval_subdag.py "
                f"--scope full --ckpt {REMOTE_ROOT}/out/subdag_best.pt "
                f"--dev04-dir {REMOTE_ROOT}/dev04_bundle --pack-dir {REMOTE_ROOT}/s1_pack "
                f"--w30a-pairs {REMOTE_ROOT}/w30a_pack/full_union_top25_pairs.parquet "
                f"--w30a-scans {REMOTE_ROOT}/w30a_pack/up16_scans_dev23.parquet "
                f"--out-dir {REMOTE_ROOT}/out --workers 12 --batch-size {args.eval_batch_size} --use-amp; "
                "}"
            )
            sess.launch_detached(full_eval_cmd, job_prefix=f"{REMOTE_ROOT}/jobs/score_full")
            sess.poll_remote_job(
                job_prefix=f"{REMOTE_ROOT}/jobs/score_full",
                timeout_seconds=timeouts["score_full"],
                stall_timeout_seconds=900,
                poll_interval_seconds=20,
                allow_long_timeout=True,
                max_cu_budget=eff_cap,
            )
            _safe_download(
                sess,
                [
                    (f"{REMOTE_ROOT}/out/eval_full_report.json", full_dir / "eval_full_report.json"),
                    (f"{REMOTE_ROOT}/out/dev04_scores_full.parquet", full_dir / "dev04_scores_full.parquet"),
                    (f"{REMOTE_ROOT}/out/s_sel_p1_null_scores.parquet", full_dir / "s_sel_p1_null_scores.parquet"),
                    (f"{REMOTE_ROOT}/out/mass_vnp_subdag_scores.parquet", full_dir / "mass_vnp_subdag_scores.parquet"),
                ],
            )
            full_completed = True
        finally:
            if not full_completed:
                try:
                    salv = args.out_dir / "salvage"
                    _safe_download(
                        sess,
                        [
                            (f"{REMOTE_ROOT}/out/subdag_best.pt", salv / "subdag_best.pt"),
                            (f"{REMOTE_ROOT}/out/subdag_best.record.json", salv / "subdag_best.record.json"),
                            (f"{REMOTE_ROOT}/out/train_summary.json", salv / "train_summary.json"),
                            (f"{REMOTE_ROOT}/out/dev04_scores_full.parquet", salv / "dev04_scores_full.parquet"),
                            (f"{REMOTE_ROOT}/out/mass_vnp_subdag_scores.parquet", salv / "mass_vnp_subdag_scores.parquet"),
                        ],
                    )
                except Exception as exc:
                    _log(f"[finally] Salvage skipped: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
