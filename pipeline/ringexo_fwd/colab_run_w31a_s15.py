"""Fail-closed single-session Colab GPU driver for Wave 31A Phase-2 (`RingExo-416` Stage-1.5 + `mass_vnp`).

Session: `-s w31a-ringexo-s15` (`--gpus A100,L4`, primary `A100` ~65-95 min / 30.0 CU cap, `L4` fallback ~175 min / 13.0 CU cap).

Pipeline:
  1. Fail-closed local SHA-256 verification of ALL inputs BEFORE any GPU allocation:
       - `ringexo_v4_resume.pt` (Ep 16, carries exact `ema_state_dict` + `ep0` `init_snap`)
       - `ringexo_v4_best.pt` & `ringexo_v4_best.record.json` (Ep 16 reference)
       - Verified leak-free W28A Stage-1 pack (`molecules.parquet`, `spectra.npz`, `metasci_zs.*`)
       - `dev04_bundle` (all 6 pinned parquets; `casmi_files_read == 0`)
       - `w30a` `phase2_pack` (`full_union_top25_pairs.parquet`, `up16_scans_dev23.parquet`;
         `casmi_files_read == 0`, `final_slice_t1_overlap == 0`, `truth_columns_in_tarball == 0`)
  2. Stage-1.5 Cosine Tail (`Ep 17..24`, 8 epochs, `256k`/ep, `lr = 1.5e-4 -> 2e-6`,
     `slow_emb_lr_mult = 10.0`, `cond_mlp_lr_mult = 3.0`, `2.5x` `[M+Na]+/[M+K]+`,
     `1.5x` `>500 Da`, `1.5x` `[M+CH2O2-H]-`, `e180_frac = 0.22 <= 0.25`):
       - Periodic 15-min checkpoint sync + immediate checkpoint-first download BEFORE eval
       - Official local `pipeline/model_health.py` CLI check on BOTH incremental (`ep16->ep24`)
         AND full-trajectory (`ep0->ep24`) `.record.json` files!
  3. Single-Process Combined Scoring (`infer.py score-s15-all`, sharing `264k` `graph_cache` +
     `sim_cache` in RAM, zero pickle, `null_ce_policy=merge204060`, `n_proc=12`):
       - Full `dev04_cube` (`3,370` mols, `334,208` rows `up_to_16` + `up_to_3` + `S_sel P1`)
       - Deterministic CPU FP32 `P3` (`p3_blind == 0.0`, `p3_stereo == 0.0`), `MetaSci 104`,
         and `200`-row GPU-vs-CPU parity
       - `mass_vnp U3_B2_bio` (`31,261` virtual pairs + `~116,652` exact-query-aligned `dev_2_3`
         DB shortlist anchors: exact reuse of identical-query `dev04` rows + live GPU scoring
         on all differing queries) outputting ALL 4 exact metrics (`ringexo_s15_hybrid`,
         `ringexo_s15_nl_hybrid`, `ringexo_s15_entropy`, `ringexo_s15_cosine`).
  4. Salvage all checkpoints, records, parquets, and JSON reports in `try / finally` and
     always release `-s w31a-ringexo-s15` cleanly (`ColabSession.__exit__`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import model_health as MH  # noqa: E402
from pipeline.colab_client import APPROX_CU_PER_HR, ColabSession  # noqa: E402
from pipeline.ringexo_fwd.colab_run import (  # noqa: E402
    DEFAULT_VERIFIED_BUNDLE,
    DEFAULT_VERIFIED_PACK,
    PINNED_DEV04_BUNDLE_FILES,
    _safe_download_files,
    _sha256_file,
    verify_dev04_bundle,
    verify_stage1_pack,
)

DEFAULT_SESSION_S15 = "w31a-ringexo-s15"
DEFAULT_EP16_RESUME = ROOT / "build" / "w31a_ringexo_fwd_v4" / "colab_out" / "full" / "ringexo_v4_resume.pt"
DEFAULT_EP16_BEST = ROOT / "build" / "w31a_ringexo_fwd_v4" / "colab_out" / "full" / "ringexo_v4_best.pt"
DEFAULT_EP16_RECORD = ROOT / "pipeline" / "results" / "w31a_ringexo_fwd_v4" / "ringexo_v4_best.record.json"
DEFAULT_W30A_PHASE2_PACK = Path("/home/dean/mass-spec-w30a-u3-clean-np-rxns/build/w30a_u3_clean_np_rxns/phase2_pack")
DEFAULT_S15_OUT = ROOT / "build" / "w31a_ringexo_fwd_v4" / "colab_out_s15"
DEFAULT_S15_PLAN = ROOT / "pipeline" / "results" / "w31a_ringexo_fwd_v4" / "colab_launch_plan_s15.json"
REMOTE_ROOT = "/content/ringexo_s15"

# Fail-closed pinned SHA-256 checksums for ALL inputs
EXPECTED_EP16_RESUME_SHA256 = "324c09284a2affd690c29bc25b777d9b05a4affd018d4ca2aecd10672bbcbe4c"
EXPECTED_EP16_BEST_SHA256 = "dd1c76bfa76051abfd807b83b669d6ea1bf145777c59453c4fbb33a4ec4fc74c"
EXPECTED_EP16_RECORD_SHA256 = "73d17d87d4b3df49f437df824f696c7917ab714ab7370db2763c423497d7a4d9"
EXPECTED_S15_BEST_SHA256 = "97de5bbe1acc7343d11ff70d2fc781f341530f94130e4b28fdadfff7d53c7a75"
EXPECTED_S15_DEV04_SCORES_SHA256 = "857b683d5605c3e4e32a8b90f8b1e551f6ecef991b78862ab2d5075549f552e8"

EXPECTED_STAGE1_PACK_SHA256S: dict[str, str] = {
    "molecules.parquet": "4864ae593800322361b2d6b5b710654b716c728ec93a1167f189d84cd2b0f6ce",
    "spectra.npz": "0affa18ef9cc0207fcaf4a8ea50900d33769cd598befdad04c7027b6c1cb0486",
    "metasci_zs.npz": "1758c9f0fa0145846cafbc76b2b01d6f53fe49469453f3e70f7db3dbd4208f80",
    "metasci_zs_molecules.parquet": "b582e48b9e385efbb753ee341b42a50c3f3d1d8c5f315448bf9312b6174a296f",
}

EXPECTED_W30A_PACK_SHA256S: dict[str, str] = {
    "full_union_top25_pairs.parquet": "88fe92e9ee785b2e354461953ec63c85d7ee1a122e2903e6d5c55e7d4d0d4c72",
    "up16_scans_dev23.parquet": "f11d79b3419ba73263220ee942f1b35b90d0f48d289268520835cb0120fb6aed",
}

# Calibrated per-stage timeouts (Option a: keep full 256k/ep for max accuracy):
# - A100 (bs=192): ~300-480s/ep * 8 + ~180s precompute -> 5,100s train timeout; combined score-s15-all ~20-35 min -> 2,700s.
# - L4 (bs=144):   ~850s/ep * 8 + ~205s precompute -> 8,400s train timeout; combined score-s15-all ~55 min -> 5,400s.
A100_S15_TIMEOUTS: dict[str, int] = {
    "s15_train": 5100,
    "s15_score_all": 2700,
}
L4_S15_TIMEOUTS: dict[str, int] = {
    "s15_train": 8400,
    "s15_score_all": 5400,
}
STAGE_GRACE_SECONDS = 180
SETUP_TRANSFER_BUFFER_SECONDS = 600

A100_CU_PER_HR_CLIENT = float(APPROX_CU_PER_HR["A100"])   # 12.0 CU/hr conservative
A100_CU_PER_HR_LEDGER = 11.34                             # observed A100 ledger rate
A100_CU_PER_HR_OBSERVED = 9.59                            # observed lower-bound rate
L4_CU_PER_HR_CLIENT = float(APPROX_CU_PER_HR["L4"])       # 2.73 CU/hr

A100_S15_MAX_CU = 30.0   # >= 29.20 CU worst-case at 12.0 CU/hr (27.59 CU at 11.34 ledger rate)
L4_S15_MAX_CU = 13.0     # >= 11.19 CU worst-case at 2.73 CU/hr (safe margin)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _guard_no_casmi(path: Path) -> Path:
    s = str(path).lower()
    for bad in ("casmi", "sealed_1_3", "final_slice_t1"):
        if bad in s:
            raise PermissionError(f"STRICT LOCK: refused path {path}")
    return path


def _make_tar_files(src_dir: Path, tar_path: Path, files: list[str]) -> Path:
    src_dir = _guard_no_casmi(Path(src_dir))
    tar_path = Path(tar_path)
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tar_path.with_suffix(tar_path.suffix + ".tmp")
    with tarfile.open(tmp, "w") as tf:
        for fname in files:
            fp = src_dir / fname
            if not fp.is_file():
                continue
            tf.add(fp, arcname=fname)
    os.replace(tmp, tar_path)
    _log(f"Tarred {len(files)} file(s) from {src_dir.name} -> {tar_path.name} ({tar_path.stat().st_size / 1e6:.1f} MB)")
    return tar_path


def verify_pinned_sha256s(base_dir: Path, expected: dict[str, str], label: str) -> dict[str, dict[str, Any]]:
    base_dir = _guard_no_casmi(Path(base_dir))
    verified: dict[str, dict[str, Any]] = {}
    for fname, exp_sha in expected.items():
        fp = base_dir / fname
        if not fp.is_file():
            raise FileNotFoundError(f"Missing pinned {label} file: {fp}")
        got_sha = _sha256_file(fp)
        if got_sha != exp_sha:
            raise ValueError(f"Pinned SHA-256 mismatch for {label}/{fname}: got {got_sha}, expected {exp_sha}")
        verified[fname] = {"bytes": int(fp.stat().st_size), "sha256": got_sha}
    return verified


def verify_w30a_phase2_pack(w30a_dir: Path) -> dict[str, Any]:
    """Fail-closed verification of `w30a` `phase2_pack` (zero CASMI / zero truth / zero final_slice)."""
    w30a_dir = _guard_no_casmi(Path(w30a_dir))
    man_p = w30a_dir / "pack_manifest.json"
    if not man_p.is_file():
        raise FileNotFoundError(f"Missing w30a pack_manifest.json: {man_p}")
    man = json.loads(man_p.read_text(encoding="utf-8"))
    if int(man.get("casmi_files_read", -1)) != 0:
        raise ValueError(f"w30a pack reports casmi_files_read={man.get('casmi_files_read')}")
    if int(man.get("final_slice_t1_overlap", -1)) != 0:
        raise ValueError(f"w30a pack reports final_slice_t1_overlap={man.get('final_slice_t1_overlap')}")
    if int(man.get("truth_columns_in_tarball", -1)) != 0:
        raise ValueError(f"w30a pack reports truth_columns_in_tarball={man.get('truth_columns_in_tarball')}")
    pinned = verify_pinned_sha256s(w30a_dir, EXPECTED_W30A_PACK_SHA256S, "w30a_phase2_pack")
    return {
        "w30a_pack_dir": str(w30a_dir),
        "schema_version": man.get("schema_version"),
        "casmi_files_read": 0,
        "final_slice_t1_overlap": 0,
        "truth_columns_in_tarball": 0,
        "files": pinned,
    }


def compute_s15_worst_case_cu(timeouts: dict[str, int], cu_per_hr: float) -> dict[str, Any]:
    raw_s = sum(int(v) for v in timeouts.values())
    grace_s = len(timeouts) * STAGE_GRACE_SECONDS + SETUP_TRANSFER_BUFFER_SECONDS
    tot_s = raw_s + grace_s
    return {
        "stage_timeouts_s": dict(timeouts),
        "raw_stage_seconds": raw_s,
        "grace_and_transfer_buffer_seconds": grace_s,
        "worst_case_seconds": tot_s,
        "cu_per_hr": float(cu_per_hr),
        "worst_case_cu": round((tot_s / 3600.0) * float(cu_per_hr), 2),
    }


def _git_head_sha() -> str | None:
    try:
        r = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else None
    except Exception:
        return None


def build_s15_code_tar(out_tar: Path) -> tuple[Path, dict[str, str]]:
    """Tar `pipeline/ringexo_fwd/` + `pipeline/model_health.py` cleanly and verify member SHA-256s."""
    out_tar = Path(out_tar)
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    files = [
        ROOT / "pipeline" / "__init__.py",
        ROOT / "pipeline" / "model_health.py",
        ROOT / "pipeline" / "ringexo_fwd" / "__init__.py",
        ROOT / "pipeline" / "ringexo_fwd" / "featurizer.py",
        ROOT / "pipeline" / "ringexo_fwd" / "model.py",
        ROOT / "pipeline" / "ringexo_fwd" / "loss.py",
        ROOT / "pipeline" / "ringexo_fwd" / "dataset.py",
        ROOT / "pipeline" / "ringexo_fwd" / "train.py",
        ROOT / "pipeline" / "ringexo_fwd" / "train_s15.py",
        ROOT / "pipeline" / "ringexo_fwd" / "infer.py",
    ]
    file_shas: dict[str, str] = {}
    tmp = out_tar.with_suffix(".tar.gz.tmp")
    with tarfile.open(tmp, "w:gz") as tf:
        for f in files:
            if not f.is_file():
                raise FileNotFoundError(f"Missing required code file: {f}")
            rel = str(f.relative_to(ROOT))
            file_shas[rel] = _sha256_file(f)
            tf.add(f, arcname=rel)
    # Fail-closed verify every archived member matches source SHA-256 before atomic promote
    with tarfile.open(tmp, "r:gz") as tf:
        members = {m.name: m for m in tf.getmembers() if m.isfile()}
        if set(members.keys()) != set(file_shas.keys()):
            raise ValueError(f"Code tarball member mismatch: {sorted(members.keys())} vs {sorted(file_shas.keys())}")
        for rel, exp_sha in file_shas.items():
            ef = tf.extractfile(members[rel])
            assert ef is not None
            got_sha = hashlib.sha256(ef.read()).hexdigest()
            if got_sha != exp_sha:
                raise ValueError(f"Tarball content SHA-256 mismatch for {rel}: {got_sha} != {exp_sha}")
    os.replace(tmp, out_tar)
    _log(f"Built & verified Stage-1.5 code tarball {out_tar.name} ({out_tar.stat().st_size / 1024:.1f} KB, {len(files)} files)")
    return out_tar, file_shas


def run_local_model_health_cli(record_path: Path) -> int:
    """Run official `pipeline/model_health.py` CLI locally on a downloaded `.record.json` (fail-closed)."""
    if not record_path.is_file():
        return 1
    proc = subprocess.run(
        [sys.executable, "-I", str(ROOT / "pipeline" / "model_health.py"), str(record_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        _log(f"Local model_health.py FAILED on {record_path.name}: {(proc.stdout + ' ' + proc.stderr).strip()}")
        return int(proc.returncode)
    if MH.check_record(json.loads(record_path.read_text(encoding="utf-8"))):
        return 1
    return 0


def build_s15_launch_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Fail-closed verification of EVERY input SHA-256 and emit honest Stage-1.5 launch plan (`0.0 CU`)."""
    out_dir = Path(args.out_dir)
    init_resume = _guard_no_casmi(Path(args.init_resume))
    ep16_best = _guard_no_casmi(Path(args.ep16_best))
    ep16_record = _guard_no_casmi(Path(args.ep16_record))

    for p, exp_sha, label in [
        (init_resume, args.expected_resume_sha256, "init_resume_ep16"),
        (ep16_best, args.expected_best_sha256, "ep16_best_ckpt"),
        (ep16_record, args.expected_record_sha256, "ep16_best_record"),
    ]:
        if not p.is_file():
            raise FileNotFoundError(f"Missing required {label}: {p}")
        got = _sha256_file(p)
        if exp_sha and got != exp_sha:
            raise ValueError(f"SHA-256 mismatch for {label} ({p.name}): got {got}, expected {exp_sha}")

    # Verify resume checkpoint loads cleanly with weights_only=True and carries exact ep0 init_snap
    import torch

    ck = torch.load(init_resume, map_location="cpu", weights_only=True)
    if "ema_state_dict" not in ck or "init_snap" not in ck:
        raise ValueError(f"{init_resume} must contain both 'ema_state_dict' and 'init_snap'!")
    ep_prev = int((ck.get("meta") or {}).get("epoch", 0))
    if ep_prev != 16:
        raise ValueError(f"Expected Ep-16 resume checkpoint, got epoch={ep_prev}")

    code_tar, code_file_shas = build_s15_code_tar(out_dir / "ringexo_s15_code.tar.gz")
    pack_info = verify_stage1_pack(Path(args.pack_dir), verify_sha256=True)
    pack_pinned = verify_pinned_sha256s(Path(args.pack_dir), EXPECTED_STAGE1_PACK_SHA256S, "stage1_pack")

    bundle_dir = _guard_no_casmi(Path(args.bundle_dir))
    bundle_info = verify_dev04_bundle(bundle_dir, verify_sha256=True)
    bundle_pinned = bundle_info["files"]

    w30a_info = verify_w30a_phase2_pack(Path(args.w30a_pack_dir))

    a100_wc = compute_s15_worst_case_cu(A100_S15_TIMEOUTS, A100_CU_PER_HR_CLIENT)
    a100_wc_ledger = compute_s15_worst_case_cu(A100_S15_TIMEOUTS, A100_CU_PER_HR_LEDGER)
    a100_wc_obs = compute_s15_worst_case_cu(A100_S15_TIMEOUTS, A100_CU_PER_HR_OBSERVED)
    l4_wc = compute_s15_worst_case_cu(L4_S15_TIMEOUTS, L4_CU_PER_HR_CLIENT)

    if a100_wc["worst_case_cu"] > float(args.a100_max_cu) + 1e-6:
        raise ValueError(
            f"A100 max_cu={args.a100_max_cu} < timeout-derived worst-case {a100_wc['worst_case_cu']} CU!"
        )
    if l4_wc["worst_case_cu"] > float(args.l4_max_cu) + 1e-6:
        raise ValueError(
            f"L4 max_cu={args.l4_max_cu} < timeout-derived worst-case {l4_wc['worst_case_cu']} CU!"
        )

    plan = {
        "schema_version": "w31a_s15_launch_plan/v1",
        "session": args.session,
        "gpus": [g.strip() for g in args.gpus.split(",") if g.strip()],
        "casmi_files_read": 0,
        "sealed_1_3_read": 0,
        "final_slice_t1_overlap": 0,
        "code_tarball": {
            "path": str(code_tar),
            "bytes": int(code_tar.stat().st_size),
            "sha256": _sha256_file(code_tar),
            "git_head": _git_head_sha(),
            "member_sha256s": code_file_shas,
        },
        "init_ep16": {
            "resume_path": str(init_resume),
            "resume_bytes": int(init_resume.stat().st_size),
            "resume_sha256": _sha256_file(init_resume),
            "best_path": str(ep16_best),
            "best_sha256": _sha256_file(ep16_best),
            "record_path": str(ep16_record),
            "record_sha256": _sha256_file(ep16_record),
            "prev_epoch": ep_prev,
            "has_exact_ep0_init_snap": True,
        },
        "stage1_pack": {
            "pack_dir": str(args.pack_dir),
            "counts": pack_info.get("counts"),
            "pinned_files": pack_pinned,
        },
        "dev04_bundle": {
            "bundle_dir": str(bundle_dir),
            "pinned_files": bundle_pinned,
        },
        "w30a_phase2_pack": w30a_info,
        "stage15_config": {
            "epochs": int(args.epochs),
            "target_epochs": f"{ep_prev + 1}..{ep_prev + int(args.epochs)}",
            "max_epoch_samples": int(args.max_epoch_samples),
            "a100_batch_size": int(args.a100_batch_size),
            "l4_batch_size": int(args.l4_batch_size),
            "lr": float(args.lr),
            "min_lr": float(args.min_lr),
            "slow_emb_lr_mult": float(args.slow_emb_lr_mult),
            "cond_mlp_lr_mult": float(args.cond_mlp_lr_mult),
            "ema_decay": float(args.ema_decay),
            "e180_frac": float(args.e180_frac),
            "nak_weight": float(args.nak_weight),
            "heavy_weight": float(args.heavy_weight),
            "formate_weight": float(args.formate_weight),
            "fwd_weight": float(args.fwd_weight),
            "nl_weight": float(args.nl_weight),
            "n_proc": int(args.n_proc),
            "eval_null_ce_policy": str(args.null_ce_policy),
            "a100_eval_batch_size": int(args.a100_eval_batch_size),
            "l4_eval_batch_size": int(args.l4_eval_batch_size),
            "deterministic_cpu_fp32_p3": True,
            "single_process_shared_graph_and_sim_cache": True,
            "score_mass_vnp_u3b2_and_dev23_db": True,
        },
        "cu_budget": {
            "a100_expected_wall_min": "65-95",
            "a100_expected_cu": "12.0-18.0",
            "a100_approved_max_cu": float(args.a100_max_cu),
            "a100_worst_case_conservative_12cu_hr": a100_wc,
            "a100_worst_case_ledger_1134cu_hr": a100_wc_ledger,
            "a100_worst_case_observed_959cu_hr": a100_wc_obs,
            "l4_expected_wall_min": "165-185",
            "l4_expected_cu": "7.5-9.0",
            "l4_approved_max_cu": float(args.l4_max_cu),
            "l4_worst_case_273cu_hr": l4_wc,
        },
    }
    return plan


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fail-closed Colab GPU driver for Wave 31A Stage-1.5 + mass_vnp.")
    ap.add_argument("--session", type=str, default=DEFAULT_SESSION_S15)
    ap.add_argument("--gpus", type=str, default="A100,L4")
    ap.add_argument("--init-resume", type=Path, default=DEFAULT_EP16_RESUME)
    ap.add_argument("--ep16-best", type=Path, default=DEFAULT_EP16_BEST)
    ap.add_argument("--ep16-record", type=Path, default=DEFAULT_EP16_RECORD)
    ap.add_argument("--expected-resume-sha256", type=str, default=EXPECTED_EP16_RESUME_SHA256)
    ap.add_argument("--expected-best-sha256", type=str, default=EXPECTED_EP16_BEST_SHA256)
    ap.add_argument("--expected-record-sha256", type=str, default=EXPECTED_EP16_RECORD_SHA256)
    ap.add_argument("--pack-dir", type=Path, default=DEFAULT_VERIFIED_PACK)
    ap.add_argument("--bundle-dir", type=Path, default=DEFAULT_VERIFIED_BUNDLE)
    ap.add_argument("--w30a-pack-dir", type=Path, default=DEFAULT_W30A_PHASE2_PACK)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_S15_OUT)
    ap.add_argument("--plan-out", type=Path, default=DEFAULT_S15_PLAN)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--max-epoch-samples", type=int, default=256000)
    ap.add_argument("--a100-batch-size", type=int, default=192)
    ap.add_argument("--l4-batch-size", type=int, default=144)
    ap.add_argument("--a100-eval-batch-size", type=int, default=96)
    ap.add_argument("--l4-eval-batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--min-lr", type=float, default=2.0e-6)
    ap.add_argument("--slow-emb-lr-mult", type=float, default=10.0)
    ap.add_argument("--cond-mlp-lr-mult", type=float, default=3.0)
    ap.add_argument("--ema-decay", type=float, default=0.998)
    ap.add_argument("--e180-frac", type=float, default=0.22)
    ap.add_argument("--nak-weight", type=float, default=2.5)
    ap.add_argument("--heavy-weight", type=float, default=1.5)
    ap.add_argument("--formate-weight", type=float, default=1.5)
    ap.add_argument("--fwd-weight", type=float, default=0.70)
    ap.add_argument("--nl-weight", type=float, default=0.30)
    ap.add_argument("--n-proc", type=int, default=12)
    ap.add_argument("--null-ce-policy", type=str, default="merge204060")
    ap.add_argument("--a100-max-cu", type=float, default=A100_S15_MAX_CU)
    ap.add_argument("--l4-max-cu", type=float, default=L4_S15_MAX_CU)
    ap.add_argument("--score-vnp-only", action="store_true", help="Score mass_vnp U3_B2_bio + 18 differing dev_2_3 DB queries only using saved Stage-1.5 best ckpt & dev04_scores_full_s15.parquet (~0.4-0.5 CU on L4).")
    ap.add_argument("--s15-best-ckpt", type=Path, default=DEFAULT_S15_OUT / "stage15" / "ringexo_v4_s15_best.pt")
    ap.add_argument("--s15-dev04-scores", type=Path, default=DEFAULT_S15_OUT / "stage15" / "dev04_scores_full_s15.parquet")
    ap.add_argument("--dry-run", action="store_true", help="Verify all SHA-256s and emit launch plan (0.0 CU).")
    args = ap.parse_args(argv)

    if args.score_vnp_only:
        out_dir = Path(args.out_dir)
        vnp_local = out_dir / "mass_vnp"
        vnp_local.mkdir(parents=True, exist_ok=True)
        s15_ckpt = _guard_no_casmi(Path(args.s15_best_ckpt))
        s15_dev04 = _guard_no_casmi(Path(args.s15_dev04_scores))
        if not s15_ckpt.is_file() or _sha256_file(s15_ckpt) != EXPECTED_S15_BEST_SHA256:
            raise ValueError(f"Fail-closed SHA-256 mismatch on s15_best_ckpt: {s15_ckpt}")
        if not s15_dev04.is_file() or _sha256_file(s15_dev04) != EXPECTED_S15_DEV04_SCORES_SHA256:
            raise ValueError(f"Fail-closed SHA-256 mismatch on s15_dev04_scores: {s15_dev04}")
        code_tar, _ = build_s15_code_tar(out_dir / "ringexo_s15_code.tar.gz")
        verify_dev04_bundle(Path(args.bundle_dir), verify_sha256=True)
        verify_w30a_phase2_pack(Path(args.w30a_pack_dir))
        w30a_tar = _make_tar_files(
            Path(args.w30a_pack_dir),
            out_dir / "w30a_vnp_pack.tar",
            files=[*EXPECTED_W30A_PACK_SHA256S.keys(), "pack_manifest.json"],
        )
        gpus = tuple(g.strip() for g in args.gpus.split(",") if g.strip())
        vnp_timeout_s = 2400
        vnp_max_cu = 8.0 if any(g.upper() in ("A100", "H100") for g in gpus) else 2.5
        if args.dry_run:
            _log(f"score-vnp-only DRY-RUN OK (gpus={gpus}, timeout={vnp_timeout_s}s, max_cu={vnp_max_cu})")
            return 0

        salvage_vnp = [
            (f"{REMOTE_ROOT}/eval_vnp/top25_U3_B2_bio_ringexo_s15_dev23.parquet", vnp_local / "top25_U3_B2_bio_ringexo_s15_dev23.parquet"),
            (f"{REMOTE_ROOT}/eval_vnp/dev23_db_shortlist_ringexo_s15.parquet", vnp_local / "dev23_db_shortlist_ringexo_s15.parquet"),
            (f"{REMOTE_ROOT}/eval_vnp/mass_vnp_s15_report.json", vnp_local / "mass_vnp_s15_report.json"),
        ]
        with ColabSession(
            args.session,
            out_dir / "colab_meta_vnp",
            gpus=gpus,
            alloc_timeout=300,
            max_cu_budget=vnp_max_cu,
            ledger_path=out_dir / "cu_ledger_vnp.jsonl",
            ledger_extra={"experiment": "w31a_ringexo_fwd_v4_s15_vnp"},
            log=_log,
        ) as sess:
            is_a100 = (sess.allocated_gpu or "").upper() in ("A100", "H100")
            eff_eval_bs = int(args.a100_eval_batch_size if is_a100 else args.l4_eval_batch_size)
            eff_cu = 8.0 if is_a100 else 2.5
            _log(f"Allocated GPU={sess.allocated_gpu} on -s {sess.session} for score-vnp-only (eval_bs={eff_eval_bs}, timeout={vnp_timeout_s}s, max_cu={eff_cu})")
            try:
                setup_py = (
                    "import importlib.util, os, subprocess, sys, torch\n"
                    f"for d in ['{REMOTE_ROOT}/bundle','{REMOTE_ROOT}/w30a','{REMOTE_ROOT}/ckpt','{REMOTE_ROOT}/eval_dev04','{REMOTE_ROOT}/eval_vnp','{REMOTE_ROOT}/jobs']:\n"
                    "    os.makedirs(d, exist_ok=True)\n"
                    "print('PY:', sys.version.split()[0], 'TORCH:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'CPUS:', os.cpu_count(), flush=True)\n"
                    "need = [pkg for pkg, imp in [('rdkit','rdkit'),('numba','numba'),('pyarrow','pyarrow'),('scipy','scipy')] if importlib.util.find_spec(imp) is None]\n"
                    "if need:\n"
                    "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *need])\n"
                    "import rdkit, numba; print('DEPS_OK rdkit=', rdkit.__version__, 'numba=', numba.__version__, flush=True)\n"
                )
                r_setup = sess.exec_python(setup_py, remote_timeout=240, local_timeout=300)
                for ln in (r_setup.stdout or "").splitlines():
                    _log(f"[setup] {ln}")
                sess.upload_file_chunked(code_tar, f"{REMOTE_ROOT}/code.tar.gz")
                sess.upload_file_chunked(w30a_tar, f"{REMOTE_ROOT}/w30a_vnp_pack.tar")
                sess.upload_file_chunked(s15_ckpt, f"{REMOTE_ROOT}/ckpt/ringexo_v4_s15_best.pt")
                sess.upload_file_chunked(s15_dev04, f"{REMOTE_ROOT}/eval_dev04/dev04_scores_full_s15.parquet")
                sess.upload_file_chunked(Path(args.bundle_dir) / "candidates.parquet", f"{REMOTE_ROOT}/bundle/candidates.parquet")
                sess.upload_file_chunked(Path(args.bundle_dir) / "queries_up_to_16_spectra.parquet", f"{REMOTE_ROOT}/bundle/queries_up_to_16_spectra.parquet")
                unpack_py = (
                    "import os, tarfile\n"
                    f"with tarfile.open('{REMOTE_ROOT}/code.tar.gz', 'r:gz') as tf: tf.extractall('{REMOTE_ROOT}')\n"
                    f"with tarfile.open('{REMOTE_ROOT}/w30a_vnp_pack.tar', 'r:') as tf: tf.extractall('{REMOTE_ROOT}/w30a')\n"
                    f"os.remove('{REMOTE_ROOT}/w30a_vnp_pack.tar')\n"
                    "print('UNPACK_OK', flush=True)\n"
                )
                sess.exec_python(unpack_py, remote_timeout=90, local_timeout=120)
                vnp_cmd = (
                    "{ "
                    f"cd {REMOTE_ROOT} && "
                    f"python3 -u pipeline/ringexo_fwd/infer.py score-vnp "
                    f"--ckpt {REMOTE_ROOT}/ckpt/ringexo_v4_s15_best.pt "
                    f"--pairs {REMOTE_ROOT}/w30a/full_union_top25_pairs.parquet "
                    f"--scans {REMOTE_ROOT}/w30a/up16_scans_dev23.parquet "
                    f"--out {REMOTE_ROOT}/eval_vnp "
                    f"--db-candidates {REMOTE_ROOT}/bundle/candidates.parquet "
                    f"--dev04-scores {REMOTE_ROOT}/eval_dev04/dev04_scores_full_s15.parquet "
                    f"--dev04-queries {REMOTE_ROOT}/bundle/queries_up_to_16_spectra.parquet "
                    f"--batch-size {eff_eval_bs} --n-proc {args.n_proc} --null-ce-policy {args.null_ce_policy}; "
                    "}"
                )
                _log(f"Launching infer.py score-vnp (eval_bs={eff_eval_bs}, timeout={vnp_timeout_s}s)...")
                sess.launch_detached(vnp_cmd, job_prefix=f"{REMOTE_ROOT}/jobs/s15_score_vnp")
                sess.poll_remote_job(
                    job_prefix=f"{REMOTE_ROOT}/jobs/s15_score_vnp",
                    timeout_seconds=vnp_timeout_s,
                    stall_timeout_seconds=900,
                    poll_interval_seconds=20,
                    allow_long_timeout=False,
                    max_cu_budget=eff_cu,
                )
                _log("score-vnp completed cleanly!")
            finally:
                _log("Downloading mass_vnp U3_B2_bio parquets and report...")
                _safe_download_files(sess, salvage_vnp)
        return 0

    plan = build_s15_launch_plan(args)
    if args.plan_out:
        args.plan_out.parent.mkdir(parents=True, exist_ok=True)
        args.plan_out.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _log(f"Wrote verified Stage-1.5 launch plan to {args.plan_out}")
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0

    out_dir = Path(args.out_dir)
    s15_local = out_dir / "stage15"
    vnp_local = out_dir / "mass_vnp"
    s15_local.mkdir(parents=True, exist_ok=True)
    vnp_local.mkdir(parents=True, exist_ok=True)

    code_tar = Path(plan["code_tarball"]["path"])
    if _sha256_file(code_tar) != plan["code_tarball"]["sha256"]:
        raise ValueError(f"Code tarball changed unexpectedly before upload: {code_tar}")
    bundle_tar = _make_tar_files(
        Path(args.bundle_dir),
        out_dir / "dev04_bundle.tar",
        files=[*PINNED_DEV04_BUNDLE_FILES.keys(), "bundle_info.json"],
    )
    w30a_tar = _make_tar_files(
        Path(args.w30a_pack_dir),
        out_dir / "w30a_vnp_pack.tar",
        files=[*EXPECTED_W30A_PACK_SHA256S.keys(), "pack_manifest.json"],
    )

    gpus = tuple(g.strip() for g in args.gpus.split(",") if g.strip())
    cu_ledger = out_dir / "cu_ledger_s15.jsonl"
    colab_meta = out_dir / "colab_meta"

    salvage_list: list[tuple[str, Path]] = [
        (f"{REMOTE_ROOT}/ckpt/ringexo_v4_s15_best.pt", s15_local / "ringexo_v4_s15_best.pt"),
        (f"{REMOTE_ROOT}/ckpt/ringexo_v4_s15_best.record.json", s15_local / "ringexo_v4_s15_best.record.json"),
        (f"{REMOTE_ROOT}/ckpt/ringexo_v4_s15_best_ep0_to_ep24.record.json", s15_local / "ringexo_v4_s15_best_ep0_to_ep24.record.json"),
        (f"{REMOTE_ROOT}/ckpt/ringexo_v4_s15_last.pt", s15_local / "ringexo_v4_s15_last.pt"),
        (f"{REMOTE_ROOT}/ckpt/ringexo_v4_s15_last.record.json", s15_local / "ringexo_v4_s15_last.record.json"),
        (f"{REMOTE_ROOT}/ckpt/ringexo_v4_s15_last_ep0_to_ep24.record.json", s15_local / "ringexo_v4_s15_last_ep0_to_ep24.record.json"),
        (f"{REMOTE_ROOT}/ckpt/ringexo_v4_s15_resume.pt", s15_local / "ringexo_v4_s15_resume.pt"),
        (f"{REMOTE_ROOT}/ckpt/train_summary_s15.json", s15_local / "train_summary_s15.json"),
        (f"{REMOTE_ROOT}/eval_dev04/dev04_scores_full_s15.parquet", s15_local / "dev04_scores_full_s15.parquet"),
        (f"{REMOTE_ROOT}/eval_dev04/s_sel_p1_null_scores_s15.parquet", s15_local / "s_sel_p1_null_scores_s15.parquet"),
        (f"{REMOTE_ROOT}/eval_dev04/eval_full_report_s15.json", s15_local / "eval_full_report_s15.json"),
        (f"{REMOTE_ROOT}/eval_vnp/top25_U3_B2_bio_ringexo_s15_dev23.parquet", vnp_local / "top25_U3_B2_bio_ringexo_s15_dev23.parquet"),
        (f"{REMOTE_ROOT}/eval_vnp/dev23_db_shortlist_ringexo_s15.parquet", vnp_local / "dev23_db_shortlist_ringexo_s15.parquet"),
        (f"{REMOTE_ROOT}/eval_vnp/mass_vnp_s15_report.json", vnp_local / "mass_vnp_s15_report.json"),
    ]

    init_max_cu = (
        min(float(args.a100_max_cu), A100_S15_MAX_CU)
        if any(g.upper() in ("A100", "H100") for g in gpus)
        else min(float(args.l4_max_cu), L4_S15_MAX_CU)
    )
    with ColabSession(
        args.session,
        colab_meta,
        gpus=gpus,
        alloc_timeout=300,
        max_cu_budget=init_max_cu,
        ledger_path=cu_ledger,
        ledger_extra={"experiment": "w31a_ringexo_fwd_v4_s15"},
        log=_log,
    ) as sess:
        is_a100 = (sess.allocated_gpu or "").upper() in ("A100", "H100")
        eff_bs = int(args.a100_batch_size if is_a100 else args.l4_batch_size)
        eff_eval_bs = int(args.a100_eval_batch_size if is_a100 else args.l4_eval_batch_size)
        eff_max_cu = min(float(args.a100_max_cu), A100_S15_MAX_CU) if is_a100 else min(float(args.l4_max_cu), L4_S15_MAX_CU)
        timeouts = A100_S15_TIMEOUTS if is_a100 else L4_S15_TIMEOUTS
        _log(
            f"Allocated GPU={sess.allocated_gpu} on -s {sess.session} "
            f"(train_bs={eff_bs}, eval_bs={eff_eval_bs}, max_cu={eff_max_cu}, timeouts={timeouts})"
        )

        try:
            setup_py = (
                "import importlib.util, os, subprocess, sys, torch\n"
                f"for d in ['{REMOTE_ROOT}/pack','{REMOTE_ROOT}/bundle','{REMOTE_ROOT}/w30a','{REMOTE_ROOT}/init','{REMOTE_ROOT}/ckpt','{REMOTE_ROOT}/eval_dev04','{REMOTE_ROOT}/eval_vnp','{REMOTE_ROOT}/jobs']:\n"
                "    os.makedirs(d, exist_ok=True)\n"
                "print('PY:', sys.version.split()[0], 'TORCH:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'CPUS:', os.cpu_count(), flush=True)\n"
                "if torch.cuda.is_available():\n"
                "    p = torch.cuda.get_device_properties(0)\n"
                "    print(f'GPU: {p.name} ({p.total_memory/1e9:.1f} GB), bf16={torch.cuda.is_bf16_supported()}', flush=True)\n"
                "need = [pkg for pkg, imp in [('rdkit','rdkit'),('numba','numba'),('pyarrow','pyarrow'),('scipy','scipy')] if importlib.util.find_spec(imp) is None]\n"
                "if need:\n"
                "    r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *need], capture_output=True, text=True)\n"
                "    if r.returncode != 0:\n"
                "        raise RuntimeError(f'pip install failed: {r.stderr}')\n"
                "import rdkit, numba, pyarrow, scipy\n"
                "print('DEPS_OK rdkit=', rdkit.__version__, 'numba=', numba.__version__, flush=True)\n"
            )
            r_setup = sess.exec_python(setup_py, remote_timeout=240, local_timeout=300)
            for ln in (r_setup.stdout or "").splitlines():
                _log(f"[setup] {ln}")

            _log("Uploading code tarball, Stage-1 pack, dev04_bundle, w30a phase2_pack, and Ep-16 resume ckpt...")
            sess.upload_file_chunked(code_tar, f"{REMOTE_ROOT}/code.tar.gz")
            if (Path(args.pack_dir) / "manifest.json").is_file():
                sess.upload_file_chunked(Path(args.pack_dir) / "manifest.json", f"{REMOTE_ROOT}/pack/manifest.json")
            sess.upload_file_chunked(Path(args.pack_dir) / "molecules.parquet", f"{REMOTE_ROOT}/pack/molecules.parquet")
            sess.upload_file_chunked(Path(args.pack_dir) / "spectra.npz", f"{REMOTE_ROOT}/pack/spectra.npz")
            sess.upload_file_chunked(Path(args.pack_dir) / "metasci_zs.npz", f"{REMOTE_ROOT}/pack/metasci_zs.npz")
            sess.upload_file_chunked(Path(args.pack_dir) / "metasci_zs_molecules.parquet", f"{REMOTE_ROOT}/pack/metasci_zs_molecules.parquet")
            sess.upload_file_chunked(bundle_tar, f"{REMOTE_ROOT}/dev04_bundle.tar")
            sess.upload_file_chunked(w30a_tar, f"{REMOTE_ROOT}/w30a_vnp_pack.tar")
            sess.upload_file_chunked(Path(args.init_resume), f"{REMOTE_ROOT}/init/ringexo_v4_resume.pt")
            sess.upload_file_chunked(Path(args.ep16_record), f"{REMOTE_ROOT}/init/ringexo_v4_best.record.json")

            unpack_py = (
                "import os, tarfile\n"
                f"with tarfile.open('{REMOTE_ROOT}/code.tar.gz', 'r:gz') as tf:\n"
                f"    tf.extractall('{REMOTE_ROOT}')\n"
                f"with tarfile.open('{REMOTE_ROOT}/dev04_bundle.tar', 'r:') as tf:\n"
                f"    tf.extractall('{REMOTE_ROOT}/bundle')\n"
                f"with tarfile.open('{REMOTE_ROOT}/w30a_vnp_pack.tar', 'r:') as tf:\n"
                f"    tf.extractall('{REMOTE_ROOT}/w30a')\n"
                f"os.remove('{REMOTE_ROOT}/dev04_bundle.tar')\n"
                f"os.remove('{REMOTE_ROOT}/w30a_vnp_pack.tar')\n"
                "print('UNPACK_OK', flush=True)\n"
            )
            r_unpack = sess.exec_python(unpack_py, remote_timeout=120, local_timeout=180)
            for ln in (r_unpack.stdout or "").splitlines():
                _log(f"[unpack] {ln}")

            # ---- Step A: Stage-1.5 Cosine Tail (Ep 17..24) ----
            train_cmd = (
                "{ "
                f"cd {REMOTE_ROOT} && "
                f"python3 -u pipeline/ringexo_fwd/train_s15.py "
                f"--pack {REMOTE_ROOT}/pack "
                f"--init-ckpt {REMOTE_ROOT}/init/ringexo_v4_resume.pt "
                f"--ep16-record {REMOTE_ROOT}/init/ringexo_v4_best.record.json "
                f"--out {REMOTE_ROOT}/ckpt "
                f"--epochs {args.epochs} "
                f"--batch-size {eff_bs} "
                f"--lr {args.lr} "
                f"--min-lr {args.min_lr} "
                f"--slow-emb-lr-mult {args.slow_emb_lr_mult} "
                f"--cond-mlp-lr-mult {args.cond_mlp_lr_mult} "
                f"--ema-decay {args.ema_decay} "
                f"--e180-frac {args.e180_frac} "
                f"--nak-weight {args.nak_weight} "
                f"--heavy-weight {args.heavy_weight} "
                f"--formate-weight {args.formate_weight} "
                f"--fwd-weight {args.fwd_weight} "
                f"--nl-weight {args.nl_weight} "
                f"--max-epoch-samples {args.max_epoch_samples} "
                f"--n-proc {args.n_proc} --num-workers 4; "
                "}"
            )
            _log(f"Launching Stage-1.5 training (Ep 17..{16 + args.epochs}, timeout={timeouts['s15_train']}s)...")
            sess.launch_detached(train_cmd, job_prefix=f"{REMOTE_ROOT}/jobs/s15_train")
            try:
                sess.poll_remote_job(
                    job_prefix=f"{REMOTE_ROOT}/jobs/s15_train",
                    timeout_seconds=timeouts["s15_train"],
                    stall_timeout_seconds=1200,
                    poll_interval_seconds=45,
                    allow_long_timeout=True,
                    max_cu_budget=eff_max_cu,
                    sync_checkpoints_during_poll=True,
                    checkpoint_sync_interval_seconds=900,
                    checkpoint_sync_paths=[
                        (f"{REMOTE_ROOT}/ckpt/ringexo_v4_s15_best.pt", s15_local / "ringexo_v4_s15_best.pt"),
                        (f"{REMOTE_ROOT}/ckpt/ringexo_v4_s15_best.record.json", s15_local / "ringexo_v4_s15_best.record.json"),
                        (f"{REMOTE_ROOT}/ckpt/ringexo_v4_s15_best_ep0_to_ep24.record.json", s15_local / "ringexo_v4_s15_best_ep0_to_ep24.record.json"),
                        (f"{REMOTE_ROOT}/ckpt/ringexo_v4_s15_resume.pt", s15_local / "ringexo_v4_s15_resume.pt"),
                        (f"{REMOTE_ROOT}/ckpt/train_summary_s15.json", s15_local / "train_summary_s15.json"),
                    ],
                )
            finally:
                _log("Downloading Stage-1.5 checkpoints & dual model_health records BEFORE scoring...")
                _safe_download_files(
                    sess,
                    [
                        (f"{REMOTE_ROOT}/ckpt/ringexo_v4_s15_best.pt", s15_local / "ringexo_v4_s15_best.pt"),
                        (f"{REMOTE_ROOT}/ckpt/ringexo_v4_s15_best.record.json", s15_local / "ringexo_v4_s15_best.record.json"),
                        (f"{REMOTE_ROOT}/ckpt/ringexo_v4_s15_best_ep0_to_ep24.record.json", s15_local / "ringexo_v4_s15_best_ep0_to_ep24.record.json"),
                        (f"{REMOTE_ROOT}/ckpt/ringexo_v4_s15_last.pt", s15_local / "ringexo_v4_s15_last.pt"),
                        (f"{REMOTE_ROOT}/ckpt/ringexo_v4_s15_last.record.json", s15_local / "ringexo_v4_s15_last.record.json"),
                        (f"{REMOTE_ROOT}/ckpt/ringexo_v4_s15_last_ep0_to_ep24.record.json", s15_local / "ringexo_v4_s15_last_ep0_to_ep24.record.json"),
                        (f"{REMOTE_ROOT}/ckpt/ringexo_v4_s15_resume.pt", s15_local / "ringexo_v4_s15_resume.pt"),
                        (f"{REMOTE_ROOT}/ckpt/train_summary_s15.json", s15_local / "train_summary_s15.json"),
                    ],
                )

            rc_inc_best = run_local_model_health_cli(s15_local / "ringexo_v4_s15_best.record.json")
            rc_full_best = run_local_model_health_cli(s15_local / "ringexo_v4_s15_best_ep0_to_ep24.record.json")
            rc_inc_last = run_local_model_health_cli(s15_local / "ringexo_v4_s15_last.record.json")
            rc_full_last = run_local_model_health_cli(s15_local / "ringexo_v4_s15_last_ep0_to_ep24.record.json")
            _log(
                f"Local official model_health.py CLI: best(inc={rc_inc_best}, full={rc_full_best}), "
                f"last(inc={rc_inc_last}, full={rc_full_last})"
            )
            if rc_full_best != 0 or rc_inc_best != 0:
                raise RuntimeError(
                    f"Fail-closed stop BEFORE scoring: official model_health.py failed on best ckpt "
                    f"(rc_inc_best={rc_inc_best}, rc_full_best={rc_full_best}, "
                    f"rc_inc_last={rc_inc_last}, rc_full_last={rc_full_last})!"
                )

            # ---- Step B: Single-process dev04_full + mass_vnp U3_B2_bio + dev_2_3 DB anchors ----
            score_cmd = (
                "{ "
                f"cd {REMOTE_ROOT} && "
                f"python3 -u pipeline/ringexo_fwd/infer.py score-s15-all "
                f"--ckpt {REMOTE_ROOT}/ckpt/ringexo_v4_s15_best.pt "
                f"--bundle {REMOTE_ROOT}/bundle "
                f"--pairs {REMOTE_ROOT}/w30a/full_union_top25_pairs.parquet "
                f"--scans {REMOTE_ROOT}/w30a/up16_scans_dev23.parquet "
                f"--out-dev04 {REMOTE_ROOT}/eval_dev04 "
                f"--out-vnp {REMOTE_ROOT}/eval_vnp "
                f"--metasci-dir {REMOTE_ROOT}/pack "
                f"--batch-size {eff_eval_bs} "
                f"--n-proc {args.n_proc} "
                f"--null-ce-policy {args.null_ce_policy}; "
                "}"
            )
            _log(
                f"Launching single-process dev04_full + mass_vnp U3_B2_bio scoring "
                f"(eval_bs={eff_eval_bs}, null_ce={args.null_ce_policy}, timeout={timeouts['s15_score_all']}s)..."
            )
            sess.launch_detached(score_cmd, job_prefix=f"{REMOTE_ROOT}/jobs/s15_score_all")
            sess.poll_remote_job(
                job_prefix=f"{REMOTE_ROOT}/jobs/s15_score_all",
                timeout_seconds=timeouts["s15_score_all"],
                stall_timeout_seconds=1200,
                poll_interval_seconds=45,
                allow_long_timeout=True,
                max_cu_budget=eff_max_cu,
            )
            _log("Stage-1.5 training + dev04_full + mass_vnp U3_B2_bio scoring completed cleanly!")
        finally:
            _log(f"Running final checkpoint & eval salvage for {len(salvage_list)} artifact(s)...")
            _safe_download_files(sess, salvage_list)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
