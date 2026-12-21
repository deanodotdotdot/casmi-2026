#!/usr/bin/env python3
"""Fail-Closed Single-Session Colab GPU Driver for Wave 35A Phase-2 (`SubDAG-512` Stage-2 + `50/50` Bundle).

Session: `-s w35a-subdag-s2` (`--gpus A100,L4`, primary `A100` ~55-75 min / 33.0 CU ceiling, `L4` fallback ~140-170 min / 12.5 CU ceiling).

Pipeline:
  1. Fail-closed local SHA-256 verification of ALL immutable inputs BEFORE any GPU allocation:
       - `subdag_best.pt` (`8449129ab1e3...`) & `dev04_scores_full.parquet` (`d2378cd1109c...`)
       - Opus-audited `pack_s2a` (5 pinned files + anti-leakage zero-overlap checks)
       - Opus-audited `pack_s2b` (3 pinned files + anti-leakage zero-overlap checks)
       - `dev04_bundle` (7 pinned files; `casmi_files_read == 0`)
       - `metasci45` zero-shot cohort (3 pinned files)
       - Verified isolated `w35a_s2_code.tar.gz` matching local disk SHA-256s
  2. Step A (`s2a_leakfree`, 3 epochs x 192k, `bs=128`, Stage-1-calibrated 5-tier LR `40x/20x/10x/5x/2x/1x`,
     `ema=0.995`, `e180_frac=0.22 <= 0.25`, Wave 25A `timsTOF->QTOF` hygiene) -> checkpoint-first download ->
     fail-closed local `pipeline/model_health.py` CLI -> full leak-free `dev04` (`3,370`) + `MetaSci 45/47` +
     two-sided spread ratio (`<= 1.25x`) + `S0-2` (`<= +0.10 z`) + CPU FP32 `P3` + `200`-row parity ->
     fail-closed `check_step_a_to_step_b_gate`.
  3. Step B (`s2b_fulldata`, single-hop warm-start from `subdag_best.pt` on `pack_stage2`, 3 epochs x 192k) ->
     checkpoint-first download -> fail-closed local `pipeline/model_health.py` CLI -> pack lossless
     `weights_only=True` `subdag_v5_s1_s2_ens50.pt` (`subdag_v5_ensemble_v1`, `raw_mean`, `50/50`,
     `default_metric="entropy"`, `1x` shared featurization) + strictly unseen non-`pack_stage2` eval
     (`TIMS Bench 17` 100% zero-shot + unseen `PubNP`/`GNPS`) + direct bundle check + `S0-2` + CPU `P3` + parity.
  4. Best-effort salvage in `try / finally`, guaranteed `colab stop -s w35a-subdag-s2`, and CU ledger.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.colab_client import APPROX_CU_PER_HR, ColabSession  # noqa: E402
from pipeline.results.w35a_subdag_fwd_v5.eval_stage2 import check_step_a_to_step_b_gate  # noqa: E402
from pipeline.results.w35a_subdag_fwd_v5.scoring_subdag import VALID_METRICS  # noqa: E402
from pipeline.results.w35a_subdag_fwd_v5.train_stage2 import (  # noqa: E402
    S1_BEST_SHA256,
    compute_s2_calibrated_lr_projections,
    verify_w35a_s2_pack,
)

DEFAULT_SESSION_S2 = "w35a-subdag-s2"
REMOTE_ROOT = "/content/w35a_subdag_s2"
RES_DIR = Path(__file__).resolve().parent

DEFAULT_INIT_S1_CKPT = ROOT / "build" / "w35a_subdag_fwd_v5" / "colab_out" / "full" / "subdag_best.pt"
DEFAULT_S1_DEV04_SCORES = ROOT / "build" / "w35a_subdag_fwd_v5" / "colab_out" / "full" / "dev04_scores_full.parquet"
DEFAULT_PACK_S2A = Path("/home/dean/mass-spec-w25a-timstof-np-fwd-finetune/build/w25a_timstof_np_fwd_finetune/pack")
DEFAULT_PACK_S2B = Path("/home/dean/mass-spec-w25a-timstof-np-fwd-finetune/build/w25a_timstof_np_fwd_finetune/pack_stage2")
DEFAULT_DEV04_BUNDLE = Path("/home/dean/mass-spec-w28a-massformer-bidir-np/build/w28a_massformer_bidir_np/dev04_bundle")
DEFAULT_METASCI45_DIR = Path("/home/dean/mass-spec-w32b-permitted-public-scorers/build/w32b_permitted_public_scorers/cohort")
DEFAULT_WORK_DIR = ROOT / "build" / "w35a_subdag_fwd_v5" / "stage2"
DEFAULT_PLAN_OUT = RES_DIR / "colab_launch_plan_s2.json"

# Pinned fail-closed SHA-256 checksums for ALL immutable inputs
EXPECTED_S1_CKPT_SHA256 = S1_BEST_SHA256
EXPECTED_S1_SCORES_SHA256 = "d2378cd1109cce7b7b7d04cc1d2e000c68b196e2307fb11d370ba99527132c28"
EXPECTED_PACK_S2A_SHA256S: dict[str, str] = {
    "manifest.json": "79716e050baff738d5c7ee949a135f8f1b0353f5ea671c9b2124ebb108b57d13",
    "molecules.parquet": "e5ed0fee26deb2b0690798e2e179226d3798411f0db47df64a4a422c5990860a",
    "spectra.npz": "caf51d2283b91097726c99f2bd4d386cf358d4bd60091610aa10c343a2754d1e",
    "metasci_zs.npz": "9dc53558d4e1da8b3d49b24ab9afb2656f724e4d6ac87a141c8f7b941392a49f",
    "metasci_zs_molecules.parquet": "b582e48b9e385efbb753ee341b42a50c3f3d1d8c5f315448bf9312b6174a296f",
}
EXPECTED_PACK_S2B_SHA256S: dict[str, str] = {
    "manifest.json": "1b74eca3f060edaeab2e223f2cd643bb1fb30903ec4c9af7747a700d711cef7b",
    "molecules.parquet": "d73340e5dc6435c7417b8e31ec5254329f3d3a08ee7d917a88861d8431a9888d",
    "spectra.npz": "9f8f0f0d713f4ce35939938feec27b9af054d19a7111ddd47e86f5b14a258396",
}
EXPECTED_DEV04_BUNDLE_SHA256S: dict[str, str] = {
    "bundle_info.json": "4372809268a355db6d9cb9ceb37d615aca5617e0b509cc7a5d188efa02071f21",
    "candidates.parquet": "97d524f69d7254f7c20083148c887709bb111777e9c960069f0a7c325c06b970",
    "molecules.parquet": "57e82a225ebbcd25817f3bd68223c1c20887c9d09baece4e79fe737615d8bac0",
    "queries_up_to_3_spectra.parquet": "42aab77c8d82f2290894b011254e2d232dc2c572ef0d213e08b27baad0301cec",
    "queries_up_to_16_spectra.parquet": "21a451ed4fb6fe31a333f0d24fb7df1e0be38adc578a481f1515a49695286b70",
    "s_sel_p1_donors.parquet": "6d97836b27c48f514cb98e737203df5ec2982a0275f12152fbbba9b0dd049c2f",
    "s_sel_rows.parquet": "eec2c1f3737c9c357c30b761c87895faf5676e73bdf55b68d1068a8e1110624a",
}
EXPECTED_METASCI45_SHA256S: dict[str, str] = {
    "metasci_mols.parquet": "9e952c601a18b169d2935bed8768bdcad7a9b4e6b19485403eb91e7750de9709",
    "metasci_cands_top50.parquet": "8097cc797f8a42b9361ac8aa86efc7fd36dc0d5f5ed20a302012f97be1a019e6",
    "metasci_scans.parquet": "eb0832d8d2098aa2dea1fae8250ba1a886b2e999ec9421ca820f9562d4af657c",
}

# Empirically grounded timeouts from Ep 6..16 A100 run:
#   - 192k spectra @ bs=128-160: ~1.5m graph build + 3 x 6m = ~20m train (timeout 2100s = 35m)
#   - dev04 u16 (1.44M sims @ ~1,082 sims/s) + MetaSci + P3/parity: ~20m eval (timeout 2100s = 35m)
A100_S2_TIMEOUTS: dict[str, int] = {
    "s2a_train": 2100,
    "s2a_eval": 2100,
    "s2b_train": 2100,
    "s2b_eval": 2100,
}
L4_S2_TIMEOUTS: dict[str, int] = {
    "s2a_train": 3600,
    "s2a_eval": 3600,
    "s2b_train": 3600,
    "s2b_eval": 3600,
}
STAGE_GRACE_SECONDS = 180
SETUP_TRANSFER_BUFFER_SECONDS = 600

A100_CU_PER_HR_CLIENT = float(APPROX_CU_PER_HR["A100"])   # 12.0 CU/hr conservative
A100_CU_PER_HR_LEDGER = 11.34
A100_CU_PER_HR_OBSERVED = 9.59
L4_CU_PER_HR_CLIENT = float(APPROX_CU_PER_HR["L4"])       # 2.73 CU/hr

A100_S2_MAX_CU = 33.0  # >= 32.40 CU worst-case at 12.0/hr (30.62 at 11.34/hr, 25.89 at 9.59/hr)
L4_S2_MAX_CU = 12.5    # >= 11.92 CU worst-case at 2.73/hr

CODE_TAR_MEMBERS: tuple[str, ...] = (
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
    "pipeline/results/w35a_subdag_fwd_v5/train_stage2.py",
    "pipeline/results/w35a_subdag_fwd_v5/eval_stage2.py",
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _guard(path: Path) -> Path:
    s = str(path).lower()
    for bad in ("casmi", "sealed_1_3", "final_slice_t1"):
        if bad in s:
            raise PermissionError(f"STRICT LOCK: refused path {path}")
    return path


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_pinned_sha256s(base_dir: Path, expected_sha256s: dict[str, str], label: str) -> dict[str, dict[str, Any]]:
    base_dir = _guard(Path(base_dir))
    verified: dict[str, dict[str, Any]] = {}
    for fname, exp_sha in expected_sha256s.items():
        fp = base_dir / fname
        if not fp.is_file():
            raise FileNotFoundError(f"Missing pinned {label} file: {fp}")
        got_sha = _sha256_file(fp)
        if got_sha != exp_sha:
            raise ValueError(f"Pinned SHA-256 mismatch for {label}/{fname}: got {got_sha}, expected {exp_sha}")
        verified[fname] = {"bytes": int(fp.stat().st_size), "sha256": got_sha}
    return verified


def _make_tar_files(src_dir: Path, tar_path: Path, files: list[str]) -> Path:
    src_dir = _guard(Path(src_dir))
    tar_path = _guard(Path(tar_path))
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tar_path.with_suffix(tar_path.suffix + ".tmp")
    with tarfile.open(tmp, "w") as tf:
        for fn in files:
            fp = src_dir / fn
            if not fp.is_file():
                raise FileNotFoundError(f"Missing file for tarball: {fp}")
            tf.add(fp, arcname=fn)
    os.replace(tmp, tar_path)
    return tar_path


def build_w35a_s2_code_tar(tar_path: Path) -> tuple[Path, dict[str, str]]:
    """Build verified isolated code tarball matching local disk SHA-256s bit-for-bit."""
    tar_path = _guard(Path(tar_path))
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tar_path.with_suffix(tar_path.suffix + ".tmp")
    member_shas: dict[str, str] = {}
    with tarfile.open(tmp, "w:gz") as tf:
        for rel in CODE_TAR_MEMBERS:
            fp = ROOT / rel
            if not fp.is_file():
                raise FileNotFoundError(f"Missing required code file for tarball: {fp}")
            member_shas[rel] = _sha256_file(fp)
            tf.add(fp, arcname=rel)
    os.replace(tmp, tar_path)

    with tarfile.open(tar_path, "r:gz") as tf:
        got_names = sorted(m.name for m in tf.getmembers() if m.isfile())
        if got_names != sorted(CODE_TAR_MEMBERS):
            raise ValueError(f"Code tarball member mismatch: {got_names}")
        for m in tf.getmembers():
            if m.isfile():
                fh = tf.extractfile(m)
                assert fh is not None
                h = hashlib.sha256(fh.read()).hexdigest()
                if h != member_shas[m.name]:
                    raise ValueError(f"Code tarball content SHA mismatch on {m.name}")
    return tar_path, member_shas


def compute_s2_worst_case_cu(timeouts: dict[str, int], cu_per_hr: float) -> dict[str, Any]:
    raw_s = sum(int(v) for v in timeouts.values())
    grace_s = len(timeouts) * STAGE_GRACE_SECONDS + SETUP_TRANSFER_BUFFER_SECONDS
    tot_s = raw_s + grace_s
    return {
        "stage_timeouts_s": dict(timeouts),
        "raw_stage_seconds": raw_s,
        "grace_and_transfer_buffer_seconds": grace_s,
        "worst_case_seconds": tot_s,
        "worst_case_hours": round(tot_s / 3600.0, 4),
        "cu_per_hr": float(cu_per_hr),
        "worst_case_cu": round((tot_s / 3600.0) * float(cu_per_hr), 2),
    }


def run_local_model_health_cli(record_path: Path) -> int:
    record_path = Path(record_path)
    if not record_path.is_file():
        return -1
    proc = subprocess.run(
        [sys.executable, "-I", str(ROOT / "pipeline" / "model_health.py"), str(record_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.stdout.strip():
        _log(f"[model_health] {proc.stdout.strip()}")
    if proc.stderr.strip():
        _log(f"[model_health:err] {proc.stderr.strip()}")
    return int(proc.returncode)


def _safe_download_files(sess: Any, pairs: list[tuple[str, Path]]) -> list[str]:
    """Download remote files via `download_file_chunked` with per-file existence check & error isolation."""
    if not pairs:
        return []
    rpaths = [rp for rp, _ in pairs]
    r_chk = sess.exec_python(
        f"import json, os; print(json.dumps({{p: os.path.isfile(p) for p in {rpaths!r}}}))",
        remote_timeout=30,
        local_timeout=45,
        check=False,
    )
    exists_map: dict[str, bool] = {}
    if r_chk.returncode == 0 and r_chk.stdout.strip():
        try:
            exists_map = json.loads(r_chk.stdout.strip().splitlines()[-1])
        except Exception:
            exists_map = {}

    downloaded: list[str] = []
    for rp, lp in pairs:
        if exists_map and not exists_map.get(rp, False):
            continue
        try:
            lp.parent.mkdir(parents=True, exist_ok=True)
            sess.download_file_chunked(rp, lp)
            downloaded.append(str(lp))
        except Exception as exc:
            _log(f"Download warning ({rp} -> {lp}): {exc}")
    return downloaded


def _build_and_verify_plan(args: argparse.Namespace) -> dict[str, Any]:
    init_ckpt = _guard(Path(args.init_ckpt))
    if not init_ckpt.is_file():
        raise FileNotFoundError(f"Missing warm-start checkpoint: {init_ckpt}")
    init_sha = _sha256_file(init_ckpt)
    if init_sha != EXPECTED_S1_CKPT_SHA256:
        raise ValueError(f"Warm-start SHA-256 mismatch: got {init_sha}, expected {EXPECTED_S1_CKPT_SHA256}")

    s1_scores = _guard(Path(args.s1_dev04_scores))
    if not s1_scores.is_file():
        raise FileNotFoundError(f"Missing Stage-1 dev04 scores: {s1_scores}")
    s1_scores_sha = _sha256_file(s1_scores)
    if s1_scores_sha != EXPECTED_S1_SCORES_SHA256:
        raise ValueError(f"Stage-1 dev04 scores SHA-256 mismatch: got {s1_scores_sha}, expected {EXPECTED_S1_SCORES_SHA256}")

    resume_s2a_info: dict[str, Any] | None = None
    if args.resume_s2a_ckpt is not None:
        rckpt = _guard(Path(args.resume_s2a_ckpt))
        rrec = rckpt.with_suffix(".record.json")
        if not rckpt.is_file() or not rrec.is_file():
            raise FileNotFoundError(f"--resume-s2a-ckpt requires both .pt and .record.json: {rckpt}")
        rsha = _sha256_file(rckpt)
        if args.expected_s2a_sha256 and rsha != args.expected_s2a_sha256:
            raise ValueError(f"Resumed Step-A SHA-256 mismatch: got {rsha}, expected {args.expected_s2a_sha256}")
        mh_rc = run_local_model_health_cli(rrec)
        if mh_rc != 0:
            raise ValueError(f"Resumed Step-A checkpoint failed local model_health.py (rc={mh_rc}): {rrec}")
        resume_s2a_info = {
            "path": str(rckpt),
            "bytes": int(rckpt.stat().st_size),
            "sha256": rsha,
            "local_model_health_rc": mh_rc,
        }

    pack_s2a_pinned = verify_pinned_sha256s(Path(args.pack_s2a), EXPECTED_PACK_S2A_SHA256S, "pack_s2a")
    pack_s2a_info = verify_w35a_s2_pack(Path(args.pack_s2a), "s2a_leakfree", verify_sha256=False)
    pack_s2b_pinned = verify_pinned_sha256s(Path(args.pack_s2b), EXPECTED_PACK_S2B_SHA256S, "pack_s2b")
    pack_s2b_info = verify_w35a_s2_pack(Path(args.pack_s2b), "s2b_fulldata", verify_sha256=False)
    bundle_pinned = verify_pinned_sha256s(Path(args.bundle_dir), EXPECTED_DEV04_BUNDLE_SHA256S, "dev04_bundle")
    ms45_pinned = verify_pinned_sha256s(Path(args.metasci45_dir), EXPECTED_METASCI45_SHA256S, "metasci45")

    eff_a100_to = (
        {"s2a_eval": 2700, "s2b_train": 2100, "s2b_eval": 2700}
        if resume_s2a_info
        else dict(A100_S2_TIMEOUTS)
    )
    eff_l4_to = {k: v for k, v in L4_S2_TIMEOUTS.items() if not (resume_s2a_info and k == "s2a_train")}

    a100_wc = compute_s2_worst_case_cu(eff_a100_to, A100_CU_PER_HR_CLIENT)
    a100_wc_ledger = compute_s2_worst_case_cu(eff_a100_to, A100_CU_PER_HR_LEDGER)
    a100_wc_obs = compute_s2_worst_case_cu(eff_a100_to, A100_CU_PER_HR_OBSERVED)
    l4_wc = compute_s2_worst_case_cu(eff_l4_to, L4_CU_PER_HR_CLIENT)

    lr_proj = compute_s2_calibrated_lr_projections(
        lr=args.lr,
        min_lr=args.min_lr,
        epochs=args.epochs,
        epoch_samples=args.epoch_samples,
        batch_size=args.batch_size,
        slow_emb_lr_mult=args.slow_emb_lr_mult,
        med_emb_lr_mult=args.med_emb_lr_mult,
        atom_enc_lr_mult=args.atom_enc_lr_mult,
        bond_enc_lr_mult=args.bond_enc_lr_mult,
        mid_heads_lr_mult=args.mid_heads_lr_mult,
    )

    return {
        "schema_version": "w35a_subdag_stage2_colab_plan/v1",
        "session": args.session,
        "gpus": [g.strip() for g in args.gpus.split(",") if g.strip()],
        "remote_root": REMOTE_ROOT,
        "init_checkpoint": {"path": str(init_ckpt), "bytes": int(init_ckpt.stat().st_size), "sha256": init_sha},
        "s1_dev04_scores": {"path": str(s1_scores), "bytes": int(s1_scores.stat().st_size), "sha256": s1_scores_sha},
        "resume_s2a_checkpoint": resume_s2a_info,
        "training_recipe": {
            "epochs": args.epochs,
            "epoch_samples": args.epoch_samples,
            "batch_size": args.batch_size,
            "a100_eval_batch_size": args.a100_eval_batch_size,
            "l4_eval_batch_size": args.l4_eval_batch_size,
            "lr": args.lr,
            "min_lr": args.min_lr,
            "slow_emb_lr_mult": args.slow_emb_lr_mult,
            "med_emb_lr_mult": args.med_emb_lr_mult,
            "atom_enc_lr_mult": args.atom_enc_lr_mult,
            "bond_enc_lr_mult": args.bond_enc_lr_mult,
            "mid_heads_lr_mult": args.mid_heads_lr_mult,
            "ema_decay": args.ema_decay,
            "e180_frac": args.e180_frac,
            "nak_weight": args.nak_weight,
            "heavy_weight": args.heavy_weight,
            "n_proc": args.n_proc,
            "prefetch_threads": args.prefetch_threads,
            "default_metric": args.default_metric,
            "bf16_guard": "torch.cuda.get_device_capability(dev)[0] >= 8 and torch.cuda.is_bf16_supported()",
        },
        "stage1_calibrated_lr_projections": lr_proj,
        "cu_budget": {
            "A100": {
                **a100_wc,
                "worst_case_cu_ledger_11_34_rate": a100_wc_ledger["worst_case_cu"],
                "worst_case_cu_observed_9_59_rate": a100_wc_obs["worst_case_cu"],
                "approved_max_cu": A100_S2_MAX_CU,
                "expected_wall_clock_min": "60-80",
                "expected_cu_ledger": "10.0-14.5",
                "within_approved_ceiling": bool(a100_wc["worst_case_cu"] <= A100_S2_MAX_CU),
            },
            "L4": {
                **l4_wc,
                "approved_max_cu": L4_S2_MAX_CU,
                "expected_wall_clock_min": "140-180",
                "expected_cu": "6.5-8.2",
                "within_approved_ceiling": bool(l4_wc["worst_case_cu"] <= L4_S2_MAX_CU),
            },
        },
        "verified_inputs": {
            "pack_s2a_pinned": pack_s2a_pinned,
            "pack_s2a_anti_leakage": pack_s2a_info["anti_leakage"],
            "pack_s2b_pinned": pack_s2b_pinned,
            "pack_s2b_anti_leakage": pack_s2b_info["anti_leakage"],
            "dev04_bundle_pinned": bundle_pinned,
            "metasci45_pinned": ms45_pinned,
            "casmi_files_read": 0,
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Wave 35A Phase-2 Fail-Closed Colab GPU Driver (Step A + Step B)")
    ap.add_argument("--session", type=str, default=DEFAULT_SESSION_S2)
    ap.add_argument("--gpus", type=str, default="A100,L4")
    ap.add_argument("--init-ckpt", type=Path, default=DEFAULT_INIT_S1_CKPT)
    ap.add_argument("--s1-dev04-scores", type=Path, default=DEFAULT_S1_DEV04_SCORES)
    ap.add_argument("--pack-s2a", type=Path, default=DEFAULT_PACK_S2A)
    ap.add_argument("--pack-s2b", type=Path, default=DEFAULT_PACK_S2B)
    ap.add_argument("--bundle-dir", type=Path, default=DEFAULT_DEV04_BUNDLE)
    ap.add_argument("--metasci45-dir", type=Path, default=DEFAULT_METASCI45_DIR)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--epoch-samples", type=int, default=192_000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--a100-eval-batch-size", type=int, default=96)
    ap.add_argument("--l4-eval-batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--min-lr", type=float, default=1.5e-5)
    ap.add_argument("--slow-emb-lr-mult", type=float, default=40.0)
    ap.add_argument("--med-emb-lr-mult", type=float, default=20.0)
    ap.add_argument("--atom-enc-lr-mult", type=float, default=10.0)
    ap.add_argument("--bond-enc-lr-mult", type=float, default=5.0)
    ap.add_argument("--mid-heads-lr-mult", type=float, default=2.0)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--e180-frac", type=float, default=0.22)
    ap.add_argument("--nak-weight", type=float, default=2.0)
    ap.add_argument("--heavy-weight", type=float, default=1.35)
    ap.add_argument("--n-proc", type=int, default=12)
    ap.add_argument("--prefetch-threads", type=int, default=4)
    ap.add_argument("--default-metric", choices=VALID_METRICS, default="entropy")
    ap.add_argument("--resume-s2a-ckpt", type=Path, default=None)
    ap.add_argument("--expected-s2a-sha256", type=str, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--plan-out", type=Path, default=DEFAULT_PLAN_OUT)
    return ap


def run_driver(args: argparse.Namespace, *, session_cls: Any = ColabSession) -> int:
    plan = _build_and_verify_plan(args)
    work = _guard(Path(args.work_dir))
    work.mkdir(parents=True, exist_ok=True)
    code_tar, member_shas = build_w35a_s2_code_tar(work / "w35a_s2_code.tar.gz")
    plan["code_tar"] = {
        "path": str(code_tar),
        "bytes": int(code_tar.stat().st_size),
        "sha256": _sha256_file(code_tar),
        "members": member_shas,
    }
    plan_out = _guard(Path(args.plan_out))
    plan_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_plan = plan_out.with_suffix(".json.tmp")
    tmp_plan.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_plan, plan_out)
    _log(f"Wrote verified Wave 35A Phase-2 launch plan -> {plan_out}")
    if args.dry_run:
        print(json.dumps(plan["cu_budget"], indent=2, sort_keys=True))
        return 0

    out_local = work / "colab_out"
    s2a_local = out_local / "s2a"
    s2b_local = out_local / "s2b"
    for d in (out_local, s2a_local, s2b_local):
        d.mkdir(parents=True, exist_ok=True)

    bundle_tar = _make_tar_files(Path(args.bundle_dir), work / "dev04_bundle.tar", sorted(EXPECTED_DEV04_BUNDLE_SHA256S.keys()))
    ms45_tar = _make_tar_files(Path(args.metasci45_dir), work / "metasci45.tar", sorted(EXPECTED_METASCI45_SHA256S.keys()))

    gpu_list = tuple(g.strip() for g in args.gpus.split(",") if g.strip())
    has_a100 = any(g.upper() in ("A100", "H100") for g in gpu_list)
    init_cap = A100_S2_MAX_CU if has_a100 else L4_S2_MAX_CU

    with session_cls(
        args.session,
        out_local / "colab_meta",
        gpus=gpu_list,
        alloc_timeout=300,
        max_cu_budget=init_cap,
        ledger_path=out_local / "cu_ledger.jsonl",
        ledger_extra={"experiment": "w35a_subdag_fwd_v5_stage2"},
        log=_log,
    ) as sess:
        is_a100 = (sess.allocated_gpu or "").upper() in ("A100", "H100")
        timeouts = (
            {"s2a_eval": 2700, "s2b_train": 2100, "s2b_eval": 2700}
            if (is_a100 and args.resume_s2a_ckpt is not None)
            else (A100_S2_TIMEOUTS if is_a100 else L4_S2_TIMEOUTS)
        )
        eval_bs = int(args.a100_eval_batch_size if is_a100 else args.l4_eval_batch_size)
        sess.max_cu_budget = A100_S2_MAX_CU if is_a100 else L4_S2_MAX_CU
        _log(f"Allocated GPU={sess.allocated_gpu} on -s {sess.session} (max_cu={sess.max_cu_budget}, eval_bs={eval_bs}, timeouts={timeouts})")

        setup_py = f"""
import importlib.util, os, subprocess, sys, torch
for sub in ("pack_s2a", "pack_s2b", "dev04_bundle", "metasci45", "init", "ckpt_s2a", "eval_s2a", "ckpt_s2b", "eval_s2b", "jobs"):
    os.makedirs({REMOTE_ROOT!r} + "/" + sub, exist_ok=True)
print("PY:", sys.version.split()[0], "TORCH:", torch.__version__, "CUDA:", torch.cuda.is_available(), "CPUS:", os.cpu_count(), flush=True)
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    cap = torch.cuda.get_device_capability(0)
    print(f"GPU: {{props.name}} ({{props.total_memory / 1e9:.1f}} GB), cap={{cap}}, bf16_ok={{cap[0] >= 8 and torch.cuda.is_bf16_supported()}}", flush=True)
need = [pkg for pkg, imp in [("rdkit", "rdkit"), ("numba", "numba"), ("pyarrow", "pyarrow"), ("scipy", "scipy")] if importlib.util.find_spec(imp) is None]
if need:
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"pip install failed: {{r.stderr}}")
import rdkit, numba, pyarrow, scipy
print("DEPS_OK rdkit=", rdkit.__version__, "numba=", numba.__version__, flush=True)
"""
        r_setup = sess.exec_python(setup_py, remote_timeout=240, local_timeout=300)
        for ln in r_setup.stdout.splitlines():
            _log(f"[setup] {ln}")

        _log("Uploading code, subdag_best.pt, Stage-1 scores, dev04_bundle, metasci45, and Step-A pack_s2a...")
        sess.upload_file_chunked(code_tar, f"{REMOTE_ROOT}/code.tar.gz")
        sess.upload_file_chunked(Path(args.init_ckpt), f"{REMOTE_ROOT}/init/subdag_best.pt")
        sess.upload_file_chunked(Path(args.s1_dev04_scores), f"{REMOTE_ROOT}/init/dev04_scores_full.parquet")
        sess.upload_file_chunked(bundle_tar, f"{REMOTE_ROOT}/dev04_bundle.tar")
        sess.upload_file_chunked(ms45_tar, f"{REMOTE_ROOT}/metasci45.tar")
        s2a_upload_files = (
            ("manifest.json", "molecules.parquet")
            if args.resume_s2a_ckpt is not None
            else ("manifest.json", "molecules.parquet", "spectra.npz", "metasci_zs.npz", "metasci_zs_molecules.parquet")
        )
        for fn in s2a_upload_files:
            sess.upload_file_chunked(Path(args.pack_s2a) / fn, f"{REMOTE_ROOT}/pack_s2a/{fn}")
        if args.resume_s2a_ckpt is not None:
            rckpt = Path(args.resume_s2a_ckpt)
            rrec = rckpt.with_suffix(".record.json")
            _log(f"Uploading salvaged Step-A checkpoint for --resume-s2a-ckpt ({rckpt.name})...")
            sess.upload_file_chunked(rckpt, f"{REMOTE_ROOT}/ckpt_s2a/subdag_v5_s2a_leakfree_best.pt")
            sess.upload_file_chunked(rrec, f"{REMOTE_ROOT}/ckpt_s2a/subdag_v5_s2a_leakfree_best.record.json")

        sess.exec_python(
            f"import os, tarfile\n"
            f"with tarfile.open({REMOTE_ROOT!r}+'/code.tar.gz','r:gz') as tf: tf.extractall({REMOTE_ROOT!r})\n"
            f"with tarfile.open({REMOTE_ROOT!r}+'/dev04_bundle.tar','r:') as tf: tf.extractall({REMOTE_ROOT!r}+'/dev04_bundle')\n"
            f"with tarfile.open({REMOTE_ROOT!r}+'/metasci45.tar','r:') as tf: tf.extractall({REMOTE_ROOT!r}+'/metasci45')\n"
            f"os.remove({REMOTE_ROOT!r}+'/dev04_bundle.tar'); os.remove({REMOTE_ROOT!r}+'/metasci45.tar')\n"
            f"print('UNPACK_OK', flush=True)\n",
            remote_timeout=90,
            local_timeout=120,
        )

        def _run_remote_stage(
            stage_name: str,
            cmd: str,
            timeout_s: int,
            *,
            sync_paths: list[tuple[str, Path]] | None = None,
        ) -> None:
            jp = f"{REMOTE_ROOT}/jobs/{stage_name}"
            _log(f"Launching remote stage `{stage_name}` (timeout={timeout_s}s)...")
            sess.launch_detached(cmd, job_prefix=jp)
            sess.poll_remote_job(
                job_prefix=jp,
                timeout_seconds=timeout_s,
                stall_timeout_seconds=1800,
                poll_interval_seconds=30,
                allow_long_timeout=True,
                max_cu_budget=sess.max_cu_budget,
                sync_checkpoints_during_poll=bool(sync_paths),
                checkpoint_sync_interval_seconds=900,
                checkpoint_sync_paths=sync_paths,
            )

        try:
            # ---- STEP A: Leak-Free Real-timsTOF-NP Training (`s2a_leakfree`) ----
            if args.resume_s2a_ckpt is not None:
                s2a_health_rc = run_local_model_health_cli(Path(args.resume_s2a_ckpt).with_suffix(".record.json"))
                _log(f"Resumed Step-A checkpoint verified locally (model_health rc={s2a_health_rc}); skipping s2a_train!")
                if s2a_health_rc != 0:
                    _log("FAIL-CLOSED ABORT: Resumed Step A failed pipeline/model_health.py.")
                    return 0
            else:
                s2a_cmd = (
                    f"{{ cd {REMOTE_ROOT} && python3 -u pipeline/results/w35a_subdag_fwd_v5/train_stage2.py "
                    f"--mode s2a_leakfree --pack {REMOTE_ROOT}/pack_s2a "
                    f"--init-ckpt {REMOTE_ROOT}/init/subdag_best.pt "
                    f"--expected-init-sha256 {EXPECTED_S1_CKPT_SHA256} "
                    f"--out {REMOTE_ROOT}/ckpt_s2a "
                    f"--graph-cache /tmp/w35a_s2a_graphs.npz "
                    f"--epochs {args.epochs} --epoch-samples {args.epoch_samples} --batch-size {args.batch_size} "
                    f"--lr {args.lr} --min-lr {args.min_lr} "
                    f"--slow-emb-lr-mult {args.slow_emb_lr_mult} --med-emb-lr-mult {args.med_emb_lr_mult} "
                    f"--atom-enc-lr-mult {args.atom_enc_lr_mult} --bond-enc-lr-mult {args.bond_enc_lr_mult} "
                    f"--mid-heads-lr-mult {args.mid_heads_lr_mult} --ema-decay {args.ema_decay} "
                    f"--e180-frac {args.e180_frac} --nak-weight {args.nak_weight} --heavy-weight {args.heavy_weight} "
                    f"--n-proc {args.n_proc} --prefetch-threads {args.prefetch_threads} --device cuda; }}"
                )
                s2a_dl_list = [
                    (f"{REMOTE_ROOT}/ckpt_s2a/subdag_v5_s2a_leakfree_best.pt", s2a_local / "subdag_v5_s2a_leakfree_best.pt"),
                    (f"{REMOTE_ROOT}/ckpt_s2a/subdag_v5_s2a_leakfree_best.record.json", s2a_local / "subdag_v5_s2a_leakfree_best.record.json"),
                    (f"{REMOTE_ROOT}/ckpt_s2a/train_summary_s2a_leakfree.json", s2a_local / "train_summary_s2a_leakfree.json"),
                ]
                for ep in range(1, args.epochs + 1):
                    s2a_dl_list.append((f"{REMOTE_ROOT}/ckpt_s2a/subdag_v5_s2a_leakfree_ep{ep}.record.json", s2a_local / f"subdag_v5_s2a_leakfree_ep{ep}.record.json"))
                try:
                    _run_remote_stage("s2a_train", s2a_cmd, timeouts["s2a_train"], sync_paths=s2a_dl_list[:3])
                finally:
                    _safe_download_files(sess, s2a_dl_list)

                s2a_health_rc = run_local_model_health_cli(s2a_local / "subdag_v5_s2a_leakfree_best.record.json")
                _log(f"Step A local pipeline/model_health.py CLI rc={s2a_health_rc}")
                if s2a_health_rc != 0:
                    _log("FAIL-CLOSED ABORT: Step A failed pipeline/model_health.py; skipping Step A eval & Step B.")
                    return 0

            # ---- STEP A: Full Leak-Free GPU Eval (`dev04` 3,370 + `MetaSci 45/47` + `S0-2` + `P3` + parity) ----
            s2a_eval_cmd = (
                f"{{ cd {REMOTE_ROOT} && python3 -u pipeline/results/w35a_subdag_fwd_v5/eval_stage2.py "
                f"--eval-step s2a --ckpt {REMOTE_ROOT}/ckpt_s2a/subdag_v5_s2a_leakfree_best.pt "
                f"--s1-ckpt {REMOTE_ROOT}/init/subdag_best.pt "
                f"--s1-dev04-scores {REMOTE_ROOT}/init/dev04_scores_full.parquet "
                f"--pack-dir {REMOTE_ROOT}/pack_s2a --dev04-bundle {REMOTE_ROOT}/dev04_bundle "
                f"--metasci45-dir {REMOTE_ROOT}/metasci45 --out {REMOTE_ROOT}/eval_s2a "
                f"--device cuda --batch-size {eval_bs} --n-proc {args.n_proc} --n-boot 2000; }}"
            )
            _run_remote_stage("s2a_eval", s2a_eval_cmd, timeouts["s2a_eval"])
            _safe_download_files(
                sess,
                [
                    (f"{REMOTE_ROOT}/eval_s2a/s2a_dev04_scores.parquet", s2a_local / "s2a_dev04_scores.parquet"),
                    (f"{REMOTE_ROOT}/eval_s2a/s2a_metasci45_scores.parquet", s2a_local / "s2a_metasci45_scores.parquet"),
                    (f"{REMOTE_ROOT}/eval_s2a/eval_s2a_report.json", s2a_local / "eval_s2a_report.json"),
                ],
            )

            eval_s2a_rep = json.loads((s2a_local / "eval_s2a_report.json").read_text(encoding="utf-8"))
            gate_ok, gate_reasons = check_step_a_to_step_b_gate(eval_s2a_rep)
            gate_doc = {"passed": gate_ok, "reasons": gate_reasons, "s2a_health_rc": s2a_health_rc}
            (s2a_local / "step_a_gate_decision.json").write_text(json.dumps(gate_doc, indent=2) + "\n", encoding="utf-8")
            _log(f"Step A -> Step B Gate: passed={gate_ok} ({gate_reasons})")
            if not gate_ok:
                _log("FAIL-CLOSED STOP: Step A gate did not pass; stopping cleanly before Step B.")
                return 0

            # ---- STEP B: Upload `pack_stage2` & Train Full-Data Real-timsTOF-NP (`s2b_fulldata`) ----
            _log("Uploading audited pack_stage2 for Step B...")
            for fn in ("manifest.json", "molecules.parquet", "spectra.npz"):
                sess.upload_file_chunked(Path(args.pack_s2b) / fn, f"{REMOTE_ROOT}/pack_s2b/{fn}")

            s2b_cmd = (
                f"{{ cd {REMOTE_ROOT} && python3 -u pipeline/results/w35a_subdag_fwd_v5/train_stage2.py "
                f"--mode s2b_fulldata --pack {REMOTE_ROOT}/pack_s2b "
                f"--init-ckpt {REMOTE_ROOT}/init/subdag_best.pt "
                f"--expected-init-sha256 {EXPECTED_S1_CKPT_SHA256} "
                f"--out {REMOTE_ROOT}/ckpt_s2b "
                f"--graph-cache /tmp/w35a_s2b_graphs.npz "
                f"--epochs {args.epochs} --epoch-samples {args.epoch_samples} --batch-size {args.batch_size} "
                f"--lr {args.lr} --min-lr {args.min_lr} "
                f"--slow-emb-lr-mult {args.slow_emb_lr_mult} --med-emb-lr-mult {args.med_emb_lr_mult} "
                f"--atom-enc-lr-mult {args.atom_enc_lr_mult} --bond-enc-lr-mult {args.bond_enc_lr_mult} "
                f"--mid-heads-lr-mult {args.mid_heads_lr_mult} --ema-decay {args.ema_decay} "
                f"--e180-frac {args.e180_frac} --nak-weight {args.nak_weight} --heavy-weight {args.heavy_weight} "
                f"--n-proc {args.n_proc} --prefetch-threads {args.prefetch_threads} --device cuda; }}"
            )
            s2b_dl_list = [
                (f"{REMOTE_ROOT}/ckpt_s2b/subdag_v5_s2b_fulldata_best.pt", s2b_local / "subdag_v5_s2b_fulldata_best.pt"),
                (f"{REMOTE_ROOT}/ckpt_s2b/subdag_v5_s2b_fulldata_best.record.json", s2b_local / "subdag_v5_s2b_fulldata_best.record.json"),
                (f"{REMOTE_ROOT}/ckpt_s2b/train_summary_s2b_fulldata.json", s2b_local / "train_summary_s2b_fulldata.json"),
            ]
            for ep in range(1, args.epochs + 1):
                s2b_dl_list.append((f"{REMOTE_ROOT}/ckpt_s2b/subdag_v5_s2b_fulldata_ep{ep}.record.json", s2b_local / f"subdag_v5_s2b_fulldata_ep{ep}.record.json"))
            try:
                _run_remote_stage("s2b_train", s2b_cmd, timeouts["s2b_train"], sync_paths=s2b_dl_list[:3])
            finally:
                _safe_download_files(sess, s2b_dl_list)

            s2b_health_rc = run_local_model_health_cli(s2b_local / "subdag_v5_s2b_fulldata_best.record.json")
            _log(f"Step B local pipeline/model_health.py CLI rc={s2b_health_rc}")
            if s2b_health_rc != 0:
                _log("FAIL-CLOSED ABORT: Step B failed pipeline/model_health.py; skipping ensemble build & Step B eval.")
                return 0

            # ---- STEP B: Pack `50/50` Bundle + Strictly Zero-Shot TIMS Bench 17 & Unseen dev04 Eval ----
            s2b_eval_cmd = (
                f"{{ cd {REMOTE_ROOT} && python3 -u pipeline/results/w35a_subdag_fwd_v5/eval_stage2.py "
                f"--eval-step s2b --ckpt {REMOTE_ROOT}/ckpt_s2b/subdag_v5_s2b_fulldata_best.pt "
                f"--s1-ckpt {REMOTE_ROOT}/init/subdag_best.pt "
                f"--s1-dev04-scores {REMOTE_ROOT}/init/dev04_scores_full.parquet "
                f"--pack-dir {REMOTE_ROOT}/pack_s2b --dev04-bundle {REMOTE_ROOT}/dev04_bundle "
                f"--out {REMOTE_ROOT}/eval_s2b --bundle-out {REMOTE_ROOT}/eval_s2b/subdag_v5_s1_s2_ens50.pt "
                f"--default-metric {args.default_metric} --device cuda --batch-size {eval_bs} --n-proc {args.n_proc} --n-boot 2000; }}"
            )
            _run_remote_stage("s2b_eval", s2b_eval_cmd, timeouts["s2b_eval"])
            _safe_download_files(
                sess,
                [
                    (f"{REMOTE_ROOT}/eval_s2b/subdag_v5_s1_s2_ens50.pt", s2b_local / "subdag_v5_s1_s2_ens50.pt"),
                    (f"{REMOTE_ROOT}/eval_s2b/subdag_v5_s1_s2_ens50_manifest.json", s2b_local / "subdag_v5_s1_s2_ens50_manifest.json"),
                    (f"{REMOTE_ROOT}/eval_s2b/s2b_unseen_dev04_scores.parquet", s2b_local / "s2b_unseen_dev04_scores.parquet"),
                    (f"{REMOTE_ROOT}/eval_s2b/eval_s2b_report.json", s2b_local / "eval_s2b_report.json"),
                ],
            )
        finally:
            salvage_pairs = [
                (f"{REMOTE_ROOT}/ckpt_s2a/subdag_v5_s2a_leakfree_best.pt", s2a_local / "subdag_v5_s2a_leakfree_best.pt"),
                (f"{REMOTE_ROOT}/ckpt_s2a/subdag_v5_s2a_leakfree_best.record.json", s2a_local / "subdag_v5_s2a_leakfree_best.record.json"),
                (f"{REMOTE_ROOT}/ckpt_s2a/train_summary_s2a_leakfree.json", s2a_local / "train_summary_s2a_leakfree.json"),
                (f"{REMOTE_ROOT}/eval_s2a/eval_s2a_report.json", s2a_local / "eval_s2a_report.json"),
                (f"{REMOTE_ROOT}/eval_s2a/s2a_dev04_scores.parquet", s2a_local / "s2a_dev04_scores.parquet"),
                (f"{REMOTE_ROOT}/eval_s2a/s2a_metasci45_scores.parquet", s2a_local / "s2a_metasci45_scores.parquet"),
                (f"{REMOTE_ROOT}/ckpt_s2b/subdag_v5_s2b_fulldata_best.pt", s2b_local / "subdag_v5_s2b_fulldata_best.pt"),
                (f"{REMOTE_ROOT}/ckpt_s2b/subdag_v5_s2b_fulldata_best.record.json", s2b_local / "subdag_v5_s2b_fulldata_best.record.json"),
                (f"{REMOTE_ROOT}/ckpt_s2b/train_summary_s2b_fulldata.json", s2b_local / "train_summary_s2b_fulldata.json"),
                (f"{REMOTE_ROOT}/eval_s2b/subdag_v5_s1_s2_ens50.pt", s2b_local / "subdag_v5_s1_s2_ens50.pt"),
                (f"{REMOTE_ROOT}/eval_s2b/subdag_v5_s1_s2_ens50_manifest.json", s2b_local / "subdag_v5_s1_s2_ens50_manifest.json"),
                (f"{REMOTE_ROOT}/eval_s2b/s2b_unseen_dev04_scores.parquet", s2b_local / "s2b_unseen_dev04_scores.parquet"),
                (f"{REMOTE_ROOT}/eval_s2b/eval_s2b_report.json", s2b_local / "eval_s2b_report.json"),
            ]
            missing_salvage = [(r, l) for r, l in salvage_pairs if not l.is_file()]
            if missing_salvage:
                try:
                    _safe_download_files(sess, missing_salvage)
                except Exception as exc:
                    _log(f"Salvage warning: {exc}")

    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    return run_driver(args, session_cls=ColabSession)


if __name__ == "__main__":
    raise SystemExit(main())
