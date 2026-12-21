#!/usr/bin/env python3
"""Fail-closed Single-Session Colab GPU Driver for Wave 33A (`w33a-fiora-g3-stage2-timstof`).

Executes BOTH Step A (`s2a_leakfree`) and Step B (`s2b_fulldata` + `50/50` `fiora_g3_s15_s2_ens50.pt`)
in one clean Colab session (`-s w33a-fiora-g3-s2`, `--gpus L4,A100`, expected `~85–95 min` / `~3.9–4.3 CU` on L4):
  1. Fail-closed pinned SHA-256 verification of ALL 5 inputs before allocation (`fiora_g3_s15_best.pt`,
     `s15` reference scores, Opus-audited `pack_s2a`, Opus-audited `pack_stage2`, `dev04_bundle`, and `metasci45`).
  2. Step A (`s2a_leakfree`, `3` epochs, `45x` slow-lookup / `16x` med-lookup LR) -> download ckpts & `.record.json` immediately ->
     fail-closed local `pipeline/model_health.py` -> full leak-free `dev04` (`3,370`) + `MetaSci 45/47` +
     `S0-2` + `P3` + `200`-row parity -> fail-closed Step A -> Step B gate.
  3. Step B (`s2b_fulldata`, warm-started cleanly from `fiora_g3_s15_best.pt` on `pack_stage2`, `3` epochs,
     `45x` slow-lookup / `16x` med-lookup LR) -> download ckpts & `.record.json` immediately -> fail-closed local
     `pipeline/model_health.py` -> pack `weights_only=True` `fiora_g3_s15_s2_ens50.pt` + evaluate strictly on
     100% zero-shot `TIMS Bench 17` + `3,033` strictly unseen non-TIMS `dev04` (`3,050` total unseen) + `S0-2` + `P3` + parity.
  4. Checkpoint-first salvage in `try / finally`, guaranteed `colab stop -s w33a-fiora-g3-s2`, and CU ledger.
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

from pipeline import model_health as MH  # noqa: E402
from pipeline.colab_client import APPROX_CU_PER_HR, ColabSession  # noqa: E402
from pipeline.fiora_g3.colab_run import _make_tar, _safe_download_files  # noqa: E402
from pipeline.results.w33a_fiora_g3_stage2_timstof.eval_w33a_gpu import (  # noqa: E402
    check_step_a_to_step_b_gate,
)
from pipeline.results.w33a_fiora_g3_stage2_timstof.train_w33a_stage2 import (  # noqa: E402
    S15_BEST_SHA256,
    compute_stage15_calibrated_lr_projections,
    verify_w33a_pack,
)

DEFAULT_SESSION = "w33a-fiora-g3-s2"
REMOTE_ROOT = "/content/w33a_fiora_g3_s2"
RES_DIR = Path(__file__).resolve().parent

DEFAULT_INIT_S15_CKPT = Path("/home/dean/mass-spec/build/w29a_fiora_g3_graphormer/fiora_g3_s15_best.pt")
DEFAULT_S15_DEV04_SCORES = Path(
    "/home/dean/mass-spec-w29a-fiora-g3-graphormer/build/w29a_fiora_g3_graphormer/colab_out_s15_s2/stage15/dev04_scores_full_s15.parquet"
)
DEFAULT_PACK_S2A = Path("/home/dean/mass-spec-w25a-timstof-np-fwd-finetune/build/w25a_timstof_np_fwd_finetune/pack")
DEFAULT_PACK_S2B = Path("/home/dean/mass-spec-w25a-timstof-np-fwd-finetune/build/w25a_timstof_np_fwd_finetune/pack_stage2")
DEFAULT_DEV04_BUNDLE = Path("/home/dean/mass-spec-w28a-massformer-bidir-np/build/w28a_massformer_bidir_np/dev04_bundle")
DEFAULT_METASCI45_DIR = Path("/home/dean/mass-spec-w32b-permitted-public-scorers/build/w32b_permitted_public_scorers/cohort")

# Pinned exact SHA-256 checksums for ALL 5 inputs (+ salvaged Step-A checkpoint for --resume-s2a-ckpt)
EXPECTED_S15_CKPT_SHA256 = S15_BEST_SHA256
EXPECTED_S2A_BEST_SHA256 = "326daf1b6b14895bfc0bfe31e7a459ed1888f96035e347c099552a893e3ef5dc"
EXPECTED_S15_SCORES_SHA256 = "5de54d15a588129ca13b759bf6a4322673e094d79636a27f75e833a1c29fcc04"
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

# Empirically calibrated timeouts (A100 3-ep train ~24 min, 334k dev04 eval ~15-18 min @ n_proc=12)
L4_W33A_TIMEOUTS: dict[str, int] = {
    "s2a_train": 3300,
    "s2a_eval": 3000,
    "s2b_train": 3300,
    "s2b_eval": 3000,
}
A100_W33A_TIMEOUTS: dict[str, int] = {
    "s2a_train": 2100,
    "s2a_eval": 2400,
    "s2b_train": 2100,
    "s2b_eval": 2400,
}
STAGE_GRACE_SECONDS = 180
SETUP_TRANSFER_BUFFER_SECONDS = 600

L4_CU_PER_HR_CLIENT = float(APPROX_CU_PER_HR["L4"])      # 2.73 CU/hr
A100_CU_PER_HR_CLIENT = float(APPROX_CU_PER_HR["A100"])  # 12.0 CU/hr conservative
A100_CU_PER_HR_OBSERVED = 9.59                           # observed live billing rate

L4_W33A_APPROVED_MAX_CU = 11.0   # >= 10.56 CU full / 7.92 CU resume worst-case
A100_W33A_APPROVED_MAX_CU = 35.0 # >= 34.40 CU full / 26.80 CU resume worst-case at 12.0 CU/hr (21.42 CU obs resume)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_pinned_sha256s(base_dir: Path, expected_sha256s: dict[str, str], label: str) -> dict[str, dict[str, Any]]:
    """Fail-closed pinned SHA-256 verification for every file in an input directory."""
    base_dir = Path(base_dir)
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


def compute_w33a_worst_case_cu(timeouts: dict[str, int], cu_per_hr: float) -> dict[str, Any]:
    """Exact timeout-derived worst-case CU ceiling (sum of timeouts + 180s/stage + 600s setup/transfer buffer)."""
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


def run_local_model_health_cli(record_path: Path) -> int:
    """Run official `pipeline/model_health.py` CLI locally on a downloaded `.record.json` (fail-closed)."""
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


def build_w33a_code_tar(out_tar: Path) -> Path:
    """Package `pipeline/fiora_g3/` + `pipeline/model_health.py` + `pipeline/results/w33a_fiora_g3_stage2_timstof/`."""
    out_tar = Path(out_tar)
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    files = [
        ROOT / "pipeline" / "__init__.py",
        ROOT / "pipeline" / "model_health.py",
        ROOT / "pipeline" / "fiora_g3" / "__init__.py",
        ROOT / "pipeline" / "fiora_g3" / "chemistry.py",
        ROOT / "pipeline" / "fiora_g3" / "model.py",
        ROOT / "pipeline" / "fiora_g3" / "scoring.py",
        ROOT / "pipeline" / "fiora_g3" / "train.py",
        ROOT / "pipeline" / "fiora_g3" / "infer.py",
        RES_DIR / "__init__.py",
        RES_DIR / "train_w33a_stage2.py",
        RES_DIR / "eval_w33a_gpu.py",
    ]
    tmp = out_tar.with_suffix(".tar.gz.tmp")
    with tarfile.open(tmp, "w:gz") as tf:
        for f in files:
            if not f.is_file():
                raise FileNotFoundError(f"Missing required code file: {f}")
            tf.add(f, arcname=str(f.relative_to(ROOT)))
        # Ensure `pipeline/results/__init__.py` exists in remote tar for package import!
        res_init = ROOT / "pipeline" / "results" / "__init__.py"
        if res_init.is_file():
            tf.add(res_init, arcname="pipeline/results/__init__.py")
        else:
            import io
            ti = tarfile.TarInfo(name="pipeline/results/__init__.py")
            ti.size = 0
            tf.addfile(ti, io.BytesIO(b""))
    os.replace(tmp, out_tar)
    _log(f"Built W33A code tarball {out_tar.name} ({out_tar.stat().st_size / 1024:.1f} KB)")
    return out_tar


def _build_and_verify_plan(args: argparse.Namespace) -> dict[str, Any]:
    init_ckpt = Path(args.init_ckpt)
    if not init_ckpt.is_file():
        raise FileNotFoundError(f"Missing warm-start checkpoint: {init_ckpt}")
    init_sha = _sha256_file(init_ckpt)
    if init_sha != EXPECTED_S15_CKPT_SHA256:
        raise ValueError(f"init_ckpt SHA-256 mismatch: got {init_sha}, expected {EXPECTED_S15_CKPT_SHA256}")

    s15_scores = Path(args.s15_dev04_scores)
    if not s15_scores.is_file():
        raise FileNotFoundError(f"Missing s15 reference dev04 scores: {s15_scores}")
    s15_scores_sha = _sha256_file(s15_scores)
    if s15_scores_sha != EXPECTED_S15_SCORES_SHA256:
        raise ValueError(f"s15_dev04_scores SHA-256 mismatch: got {s15_scores_sha}, expected {EXPECTED_S15_SCORES_SHA256}")

    pack_s2a_info = verify_w33a_pack(Path(args.pack_s2a), "s2a_leakfree", verify_sha256=True)
    pack_s2a_pinned = verify_pinned_sha256s(Path(args.pack_s2a), EXPECTED_PACK_S2A_SHA256S, "pack_s2a")
    pack_s2b_info = verify_w33a_pack(Path(args.pack_s2b), "s2b_fulldata", verify_sha256=True)
    pack_s2b_pinned = verify_pinned_sha256s(Path(args.pack_s2b), EXPECTED_PACK_S2B_SHA256S, "pack_s2b")
    bundle_pinned = verify_pinned_sha256s(Path(args.bundle_dir), EXPECTED_DEV04_BUNDLE_SHA256S, "dev04_bundle")
    ms45_pinned = verify_pinned_sha256s(Path(args.metasci45_dir), EXPECTED_METASCI45_SHA256S, "metasci45")

    binfo_p = Path(args.bundle_dir) / "bundle_info.json"
    binfo = json.loads(binfo_p.read_text(encoding="utf-8")) if binfo_p.is_file() else {}
    if int(binfo.get("casmi_files_read", 0)) != 0:
        raise ValueError("dev04_bundle reports casmi_files_read != 0")

    resume_info: dict[str, Any] | None = None
    if getattr(args, "resume_s2a_ckpt", None) is not None:
        rckpt = Path(args.resume_s2a_ckpt)
        if not rckpt.is_file():
            raise FileNotFoundError(f"Missing --resume-s2a-ckpt: {rckpt}")
        rsha = _sha256_file(rckpt)
        if rsha != EXPECTED_S2A_BEST_SHA256:
            raise ValueError(f"resume_s2a_ckpt SHA-256 mismatch: got {rsha}, expected {EXPECTED_S2A_BEST_SHA256}")
        rrec = rckpt.with_suffix(".record.json")
        if run_local_model_health_cli(rrec) != 0:
            raise ValueError(f"resume_s2a_ckpt failed local pipeline/model_health.py: {rrec}")
        resume_info = {"path": str(rckpt), "bytes": int(rckpt.stat().st_size), "sha256": rsha, "record": str(rrec), "model_health_rc": 0}

    l4_to = {k: v for k, v in L4_W33A_TIMEOUTS.items() if (resume_info is None or k != "s2a_train")}
    a100_to = {k: v for k, v in A100_W33A_TIMEOUTS.items() if (resume_info is None or k != "s2a_train")}
    l4_wc = compute_w33a_worst_case_cu(l4_to, L4_CU_PER_HR_CLIENT)
    a100_wc = compute_w33a_worst_case_cu(a100_to, A100_CU_PER_HR_CLIENT)
    a100_wc_obs = compute_w33a_worst_case_cu(a100_to, A100_CU_PER_HR_OBSERVED)
    assert l4_wc["worst_case_cu"] <= L4_W33A_APPROVED_MAX_CU
    assert a100_wc["worst_case_cu"] <= A100_W33A_APPROVED_MAX_CU

    return {
        "schema_version": "w33a_colab_launch_plan/v1",
        "session": args.session,
        "gpus": [g.strip() for g in args.gpus.split(",") if g.strip()],
        "resume_s2a_ckpt": resume_info,
        "init_s15_ckpt": {"path": str(init_ckpt), "bytes": int(init_ckpt.stat().st_size), "sha256": init_sha},
        "s15_dev04_scores": {"path": str(s15_scores), "bytes": int(s15_scores.stat().st_size), "sha256": s15_scores_sha},
        "hyperparams": {
            "epochs": int(args.epochs),
            "epoch_samples": int(args.epoch_samples),
            "batch_size": int(args.batch_size),
            "eval_batch_size": int(args.eval_batch_size),
            "lr": float(args.lr),
            "min_lr": float(args.min_lr),
            "slow_emb_lr_mult": float(args.slow_emb_lr_mult),
            "cond_emb_lr_mult": float(args.cond_emb_lr_mult),
            "cond_mlp_lr_mult": float(args.cond_mlp_lr_mult),
            "node_edge_lr_mult": float(args.node_edge_lr_mult),
            "ema_decay": float(args.ema_decay),
            "e180_frac": float(args.e180_frac),
            "nak_weight": float(args.nak_weight),
            "heavy_weight": float(args.heavy_weight),
            "null_ce_policy": "merge204060",
            "timstof_np_inst_remap": "QTOF",
        },
        "stage15_calibrated_lr_projections": compute_stage15_calibrated_lr_projections(
            lr=float(args.lr),
            min_lr=float(args.min_lr),
            epochs=int(args.epochs),
            epoch_samples=int(args.epoch_samples),
            batch_size=int(args.batch_size),
            slow_emb_lr_mult=float(args.slow_emb_lr_mult),
            cond_emb_lr_mult=float(args.cond_emb_lr_mult),
            cond_mlp_lr_mult=float(args.cond_mlp_lr_mult),
            node_edge_lr_mult=float(args.node_edge_lr_mult),
        ),
        "step_a_to_step_b_gate": {
            "require_s2a_model_health_rc_zero": True,
            "require_p3_blind_and_stereo_zero": True,
            "require_gpu_cpu_parity_pass": True,
            "require_s0_2_did_le_0_10_z": True,
            "require_two_sided_spread_ratio_le_1_25": True,
            "require_enveda168_and_timsbench17_hold_or_gain_same_variant_no_metric_cherrypick": True,
        },
        "cu_budget": {
            "L4": {
                **l4_wc,
                "approved_max_cu": L4_W33A_APPROVED_MAX_CU,
                "expected_wall_clock_min": "85-95",
                "expected_cu": "3.9-4.3",
                "within_approved_ceiling": bool(l4_wc["worst_case_cu"] <= L4_W33A_APPROVED_MAX_CU),
            },
            "A100": {
                **a100_wc,
                "worst_case_cu_observed_9_59_rate": a100_wc_obs["worst_case_cu"],
                "approved_max_cu": A100_W33A_APPROVED_MAX_CU,
                "expected_wall_clock_min": "35-45",
                "expected_cu_observed": "5.6-7.2",
                "within_approved_ceiling": bool(a100_wc["worst_case_cu"] <= A100_W33A_APPROVED_MAX_CU),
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Wave 33A Fail-Closed Colab GPU Driver (Step A + Step B)")
    ap.add_argument("--session", type=str, default=DEFAULT_SESSION)
    ap.add_argument("--gpus", type=str, default="L4,A100")
    ap.add_argument("--init-ckpt", type=Path, default=DEFAULT_INIT_S15_CKPT)
    ap.add_argument("--s15-dev04-scores", type=Path, default=DEFAULT_S15_DEV04_SCORES)
    ap.add_argument("--pack-s2a", type=Path, default=DEFAULT_PACK_S2A)
    ap.add_argument("--pack-s2b", type=Path, default=DEFAULT_PACK_S2B)
    ap.add_argument("--bundle-dir", type=Path, default=DEFAULT_DEV04_BUNDLE)
    ap.add_argument("--metasci45-dir", type=Path, default=DEFAULT_METASCI45_DIR)
    ap.add_argument("--work-dir", type=Path, default=ROOT / "build" / "w33a_fiora_g3_stage2_timstof")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--epoch-samples", type=int, default=192_000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--min-lr", type=float, default=1.5e-5)
    ap.add_argument("--slow-emb-lr-mult", type=float, default=45.0)
    ap.add_argument("--cond-emb-lr-mult", type=float, default=16.0)
    ap.add_argument("--cond-mlp-lr-mult", type=float, default=2.5)
    ap.add_argument("--node-edge-lr-mult", type=float, default=6.0)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--e180-frac", type=float, default=0.22)
    ap.add_argument("--nak-weight", type=float, default=2.0)
    ap.add_argument("--heavy-weight", type=float, default=1.35)
    ap.add_argument("--n-proc", type=int, default=12)
    ap.add_argument("--resume-s2a-ckpt", type=Path, default=None, help="Salvaged Step-A best.pt to resume directly into s2a_eval -> Step B (fail-closed SHA-256 + model_health check)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--plan-out", type=Path, default=RES_DIR / "colab_launch_plan.json")
    args = ap.parse_args(argv)

    plan = _build_and_verify_plan(args)
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    code_tar = build_w33a_code_tar(work / "w33a_code.tar.gz")
    plan["code_tar"] = {"path": str(code_tar), "bytes": int(code_tar.stat().st_size), "sha256": _sha256_file(code_tar)}
    Path(args.plan_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.plan_out).write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _log(f"Wrote verified Wave 33A launch plan -> {args.plan_out}")
    if args.dry_run:
        print(json.dumps(plan["cu_budget"], indent=2, sort_keys=True))
        return 0

    out_local = work / "colab_out"
    s2a_local = out_local / "s2a"
    s2b_local = out_local / "s2b"
    for d in (out_local, s2a_local, s2b_local):
        d.mkdir(parents=True, exist_ok=True)

    bundle_tar = _make_tar(Path(args.bundle_dir), work / "dev04_bundle.tar")
    ms45_tar = _make_tar(Path(args.metasci45_dir), work / "metasci45.tar")

    gpu_list = tuple(g.strip() for g in args.gpus.split(",") if g.strip())
    has_a100 = any(g.upper() in ("A100", "H100") for g in gpu_list)
    init_cap = A100_W33A_APPROVED_MAX_CU if has_a100 else L4_W33A_APPROVED_MAX_CU

    with ColabSession(
        args.session,
        out_local / "colab_meta",
        gpus=gpu_list,
        alloc_timeout=300,
        max_cu_budget=init_cap,
        ledger_path=out_local / "cu_ledger.jsonl",
        ledger_extra={"experiment": "w33a_fiora_g3_stage2_timstof"},
        log=_log,
    ) as sess:
        is_a100 = (sess.allocated_gpu or "").upper() in ("A100", "H100")
        timeouts = A100_W33A_TIMEOUTS if is_a100 else L4_W33A_TIMEOUTS
        sess.max_cu_budget = A100_W33A_APPROVED_MAX_CU if is_a100 else L4_W33A_APPROVED_MAX_CU
        _log(f"Allocated GPU={sess.allocated_gpu} on -s {sess.session} (max_cu={sess.max_cu_budget}, timeouts={timeouts})")

        setup_py = f"""
import importlib.util, os, subprocess, sys, torch
for sub in ("pack_s2a", "pack_s2b", "dev04_bundle", "metasci45", "init", "ckpt_s2a", "eval_s2a", "ckpt_s2b", "eval_s2b", "jobs"):
    os.makedirs({REMOTE_ROOT!r} + "/" + sub, exist_ok=True)
print("PY:", sys.version.split()[0], "TORCH:", torch.__version__, "CUDA:", torch.cuda.is_available(), "CPUS:", os.cpu_count(), flush=True)
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {{props.name}} ({{props.total_memory / 1e9:.1f}} GB), bf16={{torch.cuda.is_bf16_supported()}}", flush=True)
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

        _log("Uploading code, fiora_g3_s15_best.pt, s15 scores, dev04_bundle, metasci45, and Step-A pack_s2a...")
        sess.upload_file_chunked(code_tar, f"{REMOTE_ROOT}/code.tar.gz")
        sess.upload_file_chunked(Path(args.init_ckpt), f"{REMOTE_ROOT}/init/fiora_g3_s15_best.pt")
        sess.upload_file_chunked(Path(args.s15_dev04_scores), f"{REMOTE_ROOT}/init/dev04_scores_full_s15.parquet")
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
            sess.upload_file_chunked(rckpt, f"{REMOTE_ROOT}/ckpt_s2a/fiora_g3_s2a_leakfree_best.pt")
            sess.upload_file_chunked(rrec, f"{REMOTE_ROOT}/ckpt_s2a/fiora_g3_s2a_leakfree_best.record.json")

        sess.exec_python(
            f"import os, tarfile\n"
            f"with tarfile.open({REMOTE_ROOT!r}+'/code.tar.gz','r:gz') as tf: tf.extractall({REMOTE_ROOT!r})\n"
            f"with tarfile.open({REMOTE_ROOT!r}+'/dev04_bundle.tar','r:') as tf: tf.extractall({REMOTE_ROOT!r}+'/dev04_bundle')\n"
            f"with tarfile.open({REMOTE_ROOT!r}+'/metasci45.tar','r:') as tf: tf.extractall({REMOTE_ROOT!r}+'/metasci45')\n"
            f"os.remove({REMOTE_ROOT!r}+'/dev04_bundle.tar'); os.remove({REMOTE_ROOT!r}+'/metasci45.tar')\n"
            f"print('UNPACK_OK', flush=True)\n",
            remote_timeout=90, local_timeout=120,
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
                    f"{{ cd {REMOTE_ROOT} && python3 -u pipeline/results/w33a_fiora_g3_stage2_timstof/train_w33a_stage2.py "
                    f"--mode s2a_leakfree --pack {REMOTE_ROOT}/pack_s2a "
                    f"--init-ckpt {REMOTE_ROOT}/init/fiora_g3_s15_best.pt "
                    f"--expected-init-sha256 {EXPECTED_S15_CKPT_SHA256} "
                    f"--out {REMOTE_ROOT}/ckpt_s2a "
                    f"--epochs {args.epochs} --epoch-samples {args.epoch_samples} --batch-size {args.batch_size} "
                    f"--lr {args.lr} --min-lr {args.min_lr} "
                    f"--slow-emb-lr-mult {args.slow_emb_lr_mult} --cond-emb-lr-mult {args.cond_emb_lr_mult} "
                    f"--cond-mlp-lr-mult {args.cond_mlp_lr_mult} "
                    f"--node-edge-lr-mult {args.node_edge_lr_mult} --ema-decay {args.ema_decay} "
                    f"--e180-frac {args.e180_frac} --nak-weight {args.nak_weight} --heavy-weight {args.heavy_weight} "
                    f"--n-proc {args.n_proc} --device cuda; }}"
                )
                s2a_dl_list = [
                    (f"{REMOTE_ROOT}/ckpt_s2a/fiora_g3_s2a_leakfree_best.pt", s2a_local / "fiora_g3_s2a_leakfree_best.pt"),
                    (f"{REMOTE_ROOT}/ckpt_s2a/fiora_g3_s2a_leakfree_best.record.json", s2a_local / "fiora_g3_s2a_leakfree_best.record.json"),
                    (f"{REMOTE_ROOT}/ckpt_s2a/train_summary_s2a_leakfree.json", s2a_local / "train_summary_s2a_leakfree.json"),
                ]
                for ep in range(1, args.epochs + 1):
                    s2a_dl_list.append((f"{REMOTE_ROOT}/ckpt_s2a/fiora_g3_s2a_leakfree_ep{ep}.record.json", s2a_local / f"fiora_g3_s2a_leakfree_ep{ep}.record.json"))
                try:
                    _run_remote_stage("s2a_train", s2a_cmd, timeouts["s2a_train"], sync_paths=s2a_dl_list[:3])
                finally:
                    # Checkpoint-first download BEFORE Step A eval!
                    _safe_download_files(sess, s2a_dl_list)

                s2a_health_rc = run_local_model_health_cli(s2a_local / "fiora_g3_s2a_leakfree_best.record.json")
                _log(f"Step A local pipeline/model_health.py CLI rc={s2a_health_rc}")
                if s2a_health_rc != 0:
                    _log("FAIL-CLOSED ABORT: Step A failed pipeline/model_health.py; skipping Step A eval & Step B.")
                    return 0

            # ---- STEP A: Full Leak-Free GPU Eval (`dev04` 3,370 + `MetaSci 45/47` + `S0-2` + `P3` + parity) ----
            s2a_eval_cmd = (
                f"{{ cd {REMOTE_ROOT} && python3 -u pipeline/results/w33a_fiora_g3_stage2_timstof/eval_w33a_gpu.py "
                f"--eval-step s2a --ckpt {REMOTE_ROOT}/ckpt_s2a/fiora_g3_s2a_leakfree_best.pt "
                f"--s15-ckpt {REMOTE_ROOT}/init/fiora_g3_s15_best.pt "
                f"--s15-dev04-scores {REMOTE_ROOT}/init/dev04_scores_full_s15.parquet "
                f"--pack-dir {REMOTE_ROOT}/pack_s2a --dev04-bundle {REMOTE_ROOT}/dev04_bundle "
                f"--metasci45-dir {REMOTE_ROOT}/metasci45 --out {REMOTE_ROOT}/eval_s2a "
                f"--device cuda --batch-size {args.eval_batch_size} --n-proc {args.n_proc}; }}"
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
                f"{{ cd {REMOTE_ROOT} && python3 -u pipeline/results/w33a_fiora_g3_stage2_timstof/train_w33a_stage2.py "
                f"--mode s2b_fulldata --pack {REMOTE_ROOT}/pack_s2b "
                f"--init-ckpt {REMOTE_ROOT}/init/fiora_g3_s15_best.pt "
                f"--expected-init-sha256 {EXPECTED_S15_CKPT_SHA256} "
                f"--out {REMOTE_ROOT}/ckpt_s2b "
                f"--epochs {args.epochs} --epoch-samples {args.epoch_samples} --batch-size {args.batch_size} "
                f"--lr {args.lr} --min-lr {args.min_lr} "
                f"--slow-emb-lr-mult {args.slow_emb_lr_mult} --cond-emb-lr-mult {args.cond_emb_lr_mult} "
                f"--cond-mlp-lr-mult {args.cond_mlp_lr_mult} "
                f"--node-edge-lr-mult {args.node_edge_lr_mult} --ema-decay {args.ema_decay} "
                f"--e180-frac {args.e180_frac} --nak-weight {args.nak_weight} --heavy-weight {args.heavy_weight} "
                f"--n-proc {args.n_proc} --device cuda; }}"
            )
            s2b_dl_list = [
                (f"{REMOTE_ROOT}/ckpt_s2b/fiora_g3_s2b_fulldata_best.pt", s2b_local / "fiora_g3_s2b_fulldata_best.pt"),
                (f"{REMOTE_ROOT}/ckpt_s2b/fiora_g3_s2b_fulldata_best.record.json", s2b_local / "fiora_g3_s2b_fulldata_best.record.json"),
                (f"{REMOTE_ROOT}/ckpt_s2b/train_summary_s2b_fulldata.json", s2b_local / "train_summary_s2b_fulldata.json"),
            ]
            for ep in range(1, args.epochs + 1):
                s2b_dl_list.append((f"{REMOTE_ROOT}/ckpt_s2b/fiora_g3_s2b_fulldata_ep{ep}.record.json", s2b_local / f"fiora_g3_s2b_fulldata_ep{ep}.record.json"))
            try:
                _run_remote_stage("s2b_train", s2b_cmd, timeouts["s2b_train"], sync_paths=s2b_dl_list[:3])
            finally:
                # Checkpoint-first download + fail-closed local model_health BEFORE Step B ensemble build / eval!
                _safe_download_files(sess, s2b_dl_list)

            s2b_health_rc = run_local_model_health_cli(s2b_local / "fiora_g3_s2b_fulldata_best.record.json")
            _log(f"Step B local pipeline/model_health.py CLI rc={s2b_health_rc}")
            if s2b_health_rc != 0:
                _log("FAIL-CLOSED ABORT: Step B failed pipeline/model_health.py; skipping ensemble build & Step B eval.")
                return 0

            # ---- STEP B: Pack `50/50` Bundle + Strictly Zero-Shot TIMS Bench 17 & Unseen dev04 Eval ----
            s2b_eval_cmd = (
                f"{{ cd {REMOTE_ROOT} && python3 -u pipeline/results/w33a_fiora_g3_stage2_timstof/eval_w33a_gpu.py "
                f"--eval-step s2b --ckpt {REMOTE_ROOT}/ckpt_s2b/fiora_g3_s2b_fulldata_best.pt "
                f"--s15-ckpt {REMOTE_ROOT}/init/fiora_g3_s15_best.pt "
                f"--s15-dev04-scores {REMOTE_ROOT}/init/dev04_scores_full_s15.parquet "
                f"--pack-dir {REMOTE_ROOT}/pack_s2b --dev04-bundle {REMOTE_ROOT}/dev04_bundle "
                f"--out {REMOTE_ROOT}/eval_s2b --bundle-out {REMOTE_ROOT}/eval_s2b/fiora_g3_s15_s2_ens50.pt "
                f"--device cuda --batch-size {args.eval_batch_size} --n-proc {args.n_proc}; }}"
            )
            _run_remote_stage("s2b_eval", s2b_eval_cmd, timeouts["s2b_eval"])
            _safe_download_files(
                sess,
                [
                    (f"{REMOTE_ROOT}/eval_s2b/fiora_g3_s15_s2_ens50.pt", s2b_local / "fiora_g3_s15_s2_ens50.pt"),
                    (f"{REMOTE_ROOT}/eval_s2b/fiora_g3_s15_s2_ens50_manifest.json", s2b_local / "fiora_g3_s15_s2_ens50_manifest.json"),
                    (f"{REMOTE_ROOT}/eval_s2b/s2b_unseen_dev04_scores.parquet", s2b_local / "s2b_unseen_dev04_scores.parquet"),
                    (f"{REMOTE_ROOT}/eval_s2b/eval_s2b_report.json", s2b_local / "eval_s2b_report.json"),
                ],
            )
        finally:
            # Best-effort salvage of any completed files before VM release
            salvage_pairs = [
                (f"{REMOTE_ROOT}/ckpt_s2a/fiora_g3_s2a_leakfree_best.pt", s2a_local / "fiora_g3_s2a_leakfree_best.pt"),
                (f"{REMOTE_ROOT}/ckpt_s2a/fiora_g3_s2a_leakfree_best.record.json", s2a_local / "fiora_g3_s2a_leakfree_best.record.json"),
                (f"{REMOTE_ROOT}/ckpt_s2a/train_summary_s2a_leakfree.json", s2a_local / "train_summary_s2a_leakfree.json"),
                (f"{REMOTE_ROOT}/eval_s2a/eval_s2a_report.json", s2a_local / "eval_s2a_report.json"),
                (f"{REMOTE_ROOT}/ckpt_s2b/fiora_g3_s2b_fulldata_best.pt", s2b_local / "fiora_g3_s2b_fulldata_best.pt"),
                (f"{REMOTE_ROOT}/ckpt_s2b/fiora_g3_s2b_fulldata_best.record.json", s2b_local / "fiora_g3_s2b_fulldata_best.record.json"),
                (f"{REMOTE_ROOT}/ckpt_s2b/train_summary_s2b_fulldata.json", s2b_local / "train_summary_s2b_fulldata.json"),
                (f"{REMOTE_ROOT}/eval_s2b/fiora_g3_s15_s2_ens50.pt", s2b_local / "fiora_g3_s15_s2_ens50.pt"),
                (f"{REMOTE_ROOT}/eval_s2b/eval_s2b_report.json", s2b_local / "eval_s2b_report.json"),
            ]
            missing_salvage = [(r, l) for r, l in salvage_pairs if not l.is_file()]
            if missing_salvage:
                try:
                    _safe_download_files(sess, missing_salvage)
                except Exception as exc:
                    _log(f"Salvage warning: {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
