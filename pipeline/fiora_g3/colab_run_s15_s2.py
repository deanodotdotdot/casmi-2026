"""Fail-closed Colab GPU driver for Wave 29A Stage-1.5 (`ep 17..24`) + `mass_vnp` + Stage-2 (`pack_stage2`).

Single-session pipeline (`-s w29a-fiora-g3-s15-s2`, `--gpus A100,L4`):
  1. Fail-closed local SHA-256 verification of `fiora_g3_best.pt` (`ep16`), Stage-1 pack,
     Opus-audited `pack_stage2`, `dev04_bundle`, and `w30a` `phase2_pack` (zero CASMI/NIST/truth).
  2. Stage-1.5 (`ep 17..24` cosine tail, `2.5x` `[M+Na]+/[M+K]+`, `1.5x` `>500 Da`) ->
     IMMEDIATELY download `fiora_g3_s15_best.pt` + `.record.json` + `train_summary_s15.json`
     and run `pipeline/model_health.py` BEFORE scoring.
  3. Full `dev04_cube` BF16/TF32 scoring (`eval_bs=64`, `null_ce_policy=merge204060`,
     `sim_cache` across `u16 -> u3 -> S_sel P1` at `<= 1e-9` batch-padding parity) + single-call
     unstripped `P3` + `MetaSci 104` + `200`-row FP32/BF16 parity -> download immediately.
  4. Fast Stage-1.5 `mass_vnp` scoring (`w30a top25_U3_B2_bio`, `31,261` virtual pairs +
     exact-query-aligned `dev_2_3` DB shortlist anchors on `up16_scans_dev23.parquet`, `merge204060`) -> download immediately.
  5. Strict Stage-1.5 -> Stage-2 Gate:
       `s15_health_rc == 0` AND `p3_pass == True` AND
       (`val_non_e180_hyb >= 0.648` OR `enveda_u16_entropy >= 0.515`).
  6. If gate PASSES: upload `pack_stage2` -> run Stage-2 Real-timsTOF-NP fine-tune (`3` epochs,
     `70%` Stage-1 replay + `30%` Stage-2 real timsTOF/NP, `is_timstof_np -> QTOF` remap) ->
     download `fiora_g3_s2_best.pt` + `ep01..03` + `.record.json` BEFORE eval -> verify `model_health.py`.
  7. Build `weights_only=True` `50/50` physical-mean bundle `fiora_g3_s15_s2_ens50.pt` and evaluate
     strictly on 100% zero-shot `TIMS Bench 17` (`merge204060`) + `P3 == 0.0` + `200`-row parity
     (NEVER evaluates Stage-2 on Enveda/PubNP/GNPS as holdouts!).
  8. Salvage any un-downloaded artifacts in `try / finally` and release Colab VM via `ColabSession`.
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

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import model_health as MH  # noqa: E402
from pipeline.colab_client import APPROX_CU_PER_HR, ColabSession  # noqa: E402
from pipeline.fiora_g3.colab_run import (  # noqa: E402
    DEFAULT_VERIFIED_BUNDLE,
    DEFAULT_VERIFIED_PACK,
    _make_tar,
    _safe_download_files,
    _sha256_file,
    verify_stage1_pack,
)
from pipeline.fiora_g3.train_stage15_stage2 import verify_stage2_pack  # noqa: E402

DEFAULT_SESSION_S15_S2 = "w29a-fiora-g3-s15-s2"
DEFAULT_INIT_EP16_CKPT = ROOT / "build" / "w29a_fiora_g3_graphormer" / "colab_out" / "full" / "fiora_g3_best.pt"
EXPECTED_EP16_SHA256 = "41cdf2ceb37ac025e389a2e41c46cdcc600651616df57765bcdf1b184540822d"
DEFAULT_PACK_STAGE2 = Path("/home/dean/mass-spec-w25a-timstof-np-fwd-finetune/build/w25a_timstof_np_fwd_finetune/pack_stage2")
DEFAULT_W30A_PHASE2_PACK = Path("/home/dean/mass-spec-w30a-u3-clean-np-rxns/build/w30a_u3_clean_np_rxns/phase2_pack")
REMOTE_ROOT = "/content/fiora_g3_s15_s2"

# Pinned expected SHA-256 checksums for ALL 5 inputs (fail-closed pre-GPU verification)
EXPECTED_STAGE1_PACK_SHA256S: dict[str, str] = {
    "molecules.parquet": "4864ae593800322361b2d6b5b710654b716c728ec93a1167f189d84cd2b0f6ce",
    "spectra.npz": "0affa18ef9cc0207fcaf4a8ea50900d33769cd598befdad04c7027b6c1cb0486",
    "metasci_zs.npz": "1758c9f0fa0145846cafbc76b2b01d6f53fe49469453f3e70f7db3dbd4208f80",
    "metasci_zs_molecules.parquet": "b582e48b9e385efbb753ee341b42a50c3f3d1d8c5f315448bf9312b6174a296f",
}
EXPECTED_STAGE2_PACK_SHA256S: dict[str, str] = {
    "molecules.parquet": "d73340e5dc6435c7417b8e31ec5254329f3d3a08ee7d917a88861d8431a9888d",
    "spectra.npz": "9f8f0f0d713f4ce35939938feec27b9af054d19a7111ddd47e86f5b14a258396",
}
EXPECTED_DEV04_BUNDLE_SHA256S: dict[str, str] = {
    "candidates.parquet": "97d524f69d7254f7c20083148c887709bb111777e9c960069f0a7c325c06b970",
    "molecules.parquet": "57e82a225ebbcd25817f3bd68223c1c20887c9d09baece4e79fe737615d8bac0",
    "queries_up_to_3_spectra.parquet": "42aab77c8d82f2290894b011254e2d232dc2c572ef0d213e08b27baad0301cec",
    "queries_up_to_16_spectra.parquet": "21a451ed4fb6fe31a333f0d24fb7df1e0be38adc578a481f1515a49695286b70",
    "s_sel_p1_donors.parquet": "6d97836b27c48f514cb98e737203df5ec2982a0275f12152fbbba9b0dd049c2f",
    "s_sel_rows.parquet": "eec2c1f3737c9c357c30b761c87895faf5676e73bdf55b68d1068a8e1110624a",
}
EXPECTED_W30A_PACK_SHA256S: dict[str, str] = {
    "full_union_top25_pairs.parquet": "88fe92e9ee785b2e354461953ec63c85d7ee1a122e2903e6d5c55e7d4d0d4c72",
    "up16_scans_dev23.parquet": "f11d79b3419ba73263220ee942f1b35b90d0f48d289268520835cb0120fb6aed",
}

# Per-stage timeouts calibrated from measured L4 speeds (~12.7 min/ep + ~8 min featurize;
# sim_cache makes u3+S_sel P1 <4 min after u16) and A100 (256k/ep matches L4, ~3.5 min/ep).
A100_S15_S2_TIMEOUTS: dict[str, int] = {
    "s15_train": 3900,
    "s15_eval": 2400,
    "s15_vnp": 1200,
    "s2_train": 2100,
    "s2_eval": 600,
}
L4_S15_S2_TIMEOUTS: dict[str, int] = {
    "s15_train": 8400,
    "s15_eval": 4800,
    "s15_vnp": 1800,
    "s2_train": 4200,
    "s2_eval": 900,
}
STAGE_GRACE_SECONDS = 180
SETUP_UPLOAD_TRANSFER_BUFFER_SECONDS = 600  # setup + chunked upload/download transfer buffer

A100_CU_PER_HR_CLIENT = float(APPROX_CU_PER_HR["A100"])   # 12.0 CU/hr conservative
A100_CU_PER_HR_OBSERVED = 9.59                            # observed live billing rate
L4_CU_PER_HR_CLIENT = float(APPROX_CU_PER_HR["L4"])       # 2.73 CU/hr

A100_S15_S2_APPROVED_MAX_CU = 39.0   # >= 39.00 CU worst-case at 12.0 CU/hr (31.17 CU observed)
L4_S15_S2_APPROVED_MAX_CU = 16.5     # >= 16.38 CU worst-case at 2.73 CU/hr


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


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
            raise ValueError(
                f"Pinned SHA-256 mismatch for {label}/{fname}: got {got_sha}, expected {exp_sha}"
            )
        verified[fname] = {"bytes": int(fp.stat().st_size), "sha256": got_sha}
    return verified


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
        _log(f"Local model_health.py CLI FAILED on {record_path.name}: {(proc.stdout + ' ' + proc.stderr).strip()}")
        return int(proc.returncode)
    if MH.check_record(json.loads(record_path.read_text(encoding="utf-8"))):
        return 1
    return 0


def compute_s15_s2_worst_case_cu(timeouts: dict[str, int], cu_per_hr: float) -> dict[str, Any]:
    """Exact timeout-derived worst-case CU ceiling (sum of timeouts + 180s/stage + 600s setup/transfer buffer)."""
    raw_s = sum(int(v) for v in timeouts.values())
    grace_s = len(timeouts) * STAGE_GRACE_SECONDS + SETUP_UPLOAD_TRANSFER_BUFFER_SECONDS
    tot_s = raw_s + grace_s
    return {
        "stage_timeouts_s": dict(timeouts),
        "raw_stage_seconds": raw_s,
        "grace_and_transfer_buffer_seconds": grace_s,
        "worst_case_seconds": tot_s,
        "cu_per_hr": float(cu_per_hr),
        "worst_case_cu": round((tot_s / 3600.0) * float(cu_per_hr), 2),
    }


def build_s15_s2_code_tar(out_tar: Path) -> Path:
    """Tar the complete `pipeline/fiora_g3/` package + `pipeline/model_health.py` cleanly."""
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
        ROOT / "pipeline" / "fiora_g3" / "eval_gpu.py",
        ROOT / "pipeline" / "fiora_g3" / "infer.py",
        ROOT / "pipeline" / "fiora_g3" / "train_stage15_stage2.py",
    ]
    tmp = out_tar.with_suffix(".tar.gz.tmp")
    with tarfile.open(tmp, "w:gz") as tf:
        for f in files:
            if not f.is_file():
                raise FileNotFoundError(f"Missing required code file: {f}")
            tf.add(f, arcname=str(f.relative_to(ROOT)))
    os.replace(tmp, out_tar)
    _log(f"Built Stage-1.5/2 code tarball {out_tar.name} ({out_tar.stat().st_size / 1024:.1f} KB, {len(files)} files)")
    return out_tar


def verify_w30a_phase2_pack(w30a_dir: Path) -> dict[str, Any]:
    """Fail-closed verification of `w30a` `phase2_pack` (zero CASMI / zero truth columns / zero final_slice)."""
    w30a_dir = Path(w30a_dir)
    req = [
        w30a_dir / "pack_manifest.json",
        w30a_dir / "full_union_top25_pairs.parquet",
        w30a_dir / "up16_scans_dev23.parquet",
    ]
    missing = [str(p) for p in req if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing w30a phase2_pack files: {missing}")
    man = json.loads((w30a_dir / "pack_manifest.json").read_text(encoding="utf-8"))
    if int(man.get("casmi_files_read", -1)) != 0:
        raise ValueError(f"w30a pack reports casmi_files_read={man.get('casmi_files_read')}")
    if int(man.get("final_slice_t1_overlap", -1)) != 0:
        raise ValueError(f"w30a pack reports final_slice_t1_overlap={man.get('final_slice_t1_overlap')}")
    if int(man.get("truth_columns_in_tarball", -1)) != 0:
        raise ValueError(f"w30a pack reports truth_columns_in_tarball={man.get('truth_columns_in_tarball')}")
    return {
        "w30a_pack_dir": str(w30a_dir),
        "schema_version": man.get("schema_version"),
        "casmi_files_read": 0,
        "final_slice_t1_overlap": 0,
        "truth_columns_in_tarball": 0,
        "pairs_parquet": {
            "bytes": (w30a_dir / "full_union_top25_pairs.parquet").stat().st_size,
            "sha256": _sha256_file(w30a_dir / "full_union_top25_pairs.parquet"),
        },
        "scans_parquet": {
            "bytes": (w30a_dir / "up16_scans_dev23.parquet").stat().st_size,
            "sha256": _sha256_file(w30a_dir / "up16_scans_dev23.parquet"),
        },
    }


def check_stage15_to_stage2_gate(
    s15_train_summary: dict[str, Any],
    s15_eval_report: dict[str, Any],
    *,
    s15_health_rc: int,
    min_val_non_e180_hyb: float = 0.648,
    min_enveda_u16_entropy: float = 0.515,
) -> tuple[bool, dict[str, Any]]:
    """Strict Stage-1.5 -> Stage-2 gate:
       1. `s15_health_rc == 0` (22/22 `pipeline/model_health.py` PASS),
       2. `p3_pass == True` (`p3_blind == 0.0` AND `p3_stereo == 0.0`), AND
       3. (`best_val_non_e180_hyb >= 0.648` OR `enveda_u16_entropy >= 0.515`).
    """
    hist = s15_train_summary.get("history") or []
    best_val_hyb = 0.0
    if hist:
        best_ep = min(hist, key=lambda r: float((r.get("val_non_e180") or {}).get("loss", float("inf"))))
        best_val_hyb = float((best_ep.get("val_non_e180") or {}).get("hybrid_frag", 0.0))

    by_ds = (s15_eval_report.get("diagnostics_u16_native") or {}).get("by_dataset") or {}
    env = by_ds.get("enveda_natural_products") or {}
    tims = by_ds.get("timsbench_plant_standards") or {}
    env_ent = float((env.get("fg3_entropy") or {}).get("mrr25", 0.0))
    env_hyb = float((env.get("fg3_hybrid") or {}).get("mrr25", 0.0))
    tims_hyb = float((tims.get("fg3_hybrid") or {}).get("mrr25", 0.0))
    tims_ent = float((tims.get("fg3_entropy") or {}).get("mrr25", 0.0))

    p3_blind = s15_eval_report.get("p3_blind_max_abs")
    p3_stereo = s15_eval_report.get("p3_stereo_max_abs_diff")
    p3_pass = bool(
        s15_eval_report.get("p3_pass") is True
        and p3_blind is not None and float(p3_blind) == 0.0
        and p3_stereo is not None and float(p3_stereo) == 0.0
    )
    health_pass = int(s15_health_rc) == 0
    metric_pass = (best_val_hyb >= float(min_val_non_e180_hyb)) or (env_ent >= float(min_enveda_u16_entropy))
    go = bool(health_pass and p3_pass and metric_pass)
    return go, {
        "go": go,
        "s15_health_rc": int(s15_health_rc),
        "s15_health_pass": health_pass,
        "p3_blind_max_abs": p3_blind,
        "p3_stereo_max_abs_diff": p3_stereo,
        "p3_pass": p3_pass,
        "best_val_non_e180_hyb": round(best_val_hyb, 5),
        "min_val_non_e180_hyb": float(min_val_non_e180_hyb),
        "enveda_u16_entropy_mrr25": round(env_ent, 5),
        "enveda_u16_hybrid_mrr25": round(env_hyb, 5),
        "min_enveda_u16_entropy": float(min_enveda_u16_entropy),
        "timsbench_u16_hybrid_mrr25": round(tims_hyb, 5),
        "timsbench_u16_entropy_mrr25": round(tims_ent, 5),
        "metric_improved_over_ep16": metric_pass,
    }


def build_s15_s2_launch_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Verify every input SHA-256 and emit an honest pre-GPU launch plan (`0.0 CU`)."""
    work = Path(args.work_dir)
    init_ckpt = Path(args.init_ckpt)
    if not init_ckpt.is_file():
        raise FileNotFoundError(f"Missing warm-start ep16 checkpoint: {init_ckpt}")
    init_sha = _sha256_file(init_ckpt)
    if args.expected_init_sha256 and init_sha != args.expected_init_sha256:
        raise ValueError(f"Init checkpoint SHA-256 mismatch: got {init_sha}, expected {args.expected_init_sha256}")

    code_tar = build_s15_s2_code_tar(work / "fiora_g3_s15_s2_code.tar.gz")
    s1_info = verify_stage1_pack(Path(args.pack_s1), verify_sha256=True)
    s1_pinned = verify_pinned_sha256s(Path(args.pack_s1), EXPECTED_STAGE1_PACK_SHA256S, "pack_s1")
    s2_info = verify_stage2_pack(Path(args.pack_s2), verify_sha256=True)
    s2_pinned = verify_pinned_sha256s(Path(args.pack_s2), EXPECTED_STAGE2_PACK_SHA256S, "pack_s2")

    bundle_dir = Path(args.bundle_dir)
    bundle_pinned = verify_pinned_sha256s(bundle_dir, EXPECTED_DEV04_BUNDLE_SHA256S, "dev04_bundle")
    binfo = json.loads((bundle_dir / "bundle_info.json").read_text()) if (bundle_dir / "bundle_info.json").is_file() else {}
    if int(binfo.get("casmi_files_read", 0)) != 0:
        raise ValueError("dev04_bundle reports casmi_files_read != 0!")

    if not args.skip_mass_vnp:
        w30a_info = verify_w30a_phase2_pack(Path(args.w30a_pack_dir))
        w30a_pinned = verify_pinned_sha256s(Path(args.w30a_pack_dir), EXPECTED_W30A_PACK_SHA256S, "w30a_pack")
    else:
        w30a_info = {"skipped": True}
        w30a_pinned = {}

    a100_wc = compute_s15_s2_worst_case_cu(A100_S15_S2_TIMEOUTS, A100_CU_PER_HR_CLIENT)
    a100_wc_obs = compute_s15_s2_worst_case_cu(A100_S15_S2_TIMEOUTS, A100_CU_PER_HR_OBSERVED)
    l4_wc = compute_s15_s2_worst_case_cu(L4_S15_S2_TIMEOUTS, L4_CU_PER_HR_CLIENT)

    return {
        "schema_version": "w29a_s15_s2_launch_plan/v1",
        "session": args.session,
        "gpus": [g.strip() for g in args.gpus.split(",") if g.strip()],
        "init_ep16_ckpt": {
            "path": str(init_ckpt),
            "bytes": init_ckpt.stat().st_size,
            "sha256": init_sha,
        },
        "stage15_config": {
            "epochs": int(args.s15_epochs),
            "lr": float(args.s15_lr),
            "min_lr": float(args.s15_min_lr),
            "cond_emb_lr_mult": float(args.s15_cond_emb_lr_mult),
            "cond_mlp_lr_mult": float(args.s15_cond_mlp_lr_mult),
            "nak_weight": float(args.nak_weight),
            "heavy_weight": float(args.heavy_weight),
            "e180_frac": float(args.e180_frac),
            "eval_batch_size": int(args.eval_batch_size),
            "eval_null_ce_policy": str(args.null_ce_policy),
            "score_mass_vnp_u3b2": not bool(args.skip_mass_vnp),
        },
        "stage15_to_stage2_gate": {
            "require_s15_health_rc_zero": True,
            "require_p3_pass": True,
            "min_val_non_e180_hyb": float(args.gate_min_val_hyb),
            "min_enveda_u16_entropy": float(args.gate_min_enveda_ent),
            "rule": "s15_health_rc==0 AND p3_pass==True AND (val_non_e180_hyb>=0.648 OR enveda_u16_entropy>=0.515)",
        },
        "stage2_config": {
            "epochs": int(args.s2_epochs),
            "lr": float(args.s2_lr),
            "min_lr": float(args.s2_min_lr),
            "cond_emb_lr_mult": float(args.s2_cond_emb_lr_mult),
            "cond_mlp_lr_mult": float(args.s2_cond_mlp_lr_mult),
            "node_edge_lr_mult": float(args.s2_node_edge_lr_mult),
            "replay_frac": round(1.0 - float(args.s2_frac), 2),
            "stage2_real_timstof_np_frac": float(args.s2_frac),
            "e180_frac": float(args.e180_frac),
            "timstof_np_remapped_to_qtof": True,
            "zero_shot_eval_dataset_only": "timsbench_plant_standards",
            "ensemble_bundle": "fiora_g3_s15_s2_ens50.pt (0.5*s15 + 0.5*s2 raw_mean, weights_only=True)",
        },
        "a100_profile": {
            "batch_size": int(args.a100_batch_size),
            "s15_epoch_samples": int(args.a100_s15_samples),
            "s2_epoch_samples": int(args.s2_samples),
            "expected_total_minutes": "65-85 min",
            "expected_cu": "10.5-14.0 CU",
            "timeout_derived_worst_case_colab_client_12cu_hr": a100_wc,
            "timeout_derived_worst_case_observed_9_59cu_hr": a100_wc_obs["worst_case_cu"],
            "approved_ceiling_cu": min(float(args.max_cu_budget), A100_S15_S2_APPROVED_MAX_CU),
        },
        "l4_profile": {
            "batch_size": int(args.l4_batch_size),
            "s15_epoch_samples": int(args.l4_s15_samples),
            "s2_epoch_samples": int(args.s2_samples),
            "expected_total_minutes": "205-240 min (sim_cache accelerates u3+S_sel P1 ~2.5x at <=1e-9 batch-padding parity; includes exact-query-aligned dev_2_3 DB scoring)",
            "expected_cu": "9.3-11.0 CU",
            "timeout_derived_worst_case_colab_client_2_73cu_hr": l4_wc,
            "approved_ceiling_cu": min(float(args.max_cu_budget_l4), L4_S15_S2_APPROVED_MAX_CU),
        },
        "code_tar": {"path": str(code_tar), "bytes": code_tar.stat().st_size, "sha256": _sha256_file(code_tar)},
        "pinned_sha256_verification": {
            "ep16_ckpt": init_sha,
            "pack_s1": s1_pinned,
            "pack_s2": s2_pinned,
            "dev04_bundle": bundle_pinned,
            "w30a_pack": w30a_pinned,
        },
        "pack_stage1_verification": s1_info,
        "pack_stage2_verification": s2_info,
        "dev04_bundle_info": binfo,
        "w30a_phase2_pack_verification": w30a_info,
        "casmi_files_read": 0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Colab GPU runner for Wave 29A Stage-1.5 + mass_vnp + Stage-2.")
    ap.add_argument("--work-dir", type=Path, default=ROOT / "build" / "w29a_fiora_g3_graphormer")
    ap.add_argument("--init-ckpt", type=Path, default=DEFAULT_INIT_EP16_CKPT)
    ap.add_argument("--expected-init-sha256", type=str, default=EXPECTED_EP16_SHA256)
    ap.add_argument("--pack-s1", type=Path, default=DEFAULT_VERIFIED_PACK)
    ap.add_argument("--pack-s2", type=Path, default=DEFAULT_PACK_STAGE2)
    ap.add_argument("--bundle-dir", type=Path, default=DEFAULT_VERIFIED_BUNDLE)
    ap.add_argument("--w30a-pack-dir", type=Path, default=DEFAULT_W30A_PHASE2_PACK)
    ap.add_argument("--session", type=str, default=DEFAULT_SESSION_S15_S2)
    ap.add_argument("--gpus", type=str, default="A100,L4")

    # Stage-1.5 knobs
    ap.add_argument("--s15-epochs", type=int, default=8)
    ap.add_argument("--s15-lr", type=float, default=1.5e-4)
    ap.add_argument("--s15-min-lr", type=float, default=2e-6)
    ap.add_argument("--s15-cond-emb-lr-mult", type=float, default=4.0)
    ap.add_argument("--s15-cond-mlp-lr-mult", type=float, default=2.0)
    ap.add_argument("--a100-batch-size", type=int, default=256)
    ap.add_argument("--l4-batch-size", type=int, default=128)
    ap.add_argument("--a100-s15-samples", type=int, default=256000)
    ap.add_argument("--l4-s15-samples", type=int, default=256000)
    ap.add_argument("--nak-weight", type=float, default=2.5)
    ap.add_argument("--heavy-weight", type=float, default=1.5)
    ap.add_argument("--e180-frac", type=float, default=0.22)
    ap.add_argument("--eval-batch-size", type=int, default=64)
    ap.add_argument("--null-ce-policy", choices=("native", "stepped204060", "merge204060"), default="merge204060")
    ap.add_argument("--skip-mass-vnp", action="store_true")

    # Stage-1.5 -> Stage-2 gate
    ap.add_argument("--gate-min-val-hyb", type=float, default=0.648)
    ap.add_argument("--gate-min-enveda-ent", type=float, default=0.515)
    ap.add_argument("--stage15-only", action="store_true")

    # Stage-2 knobs
    ap.add_argument("--s2-epochs", type=int, default=3)
    ap.add_argument("--s2-lr", type=float, default=8e-5)
    ap.add_argument("--s2-min-lr", type=float, default=8e-6)
    ap.add_argument("--s2-cond-emb-lr-mult", type=float, default=5.0)
    ap.add_argument("--s2-cond-mlp-lr-mult", type=float, default=2.5)
    ap.add_argument("--s2-node-edge-lr-mult", type=float, default=2.5)
    ap.add_argument("--s2-frac", type=float, default=0.30)
    ap.add_argument("--s2-samples", type=int, default=256000)

    # Budgets & dry run
    ap.add_argument("--max-cu-budget", type=float, default=A100_S15_S2_APPROVED_MAX_CU)
    ap.add_argument("--max-cu-budget-l4", type=float, default=L4_S15_S2_APPROVED_MAX_CU)
    ap.add_argument("--dry-run", action="store_true", help="Verify all inputs & emit launch plan (0.0 CU).")
    ap.add_argument("--plan-out", type=Path, default=None)
    args = ap.parse_args(argv)

    plan = build_s15_s2_launch_plan(args)
    if args.plan_out is not None:
        args.plan_out.parent.mkdir(parents=True, exist_ok=True)
        args.plan_out.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0

    work = Path(args.work_dir)
    pack_s1 = Path(args.pack_s1)
    pack_s2 = Path(args.pack_s2)
    bundle_dir = Path(args.bundle_dir)
    w30a_dir = Path(args.w30a_pack_dir)
    code_tar = work / "fiora_g3_s15_s2_code.tar.gz"
    bundle_tar = _make_tar(bundle_dir, work / "dev04_bundle.tar")

    out_local = work / "colab_out_s15_s2"
    s15_local = out_local / "stage15"
    vnp_local = out_local / "mass_vnp"
    s2_local = out_local / "stage2"
    for d in (out_local, s15_local, vnp_local, s2_local):
        d.mkdir(parents=True, exist_ok=True)

    gpu_list = tuple(g.strip() for g in args.gpus.split(",") if g.strip())
    has_a100_req = any(g.upper() in ("A100", "H100") for g in gpu_list)
    init_session_cu = (
        min(float(args.max_cu_budget), A100_S15_S2_APPROVED_MAX_CU)
        if has_a100_req
        else min(float(args.max_cu_budget_l4), L4_S15_S2_APPROVED_MAX_CU)
    )

    with ColabSession(
        args.session,
        out_local / "colab_meta",
        gpus=gpu_list,
        alloc_timeout=300,
        max_cu_budget=init_session_cu,
        ledger_path=out_local / "cu_ledger_s15_s2.jsonl",
        ledger_extra={"experiment": "w29a_fiora_g3_s15_s2"},
        log=_log,
    ) as sess:
        is_a100 = (sess.allocated_gpu or "").upper() in ("A100", "H100")
        timeouts = A100_S15_S2_TIMEOUTS if is_a100 else L4_S15_S2_TIMEOUTS
        eff_max_cu = min(float(args.max_cu_budget), A100_S15_S2_APPROVED_MAX_CU) if is_a100 else min(float(args.max_cu_budget_l4), L4_S15_S2_APPROVED_MAX_CU)
        # Dynamically tighten session-level CU cap to match the actually allocated GPU (16.5 L4 / 39.0 A100)!
        sess.max_cu_budget = eff_max_cu
        eff_bs = int(args.a100_batch_size) if is_a100 else int(args.l4_batch_size)
        eff_s15_samples = int(args.a100_s15_samples) if is_a100 else int(args.l4_s15_samples)
        eff_eval_bs = max(1, min(eff_bs, int(args.eval_batch_size)))
        _log(
            f"Allocated GPU={sess.allocated_gpu} on -s {sess.session} "
            f"(bs={eff_bs}, eval_bs={eff_eval_bs}, s15_samples={eff_s15_samples}, max_cu={eff_max_cu}, timeouts={timeouts})"
        )

        setup_py = f"""
import importlib.util, os, subprocess, sys, torch
for sub in ("pack_s1", "pack_s2", "dev04_bundle", "w30a_pack", "init", "ckpt_s15", "ckpt_s2", "eval_s15", "eval_vnp", "eval_s2", "jobs"):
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

        _log("Uploading code tarball, ep16 warm-start ckpt, verified Stage-1 pack, dev04_bundle, and w30a pairs...")
        sess.upload_file_chunked(code_tar, f"{REMOTE_ROOT}/code.tar.gz")
        sess.upload_file_chunked(Path(args.init_ckpt), f"{REMOTE_ROOT}/init/fiora_g3_ep16_best.pt")
        sess.upload_file_chunked(pack_s1 / "manifest.json", f"{REMOTE_ROOT}/pack_s1/manifest.json")
        sess.upload_file_chunked(pack_s1 / "molecules.parquet", f"{REMOTE_ROOT}/pack_s1/molecules.parquet")
        sess.upload_file_chunked(pack_s1 / "spectra.npz", f"{REMOTE_ROOT}/pack_s1/spectra.npz")
        sess.upload_file_chunked(pack_s1 / "metasci_zs.npz", f"{REMOTE_ROOT}/pack_s1/metasci_zs.npz")
        sess.upload_file_chunked(pack_s1 / "metasci_zs_molecules.parquet", f"{REMOTE_ROOT}/pack_s1/metasci_zs_molecules.parquet")
        sess.upload_file_chunked(bundle_tar, f"{REMOTE_ROOT}/dev04_bundle.tar")
        if not args.skip_mass_vnp:
            sess.upload_file_chunked(w30a_dir / "full_union_top25_pairs.parquet", f"{REMOTE_ROOT}/w30a_pack/full_union_top25_pairs.parquet")
            sess.upload_file_chunked(w30a_dir / "up16_scans_dev23.parquet", f"{REMOTE_ROOT}/w30a_pack/up16_scans_dev23.parquet")

        sess.exec_python(
            f"import os, tarfile\n"
            f"with tarfile.open({REMOTE_ROOT!r}+'/code.tar.gz','r:gz') as tf: tf.extractall({REMOTE_ROOT!r})\n"
            f"with tarfile.open({REMOTE_ROOT!r}+'/dev04_bundle.tar','r:') as tf: tf.extractall({REMOTE_ROOT!r}+'/dev04_bundle')\n"
            f"os.remove({REMOTE_ROOT!r}+'/dev04_bundle.tar')\n"
            f"print('UNPACK_OK', flush=True)\n",
            remote_timeout=90,
            local_timeout=120,
        )

        try:
            # ---- Step 1: Stage-1.5 Cosine Tail (`ep 17..24`, 100% leak-free Stage-1 pack) ----
            s15_cmd = (
                "{ "
                f"cd {REMOTE_ROOT} && "
                f"python3 -u pipeline/fiora_g3/train_stage15_stage2.py "
                f"--stage stage15 "
                f"--init-ckpt {REMOTE_ROOT}/init/fiora_g3_ep16_best.pt "
                f"--pack {REMOTE_ROOT}/pack_s1 "
                f"--out {REMOTE_ROOT}/ckpt_s15 "
                f"--epochs {args.s15_epochs} "
                f"--batch-size {eff_bs} "
                f"--lr {args.s15_lr} "
                f"--min-lr {args.s15_min_lr} "
                f"--cond-emb-lr-mult {args.s15_cond_emb_lr_mult} "
                f"--cond-mlp-lr-mult {args.s15_cond_mlp_lr_mult} "
                f"--nak-weight {args.nak_weight} "
                f"--heavy-weight {args.heavy_weight} "
                f"--e180-frac {args.e180_frac} "
                f"--max-epoch-samples {eff_s15_samples} "
                f"--n-proc 8; "
                "}"
            )
            _log(f"Launching Stage-1.5 training ({args.s15_epochs} epochs, timeout={timeouts['s15_train']}s)...")
            sess.launch_detached(s15_cmd, job_prefix=f"{REMOTE_ROOT}/jobs/s15_train")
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
                        (f"{REMOTE_ROOT}/ckpt_s15/fiora_g3_s15_best.pt", s15_local / "fiora_g3_s15_best.pt"),
                        (f"{REMOTE_ROOT}/ckpt_s15/fiora_g3_s15_best.record.json", s15_local / "fiora_g3_s15_best.record.json"),
                        (f"{REMOTE_ROOT}/ckpt_s15/train_summary_s15.json", s15_local / "train_summary_s15.json"),
                    ],
                )
            finally:
                _log("Checkpoint-first download of Stage-1.5 weights & records BEFORE eval...")
                _safe_download_files(
                    sess,
                    [
                        (f"{REMOTE_ROOT}/ckpt_s15/fiora_g3_s15_best.pt", s15_local / "fiora_g3_s15_best.pt"),
                        (f"{REMOTE_ROOT}/ckpt_s15/fiora_g3_s15_best.record.json", s15_local / "fiora_g3_s15_best.record.json"),
                        (f"{REMOTE_ROOT}/ckpt_s15/fiora_g3_s15_last.pt", s15_local / "fiora_g3_s15_last.pt"),
                        (f"{REMOTE_ROOT}/ckpt_s15/fiora_g3_s15_last.record.json", s15_local / "fiora_g3_s15_last.record.json"),
                        (f"{REMOTE_ROOT}/ckpt_s15/train_summary_s15.json", s15_local / "train_summary_s15.json"),
                    ],
                )

            # Audit Stage-1.5 health remotely AND locally
            r_mh15 = sess.exec_python(
                f"import subprocess, sys; r = subprocess.run([sys.executable, '-u', '{REMOTE_ROOT}/pipeline/model_health.py', '{REMOTE_ROOT}/ckpt_s15/fiora_g3_s15_best.record.json']); print('S15_HEALTH_RC:' + str(r.returncode))",
                remote_timeout=60,
                local_timeout=90,
                check=False,
            )
            s15_health_rc = 1
            for ln in (r_mh15.stdout or "").splitlines():
                if ln.startswith("S15_HEALTH_RC:"):
                    try:
                        s15_health_rc = int(ln.split(":", 1)[1].strip())
                    except ValueError:
                        s15_health_rc = 1
            s15_rec_local = s15_local / "fiora_g3_s15_best.record.json"
            if run_local_model_health_cli(s15_rec_local) != 0:
                s15_health_rc = 1
            _log(f"Stage-1.5 model_health.py rc={s15_health_rc}")

            # ---- Step 2: Stage-1.5 Full dev04_cube Eval (`merge204060` + `sim_cache` + P3 + MetaSci + parity) ----
            s15_eval_cmd = (
                "{ "
                f"cd {REMOTE_ROOT} && "
                f"python3 -u pipeline/fiora_g3/eval_gpu.py score "
                f"--ckpt {REMOTE_ROOT}/ckpt_s15/fiora_g3_s15_best.pt "
                f"--bundle {REMOTE_ROOT}/dev04_bundle "
                f"--out {REMOTE_ROOT}/eval_s15 "
                f"--metasci-dir {REMOTE_ROOT}/pack_s1 "
                f"--mode full --device cuda --batch-size {eff_eval_bs} --n-proc 8 "
                f"--null-ce-policy {args.null_ce_policy}; "
                "}"
            )
            _log(f"Launching Stage-1.5 full dev04 scoring (null_ce={args.null_ce_policy}, bs={eff_eval_bs}, timeout={timeouts['s15_eval']}s)...")
            sess.launch_detached(s15_eval_cmd, job_prefix=f"{REMOTE_ROOT}/jobs/s15_eval")
            try:
                sess.poll_remote_job(
                    job_prefix=f"{REMOTE_ROOT}/jobs/s15_eval",
                    timeout_seconds=timeouts["s15_eval"],
                    stall_timeout_seconds=1200,
                    poll_interval_seconds=30,
                    allow_long_timeout=True,
                    max_cu_budget=eff_max_cu,
                )
            finally:
                _safe_download_files(
                    sess,
                    [
                        (f"{REMOTE_ROOT}/eval_s15/dev04_scores_full.parquet", s15_local / "dev04_scores_full_s15.parquet"),
                        (f"{REMOTE_ROOT}/eval_s15/s_sel_p1_null_scores.parquet", s15_local / "s_sel_p1_null_scores_s15.parquet"),
                        (f"{REMOTE_ROOT}/eval_s15/eval_full_report.json", s15_local / "eval_full_report_s15.json"),
                    ],
                )

            # ---- Step 3: Stage-1.5 `mass_vnp` (`w30a top25_U3_B2_bio` + exact-query-aligned DB anchors) ----
            if not args.skip_mass_vnp:
                vnp_cmd = (
                    "{ "
                    f"cd {REMOTE_ROOT} && "
                    f"python3 -u pipeline/fiora_g3/infer.py score-mass-vnp "
                    f"--ckpt {REMOTE_ROOT}/ckpt_s15/fiora_g3_s15_best.pt "
                    f"--pairs {REMOTE_ROOT}/w30a_pack/full_union_top25_pairs.parquet "
                    f"--scans {REMOTE_ROOT}/w30a_pack/up16_scans_dev23.parquet "
                    f"--db-candidates {REMOTE_ROOT}/dev04_bundle/candidates.parquet "
                    f"--dev04-scores {REMOTE_ROOT}/eval_s15/dev04_scores_full.parquet "
                    f"--dev04-queries {REMOTE_ROOT}/dev04_bundle/queries_up_to_16_spectra.parquet "
                    f"--out {REMOTE_ROOT}/eval_vnp "
                    f"--device cuda --batch-size {eff_eval_bs} --n-proc 8 "
                    f"--null-ce-policy {args.null_ce_policy}; "
                    "}"
                )
                _log(f"Launching Stage-1.5 mass_vnp U3_B2_bio scoring (timeout={timeouts['s15_vnp']}s)...")
                sess.launch_detached(vnp_cmd, job_prefix=f"{REMOTE_ROOT}/jobs/s15_vnp")
                try:
                    sess.poll_remote_job(
                        job_prefix=f"{REMOTE_ROOT}/jobs/s15_vnp",
                        timeout_seconds=timeouts["s15_vnp"],
                        stall_timeout_seconds=900,
                        poll_interval_seconds=25,
                        allow_long_timeout=True,
                        max_cu_budget=eff_max_cu,
                    )
                finally:
                    _safe_download_files(
                        sess,
                        [
                            (f"{REMOTE_ROOT}/eval_vnp/top25_U3_B2_bio_fg3_s15_dev23.parquet", vnp_local / "top25_U3_B2_bio_fg3_s15_dev23.parquet"),
                            (f"{REMOTE_ROOT}/eval_vnp/dev23_db_shortlist_fg3_s15.parquet", vnp_local / "dev23_db_shortlist_fg3_s15.parquet"),
                            (f"{REMOTE_ROOT}/eval_vnp/mass_vnp_s15_report.json", vnp_local / "mass_vnp_s15_report.json"),
                        ],
                    )

            # ---- Step 4: Strict Stage-1.5 -> Stage-2 Gate ----
            s15_tsum = json.loads((s15_local / "train_summary_s15.json").read_text())
            s15_erep = json.loads((s15_local / "eval_full_report_s15.json").read_text())
            go_s2, gate_rec = check_stage15_to_stage2_gate(
                s15_tsum,
                s15_erep,
                s15_health_rc=s15_health_rc,
                min_val_non_e180_hyb=args.gate_min_val_hyb,
                min_enveda_u16_entropy=args.gate_min_enveda_ent,
            )
            (s15_local / "stage15_to_stage2_gate.json").write_text(json.dumps(gate_rec, indent=2, sort_keys=True) + "\n")
            _log("STAGE-1.5 -> STAGE-2 GATE:\n" + json.dumps(gate_rec, indent=2, sort_keys=True))

            if (not go_s2) or args.stage15_only:
                _log(f"Stopping cleanly after Stage-1.5 (go_s2={go_s2}, stage15_only={args.stage15_only}).")
                return 0

            # ---- Step 5: Upload audited `pack_stage2` & run Stage-2 Real-timsTOF-NP fine-tune (3 epochs) ----
            _log("Stage-1.5 gate PASSED! Uploading Opus-audited pack_stage2...")
            sess.upload_file_chunked(pack_s2 / "manifest.json", f"{REMOTE_ROOT}/pack_s2/manifest.json")
            sess.upload_file_chunked(pack_s2 / "molecules.parquet", f"{REMOTE_ROOT}/pack_s2/molecules.parquet")
            sess.upload_file_chunked(pack_s2 / "spectra.npz", f"{REMOTE_ROOT}/pack_s2/spectra.npz")

            s2_cmd = (
                "{ "
                f"cd {REMOTE_ROOT} && "
                f"python3 -u pipeline/fiora_g3/train_stage15_stage2.py "
                f"--stage stage2 "
                f"--init-ckpt {REMOTE_ROOT}/ckpt_s15/fiora_g3_s15_best.pt "
                f"--pack {REMOTE_ROOT}/pack_s2 "
                f"--out {REMOTE_ROOT}/ckpt_s2 "
                f"--epochs {args.s2_epochs} "
                f"--batch-size {eff_bs} "
                f"--lr {args.s2_lr} "
                f"--min-lr {args.s2_min_lr} "
                f"--cond-emb-lr-mult {args.s2_cond_emb_lr_mult} "
                f"--cond-mlp-lr-mult {args.s2_cond_mlp_lr_mult} "
                f"--node-edge-lr-mult {args.s2_node_edge_lr_mult} "
                f"--nak-weight {args.nak_weight} "
                f"--heavy-weight {args.heavy_weight} "
                f"--e180-frac {args.e180_frac} "
                f"--stage2-frac {args.s2_frac} "
                f"--max-epoch-samples {args.s2_samples} "
                f"--n-proc 8; "
                "}"
            )
            _log(f"Launching Stage-2 Real-timsTOF-NP fine-tune ({args.s2_epochs} epochs, timeout={timeouts['s2_train']}s)...")
            sess.launch_detached(s2_cmd, job_prefix=f"{REMOTE_ROOT}/jobs/s2_train")
            try:
                sess.poll_remote_job(
                    job_prefix=f"{REMOTE_ROOT}/jobs/s2_train",
                    timeout_seconds=timeouts["s2_train"],
                    stall_timeout_seconds=1200,
                    poll_interval_seconds=45,
                    allow_long_timeout=True,
                    max_cu_budget=eff_max_cu,
                )
            finally:
                _log("Checkpoint-first download of Stage-2 weights & records BEFORE zero-shot TIMS Bench eval...")
                _safe_download_files(
                    sess,
                    [
                        (f"{REMOTE_ROOT}/ckpt_s2/fiora_g3_s2_best.pt", s2_local / "fiora_g3_s2_best.pt"),
                        (f"{REMOTE_ROOT}/ckpt_s2/fiora_g3_s2_best.record.json", s2_local / "fiora_g3_s2_best.record.json"),
                        (f"{REMOTE_ROOT}/ckpt_s2/fiora_g3_s2_ep01.record.json", s2_local / "fiora_g3_s2_ep01.record.json"),
                        (f"{REMOTE_ROOT}/ckpt_s2/fiora_g3_s2_ep02.record.json", s2_local / "fiora_g3_s2_ep02.record.json"),
                        (f"{REMOTE_ROOT}/ckpt_s2/fiora_g3_s2_ep03.record.json", s2_local / "fiora_g3_s2_ep03.record.json"),
                        (f"{REMOTE_ROOT}/ckpt_s2/train_summary_s2.json", s2_local / "train_summary_s2.json"),
                    ],
                )

            # ---- Step 5b: Enforce official Stage-2 `model_health.py` CLI gate BEFORE ensemble build & eval! ----
            r_mh2 = sess.exec_python(
                f"import subprocess, sys; r = subprocess.run([sys.executable, '-u', '{REMOTE_ROOT}/pipeline/model_health.py', '{REMOTE_ROOT}/ckpt_s2/fiora_g3_s2_best.record.json']); print('S2_HEALTH_RC:' + str(r.returncode))",
                remote_timeout=60,
                local_timeout=90,
                check=False,
            )
            s2_health_rc = 1
            for ln in (r_mh2.stdout or "").splitlines():
                if ln.startswith("S2_HEALTH_RC:"):
                    try:
                        s2_health_rc = int(ln.split(":", 1)[1].strip())
                    except ValueError:
                        s2_health_rc = 1
            s2_rec_local = s2_local / "fiora_g3_s2_best.record.json"
            if run_local_model_health_cli(s2_rec_local) != 0:
                s2_health_rc = 1
            s2_gate = {"s2_health_rc": int(s2_health_rc), "s2_health_pass": bool(s2_health_rc == 0)}
            (s2_local / "stage2_health_gate.json").write_text(json.dumps(s2_gate, indent=2, sort_keys=True) + "\n")
            _log(f"Stage-2 model_health.py CLI rc={s2_health_rc} (fail-closed gate before ensemble & eval)")
            if s2_health_rc != 0:
                _log("BLOCKED: Stage-2 failed model_health.py! Skipping 50/50 ensemble build & Stage-2 evaluation.")
                return 2

            # ---- Step 6: Build 50/50 ensemble bundle & score strictly 100% zero-shot TIMS Bench 17 ----
            s2_eval_cmd = (
                "{ "
                f"cd {REMOTE_ROOT} && "
                f"python3 -u pipeline/fiora_g3/infer.py eval-stage2-timsbench "
                f"--s15 {REMOTE_ROOT}/ckpt_s15/fiora_g3_s15_best.pt "
                f"--s2 {REMOTE_ROOT}/ckpt_s2/fiora_g3_s2_best.pt "
                f"--bundle {REMOTE_ROOT}/dev04_bundle "
                f"--out {REMOTE_ROOT}/eval_s2 "
                f"--device cuda --batch-size {eff_eval_bs} --n-proc 4 "
                f"--null-ce-policy {args.null_ce_policy}; "
                "}"
            )
            _log(f"Building fiora_g3_s15_s2_ens50.pt & scoring zero-shot TIMS Bench 17 (timeout={timeouts['s2_eval']}s)...")
            sess.launch_detached(s2_eval_cmd, job_prefix=f"{REMOTE_ROOT}/jobs/s2_eval")
            try:
                sess.poll_remote_job(
                    job_prefix=f"{REMOTE_ROOT}/jobs/s2_eval",
                    timeout_seconds=timeouts["s2_eval"],
                    stall_timeout_seconds=600,
                    poll_interval_seconds=20,
                    allow_long_timeout=True,
                    max_cu_budget=eff_max_cu,
                )
            finally:
                _safe_download_files(
                    sess,
                    [
                        (f"{REMOTE_ROOT}/eval_s2/fiora_g3_s15_s2_ens50.pt", s2_local / "fiora_g3_s15_s2_ens50.pt"),
                        (f"{REMOTE_ROOT}/eval_s2/fiora_g3_s15_s2_ens50_manifest.json", s2_local / "fiora_g3_s15_s2_ens50_manifest.json"),
                        (f"{REMOTE_ROOT}/eval_s2/timsbench_scores_s2_ens50.parquet", s2_local / "timsbench_scores_s2_ens50.parquet"),
                        (f"{REMOTE_ROOT}/eval_s2/eval_stage2_timsbench_report.json", s2_local / "eval_stage2_timsbench_report.json"),
                    ],
                )
            _log("ALL STAGE-1.5 + MASS_VNP + STAGE-2 DOWNLOADS COMPLETE — releasing Colab VM!")
        finally:
            salvage_pairs = [
                (f"{REMOTE_ROOT}/ckpt_s15/fiora_g3_s15_best.pt", s15_local / "fiora_g3_s15_best.pt"),
                (f"{REMOTE_ROOT}/ckpt_s15/fiora_g3_s15_best.record.json", s15_local / "fiora_g3_s15_best.record.json"),
                (f"{REMOTE_ROOT}/ckpt_s15/train_summary_s15.json", s15_local / "train_summary_s15.json"),
                (f"{REMOTE_ROOT}/eval_s15/dev04_scores_full.parquet", s15_local / "dev04_scores_full_s15.parquet"),
                (f"{REMOTE_ROOT}/eval_s15/s_sel_p1_null_scores.parquet", s15_local / "s_sel_p1_null_scores_s15.parquet"),
                (f"{REMOTE_ROOT}/eval_s15/eval_full_report.json", s15_local / "eval_full_report_s15.json"),
                (f"{REMOTE_ROOT}/eval_vnp/top25_U3_B2_bio_fg3_s15_dev23.parquet", vnp_local / "top25_U3_B2_bio_fg3_s15_dev23.parquet"),
                (f"{REMOTE_ROOT}/eval_vnp/mass_vnp_s15_report.json", vnp_local / "mass_vnp_s15_report.json"),
                (f"{REMOTE_ROOT}/ckpt_s2/fiora_g3_s2_best.pt", s2_local / "fiora_g3_s2_best.pt"),
                (f"{REMOTE_ROOT}/ckpt_s2/fiora_g3_s2_best.record.json", s2_local / "fiora_g3_s2_best.record.json"),
                (f"{REMOTE_ROOT}/ckpt_s2/train_summary_s2.json", s2_local / "train_summary_s2.json"),
                (f"{REMOTE_ROOT}/eval_s2/fiora_g3_s15_s2_ens50.pt", s2_local / "fiora_g3_s15_s2_ens50.pt"),
                (f"{REMOTE_ROOT}/eval_s2/eval_stage2_timsbench_report.json", s2_local / "eval_stage2_timsbench_report.json"),
            ]
            missing_local = [(rp, lp) for rp, lp in salvage_pairs if not lp.is_file()]
            if missing_local:
                _log(f"Running final salvage for {len(missing_local)} un-downloaded artifact(s)...")
                _safe_download_files(sess, missing_local)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
