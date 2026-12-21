"""Autonomous Colab GPU launcher for `RingExo-Fwd v4` (`w31a-ringexo-fwd-v4`).

Uses `pipeline/colab_client.py` (isolated `--config`, chunked SHA-256 upload/download,
detached job polling with stall watchdog, CU ledger, checkpoint-first downloads BEFORE
eval, `try / finally` salvage, and guaranteed `colab stop` on exit).

Strict locks & budget accounting:
  - Session name: `-s w31a-ringexo-stage1`
  - GPUs: `--gpus A100,L4`
  - Honest timeout-derived worst-case CU ceilings using `colab_client.APPROX_CU_PER_HR`:
      * A100 (`12.0 CU/hr` in `colab_client.py`, `9.59 CU/hr` observed live):
        expected `16.0-24.0 CU` (full 24-ep + `score_full` in one session); worst-case timeout-derived
        ceiling `55.40 CU` (`44.27 CU` at observed `9.59 CU/hr`, from sum of stage timeouts
        `3600+900+7200+3900s` + `180s` grace/stage + `300s` setup = `16,620s`)
      * L4 (`2.73 CU/hr` in `colab_client.py`): expected `6.0-10.0 CU`; worst-case timeout-derived ceiling `18.06 CU`
        (from sum of stage timeouts `5400+1500+9000+6900s` + `180s` grace/stage + `300s` setup = `23,820s`)
  - Reuses the already-verified, 100% leak-free Wave 28A Stage-1 pack & `dev04_bundle`
  - Strict Phase-0 Kill-Gate at Epoch 6 on trimmed gating cohort (`Enveda 168 + TIMS Bench 17`, `<2 min`):
      * `enveda_u16_hybrid >= 0.40` (strictly `ringexo_hybrid`, NOT `max(hybrid, entropy)`)
      * `p0_health_rc == 0` (`pipeline/model_health.py` PASS)
      * `p3_pass is True` (`p3_blind_max_abs == 0.0` AND `p3_stereo_max_abs_diff == 0.0`)
  - Checkpoint-first downloads RIGHT AFTER training BEFORE eval, plus final salvage in `try / finally`
  - Supports `--dry-run` (`0.0 CU`, zero network calls) to validate inputs & write launch plan.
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

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import model_health as MH  # noqa: E402
from pipeline.colab_client import APPROX_CU_PER_HR, ColabSession  # noqa: E402
from pipeline.ringexo_fwd.infer import DEFAULT_NULL_CE_POLICY, VALID_NULL_CE_POLICIES  # noqa: E402

DEFAULT_SESSION = "w31a-ringexo-stage1"
REMOTE_ROOT = "/content/ringexo_fwd"

# Pinned salvaged Ep-5 resume checkpoint (verified L4 run, val_non=0.61864, model_health PASS, 4.72 CU)
PINNED_EP5_RESUME_PATH = ROOT / "build" / "w31a_ringexo_fwd_v4" / "ep5_salvage" / "ringexo_v4_resume.pt"
PINNED_EP5_RESUME_BYTES = 612470693
PINNED_EP5_RESUME_SHA256 = "43e906a1ac1ef5374666cdb2067a32f7a25da477a9b3377507e7179be2e080dd"

# Single source of truth for stage timeouts & honest timeout-derived CU ceilings
A100_TIMEOUTS: dict[str, int] = {
    "phase0_train": 3600,  # expected ~28-35 min (precompute + 6 ep x 256k @ bs=192)
    "phase0_eval": 900,    # trimmed 185-mol Enveda+TIMS u16 (<2 min expected)
    "train_full": 7200,    # remaining 18 epochs (~70-90 min expected)
    "score_full": 3900,    # full dev04 u16+u3+P1+MetaSci+P3+parity in BF16 (~10-18 min expected)
}
A100_TIMEOUTS_RESUME: dict[str, int] = {
    "phase0_train": 1200,  # precompute (~3.4 min) + 1 ep (Ep 6 ~5 min) -> ~9 min expected
    "phase0_eval": 900,    # trimmed 185-mol Enveda+TIMS u16 (<2 min expected)
    "train_full": 7200,    # remaining 18 epochs (Ep 7..24 ~70-90 min expected)
    "score_full": 3900,    # full dev04 u16+u3+P1+MetaSci+P3+parity in BF16 (~10-18 min expected)
}
L4_TIMEOUTS: dict[str, int] = {
    "phase0_train": 5400,  # expected ~55-75 min (6 ep x 224k @ bs=144)
    "phase0_eval": 1500,   # trimmed 185-mol Enveda+TIMS u16 (<3 min expected)
    "train_full": 8400,    # up to 10 epochs cleanly on L4 (Ep 7..16 @ bs=144, ~110 min expected)
    "score_full": 6900,    # full dev04 u16+u3+P1+MetaSci+P3+parity in BF16 (~20-30 min expected)
}
L4_TIMEOUTS_RESUME: dict[str, int] = {
    "phase0_train": 1800,  # precompute (~3.5 min) + 1 ep (Ep 6 @ bs=144 ~12 min) -> ~16 min expected
    "phase0_eval": 1500,   # trimmed 185-mol Enveda+TIMS u16 (<3 min expected)
    "train_full": 8400,    # 10 epochs cleanly on L4 (Ep 7..16 @ bs=144, ~110 min expected)
    "score_full": 6900,    # full dev04 u16+u3+P1+MetaSci+P3+parity in BF16 (~20-30 min expected)
}
STAGE_GRACE_S = 180
SETUP_OVERHEAD_S = 300

A100_CU_PER_HR_CLIENT = float(APPROX_CU_PER_HR["A100"])   # 12.0 conservative (colab_client.py)
A100_CU_PER_HR_OBSERVED = 9.59                            # observed live A100 billing
L4_CU_PER_HR_CLIENT = float(APPROX_CU_PER_HR["L4"])       # 2.73 (colab_client.py)

A100_APPROVED_MAX_CU = 56.0
L4_APPROVED_MAX_CU = 20.0

DEFAULT_VERIFIED_PACK = Path(
    "/home/dean/mass-spec-w28a-massformer-bidir-np/build/w28a_massformer_bidir_np/pack"
)
DEFAULT_VERIFIED_BUNDLE = Path(
    "/home/dean/mass-spec-w28a-massformer-bidir-np/build/w28a_massformer_bidir_np/dev04_bundle"
)

COLAB_CODE_FILES: tuple[str, ...] = (
    "pipeline/__init__.py",
    "pipeline/model_health.py",
    "pipeline/ringexo_fwd/__init__.py",
    "pipeline/ringexo_fwd/featurizer.py",
    "pipeline/ringexo_fwd/model.py",
    "pipeline/ringexo_fwd/loss.py",
    "pipeline/ringexo_fwd/dataset.py",
    "pipeline/ringexo_fwd/train.py",
    "pipeline/ringexo_fwd/infer.py",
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
    """Compute exact timeout-derived worst-case runtime & CU ceiling from stage timeouts."""
    n_stages = len(timeouts)
    total_s = int(sum(timeouts.values()) + n_stages * STAGE_GRACE_S + SETUP_OVERHEAD_S)
    total_hr = total_s / 3600.0
    return {
        "stage_timeouts_s": dict(timeouts),
        "grace_per_stage_s": STAGE_GRACE_S,
        "setup_overhead_s": SETUP_OVERHEAD_S,
        "worst_case_total_seconds": total_s,
        "worst_case_total_hours": round(total_hr, 3),
        "cu_per_hr": cu_per_hr,
        "worst_case_cu": round(total_hr * cu_per_hr, 2),
    }


def build_code_tar(tar_path: Path) -> Path:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w:gz") as tf:
        for rel in COLAB_CODE_FILES:
            p = ROOT / rel
            if not p.is_file():
                raise FileNotFoundError(f"Missing required Colab code file: {p}")
            tf.add(p, arcname=rel)
    _log(f"Built code tarball {tar_path.name} ({tar_path.stat().st_size / 1e3:.1f} KB, {len(COLAB_CODE_FILES)} files)")
    return tar_path


def _safe_download_files(sess: ColabSession, pairs: list[tuple[str, Path]]) -> list[str]:
    if not pairs:
        return []
    rpaths = [rp for rp, _ in pairs]
    chk = sess.exec_python(
        f"import json, os; print('EXISTS:' + json.dumps([p for p in {rpaths!r} if os.path.isfile(p)]))",
        remote_timeout=30,
        local_timeout=45,
        check=False,
    )
    existing: set[str] = set()
    for ln in (chk.stdout or "").splitlines():
        if ln.startswith("EXISTS:"):
            try:
                existing = set(json.loads(ln[len("EXISTS:") :]))
            except Exception:
                pass
    saved: list[str] = []
    for rp, lp in pairs:
        if rp in existing:
            try:
                lp.parent.mkdir(parents=True, exist_ok=True)
                sess.download_file_chunked(rp, lp)
                saved.append(str(lp))
            except Exception as exc:
                _log(f"WARNING: failed downloading {rp} -> {lp}: {exc}")
    return saved


def _make_tar(src_dir: Path, tar_path: Path) -> Path:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w") as tf:
        for p in sorted(src_dir.iterdir()):
            if p.is_file():
                if "casmi" in p.name.lower() or "sealed" in p.name.lower():
                    raise PermissionError(f"Refused tarring forbidden file: {p}")
                tf.add(p, arcname=p.name)
    _log(f"Tarred {src_dir.name} -> {tar_path.name} ({tar_path.stat().st_size / 1e6:.1f} MB)")
    return tar_path


def verify_stage1_pack(pack_dir: Path, *, verify_sha256: bool = True) -> dict[str, Any]:
    """Programmatically verify Stage-1 pack manifest, anti-leakage locks, and SHA-256 checksums."""
    man_path = pack_dir / "manifest.json"
    if not man_path.is_file():
        raise FileNotFoundError(f"Missing pack manifest: {man_path}")
    man = json.loads(man_path.read_text())
    if int(man.get("casmi_files_read", -1)) != 0:
        raise ValueError(f"Pack manifest casmi_files_read != 0: {man.get('casmi_files_read')}")
    al = man.get("anti_leakage", {})
    for k, v in al.items():
        if "overlap" in k and int(v) != 0:
            raise ValueError(f"Pack manifest reports non-zero leakage {k}={v}")
    if int(man.get("timstof_conditioning_rule", {}).get("remaining_non_e180_null_ce_timstof", -1)) != 0:
        raise ValueError("Pack violates Wave 25A timsTOF rule (remaining_non_e180_null_ce_timstof != 0)")

    file_checks: dict[str, Any] = {}
    for fn, finfo in man.get("files", {}).items():
        p = pack_dir / fn
        if not p.is_file():
            raise FileNotFoundError(f"Missing pack file: {p}")
        sz = p.stat().st_size
        if sz != int(finfo["bytes"]):
            raise ValueError(f"Size mismatch for {p}: {sz} != {finfo['bytes']}")
        if verify_sha256:
            h = _sha256_file(p)
            if h != str(finfo["sha256"]):
                raise ValueError(f"SHA-256 mismatch for {p}: {h} != {finfo['sha256']}")
            file_checks[fn] = {"bytes": sz, "sha256": h, "sha256_ok": True}
        else:
            file_checks[fn] = {"bytes": sz, "sha256_ok": None}
    return {
        "pack_dir": str(pack_dir),
        "schema_version": man.get("schema_version"),
        "stage": man.get("stage"),
        "counts": man.get("counts", {}),
        "anti_leakage_zero_overlap_verified": True,
        "casmi_files_read": 0,
        "files": file_checks,
    }


PINNED_DEV04_BUNDLE_FILES: dict[str, dict[str, Any]] = {
    "candidates.parquet": {
        "bytes": 20342284,
        "sha256": "97d524f69d7254f7c20083148c887709bb111777e9c960069f0a7c325c06b970",
    },
    "molecules.parquet": {
        "bytes": 120791,
        "sha256": "57e82a225ebbcd25817f3bd68223c1c20887c9d09baece4e79fe737615d8bac0",
    },
    "queries_up_to_3_spectra.parquet": {
        "bytes": 15321911,
        "sha256": "42aab77c8d82f2290894b011254e2d232dc2c572ef0d213e08b27baad0301cec",
    },
    "queries_up_to_16_spectra.parquet": {
        "bytes": 40102730,
        "sha256": "21a451ed4fb6fe31a333f0d24fb7df1e0be38adc578a481f1515a49695286b70",
    },
    "s_sel_p1_donors.parquet": {
        "bytes": 78413,
        "sha256": "6d97836b27c48f514cb98e737203df5ec2982a0275f12152fbbba9b0dd049c2f",
    },
    "s_sel_rows.parquet": {
        "bytes": 1890945,
        "sha256": "eec2c1f3737c9c357c30b761c87895faf5676e73bdf55b68d1068a8e1110624a",
    },
}


def verify_dev04_bundle(
    bundle_dir: Path,
    *,
    verify_sha256: bool = True,
    expected_files: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fail-closed verification of `dev04_bundle` files, anti-leakage locks, and pinned SHA-256 hashes."""
    req_names = tuple(PINNED_DEV04_BUNDLE_FILES.keys())
    for p in bundle_dir.iterdir() if bundle_dir.is_dir() else []:
        if "casmi" in p.name.lower() or "sealed" in p.name.lower():
            raise PermissionError(f"Refused forbidden file in dev04_bundle: {p}")

    binfo_path = bundle_dir / "bundle_info.json"
    binfo = json.loads(binfo_path.read_text()) if binfo_path.is_file() else {}
    if int(binfo.get("casmi_files_read", 0)) != 0:
        raise ValueError(f"dev04_bundle reports casmi_files_read != 0: {binfo.get('casmi_files_read')}")
    manifest_files = binfo.get("files", {}) if isinstance(binfo.get("files"), dict) else {}
    if expected_files is not None:
        ref_files = expected_files
    elif manifest_files:
        ref_files = manifest_files
    elif bundle_dir.resolve() == DEFAULT_VERIFIED_BUNDLE.resolve():
        ref_files = PINNED_DEV04_BUNDLE_FILES
    else:
        ref_files = {}

    file_checks: dict[str, Any] = {}
    for fn in req_names:
        p = bundle_dir / fn
        if not p.is_file():
            raise FileNotFoundError(f"Missing required dev04_bundle file: {p}")
        sz = int(p.stat().st_size)
        if sz <= 0:
            raise ValueError(f"Empty dev04_bundle file: {p}")
        exp = ref_files.get(fn) if isinstance(ref_files.get(fn), dict) else None
        if exp is not None and "bytes" in exp and sz != int(exp["bytes"]):
            raise ValueError(f"Size mismatch for {p}: {sz} != {exp['bytes']}")
        if verify_sha256:
            h = _sha256_file(p)
            if exp is not None and "sha256" in exp:
                if h != str(exp["sha256"]):
                    raise ValueError(f"SHA-256 mismatch for {p}: {h} != {exp['sha256']}")
                file_checks[fn] = {"bytes": sz, "sha256": h, "sha256_verified": True}
            else:
                file_checks[fn] = {"bytes": sz, "sha256": h, "sha256_verified": False}
        else:
            file_checks[fn] = {"bytes": sz, "sha256_verified": None}

    return {
        "bundle_dir": str(bundle_dir),
        "casmi_files_read": 0,
        "all_sha256_verified": bool(verify_sha256 and all(v.get("sha256_verified") is True for v in file_checks.values())),
        "bundle_info": binfo,
        "files": file_checks,
    }


def verify_resume_checkpoint(
    resume_path: Path,
    *,
    expected_sha256: str | None = None,
    total_epochs: int = 24,
) -> dict[str, Any]:
    """Fail-closed SHA-256 & `weights_only=True` verification of a local `--resume-from` checkpoint."""
    import torch

    p = Path(resume_path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing --resume-from checkpoint: {p}")
    sz = int(p.stat().st_size)
    if sz <= 0:
        raise ValueError(f"Empty --resume-from checkpoint: {p}")

    # Auto-pin SHA-256 whenever resuming from the salvaged Ep-5 path or expected_sha256 is provided
    exp_hash = expected_sha256
    if exp_hash is None and p.resolve() == PINNED_EP5_RESUME_PATH.resolve():
        exp_hash = PINNED_EP5_RESUME_SHA256
        if sz != PINNED_EP5_RESUME_BYTES:
            raise ValueError(f"Pinned Ep-5 resume byte size mismatch: {sz} != {PINNED_EP5_RESUME_BYTES}")

    actual_hash = _sha256_file(p)
    sha_verified = False
    if exp_hash is not None:
        if actual_hash.lower() != str(exp_hash).lower():
            raise ValueError(f"SHA-256 mismatch for --resume-from {p}: {actual_hash} != {exp_hash}")
        sha_verified = True

    ck = torch.load(p, map_location="cpu", weights_only=True)
    for req_k in ("state_dict", "ema_state_dict", "optimizer_state_dict", "init_snap", "meta"):
        if req_k not in ck:
            raise ValueError(f"Resume checkpoint {p} missing required key {req_k!r}")
    meta = ck["meta"]
    start_epoch = int(meta.get("epoch", 0))
    if start_epoch <= 0:
        raise ValueError(f"Resume checkpoint {p} has non-positive epoch={start_epoch}")
    if start_epoch >= int(total_epochs):
        raise ValueError(f"Resume checkpoint epoch={start_epoch} already >= total_epochs={total_epochs}")

    return {
        "path": str(p),
        "bytes": sz,
        "sha256": actual_hash,
        "sha256_verified": sha_verified,
        "start_epoch": start_epoch,
        "global_step": int(meta.get("global_step", 0)),
        "best_val_score": float(meta.get("best_val_score", -1.0)),
    }


def check_phase0_gate(
    report: dict[str, Any],
    *,
    p0_health_rc: int,
    min_enveda_mrr: float = 0.40,
) -> tuple[bool, dict[str, Any]]:
    """Strict Phase-0 Kill-Gate:
      1. `enveda_u16_hybrid >= min_enveda_mrr` (`0.40`, strictly `ringexo_hybrid`, NOT `max(hybrid, entropy)`)
      2. `p0_health_rc == 0` (`pipeline/model_health.py` PASS)
      3. `p3_pass is True` (`p3_blind_max_abs == 0.0` AND `p3_stereo_max_abs_diff == 0.0`)
    """
    by_ds = report["diagnostics_u16_native"]["by_dataset"]
    env = by_ds["enveda_natural_products"]
    tims = by_ds.get("timsbench_plant_standards")
    pub = by_ds.get("public_natural_products")

    env_hyb = float(env["ringexo_hybrid"]["mrr25"])
    env_ent = float(env["ringexo_entropy"]["mrr25"])
    env_nl = float(env["ringexo_nl_hybrid"]["mrr25"])
    p3_blind = report.get("p3_blind_max_abs")
    p3_stereo = report.get("p3_stereo_max_abs_diff")
    p3_pass = bool(
        (report.get("p3_pass") is True)
        and (p3_blind is not None and float(p3_blind) == 0.0)
        and (p3_stereo is not None and float(p3_stereo) == 0.0)
    )
    enveda_hyb_pass = bool(env_hyb >= float(min_enveda_mrr))
    p0_health_pass = bool(int(p0_health_rc) == 0)
    go = bool(enveda_hyb_pass and p0_health_pass and p3_pass)

    summary = {
        "go": go,
        "min_enveda_mrr": float(min_enveda_mrr),
        "enveda_u16_hybrid_mrr25": env_hyb,
        "enveda_u16_entropy_mrr25": env_ent,
        "enveda_u16_nl_hybrid_mrr25": env_nl,
        "enveda_hyb_pass": enveda_hyb_pass,
        "p0_health_rc": int(p0_health_rc),
        "p0_health_pass": p0_health_pass,
        "p3_blind_max_abs": p3_blind,
        "p3_stereo_max_abs_diff": p3_stereo,
        "p3_pass": p3_pass,
        "enveda_vs_glacier": env.get("vs_glacier_v2"),
        "enveda_vs_fiora": env.get("vs_fiora_v2"),
        "timsbench_u16_hybrid_mrr25": (float(tims["ringexo_hybrid"]["mrr25"]) if tims else None),
        "public_np_u16_hybrid_mrr25": (float(pub["ringexo_hybrid"]["mrr25"]) if pub else None),
        "metasci_zs": report.get("metasci_zs"),
    }
    return go, summary


def build_launch_plan(args: argparse.Namespace) -> dict[str, Any]:
    work = Path(args.work_dir)
    pack_dir = Path(args.pack_dir)
    bundle_dir = Path(args.bundle_dir)
    code_tar = build_code_tar(work / "ringexo_fwd_code.tar.gz")

    pack_info = verify_stage1_pack(pack_dir, verify_sha256=True)
    bundle_chk = verify_dev04_bundle(bundle_dir, verify_sha256=True)

    resume_info: dict[str, Any] | None = None
    if args.resume_from is not None:
        resume_info = verify_resume_checkpoint(
            Path(args.resume_from),
            expected_sha256=args.resume_sha256,
            total_epochs=int(args.total_epochs),
        )

    is_resume = resume_info is not None
    a100_to = A100_TIMEOUTS_RESUME if is_resume else A100_TIMEOUTS
    l4_to = L4_TIMEOUTS_RESUME if is_resume else L4_TIMEOUTS
    a100_wc = compute_worst_case_cu(a100_to, A100_CU_PER_HR_CLIENT)
    a100_wc_obs = compute_worst_case_cu(a100_to, A100_CU_PER_HR_OBSERVED)
    l4_wc = compute_worst_case_cu(l4_to, L4_CU_PER_HR_CLIENT)
    l4_bs = min(int(args.batch_size), int(args.l4_batch_size))

    return {
        "schema_version": "w31a_colab_launch_plan/v2",
        "session": args.session,
        "gpus": [g.strip() for g in args.gpus.split(",") if g.strip()],
        "null_ce_policy": str(args.null_ce_policy),
        "resume_from": resume_info,
        "max_cu_budget_a100_approved": min(float(args.max_cu_budget), A100_APPROVED_MAX_CU),
        "max_cu_budget_l4_approved": min(float(args.max_cu_budget_l4), L4_APPROVED_MAX_CU),
        "phase0_epochs": int(args.phase0_epochs),
        "phase0_gate_rule": {
            "cohort": ["enveda_natural_products", "timsbench_plant_standards"],
            "n_molecules": 185,
            "enveda_u16_hybrid_min": float(args.phase0_min_enveda_mrr),
            "require_p0_health_rc_zero": True,
            "require_p3_pass": True,
        },
        "total_epochs": int(args.total_epochs),
        "dual_space_loss": {"fwd_weight": float(args.fwd_weight), "nl_weight": float(args.nl_weight)},
        "a100_profile": {
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "max_epoch_samples": int(args.a100_epoch_samples),
            "expected_phase0_minutes": ("8-12 min (Ep 6 + eval <2 min)" if is_resume else "28-35 min (eval <2 min)"),
            "expected_full_minutes": ("90-120 min (Ep 6..24 + BF16 eval)" if is_resume else "110-145 min (full 24 ep + BF16 eval)"),
            "expected_cu": ("14.0-20.0 CU" if is_resume else "16.0-24.0 CU"),
            "timeout_derived_worst_case_colab_client_12cu_hr": a100_wc,
            "timeout_derived_worst_case_observed_9_59cu_hr": a100_wc_obs["worst_case_cu"],
            "coordinator_approved_ceiling_cu": A100_APPROVED_MAX_CU,
        },
        "l4_profile": {
            "batch_size": l4_bs,
            "lr": min(float(args.lr), 5e-4),
            "max_epoch_samples": int(args.l4_epoch_samples),
            "max_train_full_epochs_per_session": int(args.l4_max_train_full_epochs),
            "expected_phase0_minutes": ("15-20 min (Ep 6 + eval <3 min)" if is_resume else "55-75 min (eval <3 min)"),
            "expected_full_minutes": ("135-175 min (Ep 6..16 + BF16 eval)" if is_resume else "180-220 min (Ep 1..16 + BF16 eval)"),
            "expected_cu": ("6.0-8.5 CU" if is_resume else "8.0-11.0 CU"),
            "timeout_derived_worst_case_colab_client_2_73cu_hr": l4_wc,
            "coordinator_approved_ceiling_cu": L4_APPROVED_MAX_CU,
        },
        "e180_frac": float(args.e180_frac),
        "cond_emb_lr_mult": float(args.cond_emb_lr_mult),
        "cond_mlp_lr_mult": float(args.cond_mlp_lr_mult),
        "checks_on_gpu_before_stop": [
            "Peak GPU VRAM logged on first 5 training batches",
            "Checkpoint-first download right after Phase-0 & full training BEFORE eval",
            f"Strict Phase-0 gate: enveda_u16_hybrid >= {float(args.phase0_min_enveda_mrr):.2f} AND p0_health_rc == 0 AND p3_pass == True (185-mol cohort, <2 min)",
            "BF16/TF32 GPU scoring with FP32 heads & FP32 cosine/entropy/neutral-loss matching; atomic incremental parquet + JSON writes",
            "try/except isolated P3 (blind/stereo == 0.0 on all 4 metrics), MetaSci 104, S_sel P1, and 200-row FP32+BF16 GPU-vs-CPU parity",
            "try/finally salvage of all checkpoints & records before colab stop",
        ],
        "code_tar": {"path": str(code_tar), "bytes": code_tar.stat().st_size, "sha256": _sha256_file(code_tar)},
        "pack_verification": pack_info,
        "dev04_bundle_dir": str(bundle_dir),
        "dev04_bundle_verification": bundle_chk,
        "casmi_files_read": 0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Colab GPU runner for RingExo-Fwd v4 (Wave 31A).")
    ap.add_argument("--work-dir", type=Path, default=ROOT / "build" / "w31a_ringexo_fwd_v4")
    ap.add_argument("--pack-dir", type=Path, default=DEFAULT_VERIFIED_PACK)
    ap.add_argument("--bundle-dir", type=Path, default=DEFAULT_VERIFIED_BUNDLE)
    ap.add_argument("--session", type=str, default=DEFAULT_SESSION)
    ap.add_argument("--gpus", type=str, default="A100,L4")
    ap.add_argument("--phase0-epochs", type=int, default=6)
    ap.add_argument("--total-epochs", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=192)
    ap.add_argument("--l4-batch-size", type=int, default=144)
    ap.add_argument("--l4-max-train-full-epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--cond-emb-lr-mult", type=float, default=4.0)
    ap.add_argument("--cond-mlp-lr-mult", type=float, default=2.0)
    ap.add_argument("--e180-frac", type=float, default=0.22)
    ap.add_argument("--fwd-weight", type=float, default=0.70)
    ap.add_argument("--nl-weight", type=float, default=0.30)
    ap.add_argument("--a100-epoch-samples", type=int, default=256000)
    ap.add_argument("--l4-epoch-samples", type=int, default=224000)
    ap.add_argument("--max-cu-budget", type=float, default=A100_APPROVED_MAX_CU)
    ap.add_argument("--max-cu-budget-l4", type=float, default=L4_APPROVED_MAX_CU)
    ap.add_argument("--phase0-min-enveda-mrr", type=float, default=0.40)
    ap.add_argument("--null-ce-policy", choices=VALID_NULL_CE_POLICIES, default=DEFAULT_NULL_CE_POLICY)
    ap.add_argument("--resume-from", type=Path, default=None, help="Local ringexo_v4_resume.pt to upload & resume cleanly.")
    ap.add_argument("--resume-sha256", type=str, default=None, help="Expected SHA-256 for --resume-from (auto-pinned for Ep-5 salvage).")
    ap.add_argument("--phase0-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Verify local inputs & emit launch plan without touching Colab (0 CU).")
    ap.add_argument("--plan-out", type=Path, default=None)
    args = ap.parse_args(argv)

    plan = build_launch_plan(args)
    if args.plan_out is not None:
        args.plan_out.parent.mkdir(parents=True, exist_ok=True)
        args.plan_out.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0

    work = Path(args.work_dir)
    pack_dir = Path(args.pack_dir)
    bundle_dir = Path(args.bundle_dir)
    code_tar = work / "ringexo_fwd_code.tar.gz"
    bundle_tar = _make_tar(bundle_dir, work / "dev04_bundle.tar")
    out_local = work / "colab_out"
    out_local.mkdir(parents=True, exist_ok=True)
    gpu_list = tuple(g.strip() for g in args.gpus.split(",") if g.strip())

    with ColabSession(
        args.session,
        out_local / "colab_meta",
        gpus=gpu_list,
        alloc_timeout=300,
        max_cu_budget=min(float(args.max_cu_budget), A100_APPROVED_MAX_CU),
        ledger_path=out_local / "cu_ledger.jsonl",
        ledger_extra={"experiment": "w31a_ringexo_fwd_v4"},
        log=_log,
    ) as sess:
        is_a100 = (sess.allocated_gpu or "").upper() in ("A100", "H100")
        resume_info = plan.get("resume_from")
        is_resume = resume_info is not None
        resume_start_ep = int(resume_info["start_epoch"]) if is_resume else 0
        timeouts = (A100_TIMEOUTS_RESUME if is_resume else A100_TIMEOUTS) if is_a100 else (L4_TIMEOUTS_RESUME if is_resume else L4_TIMEOUTS)
        eff_max_cu = min(float(args.max_cu_budget), A100_APPROVED_MAX_CU) if is_a100 else min(float(args.max_cu_budget_l4), L4_APPROVED_MAX_CU)
        p0_cu_cap = min(eff_max_cu, 18.0 if is_a100 else 8.0)
        eff_bs = int(args.batch_size) if is_a100 else min(int(args.batch_size), int(args.l4_batch_size))
        eff_eval_bs = min(eff_bs, 128)
        eff_lr = float(args.lr) if is_a100 else min(float(args.lr), 5e-4)
        eff_samples = int(args.a100_epoch_samples) if is_a100 else int(args.l4_epoch_samples)
        _log(
            f"Allocated GPU={sess.allocated_gpu} on -s {sess.session} "
            f"(bs={eff_bs}, lr={eff_lr}, ep_samples={eff_samples}, resume_ep={resume_start_ep}, "
            f"null_ce={args.null_ce_policy}, max_cu={eff_max_cu}, timeouts={timeouts})"
        )

        setup_py = f"""
import importlib.util, os, subprocess, sys, torch
for sub in ("pack", "dev04_bundle", "ckpt", "eval", "jobs"):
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

        _log("Uploading code tarball, verified Stage-1 leak-free pack, MetaSci holdout, and dev04_bundle...")
        sess.upload_file_chunked(code_tar, f"{REMOTE_ROOT}/code.tar.gz")
        sess.upload_file_chunked(pack_dir / "manifest.json", f"{REMOTE_ROOT}/pack/manifest.json")
        sess.upload_file_chunked(pack_dir / "molecules.parquet", f"{REMOTE_ROOT}/pack/molecules.parquet")
        sess.upload_file_chunked(pack_dir / "spectra.npz", f"{REMOTE_ROOT}/pack/spectra.npz")
        sess.upload_file_chunked(pack_dir / "metasci_zs.npz", f"{REMOTE_ROOT}/pack/metasci_zs.npz")
        sess.upload_file_chunked(pack_dir / "metasci_zs_molecules.parquet", f"{REMOTE_ROOT}/pack/metasci_zs_molecules.parquet")
        sess.upload_file_chunked(bundle_tar, f"{REMOTE_ROOT}/dev04_bundle.tar")
        if is_resume and args.resume_from is not None:
            _log(f"Uploading verified resume checkpoint {args.resume_from} (epoch={resume_start_ep}, sha256={resume_info['sha256'][:12]}...)...")
            sess.upload_file_chunked(Path(args.resume_from), f"{REMOTE_ROOT}/ckpt/ringexo_v4_resume.pt")

        unpack_py = f"""
import os, tarfile
with tarfile.open({REMOTE_ROOT!r} + "/code.tar.gz", "r:gz") as tf:
    tf.extractall({REMOTE_ROOT!r})
with tarfile.open({REMOTE_ROOT!r} + "/dev04_bundle.tar", "r:") as tf:
    tf.extractall({REMOTE_ROOT!r} + "/dev04_bundle")
os.remove({REMOTE_ROOT!r} + "/dev04_bundle.tar")
print("UNPACK_OK", flush=True)
"""
        sess.exec_python(unpack_py, remote_timeout=90, local_timeout=120)

        p0_local = out_local / "phase0"
        p0_local.mkdir(parents=True, exist_ok=True)
        full_local = out_local / "full"
        full_local.mkdir(parents=True, exist_ok=True)
        ep0_tag = f"ringexo_v4_ep{args.phase0_epochs:02d}"

        all_stages_clean = False
        try:
            # ---- Phase 0 (when resume_start_ep < phase0_epochs): reach phase0_epochs -> gate -> continue ----
            if resume_start_ep < int(args.phase0_epochs):
                p0_run_eps = int(args.phase0_epochs) - resume_start_ep
                resume_flag = f"--resume {REMOTE_ROOT}/ckpt/ringexo_v4_resume.pt " if is_resume else ""
                p0_train_cmd = (
                    "{ "
                    f"cd {REMOTE_ROOT} && "
                    f"python3 -u pipeline/ringexo_fwd/train.py "
                    f"--pack {REMOTE_ROOT}/pack "
                    f"--out {REMOTE_ROOT}/ckpt "
                    f"{resume_flag}"
                    f"--epochs {p0_run_eps} "
                    f"--total-schedule-epochs {args.total_epochs} "
                    f"--batch-size {eff_bs} "
                    f"--lr {eff_lr} "
                    f"--cond-emb-lr-mult {args.cond_emb_lr_mult} "
                    f"--cond-mlp-lr-mult {args.cond_mlp_lr_mult} "
                    f"--e180-frac {args.e180_frac} "
                    f"--fwd-weight {args.fwd_weight} "
                    f"--nl-weight {args.nl_weight} "
                    f"--max-epoch-samples {eff_samples} "
                    f"--save-every {args.phase0_epochs} "
                    f"--n-proc 8 --num-workers 4; "
                    "}"
                )
                _log(
                    f"Launching Phase 0A training (ep {resume_start_ep + 1}..{args.phase0_epochs}, "
                    f"{p0_run_eps} epoch(s), timeout={timeouts['phase0_train']}s)..."
                )
                sess.launch_detached(p0_train_cmd, job_prefix=f"{REMOTE_ROOT}/jobs/phase0_train")
                sess.poll_remote_job(
                    job_prefix=f"{REMOTE_ROOT}/jobs/phase0_train",
                    timeout_seconds=timeouts["phase0_train"],
                    stall_timeout_seconds=1200,
                    poll_interval_seconds=30,
                    allow_long_timeout=True,
                    max_cu_budget=p0_cu_cap,
                    sync_checkpoints_during_poll=True,
                    checkpoint_sync_interval_seconds=900,
                    checkpoint_sync_paths=[
                        (f"{REMOTE_ROOT}/ckpt/ringexo_v4_best.pt", p0_local / "ringexo_v4_best_phase0.pt"),
                        (f"{REMOTE_ROOT}/ckpt/ringexo_v4_best.record.json", p0_local / "ringexo_v4_best_phase0.record.json"),
                        (f"{REMOTE_ROOT}/ckpt/ringexo_v4_resume.pt", p0_local / "ringexo_v4_resume_phase0.pt"),
                    ],
                )

                _log("Phase 0A training finished — downloading Phase-0 checkpoints & records BEFORE eval...")
                _safe_download_files(
                    sess,
                    [
                        (f"{REMOTE_ROOT}/ckpt/{ep0_tag}.pt", p0_local / f"{ep0_tag}.pt"),
                        (f"{REMOTE_ROOT}/ckpt/{ep0_tag}.record.json", p0_local / f"{ep0_tag}.record.json"),
                        (f"{REMOTE_ROOT}/ckpt/ringexo_v4_best.pt", p0_local / "ringexo_v4_best_phase0.pt"),
                        (f"{REMOTE_ROOT}/ckpt/ringexo_v4_best.record.json", p0_local / "ringexo_v4_best_phase0.record.json"),
                        (f"{REMOTE_ROOT}/ckpt/ringexo_v4_resume.pt", p0_local / "ringexo_v4_resume_phase0.pt"),
                        (f"{REMOTE_ROOT}/ckpt/train_summary.json", p0_local / "train_summary_phase0.json"),
                    ],
                )
                r_mh = sess.exec_python(
                    f"import subprocess, sys; r = subprocess.run([sys.executable, '-u', '{REMOTE_ROOT}/pipeline/model_health.py', '{REMOTE_ROOT}/ckpt/{ep0_tag}.record.json']); print('P0_HEALTH_RC:' + str(r.returncode))",
                    remote_timeout=60,
                    local_timeout=90,
                    check=False,
                )
                p0_health_rc = 1
                for ln in (r_mh.stdout or "").splitlines():
                    if ln.startswith("P0_HEALTH_RC:"):
                        try:
                            p0_health_rc = int(ln.split(":", 1)[1].strip())
                        except ValueError:
                            p0_health_rc = 1
                ep0_rec_local = p0_local / f"{ep0_tag}.record.json"
                if ep0_rec_local.is_file():
                    if MH.check_record(json.loads(ep0_rec_local.read_text())):
                        p0_health_rc = 1
                else:
                    p0_health_rc = 1
                _log(f"Phase 0 model_health.py rc={p0_health_rc}")

                # ---- Phase 0B: Trimmed gating cohort eval (Enveda 168 + TIMS Bench 17 u16 + P3 + MetaSci) ----
                p0_eval_cmd = (
                    "{ "
                    f"cd {REMOTE_ROOT} && "
                    f"python3 -u pipeline/ringexo_fwd/infer.py score "
                    f"--ckpt {REMOTE_ROOT}/ckpt/{ep0_tag}.pt "
                    f"--bundle {REMOTE_ROOT}/dev04_bundle "
                    f"--out {REMOTE_ROOT}/eval/phase0 "
                    f"--metasci-dir {REMOTE_ROOT}/pack "
                    f"--null-ce-policy {args.null_ce_policy} "
                    f"--mode phase0 --device cuda --batch-size {eff_eval_bs} --n-proc 8 --no-parity; "
                    "}"
                )
                _log(f"Launching Phase 0B eval (185-mol Enveda+TIMS u16 + P3 + MetaSci, null_ce={args.null_ce_policy}, timeout={timeouts['phase0_eval']}s)...")
                sess.launch_detached(p0_eval_cmd, job_prefix=f"{REMOTE_ROOT}/jobs/phase0_eval")
                try:
                    sess.poll_remote_job(
                        job_prefix=f"{REMOTE_ROOT}/jobs/phase0_eval",
                        timeout_seconds=timeouts["phase0_eval"],
                        stall_timeout_seconds=1200,
                        poll_interval_seconds=30,
                        allow_long_timeout=True,
                        max_cu_budget=p0_cu_cap,
                    )
                finally:
                    _safe_download_files(
                        sess,
                        [
                            (f"{REMOTE_ROOT}/eval/phase0/eval_phase0_report.json", p0_local / "eval_phase0_report.json"),
                            (f"{REMOTE_ROOT}/eval/phase0/dev04_scores_phase0.parquet", p0_local / "dev04_scores_phase0.parquet"),
                        ],
                    )

                p0_report = json.loads((p0_local / "eval_phase0_report.json").read_text())
                go, gate_sum = check_phase0_gate(
                    p0_report, p0_health_rc=p0_health_rc, min_enveda_mrr=args.phase0_min_enveda_mrr
                )
                (p0_local / "phase0_gate_decision.json").write_text(json.dumps(gate_sum, indent=2, sort_keys=True) + "\n")
                _log("PHASE 0 GATE SUMMARY:\n" + json.dumps(gate_sum, indent=2, sort_keys=True))

                if (not go) or args.phase0_only:
                    all_stages_clean = True
                    _log(f"Stopping after Phase 0 (go={go}, phase0_only={args.phase0_only}); ep{args.phase0_epochs:02d} ckpt already downloaded.")
                    return 0
                rem_start_ep = int(args.phase0_epochs)
            else:
                _log(f"Skipping Phase 0 (resume_start_ep={resume_start_ep} >= phase0_epochs={args.phase0_epochs})")
                rem_start_ep = resume_start_ep

            # ---- Stage 1A: Remaining epochs (A100: all remaining -> Ep 24; L4: capped cleanly per session) ----
            rem_eps = int(args.total_epochs) - rem_start_ep
            if (not is_a100) and int(args.l4_max_train_full_epochs) > 0:
                rem_eps = min(rem_eps, int(args.l4_max_train_full_epochs))
            if rem_eps > 0:
                rem_cmd = (
                    "{ "
                    f"cd {REMOTE_ROOT} && "
                    f"python3 -u pipeline/ringexo_fwd/train.py "
                    f"--pack {REMOTE_ROOT}/pack "
                    f"--out {REMOTE_ROOT}/ckpt "
                    f"--resume {REMOTE_ROOT}/ckpt/ringexo_v4_resume.pt "
                    f"--epochs {rem_eps} "
                    f"--total-schedule-epochs {args.total_epochs} "
                    f"--batch-size {eff_bs} "
                    f"--lr {eff_lr} "
                    f"--cond-emb-lr-mult {args.cond_emb_lr_mult} "
                    f"--cond-mlp-lr-mult {args.cond_mlp_lr_mult} "
                    f"--e180-frac {args.e180_frac} "
                    f"--fwd-weight {args.fwd_weight} "
                    f"--nl-weight {args.nl_weight} "
                    f"--max-epoch-samples {eff_samples} "
                    f"--save-every 6 "
                    f"--n-proc 8 --num-workers 4; "
                    "}"
                )
                _log(
                    f"PHASE 0 PASSED! Launching resumed training for ep {rem_start_ep + 1}..{rem_start_ep + rem_eps} "
                    f"({rem_eps} epochs, timeout={timeouts['train_full']}s)..."
                )
                sess.launch_detached(rem_cmd, job_prefix=f"{REMOTE_ROOT}/jobs/train_full")
                try:
                    sess.poll_remote_job(
                        job_prefix=f"{REMOTE_ROOT}/jobs/train_full",
                        timeout_seconds=timeouts["train_full"],
                        stall_timeout_seconds=1200,
                        poll_interval_seconds=45,
                        allow_long_timeout=True,
                        max_cu_budget=eff_max_cu,
                        sync_checkpoints_during_poll=True,
                        checkpoint_sync_interval_seconds=900,
                        checkpoint_sync_paths=[
                            (f"{REMOTE_ROOT}/ckpt/ringexo_v4_best.pt", full_local / "ringexo_v4_best.pt"),
                            (f"{REMOTE_ROOT}/ckpt/ringexo_v4_best.record.json", full_local / "ringexo_v4_best.record.json"),
                            (f"{REMOTE_ROOT}/ckpt/ringexo_v4_resume.pt", full_local / "ringexo_v4_resume.pt"),
                            (f"{REMOTE_ROOT}/ckpt/train_summary.json", full_local / "train_summary.json"),
                        ],
                    )
                finally:
                    _log("Downloading trained full checkpoints & records immediately BEFORE full eval...")
                    _safe_download_files(
                        sess,
                        [
                            (f"{REMOTE_ROOT}/ckpt/ringexo_v4_best.pt", full_local / "ringexo_v4_best.pt"),
                            (f"{REMOTE_ROOT}/ckpt/ringexo_v4_best.record.json", full_local / "ringexo_v4_best.record.json"),
                            (f"{REMOTE_ROOT}/ckpt/ringexo_v4_last.pt", full_local / "ringexo_v4_last.pt"),
                            (f"{REMOTE_ROOT}/ckpt/ringexo_v4_last.record.json", full_local / "ringexo_v4_last.record.json"),
                            (f"{REMOTE_ROOT}/ckpt/ringexo_v4_resume.pt", full_local / "ringexo_v4_resume.pt"),
                            (f"{REMOTE_ROOT}/ckpt/train_summary.json", full_local / "train_summary.json"),
                        ],
                    )

            # ---- Stage 1B: Full dev04 u16+u3 + S_sel P1 + MetaSci + P3 + 200-row GPU-vs-CPU parity ----
            score_cmd = (
                "{ "
                f"cd {REMOTE_ROOT} && "
                f"python3 -u pipeline/ringexo_fwd/infer.py score "
                f"--ckpt {REMOTE_ROOT}/ckpt/ringexo_v4_best.pt "
                f"--bundle {REMOTE_ROOT}/dev04_bundle "
                f"--out {REMOTE_ROOT}/eval/full_best "
                f"--metasci-dir {REMOTE_ROOT}/pack "
                f"--null-ce-policy {args.null_ce_policy} "
                f"--mode full --device cuda --batch-size {eff_eval_bs} --n-proc 8; "
                "}"
            )
            score_timeout = timeouts["score_full"]
            _log(f"Launching full dev04_cube BF16/TF32 scoring + MetaSci + P3 + parity (timeout={score_timeout}s)...")
            sess.launch_detached(score_cmd, job_prefix=f"{REMOTE_ROOT}/jobs/score_full")
            try:
                sess.poll_remote_job(
                    job_prefix=f"{REMOTE_ROOT}/jobs/score_full",
                    timeout_seconds=score_timeout,
                    stall_timeout_seconds=1200,
                    poll_interval_seconds=30,
                    allow_long_timeout=True,
                    max_cu_budget=eff_max_cu,
                )
            finally:
                _safe_download_files(
                    sess,
                    [
                        (f"{REMOTE_ROOT}/eval/full_best/dev04_scores_full.parquet", full_local / "dev04_scores_full_best.parquet"),
                        (f"{REMOTE_ROOT}/eval/full_best/s_sel_p1_null_scores.parquet", full_local / "s_sel_p1_null_scores_best.parquet"),
                        (f"{REMOTE_ROOT}/eval/full_best/eval_full_report.json", full_local / "eval_full_report_best.json"),
                    ],
                )
            all_stages_clean = True
            _log("ALL DOWNLOADS COMPLETE — releasing Colab VM!")
        finally:
            if not all_stages_clean:
                # Always refresh mutable best/last/resume checkpoints & evals on interruption/timeout
                salvage_pairs = [
                    (f"{REMOTE_ROOT}/ckpt/{ep0_tag}.pt", p0_local / f"{ep0_tag}.pt"),
                    (f"{REMOTE_ROOT}/ckpt/{ep0_tag}.record.json", p0_local / f"{ep0_tag}.record.json"),
                    (f"{REMOTE_ROOT}/ckpt/ringexo_v4_best.pt", full_local / "ringexo_v4_best.pt"),
                    (f"{REMOTE_ROOT}/ckpt/ringexo_v4_best.record.json", full_local / "ringexo_v4_best.record.json"),
                    (f"{REMOTE_ROOT}/ckpt/ringexo_v4_last.pt", full_local / "ringexo_v4_last.pt"),
                    (f"{REMOTE_ROOT}/ckpt/ringexo_v4_last.record.json", full_local / "ringexo_v4_last.record.json"),
                    (f"{REMOTE_ROOT}/ckpt/ringexo_v4_resume.pt", full_local / "ringexo_v4_resume.pt"),
                    (f"{REMOTE_ROOT}/ckpt/train_summary.json", full_local / "train_summary.json"),
                    (f"{REMOTE_ROOT}/eval/full_best/dev04_scores_full.parquet", full_local / "dev04_scores_full_best.parquet"),
                    (f"{REMOTE_ROOT}/eval/full_best/eval_full_report.json", full_local / "eval_full_report_best.json"),
                ]
                _log(f"Running final checkpoint & eval salvage for {len(salvage_pairs)} artifact(s)...")
                _safe_download_files(sess, salvage_pairs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
