"""Autonomous Colab GPU launcher for FIORA-Graphormer v3 (`w29a-fiora-g3-graphormer`).

Uses `pipeline/colab_client.py` (isolated `--config`, chunked SHA-256 upload/download,
detached job polling with stall watchdog, CU ledger, checkpoint-first downloads before
eval, `try / finally` salvage, and guaranteed `colab stop` on exit).

Strict locks & budget accounting:
  - Session name: `-s w29a-fiora-g3-stage1`
  - GPUs: `--gpus A100,L4`
  - Honest timeout-derived worst-case CU ceilings using `colab_client.APPROX_CU_PER_HR`
    (coordinator-approved `<= 46.0 CU` A100 / `<= 20.0 CU` L4):
      * A100 (`12.0 CU/hr` conservative in `colab_client.py`, `9.59 CU/hr` observed live):
        expected `9.0-14.0 CU`; worst-case timeout-derived ceiling `45.40 CU` (`36.28 CU` at observed `9.59 CU/hr`,
        from sum of stage timeouts `2100+1200+4500+4800s` + `180s` grace/stage + `300s` setup = `13,620s`)
      * L4 (`2.73 CU/hr` in `colab_client.py`): expected `5.0-8.0 CU`; worst-case timeout-derived ceiling `18.06 CU`
        (from sum of stage timeouts `5400+1800+8400+7200s` + `180s` grace/stage + `300s` setup = `23,820s`)
  - Reuses the already-verified, 100% leak-free Wave 28A Stage-1 pack & `dev04_bundle`
  - Strict Phase-0 Kill-Gate at Epoch 6 on trimmed gating cohort (`Enveda 168 + TIMS Bench 17`, `<90s`):
      * `enveda_u16_hybrid >= 0.36` (strictly `fg3_hybrid`, NOT `max(hybrid, entropy)`)
      * `p0_health_rc == 0` (`pipeline/model_health.py` PASS)
      * `p3_pass is True` (`p3_blind_max_abs == 0.0` AND `p3_stereo_max_abs_diff == 0.0`)
  - Checkpoint-first downloads RIGHT AFTER training BEFORE eval, plus final salvage in `try / finally`
  - Supports `--dry-run` (0.0 CU, zero network calls) to validate inputs & write launch plan.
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

DEFAULT_SESSION = "w29a-fiora-g3-stage1"
REMOTE_ROOT = "/content/fiora_g3"

# Single source of truth for stage timeouts & honest timeout-derived CU ceilings
A100_TIMEOUTS: dict[str, int] = {
    "phase0_train": 2100,  # expected ~12-16 min
    "phase0_eval": 1200,   # trimmed 185-mol Enveda+TIMS u16 (<90s expected)
    "train_full": 4500,    # remaining 18 epochs (~36-46 min expected)
    "score_full": 4800,    # full dev04 u16+u3+P1+parity in BF16 (~8-15 min expected)
}
L4_TIMEOUTS: dict[str, int] = {
    "phase0_train": 5400,  # expected ~22-28 min
    "phase0_eval": 1800,   # trimmed 185-mol Enveda+TIMS u16 (<2 min expected)
    "train_full": 8400,    # remaining 18 epochs (~60-75 min expected)
    "score_full": 7200,    # full dev04 u16+u3+P1+parity in BF16 (~15-25 min expected)
}
STAGE_GRACE_S = 180
SETUP_OVERHEAD_S = 300

A100_CU_PER_HR_CLIENT = float(APPROX_CU_PER_HR["A100"])   # 12.0 conservative (colab_client.py)
A100_CU_PER_HR_OBSERVED = 9.59                            # observed live A100 billing
L4_CU_PER_HR_CLIENT = float(APPROX_CU_PER_HR["L4"])       # 2.73 (colab_client.py)

A100_APPROVED_MAX_CU = 46.0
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
    "pipeline/fiora_g3/__init__.py",
    "pipeline/fiora_g3/chemistry.py",
    "pipeline/fiora_g3/model.py",
    "pipeline/fiora_g3/scoring.py",
    "pipeline/fiora_g3/train.py",
    "pipeline/fiora_g3/eval_gpu.py",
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
    """Download every remote file that exists without aborting on missing files."""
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


def _check_phase0_gate(
    report: dict[str, Any],
    *,
    p0_health_rc: int,
    min_enveda_mrr: float = 0.36,
) -> tuple[bool, dict[str, Any]]:
    """Strict Phase-0 Kill-Gate:
      1. `enveda_u16_hybrid >= min_enveda_mrr` (`0.36`, strictly `fg3_hybrid`, NOT `max(hybrid, entropy)`)
      2. `p0_health_rc == 0` (`pipeline/model_health.py` PASS)
      3. `p3_pass is True` (`p3_blind_max_abs == 0.0` AND `p3_stereo_max_abs_diff == 0.0`)
    """
    by_ds = report["diagnostics_u16_native"]["by_dataset"]
    env = by_ds["enveda_natural_products"]
    tims = by_ds.get("timsbench_plant_standards")
    pub = by_ds.get("public_natural_products")

    env_hyb = float(env["fg3_hybrid"]["mrr25"])
    env_ent = float(env["fg3_entropy"]["mrr25"])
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
        "enveda_hyb_pass": enveda_hyb_pass,
        "p0_health_rc": int(p0_health_rc),
        "p0_health_pass": p0_health_pass,
        "p3_blind_max_abs": p3_blind,
        "p3_stereo_max_abs_diff": p3_stereo,
        "p3_pass": p3_pass,
        "enveda_vs_glacier": env.get("vs_glacier_v2"),
        "enveda_vs_fiora": env.get("vs_fiora_v2"),
        "timsbench_u16_hybrid_mrr25": (float(tims["fg3_hybrid"]["mrr25"]) if tims else None),
        "public_np_u16_hybrid_mrr25": (float(pub["fg3_hybrid"]["mrr25"]) if pub else None),
        "metasci_zs": report.get("metasci_zs"),
    }
    return go, summary


def build_launch_plan(args: argparse.Namespace) -> dict[str, Any]:
    work = Path(args.work_dir)
    pack_dir = Path(args.pack_dir)
    bundle_dir = Path(args.bundle_dir)
    code_tar = build_code_tar(work / "fiora_g3_code.tar.gz")

    pack_info = verify_stage1_pack(pack_dir, verify_sha256=True)

    req_bundle = [
        bundle_dir / "candidates.parquet",
        bundle_dir / "molecules.parquet",
        bundle_dir / "queries_up_to_3_spectra.parquet",
        bundle_dir / "queries_up_to_16_spectra.parquet",
        bundle_dir / "s_sel_p1_donors.parquet",
        bundle_dir / "s_sel_rows.parquet",
    ]
    missing = [str(p) for p in req_bundle if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required dev04_bundle files: {missing}")
    binfo = json.loads((bundle_dir / "bundle_info.json").read_text()) if (bundle_dir / "bundle_info.json").is_file() else {}
    if int(binfo.get("casmi_files_read", 0)) != 0:
        raise ValueError("dev04_bundle reports casmi_files_read != 0!")

    a100_wc = compute_worst_case_cu(A100_TIMEOUTS, A100_CU_PER_HR_CLIENT)
    a100_wc_obs = compute_worst_case_cu(A100_TIMEOUTS, A100_CU_PER_HR_OBSERVED)
    l4_wc = compute_worst_case_cu(L4_TIMEOUTS, L4_CU_PER_HR_CLIENT)

    return {
        "schema_version": "w29a_colab_launch_plan/v2",
        "session": args.session,
        "gpus": [g.strip() for g in args.gpus.split(",") if g.strip()],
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
        "a100_profile": {
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "max_epoch_samples": int(args.a100_epoch_samples),
            "expected_phase0_minutes": "12-16 min (eval <90s)",
            "expected_full_minutes": "55-75 min (incl. BF16 eval)",
            "expected_cu": "9.0-14.0 CU",
            "timeout_derived_worst_case_colab_client_12cu_hr": a100_wc,
            "timeout_derived_worst_case_observed_9_59cu_hr": a100_wc_obs["worst_case_cu"],
            "coordinator_approved_ceiling_cu": A100_APPROVED_MAX_CU,
        },
        "l4_profile": {
            "batch_size": min(int(args.batch_size), 128),
            "lr": min(float(args.lr), 5e-4),
            "max_epoch_samples": int(args.l4_epoch_samples),
            "expected_phase0_minutes": "22-30 min (eval <2 min)",
            "expected_full_minutes": "105-145 min (incl. BF16 eval)",
            "expected_cu": "5.0-8.0 CU",
            "timeout_derived_worst_case_colab_client_2_73cu_hr": l4_wc,
            "coordinator_approved_ceiling_cu": L4_APPROVED_MAX_CU,
        },
        "e180_frac": float(args.e180_frac),
        "cond_emb_lr_mult": float(args.cond_emb_lr_mult),
        "cond_mlp_lr_mult": float(args.cond_mlp_lr_mult),
        "checks_on_gpu_before_stop": [
            "Peak GPU VRAM logged on first 5 training batches",
            "Checkpoint-first download right after Phase-0 & full training BEFORE eval",
            "Strict Phase-0 gate: enveda_u16_hybrid >= 0.36 AND p0_health_rc == 0 AND p3_pass == True (185-mol cohort, <90s)",
            "BF16/TF32 GPU scoring with FP32 heads & FP32 cosine/entropy matching; atomic incremental parquet + JSON writes",
            "try/except isolated P3 (blind/stereo == 0.0), MetaSci 104, S_sel P1, and 200-row FP32+BF16 GPU-vs-CPU parity",
            "try/finally salvage of all checkpoints & records before colab stop",
        ],
        "code_tar": {"path": str(code_tar), "bytes": code_tar.stat().st_size, "sha256": _sha256_file(code_tar)},
        "pack_verification": pack_info,
        "dev04_bundle_dir": str(bundle_dir),
        "dev04_bundle_info": binfo,
        "casmi_files_read": 0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Colab GPU runner for FIORA-Graphormer v3 (Wave 29A).")
    ap.add_argument("--work-dir", type=Path, default=ROOT / "build" / "w29a_fiora_g3_graphormer")
    ap.add_argument("--pack-dir", type=Path, default=DEFAULT_VERIFIED_PACK)
    ap.add_argument("--bundle-dir", type=Path, default=DEFAULT_VERIFIED_BUNDLE)
    ap.add_argument("--session", type=str, default=DEFAULT_SESSION)
    ap.add_argument("--gpus", type=str, default="A100,L4")
    ap.add_argument("--phase0-epochs", type=int, default=6)
    ap.add_argument("--total-epochs", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--cond-emb-lr-mult", type=float, default=4.0)
    ap.add_argument("--cond-mlp-lr-mult", type=float, default=2.0)
    ap.add_argument("--e180-frac", type=float, default=0.22)
    ap.add_argument("--a100-epoch-samples", type=int, default=384000)
    ap.add_argument("--l4-epoch-samples", type=int, default=256000)
    ap.add_argument("--max-cu-budget", type=float, default=A100_APPROVED_MAX_CU)
    ap.add_argument("--max-cu-budget-l4", type=float, default=L4_APPROVED_MAX_CU)
    ap.add_argument("--phase0-min-enveda-mrr", type=float, default=0.36)
    ap.add_argument("--phase0-only", action="store_true")
    ap.add_argument(
        "--score-only-ckpt",
        type=Path,
        default=None,
        help="Skip training and upload a local checkpoint to run full dev04 scoring + MetaSci + P3 + parity only.",
    )
    ap.add_argument("--eval-batch-size", type=int, default=64, help="GPU scoring batch size (default 64 keeps L4 <14 GB).")
    ap.add_argument("--score-timeout", type=int, default=0, help="Optional override for score_full remote timeout (seconds).")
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
    code_tar = work / "fiora_g3_code.tar.gz"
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
        ledger_extra={"experiment": "w29a_fiora_g3_graphormer"},
        log=_log,
    ) as sess:
        is_a100 = (sess.allocated_gpu or "").upper() in ("A100", "H100")
        timeouts = A100_TIMEOUTS if is_a100 else L4_TIMEOUTS
        eff_max_cu = min(float(args.max_cu_budget), A100_APPROVED_MAX_CU) if is_a100 else min(float(args.max_cu_budget_l4), L4_APPROVED_MAX_CU)
        p0_cu_cap = min(eff_max_cu, 14.0 if is_a100 else 8.0)
        eff_bs = int(args.batch_size) if is_a100 else min(int(args.batch_size), 128)
        eff_eval_bs = max(1, min(eff_bs, int(args.eval_batch_size)))
        eff_lr = float(args.lr) if is_a100 else min(float(args.lr), 5e-4)
        eff_samples = int(args.a100_epoch_samples) if is_a100 else int(args.l4_epoch_samples)
        score_only_ckpt: Path | None = Path(args.score_only_ckpt) if args.score_only_ckpt is not None else None
        if score_only_ckpt is not None and not score_only_ckpt.is_file():
            raise FileNotFoundError(f"--score-only-ckpt not found: {score_only_ckpt}")
        _log(
            f"Allocated GPU={sess.allocated_gpu} on -s {sess.session} "
            f"(bs={eff_bs}, eval_bs={eff_eval_bs}, lr={eff_lr}, ep_samples={eff_samples}, "
            f"max_cu={eff_max_cu}, score_only={score_only_ckpt is not None}, timeouts={timeouts})"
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

        _log("Uploading code tarball, verified MetaSci holdout, and dev04_bundle...")
        sess.upload_file_chunked(code_tar, f"{REMOTE_ROOT}/code.tar.gz")
        if score_only_ckpt is None:
            sess.upload_file_chunked(pack_dir / "manifest.json", f"{REMOTE_ROOT}/pack/manifest.json")
            sess.upload_file_chunked(pack_dir / "molecules.parquet", f"{REMOTE_ROOT}/pack/molecules.parquet")
            sess.upload_file_chunked(pack_dir / "spectra.npz", f"{REMOTE_ROOT}/pack/spectra.npz")
        else:
            _log(f"Score-only mode: uploading local checkpoint {score_only_ckpt.name} ({score_only_ckpt.stat().st_size / 1e6:.1f} MB)...")
            sess.upload_file_chunked(score_only_ckpt, f"{REMOTE_ROOT}/ckpt/fiora_g3_best.pt")
        sess.upload_file_chunked(pack_dir / "metasci_zs.npz", f"{REMOTE_ROOT}/pack/metasci_zs.npz")
        sess.upload_file_chunked(pack_dir / "metasci_zs_molecules.parquet", f"{REMOTE_ROOT}/pack/metasci_zs_molecules.parquet")
        sess.upload_file_chunked(bundle_tar, f"{REMOTE_ROOT}/dev04_bundle.tar")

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
        ep0_tag = f"fiora_g3_ep{args.phase0_epochs:02d}"

        try:
            if score_only_ckpt is None:
                # ---- Phase 0A: Train epochs 1..phase0_epochs -> IMMEDIATELY download checkpoints BEFORE eval! ----
                p0_train_cmd = (
                    "{ "
                    f"cd {REMOTE_ROOT} && "
                    f"python3 -u pipeline/fiora_g3/train.py "
                    f"--pack {REMOTE_ROOT}/pack "
                    f"--out {REMOTE_ROOT}/ckpt "
                    f"--epochs {args.phase0_epochs} "
                    f"--total-schedule-epochs {args.total_epochs} "
                    f"--batch-size {eff_bs} "
                    f"--lr {eff_lr} "
                    f"--cond-emb-lr-mult {args.cond_emb_lr_mult} "
                    f"--cond-mlp-lr-mult {args.cond_mlp_lr_mult} "
                    f"--e180-frac {args.e180_frac} "
                    f"--max-epoch-samples {eff_samples} "
                    f"--save-every {args.phase0_epochs} "
                    f"--n-proc 8; "
                    "}"
                )
                _log(f"Launching Phase 0A training ({args.phase0_epochs} epochs, timeout={timeouts['phase0_train']}s)...")
                sess.launch_detached(p0_train_cmd, job_prefix=f"{REMOTE_ROOT}/jobs/phase0_train")
                sess.poll_remote_job(
                    job_prefix=f"{REMOTE_ROOT}/jobs/phase0_train",
                    timeout_seconds=timeouts["phase0_train"],
                    stall_timeout_seconds=1200,
                    poll_interval_seconds=30,
                    allow_long_timeout=True,
                    max_cu_budget=p0_cu_cap,
                )

                _log("Phase 0A training finished — downloading Phase-0 checkpoints & records BEFORE eval...")
                _safe_download_files(
                    sess,
                    [
                        (f"{REMOTE_ROOT}/ckpt/{ep0_tag}.pt", p0_local / f"{ep0_tag}.pt"),
                        (f"{REMOTE_ROOT}/ckpt/{ep0_tag}.record.json", p0_local / f"{ep0_tag}.record.json"),
                        (f"{REMOTE_ROOT}/ckpt/fiora_g3_best.pt", p0_local / "fiora_g3_best_phase0.pt"),
                        (f"{REMOTE_ROOT}/ckpt/fiora_g3_best.record.json", p0_local / "fiora_g3_best_phase0.record.json"),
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
                # Belt-and-suspenders local verification of the downloaded ep06 record
                ep0_rec_local = p0_local / f"{ep0_tag}.record.json"
                if ep0_rec_local.is_file():
                    local_mh_fail = MH.check_record(json.loads(ep0_rec_local.read_text()))
                    if local_mh_fail:
                        p0_health_rc = 1
                        _log(f"Local model_health.py check FAILED on {ep0_rec_local.name}: {local_mh_fail}")
                else:
                    p0_health_rc = 1
                _log(f"Phase 0 model_health.py rc={p0_health_rc}")

                # ---- Phase 0B: Trimmed gating cohort eval (Enveda 168 + TIMS Bench 17 u16 + P3 + MetaSci, <90s!) ----
                p0_eval_cmd = (
                    "{ "
                    f"cd {REMOTE_ROOT} && "
                    f"python3 -u pipeline/fiora_g3/eval_gpu.py score "
                    f"--ckpt {REMOTE_ROOT}/ckpt/{ep0_tag}.pt "
                    f"--bundle {REMOTE_ROOT}/dev04_bundle "
                    f"--out {REMOTE_ROOT}/eval/phase0 "
                    f"--metasci-dir {REMOTE_ROOT}/pack "
                    f"--mode phase0 --device cuda --batch-size {eff_eval_bs} --n-proc 8 --no-parity; "
                    "}"
                )
                _log(f"Launching Phase 0B eval (185-mol Enveda+TIMS u16 + P3 + MetaSci, timeout={timeouts['phase0_eval']}s)...")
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
                go, gate_sum = _check_phase0_gate(
                    p0_report, p0_health_rc=p0_health_rc, min_enveda_mrr=args.phase0_min_enveda_mrr
                )
                (p0_local / "phase0_gate_decision.json").write_text(json.dumps(gate_sum, indent=2, sort_keys=True) + "\n")
                _log("PHASE 0 GATE SUMMARY:\n" + json.dumps(gate_sum, indent=2, sort_keys=True))

                if (not go) or args.phase0_only:
                    _log(f"Stopping after Phase 0 (go={go}, phase0_only={args.phase0_only}); ep{args.phase0_epochs:02d} ckpt already downloaded.")
                    return 0

                # ---- Stage 1A: Remaining epochs -> IMMEDIATELY download best & last ckpts BEFORE full eval! ----
                rem_eps = args.total_epochs - args.phase0_epochs
                if rem_eps > 0:
                    rem_cmd = (
                        "{ "
                        f"cd {REMOTE_ROOT} && "
                        f"python3 -u pipeline/fiora_g3/train.py "
                        f"--pack {REMOTE_ROOT}/pack "
                        f"--out {REMOTE_ROOT}/ckpt "
                        f"--resume {REMOTE_ROOT}/ckpt/fiora_g3_resume.pt "
                        f"--epochs {rem_eps} "
                        f"--total-schedule-epochs {args.total_epochs} "
                        f"--batch-size {eff_bs} "
                        f"--lr {eff_lr} "
                        f"--cond-emb-lr-mult {args.cond_emb_lr_mult} "
                        f"--cond-mlp-lr-mult {args.cond_mlp_lr_mult} "
                        f"--e180-frac {args.e180_frac} "
                        f"--max-epoch-samples {eff_samples} "
                        f"--save-every 6 "
                        f"--n-proc 8; "
                        "}"
                    )
                    _log(f"PHASE 0 PASSED! Launching resumed training for remaining {rem_eps} epochs (timeout={timeouts['train_full']}s)...")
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
                                (f"{REMOTE_ROOT}/ckpt/fiora_g3_best.pt", full_local / "fiora_g3_best.pt"),
                                (f"{REMOTE_ROOT}/ckpt/fiora_g3_best.record.json", full_local / "fiora_g3_best.record.json"),
                                (f"{REMOTE_ROOT}/ckpt/train_summary.json", full_local / "train_summary.json"),
                            ],
                        )
                    finally:
                        _log("Downloading trained full checkpoints & records immediately BEFORE full eval...")
                        _safe_download_files(
                            sess,
                            [
                                (f"{REMOTE_ROOT}/ckpt/fiora_g3_best.pt", full_local / "fiora_g3_best.pt"),
                                (f"{REMOTE_ROOT}/ckpt/fiora_g3_best.record.json", full_local / "fiora_g3_best.record.json"),
                                (f"{REMOTE_ROOT}/ckpt/fiora_g3_last.pt", full_local / "fiora_g3_last.pt"),
                                (f"{REMOTE_ROOT}/ckpt/fiora_g3_last.record.json", full_local / "fiora_g3_last.record.json"),
                                (f"{REMOTE_ROOT}/ckpt/train_summary.json", full_local / "train_summary.json"),
                            ],
                        )

            # ---- Stage 1B: Full dev04 u16+u3 + S_sel P1 + MetaSci + P3 + 200-row GPU-vs-CPU parity ----
            score_cmd = (
                "{ "
                f"cd {REMOTE_ROOT} && "
                f"python3 -u pipeline/fiora_g3/eval_gpu.py score "
                f"--ckpt {REMOTE_ROOT}/ckpt/fiora_g3_best.pt "
                f"--bundle {REMOTE_ROOT}/dev04_bundle "
                f"--out {REMOTE_ROOT}/eval/full_best "
                f"--metasci-dir {REMOTE_ROOT}/pack "
                f"--mode full --device cuda --batch-size {eff_eval_bs} --n-proc 8; "
                "}"
            )
            score_timeout = int(args.score_timeout) if int(args.score_timeout) > 0 else timeouts["score_full"]
            _log(f"Launching full dev04_cube BF16/TF32 scoring + MetaSci + P3 + parity (bs={eff_eval_bs}, timeout={score_timeout}s)...")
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
            _log("ALL DOWNLOADS COMPLETE — releasing Colab VM!")
        finally:
            if score_only_ckpt is None:
                salvage_pairs = [
                    (f"{REMOTE_ROOT}/ckpt/{ep0_tag}.pt", p0_local / f"{ep0_tag}.pt"),
                    (f"{REMOTE_ROOT}/ckpt/{ep0_tag}.record.json", p0_local / f"{ep0_tag}.record.json"),
                    (f"{REMOTE_ROOT}/ckpt/fiora_g3_best.pt", full_local / "fiora_g3_best.pt"),
                    (f"{REMOTE_ROOT}/ckpt/fiora_g3_best.record.json", full_local / "fiora_g3_best.record.json"),
                    (f"{REMOTE_ROOT}/ckpt/fiora_g3_last.pt", full_local / "fiora_g3_last.pt"),
                    (f"{REMOTE_ROOT}/ckpt/fiora_g3_last.record.json", full_local / "fiora_g3_last.record.json"),
                    (f"{REMOTE_ROOT}/ckpt/train_summary.json", full_local / "train_summary.json"),
                    (f"{REMOTE_ROOT}/eval/full_best/dev04_scores_full.parquet", full_local / "dev04_scores_full_best.parquet"),
                    (f"{REMOTE_ROOT}/eval/full_best/s_sel_p1_null_scores.parquet", full_local / "s_sel_p1_null_scores_best.parquet"),
                    (f"{REMOTE_ROOT}/eval/full_best/eval_full_report.json", full_local / "eval_full_report_best.json"),
                ]
            else:
                salvage_pairs = [
                    (f"{REMOTE_ROOT}/eval/full_best/dev04_scores_full.parquet", full_local / "dev04_scores_full_best.parquet"),
                    (f"{REMOTE_ROOT}/eval/full_best/s_sel_p1_null_scores.parquet", full_local / "s_sel_p1_null_scores_best.parquet"),
                    (f"{REMOTE_ROOT}/eval/full_best/eval_full_report.json", full_local / "eval_full_report_best.json"),
                ]
            missing_local = [(rp, lp) for rp, lp in salvage_pairs if not lp.is_file()]
            if missing_local:
                _log(f"Running final checkpoint & eval salvage for {len(missing_local)} un-downloaded artifact(s)...")
                _safe_download_files(sess, missing_local)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
