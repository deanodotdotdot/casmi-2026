"""Safe, isolated Google Colab L4 GPU launcher for v3 inference (`infer_v3_bundle.py`).

Enforces every operational safety & zero-leakage rule in `AGENTS.md`:
  - Hard CASMI lock BEFORE allocating any VM: refuses any CASMI or non-dev bundle unless BOTH
    `--external` AND `--dev-locked <dev_locked_v3.json>` are passed and pass full local SHA-256
    verification (including checking that every requested checkpoint SHA-256 is in `dev_locked_v3.json`).
  - Hard `--confirm-gpu-spend` gate (never allocates a Colab VM without explicit approval).
  - Strict 0-CU `--plan` dry-run mode (NEVER invokes `colab` CLI; validates bundle, CASMI lock,
    checkpoints, code zip size, and remote command).
  - Isolated per-session `--config build/v3_eval/colab/sessions_<session>.json`, explicit `-s <session>`,
    `colab usage` + `colab sessions` before and after, wall timeout, and guaranteed `colab stop` in `finally:`.
  - Fast parallel chunked upload/download (`upload_chunked_parallel` / `download_chunked_parallel`) with
    SHA-256 verification and atomic rename; writes `local_manifest.json` mapping every tag to its
    verified local checkpoint path & SHA-256 for downstream `fit_eval_v3_dev.py` / `eval_v3_external_locked.py`.
  - Supports clean incremental runs into `OUT/v3_eval/dev_scores/<run_tag>/` (or `external_scores/<run_tag>/`).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any
import zipfile

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SIM_SCRIPTS = ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"
if str(SIM_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SIM_SCRIPTS))

import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.isomer_rank.featurise import VALID_INSTRUMENT_OVERRIDES, validate_instrument_override  # noqa: E402
from pipeline.paths import OUT  # noqa: E402
from pipeline.results.v3_eval.scripts import infer_v3_bundle as IV3  # noqa: E402

DEFAULT_DEV_CANDIDATES = Path(
    "/home/dean/mass-spec-exp-flare-maxsim/build/flare/colab/dev_infer_bundle/dev_unseen_candidates.parquet"
)
DEFAULT_DEV_SPECTRA = Path(
    "/home/dean/mass-spec-exp-flare-maxsim/build/flare/colab/dev_infer_bundle/dev_unseen_spectra.parquet"
)
DEFAULT_SETRANK_DEV_CACHE = Path("/home/dean/mass-spec-exp-setrank-structure/build/setrank/dev_cache")

V3_BUILD = OUT / "v3_eval"
COLAB_DIR = V3_BUILD / "colab"

# Conservative worst-case Colab compute-unit rates (CU/hr), matching colab_flare_v3.py & colab_ranker_v3.py
APPROX_CU_PER_HR: dict[str, float] = {
    "T4": 1.2,
    "L4": 2.33,
    "A100": 12.0,
    "H100": 18.0,
}


def compute_cu_budget_check(
    gpu: str,
    fallback_gpu: str | None,
    wall_timeout_s: float,
    max_cu_budget: float,
) -> dict[str, Any]:
    """Compute conservative worst-case Colab CU spend across `[gpu] + fallback_gpus`."""
    raw_gpus = [str(gpu or "").strip()]
    if fallback_gpu:
        raw_gpus.extend(g.strip() for g in str(fallback_gpu).split(",") if g.strip())
    cand_gpus: list[str] = []
    for g in raw_gpus:
        if g and g not in cand_gpus:
            cand_gpus.append(g)
    wall_h = max(0.0, float(wall_timeout_s)) / 3600.0
    max_known_rate = max(APPROX_CU_PER_HR.values())
    rates: dict[str, float] = {}
    worst_by_gpu: dict[str, float] = {}
    for g in cand_gpus:
        r = float(APPROX_CU_PER_HR.get(g.upper(), max_known_rate))
        rates[g] = r
        worst_by_gpu[g] = round(wall_h * r, 3)
    worst_cu = max(worst_by_gpu.values()) if worst_by_gpu else 0.0
    budget = float(max_cu_budget)
    within = (budget > 0.0) and (float(wall_timeout_s) > 0.0) and (worst_cu <= budget)
    return {
        "max_cu_budget": budget,
        "wall_timeout_s": float(wall_timeout_s),
        "wall_timeout_h": round(wall_h, 3),
        "candidate_gpus": cand_gpus,
        "approx_cu_per_hr": rates,
        "worst_case_cu_by_gpu": worst_by_gpu,
        "worst_case_cu": worst_cu,
        "within_budget": within,
    }


def enforce_cu_budget(args: argparse.Namespace) -> dict[str, Any]:
    """Refuse Colab GPU allocation if `--max-cu-budget <= 0`, `--wall-timeout <= 0`, or worst-case CU exceeds budget."""
    budget = float(getattr(args, "max_cu_budget", 15.0))
    wall_s = float(getattr(args, "wall_timeout", 3600.0))
    if budget <= 0.0:
        raise RuntimeError(f"Refusing Colab GPU allocation: --max-cu-budget must be > 0, got {budget}")
    if wall_s <= 0.0:
        raise RuntimeError(f"Refusing Colab GPU allocation: --wall-timeout must be > 0, got {wall_s}")
    chk = compute_cu_budget_check(str(args.gpu), str(args.fallback_gpu or ""), wall_s, budget)
    if not chk["within_budget"]:
        raise RuntimeError(
            f"Refusing Colab GPU allocation: worst-case CU {chk['worst_case_cu']:.2f} "
            f"(by GPU: {chk['worst_case_cu_by_gpu']}, wall_timeout={chk['wall_timeout_h']}h) "
            f"exceeds --max-cu-budget {budget:.2f} CU. Lower --wall-timeout, remove high-rate --fallback-gpu, "
            f"or raise --max-cu-budget explicitly."
        )
    return chk

CODE_INCLUDE_DIRS: tuple[str, ...] = (
    "clean",
    "pipeline/isomer_rank",
    "pipeline/flare",
    "pipeline/glacier",
    "pipeline/formula",
    "pipeline/formula_rank",
    "pipeline/spectra",
)
CODE_INCLUDE_FILES: tuple[str, ...] = (
    "pipeline/__init__.py",
    "pipeline/paths.py",
    "pipeline/config.py",
    "pipeline/amp_utils.py",
    "pipeline/multi_gpu.py",
    "pipeline/results/v3_eval/__init__.py",
    "pipeline/results/v3_eval/scripts/__init__.py",
    "pipeline/results/v3_eval/scripts/infer_v3_bundle.py",
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def session_config_path(session: str, *, mkdir: bool = True) -> Path:
    if mkdir:
        COLAB_DIR.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in session)
    return COLAB_DIR / f"sessions_{safe}.json"


def build_code_zip(out_path: Path) -> Path:
    """Package clean `pipeline/` + `clean/` zip needed on Colab (ZERO build/, data/, or legacy-pipeline/)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    added: set[str] = set()
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            # Ensure pipeline/results/__init__.py exists in zip even if empty
            if not (ROOT / "pipeline" / "results" / "__init__.py").is_file():
                zf.writestr("pipeline/results/__init__.py", "")
                added.add("pipeline/results/__init__.py")
            for rel in CODE_INCLUDE_FILES:
                src = ROOT / rel
                if not src.is_file():
                    raise FileNotFoundError(f"Missing required code file for Colab zip: {src}")
                if rel not in added:
                    zf.write(src, arcname=rel)
                    added.add(rel)
            for rel_d in CODE_INCLUDE_DIRS:
                base = ROOT / rel_d
                if not base.is_dir():
                    raise FileNotFoundError(f"Missing required code directory for Colab zip: {base}")
                for p in sorted(base.rglob("*")):
                    if p.is_dir() or "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo", ".tmp"):
                        continue
                    arc = str(p.relative_to(ROOT))
                    if arc not in added:
                        zf.write(p, arcname=arc)
                        added.add(arc)
        os.replace(tmp, out_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return out_path


def effective_runtime_limits(gpu_name: str, args: argparse.Namespace) -> dict[str, int]:
    """Return runtime worker/chunk limits, clamping aggressively on low-RAM T4 VMs."""
    workers = int(getattr(args, "workers", 8))
    gl_workers = int(getattr(args, "glacier_score_workers", 4))
    fl_chunk = int(getattr(args, "flare_chunk_smis", 32768))
    is_t4 = "t4" in str(gpu_name or "").lower()
    if is_t4:
        workers = min(workers, 2)
        gl_workers = min(gl_workers, 2)
        fl_chunk = min(fl_chunk, 8192)
    return {
        "workers": max(1, workers),
        "glacier_score_workers": max(1, min(gl_workers, workers)),
        "flare_chunk_smis": max(256, fl_chunk),
        "t4_clamped": int(is_t4),
    }


def _stage_compact_in_shortlist_mask(cand_p: Path, in_shortlist_src: Path, out_parquet: Path) -> tuple[int, int]:
    """Validate `(dataset, molecule_id, key, orig_row)` alignment and write compact 5-col mask parquet (~3 MB)."""
    cand_df = pq.read_table(cand_p, columns=["dataset", "molecule_id", "key", "orig_row"]).to_pandas()
    mask = IV3.load_in_shortlist_mask(cand_df, in_shortlist_src)
    cand_df["in_shortlist"] = mask
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_parquet.with_name(f".{out_parquet.name}.tmp.{os.getpid()}")
    pq.write_table(pa.Table.from_pandas(cand_df, preserve_index=False), tmp, compression="zstd")
    os.replace(tmp, out_parquet)
    return int(mask.sum()), int(len(mask))


def validate_launch_inputs(args: argparse.Namespace) -> dict[str, Any]:
    """Fail-fast local validation & hard CASMI lock BEFORE allocating any Colab GPU VM."""
    cand_p = Path(args.candidates)
    spec_p = Path(args.spectra)
    if not cand_p.is_file():
        raise FileNotFoundError(f"Candidates parquet not found: {cand_p}")
    if not spec_p.is_file():
        raise FileNotFoundError(f"Spectra parquet not found: {spec_p}")

    # Guard against accidental CASMI filenames even before reading parquet rows
    if not args.external:
        for label, p in (("candidates", cand_p), ("spectra", spec_p)):
            if "casmi" in p.name.lower():
                raise RuntimeError(
                    f"STRICT CASMI LOCK: {label} filename {p.name!r} contains 'casmi' without --external + --dev-locked"
                )

    rankers = IV3.parse_tag_paths(args.ranker, "--ranker")
    flares = IV3.parse_tag_paths(args.flare, "--flare")
    g_pos = IV3.parse_tag_paths(args.glacier_pos, "--glacier-pos")
    g_neg = IV3.parse_tag_paths(args.glacier_neg, "--glacier-neg")
    all_ckpts: list[Path] = [*rankers.values(), *flares.values(), *g_pos.values(), *g_neg.values()]
    if not all_ckpts:
        raise ValueError("Must specify at least one checkpoint via --ranker, --flare, --glacier-pos, or --glacier-neg")
    for cp in all_ckpts:
        if not cp.is_file():
            raise FileNotFoundError(f"Checkpoint not found locally: {cp}")

    cand_schema = pq.read_schema(cand_p)
    cand_ds = set(pq.read_table(cand_p, columns=["dataset"]).column("dataset").to_pylist())
    spec_ds = set(pq.read_table(spec_p, columns=["dataset"]).column("dataset").to_pylist())
    dev_locked_p = Path(args.dev_locked) if args.dev_locked else None
    locked = IV3.assert_inference_casmi_lock(
        cand_ds | spec_ds,
        allow_external=bool(args.external),
        dev_locked_path=dev_locked_p,
        verify_files_on_disk=True,
        requested_checkpoints=all_ckpts if args.external else None,
    )

    # Validate --in-shortlist-dir / --shortlist-only-rerankers alignment BEFORE allocating any GPU VM
    in_sl_dir_raw = getattr(args, "in_shortlist_dir", None)
    in_sl_dir = Path(in_sl_dir_raw).resolve() if in_sl_dir_raw else None
    eff_shortlist_only = bool(getattr(args, "shortlist_only", False) or in_sl_dir is not None)
    active_rerank_rows: int | None = None
    total_cand_rows: int = int(pq.read_metadata(cand_p).num_rows)
    if in_sl_dir is not None:
        cand_meta_df = pq.read_table(cand_p, columns=["dataset", "molecule_id", "key", "orig_row"]).to_pandas()
        sl_mask = IV3.load_in_shortlist_mask(cand_meta_df, in_sl_dir)
        active_rerank_rows = int(sl_mask.sum())
    elif eff_shortlist_only:
        if "in_shortlist" not in cand_schema.names:
            raise ValueError(
                "--shortlist-only / --shortlist-only-rerankers requires 'in_shortlist' column in candidates parquet "
                "or --in-shortlist-dir <SETRANK_DEV_CACHE|mask.parquet>"
            )
        sl_col = pq.read_table(cand_p, columns=["in_shortlist"]).column("in_shortlist").to_numpy(zero_copy_only=False)
        active_rerank_rows = int(sl_col.astype(bool).sum())

    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else (V3_BUILD / ("external_scores" if args.external else "dev_scores") / str(args.run_tag))
    )
    session = str(args.session or f"v3-infer-{args.run_tag}")

    # Validate all ranker/flare instrument overrides upfront BEFORE any VM allocation (fail-fast 0-CU)
    rk_inst_ov = validate_instrument_override(getattr(args, "ranker_instrument_override", None))
    rk_also_ov = IV3.parse_extra_inst_overrides(getattr(args, "ranker_also_inst_overrides", ""), base_override=rk_inst_ov)
    fl_inst_ov = validate_instrument_override(getattr(args, "flare_instrument_override", None))
    fl_also_ov = IV3.parse_extra_inst_overrides(getattr(args, "flare_also_inst_overrides", ""), base_override=fl_inst_ov)

    ckpt_manifest = {
        "ranker": {t: {"path": str(p.resolve()), "sha256": IV3.file_sha256(p), "mb": round(p.stat().st_size / 1e6, 2)} for t, p in rankers.items()},
        "flare": {t: {"path": str(p.resolve()), "sha256": IV3.file_sha256(p), "mb": round(p.stat().st_size / 1e6, 2)} for t, p in flares.items()},
        "glacier_pos": {t: {"path": str(p.resolve()), "sha256": IV3.file_sha256(p), "mb": round(p.stat().st_size / 1e6, 2)} for t, p in g_pos.items()},
        "glacier_neg": {t: {"path": str(p.resolve()), "sha256": IV3.file_sha256(p), "mb": round(p.stat().st_size / 1e6, 2)} for t, p in g_neg.items()},
    }
    return {
        "candidates": cand_p.resolve(),
        "spectra": spec_p.resolve(),
        "datasets": sorted(cand_ds | spec_ds),
        "external": bool(args.external),
        "dev_locked_path": dev_locked_p.resolve() if dev_locked_p else None,
        "locked": locked,
        "in_shortlist_dir": in_sl_dir,
        "eff_shortlist_only": eff_shortlist_only,
        "total_cand_rows": total_cand_rows,
        "active_rerank_rows": active_rerank_rows if active_rerank_rows is not None else total_cand_rows,
        "out_dir": out_dir,
        "session": session,
        "rankers": rankers,
        "flares": flares,
        "glacier_pos": g_pos,
        "glacier_neg": g_neg,
        "ranker_instrument_override": rk_inst_ov,
        "ranker_also_inst_overrides": rk_also_ov,
        "flare_instrument_override": fl_inst_ov,
        "flare_also_inst_overrides": fl_also_ov,
        "ckpt_manifest": ckpt_manifest,
    }


def build_remote_infer_cmd(
    args: argparse.Namespace,
    validated: dict[str, Any],
    *,
    gpu_name: str | None = None,
    in_shortlist_mask_local: Path | None = None,
) -> tuple[list[str], list[tuple[Path, str]], dict[str, int]]:
    """Construct exact remote `infer_v3_bundle.py` argv + `(local_path, remote_path)` upload manifest."""
    limits = effective_runtime_limits(gpu_name or str(args.gpu), args)
    uploads: list[tuple[Path, str]] = [
        (validated["candidates"], "/content/data/candidates.parquet"),
        (validated["spectra"], "/content/data/spectra.parquet"),
    ]
    cmd = [
        "python3", "-I", "/content/work/pipeline/results/v3_eval/scripts/infer_v3_bundle.py",
        "--candidates", "/content/data/candidates.parquet",
        "--spectra", "/content/data/spectra.parquet",
        "--out-dir", "/content/out_v3",
        "--device", "cuda",
        "--workers", str(limits["workers"]),
        "--glacier-score-workers", str(limits["glacier_score_workers"]),
        "--flare-spec-batch-size", str(int(args.flare_spec_batch_size)),
        "--flare-mol-batch-size", str(int(args.flare_mol_batch_size)),
        "--flare-chunk-smis", str(limits["flare_chunk_smis"]),
        "--glacier-batch-size", str(int(args.glacier_batch_size)),
    ]
    if validated["external"]:
        assert validated["dev_locked_path"] is not None
        uploads.append((validated["dev_locked_path"], "/content/data/dev_locked_v3.json"))
        cmd += ["--allow-external", "--dev-locked", "/content/data/dev_locked_v3.json", "--remote-dev-locked"]
    if validated["eff_shortlist_only"]:
        cmd.append("--shortlist-only-rerankers")
    if validated["in_shortlist_dir"] is not None:
        if in_shortlist_mask_local is not None:
            uploads.append((in_shortlist_mask_local, "/content/data/in_shortlist_mask.parquet"))
        cmd += ["--in-shortlist-dir", "/content/data/in_shortlist_mask.parquet"]
    if args.gnps_35ev:
        cmd.append("--gnps-35ev")
    if args.no_pos_mh:
        cmd.append("--no-pos-mh")
    if getattr(args, "flare_strip_stereo", False):
        cmd.append("--flare-strip-stereo")
    fl_inst_ov = validate_instrument_override(getattr(args, "flare_instrument_override", None))
    if fl_inst_ov is not None:
        cmd += ["--flare-instrument-override", fl_inst_ov]
    if getattr(args, "flare_also_unknown_inst", False):
        cmd.append("--flare-also-unknown-inst")
    fl_also = IV3.parse_extra_inst_overrides(getattr(args, "flare_also_inst_overrides", ""), base_override=fl_inst_ov)
    if fl_also:
        cmd += ["--flare-also-inst-overrides", ",".join(fl_also)]
    rk_inst_ov = validate_instrument_override(getattr(args, "ranker_instrument_override", None))
    if rk_inst_ov is not None:
        cmd += ["--ranker-instrument-override", rk_inst_ov]
    rk_also = IV3.parse_extra_inst_overrides(getattr(args, "ranker_also_inst_overrides", ""), base_override=rk_inst_ov)
    if rk_also:
        cmd += ["--ranker-also-inst-overrides", ",".join(rk_also)]

    # Deduplicate identical local checkpoint paths in upload list while preserving exact tag mappings
    uploaded_remote: dict[str, str] = {}
    for flag, kind, mapping in (
        ("--ranker", "ranker", validated["rankers"]),
        ("--flare", "flare", validated["flares"]),
        ("--glacier-pos", "glacier_pos", validated["glacier_pos"]),
        ("--glacier-neg", "glacier_neg", validated["glacier_neg"]),
    ):
        for tag, local_p in mapping.items():
            key = str(local_p.resolve())
            if key not in uploaded_remote:
                rem = f"/content/ckpts/{kind}_{tag}.pt"
                uploaded_remote[key] = rem
                uploads.append((local_p.resolve(), rem))
            cmd += [flag, f"{tag}={uploaded_remote[key]}"]
    return cmd, uploads, limits


def run_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Strict 0-CU dry-run verifying inputs, CASMI lock, code zip, uploads, and remote command."""
    val = validate_launch_inputs(args)
    cmd, uploads, limits = build_remote_infer_cmd(args, val, gpu_name=str(args.gpu))
    with tempfile.TemporaryDirectory(prefix="v3_code_plan_") as td:
        zp = build_code_zip(Path(td) / "code.zip")
        zip_mb = round(zp.stat().st_size / 1e6, 3)
        zip_sha = IV3.file_sha256(zp)
    cu_budget = compute_cu_budget_check(
        str(args.gpu),
        str(args.fallback_gpu or ""),
        float(getattr(args, "wall_timeout", 3600.0)),
        float(getattr(args, "max_cu_budget", 15.0)),
    )
    plan = {
        "mode": "plan_0cu",
        "run_tag": str(args.run_tag),
        "session": val["session"],
        "session_config": str(session_config_path(val["session"], mkdir=False)),
        "gpu": str(args.gpu),
        "fallback_gpu": str(args.fallback_gpu or ""),
        "cu_budget": cu_budget,
        "effective_limits": limits,
        "external": val["external"],
        "datasets": val["datasets"],
        "total_cand_rows": val["total_cand_rows"],
        "active_rerank_rows": val["active_rerank_rows"],
        "shortlist_only_rerankers": val["eff_shortlist_only"],
        "in_shortlist_dir": str(val["in_shortlist_dir"]) if val["in_shortlist_dir"] else None,
        "gnps_35ev": bool(args.gnps_35ev),
        "flare_strip_stereo": bool(getattr(args, "flare_strip_stereo", False)),
        "flare_instrument_override": validate_instrument_override(getattr(args, "flare_instrument_override", None)),
        "flare_also_unknown_inst": bool(getattr(args, "flare_also_unknown_inst", False)),
        "flare_also_inst_overrides": IV3.parse_extra_inst_overrides(
            getattr(args, "flare_also_inst_overrides", ""),
            base_override=getattr(args, "flare_instrument_override", None),
        ),
        "ranker_instrument_override": validate_instrument_override(getattr(args, "ranker_instrument_override", None)),
        "ranker_also_inst_overrides": IV3.parse_extra_inst_overrides(
            getattr(args, "ranker_also_inst_overrides", ""),
            base_override=getattr(args, "ranker_instrument_override", None),
        ),
        "out_dir": str(val["out_dir"]),
        "code_zip_mb": zip_mb,
        "code_zip_sha256": zip_sha[:16],
        "uploads": [
            {"local": str(lp), "remote": rp, "mb": round(lp.stat().st_size / 1e6, 2)}
            for lp, rp in uploads
        ],
        "total_upload_mb": round(zip_mb + sum(lp.stat().st_size / 1e6 for lp, _ in uploads), 2),
        "checkpoints": val["ckpt_manifest"],
        "remote_cmd": cmd,
    }
    print(json.dumps(plan, indent=2))
    return plan


def run_colab_inference(args: argparse.Namespace) -> dict[str, Any]:
    """Allocate Colab L4 GPU, upload bundle + checkpoints, run strict-FP32 inference, download parquets, stop VM."""
    val = validate_launch_inputs(args)
    if not getattr(args, "confirm_gpu_spend", False):
        raise RuntimeError(
            "Refusing to allocate Colab GPU VM without --confirm-gpu-spend "
            "(explicit user authorization required before spending compute units)."
        )
    cu_budget = enforce_cu_budget(args)

    import colab_ops
    from pipeline.results.flare_v2.scripts import colab_flare_v2 as _fv2

    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    colab_ops.C.COLAB_DIR = COLAB_DIR
    _fv2.COLAB_DIR = COLAB_DIR

    session = val["session"]
    cfg_path = session_config_path(session, mkdir=True)
    out_dir: Path = val["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    code_zip = COLAB_DIR / f"v3_infer_code_{args.run_tag}_{os.getpid()}.zip"
    in_sl_mask_staged: Path | None = None
    alloc_attempted = False
    allocated_gpu: str | None = None
    t0 = time.monotonic()

    try:
        build_code_zip(code_zip)
        log(f"[{session}] Code zip built: {code_zip.name} ({code_zip.stat().st_size / 1e6:.2f} MB)")
        if val["in_shortlist_dir"] is not None:
            in_sl_mask_staged = COLAB_DIR / f"v3_in_shortlist_mask_{args.run_tag}_{os.getpid()}.parquet"
            n_act, n_tot = _stage_compact_in_shortlist_mask(val["candidates"], val["in_shortlist_dir"], in_sl_mask_staged)
            log(f"[{session}] Staged compact in_shortlist mask ({n_act:,}/{n_tot:,} active rows, {in_sl_mask_staged.stat().st_size / 1e6:.2f} MB)")

        log(
            f"[{session}] CU budget check passed: worst_case={cu_budget['worst_case_cu']:.2f} CU "
            f"<= cap={cu_budget['max_cu_budget']:.2f} CU ({cu_budget['worst_case_cu_by_gpu']})"
        )
        colab_ops.check_status(config=cfg_path)
        alloc_attempted = True
        allocated_gpu = colab_ops.allocate_session(
            session,
            str(args.gpu),
            high_mem=bool(args.high_mem),
            fallback_gpu=str(args.fallback_gpu or "") or None,
            config=cfg_path,
        )
        # Build remote command AFTER allocation so T4 fallback dynamically clamps workers/chunks
        cmd, uploads, limits = build_remote_infer_cmd(
            args, val, gpu_name=allocated_gpu, in_shortlist_mask_local=in_sl_mask_staged,
        )
        log(f"[{session}] Allocated GPU={allocated_gpu} (limits={limits}); uploading code zip...")

        _fv2.upload_chunked_parallel(session, code_zip, "/content/code.zip", chunk_mb=25, max_workers=6, config=cfg_path)
        setup_py = COLAB_DIR / f"_setup_{session}_{os.getpid()}.py"
        setup_py.write_text(
            "import os, subprocess, sys, zipfile\n"
            "for d in ('/content/work', '/content/data', '/content/ckpts', '/content/out_v3'):\n"
            "    os.makedirs(d, exist_ok=True)\n"
            "with zipfile.ZipFile('/content/code.zip', 'r') as zf:\n"
            "    zf.extractall('/content/work')\n"
            "need = []\n"
            "for mod, pkg in (('rdkit', 'rdkit'), ('pyarrow', 'pyarrow'), ('numba', 'numba')):\n"
            "    try:\n"
            "        __import__(mod)\n"
            "    except ImportError:\n"
            "        need.append(pkg)\n"
            "if need:\n"
            "    print('Installing:', need, flush=True)\n"
            "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--no-cache-dir', '-q', *need])\n"
            "import torch\n"
            "print('V3_SETUP_OK', torch.__version__, torch.cuda.is_available(), "
            "torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu', flush=True)\n"
        )
        try:
            colab_ops.exec_with_retry(
                session, setup_py, remote_timeout=300, local_timeout=330.0, retries=3,
                sentinel="V3_SETUP_OK", config=cfg_path,
            )
        finally:
            setup_py.unlink(missing_ok=True)

        if len(uploads) > 1:
            _fv2.upload_batch_parallel(
                session, uploads, chunk_mb=35, max_workers=8, retries=3, config=cfg_path,
            )
        else:
            for local_p, remote_p in uploads:
                _fv2.upload_chunked_parallel(
                    session, local_p, remote_p, chunk_mb=35, max_workers=6, retries=3, config=cfg_path,
                )

        log(f"[{session}] Launching remote strict-FP32 v3 inference (wall_timeout={args.wall_timeout}s)...")
        colab_ops.run_remote_bg(
            session,
            f"v3infer_{args.run_tag}",
            cmd,
            pre_python="import os; os.makedirs('/content/out_v3', exist_ok=True)\n",
            poll_sec=int(args.poll_sec),
            max_seconds=float(args.wall_timeout),
            max_idle_seconds=float(args.max_idle_seconds),
            config=cfg_path,
        )

        # Download inference_summary.json + all expected output parquets
        expected_files = ["inference_summary.json"]
        if val["rankers"]:
            expected_files.append("ranker_v3_scores.parquet")
        if val["flares"]:
            expected_files.append("flare_v3_scores.parquet")
        if val["glacier_pos"] or val["glacier_neg"]:
            expected_files.append("glacier_v3_scores.parquet")

        downloaded: dict[str, str] = {}
        for fn in expected_files:
            dst = out_dir / fn
            _fv2.download_chunked_parallel(
                session, f"/content/out_v3/{fn}", dst, chunk_mb=25, max_workers=8, retries=3, config=cfg_path,
            )
            downloaded[fn] = IV3.file_sha256(dst)

        # Cross-verify remote summary SHA-256s against local manifest and write local_manifest.json
        rem_sum = json.loads((out_dir / "inference_summary.json").read_text())
        for fam, sub_k, man_k in (
            ("ranker", "checkpoints", "ranker"),
            ("flare", "checkpoints", "flare"),
            ("glacier", "pos_checkpoints", "glacier_pos"),
            ("glacier", "neg_checkpoints", "glacier_neg"),
        ):
            rem_ckpts = (rem_sum.get("outputs", {}).get(fam) or {}).get(sub_k) or {}
            for tag, info in val["ckpt_manifest"][man_k].items():
                got_sha = (rem_ckpts.get(tag) or {}).get("sha256")
                if got_sha != info["sha256"]:
                    raise RuntimeError(
                        f"Checkpoint SHA-256 mismatch between local {man_k}/{tag} ({info['sha256'][:12]}) "
                        f"and remote summary ({str(got_sha)[:12]})"
                    )

        local_manifest = {
            "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            "run_tag": str(args.run_tag),
            "session": session,
            "gpu_allocated": allocated_gpu,
            "effective_limits": limits,
            "external": val["external"],
            "datasets": val["datasets"],
            "candidates": str(val["candidates"]),
            "spectra": str(val["spectra"]),
            "shortlist_only_rerankers": val["eff_shortlist_only"],
            "in_shortlist_dir": str(val["in_shortlist_dir"]) if val["in_shortlist_dir"] else None,
            "gnps_35ev": bool(args.gnps_35ev),
            "flare_strip_stereo": bool(getattr(args, "flare_strip_stereo", False)),
            "flare_instrument_override": validate_instrument_override(getattr(args, "flare_instrument_override", None)),
            "flare_also_unknown_inst": bool(getattr(args, "flare_also_unknown_inst", False)),
            "flare_also_inst_overrides": IV3.parse_extra_inst_overrides(
                getattr(args, "flare_also_inst_overrides", ""),
                base_override=getattr(args, "flare_instrument_override", None),
            ),
            "ranker_instrument_override": validate_instrument_override(getattr(args, "ranker_instrument_override", None)),
            "ranker_also_inst_overrides": IV3.parse_extra_inst_overrides(
                getattr(args, "ranker_also_inst_overrides", ""),
                base_override=getattr(args, "ranker_instrument_override", None),
            ),
            "elapsed_s": round(time.monotonic() - t0, 1),
            "downloaded_sha256s": downloaded,
            "checkpoints": val["ckpt_manifest"],
        }
        (out_dir / "local_manifest.json").write_text(json.dumps(local_manifest, indent=2) + "\n")
        log(f"[{session}] Downloaded & verified {list(downloaded)} -> {out_dir} in {local_manifest['elapsed_s']}s")
        return local_manifest
    finally:
        if alloc_attempted:
            try:
                colab_ops.run_colab("stop", "-s", session, timeout=180.0, check=False, config=cfg_path)
            finally:
                colab_ops.check_status(config=cfg_path)
        code_zip.unlink(missing_ok=True)
        if in_sl_mask_staged is not None:
            in_sl_mask_staged.unlink(missing_ok=True)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Colab L4 GPU Launcher for Track v3 Inference (Dev-Only by Default)")
    ap.add_argument("--run-tag", required=True, help="Output subdirectory tag under build/v3_eval/{dev,external}_scores/")
    ap.add_argument("--session", default=None, help="Explicit Colab session name (default: v3-infer-<run-tag>)")
    ap.add_argument("--gpu", default="L4", help="Primary Colab GPU (default: L4)")
    ap.add_argument("--fallback-gpu", default="A100", help="Comma-separated fallback GPUs (default: A100; T4 excluded by default for RAM safety)")
    ap.add_argument("--high-mem", action="store_true", help="Request high-RAM Colab VM")
    ap.add_argument("--plan", action="store_true", help="Strict 0-CU dry run (no Colab CLI calls)")
    ap.add_argument("--confirm-gpu-spend", action="store_true", help="Explicit confirmation required to allocate a Colab VM")
    ap.add_argument("--max-cu-budget", type=float, default=15.0, help="Hard worst-case Colab CU budget cap across primary+fallback GPUs (default: 15.0)")
    ap.add_argument("--candidates", default=str(DEFAULT_DEV_CANDIDATES), help="Candidates parquet path")
    ap.add_argument("--spectra", default=str(DEFAULT_DEV_SPECTRA), help="Spectra parquet path")
    ap.add_argument("--ranker", action="append", default=[], help="TAG=/path/to/ranker.pt (repeatable)")
    ap.add_argument("--flare", action="append", default=[], help="TAG=/path/to/flare.pt (repeatable)")
    ap.add_argument("--glacier-pos", action="append", default=[], help="TAG=/path/to/glacier_pos.pt (repeatable)")
    ap.add_argument("--glacier-neg", action="append", default=[], help="TAG=/path/to/glacier_neg.pt (repeatable)")
    ap.add_argument("--external", action="store_true", help="Unlock locked external CASMI inference (requires --dev-locked)")
    ap.add_argument("--dev-locked", default=None, help="Verified dev_locked_v3.json (required with --external)")
    ap.add_argument("--out-dir", default=None, help="Override output directory")
    ap.add_argument("--wall-timeout", type=float, default=3600.0, help="Hard wall timeout in seconds (default: 3600.0 = 1h)")
    ap.add_argument("--poll-sec", type=int, default=30, help="Background poll interval in seconds")
    ap.add_argument("--max-idle-seconds", type=float, default=1200.0, help="Idle timeout in seconds")
    ap.add_argument("--shortlist-only", "--shortlist-only-rerankers", dest="shortlist_only", action="store_true", help="Score FLARE/GLACIER only on in_shortlist==True rows (Ranker still scores ALL rows)")
    ap.add_argument("--in-shortlist-dir", default=None, help="SETRANK_DEV_CACHE directory (or mask parquet) supplying aligned in_shortlist column")
    ap.add_argument("--gnps-35ev", action="store_true", help="Forward --gnps-35ev to infer_v3_bundle.py (Wave D GNPS 35 eV dev cache policy)")
    ap.add_argument("--no-pos-mh", action="store_true", help="Forward --no-pos-mh to infer_v3_bundle.py")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--glacier-score-workers", type=int, default=4, help="Cap multiprocessing workers for GLACIER routed_cosines (default: 4)")
    ap.add_argument("--flare-spec-batch-size", type=int, default=256)
    ap.add_argument("--flare-mol-batch-size", type=int, default=256)
    ap.add_argument("--flare-chunk-smis", type=int, default=32768)
    ap.add_argument("--flare-strip-stereo", action="store_true", help="Forward --flare-strip-stereo to infer_v3_bundle.py")
    ap.add_argument("--flare-instrument-override", default=None, choices=VALID_INSTRUMENT_OVERRIDES, help="Forward --flare-instrument-override to infer_v3_bundle.py (global or targeted src->dst)")
    ap.add_argument("--flare-also-unknown-inst", action="store_true", help="Forward --flare-also-unknown-inst to infer_v3_bundle.py (scores instrument='unknown' in same pass)")
    ap.add_argument("--flare-also-inst-overrides", default="", help="Forward comma-separated --flare-also-inst-overrides (e.g. timsTOF->QTOF,timsTOF->unknown) to infer_v3_bundle.py")
    ap.add_argument("--ranker-instrument-override", default=None, choices=VALID_INSTRUMENT_OVERRIDES, help="Forward --ranker-instrument-override to infer_v3_bundle.py (global or targeted src->dst)")
    ap.add_argument("--ranker-also-inst-overrides", default="", help="Forward comma-separated --ranker-also-inst-overrides (e.g. timsTOF->QTOF,timsTOF->unknown) to infer_v3_bundle.py")
    ap.add_argument("--glacier-batch-size", type=int, default=64)
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.plan:
        run_plan(args)
    else:
        run_colab_inference(args)


if __name__ == "__main__":
    main()
