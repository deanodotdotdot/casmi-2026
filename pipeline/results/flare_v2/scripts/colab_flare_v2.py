"""Battle-hardened Google Colab orchestrator for Wave C2 (`FLARE v2`).

Matches and upgrades Wave C1's operational safety & high-tier GPU scaling patterns:
  - GPU priority: `--gpu H100 --fallback-gpu G4,A100,L4` (auto VRAM batch/LR scaling:
    `B=512, max_neg=512` on >=36 GB H100/G4/A100; `B=256, max_neg=256` with `lr/sqrt(2)` on L4).
  - Strict `0 CU` `plan` dry-run mode (NEVER invokes `colab` CLI; verifies all prep artifacts,
    warm-start checkpoints, code tarball, VRAM-scaled commands, and CU/wall-time estimates!).
  - Thread-safe `queue.Queue` 6-way parallel chunked uploads (`upload_chunked_parallel`) with
    per-worker config copies and remote SHA-256 verification.
  - Single-level `_build_bg_runner_source()` + `_build_bg_start_source()` via `f.write({runner_src!r})`
    with `compile()` guards + hard remote deadline (`SIGTERM` -> 60s grace -> `SIGKILL`, `rc == 124`).
  - Periodic mid-run atomic sync of `metrics.jsonl`, `best_ema.pt`, and `best.pt`.
  - Active `--max-cu-budget` enforcement (pre-flight BEFORE allocating any VM + live own-session
    monitoring during polling so concurrent agents on the shared account never trigger false aborts).
  - Unconditional `colab stop -s <name>` in nested `try/finally`, strictly gating `_pull_outputs`
    and CU ledger writes on `allocated_gpu is not None`!
  - Isolated per-session `--config build/flare_v2/colab/sessions_<name>.json` and explicit `-s <name>`.
  - Immediate cleanup of temporary local files (`_tmp_combined_slim_*.parquet`, `flare_v2_code_*.tar.gz`)
    so worktree `build/` stays strictly < 2.5 GB.

Subcommands:
  plan    0-CU local dry run verifying all prebuilt zero-leakage artifacts, warm-starts, and commands.
  bench   ~3-5 min live GPU throughput/VRAM benchmark (`B=256` vs `B=512`, normal + exact-formula curr).
  train   Full 36-epoch FLARE v2 training + immediate GPU dev folds 0-4 inference on the same VM.
  attach  Attach cleanly to an already-running remote `_bg_<run_name>` session and pull/stop cleanly.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import sys
import tarfile
import threading
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SIM_SCRIPTS = ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"
if str(SIM_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SIM_SCRIPTS))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

import colab_ops  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

MAIN = INPUTS.parent
FV2_BUILD = OUT / "flare_v2"
PREP_DIR = FV2_BUILD / "prep"
COLAB_DIR = FV2_BUILD / "colab"
CU_LEDGER = COLAB_DIR / "cu_ledger.jsonl"
colab_ops.C.COLAB_DIR = COLAB_DIR

# Read-only external inputs (NEVER modified!)
SIM_FACTORY_DIR = Path("/home/dean/mass-spec-exp-sim-factory/build/sim_factory")
R2B_NEG_DIR = Path("/home/dean/mass-spec-exp-ranker-2b/build/ranker_2b/negatives")
SETRANK_DEV_CACHE = Path("/home/dean/mass-spec-exp-setrank-structure/build/setrank/dev_cache")
T2_CROSS_PACKS = Path("/home/dean/mass-spec-exp-pos-energy/build/pos_energy/packs/t2_cross")
CAPTURES_DIR = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/answers_at_places_2_to_25/capture")
FLARE_V1_DEV_BUNDLE = Path("/home/dean/mass-spec-exp-flare-maxsim/build/flare/colab/dev_infer_bundle")

DEFAULT_RANKER_INIT = INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_B_best.pt"
DEFAULT_GLACIER_INIT = INPUTS / "glacier" / "s3_arm3_v2.pt"
FALLBACK_GLACIER_V1 = INPUTS / "glacier" / "s3_arm3.pt"
DEFAULT_COMBINED = INPUTS / "clean" / "combined.parquet"
DEFAULT_POOL_A = INPUTS / "ranker" / "pool_A.parquet"
DEFAULT_LIB_KEYS = INPUTS / "ranker" / "library_keys.parquet"
DEFAULT_TMF = R2B_NEG_DIR / "train_molecule_formulas.parquet"
DEFAULT_SIM_MANIFEST = SIM_FACTORY_DIR / "factory_manifest.json"
DEFAULT_SIM_MOLS = SIM_FACTORY_DIR / "simulated_molecules.parquet"
DEFAULT_POS_MH = SIM_FACTORY_DIR / "simulated_s3_arm3_pos_mh.parquet"
DEFAULT_NEG_MH = SIM_FACTORY_DIR / "simulated_s2_neg_mh.parquet"
DEFAULT_NEG_FORMATE = SIM_FACTORY_DIR / "simulated_s2_neg_formate.parquet"

# Prebuilt Phase-1 zero-leakage worktree prep assets
DEFAULT_BANNED = PREP_DIR / "banned_keys_flare_v2.txt"
DEFAULT_SIM_EXCLUDE = PREP_DIR / "sim_exclude_keys.txt"
DEFAULT_EXACT_NEG_CLEAN = PREP_DIR / "exact_formula_negatives_clean.parquet"
DEFAULT_VAL_PANEL = PREP_DIR / "val_exact_formula_panel.parquet"
DEFAULT_PREP_MANIFEST = PREP_DIR / "prep_manifest.json"

DEV_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)

# Conservative pre-flight Colab CU/hr rates & 36-epoch FLARE v2 runtime estimates
# (Calibrated directly from FLARE v1's measured 24-ep = 1.77 h on G4 Blackwell at 11.20 CU/hr!)
APPROX_CU_PER_HR: dict[str, float] = {"H100": 11.8, "G4": 11.2, "A100": 6.8, "L4": 2.33, "T4": 1.18}
EST_HOURS_36EP: dict[str, float] = {"H100": 2.25, "G4": 2.65, "A100": 3.80, "L4": 9.50}
_LOG_LOCK = threading.Lock()
_UID_SEQ = 0


def _next_uid() -> str:
    global _UID_SEQ
    with _LOG_LOCK:
        _UID_SEQ += 1
        return f"{os.getpid()}_{_UID_SEQ}"


def _safe_session_tag(session: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in session)


def log(msg: str) -> None:
    with _LOG_LOCK:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def sess_cfg(session: str) -> Path:
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in session)
    return COLAB_DIR / f"sessions_{safe}.json"


def parse_cu_balance(stdout: str) -> float | None:
    for line in stdout.splitlines():
        if "Current balance:" in line:
            try:
                return float(line.split("Current balance:")[1].strip().split()[0])
            except Exception:
                return None
    return None


def append_cu_ledger(entry: dict[str, Any]) -> None:
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    with _LOG_LOCK:
        with open(CU_LEDGER, "a") as f:
            f.write(json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), **entry}) + "\n")


def estimate_run_cu(gpu: str, epochs: int) -> tuple[float, float]:
    """Return conservative `(est_hours, est_cu)` for FLARE v2 training + upload + dev inference."""
    g = str(gpu).upper()
    rate = APPROX_CU_PER_HR.get(g, 11.8)
    hrs = EST_HOURS_36EP.get(g, 3.0) * (max(int(epochs), 1) / 36.0) + 0.18
    return round(hrs, 2), round(rate * hrs, 2)


def parse_fallback_gpus(raw: str | None) -> list[str]:
    return [g.strip().upper() for g in str(raw or "").split(",") if g.strip()]


def check_cu_budget(args: argparse.Namespace, kind: str = "train") -> float:
    """Actively enforce `--max-cu-budget` across primary AND all fallback GPUs BEFORE allocating any VM."""
    budget = float(args.max_cu_budget)
    if budget <= 0.0:
        raise RuntimeError(f"--max-cu-budget must be positive, got {budget}")
    gpus_to_check = [str(args.gpu).upper()]
    for fg in parse_fallback_gpus(getattr(args, "fallback_gpu", "")):
        if fg not in gpus_to_check:
            gpus_to_check.append(fg)
    est_by_gpu: dict[str, float] = {}
    for g in gpus_to_check:
        if kind == "bench":
            est_by_gpu[g] = round(0.18 * APPROX_CU_PER_HR.get(g, 11.8), 2)
        else:
            _, est_by_gpu[g] = estimate_run_cu(g, args.epochs)
    worst_gpu, max_cu = max(est_by_gpu.items(), key=lambda kv: kv[1])
    if max_cu > budget:
        raise RuntimeError(
            f"Refusing to allocate VM: worst-case {kind} spend ({max_cu:.2f} CU on {worst_gpu}, "
            f"pool={est_by_gpu}, epochs={getattr(args, 'epochs', 0)}) exceeds --max-cu-budget={budget:.2f} CU"
        )
    return max_cu


def resolve_bench_params(bench_batches_str: str, max_neg_req: int, gpu_vram_mib: int) -> tuple[list[int], int]:
    """Clamp benchmark batch sizes and `max_neg_per_batch` safely for the allocated GPU's VRAM."""
    req = [int(x.strip()) for x in str(bench_batches_str).split(",") if x.strip()]
    if not req:
        req = [256]
    if gpu_vram_mib < 36_000:
        batches = [b for b in req if b <= 256] or [256]
        max_neg = min(int(max_neg_req), 256) if int(max_neg_req) > 0 else 256
    else:
        batches = req
        max_neg = int(max_neg_req) if int(max_neg_req) > 0 else 512
    return batches, max_neg


def resolve_batch_and_lrs(
    requested_batch: int,
    gpu_vram_mib: int,
    args: argparse.Namespace,
    force_batch: bool = False,
) -> dict[str, float | int]:
    """Select VRAM-safe batch size, max_neg_per_batch, and differential AdamW LRs."""
    high_vram = gpu_vram_mib >= 36_000  # H100 80GB, G4 96GB, A100 40/80GB
    if requested_batch <= 0:
        bs = 512 if high_vram else 256
    else:
        if requested_batch >= 512 and not high_vram and not force_batch:
            raise RuntimeError(
                f"Refusing batch_size={requested_batch} on {gpu_vram_mib} MiB GPU (< 36 GiB); "
                "use --batch-size 0 (auto), --batch-size 256, or pass --force-batch-size"
            )
        bs = int(requested_batch)

    max_neg = int(args.max_neg_per_batch) if args.max_neg_per_batch > 0 else (512 if bs >= 512 else 256)
    scale = (bs / 512.0) ** 0.5  # baseline LRs calibrated at B=512
    lr_dreams = float(args.lr_dreams) if args.lr_dreams is not None else float(f"{3e-5 * scale:.6g}")
    lr_fx = float(args.lr_fourier_ext) if args.lr_fourier_ext is not None else float(f"{6e-5 * scale:.6g}")
    lr_graph = float(args.lr_graphormer) if args.lr_graphormer is not None else float(f"{6e-5 * scale:.6g}")
    lr_heads = float(args.lr_heads) if args.lr_heads is not None else float(f"{6e-4 * scale:.6g}")
    return {
        "batch_size": bs,
        "max_neg_per_batch": max_neg,
        "lr_dreams": lr_dreams,
        "lr_fourier_ext": lr_fx,
        "lr_graphormer": lr_graph,
        "lr_heads": lr_heads,
    }


def build_code_tarball(out_path: Path) -> Path:
    """Package minimal self-contained code tree needed on Colab (zero build/data/legacy-pipeline)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    include_dirs = (
        "clean",
        "pipeline/flare",
        "pipeline/glacier",
        "pipeline/isomer_rank",
    )
    include_files = (
        "pipeline/__init__.py",
        "pipeline/paths.py",
        "pipeline/results/flare_v2/scripts/train_flare_v2.py",
        "pipeline/results/flare_v2/scripts/infer_flare_v2.py",
    )
    try:
        with tarfile.open(tmp, "w:gz") as tf:
            for rel in include_files:
                p = ROOT / rel
                if not p.is_file():
                    raise FileNotFoundError(f"missing required file for code tarball: {p}")
                tf.add(p, arcname=rel)
            for rel_d in include_dirs:
                d = ROOT / rel_d
                for p in sorted(d.rglob("*")):
                    if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo", ".tmp") or p.is_dir():
                        continue
                    tf.add(p, arcname=str(p.relative_to(ROOT)))
        os.replace(tmp, out_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return out_path


def build_slim_library(dst: Path, banned_path: Path) -> Path:
    """Write temporary slim float32 banned-filtered combined.parquet (~540 MB vs 1,396 MB)."""
    cols = [
        "molecule_key", "normalized_smiles", "exact_mass", "adduct", "instrument_class",
        "collision_energy_ev", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities",
    ]
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 100_000_000:
        log(f"Reusing existing temporary slim library: {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
        return dst
    banned = {l.strip() for l in banned_path.read_text().splitlines() if l.strip()}
    banned14 = {k[:14] for k in banned}
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    log(f"Building temporary slim float32 banned-filtered library from {DEFAULT_COMBINED}...")
    pf = pq.ParquetFile(DEFAULT_COMBINED)
    avail = set(pf.schema_arrow.names)
    out_cols = [c for c in cols if c in avail] + (["ingest_lib"] if "ingest_lib" in avail else [])
    has_ik14 = "inchikey14" in avail
    read_cols = out_cols + (["inchikey14"] if has_ik14 else [])
    writer = None
    f32_list = pa.list_(pa.float32())
    rows_kept = 0
    rows_dropped = 0
    try:
        for g in range(pf.metadata.num_row_groups):
            tbl = pf.read_row_group(g, columns=read_cols)
            ks_g = tbl.column("molecule_key").to_pylist()
            if has_ik14:
                iks_g = tbl.column("inchikey14").to_pylist()
                m = np.fromiter(
                    (
                        k not in banned and k[:14] not in banned14 and (not ik or str(ik)[:14] not in banned14)
                        for k, ik in zip(ks_g, iks_g)
                    ),
                    bool,
                    tbl.num_rows,
                )
                tbl = tbl.drop_columns(["inchikey14"])
            else:
                m = np.fromiter((k not in banned and k[:14] not in banned14 for k in ks_g), bool, tbl.num_rows)
            rows_dropped += int((~m).sum())
            if not m.any():
                continue
            if not m.all():
                tbl = tbl.filter(pa.array(m))
            tbl = tbl.set_column(tbl.schema.get_field_index("ms2_mzs"), "ms2_mzs", pc.cast(tbl.column("ms2_mzs"), f32_list))
            tbl = tbl.set_column(
                tbl.schema.get_field_index("ms2_normalized_intensities"),
                "ms2_normalized_intensities",
                pc.cast(tbl.column("ms2_normalized_intensities"), f32_list),
            )
            if writer is None:
                writer = pq.ParquetWriter(tmp, tbl.schema, compression="zstd")
            writer.write_table(tbl)
            rows_kept += tbl.num_rows
        assert writer is not None
        writer.close()
        os.replace(tmp, dst)
    except BaseException:
        if writer is not None:
            writer.close()
        tmp.unlink(missing_ok=True)
        raise
    log(
        f"Temporary slim library ready: {dst} ({dst.stat().st_size / 1e6:.1f} MB; "
        f"{rows_kept:,} clean rows kept, {rows_dropped:,} banned rows excluded)"
    )
    return dst


def resolve_dev_infer_bundle() -> tuple[Path, Path]:
    """Reuse read-only dev unseen inference bundle from FLARE v1 if present, else build locally (ZERO CASMI!)."""
    ro_cand = FLARE_V1_DEV_BUNDLE / "dev_unseen_candidates.parquet"
    ro_spec = FLARE_V1_DEV_BUNDLE / "dev_unseen_spectra.parquet"
    if ro_cand.is_file() and ro_spec.is_file():
        return ro_cand, ro_spec

    out_dir = COLAB_DIR / "dev_infer_bundle"
    out_dir.mkdir(parents=True, exist_ok=True)
    cand_out = out_dir / "dev_unseen_candidates.parquet"
    spec_out = out_dir / "dev_unseen_spectra.parquet"
    if cand_out.is_file() and spec_out.is_file():
        return cand_out, spec_out

    cand_parts, spec_parts = [], []
    for ds in DEV_DATASETS:
        if "casmi" in ds.lower():
            raise RuntimeError("STRICT CASMI LOCK violated")
        sr = pq.read_table(SETRANK_DEV_CACHE / f"{ds}.parquet", columns=["molecule_id", "key", "orig_row"]).to_pandas()
        pk = pq.read_table(T2_CROSS_PACKS / f"{ds}.parquet", columns=["molecule_id", "key", "orig_row", "smiles"]).to_pandas()
        assert len(sr) == len(pk) and (sr["orig_row"].to_numpy() == pk["orig_row"].to_numpy()).all()
        pk["dataset"] = ds
        cand_parts.append(pk[["dataset", "molecule_id", "key", "orig_row", "smiles"]])
        target_mols = set(pk["molecule_id"].unique().tolist())
        cap = json.loads((CAPTURES_DIR / ds / "capture.json").read_text())
        sp_path = Path(cap["inputs"]["spectra"])
        sn = pq.read_schema(sp_path).names
        cols = ["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
        for c in ("collision_energy_ev", "instrument_type"):
            if c in sn:
                cols.append(c)
        sp_df = pq.read_table(sp_path, columns=cols).to_pandas()
        sp_df = sp_df[sp_df["molecule_id"].isin(target_mols)].copy()
        sp_df["dataset"] = ds
        if "collision_energy_ev" not in sp_df.columns:
            sp_df["collision_energy_ev"] = [None] * len(sp_df)
        if "instrument_type" not in sp_df.columns:
            sp_df["instrument_type"] = "timsTOF"
        spec_parts.append(
            sp_df[["dataset", "molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev", "instrument_type"]]
        )
    pq.write_table(pa.Table.from_pandas(pd.concat(cand_parts, ignore_index=True), preserve_index=False), cand_out, compression="zstd")
    pq.write_table(pa.Table.from_pandas(pd.concat(spec_parts, ignore_index=True), preserve_index=False), spec_out, compression="zstd")
    return cand_out, spec_out


# ---------------------------------------------------------------------------------------------------
# Thread-safe queue.Queue parallel chunked upload & single-level bg runner with compile() guards
# ---------------------------------------------------------------------------------------------------

def upload_chunked_parallel(
    session: str,
    local_path: Path,
    remote_path: str,
    chunk_mb: int = 35,
    max_workers: int = 6,
    retries: int = 3,
    config: Path | None = None,
) -> None:
    """Thread-safe parallel chunked upload using a `queue.Queue` of isolated `--config` files + SHA-256 verify."""
    assert config is not None
    local_path = Path(local_path)
    size = local_path.stat().st_size
    limit = chunk_mb * 1024 * 1024
    if size <= limit or max_workers <= 1:
        colab_ops.upload_chunked(session, local_path, remote_path, chunk_mb=chunk_mb, retries=retries, config=config)
        return

    expected_sha = sha256_file(local_path)
    n_chunks = (size + limit - 1) // limit
    t0 = time.monotonic()
    log(f"[{session}] Parallel upload ({max_workers}x) {local_path.name} ({size / 1e6:.1f} MB) -> {remote_path} ({n_chunks} chunks)...")

    cfg_q: queue.Queue[Path] = queue.Queue()
    worker_cfgs: list[Path] = []
    for wi in range(max_workers):
        wc = COLAB_DIR / f"_upcfg_{session}_{wi}.json"
        shutil.copy2(config, wc)
        worker_cfgs.append(wc)
        cfg_q.put(wc)

    def _upload_part(idx: int) -> str:
        tmp_local = COLAB_DIR / f"_pup_{session}_{local_path.stem}_{idx:03d}.part"
        tmp_remote = f"{remote_path}.part{idx:03d}"
        with open(local_path, "rb") as f:
            f.seek(idx * limit)
            data = f.read(limit)
        tmp_local.write_bytes(data)
        w_cfg = cfg_q.get()
        try:
            last_err = None
            for attempt in range(1, retries + 1):
                try:
                    colab_ops.run_colab("upload", "-s", session, str(tmp_local), tmp_remote, timeout=300.0, config=w_cfg)
                    return tmp_remote
                except Exception as e:
                    last_err = e
                    time.sleep(2 * attempt)
            raise RuntimeError(f"part {idx} upload failed for {remote_path}: {last_err}")
        finally:
            cfg_q.put(w_cfg)
            tmp_local.unlink(missing_ok=True)

    remote_parts = [""] * n_chunks
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(_upload_part, i): i for i in range(n_chunks)}
            for fut in concurrent.futures.as_completed(futs):
                remote_parts[futs[fut]] = fut.result()
    finally:
        for wc in worker_cfgs:
            wc.unlink(missing_ok=True)

    reassemble_py = (
        "import hashlib, os\n"
        f"parts = {remote_parts!r}\n"
        f"dst = {remote_path!r}\n"
        f"expected = {expected_sha!r}\n"
        "os.makedirs(os.path.dirname(dst) or '/content', exist_ok=True)\n"
        "h = hashlib.sha256()\n"
        "tmp = dst + '.joining'\n"
        "with open(tmp, 'wb') as out:\n"
        "    for p in parts:\n"
        "        with open(p, 'rb') as inp:\n"
        "            for buf in iter(lambda: inp.read(1 << 22), b''):\n"
        "                out.write(buf)\n"
        "                h.update(buf)\n"
        "got = h.hexdigest()\n"
        "assert got == expected, f'SHA-256 mismatch for {dst}: {got} != {expected}'\n"
        "os.replace(tmp, dst)\n"
        "for p in parts:\n"
        "    if os.path.exists(p):\n"
        "        os.remove(p)\n"
        "print(f'Verified {dst} ({os.path.getsize(dst):,} bytes, sha256={got[:12]}...)', flush=True)\n"
    )
    compile(reassemble_py, "<reassemble>", "exec")
    sf = COLAB_DIR / f"_pjoin_{session}_{int(time.time() * 1000) % 100000}.py"
    sf.write_text(reassemble_py)
    try:
        colab_ops.exec_with_retry(
            session, sf, remote_timeout=180, local_timeout=210.0, retries=3,
            sentinel=f"Verified {remote_path}", restart_on_fail=True, config=config,
        )
    finally:
        sf.unlink(missing_ok=True)
    dt = time.monotonic() - t0
    log(f"[{session}] Uploaded {local_path.name} ({size / 1e6:.1f} MB) in {dt:.1f}s ({size / 1e6 / max(dt, 1e-6):.2f} MB/s)")


def upload_batch_parallel(
    session: str,
    uploads: list[tuple[Path, str]],
    *,
    chunk_mb: int = 35,
    max_workers: int = 12,
    retries: int = 3,
    config: Path | None = None,
) -> None:
    """Flat multi-file parallel chunked upload with a single remote reassembly & SHA-256 verification pass."""
    if config is None:
        raise ValueError("config is required for upload_batch_parallel")
    if chunk_mb <= 0:
        raise ValueError(f"chunk_mb must be positive, got {chunk_mb}")
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}")
    if retries < 1:
        raise ValueError(f"retries must be >= 1, got {retries}")

    # 1. Deduplicate identical remote targets; fail fast if two different local files map to the same remote_path.
    seen_remote: dict[str, Path] = {}
    deduped: list[tuple[Path, str]] = []
    for lp_raw, rp_raw in uploads:
        lp = Path(lp_raw)
        rp = str(rp_raw).strip()
        if not rp:
            raise ValueError(f"Empty remote_path for local file: {lp}")
        lp_res = lp.resolve()
        if rp in seen_remote:
            if seen_remote[rp] != lp_res:
                raise ValueError(
                    f"Conflicting local files mapped to remote_path {rp!r}: {seen_remote[rp]} vs {lp_res}"
                )
            continue
        if not lp.is_file():
            raise FileNotFoundError(f"Local upload file not found: {lp}")
        seen_remote[rp] = lp_res
        deduped.append((lp, rp))

    if not deduped:
        return

    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    # 2. Compute local SHA-256 hashes (and sizes) of all files in parallel.
    def _stat_and_hash(lp: Path) -> tuple[int, str]:
        return int(lp.stat().st_size), sha256_file(lp)

    hash_workers = max(1, min(int(max_workers), len(deduped)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=hash_workers) as hexec:
        file_meta = list(hexec.map(_stat_and_hash, [lp for lp, _ in deduped]))

    # 3. Enqueue ALL chunks of ALL chunked files + single-shot uploads (<= chunk_mb) into one flat task queue.
    limit = int(chunk_mb) * 1024 * 1024
    safe_sess = _safe_session_tag(session)
    run_uid = _next_uid()
    total_bytes = sum(sz for sz, _ in file_meta)

    # Task tuple: (is_chunked, file_idx, local_path, remote_target, offset, part_idx)
    tasks: list[tuple[bool, int, Path, str, int, int]] = []
    manifest: list[dict[str, Any]] = []
    for file_idx, ((lp, rp), (size, expected_sha)) in enumerate(zip(deduped, file_meta)):
        if size <= limit:
            tasks.append((False, file_idx, lp, rp, 0, 0))
            manifest.append({"dst": rp, "sha256": expected_sha, "parts": []})
        else:
            n_chunks = (size + limit - 1) // limit
            remote_parts = [f"{rp}.part{idx:03d}" for idx in range(n_chunks)]
            for idx, rpart in enumerate(remote_parts):
                tasks.append((True, file_idx, lp, rpart, idx * limit, idx))
            manifest.append({"dst": rp, "sha256": expected_sha, "parts": remote_parts})

    n_workers = max(1, min(int(max_workers), len(tasks)))
    log(
        f"[{session}] Batch parallel upload ({n_workers}x): {len(deduped)} files "
        f"({total_bytes / 1e6:.1f} MB total, {len(tasks)} transfer tasks)..."
    )

    cfg_q: queue.Queue[Path] = queue.Queue()
    worker_cfgs: list[Path] = []
    try:
        for wi in range(n_workers):
            wc = COLAB_DIR / f"_upcfg_{safe_sess}_{run_uid}_{wi}.json"
            shutil.copy2(config, wc)
            worker_cfgs.append(wc)
            cfg_q.put(wc)

        def _upload_task(task: tuple[bool, int, Path, str, int, int]) -> None:
            is_chunked, file_idx, lp, target_remote, offset, part_idx = task
            tmp_local: Path | None = None
            try:
                if is_chunked:
                    tmp_local = COLAB_DIR / f"_pup_{safe_sess}_{run_uid}_{file_idx:03d}_{part_idx:03d}.part"
                    with open(lp, "rb") as f:
                        f.seek(offset)
                        data = f.read(limit)
                    tmp_local.write_bytes(data)
                    src_for_upload = tmp_local
                else:
                    src_for_upload = lp

                w_cfg = cfg_q.get()
                try:
                    last_err: Exception | None = None
                    for attempt in range(1, retries + 1):
                        try:
                            colab_ops.run_colab(
                                "upload", "-s", session, str(src_for_upload), target_remote,
                                timeout=300.0, config=w_cfg,
                            )
                            return
                        except Exception as e:
                            last_err = e
                            if attempt < retries:
                                time.sleep(2 * attempt)
                    raise RuntimeError(f"upload failed after {retries} attempts for {target_remote}: {last_err}")
                finally:
                    cfg_q.put(w_cfg)
            finally:
                if tmp_local is not None:
                    tmp_local.unlink(missing_ok=True)

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_upload_task, t) for t in tasks]
            try:
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()
            except BaseException:
                for f in futs:
                    f.cancel()
                raise
    finally:
        for wc in worker_cfgs:
            wc.unlink(missing_ok=True)

    # 4. Run ONE remote script to atomically reassemble every chunked file, verify SHA-256 of ALL files, and delete .part*.
    reassemble_py = (
        "import hashlib, os\n"
        f"manifest = {manifest!r}\n"
        "def _sha(p):\n"
        "    h = hashlib.sha256()\n"
        "    with open(p, 'rb') as f:\n"
        "        for b in iter(lambda: f.read(1 << 22), b''):\n"
        "            h.update(b)\n"
        "    return h.hexdigest()\n"
        "for item in manifest:\n"
        "    dst = item['dst']\n"
        "    expected = item['sha256']\n"
        "    parts = item['parts']\n"
        "    if parts:\n"
        "        os.makedirs(os.path.dirname(dst) or '/content', exist_ok=True)\n"
        "        if os.path.isfile(dst) and _sha(dst) == expected:\n"
        "            got = expected\n"
        "        else:\n"
        "            h = hashlib.sha256()\n"
        "            tmp = dst + '.joining'\n"
        "            try:\n"
        "                with open(tmp, 'wb') as out:\n"
        "                    for p in parts:\n"
        "                        with open(p, 'rb') as inp:\n"
        "                            for buf in iter(lambda: inp.read(1 << 22), b''):\n"
        "                                out.write(buf)\n"
        "                                h.update(buf)\n"
        "                got = h.hexdigest()\n"
        "                assert got == expected, f'SHA-256 mismatch for {dst}: {got} != {expected}'\n"
        "                os.replace(tmp, dst)\n"
        "            except BaseException:\n"
        "                if os.path.exists(tmp):\n"
        "                    os.remove(tmp)\n"
        "                raise\n"
        "        for p in parts:\n"
        "            if os.path.exists(p):\n"
        "                os.remove(p)\n"
        "    else:\n"
        "        assert os.path.isfile(dst), f'Missing uploaded file: {dst}'\n"
        "        got = _sha(dst)\n"
        "        assert got == expected, f'SHA-256 mismatch for {dst}: {got} != {expected}'\n"
        "    print(f'Verified {dst} ({os.path.getsize(dst):,} bytes, sha256={got[:12]}...)', flush=True)\n"
        "print(f'BATCH_VERIFIED:{len(manifest)}', flush=True)\n"
    )
    compile(reassemble_py, "<batch_reassemble>", "exec")
    sf = COLAB_DIR / f"_pbjoin_{safe_sess}_{run_uid}.py"
    sf.write_text(reassemble_py)
    try:
        colab_ops.exec_with_retry(
            session, sf, remote_timeout=300, local_timeout=330.0, retries=retries,
            sentinel=f"BATCH_VERIFIED:{len(manifest)}", restart_on_fail=True, config=config,
        )
    finally:
        sf.unlink(missing_ok=True)
    dt = time.monotonic() - t0
    log(
        f"[{session}] Batch uploaded & verified {len(deduped)} files ({total_bytes / 1e6:.1f} MB) "
        f"in {dt:.1f}s ({total_bytes / 1e6 / max(dt, 1e-6):.2f} MB/s)"
    )


def download_chunked_parallel(
    session: str,
    remote_path: str,
    local_path: Path,
    *,
    chunk_mb: int = 25,
    max_workers: int = 8,
    retries: int = 3,
    config: Path | None = None,
) -> None:
    """Parallel chunked download with isolated per-worker `--config` copies, exact SHA-256 verify, and atomic replace."""
    if config is None:
        raise ValueError("config is required for download_chunked_parallel")
    if chunk_mb <= 0:
        raise ValueError(f"chunk_mb must be positive, got {chunk_mb}")
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}")
    if retries < 1:
        raise ValueError(f"retries must be >= 1, got {retries}")

    local_path = Path(local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    limit = int(chunk_mb) * 1024 * 1024
    safe_sess = _safe_session_tag(session)
    run_uid = _next_uid()
    t0 = time.monotonic()

    def _download_one(src: str, dst: Path, cfg_p: Path) -> None:
        last_err: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                colab_ops.run_colab("download", "-s", session, src, str(dst), timeout=300.0, config=cfg_p)
                return
            except Exception as e:
                last_err = e
                dst.unlink(missing_ok=True)
                if attempt < retries:
                    time.sleep(2 * attempt)
        raise RuntimeError(f"download failed after {retries} attempts for {src}: {last_err}")

    prep_py = (
        "import hashlib, json, os\n"
        f"src = {remote_path!r}\n"
        f"limit = {limit}\n"
        "size = os.path.getsize(src)\n"
        "h = hashlib.sha256()\n"
        "parts = []\n"
        "with open(src, 'rb') as f:\n"
        "    if size <= limit:\n"
        "        for b in iter(lambda: f.read(1 << 22), b''):\n"
        "            h.update(b)\n"
        "    else:\n"
        "        idx = 0\n"
        "        while True:\n"
        "            chunk = f.read(limit)\n"
        "            if not chunk:\n"
        "                break\n"
        "            h.update(chunk)\n"
        "            p = f'{src}.dlpart{idx:03d}'\n"
        "            with open(p, 'wb') as pf:\n"
        "                pf.write(chunk)\n"
        "            parts.append(p)\n"
        "            idx += 1\n"
        "print('DL_META:' + json.dumps({'size': size, 'sha256': h.hexdigest(), 'parts': parts}), flush=True)\n"
    )
    compile(prep_py, "<dl_prep>", "exec")
    sf = COLAB_DIR / f"_pdlprep_{safe_sess}_{run_uid}.py"
    sf.write_text(prep_py)
    try:
        res = colab_ops.exec_with_retry(
            session, sf, remote_timeout=180, local_timeout=210.0, retries=retries,
            sentinel="DL_META:", restart_on_fail=True, config=config,
        )
    finally:
        sf.unlink(missing_ok=True)

    meta: dict[str, Any] | None = None
    for line in res.stdout.splitlines():
        if line.startswith("DL_META:"):
            meta = json.loads(line[len("DL_META:"):])
            break
    if meta is None:
        raise RuntimeError(f"failed to read remote metadata for {remote_path}")

    tmp_out = local_path.with_name(f".{local_path.name}.tmp.{run_uid}")
    parts: list[str] = list(meta.get("parts") or [])
    expected_sha = str(meta["sha256"])
    size = int(meta["size"])

    if not parts:
        try:
            _download_one(remote_path, tmp_out, config)
            got = sha256_file(tmp_out)
            if got != expected_sha:
                raise RuntimeError(f"SHA-256 mismatch downloading {remote_path}: {got} != {expected_sha}")
            os.replace(tmp_out, local_path)
        except BaseException:
            tmp_out.unlink(missing_ok=True)
            raise
        dt = time.monotonic() - t0
        log(f"[{session}] Downloaded {local_path.name} ({size / 1e6:.2f} MB) in {dt:.1f}s")
        return

    n_workers = max(1, min(int(max_workers), len(parts)))
    log(
        f"[{session}] Parallel download ({n_workers}x) {remote_path} ({size / 1e6:.1f} MB, {len(parts)} parts) -> {local_path.name}..."
    )
    cfg_q: queue.Queue[Path] = queue.Queue()
    worker_cfgs: list[Path] = []
    local_parts = [COLAB_DIR / f"_pdl_{safe_sess}_{run_uid}_{idx:03d}.part" for idx in range(len(parts))]
    try:
        for wi in range(n_workers):
            wc = COLAB_DIR / f"_dlcfg_{safe_sess}_{run_uid}_{wi}.json"
            shutil.copy2(config, wc)
            worker_cfgs.append(wc)
            cfg_q.put(wc)

        def _dl_part(idx: int, rpart: str, lpart: Path) -> int:
            w_cfg = cfg_q.get()
            try:
                _download_one(rpart, lpart, w_cfg)
                return idx
            finally:
                cfg_q.put(w_cfg)

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_dl_part, idx, rpart, lpart) for idx, (rpart, lpart) in enumerate(zip(parts, local_parts))]
            try:
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()
            except BaseException:
                for f in futs:
                    f.cancel()
                raise

        h = hashlib.sha256()
        with open(tmp_out, "wb") as out:
            for lpart in local_parts:
                with open(lpart, "rb") as inp:
                    for buf in iter(lambda: inp.read(1 << 22), b""):
                        out.write(buf)
                        h.update(buf)
        got = h.hexdigest()
        if got != expected_sha:
            raise RuntimeError(f"SHA-256 mismatch downloading {remote_path}: {got} != {expected_sha}")
        os.replace(tmp_out, local_path)
    except BaseException:
        tmp_out.unlink(missing_ok=True)
        raise
    finally:
        for lpart in local_parts:
            lpart.unlink(missing_ok=True)
        for wc in worker_cfgs:
            wc.unlink(missing_ok=True)
        clean_py = (
            "import os\n"
            f"for p in {parts!r}:\n"
            "    if os.path.exists(p):\n"
            "        os.remove(p)\n"
        )
        compile(clean_py, "<dl_clean>", "exec")
        cf = COLAB_DIR / f"_pdlclean_{safe_sess}_{run_uid}.py"
        try:
            cf.write_text(clean_py)
            colab_ops.run_colab(
                "exec", "-s", session, "-f", str(cf), "--timeout", "45",
                timeout=60.0, check=False, config=config,
            )
        except Exception as e:
            log(f"[{session}] warning: remote cleanup failed for {remote_path} (continuing): {e}")
        finally:
            cf.unlink(missing_ok=True)

    dt = time.monotonic() - t0
    log(
        f"[{session}] Downloaded {local_path.name} ({size / 1e6:.1f} MB) "
        f"in {dt:.1f}s ({size / 1e6 / max(dt, 1e-6):.2f} MB/s)"
    )


def _build_bg_runner_source(
    cmd_list: list[str],
    log_path: str,
    pid_path: str,
    rc_path: str,
    max_seconds: float,
) -> str:
    """Single-level Python source for `/content/_bg_<job>.py` (structurally immune to escaping bugs)."""
    src = (
        "import os, signal, subprocess, sys\n"
        f"cmd = {list(cmd_list)!r}\n"
        "cmd[0] = sys.executable\n"
        f"max_s = {float(max_seconds)!r}\n"
        f"with open({log_path!r}, 'wb') as out:\n"
        "    env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONPATH='/content/work')\n"
        "    p = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=env, start_new_session=True)\n"
        f"    with open({pid_path!r}, 'w') as pf:\n"
        "        pf.write(str(p.pid))\n"
        "    try:\n"
        "        rc = p.wait(timeout=max_s)\n"
        "    except subprocess.TimeoutExpired:\n"
        "        out.write(f'\\n[RUNNER] HARD DEADLINE EXCEEDED ({max_s}s) -> sending SIGTERM\\n'.encode())\n"
        "        out.flush()\n"
        "        try:\n"
        "            os.killpg(p.pid, signal.SIGTERM)\n"
        "        except ProcessLookupError:\n"
        "            pass\n"
        "        try:\n"
        "            p.wait(timeout=60)\n"
        "        except subprocess.TimeoutExpired:\n"
        "            out.write(b'[RUNNER] SIGTERM grace expired -> sending SIGKILL\\n')\n"
        "            out.flush()\n"
        "            try:\n"
        "                os.killpg(p.pid, signal.SIGKILL)\n"
        "            except ProcessLookupError:\n"
        "                pass\n"
        "            p.wait()\n"
        "        rc = 124\n"
        f"rc_tmp = {rc_path + '.tmp'!r}\n"
        "with open(rc_tmp, 'w') as rf:\n"
        "    rf.write(str(rc))\n"
        f"os.replace(rc_tmp, {rc_path!r})\n"
    )
    compile(src, "<bg_runner>", "exec")
    return src


def _build_bg_start_source(
    cmd_list: list[str],
    log_path: str,
    pid_path: str,
    rc_path: str,
    runner_path: str,
    max_seconds: float,
) -> str:
    """Build launcher script embedding `_build_bg_runner_source()` via `f.write({runner_src!r})`."""
    runner_src = _build_bg_runner_source(cmd_list, log_path, pid_path, rc_path, max_seconds)
    src = (
        "import os, subprocess, sys\n"
        f"for p in ({log_path!r}, {rc_path!r}, {rc_path + '.tmp'!r}, {pid_path!r}):\n"
        "    if os.path.exists(p):\n"
        "        os.remove(p)\n"
        f"with open({runner_path!r}, 'w') as f:\n"
        f"    f.write({runner_src!r})\n"
        f"subprocess.Popen([sys.executable, {runner_path!r}], start_new_session=True, "
        "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
        "print('BG_STARTED', flush=True)\n"
    )
    compile(src, "<bg_start>", "exec")
    return src


def _sync_midrun_outputs(
    session: str,
    cfg: Path,
    run_name: str,
    out_dir: Path,
    synced_state: dict[str, tuple[int, float]],
    expect_ema: bool = True,
    include_ckpt: bool = False,
) -> None:
    """Atomically sync lightweight `metrics.jsonl` mid-run, and optionally the primary checkpoint
    (`best_ema.pt` when EMA is active, else `best.pt`) on a slower throttle interval."""
    targets = ["metrics.jsonl"]
    if include_ckpt:
        targets.append("best_ema.pt" if expect_ema else "best.pt")
    rem_base = "/content/vol/out"
    stat_py = (
        "import json, os\n"
        f"base = {rem_base!r}\n"
        f"names = {targets!r}\n"
        "out = {}\n"
        "for n in names:\n"
        "    p = os.path.join(base, n)\n"
        "    if os.path.isfile(p):\n"
        "        st = os.stat(p)\n"
        "        out[n] = [int(st.st_size), round(float(st.st_mtime), 2)]\n"
        "print('SYNC_STAT:' + json.dumps(out), flush=True)\n"
    )
    sf = COLAB_DIR / f"_syncstat_{session}_{int(time.time() * 1000) % 100000}.py"
    sf.write_text(stat_py)
    try:
        res = colab_ops.exec_with_retry(
            session, sf, remote_timeout=30, local_timeout=60.0, retries=2,
            sentinel="SYNC_STAT:", restart_on_fail=False, config=cfg,
        )
    finally:
        sf.unlink(missing_ok=True)
    remote_stats: dict[str, Any] = {}
    for ln in res.stdout.splitlines():
        if ln.startswith("SYNC_STAT:"):
            remote_stats = json.loads(ln[len("SYNC_STAT:"):])
            break
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn, sig_list in remote_stats.items():
        sig = (int(sig_list[0]), float(sig_list[1]))
        if sig[0] <= 0 or synced_state.get(fn) == sig:
            continue
        tmp_local = out_dir / f".sync_{fn}.{os.getpid()}"
        try:
            colab_ops.download_chunked(session, f"{rem_base}/{fn}", tmp_local, chunk_mb=35, config=cfg)
            os.replace(tmp_local, out_dir / fn)
            synced_state[fn] = sig
            log(f"[{run_name}] mid-run synced {fn} ({sig[0] / 1e6:.2f} MB)")
        except Exception as e:
            tmp_local.unlink(missing_ok=True)
            log(f"[{run_name}] mid-run sync warning for {fn}: {e}")


def _write_offset_sidecar(path: Path, offset: int) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(f"{int(offset)}\n")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _poll_bg_to_file(
    session: str,
    cfg: Path,
    job_name: str,
    driver_log: Path,
    *,
    poll_sec: int = 45,
    max_seconds: float = 28800.0,
    max_idle_seconds: float = 1200.0,
    initial_offset: int = 0,
    offset_file: Path | None = None,
    sync_cb=None,
    sync_interval_s: float = 1200.0,
    min_sync_gap_s: float = 300.0,
    ckpt_sync_interval_s: float = 1800.0,
    budget_check_cb=None,
    budget_check_interval_s: float = 900.0,
) -> None:
    log_path = f"/content/_bg_{job_name}.log"
    rc_path = f"/content/_bg_{job_name}.rc"
    pid_path = f"/content/_bg_{job_name}.pid"
    off_path = offset_file if offset_file is not None else driver_log.with_suffix(".offset")

    driver_log.parent.mkdir(parents=True, exist_ok=True)
    if initial_offset == 0:
        driver_log.write_text("")
        _write_offset_sidecar(off_path, 0)
    t0 = time.monotonic()
    t_progress = t0
    t_last_sync = t0
    t_last_ckpt_sync = t0
    t_last_budget = t0
    offset = int(initial_offset)
    consecutive_poll_errs = 0

    while True:
        time.sleep(poll_sec)
        now = time.monotonic()
        if now - t0 > max_seconds:
            raise RuntimeError(f"[{session}/{job_name}] exceeded max_seconds={max_seconds}")
        if budget_check_cb is not None and (now - t_last_budget) >= budget_check_interval_s:
            t_last_budget = now
            budget_check_cb()

        poll_py = (
            "import json, os, subprocess\n"
            f"log_p, rc_p, pid_p = {log_path!r}, {rc_path!r}, {pid_path!r}\n"
            f"off = {offset}\n"
            "chunk, new_off = '', off\n"
            "if os.path.exists(log_p):\n"
            "    sz = os.path.getsize(log_p)\n"
            "    if sz > off:\n"
            "        with open(log_p, 'rb') as f:\n"
            "            f.seek(off)\n"
            "            raw = f.read(min(sz - off, 512 * 1024))\n"
            "        new_off = off + len(raw)\n"
            "        chunk = raw.decode('utf-8', errors='replace')\n"
            "done = os.path.exists(rc_p)\n"
            "rc = int(open(rc_p).read().strip()) if done else None\n"
            "alive = True\n"
            "if not done and os.path.exists(pid_p):\n"
            "    try:\n"
            "        os.kill(int(open(pid_p).read().strip()), 0)\n"
            "    except Exception:\n"
            "        import time as _t\n"
            "        _t.sleep(1.0)\n"
            "        done = os.path.exists(rc_p)\n"
            "        rc = int(open(rc_p).read().strip()) if done else None\n"
            "        alive = done\n"
            "gpu_stat = ''\n"
            "if not done:\n"
            "    try:\n"
            "        gpu_stat = subprocess.check_output(\n"
            "            ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader'],\n"
            "            text=True, timeout=5\n"
            "        ).strip()\n"
            "    except Exception:\n"
            "        gpu_stat = ''\n"
            "if chunk:\n"
            "    print('CHUNK_BEGIN', flush=True)\n"
            "    print(chunk, end='', flush=True)\n"
            "    print('\\nCHUNK_END', flush=True)\n"
            "print('BG_POLL:' + json.dumps({'done': done, 'rc': rc, 'alive': alive, 'offset': new_off, 'gpu': gpu_stat}), flush=True)\n"
        )
        pf = COLAB_DIR / f"_bgpoll_{session}_{job_name}.py"
        pf.write_text(poll_py)
        try:
            res = colab_ops.exec_with_retry(
                session, pf, remote_timeout=60, local_timeout=90.0, retries=3,
                sentinel="BG_POLL:", restart_on_fail=False, config=cfg,
            )
            consecutive_poll_errs = 0
        except Exception as e:
            consecutive_poll_errs += 1
            log(f"[{session}/{job_name}] poll warning ({consecutive_poll_errs}/6): {e}")
            if consecutive_poll_errs >= 6:
                raise RuntimeError(f"[{session}/{job_name}] lost contact after 6 poll failures: {e}")
            continue
        finally:
            pf.unlink(missing_ok=True)

        meta = None
        in_chunk = False
        chunk_lines: list[str] = []
        for line in res.stdout.splitlines():
            if line == "CHUNK_BEGIN":
                in_chunk = True
                continue
            if line == "CHUNK_END":
                in_chunk = False
                continue
            if line.startswith("BG_POLL:"):
                meta = json.loads(line[len("BG_POLL:"):])
                continue
            if in_chunk:
                chunk_lines.append(line)

        saw_epoch = False
        if chunk_lines:
            with open(driver_log, "a") as df:
                df.write("\n".join(chunk_lines) + "\n")
            for ln in chunk_lines:
                if "EPOCH " in ln or "STEP 0 BASELINE VAL" in ln:
                    saw_epoch = True
                log(f"[{job_name}] {ln}")

        if meta is None:
            continue
        prev_offset = offset
        if meta["offset"] > offset:
            offset = int(meta["offset"])
            _write_offset_sidecar(off_path, offset)
            t_progress = time.monotonic()
        if meta["done"]:
            if meta["rc"] != 0:
                tail = "\n".join(driver_log.read_text().splitlines()[-35:]) if driver_log.is_file() else ""
                raise RuntimeError(f"[{job_name}] exited with code {meta['rc']}\n--- tail ---\n{tail}")
            return
        if not meta["alive"]:
            raise RuntimeError(f"[{job_name}] died without writing rc")
        if meta["offset"] == prev_offset:
            idle_s = time.monotonic() - t_progress
            if idle_s > max_idle_seconds:
                raise RuntimeError(f"[{session}/{job_name}] no output for {max_idle_seconds}s")
            if meta.get("gpu") and idle_s >= 90.0:
                log(f"[{job_name}] heartbeat: alive={meta['alive']}, idle={int(idle_s)}s, gpu=({meta['gpu']})")
        if sync_cb is not None:
            now_s = time.monotonic()
            do_ckpt = (now_s - t_last_ckpt_sync) >= ckpt_sync_interval_s
            do_metrics = (
                do_ckpt
                or (saw_epoch and (now_s - t_last_sync) >= min_sync_gap_s)
                or (now_s - t_last_sync) >= sync_interval_s
            )
            if do_metrics:
                t_s0 = time.monotonic()
                try:
                    sync_cb(include_ckpt=do_ckpt)
                except Exception as e:
                    log(f"[{job_name}] mid-run sync warning: {e}")
                finally:
                    t_s1 = time.monotonic()
                    # Exclude mid-run sync download wall time from remote-job idle tracking,
                    # and measure subsequent sync intervals from sync completion!
                    t_progress += t_s1 - t_s0
                    t_last_sync = t_s1
                    if do_ckpt:
                        t_last_ckpt_sync = t_s1


def _run_bg_to_file(
    session: str,
    cfg: Path,
    job_name: str,
    cmd_list: list[str],
    driver_log: Path,
    **poll_kwargs,
) -> None:
    log_path = f"/content/_bg_{job_name}.log"
    rc_path = f"/content/_bg_{job_name}.rc"
    pid_path = f"/content/_bg_{job_name}.pid"
    runner_path = f"/content/_bg_{job_name}.py"
    max_s = float(poll_kwargs.get("max_seconds", 28800.0))

    start_py = _build_bg_start_source(cmd_list, log_path, pid_path, rc_path, runner_path, max_s)
    sf = COLAB_DIR / f"_bgstart_{session}_{job_name}.py"
    sf.write_text(start_py)
    try:
        colab_ops.exec_with_retry(
            session, sf, remote_timeout=180, local_timeout=210.0, retries=3,
            sentinel="BG_STARTED", restart_on_fail=False, config=cfg,
        )
    finally:
        sf.unlink(missing_ok=True)
    _poll_bg_to_file(session, cfg, job_name, driver_log, initial_offset=0, **poll_kwargs)


def _probe_remote_vm(session: str, cfg: Path, code_tar: Path) -> tuple[str, int]:
    colab_ops.upload_chunked(session, code_tar, "/content/code.tar.gz", chunk_mb=25, config=cfg)
    colab_ops.ensure_remote_env(session, cfg)
    prep_py = (
        "import json, os, subprocess, torch\n"
        "for d in ('/content/vol/simulated','/content/vol/out','/content/vol/dev_infer','/content/vol/dev_out'):\n"
        "    os.makedirs(d, exist_ok=True)\n"
        "raw = subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader,nounits'], text=True).strip().splitlines()[0]\n"
        "gname, vram = [x.strip() for x in raw.split(',')]\n"
        "print('VM_META:' + json.dumps({'gpu': gname, 'vram_mib': int(float(vram)), 'torch': torch.__version__}), flush=True)\n"
    )
    sf = COLAB_DIR / f"_prep_{session}.py"
    sf.write_text(prep_py)
    try:
        res = colab_ops.exec_with_retry(
            session, sf, remote_timeout=60, local_timeout=90.0, retries=3, sentinel="VM_META:", config=cfg,
        )
    finally:
        sf.unlink(missing_ok=True)
    for ln in res.stdout.splitlines():
        if ln.startswith("VM_META:"):
            d = json.loads(ln[len("VM_META:"):])
            log(f"[{session}] VM ready: {d['gpu']} ({d['vram_mib']} MiB VRAM), torch {d['torch']}")
            return str(d["gpu"]), int(d["vram_mib"])
    raise RuntimeError(f"[{session}] failed to parse VM_META")


def build_train_cmd(args: argparse.Namespace, resolved_hp: dict[str, float | int]) -> list[str]:
    cmd = [
        "python3", "-I", "/content/work/pipeline/results/flare_v2/scripts/train_flare_v2.py",
        "--run-name", args.run_name,
        "--ranker-init", "/content/vol/ranker_init.pt",
        "--glacier-init", "/content/vol/glacier_init.pt",
        "--library", "/content/vol/combined.parquet",
        "--pool-a", "/content/vol/pool_A.parquet",
        "--library-keys", "/content/vol/library_keys.parquet",
        "--banned-keys", "/content/vol/banned_keys_flare_v2.txt",
        "--sim-exclude-keys", "/content/vol/sim_exclude_keys.txt",
        "--simulated-manifest", "/content/vol/simulated/factory_manifest.json",
        "--simulated-molecules", "/content/vol/simulated/simulated_molecules.parquet",
        "--library-adduct-weights", args.library_adduct_weights,
        "--simulated-adduct-weights", args.simulated_adduct_weights,
        "--exact-formula-negatives", "/content/vol/exact_formula_negatives_clean.parquet",
        "--train-molecule-formulas", "/content/vol/train_molecule_formulas.parquet",
        "--val-exact-formula-panel", "/content/vol/val_exact_formula_panel.parquet",
        "--out-dir", "/content/vol/out",
        "--epochs", str(args.epochs),
        "--batch-size", str(int(resolved_hp["batch_size"])),
        "--d-int", str(args.d_int),
        "--simulated-cap", str(args.simulated_cap),
        "--condition-dropout", str(args.condition_dropout),
        "--energy-dropout", str(args.energy_dropout),
        "--hard-negatives", "1",
        "--k-negatives", str(args.k_negatives),
        "--max-neg-per-batch", str(int(resolved_hp["max_neg_per_batch"])),
        "--curriculum-final-share", str(args.curriculum_final_share),
        "--curriculum-lr-restart", str(args.curriculum_lr_restart),
        "--curriculum-warmup-steps", str(args.curriculum_warmup_steps),
        "--lr-dreams", str(resolved_hp["lr_dreams"]),
        "--lr-fourier-ext", str(resolved_hp["lr_fourier_ext"]),
        "--lr-graphormer", str(resolved_hp["lr_graphormer"]),
        "--lr-heads", str(resolved_hp["lr_heads"]),
        "--weight-decay", str(args.weight_decay),
        "--ema-decay", str(args.ema_decay),
        "--aux-maxsim-weight", str(args.aux_maxsim_weight),
        "--warmup-epochs", str(args.warmup_epochs),
        "--head-warmup-steps", str(args.head_warmup_steps),
        "--backbone-warmup-steps", str(args.backbone_warmup_steps),
        "--val-eval-rest-cap", str(args.val_eval_rest_cap),
        "--val-eval-syn-cap", str(args.val_eval_syn_cap),
        "--workers", str(args.workers),
        "--worker-cache-size", str(args.worker_cache_size),
        "--prefetch-depth", str(args.prefetch_depth),
        "--compile-dreams", str(args.compile_dreams),
        "--compile-graphormer", str(args.compile_graphormer),
        "--max-wall-seconds", str(args.max_wall_seconds),
        "--device", "cuda",
        "--seed", str(args.seed),
        "--log-every", "50",
    ]
    return cmd


def _pull_outputs(
    session: str,
    cfg: Path,
    run_name: str,
    out_dir: Path,
    dev_out_dir: Path,
    expect_ema: bool = True,
    pull_dev: bool = True,
) -> bool:
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_out_dir.mkdir(parents=True, exist_ok=True)
    files = [
        ("/content/vol/out/best.pt", out_dir / "best.pt"),
        ("/content/vol/out/last.pt", out_dir / "last.pt"),
        (f"/content/vol/out/{run_name}.json", out_dir / f"{run_name}.json"),
        ("/content/vol/out/train.log", out_dir / "train.log"),
        ("/content/vol/out/metrics.jsonl", out_dir / "metrics.jsonl"),
    ]
    if expect_ema:
        files.extend([
            ("/content/vol/out/best_ema.pt", out_dir / "best_ema.pt"),
            ("/content/vol/out/ema.pt", out_dir / "ema.pt"),
        ])
    if pull_dev:
        for fn in (
            "dev_unseen_flare_v2_best_ema.parquet",
            "dev_unseen_flare_v2_best.parquet",
            "dev_unseen_flare_v2_last.parquet",
            "dev_unseen_flare_v2_ema.parquet",
            "gpu_parity_sample.parquet",
            "timing_benchmark.json",
        ):
            files.append((f"/content/vol/dev_out/{fn}", dev_out_dir / fn))

    for remote, local in files:
        try:
            colab_ops.download_chunked(session, remote, local, chunk_mb=35, config=cfg)
            log(f"[{run_name}] downloaded {local.name} ({local.stat().st_size / 1e6:.2f} MB)")
        except Exception as e:
            log(f"[{run_name}] warning downloading {remote}: {e}")

    for fn in ("best_ema.pt", "ema.pt", "best.pt", "last.pt"):
        p = out_dir / fn
        if p.is_file():
            (out_dir / f"{Path(fn).stem}.sha256").write_text(sha256_file(p) + "\n")

    ok = (out_dir / "last.pt").is_file() and (out_dir / "best.pt").is_file() and (out_dir / f"{run_name}.json").is_file()
    if expect_ema:
        ok = ok and (out_dir / "best_ema.pt").is_file() and (out_dir / "ema.pt").is_file()
    return ok


def verify_downloaded_checkpoint(ckpt_path: Path) -> dict[str, Any]:
    """Verify strict `FlareMaxSimModel.load(weights_only=True, strict=True)` locally (0 CU!)."""
    import torch
    from pipeline.flare.model import FlareMaxSimModel

    m, rec = FlareMaxSimModel.load(ckpt_path, device="cpu")
    assert rec["checkpoint_kind"] == "flare_maxsim_v1"
    return {
        "path": str(ckpt_path),
        "sha256": sha256_file(ckpt_path),
        "strict_load_ok": True,
        "params": int(sum(p.numel() for p in m.parameters())),
        "scalars": m.scorer.scalar_values(),
        "intensity_transform": rec.get("intensity_transform", "linear"),
    }


def _required_static_inputs(args: argparse.Namespace) -> list[tuple[str, Path]]:
    return [
        ("ranker_init", Path(args.ranker_init)),
        ("glacier_init", Path(args.glacier_init)),
        ("combined.parquet (raw -> slim ~540 MB)", DEFAULT_COMBINED),
        ("banned_keys_flare_v2.txt", DEFAULT_BANNED),
        ("sim_exclude_keys.txt", DEFAULT_SIM_EXCLUDE),
        ("exact_formula_negatives_clean.parquet", DEFAULT_EXACT_NEG_CLEAN),
        ("val_exact_formula_panel.parquet", DEFAULT_VAL_PANEL),
        ("prep_manifest.json", DEFAULT_PREP_MANIFEST),
        ("pool_A.parquet", DEFAULT_POOL_A),
        ("library_keys.parquet", DEFAULT_LIB_KEYS),
        ("train_molecule_formulas.parquet", DEFAULT_TMF),
        ("factory_manifest.json", DEFAULT_SIM_MANIFEST),
        ("simulated_molecules.parquet", DEFAULT_SIM_MOLS),
        ("simulated_s3_arm3_pos_mh.parquet", DEFAULT_POS_MH),
        ("simulated_s2_neg_mh.parquet", DEFAULT_NEG_MH),
        ("simulated_s2_neg_formate.parquet", DEFAULT_NEG_FORMATE),
    ]


def cmd_plan(args: argparse.Namespace) -> None:
    """STRICT 0-CU local dry run (NEVER calls `colab` CLI): verifies prep artifacts, warm-starts, and commands."""
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    code_tar = build_code_tarball(COLAB_DIR / "_plan_flare_v2_code.tar.gz")
    log(f"Code tarball built & verified: {code_tar.stat().st_size / 1e3:.1f} KB")
    code_tar.unlink(missing_ok=True)

    missing_required = []
    glacier_pending = False
    tot_upload_mb = 540.0 + 19.0  # slim float32 combined + dev infer bundle
    for label, p in _required_static_inputs(args):
        if p.is_file():
            sz_mb = p.stat().st_size / 1e6
            if p != DEFAULT_COMBINED and p != DEFAULT_PREP_MANIFEST:
                tot_upload_mb += sz_mb
            log(f"  OK      {label:44s}: {sz_mb:8.1f} MB ({p})")
        else:
            if label == "glacier_init" and p == DEFAULT_GLACIER_INIT:
                glacier_pending = True
                log(
                    f"  PENDING {label:44s}: {p} "
                    f"(Wave A GLACIER v2 not yet installed; explicit fallback available: --glacier-init {FALLBACK_GLACIER_V1})"
                )
                tot_upload_mb += 68.0
            else:
                missing_required.append(str(p))
                log(f"  MISSING {label:44s}: {p}")

    if missing_required:
        raise SystemExit(f"Missing required inputs ({len(missing_required)}); run prepare_data.py first.")

    man = json.loads(DEFAULT_PREP_MANIFEST.read_text())
    log(f"Prep manifest zero_leakage_audit: {man['zero_leakage_audit']}")
    log(f"Total VM upload volume (6x parallel): ~{tot_upload_mb / 1e3:.2f} GB")

    for g_name in ("H100", "G4", "A100", "L4"):
        hrs, cu = estimate_run_cu(g_name, args.epochs)
        vram = 81920 if g_name != "L4" else 22528
        hp = resolve_batch_and_lrs(args.batch_size, vram, args, force_batch=args.force_batch_size)
        log(f"Estimate [{g_name:4s}] {args.epochs} ep: ~{hrs:.2f} h, ~{cu:.2f} CU | hp={hp}")

    hp_hi = resolve_batch_and_lrs(args.batch_size, 81920, args, force_batch=args.force_batch_size)
    cmd = build_train_cmd(args, hp_hi)
    log("Preview train cmd (>=36GB): " + " ".join(cmd[:14]) + f" ... ({len(cmd)} args)")
    if glacier_pending:
        log("NOTE: plan succeeded with PENDING s3_arm3_v2.pt (Wave A); pass --glacier-init explicitly if launching before Wave A install.")


def build_bench_slice(out_dir: Path, n_real: int = 8000, n_sim: int = 8000, n_val: int = 3000) -> dict[str, Path]:
    """Build compact (~80 MB) zero-leakage slice preserving exact `val_keys` for GPU throughput benchmark."""
    out_dir.mkdir(parents=True, exist_ok=True)
    banned = {l.strip() for l in DEFAULT_BANNED.read_text().splitlines() if l.strip()}
    banned14 = {k[:14] for k in banned}
    from pipeline.flare.data import key_hash

    all_k = pq.read_table(DEFAULT_COMBINED, columns=["molecule_key"]).column("molecule_key").to_pylist()
    kept = sorted((k for k in set(all_k) if k not in banned and k[:14] not in banned14), key=key_hash)
    full_va = kept[:n_val]
    full_tr = kept[n_val:]
    keep_real = set(full_va) | set(full_tr[:n_real])

    cols = [
        "molecule_key", "normalized_smiles", "exact_mass", "adduct", "instrument_class",
        "collision_energy_ev", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities",
    ]
    pf = pq.ParquetFile(DEFAULT_COMBINED)
    read_cols = [c for c in cols if c in pf.schema_arrow.names] + (["ingest_lib"] if "ingest_lib" in pf.schema_arrow.names else [])
    parts = []
    f32_list = pa.list_(pa.float32())
    for g in range(pf.metadata.num_row_groups):
        rg = pf.read_row_group(g, columns=read_cols)
        m = np.fromiter((k in keep_real for k in rg.column("molecule_key").to_pylist()), bool, rg.num_rows)
        if m.any():
            sub = rg.filter(pa.array(m))
            sub = sub.set_column(sub.schema.get_field_index("ms2_mzs"), "ms2_mzs", pc.cast(sub.column("ms2_mzs"), f32_list))
            sub = sub.set_column(sub.schema.get_field_index("ms2_normalized_intensities"), "ms2_normalized_intensities", pc.cast(sub.column("ms2_normalized_intensities"), f32_list))
            parts.append(sub)
    real_p = out_dir / "bench_combined.parquet"
    pq.write_table(pa.concat_tables(parts), real_p, compression="zstd")

    sm_tbl = pq.read_table(DEFAULT_SIM_MOLS).slice(0, n_sim)
    sim_mol_p = out_dir / "bench_sim_mols.parquet"
    pq.write_table(sm_tbl, sim_mol_p, compression="zstd")
    keep_sim = set(sm_tbl.column("molecule_key").to_pylist())
    manifest_ds = {}
    for ds_key, src in (("pos_mh", DEFAULT_POS_MH), ("neg_mh", DEFAULT_NEG_MH), ("neg_formate", DEFAULT_NEG_FORMATE)):
        f = pq.ParquetFile(src)
        sparts = []
        for b in f.iter_batches(batch_size=200_000):
            t = pa.Table.from_batches([b])
            m = np.fromiter((k in keep_sim for k in t.column("molecule_key").to_pylist()), bool, t.num_rows)
            if m.any():
                sparts.append(t.filter(pa.array(m)))
            if sum(x.num_rows for x in sparts) >= n_sim * 4:
                break
        dst = out_dir / f"bench_{ds_key}.parquet"
        pq.write_table(pa.concat_tables(sparts), dst, compression="zstd")
        manifest_ds[ds_key] = {"path": f"/content/vol/simulated/bench_{ds_key}.parquet"}
    man_p = out_dir / "bench_manifest.json"
    man_p.write_text(json.dumps({"molecules_table": {"path": "/content/vol/simulated/bench_sim_mols.parquet"}, "datasets": manifest_ds}, indent=2) + "\n")

    tmf = pq.read_table(DEFAULT_TMF)
    all_bk = keep_real | keep_sim
    tmf_sub = tmf.filter(pa.array(np.fromiter((k in all_bk for k in tmf.column("molecule_key").to_pylist()), bool, tmf.num_rows)))
    tmf_p = out_dir / "bench_tmf.parquet"
    pq.write_table(tmf_sub, tmf_p, compression="zstd")
    used_fks = set(tmf_sub.column("formula_key").to_numpy(zero_copy_only=False).tolist())
    exneg = pq.read_table(DEFAULT_EXACT_NEG_CLEAN)
    exneg_p = out_dir / "bench_exneg.parquet"
    pq.write_table(
        exneg.filter(pa.array(np.fromiter((int(f) in used_fks for f in exneg.column("formula_key").to_numpy(zero_copy_only=False)), bool, exneg.num_rows))),
        exneg_p, compression="zstd",
    )
    return {
        "combined": real_p, "sim_mols": sim_mol_p,
        "pos_mh": out_dir / "bench_pos_mh.parquet", "neg_mh": out_dir / "bench_neg_mh.parquet",
        "neg_formate": out_dir / "bench_neg_formate.parquet", "manifest": man_p,
        "tmf": tmf_p, "exneg": exneg_p,
    }


def _build_dev_infer_cmd(workers: int, expect_ema: bool = True) -> list[str]:
    """Build GPU dev-unseen inference command placing `best_ema` FIRST (and matching `--parity-tag`)."""
    cmd = [
        "python3", "-I", "/content/work/pipeline/results/flare_v2/scripts/infer_flare_v2.py",
        "--candidates", "/content/vol/dev_infer/dev_unseen_candidates.parquet",
        "--spectra", "/content/vol/dev_infer/dev_unseen_spectra.parquet",
        "--out-dir", "/content/vol/dev_out",
        "--device", "cuda",
        "--workers", str(int(workers)),
        "--parity-molecules", "100",
        "--parity-tag", ("best_ema" if expect_ema else "best"),
    ]
    if expect_ema:
        cmd.extend([
            "--ckpt", "best_ema=/content/vol/out/best_ema.pt",
            "--ckpt", "best=/content/vol/out/best.pt",
            "--ckpt", "last=/content/vol/out/last.pt",
            "--ckpt", "ema=/content/vol/out/ema.pt",
        ])
    else:
        cmd.extend([
            "--ckpt", "best=/content/vol/out/best.pt",
            "--ckpt", "last=/content/vol/out/last.pt",
        ])
    return cmd


def _remote_file_exists(session: str, cfg: Path, remote_path: str) -> bool:
    check_py = f"import os; print('REM_EXISTS:' + ('1' if os.path.isfile({remote_path!r}) else '0'), flush=True)\n"
    sf = COLAB_DIR / f"_chk_{session}_{int(time.time() * 1000) % 100000}.py"
    sf.write_text(check_py)
    try:
        res = colab_ops.exec_with_retry(
            session, sf, remote_timeout=30, local_timeout=60.0, retries=2,
            sentinel="REM_EXISTS:", restart_on_fail=False, config=cfg,
        )
    finally:
        sf.unlink(missing_ok=True)
    for ln in res.stdout.splitlines():
        if ln.startswith("REM_EXISTS:"):
            return ln.strip().endswith("1")
    return False


def _probe_remote_train_progress(session: str, cfg: Path, run_name: str) -> dict[str, Any]:
    """Read completed epoch count, saved `config`, and `resume_state.pt` presence on the remote VM."""
    rec_path = f"/content/vol/out/{run_name}.json"
    res_path = "/content/vol/out/resume_state.pt"
    probe_py = (
        "import json, os\n"
        f"rec_p, res_p = {rec_path!r}, {res_path!r}\n"
        "out = {'completed_epochs': 0, 'has_resume': os.path.isfile(res_p), 'config': {}}\n"
        "if os.path.isfile(rec_p):\n"
        "    d = json.load(open(rec_p))\n"
        "    out['completed_epochs'] = len(d.get('epochs', []))\n"
        "    out['config'] = d.get('config', {})\n"
        "print('REM_PROG:' + json.dumps(out), flush=True)\n"
    )
    sf = COLAB_DIR / f"_prog_{session}_{int(time.time() * 1000) % 100000}.py"
    sf.write_text(probe_py)
    try:
        res = colab_ops.exec_with_retry(
            session, sf, remote_timeout=30, local_timeout=60.0, retries=2,
            sentinel="REM_PROG:", restart_on_fail=False, config=cfg,
        )
    finally:
        sf.unlink(missing_ok=True)
    for ln in res.stdout.splitlines():
        if ln.startswith("REM_PROG:"):
            return json.loads(ln[len("REM_PROG:"):])
    return {"completed_epochs": 0, "has_resume": False, "config": {}}


def _build_resume_train_cmd(saved_cfg: dict[str, Any], target_epochs: int) -> list[str]:
    """Reconstruct exact `train_flare_v2.py` CLI command from saved `config` with `--resume` & `--max-wall-seconds 0`."""
    cmd = [
        "python3", "-I", "/content/work/pipeline/results/flare_v2/scripts/train_flare_v2.py",
        "--run-name", str(saved_cfg["run_name"]),
        "--ranker-init", str(saved_cfg.get("ranker_init", "/content/vol/ranker_init.pt")),
        "--glacier-init", str(saved_cfg.get("glacier_init", "/content/vol/glacier_init.pt")),
        "--glacier-source", str(saved_cfg.get("glacier_source", "inten_root_module")),
        "--library", str(saved_cfg["library"]),
        "--banned-keys", str(saved_cfg["banned_keys"]),
        "--out-dir", str(saved_cfg.get("out_dir", "/content/vol/out")),
        "--epochs", str(int(target_epochs)),
        "--batch-size", str(int(saved_cfg["batch_size"])),
        "--d-int", str(int(saved_cfg.get("d_int", 128))),
        "--simulated-cap", str(saved_cfg.get("simulated_cap", 0.6666667)),
        "--library-adduct-weights", str(saved_cfg.get("library_adduct_weights", "balanced_target")),
        "--simulated-adduct-weights", str(saved_cfg.get("simulated_adduct_weights", "pos_mh:50,neg_mh:35,neg_formate:15")),
        "--condition-dropout", str(saved_cfg.get("condition_dropout", 0.0)),
        "--energy-dropout", str(saved_cfg.get("energy_dropout", 0.50)),
        "--hard-negatives", "1" if saved_cfg.get("hard_negatives", True) else "0",
        "--k-negatives", str(int(saved_cfg.get("k_negatives", 3))),
        "--max-neg-per-batch", str(int(saved_cfg.get("max_neg_per_batch", 512))),
        "--curriculum-final-share", str(saved_cfg.get("curriculum_final_share", 0.35)),
        "--curriculum-lr-restart", str(saved_cfg.get("curriculum_lr_restart", 0.35)),
        "--curriculum-warmup-steps", str(int(saved_cfg.get("curriculum_warmup_steps", 150))),
        "--lr-dreams", str(saved_cfg["lr_dreams"]),
        "--lr-fourier-ext", str(saved_cfg["lr_fourier_ext"]),
        "--lr-graphormer", str(saved_cfg["lr_graphormer"]),
        "--lr-heads", str(saved_cfg["lr_heads"]),
        "--weight-decay", str(saved_cfg.get("weight_decay", 0.01)),
        "--ema-decay", str(saved_cfg.get("ema_decay", 0.999)),
        "--aux-maxsim-weight", str(saved_cfg.get("aux_maxsim_weight", 0.20)),
        "--warmup-epochs", str(int(saved_cfg.get("warmup_epochs", 0))),
        "--head-warmup-steps", str(int(saved_cfg.get("head_warmup_steps", 250))),
        "--backbone-warmup-steps", str(int(saved_cfg.get("backbone_warmup_steps", 300))),
        "--n-val-molecules", str(int(saved_cfg.get("n_val_molecules", 3000))),
        "--val-eval-rest-cap", str(int(saved_cfg.get("val_eval_rest_cap", 1000))),
        "--val-eval-syn-cap", str(int(saved_cfg.get("val_eval_syn_cap", 200))),
        "--val-max-spectra-per-mol", str(int(saved_cfg.get("val_max_spectra_per_mol", 12))),
        "--val-adduct-weights", str(saved_cfg.get("val_adduct_weights", "formate_equal")),
        "--workers", str(int(saved_cfg.get("workers", 8))),
        "--worker-cache-size", str(int(saved_cfg.get("worker_cache_size", 80000))),
        "--prefetch-depth", str(int(saved_cfg.get("prefetch_depth", 8))),
        "--compile-dreams", "1" if saved_cfg.get("compile_dreams", True) else "0",
        "--compile-graphormer", "1" if saved_cfg.get("compile_graphormer", False) else "0",
        "--seed", str(int(saved_cfg.get("seed", 0))),
        "--device", str(saved_cfg.get("device", "cuda")),
        "--log-every", str(int(saved_cfg.get("log_every", 50))),
        "--resume", "/content/vol/out/resume_state.pt",
        "--max-wall-seconds", "0",
    ]
    for cfg_k, flag in (
        ("pool_a", "--pool-a"),
        ("library_keys", "--library-keys"),
        ("sim_exclude_keys", "--sim-exclude-keys"),
        ("simulated_manifest", "--simulated-manifest"),
        ("simulated_molecules", "--simulated-molecules"),
        ("exact_formula_negatives", "--exact-formula-negatives"),
        ("train_molecule_formulas", "--train-molecule-formulas"),
        ("val_exact_formula_panel", "--val-exact-formula-panel"),
    ):
        val = saved_cfg.get(cfg_k)
        if val:
            cmd.extend([flag, str(val)])
    for cfg_k, flag in (
        ("n_train_molecules", "--n-train-molecules"),
        ("n_simulated_molecules", "--n-simulated-molecules"),
        ("max_steps_per_epoch", "--max-steps-per-epoch"),
    ):
        val = saved_cfg.get(cfg_k)
        if val is not None:
            cmd.extend([flag, str(int(val))])
    return cmd


def cmd_bench(args: argparse.Namespace) -> None:
    """Fast ~3-5 min live GPU throughput & VRAM benchmark (`B=256` vs `B=512`, normal + curriculum)."""
    est_cu = check_cu_budget(args, kind="bench")
    log(f"Pre-flight CU check PASS: bench worst-case est ~{est_cu:.2f} CU <= budget {args.max_cu_budget:.2f} CU")
    for label, p in (("ranker_init", Path(args.ranker_init)), ("glacier_init", Path(args.glacier_init))):
        if not p.is_file():
            raise FileNotFoundError(f"missing {label}: {p}")
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    ts = int(time.time()) % 100000
    session = args.session or f"fv2-bench-{ts}"
    cfg = sess_cfg(session)
    out_dir = FV2_BUILD / "bench_gpu"
    out_dir.mkdir(parents=True, exist_ok=True)
    slice_dir = COLAB_DIR / f"_tmp_bench_{ts}"
    code_tar = build_code_tarball(COLAB_DIR / f"fv2_code_{ts}.tar.gz")

    allocated_gpu: str | None = None
    pulled_json = False
    t_vm0 = None
    cu_before = cu_after = None
    try:
        bf = build_bench_slice(slice_dir)
        u0 = colab_ops.run_colab("usage", timeout=60.0, config=cfg)
        cu_before = parse_cu_balance(u0.stdout)
        colab_ops.run_colab("sessions", timeout=60.0, config=cfg)
        if cu_before is not None and cu_before < args.min_cu_reserve:
            raise RuntimeError(f"Colab CU balance {cu_before:.2f} < min_cu_reserve {args.min_cu_reserve:.2f}")

        allocated_gpu = colab_ops.allocate_session(
            session, args.gpu, high_mem=args.high_mem, fallback_gpu=args.fallback_gpu, retries=2, config=cfg,
        )
        t_vm0 = time.monotonic()
        gpu_name, vram_mib = _probe_remote_vm(session, cfg, code_tar)
        bench_batches, bench_max_neg = resolve_bench_params(args.bench_batches, args.max_neg_per_batch, vram_mib)
        log(f"[{session}] bench VRAM clamp for {gpu_name} ({vram_mib} MiB): batches={bench_batches}, max_neg={bench_max_neg}")

        for src, dst in (
            (Path(args.ranker_init), "/content/vol/ranker_init.pt"),
            (Path(args.glacier_init), "/content/vol/glacier_init.pt"),
            (DEFAULT_BANNED, "/content/vol/banned_keys_flare_v2.txt"),
            (DEFAULT_SIM_EXCLUDE, "/content/vol/sim_exclude_keys.txt"),
            (DEFAULT_POOL_A, "/content/vol/pool_A.parquet"),
            (DEFAULT_LIB_KEYS, "/content/vol/library_keys.parquet"),
            (DEFAULT_VAL_PANEL, "/content/vol/val_exact_formula_panel.parquet"),
            (bf["combined"], "/content/vol/combined.parquet"),
            (bf["sim_mols"], "/content/vol/simulated/bench_sim_mols.parquet"),
            (bf["pos_mh"], "/content/vol/simulated/bench_pos_mh.parquet"),
            (bf["neg_mh"], "/content/vol/simulated/bench_neg_mh.parquet"),
            (bf["neg_formate"], "/content/vol/simulated/bench_neg_formate.parquet"),
            (bf["manifest"], "/content/vol/simulated/bench_manifest.json"),
            (bf["tmf"], "/content/vol/train_molecule_formulas.parquet"),
            (bf["exneg"], "/content/vol/exact_formula_negatives_clean.parquet"),
        ):
            upload_chunked_parallel(session, src, dst, max_workers=args.upload_workers, config=cfg)

        cmd = [
            "python3", "-I", "/content/work/pipeline/results/flare_v2/scripts/train_flare_v2.py",
            "--benchmark",
            "--bench-batches", ",".join(str(b) for b in bench_batches),
            "--bench-steps", str(args.bench_steps),
            "--max-neg-per-batch", str(bench_max_neg),
            "--ranker-init", "/content/vol/ranker_init.pt",
            "--glacier-init", "/content/vol/glacier_init.pt",
            "--library", "/content/vol/combined.parquet",
            "--pool-a", "/content/vol/pool_A.parquet",
            "--library-keys", "/content/vol/library_keys.parquet",
            "--banned-keys", "/content/vol/banned_keys_flare_v2.txt",
            "--sim-exclude-keys", "/content/vol/sim_exclude_keys.txt",
            "--simulated-manifest", "/content/vol/simulated/bench_manifest.json",
            "--simulated-molecules", "/content/vol/simulated/bench_sim_mols.parquet",
            "--exact-formula-negatives", "/content/vol/exact_formula_negatives_clean.parquet",
            "--train-molecule-formulas", "/content/vol/train_molecule_formulas.parquet",
            "--val-exact-formula-panel", "/content/vol/val_exact_formula_panel.parquet",
            "--out-dir", "/content/vol/out",
            "--workers", str(args.workers),
            "--compile-dreams", str(args.compile_dreams),
            "--device", "cuda",
        ]
        _run_bg_to_file(session, cfg, "fv2_bench", cmd, out_dir / "driver.log", poll_sec=20, max_seconds=1500.0)
        colab_ops.download_chunked(session, "/content/vol/out/bench_results.json", out_dir / "bench_results.json", config=cfg)
        pulled_json = True
        log("Benchmark results:\n" + (out_dir / "bench_results.json").read_text())
    finally:
        if allocated_gpu is not None:
            try:
                if not pulled_json:
                    colab_ops.download_chunked(session, "/content/vol/out/bench_results.json", out_dir / "bench_results.json", config=cfg)
            except BaseException as e:
                log(f"[{session}] bench rescue skipped: {type(e).__name__}: {e}")
            finally:
                colab_ops.run_colab("stop", "-s", session, timeout=120.0, check=False, config=cfg)
                dt_vm = round(time.monotonic() - t_vm0, 1) if t_vm0 else 0.0
                log(f"Stopped {session} cleanly after {dt_vm:.1f}s")
            u1 = colab_ops.run_colab("usage", timeout=60.0, check=False, config=cfg)
            cu_after = parse_cu_balance(u1.stdout)
            colab_ops.run_colab("sessions", timeout=60.0, check=False, config=cfg)
            if cu_before is not None and cu_after is not None:
                spent = round(cu_before - cu_after, 3)
                append_cu_ledger({"kind": "bench", "session": session, "gpu": allocated_gpu, "cu_before": cu_before, "cu_after": cu_after, "cu_spent": spent})
                log(f"Benchmark exact CU: before={cu_before:.2f}, after={cu_after:.2f}, spent={spent:.3f} CU")
        shutil.rmtree(slice_dir, ignore_errors=True)
        code_tar.unlink(missing_ok=True)


def run_train_session(args: argparse.Namespace) -> dict[str, Any]:
    """Full FLARE v2 training + immediate dev folds 0-4 unseen top-100 inference on 1 high-tier Colab GPU."""
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    est_cu = check_cu_budget(args, kind="train")
    log(
        f"Pre-flight CU check PASS: worst-case est ~{est_cu:.2f} CU across "
        f"pool=[{args.gpu}{',' + args.fallback_gpu if args.fallback_gpu else ''}] <= --max-cu-budget {args.max_cu_budget:.2f} CU"
    )

    for label, p in _required_static_inputs(args):
        if not p.is_file():
            raise FileNotFoundError(f"missing required input ({label}): {p}")

    ts = int(time.time()) % 100000
    session = args.session or f"fv2-{args.run_name[:12]}-{ts}"
    cfg = sess_cfg(session)
    out_dir = FV2_BUILD / "checkpoints" / args.run_name
    dev_out_dir = FV2_BUILD / "dev_scores" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_out_dir.mkdir(parents=True, exist_ok=True)

    code_tar = build_code_tarball(COLAB_DIR / f"fv2_code_{ts}.tar.gz")
    slim_tmp = COLAB_DIR / f"_tmp_combined_slim_{ts}.parquet"
    dev_cand_p, dev_spec_p = resolve_dev_infer_bundle()

    allocated_gpu: str | None = None
    done_ok = False
    t_vm0: float | None = None
    cu_before = cu_after = None
    gpu_name = ""
    vram_mib = 0
    synced_state: dict[str, tuple[int, float]] = {}
    budget_state: dict[str, Any] = {"t_checked": 0.0}

    def check_live_cu() -> None:
        if t_vm0 is None or allocated_gpu is None:
            return
        now_b = time.monotonic()
        rate = APPROX_CU_PER_HR.get(allocated_gpu.upper(), 11.8)
        own_spent = max(0.0, (now_b - t_vm0) / 3600.0) * rate
        if (now_b - budget_state["t_checked"]) >= 300.0:
            u_now = colab_ops.run_colab("usage", timeout=60.0, check=False, config=cfg)
            cu_now = parse_cu_balance(u_now.stdout)
            if cu_now is not None:
                budget_state["t_checked"] = now_b
                acct_delta = (cu_before - cu_now) if cu_before is not None else 0.0
                log(
                    f"[CU monitor] own_est={own_spent:.2f} / {args.max_cu_budget:.2f} CU "
                    f"(shared_acct_delta={acct_delta:.2f}, balance={cu_now:.2f})"
                )
        if own_spent >= float(args.max_cu_budget):
            raise RuntimeError(
                f"Live own CU budget exceeded: est {own_spent:.2f} >= --max-cu-budget {args.max_cu_budget:.2f}"
            )

    try:
        # Prepare temporary local slim library BEFORE allocating any GPU (0 CU!)
        build_slim_library(slim_tmp, DEFAULT_BANNED)

        log("=== Colab usage & sessions BEFORE training ===")
        u0 = colab_ops.run_colab("usage", timeout=60.0, config=cfg)
        cu_before = parse_cu_balance(u0.stdout)
        colab_ops.run_colab("sessions", timeout=60.0, config=cfg)
        if cu_before is not None and cu_before < args.min_cu_reserve:
            raise RuntimeError(f"Colab CU balance {cu_before:.2f} < min_cu_reserve {args.min_cu_reserve:.2f}")

        allocated_gpu = colab_ops.allocate_session(
            session, args.gpu, high_mem=args.high_mem, fallback_gpu=args.fallback_gpu, retries=2, config=cfg,
        )
        t_vm0 = time.monotonic()
        log(f"[{args.run_name}] allocated {allocated_gpu} on session {session} (cfg={cfg})")
        gpu_name, vram_mib = _probe_remote_vm(session, cfg, code_tar)

        resolved_hp = resolve_batch_and_lrs(args.batch_size, vram_mib, args, force_batch=args.force_batch_size)
        train_cmd = build_train_cmd(args, resolved_hp)
        log(f"[{args.run_name}] resolved hyperparameters for {gpu_name} ({vram_mib} MiB): {resolved_hp}")

        # Upload temporary slim library first and delete locally immediately!
        upload_chunked_parallel(session, slim_tmp, "/content/vol/combined.parquet", max_workers=args.upload_workers, config=cfg)
        slim_tmp.unlink(missing_ok=True)
        log("Deleted temporary local _tmp_combined_slim parquet immediately after upload.")

        static_ups = [
            (Path(args.ranker_init), "/content/vol/ranker_init.pt"),
            (Path(args.glacier_init), "/content/vol/glacier_init.pt"),
            (DEFAULT_BANNED, "/content/vol/banned_keys_flare_v2.txt"),
            (DEFAULT_SIM_EXCLUDE, "/content/vol/sim_exclude_keys.txt"),
            (DEFAULT_VAL_PANEL, "/content/vol/val_exact_formula_panel.parquet"),
            (DEFAULT_EXACT_NEG_CLEAN, "/content/vol/exact_formula_negatives_clean.parquet"),
            (DEFAULT_TMF, "/content/vol/train_molecule_formulas.parquet"),
            (DEFAULT_POOL_A, "/content/vol/pool_A.parquet"),
            (DEFAULT_LIB_KEYS, "/content/vol/library_keys.parquet"),
            (DEFAULT_SIM_MANIFEST, "/content/vol/simulated/factory_manifest.json"),
            (DEFAULT_SIM_MOLS, "/content/vol/simulated/simulated_molecules.parquet"),
            (DEFAULT_POS_MH, "/content/vol/simulated/simulated_s3_arm3_pos_mh.parquet"),
            (DEFAULT_NEG_MH, "/content/vol/simulated/simulated_s2_neg_mh.parquet"),
            (DEFAULT_NEG_FORMATE, "/content/vol/simulated/simulated_s2_neg_formate.parquet"),
            (dev_cand_p, "/content/vol/dev_infer/dev_unseen_candidates.parquet"),
            (dev_spec_p, "/content/vol/dev_infer/dev_unseen_spectra.parquet"),
        ]
        for src_p, rem_p in static_ups:
            upload_chunked_parallel(session, src_p, rem_p, max_workers=args.upload_workers, config=cfg)

        expect_ema = bool(args.ema_decay > 0.0)
        log(f"[{args.run_name}] all inputs uploaded in {time.monotonic() - t_vm0:.1f}s -> launching FLARE v2 training...")
        _run_bg_to_file(
            session, cfg, args.run_name, train_cmd, out_dir / "driver_train.log",
            poll_sec=45, max_seconds=float(args.max_seconds), max_idle_seconds=1200.0,
            sync_cb=lambda include_ckpt=False: _sync_midrun_outputs(
                session, cfg, args.run_name, out_dir, synced_state,
                expect_ema=expect_ema, include_ckpt=include_ckpt,
            ),
            sync_interval_s=1200.0, min_sync_gap_s=300.0, ckpt_sync_interval_s=1800.0,
            budget_check_cb=check_live_cu, budget_check_interval_s=900.0,
        )

        # Run dev folds 0-4 unseen top-100 inference right on the SAME VM before stopping (~2 min!)
        if not args.skip_dev_infer:
            infer_cmd = _build_dev_infer_cmd(args.workers, expect_ema=expect_ema)
            log(f"[{args.run_name}] launching GPU dev folds 0-4 unseen inference...")
            _run_bg_to_file(
                session, cfg, f"{args.run_name}_devinfer", infer_cmd, dev_out_dir / "driver_infer.log",
                poll_sec=20, max_seconds=1800.0, max_idle_seconds=600.0,
                budget_check_cb=check_live_cu, budget_check_interval_s=600.0,
            )

        done_ok = _pull_outputs(
            session, cfg, args.run_name, out_dir, dev_out_dir,
            expect_ema=expect_ema, pull_dev=not args.skip_dev_infer,
        )
        if not done_ok:
            raise RuntimeError(f"[{args.run_name}] finished but required checkpoints/record missing after download")
    finally:
        slim_tmp.unlink(missing_ok=True)
        code_tar.unlink(missing_ok=True)
        # Strictly gate rescue download, colab stop, and CU ledger on `allocated_gpu is not None`!
        if allocated_gpu is not None:
            try:
                if not done_ok:
                    log(f"[{args.run_name}] emergency rescue download before stopping {session}...")
                    _pull_outputs(
                        session, cfg, args.run_name, out_dir, dev_out_dir,
                        expect_ema=bool(args.ema_decay > 0.0), pull_dev=False,
                    )
            except BaseException as e:
                log(f"[{args.run_name}] emergency rescue failed (continuing to colab stop): {type(e).__name__}: {e}")
            finally:
                colab_ops.run_colab("stop", "-s", session, timeout=120.0, check=False, config=cfg)
                vm_s = round(time.monotonic() - t_vm0, 1) if t_vm0 else 0.0
                log(f"[{args.run_name}] stopped {session} cleanly after {vm_s:.1f}s")
            log("=== Colab usage & sessions AFTER stopping ===")
            u1 = colab_ops.run_colab("usage", timeout=60.0, check=False, config=cfg)
            cu_after = parse_cu_balance(u1.stdout)
            colab_ops.run_colab("sessions", timeout=60.0, check=False, config=cfg)
            if cu_before is not None and cu_after is not None:
                cu_spent = round(cu_before - cu_after, 3)
                append_cu_ledger({
                    "kind": "train", "session": session, "run_name": args.run_name,
                    "gpu": allocated_gpu, "cu_before": cu_before, "cu_after": cu_after, "cu_spent": cu_spent,
                })
                log(f"Exact Colab CU: before={cu_before:.2f}, after={cu_after:.2f}, spent={cu_spent:.3f} CU (cap={args.max_cu_budget:.1f})")

    # Run strict local CPU checkpoint verification at 0 CU AFTER VM is already stopped!
    verifications = {}
    for fn in ("best_ema.pt", "ema.pt", "best.pt", "last.pt"):
        p = out_dir / fn
        if p.is_file():
            verifications[fn] = verify_downloaded_checkpoint(p)
    (out_dir / "verification.json").write_text(json.dumps(verifications, indent=2) + "\n")

    rec = json.loads((out_dir / f"{args.run_name}.json").read_text())
    summary = {
        "run_name": args.run_name,
        "session": session,
        "gpu_requested": allocated_gpu,
        "gpu_name": gpu_name,
        "vram_mib": vram_mib,
        "hyperparams": resolved_hp,
        "ok": True,
        "best": rec.get("best"),
        "best_ema": rec.get("best_ema"),
        "epochs": len(rec.get("epochs", [])),
        "elapsed_s": rec.get("elapsed_s"),
        "verification": verifications,
    }
    (FV2_BUILD / f"{args.run_name}_train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def cmd_attach(args: argparse.Namespace) -> dict[str, Any]:
    """Attach cleanly to an already-running remote `_bg_<run_name>` session, run warm-GPU dev
    inference if needed, download all outputs, unconditionally stop, and verify checkpoints at 0 CU."""
    session = args.session
    run_name = args.run_name
    cfg = sess_cfg(session)
    if not cfg.is_file():
        raise FileNotFoundError(f"missing session config: {cfg}")
    out_dir = FV2_BUILD / "checkpoints" / run_name
    dev_out_dir = FV2_BUILD / "dev_scores" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_out_dir.mkdir(parents=True, exist_ok=True)
    driver_log = out_dir / "driver_train.log"
    off_file = driver_log.with_suffix(".offset")
    if off_file.is_file():
        init_off = int(off_file.read_text().strip() or "0")
    else:
        init_off = driver_log.stat().st_size if driver_log.is_file() else 0
    expect_ema = bool(args.ema_decay > 0.0)
    skip_dev = bool(getattr(args, "skip_dev_infer", False))
    workers = int(getattr(args, "workers", 8))
    finish_epochs = int(getattr(args, "finish_epochs", 0) or 0)
    synced_state: dict[str, tuple[int, float]] = {}
    done_ok = False
    try:
        _poll_bg_to_file(
            session, cfg, run_name, driver_log,
            poll_sec=45, max_seconds=float(args.max_seconds), max_idle_seconds=1200.0,
            initial_offset=init_off, offset_file=off_file,
            sync_cb=lambda include_ckpt=False: _sync_midrun_outputs(
                session, cfg, run_name, out_dir, synced_state,
                expect_ema=expect_ema, include_ckpt=include_ckpt,
            ),
            sync_interval_s=1200.0, min_sync_gap_s=300.0, ckpt_sync_interval_s=1800.0,
        )
        if finish_epochs > 0:
            prog = _probe_remote_train_progress(session, cfg, run_name)
            done_ep = int(prog.get("completed_epochs", 0))
            has_res = bool(prog.get("has_resume", False))
            saved_cfg = prog.get("config") or {}
            if done_ep < finish_epochs:
                if not has_res or not saved_cfg:
                    raise RuntimeError(
                        f"[{run_name}] attach --finish-epochs {finish_epochs}: completed {done_ep} epochs "
                        f"but resume_state.pt (exists={has_res}) or saved config missing on VM"
                    )
                resume_cmd = _build_resume_train_cmd(saved_cfg, target_epochs=finish_epochs)
                log(
                    f"[{run_name}] attach: resuming on warm VM from epoch {done_ep} -> {finish_epochs} "
                    "(--resume /content/vol/out/resume_state.pt --max-wall-seconds 0)..."
                )
                _run_bg_to_file(
                    session, cfg, f"{run_name}_resume", resume_cmd, out_dir / "driver_resume.log",
                    poll_sec=45, max_seconds=float(args.max_seconds), max_idle_seconds=1200.0,
                    sync_cb=lambda include_ckpt=False: _sync_midrun_outputs(
                        session, cfg, run_name, out_dir, synced_state,
                        expect_ema=expect_ema, include_ckpt=include_ckpt,
                    ),
                    sync_interval_s=1200.0, min_sync_gap_s=300.0, ckpt_sync_interval_s=1800.0,
                )
            else:
                log(f"[{run_name}] attach: already completed {done_ep}/{finish_epochs} epochs; skipping resume")
        if not skip_dev:
            if not _remote_file_exists(session, cfg, "/content/vol/dev_out/timing_benchmark.json"):
                infer_cmd = _build_dev_infer_cmd(workers, expect_ema=expect_ema)
                log(f"[{run_name}] attach: launching GPU dev folds 0-4 unseen inference on warm VM...")
                _run_bg_to_file(
                    session, cfg, f"{run_name}_devinfer", infer_cmd, dev_out_dir / "driver_infer.log",
                    poll_sec=20, max_seconds=1800.0, max_idle_seconds=600.0,
                )
            else:
                log(f"[{run_name}] attach: /content/vol/dev_out/timing_benchmark.json already exists on VM; skipping re-infer")
        done_ok = _pull_outputs(
            session, cfg, run_name, out_dir, dev_out_dir,
            expect_ema=expect_ema, pull_dev=not skip_dev,
        )
        if not done_ok:
            raise RuntimeError(f"[{run_name}] attach finished but required checkpoints/record missing after download")
    finally:
        try:
            if not done_ok:
                _pull_outputs(session, cfg, run_name, out_dir, dev_out_dir, expect_ema=expect_ema, pull_dev=False)
        except BaseException as e:
            log(f"[{run_name}] rescue failed (continuing to colab stop): {type(e).__name__}: {e}")
        finally:
            colab_ops.run_colab("stop", "-s", session, timeout=120.0, check=False, config=cfg)
            u1 = colab_ops.run_colab("usage", timeout=60.0, check=False, config=cfg)
            colab_ops.run_colab("sessions", timeout=60.0, check=False, config=cfg)
            append_cu_ledger({"kind": "attach_done", "session": session, "run_name": run_name, "cu_after": parse_cu_balance(u1.stdout)})

    verifications = {}
    for fn in ("best_ema.pt", "ema.pt", "best.pt", "last.pt"):
        p = out_dir / fn
        if p.is_file():
            verifications[fn] = verify_downloaded_checkpoint(p)
    (out_dir / "verification.json").write_text(json.dumps(verifications, indent=2) + "\n")
    return {"session": session, "run_name": run_name, "ok": True, "verification": verifications}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--gpu", default="H100", help="primary Colab GPU (H100, G4, A100, L4)")
        p.add_argument("--fallback-gpu", default="G4,A100,L4", help="ordered fallback GPUs (empty string for strict lock)")
        p.add_argument("--high-mem", action="store_true", default=False)
        p.add_argument("--session", default="", help="explicit unique Colab session name")
        p.add_argument("--run-name", default="flare_v2_main")
        p.add_argument("--ranker-init", default=str(DEFAULT_RANKER_INIT))
        p.add_argument("--glacier-init", default=str(DEFAULT_GLACIER_INIT))
        p.add_argument("--epochs", type=int, default=36)
        p.add_argument("--batch-size", type=int, default=0, help="0 = auto (512 on >=36GB, 256 on L4)")
        p.add_argument("--force-batch-size", action="store_true", default=False)
        p.add_argument("--d-int", type=int, default=128)
        p.add_argument("--simulated-cap", type=float, default=0.6666667)
        p.add_argument("--library-adduct-weights", default="balanced_target")
        p.add_argument("--simulated-adduct-weights", default="pos_mh:50,neg_mh:35,neg_formate:15")
        p.add_argument("--condition-dropout", type=float, default=0.0)
        p.add_argument("--energy-dropout", type=float, default=0.50)
        p.add_argument("--k-negatives", type=int, default=3)
        p.add_argument("--max-neg-per-batch", type=int, default=0, help="0 = auto (512 @ B=512, 256 @ B=256)")
        p.add_argument("--curriculum-final-share", type=float, default=0.35)
        p.add_argument("--curriculum-lr-restart", type=float, default=0.35)
        p.add_argument("--curriculum-warmup-steps", type=int, default=150)
        p.add_argument("--lr-dreams", type=float, default=None)
        p.add_argument("--lr-fourier-ext", type=float, default=None)
        p.add_argument("--lr-graphormer", type=float, default=None)
        p.add_argument("--lr-heads", type=float, default=None)
        p.add_argument("--weight-decay", type=float, default=0.01)
        p.add_argument("--ema-decay", type=float, default=0.999)
        p.add_argument("--aux-maxsim-weight", type=float, default=0.20)
        p.add_argument("--warmup-epochs", type=int, default=0)
        p.add_argument("--head-warmup-steps", type=int, default=250)
        p.add_argument("--backbone-warmup-steps", type=int, default=300)
        p.add_argument("--val-eval-rest-cap", type=int, default=1000)
        p.add_argument("--val-eval-syn-cap", type=int, default=200)
        p.add_argument("--workers", type=int, default=8)
        p.add_argument("--worker-cache-size", type=int, default=80000)
        p.add_argument("--prefetch-depth", type=int, default=8)
        p.add_argument("--compile-dreams", type=int, default=1)
        p.add_argument("--compile-graphormer", type=int, default=0)
        p.add_argument("--upload-workers", type=int, default=6)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--max-wall-seconds", type=float, default=25200.0)
        p.add_argument("--max-seconds", type=float, default=28800.0)
        p.add_argument("--max-cu-budget", type=float, default=40.0)
        p.add_argument("--min-cu-reserve", type=float, default=40.0)
        p.add_argument("--skip-dev-infer", action="store_true", default=False)

    pp = sub.add_parser("plan")
    _add_common(pp)

    pb = sub.add_parser("bench")
    _add_common(pb)
    pb.add_argument("--bench-batches", default="256,512")
    pb.add_argument("--bench-steps", type=int, default=50)

    pt = sub.add_parser("train")
    _add_common(pt)

    pa_cmd = sub.add_parser("attach")
    pa_cmd.add_argument("--session", required=True)
    pa_cmd.add_argument("--run-name", required=True)
    pa_cmd.add_argument("--ema-decay", type=float, default=0.999)
    pa_cmd.add_argument("--max-seconds", type=float, default=28800.0)
    pa_cmd.add_argument("--workers", type=int, default=8)
    pa_cmd.add_argument("--finish-epochs", type=int, default=0, help="if >0 and completed < target, resume on warm VM with --max-wall-seconds 0 before dev infer")
    pa_cmd.add_argument("--skip-dev-infer", action="store_true", default=False)

    args = ap.parse_args()
    if args.cmd == "plan":
        cmd_plan(args)
    elif args.cmd == "bench":
        cmd_bench(args)
    elif args.cmd == "train":
        run_train_session(args)
    elif args.cmd == "attach":
        cmd_attach(args)


if __name__ == "__main__":
    main()
