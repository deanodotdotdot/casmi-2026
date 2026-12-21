"""High-power Google Colab orchestrator for Wave C1 (`Ranker-v2 v2`).

Targets high-power Colab GPUs (`H100` / `G4` Blackwell 96 GB / `A100`, fallback `L4` only if
unavailable) with full operational safety & efficiency:
  - GPU priority: `--gpu H100 --fallback-gpu G4,A100,L4` (configurable).
  - VRAM-aware auto batch-size & LR scaling (`--batch-size 0` = auto):
      * >= 36 GB VRAM (`H100` 80 GB / `G4` 96 GB / `A100` 40–80 GB): `B = 512` (~1.2–2.0 h for 30 ep!)
        with sqrt(2)-scaled AdamW LRs (`lr_pretrained=1.414e-5, lr_fourier_ext=1.414e-4, lr_new=1.414e-3`).
      * < 36 GB VRAM (`L4` 22 GB fallback): `B = 256` with baseline LRs (`1e-5 / 1e-4 / 1e-3`) so it
        never OOMs on L4.
  - 6-way parallel chunked uploads (`upload_chunked_parallel`) with per-worker config copies and
    remote SHA-256 verification (~4-5x faster uploads).
  - Isolated per-session `--config build/ranker_v2_v2/colab/sessions_<name>.json` and explicit `-s <name>`.
  - Checks `colab usage` and `colab sessions` BEFORE allocating AND AFTER stopping; appends every
    VM run to `build/ranker_v2_v2/colab/cu_ledger.jsonl` and enforces `--max-cu-budget`.
  - Detached remote execution (`_run_bg_to_file`) with hard wall-clock & idle timeouts + GPU heartbeats.
  - Unconditional `colab stop -s <name>` inside `finally:` with emergency checkpoint rescue beforehand.
  - Post-download SHA-256 verification AND local `PairModel.load(..., strict=True)` + `FlareSpectrumEncoder`
    `69/69` warm-start compatibility check on downloaded checkpoints.
  - Deletes temporary local files (`_tmp_ssl_model_*.ckpt`, `_tmp_combined_slim_*.parquet`) IMMEDIATELY
    after upload so worktree `build/` stays strictly < 2.5 GB.

Subcommands:
  plan   0-CU local dry run verifying all prebuilt zero-leakage artifacts, sizes, SHA-256s, and exact commands.
  bench  ~3-minute live GPU throughput/VRAM benchmark (`B=256` vs `B=512`, normal + `K=16` exact curriculum).
  train  Full 30-epoch training for Arm A (`--arms A`, default ~14-18 CU) or parallel 2-arm (`--arms A,B`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"))

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

import colab_ops  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

MAIN = INPUTS.parent
RV22_BUILD = OUT / "ranker_v2_v2"
PREP_DIR = RV22_BUILD / "prep"
COLAB_DIR = RV22_BUILD / "colab"
CU_LEDGER = COLAB_DIR / "cu_ledger.jsonl"
colab_ops.C.COLAB_DIR = COLAB_DIR

DREAMS_URL = "https://zenodo.org/records/10997887/files/ssl_model.ckpt?download=1"
DREAMS_SHA256 = "4b73da583a4b4e4abef4bb3ab496dc12f716ed484ea0e4066ad45d6952856fef"

# Read-only external assets (NEVER modified!)
SIM_FACTORY_DIR = Path("/home/dean/mass-spec-exp-sim-factory/build/sim_factory")
R2B_NEG_DIR = Path("/home/dean/mass-spec-exp-ranker-2b/build/ranker_2b/negatives")
TRACK2_FP_DIR = Path("/home/dean/mass-spec-exp-timstof-downstream/build/timstof_downstream/track2/fingerprints")

DEFAULT_COMBINED = INPUTS / "clean" / "combined.parquet"
DEFAULT_POOL_A = INPUTS / "ranker" / "pool_A.parquet"
DEFAULT_LIB_KEYS = INPUTS / "ranker" / "library_keys.parquet"
DEFAULT_FP_POOL = INPUTS / "ranker" / "fingerprints" / "pool_A.parquet"
DEFAULT_FP_LIB = TRACK2_FP_DIR / "library.parquet"
DEFAULT_FP_SIM = TRACK2_FP_DIR / "simulated.parquet"
DEFAULT_TMF = R2B_NEG_DIR / "train_molecule_formulas.parquet"
DEFAULT_SIM_MANIFEST = SIM_FACTORY_DIR / "factory_manifest.json"
DEFAULT_SIM_MOLS = SIM_FACTORY_DIR / "simulated_molecules.parquet"
DEFAULT_POS_MH = SIM_FACTORY_DIR / "simulated_s3_arm3_pos_mh.parquet"
DEFAULT_NEG_MH = SIM_FACTORY_DIR / "simulated_s2_neg_mh.parquet"
DEFAULT_NEG_FORMATE = SIM_FACTORY_DIR / "simulated_s2_neg_formate.parquet"

# Prebuilt Phase-1 zero-leakage worktree prep assets
DEFAULT_BANNED = PREP_DIR / "banned_keys_ranker_v2_v2.txt"
DEFAULT_EXACT_NEG_CLEAN = PREP_DIR / "exact_formula_negatives_clean.parquet"
DEFAULT_VAL_PANEL = PREP_DIR / "val_exact_formula_panel.parquet"
DEFAULT_PREP_MANIFEST = PREP_DIR / "prep_manifest.json"

# Approximate Colab CU/hr rates & 30-epoch runtimes for pre-flight budget enforcement (exact spend from `colab usage`!)
APPROX_CU_PER_HR = {"H100": 11.8, "G4": 9.5, "A100": 6.8, "L4": 2.33, "T4": 1.18}
EST_HOURS_30EP = {"H100": 1.35, "G4": 1.55, "A100": 1.95, "L4": 5.0, "T4": 7.5}
_LOG_LOCK = threading.Lock()


def estimate_arm_cu(gpu: str, epochs: int) -> float:
    """Conservative pre-flight CU estimate for one training arm (includes ~0.12 h upload/validation cushion)."""
    g = str(gpu).upper()
    rate = APPROX_CU_PER_HR.get(g, 11.8)
    hrs = EST_HOURS_30EP.get(g, 2.0) * (max(int(epochs), 1) / 30.0) + 0.12
    return round(rate * hrs, 2)


def check_cu_budget(arms: list[str], args: argparse.Namespace, kind: str = "train") -> float:
    """Actively enforce `--max-cu-budget` BEFORE allocating any Colab VM."""
    budget = float(args.max_cu_budget)
    if budget <= 0.0:
        raise RuntimeError(f"--max-cu-budget must be positive, got {budget}")
    if kind == "bench":
        est_cu = round(0.15 * APPROX_CU_PER_HR.get(str(args.gpu).upper(), 11.8), 2)
    else:
        est_cu = round(len(arms) * estimate_arm_cu(args.gpu, args.epochs), 2)
    if est_cu > budget:
        raise RuntimeError(
            f"Refusing to allocate VM(s): estimated {kind} spend ({est_cu:.2f} CU for {len(arms)} "
            f"arm(s) on {args.gpu}, epochs={getattr(args, 'epochs', 0)}) exceeds --max-cu-budget={budget:.2f} CU"
        )
    return est_cu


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


def append_cu_ledger(entry: dict) -> None:
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    with _LOG_LOCK:
        with open(CU_LEDGER, "a") as f:
            f.write(json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), **entry}) + "\n")


def resolve_batch_and_lrs(
    requested_batch: int,
    gpu_vram_mib: int,
    args: argparse.Namespace,
    force_batch: bool = False,
) -> dict[str, float | int]:
    """Select VRAM-safe batch size and AdamW learning rates for allocated GPU."""
    high_vram = gpu_vram_mib >= 36_000  # A100 (40/80 GB), H100 (80 GB), G4 Blackwell (96 GB)
    if requested_batch <= 0:
        bs = 512 if high_vram else 256
    else:
        if requested_batch >= 512 and not high_vram and not force_batch:
            raise RuntimeError(
                f"Refusing batch_size={requested_batch} on {gpu_vram_mib} MiB GPU (< 36 GiB); "
                "use --batch-size 0 (auto) or --batch-size 256 or pass --force-batch-size"
            )
        bs = int(requested_batch)

    # sqrt(2) AdamW scaling for B=512 vs B=256 when user left LR overrides at None
    scale = (bs / 256.0) ** 0.5
    lr_pre = float(args.lr_pretrained) if args.lr_pretrained is not None else float(f"{1e-5 * scale:.6g}")
    lr_fx = float(args.lr_fourier_ext) if args.lr_fourier_ext is not None else float(f"{1e-4 * scale:.6g}")
    lr_new = float(args.lr_new) if args.lr_new is not None else float(f"{1e-3 * scale:.6g}")
    return {
        "batch_size": bs,
        "lr_pretrained": lr_pre,
        "lr_fourier_ext": lr_fx,
        "lr_new": lr_new,
    }


def build_code_tarball(out_path: Path) -> Path:
    """Package `ranker/` (upgraded Ranker-v2 trainer), `clean/`, and `bench_remote.py`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tar.gz.tmp")
    ranker_src = ROOT / "pipeline" / "results" / "ranker_v2" / "ranker"
    bench_src = ROOT / "pipeline" / "results" / "ranker_v2_v2" / "scripts" / "bench_remote.py"
    if not (ranker_src / "train.py").is_file():
        raise FileNotFoundError(f"missing ranker trainer: {ranker_src}")
    with tarfile.open(tmp, "w:gz") as tf:
        for src_root, arc_prefix in ((ranker_src, "ranker"), (ROOT / "clean", "clean")):
            for p in sorted(src_root.rglob("*")):
                if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo", ".tmp") or p.is_dir():
                    continue
                tf.add(p, arcname=f"{arc_prefix}/{p.relative_to(src_root)}")
        if bench_src.is_file():
            tf.add(bench_src, arcname="bench_remote.py")
    os.replace(tmp, out_path)
    return out_path


def build_slim_library(dst: Path, banned_path: Path) -> Path:
    """Write temporary slim float32 banned-filtered combined.parquet (~540 MB vs 1,396 MB)."""
    cols = [
        "molecule_key", "normalized_smiles", "adduct", "instrument_class",
        "collision_energy_ev", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities",
    ]
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 100_000_000:
        log(f"Reusing existing temporary slim library: {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
        return dst
    banned = {l.strip() for l in banned_path.read_text().splitlines() if l.strip()}
    banned14 = {k[:14] for k in banned}
    tmp = dst.with_suffix(".parquet.tmp")
    log(f"Building temporary slim float32 banned-filtered library from {DEFAULT_COMBINED}...")
    pf = pq.ParquetFile(DEFAULT_COMBINED)
    has_ik14 = "inchikey14" in pf.schema_arrow.names
    has_ing = "ingest_lib" in pf.schema_arrow.names
    out_cols = cols + (["ingest_lib"] if has_ing else [])
    read_cols = out_cols + (["inchikey14"] if has_ik14 else [])
    writer = None
    f32_list = pa.list_(pa.float32())
    rows_kept = 0
    rows_dropped = 0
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
            m = np.fromiter(
                (k not in banned and k[:14] not in banned14 for k in ks_g),
                bool,
                tbl.num_rows,
            )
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
    log(
        f"Temporary slim library ready: {dst} ({dst.stat().st_size / 1e6:.1f} MB; "
        f"{rows_kept:,} clean rows kept, {rows_dropped:,} banned rows excluded)"
    )
    return dst


def prepare_local_dreams(dst: Path) -> Path:
    """Download SHA-256 verified DreaMS ssl_model.ckpt locally BEFORE allocating any VM (0 CU!)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and sha256_file(dst) == DREAMS_SHA256:
        log(f"Verified existing local {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)")
        return dst
    tmp = dst.with_suffix(".ckpt.tmp")
    log(f"Downloading verified DreaMS ssl_model.ckpt from Zenodo locally (0 CU spent) -> {dst}...")
    t0 = time.time()
    try:
        subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", str(tmp), DREAMS_URL], check=True)
        got = sha256_file(tmp)
        if got != DREAMS_SHA256:
            raise RuntimeError(f"ssl_model.ckpt SHA-256 mismatch: {got} != {DREAMS_SHA256}")
        os.replace(tmp, dst)
        log(f"Verified local {dst.name} in {time.time() - t0:.1f} s ({dst.stat().st_size / 1e6:.1f} MB)")
        return dst
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def upload_chunked_parallel(
    session: str,
    local_path: Path,
    remote_path: str,
    chunk_mb: int = 35,
    max_workers: int = 6,
    retries: int = 3,
    config: Path | None = None,
) -> None:
    """Upload large files ~4-5x faster via 6-way parallel chunk uploads + remote SHA-256 reassembly."""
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
    worker_cfgs = []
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

    reassemble_py = f"""
import hashlib, os
parts = {remote_parts!r}
dst = {remote_path!r}
expected = {expected_sha!r}
os.makedirs(os.path.dirname(dst) or '/content', exist_ok=True)
h = hashlib.sha256()
tmp = dst + '.joining'
with open(tmp, 'wb') as out:
    for p in parts:
        with open(p, 'rb') as inp:
            for buf in iter(lambda: inp.read(1 << 22), b''):
                out.write(buf)
                h.update(buf)
got = h.hexdigest()
assert got == expected, f'SHA-256 mismatch for {{dst}}: {{got}} != {{expected}}'
os.replace(tmp, dst)
for p in parts:
    if os.path.exists(p):
        os.remove(p)
print(f'Verified {{dst}} ({{os.path.getsize(dst):,}} bytes, sha256={{got[:12]}}...)', flush=True)
"""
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


def build_train_cmd(
    arm: str,
    args: argparse.Namespace,
    resolved_hp: dict[str, float | int],
) -> tuple[str, list[str]]:
    """Build the remote `ranker/train.py` command for Arm A (winner) or Arm B (learned-T / 35% curr ablation)."""
    if arm == "A":
        run_name = args.arm_a_name
        learn_t = bool(args.learn_temperature)
        curr_share = float(args.curriculum_final_share)
        seed = int(args.seed)
    elif arm == "B":
        run_name = args.arm_b_name
        learn_t = True
        curr_share = float(args.arm_b_curriculum_share)
        seed = int(args.seed) + 1
    else:
        raise ValueError(f"unknown arm {arm!r}")

    set_items = [
        f"patience={args.patience}",
        f"seed={seed}",
        "strict_exclude_14=true",
        f"library_adduct_weights={args.library_adduct_weights}",
        "track_extended_adducts=true",
        f"simulated_cap={args.simulated_cap}",
        "simulated=/content/vol/simulated/factory_manifest.json",
        "simulated_molecules=/content/vol/simulated/simulated_molecules.parquet",
        f"simulated_adduct_weights={args.simulated_adduct_weights}",
        "intensity_transform=linear",
        f"curriculum_final_share={curr_share}",
        f"k_negatives={args.k_negatives}",
        f"curriculum_lr_restart={args.curriculum_lr_restart}",
        f"curriculum_warmup_steps={args.curriculum_warmup_steps}",
        f"negative_library_share={args.negative_library_share}",
        f"exact_pubchem_share={args.exact_pubchem_share}",
        f"lr_pretrained={resolved_hp['lr_pretrained']}",
        f"lr_new={resolved_hp['lr_new']}",
        f"lr_fourier_ext={resolved_hp['lr_fourier_ext']}",
        f"weight_decay={args.weight_decay}",
        f"temperature={args.temperature}",
        f"learn_temperature={'true' if learn_t else 'false'}",
        f"condition_dropout={args.condition_dropout}",
        f"energy_dropout={args.energy_dropout}",
        f"lr_warmup_epochs={args.lr_warmup_epochs}",
        f"unfreeze_warmup_epochs={args.unfreeze_warmup_epochs}",
        "val_mode=deterministic_pooled",
        "val_exact_formula_panel=/content/vol/val_exact_formula_panel.parquet",
        f"selection_source={args.selection_source}",
        f"ema_decay={args.ema_decay}",
        f"validate_ema={'true' if args.ema_decay > 0.0 else 'false'}",
        f"save_curriculum_epochs={'true' if args.save_curriculum_epochs else 'false'}",
        f"keep_last_k={args.keep_last_k}",
        "exact_formula_negatives=/content/vol/exact_formula_negatives_clean.parquet",
        "train_molecule_formulas=/content/vol/train_molecule_formulas.parquet",
        "fast_path=true",
        "dreams_checkpoint=/content/vol/ssl_model.ckpt",
        "library=/content/vol/combined.parquet",
        "pool=/content/vol/pool_A.parquet",
        "pool_cache_dir=/content/vol",
        "exclude_keys=/content/vol/banned_keys_ranker_v2_v2.txt",
        "fingerprints_dir=/content/vol/fingerprints",
        "checkpoints_dir=/content/vol/checkpoints",
        "results_dir=/content/vol/results",
        f"processes={args.processes}",
    ]
    cmd = [
        "python3", "-I", "/content/work/ranker/train.py",
        "--preset", "E2",
        "--run-name", run_name,
        "--epochs", str(args.epochs),
        "--batch-size", str(int(resolved_hp["batch_size"])),
        "--device", "cuda",
        "--set",
        *set_items,
    ]
    return run_name, cmd


def verify_downloaded_checkpoint(ckpt_path: Path) -> dict:
    """Verify strict PairModel.load + FlareSpectrumEncoder 69/69 tensor warm-start parity locally (0 CU!)."""
    import torch
    from pipeline.flare.model import FlareSpectrumEncoder, DreamsBackbone as FlareDreamsBackbone
    from pipeline.isomer_rank.model import PairModel as InfPairModel

    m, rec = InfPairModel.load(ckpt_path, device="cpu")
    x = torch.zeros((2, 4096), dtype=torch.float32)
    x[0, 10] = 1.0
    x[1, 20] = 1.0
    with torch.no_grad():
        emb = m.encode_structures(x)
    assert emb.shape == (2, 1024) and torch.isfinite(emb).all()

    f_bb = FlareDreamsBackbone(rec["backbone_args"])
    f_enc = FlareSpectrumEncoder(
        f_bb, d_int=128,
        fourier_periods=tuple(rec.get("fourier_periods") or ()),
        condition_mode=rec.get("condition_mode", "additive"),
        use_instrument_token=bool(rec.get("use_instrument_token", False)),
    )
    info = f_enc.init_from_ranker_checkpoint(ckpt_path)
    if info["loaded_tensors"] != 69:
        raise RuntimeError(f"Expected 69/69 FLARE spectrum_encoder tensors, got {info['loaded_tensors']}")
    return {
        "path": str(ckpt_path),
        "sha256": sha256_file(ckpt_path),
        "strict_pairmodel_ok": True,
        "flare_warmstart_tensors": info["loaded_tensors"],
        "intensity_transform": rec.get("intensity_transform", "linear"),
    }


def _pull_outputs(
    session: str,
    cfg: Path,
    run_name: str,
    out_dir: Path,
    expect_ema: bool = True,
    extra_ckpts: bool = False,
) -> bool:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = [
        (f"/content/vol/checkpoints/{run_name}/best.pt", out_dir / "best.pt"),
        (f"/content/vol/checkpoints/{run_name}/last.pt", out_dir / "last.pt"),
        (f"/content/vol/results/{run_name}.json", out_dir / f"{run_name}.json"),
        (f"/content/vol/checkpoints/{run_name}/train.log", out_dir / "train.log"),
        (f"/content/vol/checkpoints/{run_name}/metrics.jsonl", out_dir / "metrics.jsonl"),
    ]
    if expect_ema:
        files.extend([
            (f"/content/vol/checkpoints/{run_name}/ema.pt", out_dir / "ema.pt"),
            (f"/content/vol/checkpoints/{run_name}/best_ema.pt", out_dir / "best_ema.pt"),
        ])
    for remote, local in files:
        try:
            colab_ops.download_chunked(session, remote, local, chunk_mb=35, config=cfg)
            log(f"[{run_name}] downloaded {local.name} ({local.stat().st_size / 1e6:.2f} MB)")
        except Exception as e:
            log(f"[{run_name}] warning downloading {remote}: {e}")
    if extra_ckpts and (out_dir / f"{run_name}.json").is_file():
        try:
            rec = json.loads((out_dir / f"{run_name}.json").read_text())
            for remote_ep in (rec.get("checkpoints") or {}).get("epochs") or []:
                local_ep = out_dir / Path(remote_ep).name
                try:
                    colab_ops.download_chunked(session, remote_ep, local_ep, chunk_mb=35, config=cfg)
                except Exception as e:
                    log(f"[{run_name}] warning downloading {remote_ep}: {e}")
        except Exception as e:
            log(f"[{run_name}] warning reading extra epoch list: {e}")

    for fn in ("best.pt", "last.pt", "ema.pt", "best_ema.pt"):
        p = out_dir / fn
        if p.is_file():
            (out_dir / f"{Path(fn).stem}.sha256").write_text(sha256_file(p) + "\n")

    ok = (out_dir / "last.pt").is_file() and (out_dir / "best.pt").is_file() and (out_dir / f"{run_name}.json").is_file()
    if expect_ema:
        ok = ok and (out_dir / "ema.pt").is_file() and (out_dir / "best_ema.pt").is_file()
    return ok


def _sync_midrun_outputs(
    session: str,
    cfg: Path,
    run_name: str,
    out_dir: Path,
    synced_state: dict[str, tuple[int, float]],
    expect_ema: bool = True,
) -> None:
    """Safely pull changed `metrics.jsonl` and atomically-saved `best_ema.pt` / `best.pt` mid-run."""
    targets = ["metrics.jsonl", "best.pt"] + (["best_ema.pt"] if expect_ema else [])
    rem_base = f"/content/vol/checkpoints/{run_name}"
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
    remote_stats = {}
    for ln in res.stdout.splitlines():
        if ln.startswith("SYNC_STAT:"):
            remote_stats = json.loads(ln[len("SYNC_STAT:"):])
            break
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn, sig_list in remote_stats.items():
        sig = (int(sig_list[0]), float(sig_list[1]))
        if sig[0] <= 0 or synced_state.get(fn) == sig:
            continue
        tmp_local = out_dir / f".sync_{fn}"
        try:
            colab_ops.download_chunked(session, f"{rem_base}/{fn}", tmp_local, chunk_mb=35, config=cfg)
            os.replace(tmp_local, out_dir / fn)
            synced_state[fn] = sig
            log(f"[{run_name}] mid-run synced {fn} ({sig[0] / 1e6:.2f} MB)")
        except Exception as e:
            tmp_local.unlink(missing_ok=True)
            log(f"[{run_name}] mid-run sync warning for {fn}: {e}")


def _build_bg_runner_source(
    cmd_list: list[str],
    log_path: str,
    pid_path: str,
    rc_path: str,
    max_seconds: float,
) -> str:
    """Build single-level Python source for `/content/_bg_<job>.py` (no nested escaping)."""
    src = (
        "import os, signal, subprocess, sys\n"
        f"cmd = {list(cmd_list)!r}\n"
        "cmd[0] = sys.executable\n"
        f"max_s = {float(max_seconds)!r}\n"
        f"with open({log_path!r}, 'wb') as out:\n"
        "    env = dict(os.environ, PYTHONUNBUFFERED='1')\n"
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
        f"with open({rc_path!r}, 'w') as rf:\n"
        "    rf.write(str(rc))\n"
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
    """Build launcher script embedding `_build_bg_runner_source()` via `repr()` (structurally immune to escaping bugs)."""
    runner_src = _build_bg_runner_source(cmd_list, log_path, pid_path, rc_path, max_seconds)
    src = (
        "import os, subprocess, sys\n"
        f"for p in ({log_path!r}, {rc_path!r}, {pid_path!r}):\n"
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


def _run_bg_to_file(
    session: str,
    cfg: Path,
    job_name: str,
    cmd_list: list[str],
    driver_log: Path,
    poll_sec: int = 45,
    max_seconds: float = 21600.0,
    max_idle_seconds: float = 1200.0,
    sync_cb=None,
    sync_interval_s: float = 1200.0,
    min_sync_gap_s: float = 300.0,
    budget_check_cb=None,
    budget_check_interval_s: float = 900.0,
) -> None:
    """Detached remote runner with hard remote deadline, GPU heartbeats, live CU checks, and mid-run sync."""
    log_path = f"/content/_bg_{job_name}.log"
    rc_path = f"/content/_bg_{job_name}.rc"
    pid_path = f"/content/_bg_{job_name}.pid"
    runner_path = f"/content/_bg_{job_name}.py"

    start_py = _build_bg_start_source(cmd_list, log_path, pid_path, rc_path, runner_path, max_seconds)
    sf = COLAB_DIR / f"_bgstart_{session}_{job_name}.py"
    sf.write_text(start_py)
    try:
        colab_ops.exec_with_retry(
            session, sf, remote_timeout=180, local_timeout=210.0, retries=3,
            sentinel="BG_STARTED", restart_on_fail=False, config=cfg,
        )
    finally:
        sf.unlink(missing_ok=True)

    _poll_bg_to_file(
        session, cfg, job_name, driver_log,
        poll_sec=poll_sec, max_seconds=max_seconds, max_idle_seconds=max_idle_seconds,
        initial_offset=0, sync_cb=sync_cb, sync_interval_s=sync_interval_s,
        min_sync_gap_s=min_sync_gap_s, budget_check_cb=budget_check_cb,
        budget_check_interval_s=budget_check_interval_s,
    )

def _poll_bg_to_file(
    session: str,
    cfg: Path,
    job_name: str,
    driver_log: Path,
    poll_sec: int = 45,
    max_seconds: float = 28800.0,
    max_idle_seconds: float = 1200.0,
    initial_offset: int = 0,
    sync_cb=None,
    sync_interval_s: float = 1200.0,
    min_sync_gap_s: float = 300.0,
    budget_check_cb=None,
    budget_check_interval_s: float = 900.0,
) -> None:
    """Poll an already-started remote `_bg_<job_name>` job until completion with heartbeats, sync, and CU checks."""
    log_path = f"/content/_bg_{job_name}.log"
    rc_path = f"/content/_bg_{job_name}.rc"
    pid_path = f"/content/_bg_{job_name}.pid"

    driver_log.parent.mkdir(parents=True, exist_ok=True)
    if initial_offset == 0:
        driver_log.write_text("")
    t0 = time.monotonic()
    t_progress = t0
    t_last_sync = t0
    t_last_budget = t0
    offset = int(initial_offset)
    consecutive_poll_errs = 0

    while True:
        time.sleep(poll_sec)
        now = time.monotonic()
        if now - t0 > max_seconds:
            raise RuntimeError(f"[{session}/{job_name}] exceeded max_seconds={max_seconds}")
        if now - t_progress > max_idle_seconds:
            raise RuntimeError(f"[{session}/{job_name}] no output for {max_idle_seconds}s")
        if budget_check_cb is not None and (now - t_last_budget) >= budget_check_interval_s:
            t_last_budget = now
            budget_check_cb()

        poll_py = f"""
import json, os, subprocess
log_p, rc_p, pid_p = {log_path!r}, {rc_path!r}, {pid_path!r}
off = {offset}
chunk, new_off = '', off
if os.path.exists(log_p):
    sz = os.path.getsize(log_p)
    if sz > off:
        with open(log_p, 'rb') as f:
            f.seek(off)
            raw = f.read(min(sz - off, 512 * 1024))
        new_off = off + len(raw)
        chunk = raw.decode('utf-8', errors='replace')
done = os.path.exists(rc_p)
rc = int(open(rc_p).read().strip()) if done else None
alive = True
if not done and os.path.exists(pid_p):
    try:
        os.kill(int(open(pid_p).read().strip()), 0)
    except Exception:
        import time as _t
        _t.sleep(1.0)
        done = os.path.exists(rc_p)
        rc = int(open(rc_p).read().strip()) if done else None
        alive = done
gpu_stat = ''
if not done:
    try:
        gpu_stat = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader'],
            text=True, timeout=5
        ).strip()
    except Exception:
        gpu_stat = ''
if chunk:
    print('CHUNK_BEGIN', flush=True)
    print(chunk, end='', flush=True)
    print('\\nCHUNK_END', flush=True)
print('BG_POLL:' + json.dumps({{'done': done, 'rc': rc, 'alive': alive, 'offset': new_off, 'gpu': gpu_stat}}), flush=True)
"""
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

        saw_val = False
        if chunk_lines:
            with open(driver_log, "a") as df:
                df.write("\n".join(chunk_lines) + "\n")
            for ln in chunk_lines:
                if "val MRR@25" in ln or "val_ema:" in ln:
                    saw_val = True
                if any(
                    tok in ln
                    for tok in (
                        "run ", "fast_path", "molecules:", "spectra loaded", "simulated spectra",
                        "library weighted", "zero-leakage", "exact-formula", "validation exact-formula",
                        "steps per epoch", "warm-up over", "obs:", "val MRR@25", "val_ema:",
                        "val slices:", "the curriculum has run", "WARNING:", "done:",
                        "BENCH_DONE", "BENCH_FAILED", "Traceback", "Error", "step 20/", "step 200/", "step 400/", "step 600/",
                    )
                ):
                    log(f"[{job_name}] {ln}")

        if meta is None:
            continue
        if meta["offset"] > offset:
            offset = int(meta["offset"])
            t_progress = time.monotonic()
        elif meta.get("gpu") and (time.monotonic() - t_progress) >= 90.0:
            log(f"[{job_name}] heartbeat: alive={meta['alive']}, idle={int(time.monotonic() - t_progress)}s, gpu=({meta['gpu']})")
        if meta["done"]:
            if meta["rc"] != 0:
                tail = "\n".join(driver_log.read_text().splitlines()[-35:]) if driver_log.is_file() else ""
                raise RuntimeError(f"[{job_name}] exited with code {meta['rc']}\n--- tail ---\n{tail}")
            return
        if not meta["alive"]:
            raise RuntimeError(f"[{job_name}] died without writing rc")
        if sync_cb is not None:
            now_s = time.monotonic()
            if (saw_val and (now_s - t_last_sync) >= min_sync_gap_s) or (now_s - t_last_sync) >= sync_interval_s:
                t_last_sync = now_s
                try:
                    sync_cb()
                except Exception as e:
                    log(f"[{job_name}] mid-run sync warning: {e}")


def _probe_remote_vm(session: str, cfg: Path, code_tar: Path) -> tuple[str, int]:
    """Unpack code, ensure deps, create dirs, and return `(gpu_name, vram_mib)`."""
    colab_ops.upload_chunked(session, code_tar, "/content/code.tar.gz", chunk_mb=25, config=cfg)
    colab_ops.ensure_remote_env(session, cfg)
    prep_py = (
        "import json, os, subprocess, torch\n"
        "for d in ('/content/vol/fingerprints','/content/vol/simulated','/content/vol/checkpoints','/content/vol/results'):\n"
        "    os.makedirs(d, exist_ok=True)\n"
        "raw = subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader,nounits'], text=True).strip().splitlines()[0]\n"
        "gname, vram = [x.strip() for x in raw.split(',')]\n"
        "mem = subprocess.check_output(['free','-h'], text=True).strip()\n"
        "print('VM_META:' + json.dumps({'gpu': gname, 'vram_mib': int(float(vram)), 'torch': torch.__version__}), flush=True)\n"
        "print(mem, flush=True)\n"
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


def _required_static_inputs() -> list[tuple[str, Path]]:
    return [
        ("combined.parquet (raw -> slim ~540 MB)", DEFAULT_COMBINED),
        ("banned_keys_ranker_v2_v2.txt", DEFAULT_BANNED),
        ("exact_formula_negatives_clean.parquet", DEFAULT_EXACT_NEG_CLEAN),
        ("val_exact_formula_panel.parquet", DEFAULT_VAL_PANEL),
        ("prep_manifest.json", DEFAULT_PREP_MANIFEST),
        ("pool_A.parquet", DEFAULT_POOL_A),
        ("library_keys.parquet", DEFAULT_LIB_KEYS),
        ("fingerprints/pool_A.parquet", DEFAULT_FP_POOL),
        ("fingerprints/library.parquet", DEFAULT_FP_LIB),
        ("fingerprints/simulated.parquet", DEFAULT_FP_SIM),
        ("train_molecule_formulas.parquet", DEFAULT_TMF),
        ("factory_manifest.json", DEFAULT_SIM_MANIFEST),
        ("simulated_molecules.parquet", DEFAULT_SIM_MOLS),
        ("simulated_s3_arm3_pos_mh.parquet", DEFAULT_POS_MH),
        ("simulated_s2_neg_mh.parquet", DEFAULT_NEG_MH),
        ("simulated_s2_neg_formate.parquet", DEFAULT_NEG_FORMATE),
    ]


def cmd_plan(args: argparse.Namespace) -> None:
    """0-CU dry run: verify all prebuilt zero-leakage artifacts, sizes, and exact training commands."""
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    code_tar = build_code_tarball(COLAB_DIR / "_plan_code.tar.gz")
    log(f"Code tarball: {code_tar.stat().st_size / 1e3:.1f} KB")
    code_tar.unlink(missing_ok=True)

    missing = []
    tot_upload_mb = 1390.0 + 540.0  # ssl_model.ckpt + slim float32 combined.parquet
    for label, p in _required_static_inputs():
        if p.is_file():
            sz_mb = p.stat().st_size / 1e6
            if p != DEFAULT_COMBINED and p != DEFAULT_PREP_MANIFEST:
                tot_upload_mb += sz_mb
            log(f"  OK      {label:46s}: {sz_mb:8.1f} MB")
        else:
            missing.append(str(p))
            log(f"  MISSING {label:46s}: {p}")

    if missing:
        raise SystemExit(f"Missing required files ({len(missing)}); run prepare_data.py first.")

    man = json.loads(DEFAULT_PREP_MANIFEST.read_text())
    log(f"Prep manifest zero_leakage_audit: {man['zero_leakage_audit']}")
    log(f"Total VM upload volume (with 6x parallel upload): ~{tot_upload_mb / 1e3:.2f} GB")

    for gpu_label, vram_mib in (("H100/G4/A100 (>=36GB)", 81920), ("L4 fallback (22GB)", 22528)):
        hp = resolve_batch_and_lrs(args.batch_size, vram_mib, args, force_batch=args.force_batch_size)
        rn, cmd = build_train_cmd("A", args, hp)
        log(f"Preview [{gpu_label}] Arm A ({rn}): hp={hp}")
        log("  cmd: " + " ".join(cmd[:14]) + f" ... ({len(cmd)} args)")


def build_bench_slice(out_dir: Path, n_real: int = 8000, n_sim: int = 8000, n_val: int = 3000) -> dict[str, Path]:
    """Build a compact (~80 MB) zero-leakage slice whose `molecule_split()` picks the EXACT same `val_keys`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    banned = {l.strip() for l in DEFAULT_BANNED.read_text().splitlines() if l.strip()}
    banned14 = {k[:14] for k in banned}

    r2_dir = str(ROOT / "pipeline" / "results" / "ranker_v2")
    if r2_dir not in sys.path:
        sys.path.insert(0, r2_dir)
    from ranker.data import molecule_split

    cols = [
        "molecule_key", "normalized_smiles", "adduct", "instrument_class",
        "collision_energy_ev", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities",
    ]
    all_k = pq.read_table(DEFAULT_COMBINED, columns=["molecule_key"]).column("molecule_key").to_pylist()
    full_tr, full_va = molecule_split(all_k, banned, n_val, None, exclude_14=banned14)
    keep_real = set(full_va) | set(full_tr[:n_real])
    pf = pq.ParquetFile(DEFAULT_COMBINED)
    read_cols = cols + (["ingest_lib"] if "ingest_lib" in pf.schema_arrow.names else [])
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
    out = {
        "combined": real_p, "sim_mols": sim_mol_p,
        "pos_mh": out_dir / "bench_pos_mh.parquet", "neg_mh": out_dir / "bench_neg_mh.parquet",
        "neg_formate": out_dir / "bench_neg_formate.parquet", "manifest": man_p,
        "tmf": tmf_p, "exneg": exneg_p,
    }
    log(f"Built compact benchmark slice: {sum(p.stat().st_size for p in out.values()) / 1e6:.1f} MB total")
    return out


def cmd_bench(args: argparse.Namespace) -> None:
    """Fast ~3-minute live GPU throughput & VRAM benchmark (`B=256` vs `B=512`)."""
    est_cu = check_cu_budget(["bench"], args, kind="bench")
    log(f"Pre-flight CU check PASS: bench est ~{est_cu:.2f} CU <= budget {args.max_cu_budget:.2f} CU")
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    ts = int(time.time()) % 100000
    session = args.session or f"rv22-bench-{ts}"
    cfg = sess_cfg(session)
    out_dir = RV22_BUILD / "bench_gpu"
    out_dir.mkdir(parents=True, exist_ok=True)
    slice_dir = COLAB_DIR / f"_tmp_bench_{ts}"
    dreams_tmp = COLAB_DIR / f"_tmp_ssl_bench_{ts}.ckpt"
    code_tar = build_code_tarball(COLAB_DIR / f"rv22_code_{ts}.tar.gz")

    started = False
    pulled_json = False
    t_vm0 = None
    gpu_got = ""
    cu_before = cu_after = None
    try:
        prepare_local_dreams(dreams_tmp)
        bf = build_bench_slice(slice_dir)

        u0 = colab_ops.run_colab("usage", timeout=60.0, config=cfg)
        cu_before = parse_cu_balance(u0.stdout)
        colab_ops.run_colab("sessions", timeout=60.0, config=cfg)

        gpu_got = colab_ops.allocate_session(session, args.gpu, high_mem=args.high_mem, fallback_gpu=args.fallback_gpu, retries=2, config=cfg)
        started = True
        t_vm0 = time.monotonic()
        gname, vram_mib = _probe_remote_vm(session, cfg, code_tar)

        upload_chunked_parallel(session, dreams_tmp, "/content/vol/ssl_model.ckpt", max_workers=args.upload_workers, config=cfg)
        dreams_tmp.unlink(missing_ok=True)

        for src, dst in (
            (DEFAULT_BANNED, "/content/vol/banned_keys_ranker_v2_v2.txt"),
            (DEFAULT_POOL_A, "/content/vol/pool_A.parquet"),
            (DEFAULT_LIB_KEYS, "/content/vol/library_keys.parquet"),
            (DEFAULT_FP_POOL, "/content/vol/fingerprints/pool_A.parquet"),
            (DEFAULT_FP_LIB, "/content/vol/fingerprints/library.parquet"),
            (DEFAULT_FP_SIM, "/content/vol/fingerprints/simulated.parquet"),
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
            "python3", "-I", "/content/work/bench_remote.py",
            "--batch-sizes", args.bench_batches,
            "--warmup-steps", "8",
            "--timed-steps", "25",
            "--dreams-checkpoint", "/content/vol/ssl_model.ckpt",
            "--library", "/content/vol/combined.parquet",
            "--pool-a", "/content/vol/pool_A.parquet",
            "--banned-keys", "/content/vol/banned_keys_ranker_v2_v2.txt",
            "--simulated-manifest", "/content/vol/simulated/bench_manifest.json",
            "--simulated-molecules", "/content/vol/simulated/bench_sim_mols.parquet",
            "--exact-formula-negatives", "/content/vol/exact_formula_negatives_clean.parquet",
            "--train-molecule-formulas", "/content/vol/train_molecule_formulas.parquet",
            "--val-exact-formula-panel", "/content/vol/val_exact_formula_panel.parquet",
            "--fingerprints-dir", "/content/vol/fingerprints",
            "--out-dir", "/content/vol/results",
            "--processes", str(args.processes),
            "--device", "cuda",
        ]
        _run_bg_to_file(session, cfg, "rv22_bench", cmd, out_dir / "driver.log", poll_sec=20, max_seconds=1500.0)
        colab_ops.download_chunked(session, "/content/vol/results/bench_results.json", out_dir / "bench_results.json", config=cfg)
        pulled_json = True
        log("Benchmark results:\n" + (out_dir / "bench_results.json").read_text())
    finally:
        if started:
            try:
                if not pulled_json:
                    colab_ops.download_chunked(session, "/content/vol/results/bench_results.json", out_dir / "bench_results.json", config=cfg)
            except BaseException as e:
                log(f"[{session}] bench_results.json rescue skipped: {type(e).__name__}: {e}")
            finally:
                colab_ops.run_colab("stop", "-s", session, timeout=120.0, check=False, config=cfg)
                dt_vm = round(time.monotonic() - t_vm0, 1) if t_vm0 else 0.0
                log(f"Stopped {session} cleanly after {dt_vm:.1f}s")
        shutil.rmtree(slice_dir, ignore_errors=True)
        dreams_tmp.unlink(missing_ok=True)
        code_tar.unlink(missing_ok=True)
        u1 = colab_ops.run_colab("usage", timeout=60.0, check=False, config=cfg)
        cu_after = parse_cu_balance(u1.stdout)
        colab_ops.run_colab("sessions", timeout=60.0, check=False, config=cfg)
        if cu_before is not None and cu_after is not None:
            spent = round(cu_before - cu_after, 3)
            append_cu_ledger({"kind": "bench", "session": session, "gpu": gpu_got, "cu_before": cu_before, "cu_after": cu_after, "cu_spent": spent})
            log(f"Benchmark exact CU: before={cu_before:.2f}, after={cu_after:.2f}, spent={spent:.3f} CU")


def run_one_arm(
    arm: str,
    session: str,
    code_tar: Path,
    dreams_tmp: Path,
    slim_tmp: Path,
    temp_release_cb,
    args: argparse.Namespace,
    budget_check_cb=None,
    own_sessions: dict | None = None,
    own_lock: threading.Lock | None = None,
) -> dict:
    cfg = sess_cfg(session)
    started = False
    done_ok = False
    t_vm0 = None
    gpu_got = ""
    gpu_name = ""
    vram_mib = 0
    temp_released = False
    run_name = args.arm_a_name if arm == "A" else args.arm_b_name
    out_dir = RV22_BUILD / "rankers" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    synced_state: dict[str, tuple[int, float]] = {}

    def _release_once():
        nonlocal temp_released
        if not temp_released:
            temp_released = True
            temp_release_cb()

    try:
        gpu_got = colab_ops.allocate_session(
            session, args.gpu, high_mem=args.high_mem, fallback_gpu=args.fallback_gpu, retries=2, config=cfg,
        )
        started = True
        t_vm0 = time.monotonic()
        if own_sessions is not None and own_lock is not None:
            with own_lock:
                own_sessions[session] = {"t0": t_vm0, "t_end": None, "rate": APPROX_CU_PER_HR.get(gpu_got, 6.8)}
        log(f"[{run_name}] allocated {gpu_got} on session {session} (cfg={cfg})")
        gpu_name, vram_mib = _probe_remote_vm(session, cfg, code_tar)

        resolved_hp = resolve_batch_and_lrs(args.batch_size, vram_mib, args, force_batch=args.force_batch_size)
        run_name, cmd = build_train_cmd(arm, args, resolved_hp)
        log(f"[{run_name}] resolved hyperparameters for {gpu_name} ({vram_mib} MiB): {resolved_hp}")

        # 1. Upload local temp files first, then immediately release temp lock so local disk stays tiny!
        upload_chunked_parallel(session, dreams_tmp, "/content/vol/ssl_model.ckpt", max_workers=args.upload_workers, config=cfg)
        upload_chunked_parallel(session, slim_tmp, "/content/vol/combined.parquet", max_workers=args.upload_workers, config=cfg)
        _release_once()

        # 2. Upload all remaining read-only static inputs in 6-way parallel chunks
        static_ups = [
            (DEFAULT_BANNED, "/content/vol/banned_keys_ranker_v2_v2.txt"),
            (DEFAULT_VAL_PANEL, "/content/vol/val_exact_formula_panel.parquet"),
            (DEFAULT_EXACT_NEG_CLEAN, "/content/vol/exact_formula_negatives_clean.parquet"),
            (DEFAULT_TMF, "/content/vol/train_molecule_formulas.parquet"),
            (DEFAULT_POOL_A, "/content/vol/pool_A.parquet"),
            (DEFAULT_LIB_KEYS, "/content/vol/library_keys.parquet"),
            (DEFAULT_FP_POOL, "/content/vol/fingerprints/pool_A.parquet"),
            (DEFAULT_FP_LIB, "/content/vol/fingerprints/library.parquet"),
            (DEFAULT_FP_SIM, "/content/vol/fingerprints/simulated.parquet"),
            (DEFAULT_SIM_MANIFEST, "/content/vol/simulated/factory_manifest.json"),
            (DEFAULT_SIM_MOLS, "/content/vol/simulated/simulated_molecules.parquet"),
            (DEFAULT_POS_MH, "/content/vol/simulated/simulated_s3_arm3_pos_mh.parquet"),
            (DEFAULT_NEG_MH, "/content/vol/simulated/simulated_s2_neg_mh.parquet"),
            (DEFAULT_NEG_FORMATE, "/content/vol/simulated/simulated_s2_neg_formate.parquet"),
        ]
        for src_p, rem_p in static_ups:
            upload_chunked_parallel(session, src_p, rem_p, max_workers=args.upload_workers, config=cfg)

        expect_ema = bool(args.ema_decay > 0.0)
        log(f"[{run_name}] all inputs uploaded in {time.monotonic() - t_vm0:.1f}s -> launching training...")
        _run_bg_to_file(
            session, cfg, run_name, cmd, out_dir / "driver.log",
            poll_sec=45, max_seconds=float(args.max_seconds), max_idle_seconds=1200.0,
            sync_cb=lambda: _sync_midrun_outputs(session, cfg, run_name, out_dir, synced_state, expect_ema=expect_ema),
            sync_interval_s=1200.0,
            min_sync_gap_s=300.0,
            budget_check_cb=budget_check_cb,
            budget_check_interval_s=900.0,
        )

        extra_ckpts = bool(args.save_curriculum_epochs or args.keep_last_k > 0)
        done_ok = _pull_outputs(session, cfg, run_name, out_dir, expect_ema=expect_ema, extra_ckpts=extra_ckpts)
        if not done_ok:
            raise RuntimeError(f"[{run_name}] finished but required outputs missing after download")

        verifications = {}
        for fn in ("best_ema.pt", "ema.pt", "best.pt", "last.pt"):
            p = out_dir / fn
            if p.is_file():
                verifications[fn] = verify_downloaded_checkpoint(p)
        (out_dir / "verification.json").write_text(json.dumps(verifications, indent=2) + "\n")

        rec = json.loads((out_dir / f"{run_name}.json").read_text())
        log(
            f"[{run_name}] COMPLETE! epochs={len(rec.get('epochs', []))}, "
            f"best={rec.get('best')}, best_ema={rec.get('best_ema')}, elapsed_s={rec.get('elapsed_s')}"
        )
        return {
            "arm": arm,
            "run_name": run_name,
            "session": session,
            "gpu_requested": gpu_got,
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
    finally:
        _release_once()
        if started:
            try:
                if not done_ok:
                    log(f"[{run_name}] emergency rescue download before stopping {session}...")
                    _pull_outputs(
                        session, cfg, run_name, out_dir,
                        expect_ema=bool(args.ema_decay > 0.0),
                        extra_ckpts=bool(args.save_curriculum_epochs or args.keep_last_k > 0),
                    )
            except BaseException as e:
                log(f"[{run_name}] emergency rescue download failed (continuing to colab stop): {type(e).__name__}: {e}")
            finally:
                colab_ops.run_colab("stop", "-s", session, timeout=120.0, check=False, config=cfg)
                t_stop = time.monotonic()
                if own_sessions is not None and own_lock is not None:
                    with own_lock:
                        if session in own_sessions:
                            own_sessions[session]["t_end"] = t_stop
                vm_s = round(t_stop - t_vm0, 1) if t_vm0 else 0.0
                rate = APPROX_CU_PER_HR.get(gpu_got, 6.8)
                log(f"[{run_name}] stopped {session} cleanly after {vm_s:.1f}s (~{vm_s / 3600 * rate:.2f} approx CU)")


def cmd_attach(args: argparse.Namespace) -> None:
    """Attach cleanly to an already-running remote `_bg_<run_name>` session, finish sync/download, and unconditionally stop."""
    session = args.session
    run_name = args.run_name
    cfg = sess_cfg(session)
    if not cfg.is_file():
        raise FileNotFoundError(f"missing session config: {cfg}")
    out_dir = RV22_BUILD / "rankers" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    driver_log = out_dir / "driver.log"
    init_off = driver_log.stat().st_size if driver_log.is_file() else 0
    expect_ema = bool(args.ema_decay > 0.0)
    synced_state: dict[str, tuple[int, float]] = {}
    t_att0 = time.monotonic()
    done_ok = False
    try:
        log(f"[{run_name}] attaching to running session {session} (cfg={cfg}, log offset={init_off})...")
        _poll_bg_to_file(
            session, cfg, run_name, driver_log,
            poll_sec=45, max_seconds=float(args.max_seconds), max_idle_seconds=1200.0,
            initial_offset=init_off,
            sync_cb=lambda: _sync_midrun_outputs(session, cfg, run_name, out_dir, synced_state, expect_ema=expect_ema),
            sync_interval_s=1200.0, min_sync_gap_s=300.0,
        )
        done_ok = _pull_outputs(session, cfg, run_name, out_dir, expect_ema=expect_ema, extra_ckpts=False)
        if not done_ok:
            raise RuntimeError(f"[{run_name}] finished but required outputs missing after download")
        verifications = {}
        for fn in ("best_ema.pt", "ema.pt", "best.pt", "last.pt"):
            p = out_dir / fn
            if p.is_file():
                verifications[fn] = verify_downloaded_checkpoint(p)
        (out_dir / "verification.json").write_text(json.dumps(verifications, indent=2) + "\n")
        rec = json.loads((out_dir / f"{run_name}.json").read_text())
        log(
            f"[{run_name}] COMPLETE! epochs={len(rec.get('epochs', []))}, "
            f"best={rec.get('best')}, best_ema={rec.get('best_ema')}, elapsed_s={rec.get('elapsed_s')}"
        )
    finally:
        try:
            if not done_ok:
                log(f"[{run_name}] emergency rescue download before stopping {session}...")
                _pull_outputs(session, cfg, run_name, out_dir, expect_ema=expect_ema, extra_ckpts=False)
        except BaseException as e:
            log(f"[{run_name}] emergency rescue failed (continuing to colab stop): {type(e).__name__}: {e}")
        finally:
            colab_ops.run_colab("stop", "-s", session, timeout=120.0, check=False, config=cfg)
            dt_s = round(time.monotonic() - t_att0, 1)
            log(f"[{run_name}] stopped {session} cleanly (attached for {dt_s:.1f}s)")
            u1 = colab_ops.run_colab("usage", timeout=60.0, check=False, config=cfg)
            cu_after = parse_cu_balance(u1.stdout)
            append_cu_ledger({"kind": "attach_done", "session": session, "run_name": run_name, "gpu": args.gpu, "cu_after": cu_after})


def cmd_train(args: argparse.Namespace) -> None:
    """Launch Arm A (or parallel Arm A + Arm B) on high-power Colab GPUs with strict CU ledger."""
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    arms = [a.strip().upper() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ("A", "B"):
            raise ValueError(f"unknown arm {a!r}")

    est_cu = check_cu_budget(arms, args, kind="train")
    log(f"Pre-flight CU budget check PASS: est ~{est_cu:.2f} CU for arm(s) {arms} on {args.gpu} <= budget {args.max_cu_budget:.2f} CU")

    for _, p in _required_static_inputs():
        if not p.is_file():
            raise FileNotFoundError(f"missing required input: {p} (run prepare_data.py first)")

    ts = int(time.time()) % 100000
    code_tar = build_code_tarball(COLAB_DIR / f"rv22_code_{ts}.tar.gz")
    dreams_tmp = COLAB_DIR / f"_tmp_ssl_model_{ts}.ckpt"
    slim_tmp = COLAB_DIR / f"_tmp_combined_slim_{ts}.parquet"
    status_cfg = sess_cfg("status")

    rem_lock = threading.Lock()
    rem_arms = {"n": len(arms)}

    def release_temps():
        with rem_lock:
            rem_arms["n"] -= 1
            if rem_arms["n"] <= 0:
                for tp in (dreams_tmp, slim_tmp):
                    if tp.exists():
                        tp.unlink(missing_ok=True)
                        log(f"Deleted temporary local {tp.name} immediately after upload.")

    cu_before = cu_after = None
    budget_lock = threading.Lock()
    own_sessions: dict[str, dict] = {}
    budget_state = {"t_checked": 0.0, "acct_balance": None}

    def check_live_cu() -> None:
        with budget_lock:
            now_b = time.monotonic()
            # Track OWN sessions' CU spend so concurrent agents on the shared Colab account never trigger false aborts!
            own_spent = sum(
                max(0.0, ((info["t_end"] or now_b) - info["t0"]) / 3600.0) * info["rate"]
                for info in own_sessions.values()
            )
            if (now_b - budget_state["t_checked"]) >= 300.0:
                u_now = colab_ops.run_colab("usage", timeout=60.0, check=False, config=status_cfg)
                cu_now = parse_cu_balance(u_now.stdout)
                if cu_now is not None:
                    budget_state["acct_balance"] = cu_now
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
        # Prepare local temp files BEFORE allocating any GPU (0 CU spent!)
        prepare_local_dreams(dreams_tmp)
        build_slim_library(slim_tmp, DEFAULT_BANNED)

        log("=== Colab usage & sessions BEFORE training ===")
        u0 = colab_ops.run_colab("usage", timeout=60.0, config=status_cfg)
        cu_before = parse_cu_balance(u0.stdout)
        colab_ops.run_colab("sessions", timeout=60.0, config=status_cfg)
        if cu_before is not None and cu_before < args.min_cu_reserve:
            raise RuntimeError(f"Colab CU balance {cu_before:.2f} < min_cu_reserve {args.min_cu_reserve:.2f}")

        sessions = {"A": f"rv22-a-{ts}", "B": f"rv22-b-{ts}"}
        results, errors = {}, {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(arms)) as ex:
            futs = {
                ex.submit(
                    run_one_arm, a, sessions[a], code_tar, dreams_tmp, slim_tmp, release_temps, args,
                    budget_check_cb=check_live_cu, own_sessions=own_sessions, own_lock=budget_lock,
                ): a
                for a in arms
            }
            for fut in concurrent.futures.as_completed(futs):
                a = futs[fut]
                try:
                    results[a] = fut.result()
                except Exception as e:
                    errors[a] = f"{type(e).__name__}: {e}"
                    log(f"[Arm {a}] FAILED: {errors[a]}")

        summary_path = RV22_BUILD / "train_summary.json"
        summary_path.write_text(json.dumps({"arms": arms, "results": results, "errors": errors, "ts": ts}, indent=2) + "\n")
        if errors:
            raise RuntimeError(f"One or more arms failed: {errors}")
    finally:
        for tp in (dreams_tmp, slim_tmp, code_tar):
            tp.unlink(missing_ok=True)
        log("=== Colab usage & sessions AFTER stopping ===")
        u1 = colab_ops.run_colab("usage", timeout=60.0, check=False, config=status_cfg)
        cu_after = parse_cu_balance(u1.stdout)
        colab_ops.run_colab("sessions", timeout=60.0, check=False, config=status_cfg)
        if cu_before is not None and cu_after is not None:
            cu_spent = round(cu_before - cu_after, 3)
            append_cu_ledger({"kind": "train", "arms": arms, "cu_before": cu_before, "cu_after": cu_after, "cu_spent": cu_spent})
            log(f"Exact Colab CU: before={cu_before:.2f}, after={cu_after:.2f}, spent={cu_spent:.3f} CU (budget cap={args.max_cu_budget:.1f})")
            sp = RV22_BUILD / "train_summary.json"
            if sp.is_file():
                d = json.loads(sp.read_text())
                d["colab_cu"] = {"before": cu_before, "after": cu_after, "spent": cu_spent, "budget_cap": args.max_cu_budget}
                sp.write_text(json.dumps(d, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--gpu", default="H100", help="primary Colab GPU (default H100; G4, A100, L4 also supported)")
        p.add_argument("--fallback-gpu", default="G4,A100,L4", help="ordered fallback GPUs (empty string for strict lock)")
        p.add_argument("--high-mem", action="store_true", default=False)
        p.add_argument("--arms", default="A", help="A (default single winner, ~14-18 CU) or A,B (2-arm parallel, ~26-32 CU)")
        p.add_argument("--arm-a-name", default="ranker_v2_v2_main")
        p.add_argument("--arm-b-name", default="ranker_v2_v2_lt35")
        p.add_argument("--epochs", type=int, default=30)
        p.add_argument("--batch-size", type=int, default=0, help="0 = auto (512 on >=36GB VRAM, 256 on L4)")
        p.add_argument("--force-batch-size", action="store_true", default=False)
        p.add_argument("--patience", type=int, default=1000)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--simulated-cap", type=float, default=0.6666667)
        p.add_argument("--simulated-adduct-weights", default="pos_mh:50,neg_mh:35,neg_formate:15")
        p.add_argument("--library-adduct-weights", default="balanced_target")
        p.add_argument("--curriculum-final-share", type=float, default=0.30)
        p.add_argument("--arm-b-curriculum-share", type=float, default=0.35)
        p.add_argument("--k-negatives", type=int, default=16)
        p.add_argument("--curriculum-lr-restart", type=float, default=0.30)
        p.add_argument("--curriculum-warmup-steps", type=int, default=150)
        p.add_argument("--negative-library-share", type=float, default=0.50)
        p.add_argument("--exact-pubchem-share", type=float, default=0.50)
        p.add_argument("--lr-pretrained", type=float, default=None, help="None = auto sqrt-scaled (1.414e-5 @ B=512, 1e-5 @ B=256)")
        p.add_argument("--lr-new", type=float, default=None, help="None = auto sqrt-scaled (1.414e-3 @ B=512, 1e-3 @ B=256)")
        p.add_argument("--lr-fourier-ext", type=float, default=None, help="None = auto sqrt-scaled (1.414e-4 @ B=512, 1e-4 @ B=256)")
        p.add_argument("--weight-decay", type=float, default=0.01)
        p.add_argument("--temperature", type=float, default=0.05)
        p.add_argument("--learn-temperature", action=argparse.BooleanOptionalAction, default=False)
        p.add_argument("--condition-dropout", type=float, default=0.0)
        p.add_argument("--energy-dropout", type=float, default=0.5)
        p.add_argument("--lr-warmup-epochs", type=float, default=0.5)
        p.add_argument("--unfreeze-warmup-epochs", type=float, default=1.0)
        p.add_argument("--selection-source", default="exact_formula_panel", choices=("exact_formula_panel", "pool_a"))
        p.add_argument("--ema-decay", type=float, default=0.999)
        p.add_argument("--save-curriculum-epochs", action=argparse.BooleanOptionalAction, default=False)
        p.add_argument("--keep-last-k", type=int, default=0)
        p.add_argument("--upload-workers", type=int, default=6)
        p.add_argument("--processes", type=int, default=12)
        p.add_argument("--max-seconds", type=float, default=28800.0)
        p.add_argument("--max-cu-budget", type=float, default=35.0)
        p.add_argument("--min-cu-reserve", type=float, default=40.0)

    pp = sub.add_parser("plan")
    _add_common(pp)

    pb = sub.add_parser("bench")
    _add_common(pb)
    pb.add_argument("--session", default="")
    pb.add_argument("--bench-batches", default="256,512")

    pt = sub.add_parser("train")
    _add_common(pt)

    pa_cmd = sub.add_parser("attach")
    pa_cmd.add_argument("--session", required=True)
    pa_cmd.add_argument("--run-name", required=True)
    pa_cmd.add_argument("--gpu", default="A100")
    pa_cmd.add_argument("--ema-decay", type=float, default=0.999)
    pa_cmd.add_argument("--max-seconds", type=float, default=28800.0)

    args = ap.parse_args()
    if args.cmd == "plan":
        cmd_plan(args)
    elif args.cmd == "bench":
        cmd_bench(args)
    elif args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "attach":
        cmd_attach(args)


if __name__ == "__main__":
    main()
