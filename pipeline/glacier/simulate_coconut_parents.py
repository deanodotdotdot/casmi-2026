"""Sharded Colab GPU simulator for leak-free unmeasured COCONUT 2.0 precursors (`simulate_coconut_parents.py`).

Simulates `[20, 40, 60]` eV spectra with native `GLACIER v2` (`s3_arm3_v2.pt` pos `[M+H]+`
or `s3_neg_v2.pt` neg `[M-H]-`, `instrument="timsTOF"`, `allow_tf32=False`) using
Graphormer-deduplicated multi-energy batching (`prepare_dedup` + `unique_graphormer`),
merges via exact `ENVEDA_MERGE_WEIGHTS = ((20.0, 0.507), (40.0, 0.331), (60.0, 0.162))`,
and stores compact top-K (`K=100`) peaks per unique `ik14` in resumable Parquet shards.

Safety & Colab discipline:
  - Zero `pipeline.results.*` or `legacy-pipeline` imports (offline-safe).
  - `--workers 1` in-process featurization (never returns `torch.Tensor` across
    `ProcessPoolExecutor` -> zero `BrokenProcessPool` risk on Colab).
  - Unbiased chunk-0 CU/time watchdog (`APPROX_CU_PER_HR` from `pipeline/colab_client.py`)
    plus continuous per-chunk wall-clock guard.
  - Early SIGINT/SIGTERM handler flushing clean abort manifest + exit code 2.
  - Atomic chunk writes (`.tmp` -> `os.replace`) for resumable shard skipping.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
from typing import Any, Sequence
import warnings

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from pipeline.colab_client import APPROX_CU_PER_HR
from pipeline.glacier import merge_rows, strongest
from pipeline.glacier.timstof import (
    TrainableGLACIER,
    features_of,
    load_checkpoint,
    prepare_dedup,
    simulable_smiles,
    to_device,
    validate_batch_indices,
)
from pipeline.isomer_rank.simulated import ENVEDA_MERGE_WEIGHTS, merge_energy_spectra

SCHEMA_VERSION = "coconut_glacier_parents/v1"
DEFAULT_TOP_K_PEAKS = 100
DEFAULT_CHUNK_SIZE = 2500
DEFAULT_BATCH_SIZE = 128

OUT_ARROW_SCHEMA = pa.schema([
    ("ik14", pa.string()),
    ("smiles", pa.string()),
    ("formula", pa.string()),
    ("formula_key", pa.uint64()),
    ("exact_mass", pa.float64()),
    ("polarity", pa.string()),
    ("mz", pa.list_(pa.float32())),
    ("inten", pa.list_(pa.float32())),
])

_INTERRUPTED = False


def _signal_handler(signum: int, _frame: Any) -> None:
    global _INTERRUPTED
    _INTERRUPTED = True
    print(f"[simulate_coconut_parents] Caught signal {signum}; will flush and abort cleanly.", flush=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_parquet(path: Path, table: pa.Table) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)


def select_shard_indices(n_total: int, shard_idx: int, num_shards: int) -> np.ndarray:
    """Deterministic strided shard assignment for balanced mass/size load across GPUs."""
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    if not (0 <= shard_idx < num_shards):
        raise ValueError(f"shard_idx must be in [0, {num_shards}), got {shard_idx}")
    return np.arange(shard_idx, n_total, num_shards, dtype=np.int64)


def compact_merge204060(
    energy_spectra: Sequence[tuple[np.ndarray, np.ndarray, float]],
    *,
    top_k: int = DEFAULT_TOP_K_PEAKS,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge `[20, 40, 60]` eV spectra with `ENVEDA_MERGE_WEIGHTS`, keep top-K peaks sorted by m/z,
    and normalize intensities to base peak = 1.0 (float32)."""
    mz, it = merge_energy_spectra(list(energy_spectra))
    if len(mz) == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    mz_k, it_k = strongest(mz, it)
    if len(mz_k) > int(top_k):
        o = np.sort(np.argsort(-it_k, kind="stable")[: int(top_k)])
        mz_k, it_k = mz_k[o], it_k[o]
    if len(mz_k) == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    ord_i = np.argsort(mz_k, kind="mergesort")
    mz_k = np.asarray(mz_k[ord_i], dtype=np.float32)
    it_k = np.asarray(it_k[ord_i], dtype=np.float64)
    mx = float(it_k.max())
    if np.isfinite(mx) and mx > 0.0:
        it_k = it_k / mx
    return mz_k, it_k.astype(np.float32)


def effective_mol_step(base_mol_step: int, max_atoms: int) -> int:
    """Downscale unique-molecule batch size for heavy molecules (matches simulated.py OOM guard)."""
    if base_mol_step <= 1:
        return 1
    if max_atoms > 75:
        return max(1, base_mol_step // 4)
    if max_atoms > 60:
        return max(1, base_mol_step // 2)
    return base_mol_step


def simulate_batch_merge204060(
    model: TrainableGLACIER,
    smiles_list: Sequence[str],
    *,
    adduct: str = "[M+H]+",
    instrument: str = "timsTOF",
    device: str = "cpu",
    batch_size: int = DEFAULT_BATCH_SIZE,
    top_k: int = DEFAULT_TOP_K_PEAKS,
    merge_weights: Sequence[tuple[float, float]] = ENVEDA_MERGE_WEIGHTS,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Simulate a list of SMILES at `[20, 40, 60]` eV using Graphormer-deduplicated batching
    and return compact `(mz_f32, inten_f32)` `merge204060` spectra in input order.

    Mathematically matches `simulate_timstof` + `merge_energy_spectra` + `strongest`
    to `> 0.9999` cosine parity (exact bit-for-bit at `batch_size=1` with `allow_tf32=False`).
    Dynamically downscales batch size for heavy molecules (`>60` atoms `//2`, `>75` atoms `//4`)
    to prevent GPU OOM on 75-83 atom natural products.
    """
    n_in = len(smiles_list)
    if n_in == 0:
        return []
    model.eval()

    max_deg = int(model.root_module.graph_node_feature.degree_encoder.num_embeddings)
    upper, nbins = float(model.upper_limit), int(model.num_bins)
    per = model.shifts * model.output_size
    inten_insts = getattr(model, "inten_instruments", ())
    n_e = len(merge_weights)

    # In-process featurization (--workers 1: zero multiprocessing Tensor IPC!)
    valid_items: list[tuple[int, int, str, dict[str, Any]]] = []
    for i, smi in enumerate(smiles_list):
        csmi = simulable_smiles(smi, adduct=adduct, max_degree=max_deg)
        if csmi is None:
            continue
        try:
            feat = features_of(csmi)
        except Exception:
            continue
        n_atoms = int(feat["masses"].shape[0])
        valid_items.append((n_atoms, i, csmi, feat))

    # Sort by (n_atoms, smiles) for minimal padding waste while keeping deterministic order
    valid_items.sort(key=lambda x: (x[0], x[2], x[1]))

    results: list[tuple[np.ndarray, np.ndarray]] = [
        (np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)) for _ in range(n_in)
    ]

    # Each molecule expands to `n_e` (3) energy rows, so base unique-molecule step is `batch_size // n_e`
    # (or 1 when batch_size <= 1 for exact bit-for-bit shard invariance).
    base_mol_step = 1 if batch_size <= 1 else max(1, int(batch_size) // max(1, n_e))
    pos = 0
    n_valid = len(valid_items)

    while pos < n_valid:
        # Dynamic heavy-atom OOM guard: check max_atoms in prospective slice (sorted ascending by n_atoms)
        end_cand = min(n_valid, pos + base_mol_step)
        max_atoms = valid_items[end_cand - 1][0]
        step = effective_mol_step(base_mol_step, max_atoms)
        group = valid_items[pos : min(n_valid, pos + step)]
        pos += len(group)

        unique_feats = [g[3] for g in group]
        mol_idx: list[int] = []
        energies: list[float] = []
        adducts: list[str] = []
        instruments: list[str] = []
        for u_i in range(len(group)):
            for ev, _w in merge_weights:
                mol_idx.append(u_i)
                energies.append(float(ev))
                adducts.append(adduct)
                instruments.append(instrument)

        cpu_batch = prepare_dedup(unique_feats, mol_idx, energies, adducts, instruments, inten_insts)
        validate_batch_indices(cpu_batch, model)
        batch = to_device(cpu_batch, device)

        with torch.inference_mode(), warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*nested tensors is in prototype.*")
            pred = model.forward(
                batch["graphormer"],
                batch["num_atoms"],
                batch["adducts"],
                batch["collision_engs"],
                root_form_vecs=batch["root_form_vecs"],
                masses=batch["masses"],
                adduct_mass_shifts=batch["adduct_mass_shifts"],
                atom_form_vecs=batch["atom_form_vecs"],
                adj_matrices=batch["adj_matrices"],
                atom_hs=batch["atom_hs"],
                total_hs=batch["total_hs"],
                instruments=batch["instruments"],
                inten_instruments=batch.get("inten_instruments"),
                is_timstof=batch.get("is_timstof"),
                unique_graphormer=batch.get("unique_graphormer"),
                mol_idx=batch.get("mol_idx"),
            )
            output = pred["inten_pred_end_to_end"]["output"]
            frag_counts = pred["frags_pred"]["fragment_count"]

        for u_i, (_nat, orig_idx, _csmi, _feat) in enumerate(group):
            parts: list[tuple[np.ndarray, np.ndarray, float]] = []
            for e_j, (_ev, w) in enumerate(merge_weights):
                row_i = u_i * n_e + e_j
                n_frags = int(frag_counts[row_i].item())
                spec = output[row_i, : n_frags * per, :].detach().cpu().numpy().astype(np.float64)
                mz_e, it_e = merge_rows(spec[:, 0], spec[:, 1], upper, nbins)
                parts.append((mz_e, it_e, float(w)))
            results[orig_idx] = compact_merge204060(parts, top_k=top_k)

        del cpu_batch, batch, pred, output, frag_counts, unique_feats, group

    del valid_items
    gc.collect()
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results


def merge_shard_parquets(shard_dirs: Sequence[Path], out_path: Path) -> dict[str, Any]:
    """Consolidate completed chunk Parquets across shards into one `ik14`-sorted Parquet file."""
    chunk_files: list[Path] = []
    for sd in shard_dirs:
        if sd.is_file() and sd.suffix == ".parquet":
            chunk_files.append(sd)
        elif sd.is_dir():
            chunk_files.extend(sorted(sd.rglob("chunk_*.parquet")))
    if not chunk_files:
        raise FileNotFoundError(f"No chunk_*.parquet files found under {list(shard_dirs)}")

    tables = [pq.read_table(p, schema=OUT_ARROW_SCHEMA) for p in chunk_files]
    combined = pa.concat_tables(tables)
    # Deterministic sort by (ik14, polarity) so 2-shard union == 1-shard output!
    ik_arr = combined.column("ik14").to_pylist()
    pol_arr = combined.column("polarity").to_pylist()
    order = sorted(range(len(ik_arr)), key=lambda i: (ik_arr[i], pol_arr[i]))
    sorted_tbl = combined.take(pa.array(order, type=pa.int64()))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_parquet(out_path, sorted_tbl)
    return {
        "path": str(out_path),
        "n_rows": int(sorted_tbl.num_rows),
        "n_chunks_merged": len(chunk_files),
        "size_bytes": int(out_path.stat().st_size),
        "sha256": _sha256_file(out_path),
    }


def run_shard(
    *,
    pool_path: Path,
    checkpoint_path: Path,
    out_dir: Path,
    polarity: str = "pos",
    shard_idx: int = 0,
    num_shards: int = 1,
    smiles_chunk_size: int = DEFAULT_CHUNK_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    top_k: int = DEFAULT_TOP_K_PEAKS,
    device: str = "cuda",
    gpu_type: str = "L4",
    max_shard_minutes: float = 115.0,
    max_total_cu: float = 45.0,
    expect_pool_sha256: str | None = None,
    max_rows: int | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    """Run one resumable shard of GLACIER v2 `merge204060` simulation over `coconut_unmeasured_pool.parquet`."""
    global _INTERRUPTED
    _INTERRUPTED = False

    if int(workers) != 1:
        raise ValueError(
            f"--workers must be 1 (in-process featurization; never return torch.Tensor across ProcessPoolExecutor), got {workers}"
        )
    if polarity not in ("pos", "neg"):
        raise ValueError(f"polarity must be 'pos' or 'neg', got {polarity!r}")

    # Register early SIGINT/SIGTERM handlers before loading checkpoint
    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    # Strict FP32 determinism (no TF32 drift)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    t_start = time.time()
    shard_dir = out_dir / f"shard_{shard_idx:02d}_of_{num_shards:02d}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = shard_dir / "manifest.json"

    try:
        if expect_pool_sha256:
            actual_sha = _sha256_file(pool_path)
            if actual_sha != expect_pool_sha256:
                raise ValueError(f"Pool SHA-256 mismatch: expected {expect_pool_sha256}, got {actual_sha}")

        tbl = pq.read_table(
            pool_path,
            columns=["ik14", "smiles", "formula", "formula_key", "exact_mass", "neg_simulable"],
        )
        if polarity == "neg":
            mask = tbl.column("neg_simulable").to_numpy(zero_copy_only=False).astype(bool)
            tbl = tbl.filter(pa.array(mask))
        if max_rows is not None and int(max_rows) < tbl.num_rows:
            tbl = tbl.slice(0, int(max_rows))

        n_pool = tbl.num_rows
        shard_rows = select_shard_indices(n_pool, shard_idx, num_shards)
        sub_tbl = tbl.take(pa.array(shard_rows, type=pa.int64()))
        n_shard = sub_tbl.num_rows

        ik14s = sub_tbl.column("ik14").to_pylist()
        smiles = sub_tbl.column("smiles").to_pylist()
        formulas = sub_tbl.column("formula").to_pylist()
        fkeys = sub_tbl.column("formula_key").to_numpy(zero_copy_only=False)
        masses = sub_tbl.column("exact_mass").to_numpy(zero_copy_only=False)

        adduct = "[M+H]+" if polarity == "pos" else "[M-H]-"
        resolved_device = device
        if resolved_device.startswith("cuda") and not torch.cuda.is_available():
            resolved_device = "cpu"

        model = load_checkpoint(checkpoint_path, threads=1, device=resolved_device)
        model.eval()
        cu_per_hr = float(APPROX_CU_PER_HR.get(gpu_type.upper(), APPROX_CU_PER_HR["L4"]))

        n_chunks = (n_shard + smiles_chunk_size - 1) // smiles_chunk_size if n_shard else 0
        n_done_mols = 0
        n_skipped_chunks = 0
        n_computed_mols = 0
        compute_sec_total = 0.0
        watchdog_report: dict[str, Any] | None = None
        status = "complete"
        abort_reason: str | None = None

        for ci in range(n_chunks):
            if _INTERRUPTED:
                status = "interrupted"
                abort_reason = "signal_interrupt"
                break

            c_path = shard_dir / f"chunk_{ci:04d}.parquet"
            lo = ci * smiles_chunk_size
            hi = min(n_shard, lo + smiles_chunk_size)
            c_len = hi - lo

            if c_path.is_file() and c_path.stat().st_size > 0:
                n_skipped_chunks += 1
                n_done_mols += c_len
                continue

            t_c0 = time.time()
            specs = simulate_batch_merge204060(
                model,
                smiles[lo:hi],
                adduct=adduct,
                instrument="timsTOF",
                device=resolved_device,
                batch_size=batch_size,
                top_k=top_k,
            )
            c_sec = max(1e-6, time.time() - t_c0)
            compute_sec_total += c_sec
            n_computed_mols += c_len
            n_done_mols += c_len

            c_tbl = pa.table(
                {
                    "ik14": pa.array(ik14s[lo:hi], type=pa.string()),
                    "smiles": pa.array(smiles[lo:hi], type=pa.string()),
                    "formula": pa.array(formulas[lo:hi], type=pa.string()),
                    "formula_key": pa.array(fkeys[lo:hi], type=pa.uint64()),
                    "exact_mass": pa.array(masses[lo:hi], type=pa.float64()),
                    "polarity": pa.array([polarity] * c_len, type=pa.string()),
                    "mz": pa.array([m.tolist() for m, _ in specs], type=pa.list_(pa.float32())),
                    "inten": pa.array([it.tolist() for _, it in specs], type=pa.list_(pa.float32())),
                },
                schema=OUT_ARROW_SCHEMA,
            )
            _atomic_write_parquet(c_path, c_tbl)
            del specs, c_tbl
            gc.collect()
            if str(resolved_device).startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Unbiased chunk-0 CU/time watchdog (fires on the first newly computed chunk)
            if watchdog_report is None:
                mps = c_len / c_sec
                proj_shard_sec = n_shard / max(1e-9, mps)
                proj_shard_min = proj_shard_sec / 60.0
                proj_total_cu = (proj_shard_sec / 3600.0) * num_shards * cu_per_hr
                watchdog_report = {
                    "chunk_idx": ci,
                    "chunk_mols": c_len,
                    "chunk_sec": round(c_sec, 2),
                    "measured_mols_per_sec": round(mps, 2),
                    "projected_shard_min": round(proj_shard_min, 2),
                    "projected_total_cu_all_shards": round(proj_total_cu, 2),
                    "max_shard_minutes": float(max_shard_minutes),
                    "max_total_cu": float(max_total_cu),
                    "gpu_type": gpu_type,
                    "cu_per_hr": cu_per_hr,
                }
                print(f"[watchdog] {json.dumps(watchdog_report)}", flush=True)
                if proj_shard_min > max_shard_minutes or proj_total_cu > max_total_cu:
                    status = "aborted_budget"
                    abort_reason = (
                        f"projected_shard_min={proj_shard_min:.1f} (cap {max_shard_minutes}) or "
                        f"projected_total_cu={proj_total_cu:.2f} (cap {max_total_cu})"
                    )
                    break

            # Continuous wall-clock guard
            elapsed_min = (time.time() - t_start) / 60.0
            if elapsed_min > max_shard_minutes and ci + 1 < n_chunks:
                status = "aborted_wallclock"
                abort_reason = f"elapsed_min={elapsed_min:.1f} exceeded max_shard_minutes={max_shard_minutes}"
                break

        elapsed_sec = time.time() - t_start
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "status": status,
            "abort_reason": abort_reason,
            "polarity": polarity,
            "adduct": adduct,
            "instrument": "timsTOF",
            "checkpoint": str(checkpoint_path),
            "pool_path": str(pool_path),
            "shard_idx": int(shard_idx),
            "num_shards": int(num_shards),
            "n_pool_eligible": int(n_pool),
            "n_shard_total": int(n_shard),
            "n_done_mols": int(n_done_mols),
            "n_computed_mols": int(n_computed_mols),
            "n_skipped_chunks": int(n_skipped_chunks),
            "batch_size": int(batch_size),
            "smiles_chunk_size": int(smiles_chunk_size),
            "top_k": int(top_k),
            "device": resolved_device,
            "elapsed_sec": round(elapsed_sec, 2),
            "measured_mols_per_sec": round(n_computed_mols / max(1e-6, compute_sec_total), 2) if n_computed_mols else 0.0,
            "estimated_shard_cu": round((elapsed_sec / 3600.0) * cu_per_hr, 4),
            "watchdog": watchdog_report,
        }
        _atomic_write_json(manifest_path, manifest)
        return manifest
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Sharded GLACIER v2 merge204060 simulator for unmeasured COCONUT 2.0 parents.")
    p.add_argument("--pool", type=Path, required=True, help="Path to coconut_unmeasured_pool.parquet")
    p.add_argument("--checkpoint", type=Path, required=True, help="Path to s3_arm3_v2.pt (pos) or s3_neg_v2.pt (neg)")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for shard chunks & manifest")
    p.add_argument("--polarity", choices=("pos", "neg"), default="pos")
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=12)
    p.add_argument("--smiles-chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--top-k", type=int, default=DEFAULT_TOP_K_PEAKS)
    p.add_argument("--workers", type=int, default=1, help="Must be 1 (in-process featurization; Colab-safe)")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--gpu-type", type=str, default="L4")
    p.add_argument("--max-shard-minutes", type=float, default=48.0)
    p.add_argument("--max-total-cu", type=float, default=45.0)
    p.add_argument("--expect-pool-sha256", type=str, default=None)
    p.add_argument("--max-rows", type=int, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    manifest = run_shard(
        pool_path=args.pool,
        checkpoint_path=args.checkpoint,
        out_dir=args.out_dir,
        polarity=args.polarity,
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
        smiles_chunk_size=args.smiles_chunk_size,
        batch_size=args.batch_size,
        top_k=args.top_k,
        device=args.device,
        gpu_type=args.gpu_type,
        max_shard_minutes=args.max_shard_minutes,
        max_total_cu=args.max_total_cu,
        expect_pool_sha256=args.expect_pool_sha256,
        max_rows=args.max_rows,
        workers=args.workers,
    )
    print(json.dumps(manifest, indent=2), flush=True)
    return 0 if manifest["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
