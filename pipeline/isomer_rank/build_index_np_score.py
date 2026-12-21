"""Build a row-aligned precomputed RDKit Contrib NP_Score array (`index_np_score.npy`) for the isomer index.

Reads `index.arrow` (90,476,057 rows) in memory-mapped parallel chunks, computes exact Ertl natural-product-likeness
(via `pipeline.isomer_rank.structure_prior._models()`, matching `structure_prior.one(s, sa=False)`), and saves:

  index_np_score.npy          (N,) float32 array aligned row-for-row with `index.arrow` (~361.9 MB)
  index_np_score.record.json  provenance, source index identity hashes, npy SHA-256, summary statistics, and timing

Usage:
  .venv/bin/python -I pipeline/isomer_rank/build_index_np_score.py [--index DIR] [--out PATH] [--processes 20]
        [--chunk-rows 20000] [--verify 5000]
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.ipc as ipc  # noqa: E402

from pipeline.formula_to_isomer import INDEX_DIR  # noqa: E402
from pipeline.formula_to_isomer.index import (  # noqa: E402
    INDEX_FILE,
    KEYS_FILE,
    RECORD_FILE,
    STARTS_FILE,
    git_commit,
)
from pipeline.isomer_rank import structure_prior  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

DEFAULT_FILENAME = "index_np_score.npy"
DEFAULT_OUT = OUT / "formula_to_isomer" / "index" / DEFAULT_FILENAME
DEFAULT_PROCESSES = 20
DEFAULT_CHUNK_ROWS = 20_000
LOG_STEP_ROWS = 10_000_000

_WORKER_MM = None
_WORKER_READER = None
_WORKER_SMILES_IDX: int = -1
_WORKER_CHEM = None
_WORKER_NPSCORER = None
_WORKER_MODEL = None


def record_path(npy_path: Path | str) -> Path:
    """Return the companion `.record.json` path beside an `index_np_score.npy` file."""
    p = Path(npy_path)
    return p.with_name(f"{p.stem}.record.json")


def sha256(path: Path | str) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _resolve_index_arrow(index_path: Path | str) -> tuple[Path, Path]:
    """Return `(index_dir, index_arrow_path)` from either an index directory or an `index.arrow` path."""
    p = Path(index_path)
    if p.is_file():
        return p.parent, p
    arrow = p / INDEX_FILE
    if not arrow.is_file():
        raise FileNotFoundError(f"{arrow} does not exist")
    return p, arrow


def _resolve_out_npy(out_path: Path | str | None) -> Path:
    if out_path is None:
        return DEFAULT_OUT
    p = Path(out_path)
    if p.suffix.lower() == ".npy":
        return p
    return p / DEFAULT_FILENAME


def _worker_init(index_arrow_path: str) -> None:
    global _WORKER_MM, _WORKER_READER, _WORKER_SMILES_IDX, _WORKER_CHEM, _WORKER_NPSCORER, _WORKER_MODEL
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    (npscorer, model), _ = structure_prior._models()
    mm = pa.memory_map(index_arrow_path, "r")
    reader = ipc.open_file(mm)
    names = reader.schema.names
    if "smiles" not in names:
        raise ValueError(f"{index_arrow_path}: missing 'smiles' column (found {names})")
    _WORKER_MM = mm
    _WORKER_READER = reader
    _WORKER_SMILES_IDX = names.index("smiles")
    _WORKER_CHEM = Chem
    _WORKER_NPSCORER = npscorer
    _WORKER_MODEL = model


def _score_smiles_chunk(smiles: list[str | None], chem, npscorer, model) -> np.ndarray:
    """Exact float32 NP_Score for a list of SMILES, matching `structure_prior.one(s, sa=False)[0]`."""
    n = len(smiles)
    out = np.empty(n, dtype=np.float32)
    mol_from_smiles = chem.MolFromSmiles
    score_mol = npscorer.scoreMol
    nan32 = np.float32(np.nan)
    for i, s in enumerate(smiles):
        mol = mol_from_smiles(s) if isinstance(s, str) and s else None
        if mol is None or mol.GetNumAtoms() == 0:
            out[i] = nan32
            continue
        try:
            out[i] = np.float32(float(score_mol(mol, model)))
        except Exception:
            out[i] = nan32
    return out


def _score_slice_worker(task: tuple[int, int, int, int]) -> tuple[int, np.ndarray]:
    batch_idx, start, stop, global_offset = task
    batch = _WORKER_READER.get_batch(batch_idx)
    smiles = batch.column(_WORKER_SMILES_IDX).slice(start, stop - start).to_pylist()
    vals = _score_smiles_chunk(smiles, _WORKER_CHEM, _WORKER_NPSCORER, _WORKER_MODEL)
    return global_offset, vals


def _enumerate_chunks(arrow_path: Path, chunk_rows: int) -> tuple[int, list[tuple[int, int, int, int]]]:
    chunk_rows = max(1, int(chunk_rows))
    tasks: list[tuple[int, int, int, int]] = []
    offset = 0
    with pa.memory_map(str(arrow_path), "r") as mm:
        reader = ipc.open_file(mm)
        if "smiles" not in reader.schema.names:
            raise ValueError(f"{arrow_path}: missing 'smiles' column (found {reader.schema.names})")
        for bi in range(reader.num_record_batches):
            n = reader.get_batch(bi).num_rows
            for start in range(0, n, chunk_rows):
                stop = min(start + chunk_rows, n)
                tasks.append((bi, start, stop, offset + start))
            offset += n
    return offset, tasks


def _write_json_atomic(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(data, indent=1) + "\n")
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _default_log(msg: str) -> None:
    print(msg, flush=True)


def build(
    index_path: Path | str = INDEX_DIR,
    out_path: Path | str | None = None,
    processes: int = DEFAULT_PROCESSES,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    log=_default_log,
) -> dict:
    """Compute row-aligned float32 NP_Score for every row of `index.arrow` and write `.npy` + `.record.json`."""
    t0 = time.time()
    index_dir, arrow_path = _resolve_index_arrow(index_path)
    npy_path = _resolve_out_npy(out_path)
    rec_path = record_path(npy_path)

    # Guard against accidentally writing into the shared main checkout's build/ from a worktree.
    if INPUTS.resolve() != OUT.resolve() and npy_path.resolve().is_relative_to(INPUTS.resolve()):
        raise ValueError(f"refusing to write {npy_path} inside shared INPUTS ({INPUTS}); write inside worktree OUT ({OUT})")

    npy_path.parent.mkdir(parents=True, exist_ok=True)
    processes = max(1, int(processes))
    total_rows, tasks = _enumerate_chunks(arrow_path, chunk_rows)
    log(
        f"build_index_np_score: {arrow_path} ({total_rows:,} rows, {len(tasks):,} chunks of <= {int(chunk_rows):,}, "
        f"{processes} worker(s)) -> {npy_path}"
    )

    scores = np.empty(total_rows, dtype=np.float32)
    done_rows = 0
    next_log = LOG_STEP_ROWS

    if total_rows > 0:
        if processes == 1 or len(tasks) == 1:
            from rdkit import Chem, RDLogger

            RDLogger.DisableLog("rdApp.*")
            (npscorer, model), _ = structure_prior._models()
            with pa.memory_map(str(arrow_path), "r") as mm:
                reader = ipc.open_file(mm)
                smiles_idx = reader.schema.names.index("smiles")
                for bi, start, stop, global_offset in tasks:
                    smiles = reader.get_batch(bi).column(smiles_idx).slice(start, stop - start).to_pylist()
                    vals = _score_smiles_chunk(smiles, Chem, npscorer, model)
                    scores[global_offset : global_offset + len(vals)] = vals
                    done_rows += len(vals)
                    while done_rows >= next_log:
                        elapsed = time.time() - t0
                        rate = done_rows / max(elapsed, 1e-6)
                        eta = (total_rows - done_rows) / max(rate, 1e-6)
                        log(
                            f"  progress: {done_rows:,}/{total_rows:,} ({100.0 * done_rows / total_rows:.1f}%) "
                            f"in {elapsed:.1f} s ({rate:,.0f} rows/s, ETA {eta / 60:.1f} min)"
                        )
                        next_log += LOG_STEP_ROWS
        else:
            # Dispatch heaviest molecules (higher formula keys / later batches) first to avoid straggler tails.
            ordered_tasks = list(reversed(tasks))
            max_pending = max(processes * 4, 16)
            task_iter = iter(ordered_tasks)
            pending = set()
            with ProcessPoolExecutor(
                max_workers=processes,
                mp_context=mp.get_context("spawn"),
                initializer=_worker_init,
                initargs=(str(arrow_path),),
            ) as ex:
                for _ in range(min(max_pending, len(ordered_tasks))):
                    pending.add(ex.submit(_score_slice_worker, next(task_iter)))
                while pending:
                    completed, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for fut in completed:
                        global_offset, vals = fut.result()
                        scores[global_offset : global_offset + len(vals)] = vals
                        done_rows += len(vals)
                        try:
                            nxt = next(task_iter)
                        except StopIteration:
                            nxt = None
                        if nxt is not None:
                            pending.add(ex.submit(_score_slice_worker, nxt))
                    while done_rows >= next_log:
                        elapsed = time.time() - t0
                        rate = done_rows / max(elapsed, 1e-6)
                        eta = (total_rows - done_rows) / max(rate, 1e-6)
                        log(
                            f"  progress: {done_rows:,}/{total_rows:,} ({100.0 * done_rows / total_rows:.1f}%) "
                            f"in {elapsed:.1f} s ({rate:,.0f} rows/s, ETA {eta / 60:.1f} min)"
                        )
                        next_log += LOG_STEP_ROWS

    if done_rows != total_rows:
        raise RuntimeError(f"row count mismatch while building {npy_path}: scored {done_rows:,} != {total_rows:,}")

    # Write atomically so a failed run never leaves a partial .npy file.
    tmp_npy = npy_path.with_name(npy_path.name + ".tmp")
    try:
        with open(tmp_npy, "wb") as f:
            np.save(f, scores)
        os.replace(tmp_npy, npy_path)
    except Exception:
        tmp_npy.unlink(missing_ok=True)
        raise

    finite_mask = np.isfinite(scores)
    n_finite = int(finite_mask.sum())
    n_nan = int(total_rows - n_finite)
    if n_finite > 0:
        finite_vals = scores[finite_mask]
        v_min = float(np.min(finite_vals))
        v_max = float(np.max(finite_vals))
        v_mean = float(np.mean(finite_vals, dtype=np.float64))
    else:
        v_min, v_max, v_mean = None, None, None

    idx_rec_file = index_dir / RECORD_FILE
    keys_file = index_dir / KEYS_FILE
    starts_file = index_dir / STARTS_FILE

    import rdkit

    elapsed = round(time.time() - t0, 2)
    npy_hash = sha256(npy_path)
    record = {
        "file": npy_path.name,
        "source_index_path": str(arrow_path),
        "source_index_rows": int(total_rows),
        "source_index_bytes": int(arrow_path.stat().st_size),
        "source_index_record_sha256": sha256(idx_rec_file) if idx_rec_file.is_file() else None,
        "source_formula_keys_sha256": sha256(keys_file) if keys_file.is_file() else None,
        "source_formula_starts_sha256": sha256(starts_file) if starts_file.is_file() else None,
        "npy_sha256": npy_hash,
        "npy_bytes": int(npy_path.stat().st_size),
        "dtype": "float32",
        "n_finite": n_finite,
        "n_nan": n_nan,
        "min": v_min,
        "max": v_max,
        "mean": v_mean,
        "seconds": elapsed,
        "processes": int(processes),
        "chunk_rows": int(chunk_rows),
        "rdkit_version": rdkit.__version__,
        "git_commit": git_commit(),
    }

    _write_json_atomic(rec_path, record)

    log(
        f"wrote {npy_path} ({record['npy_bytes'] / 1e6:.2f} MB, sha256={npy_hash[:16]}...): "
        f"{total_rows:,} rows ({n_finite:,} finite, {n_nan:,} NaN; min={v_min}, max={v_max}, mean={v_mean}) in {elapsed:.1f} s"
    )
    return record


def verify_sample(
    index_path: Path | str,
    npy_path: Path | str,
    n_sample: int = 5000,
    seed: int = 0,
    processes: int = 1,
    log=_default_log,
) -> dict:
    """Verify `npy_path` against on-the-fly `structure_prior.columns()` on a deterministic random sample across `index.arrow`."""
    _, arrow_path = _resolve_index_arrow(index_path)
    npy_path = Path(npy_path)
    arr = np.load(npy_path, mmap_mode="r", allow_pickle=False)
    if not isinstance(arr, np.ndarray) or arr.ndim != 1 or arr.dtype != np.float32:
        raise ValueError(
            f"{npy_path}: expected 1D float32 numpy array, got type={type(arr).__name__} "
            f"shape={getattr(arr, 'shape', None)} dtype={getattr(arr, 'dtype', None)}"
        )
    total_rows = int(len(arr))
    with pa.memory_map(str(arrow_path), "r") as mm:
        reader = ipc.open_file(mm)
        arrow_rows = sum(reader.get_batch(bi).num_rows for bi in range(reader.num_record_batches))
    if arrow_rows != total_rows:
        raise ValueError(f"{npy_path}: row count mismatch ({total_rows:,} rows != {arrow_rows:,} rows in {arrow_path})")
    if total_rows == 0 or n_sample <= 0:
        return {
            "n_sample": 0,
            "seed": int(seed),
            "nan_exact": True,
            "bit_exact_f32": True,
            "max_abs_diff_f32": 0.0,
            "max_abs_diff_f64": 0.0,
        }

    k = min(int(n_sample), total_rows)
    rng = np.random.default_rng(int(seed))
    sample_idx = np.sort(rng.choice(total_rows, size=k, replace=False)).astype(np.int64)

    # Read only the sampled SMILES directly by batch offset (minimal memory & I/O).
    smiles: list[str | None] = []
    with pa.memory_map(str(arrow_path), "r") as mm:
        reader = ipc.open_file(mm)
        smiles_idx = reader.schema.names.index("smiles")
        offset = 0
        pos = 0
        for bi in range(reader.num_record_batches):
            batch = reader.get_batch(bi)
            n = batch.num_rows
            end = offset + n
            lo = pos
            while pos < k and sample_idx[pos] < end:
                pos += 1
            if pos > lo:
                local = pa.array(sample_idx[lo:pos] - offset, type=pa.int64())
                smiles.extend(batch.column(smiles_idx).take(local).to_pylist())
            offset = end
            if pos >= k:
                break

    got = np.asarray(arr[sample_idx], dtype=np.float32)
    ref_f64 = structure_prior.columns(smiles, processes=processes, sa=False)[:, 0]
    ref_f32 = ref_f64.astype(np.float32)

    nan_got = np.isnan(got)
    nan_ref = np.isnan(ref_f64)
    nan_exact = bool(np.array_equal(nan_got, nan_ref))
    ok = ~nan_ref
    max_diff_f32 = float(np.max(np.abs(got[ok] - ref_f32[ok]))) if ok.any() else 0.0
    max_diff_f64 = float(np.max(np.abs(got[ok].astype(np.float64) - ref_f64[ok]))) if ok.any() else 0.0
    bit_exact_f32 = bool(nan_exact and np.array_equal(got[ok], ref_f32[ok]))
    res = {
        "n_sample": k,
        "seed": int(seed),
        "nan_exact": nan_exact,
        "bit_exact_f32": bit_exact_f32,
        "max_abs_diff_f32": max_diff_f32,
        "max_abs_diff_f64": max_diff_f64,
    }
    log(
        f"verify_sample ({k:,} rows, seed={seed}): bit_exact_f32={bit_exact_f32}, "
        f"max_abs_diff_f32={max_diff_f32:.1e}, max_abs_diff_f64={max_diff_f64:.2e}, nan_exact={nan_exact}"
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--index", default=str(INDEX_DIR), help="isomer index directory or index.arrow path (default %(default)s)")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="output .npy path or directory (default %(default)s)")
    ap.add_argument("--processes", type=int, default=DEFAULT_PROCESSES, help="worker processes (default %(default)s)")
    ap.add_argument("--chunk-rows", type=int, default=DEFAULT_CHUNK_ROWS, help="rows per worker task (default %(default)s)")
    ap.add_argument("--verify", type=int, default=0, help="after building, verify against on-the-fly RDKit on N random rows (default 0)")
    ap.add_argument("--verify-seed", type=int, default=0, help="RNG seed for --verify sampling (default %(default)s)")
    a = ap.parse_args()
    rec = build(a.index, a.out, processes=a.processes, chunk_rows=a.chunk_rows)
    if a.verify > 0:
        npy_path = _resolve_out_npy(a.out)
        v = verify_sample(a.index, npy_path, n_sample=a.verify, seed=a.verify_seed, processes=max(1, min(int(a.processes), 8)))
        if not v["bit_exact_f32"] or v["max_abs_diff_f32"] != 0.0:
            raise SystemExit(f"verification failed: {v}")
        rec_p = record_path(npy_path)
        rec["verification"] = v
        _write_json_atomic(rec_p, rec)


if __name__ == "__main__":
    main()
