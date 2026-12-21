"""Runtime inference engine, store/cache manager, and GLACIER blender for ICEBERG 2.1.

Self-contained runtime module (ZERO imports from `pipeline.results.*`, ZERO DGL/PyG/torch_scatter
dependencies — safe to bundle directly into Kaggle offline `code.zip`):
  1. Natively supports ALL 8+ competition adducts (`[M+H]+`, `[M+Na]+`, `[M+K]+`, `[M+NH4]+`,
     `[M-H2O+H]+`, `[M-H]-`, `[M+CH2O2-H]-`, `[M+Cl]-`, `[M-H2O-H]-`, `[M-2H2O+H]+`, `[M]+`).
  2. Multi-GPU (`cuda:0`, `cuda:1` on Kaggle 2x T4) FP32 (`TF32 off`, `autocast off`) inference
     using per-device model replicas in `ThreadPoolExecutor` (safe in BOTH CLI scripts and Kaggle
     IPython notebooks, releasing GIL on CUDA kernels, freeing VRAM via `empty_cache()` in `finally:`).
  3. Pre-GPU `simulable_smiles` guard, heavy-atom size bucketing, shared-DAG multi-energy reuse
     (`predict_multi_energy_shared_dag`), single-SMILES fallback, and `max_raised_share` abort.
  4. Three zero-refit fusion modes into `scores["glacier"]`:
     - `backfill`: scores ONLY shortlisted molecules where GLACIER has no coverage (`[M+Na]+`/`[M+K]+`-only).
     - `ensemble`: blends `(1 - w) * glacier + w * (scale * iceberg)` across all adducts and fills
       `scale * iceberg` where GLACIER is absent (`NaN`).
     - `replace`: replaces `scores["glacier"]` on shortlisted rows with `scale * iceberg`.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import threading
import time
import uuid
from typing import Any

import numpy as np
import torch

from pipeline.iceberg import _chem as C
from pipeline.iceberg import _graph as G
from pipeline.iceberg._model import (
    IcebergJoint,
    MERGE_NUM_BINS,
    STORE_TOP,
    UPPER_LIMIT,
    load_checkpoint,
    merge_rows,
    strongest,
)
from pipeline.isomer_rank import simulated as sim_mod
from pipeline.paths import ICEBERG_TIMSTOF_STORE, INPUTS, OUT

ICEBERG_MODES: tuple[str, ...] = ("ensemble", "backfill", "replace")
ICEBERG_METRICS: tuple[str, ...] = ("hybrid", "cosine", "entropy")
ICEBERG_INSTRUMENTS: tuple[str, ...] = ("timsTOF", "Orbitrap", "QTOF", "auto")
ICEBERG_NULL_ENERGIES: tuple[str, ...] = ("35ev", "merge204060")

DEFAULT_ICEBERG_MODE = "ensemble"
DEFAULT_ICEBERG_WEIGHT = 0.35
DEFAULT_ICEBERG_SCALE = 1.0
DEFAULT_ICEBERG_INSTRUMENT = "timsTOF"
DEFAULT_ICEBERG_METRIC = "hybrid"
DEFAULT_ICEBERG_ENTROPY_WEIGHT = 0.5
DEFAULT_ICEBERG_MAX_NODES = 100

GPU_BATCH_SIZE = 32
CPU_BATCH_SIZE = 8
MAX_RAISED_SHARE = 0.01

# Shared read-only ICEBERG simulation stores under INPUTS (every shard carries parquet schema metadata `iceberg_sha256`)
DEFAULT_STORES: tuple[Path, ...] = (ICEBERG_TIMSTOF_STORE,)


def default_stores() -> list[Path]:
    """Shared read-only ICEBERG stores that exist; empty when PIPELINE_LOCAL_SIMULATIONS is off or on Kaggle."""
    if sim_mod.local_off() or os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return []
    return [d for d in DEFAULT_STORES if d.is_dir()]

# All canonical pipeline adducts natively supported by ICEBERG timsTOF
ICEBERG_ADDUCTS: frozenset[str] = frozenset(C.EXTENDED_ADDUCTS)


def file_sha256(path: str | Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _parse_finite_float(val: Any, name: str) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name} {val!r}: boolean is not allowed")
    try:
        out = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} {val!r}: must be a finite float") from exc
    if not np.isfinite(out):
        raise ValueError(f"{name} {val!r}: must be a finite float")
    return out


def validate_iceberg_params(
    *,
    mode: str = DEFAULT_ICEBERG_MODE,
    weight: float = DEFAULT_ICEBERG_WEIGHT,
    scale: float = DEFAULT_ICEBERG_SCALE,
    instrument: str = DEFAULT_ICEBERG_INSTRUMENT,
    metric: str = DEFAULT_ICEBERG_METRIC,
    entropy_weight: float = DEFAULT_ICEBERG_ENTROPY_WEIGHT,
    null_energy: str = "35ev",
    max_nodes: int = DEFAULT_ICEBERG_MAX_NODES,
) -> dict[str, Any]:
    if mode not in ICEBERG_MODES:
        raise ValueError(f"iceberg_mode {mode!r}: one of {ICEBERG_MODES}")
    w = _parse_finite_float(weight, "iceberg_weight")
    if not (0.0 < w <= 1.0):
        raise ValueError(f"iceberg_weight {weight!r}: must be a finite float in (0, 1]")
    sc = _parse_finite_float(scale, "iceberg_scale")
    if sc <= 0.0:
        raise ValueError(f"iceberg_scale {scale!r}: must be a finite float > 0")
    if instrument not in ICEBERG_INSTRUMENTS:
        raise ValueError(f"iceberg_instrument {instrument!r}: one of {ICEBERG_INSTRUMENTS}")
    if metric not in ICEBERG_METRICS:
        raise ValueError(f"iceberg_metric {metric!r}: one of {ICEBERG_METRICS}")
    ew = _parse_finite_float(entropy_weight, "iceberg_entropy_weight")
    if not (0.0 <= ew <= 1.0):
        raise ValueError(f"iceberg_entropy_weight {entropy_weight!r}: must be a finite float in [0, 1]")
    if null_energy not in ICEBERG_NULL_ENERGIES:
        raise ValueError(f"iceberg_null_energy {null_energy!r}: one of {ICEBERG_NULL_ENERGIES}")
    if isinstance(max_nodes, (bool, np.bool_)) or not isinstance(max_nodes, (int, np.integer)) or int(max_nodes) < 1:
        raise ValueError(f"iceberg_max_nodes {max_nodes!r}: integer >= 1")
    return {
        "mode": str(mode),
        "weight": w,
        "scale": sc,
        "instrument": str(instrument),
        "metric": str(metric),
        "entropy_weight": ew,
        "null_energy": str(null_energy),
        "max_nodes": int(max_nodes),
    }


def resolve_devices(device: str | None = "auto") -> list[str]:
    if device == "cpu":
        return ["cpu"]
    if device is None or device == "auto":
        if torch.cuda.is_available():
            n_gpu = int(torch.cuda.device_count())
            if n_gpu > 0:
                return [f"cuda:{i}" for i in range(n_gpu)]
        return ["cpu"]
    dev = str(device)
    if dev.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"ICEBERG scorer requested device={dev!r}, but CUDA is not available")
        n_gpu = int(torch.cuda.device_count())
        td = torch.device(dev)
        if n_gpu <= 0 or (td.index is not None and not (0 <= td.index < n_gpu)):
            raise RuntimeError(f"ICEBERG scorer requested device={dev!r}, but only {n_gpu} CUDA device(s) available")
        return [dev]
    return [dev]


def _empty_cuda_cache(devices: list[str]) -> None:
    if not torch.cuda.is_available():
        return
    for d in devices:
        if d.startswith("cuda"):
            with torch.cuda.device(torch.device(d)):
                torch.cuda.empty_cache()


# --------------------------------------------------------------------------------------------- query spectra


def peaks_of_iceberg(mz, it, precursor_mz, adduct: str) -> tuple[float, np.ndarray, np.ndarray] | None:
    """Preprocess one query spectrum for ICEBERG comparison (supports ALL 8+ adducts including [M+Na]+ and [M+K]+)."""
    if adduct not in ICEBERG_ADDUCTS or precursor_mz is None or not np.isfinite(precursor_mz) or mz is None or len(mz) == 0:
        return None
    mz_a = np.asarray(mz, dtype=np.float64)
    it_a = np.asarray(it, dtype=np.float64)
    ok = np.isfinite(mz_a) & np.isfinite(it_a) & (it_a > 0.0)
    mz_a, it_a = mz_a[ok], it_a[ok]
    if len(mz_a) == 0:
        return None
    o = np.argsort(mz_a, kind="stable")
    mz_a, it_a = mz_a[o], it_a[o] / it_a.max()
    cut = float(precursor_mz) - sim_mod.ION_LOSS.get(adduct, 0.0) - sim_mod.BELOW_PRECURSOR
    keep = (it_a >= sim_mod.FLOOR) & (mz_a <= cut)
    mz_a, it_a = mz_a[keep], it_a[keep]
    if len(mz_a) == 0:
        return None
    if len(mz_a) > sim_mod.MEASURED_TOP:
        top_o = np.sort(np.argsort(-it_a, kind="stable")[: sim_mod.MEASURED_TOP])
        mz_a, it_a = mz_a[top_o], it_a[top_o]
    w = np.sqrt(it_a)
    norm = float(np.linalg.norm(w))
    if norm <= 0.0:
        return None
    return cut, mz_a, w / norm


def query_spectra_iceberg(
    path: str | Path,
    molecules: list[str],
    *,
    energy_match: bool = False,
    null_energy: str = "35ev",
    merge_mode: str = "bpi",
    instrument: str = DEFAULT_ICEBERG_INSTRUMENT,
    allowed_mol_codes: set[int] | None = None,
) -> tuple[dict[int, list[tuple]], dict[str, Any]]:
    """Read comparable multi-adduct query spectra for ICEBERG scoring.

    Returns `{mol_code: [(cut, mmz, mw, adduct, inst, plan), ...]}` and counts dict.
    """
    import pyarrow.parquet as pq
    from clean.adducts import norm_adduct
    from clean.instruments import instrument_class

    schema_names = pq.read_schema(path).names
    cols = ["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    has_ce = "collision_energy_ev" in schema_names
    if has_ce:
        cols.append("collision_energy_ev")
    has_inst = instrument == "auto" and "instrument_type" in schema_names
    if has_inst:
        cols.append("instrument_type")

    target_mols = (
        [molecules[c] for c in sorted(allowed_mol_codes)]
        if allowed_mol_codes is not None
        else list(molecules)
    )
    t = pq.read_table(
        path,
        columns=cols,
        filters=[("molecule_id", "in", target_mols)] if target_mols else None,
    )
    pos = {m: i for i, m in enumerate(molecules)}
    out: dict[int, list[tuple]] = {}
    adduct_counts: dict[str, int] = {}
    counts: dict[str, Any] = {
        "rows": int(t.num_rows),
        "compared": 0,
        "unsupported_adduct": 0,
        "nothing_below_the_cut": 0,
        "has_collision_energy_col": has_ce,
    }
    ce_col = t.column("collision_energy_ev").to_pylist() if has_ce else [None] * t.num_rows
    inst_col = t.column("instrument_type").to_pylist() if has_inst else [None] * t.num_rows

    for m, raw_a, p, mz, it, ce, raw_inst in zip(
        *(t.column(c).to_pylist() for c in ("molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities")),
        ce_col,
        inst_col,
    ):
        mc = pos.get(m)
        if mc is None:
            continue
        if allowed_mol_codes is not None and mc not in allowed_mol_codes:
            continue
        a = norm_adduct(raw_a)
        if a not in ICEBERG_ADDUCTS:
            counts["unsupported_adduct"] += 1
            continue
        pk = peaks_of_iceberg(mz, it, p, a)
        if pk is None:
            counts["nothing_below_the_cut"] += 1
            continue
        plan = (
            sim_mod.resolve_energy_plan(ce, null_policy=null_energy, merge_mode=merge_mode)
            if energy_match
            else ((35.0, 1.0),)
        )
        if instrument == "auto":
            ic = instrument_class(str(raw_inst)) if raw_inst is not None else ""
            inst_use = ic if ic in ("Orbitrap", "QTOF", "timsTOF") else "timsTOF"
        else:
            inst_use = instrument
        counts["compared"] += 1
        adduct_counts[a] = adduct_counts.get(a, 0) + 1
        out.setdefault(mc, []).append((pk[0], pk[1], pk[2], a, inst_use, plan))

    counts["molecules_with_a_comparable_spectrum"] = len(out)
    counts["by_adduct"] = dict(sorted(adduct_counts.items()))
    return out, counts


# --------------------------------------------------------------------------------------------- store / cache I/O


def _setting_matches(
    md: dict[str, Any] | None,
    iceberg_sha256: str | None,
    adduct: str,
    energy: float,
    instrument: str,
    max_nodes: int,
    share_dag: bool = False,
) -> bool:
    """Verify parquet shard Arrow schema metadata against active checkpoint SHA-256 and simulation settings.

    Every ICEBERG shard written by `append_to_store` (and every shard in shared `INPUTS/iceberg_timstof/simulations`)
    carries `iceberg_sha256` in its Arrow schema metadata. When `iceberg_sha256` is supplied, any shard lacking
    `iceberg_sha256` or carrying a different SHA-256 is strictly rejected.
    """
    if iceberg_sha256:
        if not md:
            return False
        sha = md.get("iceberg_sha256")
        if not sha or sha != iceberg_sha256:
            return False
    elif not md:
        return True
    sa = md.get("adduct")
    if sa is not None and C.normalize_iceberg_adduct(sa) != C.normalize_iceberg_adduct(adduct):
        return False
    se = md.get("energy")
    if se is not None and abs(float(se) - float(energy)) > 1e-6:
        return False
    si = md.get("instrument")
    if si is not None and si != instrument:
        return False
    sm = md.get("max_nodes")
    if sm is not None and int(sm) != int(max_nodes):
        return False
    sd = md.get("share_dag")
    want_sd = "1" if share_dag else "0"
    if sd is not None:
        if str(sd) != want_sd:
            return False
    elif share_dag:
        return False
    return True


def _shard_setting(schema) -> dict[str, Any] | None:
    md = schema.metadata or {}
    if b"iceberg_sha256" not in md:
        return None
    dec = lambda k: (md.get(k) or b"").decode() or None  # noqa: E731
    return {
        "iceberg_sha256": dec(b"iceberg_sha256"),
        "adduct": dec(b"adduct"),
        "energy": dec(b"energy"),
        "instrument": dec(b"instrument"),
        "max_nodes": dec(b"max_nodes"),
        "share_dag": dec(b"share_dag"),
    }


def store_lookup(
    stores: list[Path] | tuple[Path, ...] | None,
    smiles: set[str],
    *,
    iceberg_sha256: str | None = None,
    adduct: str,
    energy: float,
    instrument: str,
    max_nodes: int = DEFAULT_ICEBERG_MAX_NODES,
    share_dag: bool = False,
    log=None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Lookup cached ICEBERG simulations `{smiles: (mz, intensity)}` matching checkpoint/adduct/energy/inst/max_nodes/share_dag."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    say = log or (lambda *a: None)
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    want = set(smiles)
    for d in stores or ():
        if not want:
            break
        d = Path(d)
        if not d.is_dir():
            continue
        parts, cols, skipped = [], [], 0
        for p in sorted(d.glob("part-*.parquet")):
            try:
                f = pq.ParquetFile(p)
                if not _setting_matches(
                    _shard_setting(f.schema_arrow), iceberg_sha256, adduct, energy, instrument, max_nodes, share_dag=share_dag
                ):
                    skipped += 1
                    continue
                cols.append(f.read(columns=["smiles"]).column("smiles").cast(pa.large_string()).combine_chunks())
                parts.append(p)
            except (OSError, pa.ArrowException) as exc:
                say(f"  ICEBERG: {p} unreadable ({type(exc).__name__}): skipped")
        if skipped:
            say(f"  ICEBERG: {skipped} shard(s) of {d} do not match active checkpoint/setting: skipped")
        if not parts:
            continue
        hit = pc.is_in(pa.chunked_array(cols, pa.large_string()), value_set=pa.array(list(want), pa.large_string()))
        hit_np = hit.to_numpy(zero_copy_only=False) if hasattr(hit, "to_numpy") else np.asarray(hit)
        start = 0
        for p, c in zip(parts, cols):
            h = hit_np[start : start + len(c)]
            start += len(c)
            if not h.any():
                continue
            try:
                t = pq.read_table(p, columns=["smiles", "mz", "intensity"]).filter(pa.array(h))
            except (OSError, pa.ArrowException) as exc:
                say(f"  ICEBERG: {p} payload unreadable ({type(exc).__name__}): skipped")
                continue
            sm = t.column("smiles").to_pylist()
            m_col = t.column("mz").combine_chunks()
            i_col = t.column("intensity").combine_chunks()
            om, vm = m_col.offsets.to_numpy(), m_col.values.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            oi, vi = i_col.offsets.to_numpy(), i_col.values.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            for idx, x in enumerate(sm):
                if x in want:
                    out[x] = (vm[om[idx] : om[idx + 1]], vi[oi[idx] : oi[idx + 1]])
                    want.discard(x)
    return out


def append_to_store(
    directory: str | Path,
    rows: list[tuple[str, str | None, np.ndarray, np.ndarray, int, str]],
    *,
    iceberg_sha256: str,
    adduct: str,
    energy: float,
    instrument: str,
    max_nodes: int,
    share_dag: bool = False,
) -> Path | None:
    """Atomically append non-error ICEBERG simulations to a parquet shard."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    good = [r for r in rows if not r[5]]
    if not good:
        return None
    directory = Path(directory)
    if INPUTS.resolve() != OUT.resolve() and directory.resolve().is_relative_to(INPUTS.resolve()):
        raise PermissionError(f"refusing to write ICEBERG cache inside shared read-only INPUTS: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    t = pa.table(
        {
            "smiles": pa.array([r[0] for r in good], pa.string()),
            "iceberg_smiles": pa.array([r[1] for r in good], pa.string()),
            "adduct": pa.array([adduct] * len(good), pa.string()),
            "energy": pa.array([float(energy)] * len(good), pa.float64()),
            "instrument": pa.array([instrument] * len(good), pa.string()),
            "mz": pa.array([np.asarray(r[2], np.float64) for r in good], pa.list_(pa.float64())),
            "intensity": pa.array([np.asarray(r[3], np.float64) for r in good], pa.list_(pa.float64())),
            "peaks_merged": pa.array([int(r[4]) for r in good], pa.int32()),
            "error": pa.array([""] * len(good), pa.string()),
        }
    )
    t = t.replace_schema_metadata(
        {
            "iceberg_sha256": str(iceberg_sha256),
            "adduct": str(adduct),
            "energy": str(float(energy)),
            "instrument": str(instrument),
            "max_nodes": str(int(max_nodes)),
            "share_dag": "1" if share_dag else "0",
            "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    )
    part = directory / f"part-i{time.strftime('%Y%m%d%H%M%S')}-{os.getpid()}-{uuid.uuid4().hex[:8]}.parquet"
    tmp = part.with_suffix(".parquet.tmp")
    pq.write_table(t, tmp, compression="zstd")
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    tmp.replace(part)
    return part


# --------------------------------------------------------------------------------------------- batched simulation


def _size_tier(natoms: int, base_batch: int) -> tuple[int, int]:
    base = max(1, int(base_batch))
    if natoms <= 45:
        return 0, base
    if natoms <= 65:
        return 1, min(base, max(4, base // 2))
    return 2, min(base, max(2, base // 4))


def _simulate_on_device(
    model: IcebergJoint,
    device: str,
    mol_jobs: list[tuple[str, list[tuple[str, float, str]]]],
    *,
    max_nodes: int,
    batch_size: int,
    share_dag: bool = False,
    mol_cache: dict[str, tuple[str | None, dict[str, Any] | None, G.BatchedGraph | None]] | None = None,
    mol_cache_lock: threading.Lock | None = None,
    log=None,
) -> list[tuple[tuple[str, float, str], tuple[str, str | None, np.ndarray, np.ndarray, int, str]]]:
    """Run size-bucketed, molecule-grouped ICEBERG simulation on one device (fp32, autocast off)."""
    dev = torch.device(device)
    is_cuda = dev.type == "cuda"
    ctx = torch.cuda.device(dev) if is_cuda else None
    if ctx is not None:
        ctx.__enter__()

    results: list[tuple[tuple[str, float, str], tuple[str, str | None, np.ndarray, np.ndarray, int, str]]] = []
    try:
        # Group by (canon_smiles, adduct, inst) -> sorted energies so we can share the DAG across energies
        canon_info: dict[str, dict[str, Any]] = {}
        canon_graph: dict[str, G.BatchedGraph] = {}
        group_energies: dict[tuple[str, str, str], set[float]] = {}
        group_raws: dict[tuple[str, tuple[str, float, str]], list[str]] = {}

        for raw_smi, settings in mol_jobs:
            if not settings:
                continue
            try:
                for st in settings:
                    C.normalize_iceberg_adduct(st[0])
                cached = None
                if mol_cache is not None:
                    if mol_cache_lock is not None:
                        with mol_cache_lock:
                            cached = mol_cache.get(raw_smi)
                    else:
                        cached = mol_cache.get(raw_smi)
                if cached is not None:
                    canon, info, gr = cached
                else:
                    canon = C.simulable_smiles(raw_smi)
                    if canon is None:
                        info, gr = None, None
                    elif canon in canon_info:
                        info, gr = canon_info[canon], canon_graph[canon]
                    else:
                        info = C.mol_atom_info(canon)
                        gr = G.featurize_mol_graph(
                            info, add_hs=model.gen.add_hs, embed_elem_group=model.gen.embed_elem_group
                        )
                    if mol_cache is not None:
                        if mol_cache_lock is not None:
                            with mol_cache_lock:
                                mol_cache[raw_smi] = (canon, info, gr)
                        else:
                            mol_cache[raw_smi] = (canon, info, gr)
                if canon is None:
                    for st in settings:
                        results.append((st, (raw_smi, None, np.zeros(0), np.zeros(0), 0, "")))
                    continue
                if canon not in canon_info:
                    assert info is not None and gr is not None
                    canon_info[canon] = info
                    canon_graph[canon] = gr
            except Exception as exc:  # noqa: BLE001
                err = f"{type(exc).__name__}: {exc}"[:300]
                for st in settings:
                    results.append((st, (raw_smi, None, np.zeros(0), np.zeros(0), 0, err)))
                continue

            for st in settings:
                ad, ev, inst = st
                group_energies.setdefault((canon, ad, inst), set()).add(float(ev))
                group_raws.setdefault((canon, st), []).append(raw_smi)

        # Sort groups by heavy-atom count for minimal padding waste
        ordered_groups = sorted(
            group_energies.keys(),
            key=lambda g: (canon_info[g[0]]["natoms"], g[0], g[1], g[2]),
        )

        buf: list[tuple[str, str, str, list[float]]] = []
        buf_jobs = 0
        cur_tier: int | None = None
        cur_bs = max(1, int(batch_size))
        t0, last_log, done_groups = time.monotonic(), time.monotonic(), 0

        def _flush() -> None:
            nonlocal done_groups, last_log, buf_jobs
            if not buf:
                return
            infos_b = [canon_info[x[0]] for x in buf]
            graphs_b = [canon_graph[x[0]] for x in buf]
            adds_b = [x[1] for x in buf]
            insts_b = [x[2] for x in buf]
            evs_b = [x[3] for x in buf]
            use_shared = bool(share_dag)
            try:
                with torch.inference_mode(), torch.autocast(device_type=dev.type, enabled=False):
                    if use_shared:
                        grouped_out = model.predict_multi_energy_shared_dag(
                            infos_b, adds_b, insts_b, evs_b,
                            dag_energy=35.0, max_nodes=max_nodes, device=dev, root_graphs_cpu=graphs_b,
                        )
                    else:
                        flat_infos, flat_graphs, flat_ev, flat_ad, flat_in = [], [], [], [], []
                        for inf, gr, ad, inst, es in zip(infos_b, graphs_b, adds_b, insts_b, evs_b):
                            for e in es:
                                flat_infos.append(inf)
                                flat_graphs.append(gr)
                                flat_ev.append(e)
                                flat_ad.append(ad)
                                flat_in.append(inst)
                        flat_out = model.predict_batch(
                            flat_infos, flat_ev, flat_ad, flat_in,
                            max_nodes=max_nodes, device=dev, root_graphs_cpu=flat_graphs,
                        )
                        grouped_out = []
                        pos = 0
                        for es in evs_b:
                            grouped_out.append(flat_out[pos : pos + len(es)])
                            pos += len(es)

                for (canon, ad, inst, es), preds_g in zip(buf, grouped_out):
                    for e, pr in zip(es, preds_g):
                        mz_m, it_m = merge_rows(pr["rows_mz"], pr["rows_intensity"], UPPER_LIMIT, MERGE_NUM_BINS)
                        mz_top, it_top = strongest(mz_m, it_m, STORE_TOP)
                        st = (ad, float(e), inst)
                        for raw_s in group_raws[(canon, st)]:
                            results.append((st, (raw_s, canon, mz_top, it_top, len(mz_m), "")))
            except Exception:  # noqa: BLE001  single-item fallback so one bad SMILES never fails a batch
                if is_cuda:
                    torch.cuda.empty_cache()
                for canon, ad, inst, es in buf:
                    for e in es:
                        st = (ad, float(e), inst)
                        try:
                            with torch.inference_mode(), torch.autocast(device_type=dev.type, enabled=False):
                                if use_shared:
                                    pr = model.predict_multi_energy_shared_dag(
                                        [canon_info[canon]], [ad], [inst], [[e]],
                                        dag_energy=35.0, max_nodes=max_nodes, device=dev, root_graphs_cpu=[canon_graph[canon]],
                                    )[0][0]
                                else:
                                    pr = model.predict_batch(
                                        [canon_info[canon]], [e], [ad], [inst],
                                        max_nodes=max_nodes, device=dev, root_graphs_cpu=[canon_graph[canon]],
                                    )[0]
                            mz_m, it_m = merge_rows(pr["rows_mz"], pr["rows_intensity"], UPPER_LIMIT, MERGE_NUM_BINS)
                            mz_top, it_top = strongest(mz_m, it_m, STORE_TOP)
                            for raw_s in group_raws[(canon, st)]:
                                results.append((st, (raw_s, canon, mz_top, it_top, len(mz_m), "")))
                        except Exception as exc1:  # noqa: BLE001
                            if is_cuda:
                                torch.cuda.empty_cache()
                            err = f"{type(exc1).__name__}: {exc1}"[:300]
                            for raw_s in group_raws[(canon, st)]:
                                results.append((st, (raw_s, None, np.zeros(0), np.zeros(0), 0, err)))
            done_groups += len(buf)
            buf.clear()
            buf_jobs = 0
            if log is not None and time.monotonic() - last_log > 60.0:
                el = time.monotonic() - t0
                log(f"    ICEBERG ({device}): {done_groups:,} / {len(ordered_groups):,} groups ({done_groups / max(el, 1e-6):.1f}/s)")
                last_log = time.monotonic()

        for canon, ad, inst in ordered_groups:
            es_all = sorted(group_energies[(canon, ad, inst)])
            tier, bs = _size_tier(canon_info[canon]["natoms"], batch_size)
            es_chunks = [es_all] if share_dag else [es_all[i : i + bs] for i in range(0, len(es_all), bs)]
            for es in es_chunks:
                n_jobs = 1 if share_dag else len(es)
                if buf and (tier != cur_tier or buf_jobs + n_jobs > cur_bs):
                    _flush()
                cur_tier, cur_bs = tier, bs
                buf.append((canon, ad, inst, es))
                buf_jobs += n_jobs
                if buf_jobs >= cur_bs:
                    _flush()
        _flush()
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)
    return results


def _can_spawn() -> bool:
    """True only when `multiprocessing` 'spawn' workers can safely import `__main__`.

    Returns False in IPython/Kaggle notebooks (`__main__.__file__` absent), `-c`, or `<stdin>`,
    where `get_context('spawn').Pool(...)` fails in an infinite respawn loop.
    """
    main_mod = sys.modules.get("__main__")
    main_file = getattr(main_mod, "__file__", None)
    return bool(isinstance(main_file, str) and main_file and os.path.isfile(main_file))


def _available_cpus() -> int:
    if hasattr(os, "sched_getaffinity"):
        try:
            return max(1, len(os.sched_getaffinity(0)))
        except OSError:
            pass
    return max(1, os.cpu_count() or 1)


_CPU_WORKER_STATE: dict[str, Any] = {}


def _init_cpu_worker(ckpt_str: str, max_nodes: int, batch_size: int, share_dag: bool) -> None:
    """Pool initializer for spawned single-thread CPU workers: pin threads=1 and load checkpoint once."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    model = load_checkpoint(ckpt_str, threads=1, device="cpu").eval()
    _CPU_WORKER_STATE.clear()
    _CPU_WORKER_STATE.update({
        "model": model,
        "max_nodes": int(max_nodes),
        "batch_size": int(batch_size),
        "share_dag": bool(share_dag),
    })


def _simulate_cpu_chunk(
    mol_jobs_chunk: list[tuple[str, list[tuple[str, float, str]]]],
) -> list[tuple[tuple[str, float, str], tuple[str, str | None, np.ndarray, np.ndarray, int, str]]]:
    """Run one dynamically scheduled molecule chunk inside an initialized 1-thread CPU worker."""
    return _simulate_on_device(
        _CPU_WORKER_STATE["model"],
        "cpu",
        mol_jobs_chunk,
        max_nodes=_CPU_WORKER_STATE["max_nodes"],
        batch_size=_CPU_WORKER_STATE["batch_size"],
        share_dag=_CPU_WORKER_STATE["share_dag"],
        mol_cache=None,
        mol_cache_lock=None,
        log=None,
    )


def _resolve_cpu_workers(n_unique_smis: int, processes: int | None) -> int:
    """Choose safe CPU worker count for ICEBERG sharding (`min(processes, max(1, len(unique_smis) // 8))`)."""
    req = min(16, _available_cpus()) if processes is None else max(1, int(processes))
    return min(req, max(1, n_unique_smis // 8))


def simulate_missing_multi(
    jobs_by_setting: dict[tuple[str, float, str], list[str]],
    checkpoint: str | Path,
    *,
    max_nodes: int = DEFAULT_ICEBERG_MAX_NODES,
    device: str = "auto",
    threads: int | None = None,
    processes: int | None = None,
    batch_size: int | None = None,
    caches: dict[tuple[str, float, str], Path | None] | None = None,
    max_raised_share: float = MAX_RAISED_SHARE,
    of_by_setting: dict[tuple[str, float, str], int] | None = None,
    share_dag: bool = False,
    mol_cache: dict[str, tuple[str | None, dict[str, Any] | None, G.BatchedGraph | None]] | None = None,
    log=print,
) -> tuple[dict[tuple[str, float, str], dict[str, tuple[np.ndarray, np.ndarray]]], dict[str, Any]]:
    """Run multi-setting ICEBERG simulation across 1+ CUDA GPUs (fp32, TF32 off) or sharded single-thread CPU workers."""
    t0 = time.monotonic()
    ckpt_path = Path(checkpoint)
    ckpt_sha = file_sha256(ckpt_path)
    devices = resolve_devices(device)
    is_gpu = devices[0].startswith("cuda")
    bs = int(batch_size) if batch_size is not None else (GPU_BATCH_SIZE if is_gpu else CPU_BATCH_SIZE)

    norm_jobs = {(str(k[0]), float(k[1]), str(k[2])): list(dict.fromkeys(v)) for k, v in jobs_by_setting.items() if v}
    total_jobs = sum(len(v) for v in norm_jobs.values())
    out_by_setting: dict[tuple[str, float, str], dict[str, tuple[np.ndarray, np.ndarray]]] = {
        (str(k[0]), float(k[1]), str(k[2])): {} for k in jobs_by_setting
    }
    if total_jobs == 0:
        return out_by_setting, {
            "simulated_here": 0, "unique_smiles": 0, "raised": 0, "empty": 0,
            "seconds": 0.0, "devices": devices, "workers": 1,
        }

    mol_to_settings: dict[str, list[tuple[str, float, str]]] = {}
    for k in sorted(norm_jobs):
        for s in norm_jobs[k]:
            mol_to_settings.setdefault(s, []).append(k)
    ordered_mols = sorted(mol_to_settings.items(), key=lambda kv: (len(kv[0]), kv[0]))

    use_devices = devices if (is_gpu and len(devices) > 1 and len(ordered_mols) >= 16) else [devices[0]]
    n_cpu_workers = 1 if is_gpu else _resolve_cpu_workers(len(ordered_mols), processes)
    use_cpu_mp = (not is_gpu) and (n_cpu_workers > 1) and _can_spawn() and (mol_cache is None)
    eff_workers = len(use_devices) if is_gpu else (n_cpu_workers if use_cpu_mp else 1)

    if is_gpu:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        eff_threads = None
    elif use_cpu_mp:
        eff_threads = 1
    else:
        # Cap single-process PyTorch CPU threads at 8 to prevent OpenMP barrier thrashing on 16–32+ vCPU hosts
        eff_threads = min(8, int(threads) if threads else _available_cpus(), _available_cpus())
        torch.set_num_threads(eff_threads)

    if use_cpu_mp:
        log(
            f"    ICEBERG CPU ({n_cpu_workers} x 1-thread workers): {total_jobs:,} jobs across {len(norm_jobs)} setting(s) "
            f"({len(ordered_mols):,} unique SMILES, max_nodes={max_nodes}, batch_size={bs}, fp32)"
        )
    else:
        log(
            f"    ICEBERG {'GPU' if is_gpu else 'CPU'}: {total_jobs:,} jobs across {len(norm_jobs)} setting(s) "
            f"({len(ordered_mols):,} unique SMILES, max_nodes={max_nodes}) on {', '.join(use_devices)} (fp32, TF32 off)"
        )

    models: list[IcebergJoint] = []
    all_res: list[list] = []
    cache_lock = threading.Lock() if (mol_cache is not None and len(use_devices) > 1) else None
    try:
        if use_cpu_mp:
            # Longest-Processing-Time (LPT) dynamic scheduling: dispatch largest SMILES first in small chunks
            # so slow high-atom molecules never cause static tail-straggler imbalance across workers.
            lpt_mols = list(reversed(ordered_mols))
            chunk_sz = max(1, min(4, len(lpt_mols) // (n_cpu_workers * 4)))
            chunks = [lpt_mols[i : i + chunk_sz] for i in range(0, len(lpt_mols), chunk_sz)]
            # Pin BLAS/OpenMP threads to 1 in spawned worker env BEFORE torch/numpy initialize in children
            thread_env_keys = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "TORCH_NUM_THREADS")
            saved_env = {k: os.environ.get(k) for k in thread_env_keys}
            try:
                for k in thread_env_keys:
                    os.environ[k] = "1"
                pool = get_context("spawn").Pool(
                    processes=n_cpu_workers,
                    initializer=_init_cpu_worker,
                    initargs=(str(ckpt_path), int(max_nodes), int(bs), bool(share_dag)),
                )
            finally:
                for k, prev in saved_env.items():
                    if prev is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = prev
            try:
                all_res = list(pool.imap_unordered(_simulate_cpu_chunk, chunks))
            except BaseException:
                pool.terminate()
                raise
            finally:
                pool.close()
                pool.join()
        else:
            base_cpu = load_checkpoint(ckpt_path, threads=eff_threads, device="cpu")
            if len(use_devices) == 1:
                m0 = base_cpu.to(use_devices[0]).eval()
                models.append(m0)
                all_res = [
                    _simulate_on_device(
                        m0, use_devices[0], ordered_mols,
                        max_nodes=max_nodes, batch_size=bs, share_dag=share_dag,
                        mol_cache=mol_cache, mol_cache_lock=cache_lock, log=log,
                    )
                ]
            else:
                import copy as _copy

                for d_i in use_devices:
                    m_i = _copy.deepcopy(base_cpu).to(d_i).eval()
                    models.append(m_i)
                del base_cpu
                shards = [ordered_mols[r :: len(use_devices)] for r in range(len(use_devices))]
                with ThreadPoolExecutor(max_workers=len(use_devices)) as ex:
                    futs = [
                        ex.submit(
                            _simulate_on_device, m_i, d_i, sh_i,
                            max_nodes=max_nodes, batch_size=bs, share_dag=share_dag,
                            mol_cache=mol_cache, mol_cache_lock=cache_lock, log=log,
                        )
                        for m_i, d_i, sh_i in zip(models, use_devices, shards)
                        if sh_i
                    ]
                    all_res = [fut.result() for fut in futs]
    finally:
        for m in models:
            del m
        models.clear()
        _empty_cuda_cache(use_devices)

    # Merge deterministically in exact input `norm_jobs[st]` order (independent of worker completion/sharding order)
    row_by_setting: dict[tuple[str, float, str], dict[str, tuple]] = {k: {} for k in norm_jobs}
    for part in all_res:
        for st, row in part:
            row_by_setting[st][row[0]] = row

    made_by_setting: dict[tuple[str, float, str], list] = {k: [] for k in norm_jobs}
    raised = 0
    empty = 0
    first_error: str | None = None
    for st in sorted(norm_jobs):
        st_rows = row_by_setting[st]
        for raw_s in norm_jobs[st]:
            row = st_rows[raw_s]
            _, _canon, mz, it, _merged, err = row
            out_by_setting[st][raw_s] = (mz, it)
            made_by_setting[st].append(row)
            if len(mz) == 0:
                empty += 1
            if err:
                raised += 1
                if first_error is None:
                    first_error = f"{raw_s}: {err}"[:400]

    cached = 0
    if caches:
        for st, rows_st in made_by_setting.items():
            cdir = caches.get(st)
            if cdir is not None:
                try:
                    p = append_to_store(
                        cdir, rows_st, iceberg_sha256=ckpt_sha,
                        adduct=st[0], energy=st[1], instrument=st[2], max_nodes=max_nodes, share_dag=share_dag,
                    )
                    if p is not None:
                        cached += sum(1 for r in rows_st if not r[5])
                except OSError as exc:
                    log(f"    ICEBERG: cache write to {cdir} failed ({type(exc).__name__}): continuing")

    of_total = sum(max((of_by_setting or {}).get(k, len(v)), len(v)) for k, v in norm_jobs.items())
    if raised and (raised == of_total or raised / max(of_total, 1) > max_raised_share):
        raise RuntimeError(
            f"ICEBERG: {raised:,} of {of_total:,} jobs raised ({raised / max(of_total, 1):.2%}, limit {max_raised_share:.0%}). "
            f"First error: {first_error}"
        )

    dt = round(time.monotonic() - t0, 2)
    counts = {
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "simulated_here": total_jobs,
        "unique_smiles": len(ordered_mols),
        "settings": len(norm_jobs),
        "empty": empty,
        "raised": raised,
        "first_error": first_error,
        "cached": cached,
        "devices": use_devices,
        "workers": eff_workers,
        "batch_size": bs,
        "max_nodes": int(max_nodes),
        "seconds": dt,
    }
    return out_by_setting, counts


# --------------------------------------------------------------------------------------------- shortlist scoring & blending


def _candidate_similarity(
    entries: list[tuple],
    smiles: str,
    sims_by_key: dict[tuple[str, float, str], dict[str, tuple[np.ndarray, np.ndarray]]],
    *,
    metric: str,
    entropy_weight: float,
) -> float:
    vals = []
    merged_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
    for cut, mmz, mw, ad, inst, plan in entries:
        if len(plan) == 1:
            ev = float(plan[0][0])
            smz, sit = sims_by_key[(ad, ev, inst)][smiles]
        else:
            mk = (ad, inst, plan)
            if mk not in merged_cache:
                parts = [(sims_by_key[(ad, float(ev), inst)][smiles][0], sims_by_key[(ad, float(ev), inst)][smiles][1], wt) for ev, wt in plan]
                merged_cache[mk] = sim_mod.merge_energy_spectra(parts)
            smz, sit = merged_cache[mk]
        vals.append(sim_mod.spectrum_similarity(cut, mmz, mw, smz, sit, metric=metric, entropy_weight=entropy_weight))
    return float(np.mean(vals)) if vals else float("nan")


def _adduct_dir_tag(adduct: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in adduct).strip("_")


def score_shortlist(
    checkpoint: str | Path,
    spectra_path: str | Path,
    molecules: list[str],
    mol: np.ndarray,
    short: np.ndarray,
    short_smiles: list[str] | np.ndarray,
    *,
    mode: str = DEFAULT_ICEBERG_MODE,
    glacier_scores: np.ndarray | None = None,
    instrument: str = DEFAULT_ICEBERG_INSTRUMENT,
    metric: str = DEFAULT_ICEBERG_METRIC,
    entropy_weight: float = DEFAULT_ICEBERG_ENTROPY_WEIGHT,
    energy_match: bool = False,
    null_energy: str = "35ev",
    merge_mode: str = "bpi",
    max_nodes: int = DEFAULT_ICEBERG_MAX_NODES,
    simulations: list[str | Path] | None = None,
    cache: str | Path | None = None,
    device: str = "auto",
    threads: int | None = None,
    processes: int | None = None,
    batch_size: int | None = None,
    log=print,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Score shortlisted rows with ICEBERG 2.1.

    Returns `(raw_scores, info)` where `raw_scores` has shape `(len(short),)` (`NaN` for molecules
    not scored or without a comparable spectrum).
    """
    t0 = time.monotonic()
    ckpt_path = Path(checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"{ckpt_path}: ICEBERG checkpoint does not exist")
    ckpt_sha = file_sha256(ckpt_path)

    short = np.asarray(short, dtype=np.int64)
    n_short = int(len(short))
    s_mol = np.asarray(mol, dtype=np.int64)[short] if n_short else np.zeros(0, dtype=np.int64)
    smis = ["" if s is None else str(s) for s in short_smiles]
    if len(smis) != n_short:
        raise ValueError(f"short_smiles length {len(smis)} != len(short) {n_short}")

    raw_out = np.full(n_short, np.nan, dtype=np.float64)
    if n_short == 0:
        return raw_out, {
            "checkpoint": str(ckpt_path),
            "checkpoint_sha256": ckpt_sha,
            "rows_scored": 0,
            "seconds": 0.0,
        }

    # In `backfill` mode, only query/simulate molecules where GLACIER produced NaN on the shortlist
    allowed_mols: set[int] | None = None
    if mode == "backfill" and glacier_scores is not None:
        g_sh = np.asarray(glacier_scores, dtype=np.float64)[short]
        missing_mask = ~np.isfinite(g_sh)
        allowed_mols = set(s_mol[missing_mask].tolist())
        if not allowed_mols:
            return raw_out, {
                "checkpoint": str(ckpt_path),
                "checkpoint_sha256": ckpt_sha,
                "mode": mode,
                "rows_scored": 0,
                "molecules_scored": 0,
                "spectra_counts": {"compared": 0, "molecules_with_a_comparable_spectrum": 0},
                "seconds": round(time.monotonic() - t0, 2),
            }

    q_spec, spec_counts = query_spectra_iceberg(
        spectra_path,
        molecules,
        energy_match=energy_match,
        null_energy=null_energy,
        merge_mode=merge_mode,
        instrument=instrument,
        allowed_mol_codes=allowed_mols,
    )
    if not q_spec:
        return raw_out, {
            "checkpoint": str(ckpt_path),
            "checkpoint_sha256": ckpt_sha,
            "mode": mode,
            "rows_scored": 0,
            "molecules_scored": 0,
            "spectra_counts": spec_counts,
            "seconds": round(time.monotonic() - t0, 2),
        }

    need_by_key: dict[tuple[str, float, str], set[str]] = {}
    row_indices: list[int] = []
    for idx_s, (mc, smi) in enumerate(zip(s_mol.tolist(), smis)):
        entries = q_spec.get(mc)
        if not entries:
            continue
        row_indices.append(idx_s)
        for _cut, _mmz, _mw, ad, inst_use, plan in entries:
            for ev, _wt in plan:
                need_by_key.setdefault((ad, float(ev), inst_use), set()).add(smi)

    store_dirs = default_stores() if simulations is None else [Path(d) for d in simulations]
    held_by_key: dict[tuple[str, float, str], dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    miss_by_key: dict[tuple[str, float, str], list[str]] = {}
    cache_dirs: dict[tuple[str, float, str], Path | None] = {}
    want_n: dict[tuple[str, float, str], int] = {}

    for k, want_set in sorted(need_by_key.items()):
        ad, ev, inst_use = k
        atag = _adduct_dir_tag(ad)
        etag = f"e{int(round(ev))}"
        k_cache = (Path(cache) / atag / inst_use / etag) if cache is not None else None
        read_roots = ([k_cache] if k_cache is not None else []) + store_dirs
        expanded = []
        for d in read_roots:
            for sub in (d / atag / inst_use / etag, d / atag / etag, d / etag, d):
                if sub.is_dir():
                    expanded.append(sub)
        expanded = list(dict.fromkeys(expanded))
        held = store_lookup(
            expanded, want_set, iceberg_sha256=ckpt_sha,
            adduct=ad, energy=ev, instrument=inst_use, max_nodes=max_nodes, log=log,
        )
        held_by_key[k] = held
        miss_by_key[k] = sorted(want_set - set(held))
        cache_dirs[k] = k_cache
        want_n[k] = len(want_set)

    made_by_key, sim_counts = simulate_missing_multi(
        miss_by_key,
        ckpt_path,
        max_nodes=max_nodes,
        device=device,
        threads=threads,
        processes=processes,
        batch_size=batch_size,
        caches=cache_dirs if cache is not None else None,
        of_by_setting=want_n,
        log=log,
    )
    sims_by_key = {k: {**held_by_key[k], **made_by_key.get(k, {})} for k in need_by_key}

    for idx_s in row_indices:
        mc = int(s_mol[idx_s])
        raw_out[idx_s] = _candidate_similarity(
            q_spec[mc], smis[idx_s], sims_by_key, metric=metric, entropy_weight=entropy_weight
        )

    dt = round(time.monotonic() - t0, 2)
    info = {
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "mode": mode,
        "instrument": instrument,
        "metric": metric,
        "entropy_weight": float(entropy_weight),
        "energy_match": bool(energy_match),
        "null_energy": null_energy,
        "max_nodes": int(max_nodes),
        "rows_scored": int(np.isfinite(raw_out).sum()),
        "molecules_scored": len({int(s_mol[i]) for i in row_indices if np.isfinite(raw_out[i])}),
        "from_stores": sum(len(v) for v in held_by_key.values()),
        "stores": [str(d) for d in store_dirs],
        "cache": None if cache is None else str(cache),
        "spectra_counts": spec_counts,
        "sim_counts": sim_counts,
        "seconds": dt,
    }
    log(
        f"  ICEBERG ({mode}, {metric}): scored {info['rows_scored']:,} shortlist rows across "
        f"{info['molecules_scored']:,} molecules in {dt} s"
    )
    return raw_out, info


def lookup_precomputed_scores(
    scores_path: str | Path,
    molecules: list[str],
    mol: np.ndarray,
    short: np.ndarray,
    short_keys: list[str],
    *,
    column: str | None = None,
    metric: str = DEFAULT_ICEBERG_METRIC,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Lookup precomputed ICEBERG scores (`iceberg_<metric>` or `iceberg_score`) for dev readings."""
    import pyarrow.parquet as pq

    t0 = time.monotonic()
    p = Path(scores_path)
    if not p.is_file():
        raise FileNotFoundError(f"{p}: precomputed ICEBERG scores parquet does not exist")
    schema_names = set(pq.read_schema(p).names)
    if column is not None:
        use_col = column
    elif f"iceberg_{metric}" in schema_names:
        use_col = f"iceberg_{metric}"
    elif "iceberg_score" in schema_names:
        use_col = "iceberg_score"
    else:
        raise ValueError(
            f"{p}: missing ICEBERG score column 'iceberg_{metric}' or 'iceberg_score' (found {sorted(schema_names)})"
        )
    if use_col not in schema_names:
        raise ValueError(f"{p}: requested column {use_col!r} not in schema {sorted(schema_names)}")
    tbl = pq.read_table(p, columns=["molecule_id", "key", use_col])
    lut: dict[tuple[str, str], float] = {}
    for m_id, k, val in zip(
        tbl.column("molecule_id").to_pylist(),
        tbl.column("key").to_pylist(),
        tbl.column(use_col).to_pylist(),
    ):
        if val is not None and np.isfinite(float(val)):
            lut[(str(m_id), str(k))] = float(val)

    short = np.asarray(short, dtype=np.int64)
    s_mol = np.asarray(mol, dtype=np.int64)[short]
    out = np.full(len(short), np.nan, dtype=np.float64)
    hits = 0
    for i, (mc, k) in enumerate(zip(s_mol.tolist(), short_keys)):
        v = lut.get((molecules[mc], str(k)))
        if v is not None:
            out[i] = v
            hits += 1
    info = {
        "path": str(p.resolve()),
        "sha256": file_sha256(p),
        "column": use_col,
        "metric": str(metric),
        "rows_scored": hits,
        "rows_total": int(len(short)),
        "seconds": round(time.monotonic() - t0, 2),
    }
    return out, info


def blend_with_glacier(
    glacier_scores: np.ndarray,
    short: np.ndarray,
    raw_iceberg: np.ndarray,
    *,
    mode: str = DEFAULT_ICEBERG_MODE,
    weight: float = DEFAULT_ICEBERG_WEIGHT,
    scale: float = DEFAULT_ICEBERG_SCALE,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fuse shortlisted ICEBERG similarities into `scores['glacier']` with zero spectral-weight shrinkage."""
    if mode not in ICEBERG_MODES:
        raise ValueError(f"iceberg_mode {mode!r}: one of {ICEBERG_MODES}")
    out = np.asarray(glacier_scores, dtype=np.float64).copy()
    short = np.asarray(short, dtype=np.int64)
    ice = np.asarray(raw_iceberg, dtype=np.float64)
    if len(short) != len(ice):
        raise ValueError(f"short length {len(short)} != raw_iceberg length {len(ice)}")

    g_sh = out[short]
    g_ok = np.isfinite(g_sh)
    i_ok = np.isfinite(ice)
    ice_scaled = ice * float(scale)

    if mode == "backfill":
        fill_mask = (~g_ok) & i_ok
        merged_sh = np.where(fill_mask, ice_scaled, g_sh)
        blended_count = 0
        backfilled_count = int(fill_mask.sum())
    elif mode == "ensemble":
        both = g_ok & i_ok
        fill_only = (~g_ok) & i_ok
        merged_sh = g_sh.copy()
        merged_sh[both] = (1.0 - float(weight)) * g_sh[both] + float(weight) * ice_scaled[both]
        merged_sh[fill_only] = ice_scaled[fill_only]
        blended_count = int(both.sum())
        backfilled_count = int(fill_only.sum())
    else:  # replace
        merged_sh = np.where(i_ok, ice_scaled, np.nan)
        blended_count = int((g_ok & i_ok).sum())
        backfilled_count = int(((~g_ok) & i_ok).sum())

    out[short] = merged_sh
    stats = {
        "mode": mode,
        "weight": float(weight),
        "scale": float(scale),
        "shortlist_rows": int(len(short)),
        "glacier_finite_before": int(g_ok.sum()),
        "iceberg_finite": int(i_ok.sum()),
        "blended_rows": blended_count,
        "backfilled_rows": backfilled_count,
        "glacier_finite_after": int(np.isfinite(merged_sh).sum()),
    }
    return out, stats
