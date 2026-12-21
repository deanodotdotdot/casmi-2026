"""CLI builder for the Ranker v3 pre-computed ZSTD `HybridSparse` feature cache (`hybrid_cache.v1.zst`).

Collects and deduplicates all SMILES across:
  - `--combined` (`normalized_smiles`)
  - `--simulated-manifests` (`simulated_molecules.parquet` `smiles`)
  - `--val-exact-formula-panel` (`smiles`)
  - `--exact-formula-negatives` (`smiles`)

Featurizes in chunks using `hybrid_fingerprints(..., processes=...)` with live progress logging,
writes the cache atomically (`tmp -> os.replace`) to `--out`, and writes a `.json` sidecar
record with per-source counts and SHA-256.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pyarrow.parquet as pq  # noqa: E402

from pipeline.flare.data import resolve_simulated_manifests  # noqa: E402
from pipeline.isomer_rank.fingerprint import HybridSparse, hybrid_fingerprints  # noqa: E402
from pipeline.isomer_rank.hybrid_cache import concat_hybrid_sparse, save_hybrid_cache  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

DEFAULT_COMBINED = INPUTS / "clean" / "combined.parquet"
DEFAULT_SIM_FACTORY = Path("/home/dean/mass-spec-exp-sim-factory/build/sim_factory/factory_manifest.json")
DEFAULT_SIM_FACTORY_V2 = Path("/home/dean/mass-spec-exp-sim-factory-v2/build/sim_factory_v2/factory_v2_manifest.json")
DEFAULT_PREP_DIR = Path("/home/dean/mass-spec-exp-flare-v2/build/flare_v2/prep")
DEFAULT_VAL_PANEL = DEFAULT_PREP_DIR / "val_exact_formula_panel.parquet"
DEFAULT_EXACT_NEG = DEFAULT_PREP_DIR / "exact_formula_negatives_clean.parquet"
DEFAULT_OUT = OUT / "ranker_v3" / "cache" / "hybrid_cache.v1.zst"


def _log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _resolve_builder_processes(requested: int) -> int:
    if int(requested) > 0:
        return int(requested)
    return min(max(os.cpu_count() or 8, 4), 16)


def _collect_smiles_from_parquet(
    path: Path,
    column: str,
    seen: set[str],
    *,
    batch_size: int = 250_000,
) -> dict[str, int]:
    if not path.is_file():
        raise FileNotFoundError(f"Input parquet not found: {path}")
    pf = pq.ParquetFile(path)
    if column not in pf.schema_arrow.names:
        raise KeyError(f"Column {column!r} missing from {path} (found {pf.schema_arrow.names})")
    rows_read = 0
    local_uniq: set[str] = set()
    before = len(seen)
    for batch in pf.iter_batches(batch_size=batch_size, columns=[column]):
        vals = batch.column(0).to_pylist()
        rows_read += len(vals)
        for s in vals:
            if isinstance(s, str) and s:
                local_uniq.add(s)
                seen.add(s)
    return {
        "rows_read": int(rows_read),
        "source_unique": int(len(local_uniq)),
        "new_unique_added": int(len(seen) - before),
    }


def _sidecar_path(out_path: Path) -> Path:
    if out_path.suffix == ".json":
        return Path(f"{out_path}.record.json")
    return out_path.with_suffix(".json")


def build_cache(
    *,
    combined: str = "",
    simulated_manifests: str = "",
    val_exact_formula_panel: str = "",
    exact_formula_negatives: str = "",
    out: str | Path = DEFAULT_OUT,
    processes: int = 0,
    chunk_size: int = 250_000,
    compression_level: int = 3,
    strip_stereo: bool = True,
    log=_log,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    eff_procs = _resolve_builder_processes(processes)
    strip_stereo_flag = bool(strip_stereo)
    seen: set[str] = set()
    sources_report: dict[str, Any] = {}

    if combined and combined.strip():
        p = Path(combined.strip())
        t_s = time.perf_counter()
        st = _collect_smiles_from_parquet(p, "normalized_smiles", seen)
        sources_report["combined"] = {"path": str(p), **st, "read_s": round(time.perf_counter() - t_s, 2)}
        log(f"combined ({p.name}): {st['rows_read']:,} rows -> {st['source_unique']:,} unique (+{st['new_unique_added']:,} new)")

    if simulated_manifests and simulated_manifests.strip():
        _, mol_paths = resolve_simulated_manifests(simulated_manifests.strip())
        sim_entries: list[dict[str, Any]] = []
        seen_mol_files: set[str] = set()
        for mp in mol_paths:
            key = str(mp.resolve())
            if key in seen_mol_files:
                continue
            seen_mol_files.add(key)
            t_s = time.perf_counter()
            st = _collect_smiles_from_parquet(mp, "smiles", seen)
            sim_entries.append({"path": str(mp), **st, "read_s": round(time.perf_counter() - t_s, 2)})
            log(f"simulated ({mp.parent.name}/{mp.name}): {st['rows_read']:,} rows -> {st['source_unique']:,} unique (+{st['new_unique_added']:,} new)")
        sources_report["simulated_manifests"] = sim_entries

    if val_exact_formula_panel and val_exact_formula_panel.strip():
        p = Path(val_exact_formula_panel.strip())
        t_s = time.perf_counter()
        st = _collect_smiles_from_parquet(p, "smiles", seen)
        sources_report["val_exact_formula_panel"] = {"path": str(p), **st, "read_s": round(time.perf_counter() - t_s, 2)}
        log(f"val_exact_formula_panel ({p.name}): {st['rows_read']:,} rows -> {st['source_unique']:,} unique (+{st['new_unique_added']:,} new)")

    if exact_formula_negatives and exact_formula_negatives.strip():
        p = Path(exact_formula_negatives.strip())
        t_s = time.perf_counter()
        st = _collect_smiles_from_parquet(p, "smiles", seen)
        sources_report["exact_formula_negatives"] = {"path": str(p), **st, "read_s": round(time.perf_counter() - t_s, 2)}
        log(f"exact_formula_negatives ({p.name}): {st['rows_read']:,} rows -> {st['source_unique']:,} unique (+{st['new_unique_added']:,} new)")

    unique_smiles = sorted(seen)
    n_total = len(unique_smiles)
    log(
        f"total unique SMILES to featurize: {n_total:,} "
        f"(processes={eff_procs}, chunk_size={chunk_size:,}, strip_stereo={strip_stereo_flag})"
    )

    t_feat0 = time.perf_counter()
    parts: list[HybridSparse] = []
    step = max(1, int(chunk_size))
    n_chunks = max(1, (n_total + step - 1) // step) if n_total else 0
    for ci, start in enumerate(range(0, n_total, step)):
        stop = min(start + step, n_total)
        chunk = unique_smiles[start:stop]
        t_c0 = time.perf_counter()
        part = hybrid_fingerprints(
            chunk,
            processes=eff_procs,
            strip_stereo=strip_stereo_flag,
            log=log,
            label=f"chunk {ci + 1}/{n_chunks}",
        )
        parts.append(part)
        dt_c = time.perf_counter() - t_c0
        done = stop
        rate = done / max(time.perf_counter() - t_feat0, 1e-6)
        log(
            f"chunk {ci + 1}/{n_chunks} done: {done:,}/{n_total:,} ({100.0 * done / max(n_total, 1):.1f}%, "
            f"chunk={dt_c:.1f}s, overall={rate:,.0f}/s)"
        )

    feats = concat_hybrid_sparse(parts)
    del parts
    featurize_s = round(time.perf_counter() - t_feat0, 2)

    out_path = Path(out)
    t_save0 = time.perf_counter()
    save_info = save_hybrid_cache(
        out_path,
        unique_smiles,
        feats,
        compression_level=compression_level,
        strip_stereo=strip_stereo_flag,
    )
    save_s = round(time.perf_counter() - t_save0, 2)
    total_s = round(time.perf_counter() - t0, 2)

    sidecar = {
        **save_info,
        "processes": int(eff_procs),
        "chunk_size": int(step),
        "compression_level": int(compression_level),
        "strip_stereo": strip_stereo_flag,
        "featurize_s": featurize_s,
        "save_s": save_s,
        "total_s": total_s,
        "sources": sources_report,
    }
    sidecar_p = _sidecar_path(out_path)
    _atomic_write_text(sidecar_p, json.dumps(sidecar, indent=2) + "\n")
    log(
        f"wrote {out_path} ({save_info['n_mols']:,} mols, {save_info['n_ok']:,} ok, "
        f"strip_stereo={strip_stereo_flag}, "
        f"{save_info['nbytes_file'] / 1e6:.1f} MB zstd, ratio={save_info['compression_ratio']}x, "
        f"sha256={save_info['sha256'][:16]}...) + sidecar {sidecar_p.name} in {total_s:.1f}s"
    )
    return sidecar


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build pre-computed Ranker v3/v3.1 ZSTD HybridSparse feature cache")
    ap.add_argument("--combined", default=str(DEFAULT_COMBINED))
    default_manifests = ",".join(
        str(p) for p in (DEFAULT_SIM_FACTORY, DEFAULT_SIM_FACTORY_V2) if p.is_file()
    )
    ap.add_argument("--simulated-manifests", default=default_manifests)
    ap.add_argument("--val-exact-formula-panel", default=str(DEFAULT_VAL_PANEL))
    ap.add_argument("--exact-formula-negatives", default=str(DEFAULT_EXACT_NEG))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--processes", type=int, default=0, help="0 = auto: min(max(os.cpu_count() or 8, 4), 16)")
    ap.add_argument("--chunk-size", type=int, default=250_000)
    ap.add_argument("--compression-level", type=int, default=3)
    ap.add_argument("--strip-stereo", type=int, default=1, help="1 (default v3.1): strip stereo & zero stereo-mark descriptors; 0: legacy")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    a = parse_args(argv)
    return build_cache(
        combined=a.combined,
        simulated_manifests=a.simulated_manifests,
        val_exact_formula_panel=a.val_exact_formula_panel,
        exact_formula_negatives=a.exact_formula_negatives,
        out=a.out,
        processes=a.processes,
        chunk_size=a.chunk_size,
        compression_level=a.compression_level,
        strip_stereo=bool(a.strip_stereo),
    )


if __name__ == "__main__":
    main()
