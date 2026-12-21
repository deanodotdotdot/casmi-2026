"""SHA-256-keyed, append-only disk score cache for FLARE v1/v2 shortlist scoring.

Zero imports from `pipeline.results.*` — safe for offline Kaggle `code.zip`.

Layout under `<base_dir>/<16-hex-cache-key>/`:
  - `meta.json`            full human-readable provenance (checkpoint_sha256, spectra_sha256,
                           flare_mode, canonical adduct_weights, extra_sig, schema/featurizer versions)
  - `part-<ts>-<pid>-<rand>.parquet`  atomic shards with `(molecule_id, smiles, score)` rows
  - `writes.jsonl`         append log of every shard written

Read order: writable `<cache_dir>/<key>` first, then optional read-only `INPUTS/flare/cache/<key>`.
Writes go STRICTLY to the writable cache directory (under `OUT` by default) and NEVER into `INPUTS`.
Automatically disabled on Kaggle (`KAGGLE_KERNEL_RUN_TYPE`), when `PIPELINE_LOCAL_SIMULATIONS=off`
with default `flare_cache=None`, or when explicitly disabled (`False`, `"off"`, `"none"`).
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Iterable, Sequence
import uuid

import numpy as np

from pipeline.isomer_rank import contrastive
from pipeline.isomer_rank import simulated as sim_mod
from pipeline.paths import FLARE_SCORE_CACHE_SHARED, INPUTS, OUT, lock_file

SCHEMA_VERSION = "flare_score_cache/v1"
FEATURIZER_VERSION = "compact_graph_v1"
DEFAULT_CACHE_DIR = OUT / "flare" / "cache"
SHARED_CACHE_DIR = FLARE_SCORE_CACHE_SHARED

_OFF_LITERALS = frozenset({"off", "none", "false", "0", "disabled", ""})


class ReadOnlyInputsError(PermissionError):
    """Raised when a cache write targets shared read-only `INPUTS` from a worktree (`INPUTS != OUT`)."""


def is_cache_disabled_arg(flare_cache: str | Path | bool | None) -> bool:
    """True when `flare_cache` explicitly opts out (`False`, `'off'`, `'none'`, `'false'`, `'0'`)."""
    if isinstance(flare_cache, (bool, np.bool_)):
        return not bool(flare_cache)
    if isinstance(flare_cache, str) and flare_cache.strip().lower() in _OFF_LITERALS:
        return True
    return False


def resolve_cache_dir(flare_cache: str | Path | bool | None = None) -> Path | None:
    """Resolve writable FLARE score cache root directory, or `None` when disabled.

    - Always `None` when `KAGGLE_KERNEL_RUN_TYPE` is set.
    - `None` when `flare_cache` is `False` / `'off'` / `'none'` / `'false'`.
    - When `flare_cache is None`: returns `DEFAULT_CACHE_DIR` (`OUT/flare/cache`) locally, or `None`
      when `PIPELINE_LOCAL_SIMULATIONS=off`.
    - When `flare_cache` is an explicit path: returns `Path(flare_cache)`.
    """
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return None
    if isinstance(flare_cache, (bool, np.bool_)):
        if bool(flare_cache):
            raise ValueError("flare_cache=True is invalid; pass None, False/'off'/'none', or a directory path")
        return None
    if is_cache_disabled_arg(flare_cache):
        return None
    if flare_cache is None:
        if sim_mod.local_off():
            return None
        return DEFAULT_CACHE_DIR
    return Path(flare_cache)


def default_shared_cache_dirs(flare_cache: str | Path | bool | None = None) -> list[Path]:
    """Read-only shared FLARE cache root directories under `INPUTS` that exist (empty when disabled)."""
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or is_cache_disabled_arg(flare_cache) or sim_mod.local_off():
        return []
    return [SHARED_CACHE_DIR] if SHARED_CACHE_DIR.is_dir() else []


def canonical_adduct_weights(adduct_weights: str | dict[str, float] | None) -> dict[str, float]:
    """Resolve preset name / None / dict into a deterministic sorted `{adduct: float}` mapping."""
    resolved = contrastive.resolve_adduct_weights(adduct_weights)
    return {str(k): float(v) for k, v in sorted(resolved.items())}


def _normalize_json_value(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, np.bool_):
        return bool(val)
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, (float, np.floating)):
        f = float(val)
        if not np.isfinite(f):
            raise ValueError(f"non-finite float in cache signature: {val!r}")
        return f
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, dict):
        return {str(k): _normalize_json_value(v) for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))}
    if isinstance(val, (list, tuple)):
        return [_normalize_json_value(v) for v in val]
    return str(val)


def build_meta(
    *,
    checkpoint_sha256: str,
    spectra_sha256: str,
    flare_mode: str,
    adduct_weights: str | dict[str, float] | None,
    extra_sig: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build canonical provenance metadata dictionary determining a FLARE score cache bucket."""
    if not checkpoint_sha256:
        raise ValueError("checkpoint_sha256 must be non-empty")
    if not spectra_sha256:
        raise ValueError("spectra_sha256 must be non-empty")
    return {
        "schema_version": SCHEMA_VERSION,
        "featurizer_version": FEATURIZER_VERSION,
        "checkpoint_sha256": str(checkpoint_sha256),
        "spectra_sha256": str(spectra_sha256),
        "flare_mode": str(flare_mode),
        "adduct_weights": canonical_adduct_weights(adduct_weights),
        "extra_sig": _normalize_json_value(extra_sig or {}),
    }


def cache_key(meta: dict[str, Any]) -> str:
    """Compute 16-hex deterministic SHA-256 bucket key from canonical provenance `meta`."""
    payload = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def cache_key_dir(
    base_dir: str | Path,
    *,
    checkpoint_sha256: str,
    spectra_sha256: str,
    flare_mode: str,
    adduct_weights: str | dict[str, float] | None,
    extra_sig: dict[str, Any] | None = None,
) -> Path:
    """Return `<base_dir>/<16-hex-key>` for the given FLARE scoring provenance (read-only; creates nothing)."""
    meta = build_meta(
        checkpoint_sha256=checkpoint_sha256,
        spectra_sha256=spectra_sha256,
        flare_mode=flare_mode,
        adduct_weights=adduct_weights,
        extra_sig=extra_sig,
    )
    return Path(base_dir) / cache_key(meta)


@contextlib.contextmanager
def _cache_dir_lock(directory: Path):
    """Blocking exclusive advisory flock beside `directory` so concurrent shard appends serialize cleanly."""
    lp = lock_file(directory)
    lp.parent.mkdir(parents=True, exist_ok=True)
    f = open(lp, "a+")
    try:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield lp
    finally:
        fcntl.flock(f, fcntl.LOCK_UN)
        f.close()


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _is_under_readonly_inputs(path: Path) -> bool:
    """True when running in a worktree (`INPUTS != OUT`) and `path` resolves inside `INPUTS`."""
    try:
        inputs_res = INPUTS.resolve()
        out_res = OUT.resolve()
        if inputs_res == out_res:
            return False
        return path.resolve().is_relative_to(inputs_res)
    except OSError:
        return False


def read_cached(
    store_dirs: Iterable[str | Path],
    mol_ids: Sequence[str],
    smiles: Sequence[str],
    *,
    expected_meta: dict[str, Any] | None = None,
    log=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Read cached `(molecule_id, smiles) -> score` rows across `store_dirs` (first hit wins).

    Validates `meta.json` exact match against `expected_meta` before reading any shard in a directory.
    Returns `(scores_float64, hit_mask_bool)` aligned 1-to-1 with `(mol_ids, smiles)`.
    Cached `NaN` scores (e.g. unsimulable SMILES) are returned with `hit_mask=True` and `score=NaN`.
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    say = log or (lambda *a: None)
    n = len(mol_ids)
    if len(smiles) != n:
        raise ValueError(f"mol_ids length {n} != smiles length {len(smiles)}")
    scores = np.full(n, np.nan, dtype=np.float64)
    hits = np.zeros(n, dtype=bool)
    if n == 0:
        return scores, hits

    m_list = [str(m) for m in mol_ids]
    s_list = [str(s) for s in smiles]
    want: set[tuple[str, str]] = set(zip(m_list, s_list))
    found: dict[tuple[str, str], float] = {}
    want_key = cache_key(expected_meta) if expected_meta is not None else None

    seen_dirs: set[Path] = set()
    for raw_d in store_dirs or ():
        if not want:
            break
        d = Path(raw_d)
        if not d.is_dir():
            continue
        d_res = d.resolve()
        if d_res in seen_dirs:
            continue
        seen_dirs.add(d_res)

        meta_path = d / "meta.json"
        if not meta_path.is_file():
            say(f"  FLARE cache: {d} has no meta.json: skipped")
            continue
        try:
            loaded_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            say(f"  FLARE cache: {meta_path} unreadable ({type(exc).__name__}): skipped")
            continue
        if not isinstance(loaded_meta, dict):
            say(f"  FLARE cache: {meta_path} invalid metadata: skipped")
            continue
        if expected_meta is not None and loaded_meta != expected_meta:
            say(f"  FLARE cache: {d} meta.json provenance mismatch: skipped")
            continue

        need_mols_pa = pa.array(sorted({m for m, _ in want}), pa.large_string())
        for p in sorted(d.glob("part-*.parquet")):
            if not want:
                break
            try:
                pf = pq.ParquetFile(p)
                md = pf.schema_arrow.metadata or {}
                if want_key is not None and b"cache_key" in md and md[b"cache_key"].decode() != want_key:
                    say(f"  FLARE cache: {p} cache_key mismatch: skipped")
                    continue
                m_col = pf.read(columns=["molecule_id"]).column("molecule_id").cast(pa.large_string()).combine_chunks()
                m_hit = pc.is_in(m_col, value_set=need_mols_pa)
                m_hit_np = m_hit.to_numpy(zero_copy_only=False) if hasattr(m_hit, "to_numpy") else np.asarray(m_hit)
                if not m_hit_np.any():
                    continue
                tbl = pf.read(columns=["molecule_id", "smiles", "score"]).filter(pa.array(m_hit_np))
                t_mols = tbl.column("molecule_id").to_pylist()
                t_smis = tbl.column("smiles").to_pylist()
                t_sc = tbl.column("score").to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                for mid, smi, sc in zip(t_mols, t_smis, t_sc.tolist()):
                    pair = (str(mid), str(smi))
                    if pair in want:
                        found[pair] = float(sc) if sc is not None else float("nan")
                        want.discard(pair)
                if want:
                    need_mols_pa = pa.array(sorted({m for m, _ in want}), pa.large_string())
            except (OSError, pa.ArrowException, KeyError, ValueError) as exc:
                say(f"  FLARE cache: {p} unreadable ({type(exc).__name__}): skipped")

    if found:
        for i, pair in enumerate(zip(m_list, s_list)):
            if pair in found:
                scores[i] = found[pair]
                hits[i] = True
    return scores, hits


def append_cached(
    cache_dir: str | Path,
    meta: dict[str, Any],
    mol_ids: Sequence[str],
    smiles: Sequence[str],
    scores: Sequence[float] | np.ndarray,
    *,
    log=None,
) -> Path | None:
    """Atomically append newly computed `(molecule_id, smiles, score)` rows to `cache_dir`.

    Writes `meta.json` on first write (or verifies exact provenance equality on subsequent writes),
    writes a uniquely named `part-<ts>-<pid>-<rand>.parquet`, and appends to `writes.jsonl` under an
    exclusive directory lock. Strictly refuses writes inside shared read-only `INPUTS` when `INPUTS != OUT`.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    n = len(mol_ids)
    if len(smiles) != n or len(scores) != n:
        raise ValueError(f"mismatched lengths: mol_ids={n}, smiles={len(smiles)}, scores={len(scores)}")
    if n == 0:
        return None

    target = Path(cache_dir)
    if _is_under_readonly_inputs(target):
        raise ReadOnlyInputsError(f"refusing to write FLARE cache inside shared read-only INPUTS: {target}")

    # Deduplicate (molecule_id, smiles) rows deterministically (first occurrence wins)
    seen: set[tuple[str, str]] = set()
    out_m: list[str] = []
    out_s: list[str] = []
    out_v: list[float] = []
    sc_arr = np.asarray(scores, dtype=np.float64)
    for mid, smi, val in zip(mol_ids, smiles, sc_arr.tolist()):
        pair = (str(mid), str(smi))
        if pair in seen:
            continue
        seen.add(pair)
        out_m.append(pair[0])
        out_s.append(pair[1])
        out_v.append(float(val))
    if not out_m:
        return None

    key = cache_key(meta)
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    tbl = pa.table(
        {
            "molecule_id": pa.array(out_m, pa.string()),
            "smiles": pa.array(out_s, pa.string()),
            "score": pa.array(out_v, pa.float64()),
        }
    ).replace_schema_metadata(
        {
            "schema_version": SCHEMA_VERSION,
            "cache_key": key,
            "checkpoint_sha256": str(meta["checkpoint_sha256"]),
            "spectra_sha256": str(meta["spectra_sha256"]),
            "flare_mode": str(meta["flare_mode"]),
            "written": ts,
        }
    )

    with _cache_dir_lock(target):
        target.mkdir(parents=True, exist_ok=True)
        meta_path = target / "meta.json"
        if meta_path.exists():
            try:
                existing = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise OSError(f"corrupt FLARE cache meta.json in {target}: {exc}") from exc
            if existing != meta:
                raise ValueError(f"FLARE cache provenance mismatch in {target}: existing meta.json differs from incoming meta")
        else:
            _atomic_write_text(meta_path, json.dumps(meta, indent=2, sort_keys=True) + "\n")

        part = target / f"part-{time.strftime('%Y%m%d%H%M%S')}-{os.getpid()}-{uuid.uuid4().hex[:8]}.parquet"
        tmp = part.with_suffix(".parquet.tmp")
        try:
            pq.write_table(tbl, tmp, compression="zstd")
            with open(tmp, "rb") as f:
                os.fsync(f.fileno())
            tmp.replace(part)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

        log_entry = {
            "written": ts,
            "shard": part.name,
            "rows": len(out_m),
            "cache_key": key,
            "checkpoint_sha256": str(meta["checkpoint_sha256"]),
            "spectra_sha256": str(meta["spectra_sha256"]),
            "flare_mode": str(meta["flare_mode"]),
        }
        with open(target / "writes.jsonl", "a", encoding="utf-8") as wf:
            wf.write(json.dumps(log_entry, sort_keys=True) + "\n")
            wf.flush()
            os.fsync(wf.fileno())
    return part
