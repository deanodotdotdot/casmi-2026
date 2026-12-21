"""Content-addressed simulation & neural score cache (`sim_cache/v1`).

Keyed by canonical 4-tuple `(inchikey14, model_sha256, adduct_norm, energy_bucket)`:
  - `inchikey14`: 14-character connectivity block of InChIKey (upper-case).
  - `model_sha256`: SHA-256 hex digest (or canonical model identifier) of the scoring/simulation checkpoint.
  - `adduct_norm`: canonical adduct via `clean.adducts.norm_adduct` (or sentinel `"ANY"`/`"ALL"`).
  - `energy_bucket`: canonical collision-energy bucket (e.g., `"e35"`, `"merge204060"`, `"any"`).

Read-through overlay layout:
  - Reads shared read-only `INPUTS / "sim_cache"` first (if present).
  - Overlays worktree-local `OUT / "sim_cache"` on top (local wins on key collision).
  - Writes new entries ONLY to `OUT / "sim_cache"` as atomic shard parquets + SHA-256-verified `manifest.json`.
  - NEVER writes into shared read-only `INPUTS` from a worktree (fail-closed `PermissionError`).

CLI subcommands:
  - `merge --src <dir> [--src <dir2> ...] --dst <dir> [--read-only]`
  - `verify --dir <dir>`
  - `stats [--shared <dir>] [--local <dir>]`

Zero imports from `pipeline.results.*` or `legacy-pipeline` — safe for offline Colab & Kaggle bundles.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from clean.adducts import norm_adduct  # noqa: E402
from pipeline.paths import INPUTS, OUT, SIM_CACHE  # noqa: E402

SCHEMA_VERSION = "sim_cache/v1"
DEFAULT_SHARED_DIR = SIM_CACHE
DEFAULT_LOCAL_DIR = OUT / "sim_cache"
KEY_COLS: tuple[str, str, str, str] = ("inchikey14", "model_sha256", "adduct_norm", "energy_bucket")
SHARD_COLS: tuple[str, ...] = (*KEY_COLS, "payload_json", "created_utc")
ADDUCT_SENTINELS: frozenset[str] = frozenset({"ANY", "ALL", "MULTI"})

CacheKey = tuple[str, str, str, str]

_ENERGY_NUM_RE = re.compile(r"^e?([0-9]+(?:\.[0-9]+)?)(?:ev)?$", re.IGNORECASE)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _check_not_readonly_inputs(target: Path) -> None:
    """Refuse any write inside shared read-only `INPUTS` when running from a worktree (`INPUTS != OUT`)."""
    if INPUTS.resolve() != OUT.resolve():
        try:
            target.resolve().relative_to(INPUTS.resolve())
        except ValueError:
            return
        raise PermissionError(f"refusing to write inside shared read-only INPUTS from worktree: {target}")


def _check_within_dir(base_dir: Path, target: Path) -> Path:
    base_res = base_dir.resolve()
    target_res = target.resolve()
    try:
        target_res.relative_to(base_res)
    except ValueError as exc:
        raise ValueError(f"path escapes cache directory {base_res}: {target}") from exc
    return target_res


def _atomic_write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_write_parquet(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), tmp, compression="zstd")
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _set_tree_read_only(directory: Path) -> None:
    root_d = Path(directory).resolve()
    if not root_d.exists():
        raise FileNotFoundError(f"cannot freeze missing directory: {root_d}")
    files: list[Path] = []
    dirs: list[Path] = []
    for p in root_d.rglob("*"):
        if p.is_symlink():
            continue
        if p.is_dir():
            dirs.append(p)
        else:
            files.append(p)
    for f in files:
        f.chmod(f.stat().st_mode & ~0o222)
    for d in sorted(dirs, key=lambda x: len(x.parts), reverse=True):
        d.chmod(d.stat().st_mode & ~0o222)
    root_d.chmod(root_d.stat().st_mode & ~0o222)


# --------------------------------------------------------------------------------------------- key normalization


def normalize_inchikey14(raw: str) -> str:
    s = str(raw or "").strip().upper()
    if "-" in s:
        s = s.split("-", 1)[0]
    if not s or len(s) > 64 or not re.fullmatch(r"[A-Z0-9_]+", s):
        raise ValueError(f"invalid inchikey14: {raw!r}")
    return s


def normalize_adduct_key(raw: str | None) -> str:
    if raw is None:
        return "ANY"
    s = str(raw).strip()
    if not s:
        return "ANY"
    if s.upper() in ADDUCT_SENTINELS:
        return s.upper()
    normed = norm_adduct(s)
    if normed is None:
        raise ValueError(f"unsupported adduct for sim_cache key: {raw!r}")
    return normed


def normalize_energy_bucket(raw: Any) -> str:
    if raw is None:
        return "any"
    if isinstance(raw, bool):
        raise ValueError(f"invalid energy_bucket: {raw!r}")
    if isinstance(raw, (int, float)):
        v = float(raw)
        if not math.isfinite(v):
            return "any"
        return f"e{int(round(v))}"
    s = str(raw).strip().lower()
    if not s or s in ("none", "nan", "null"):
        return "any"
    m = _ENERGY_NUM_RE.fullmatch(s)
    if m:
        return f"e{int(round(float(m.group(1))))}"
    return s


def normalize_key(
    inchikey14: str,
    model_sha256: str,
    adduct: str | None = "ANY",
    energy_bucket: Any = "any",
) -> CacheKey:
    """Normalize a 4-tuple cache key `(inchikey14, model_sha256, adduct_norm, energy_bucket)`."""
    ik = normalize_inchikey14(inchikey14)
    ms = str(model_sha256 or "").strip().lower()
    if not ms:
        raise ValueError("model_sha256 must be non-empty")
    ad = normalize_adduct_key(adduct)
    eb = normalize_energy_bucket(energy_bucket)
    return (ik, ms, ad, eb)


# --------------------------------------------------------------------------------------------- manifest & shard I/O


def _load_cache_dir(
    cache_dir: Path,
    *,
    verify_hashes: bool = True,
) -> tuple[dict[CacheKey, dict[str, Any]], int]:
    """Load and SHA-256-verify all shards listed in `<cache_dir>/manifest.json`."""
    mf_path = cache_dir / "manifest.json"
    if not mf_path.is_file():
        return {}, 0
    raw = json.loads(mf_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"corrupt sim_cache manifest (expected object): {mf_path}")
    if raw.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported sim_cache schema_version {raw.get('schema_version')!r} in {mf_path} (expected {SCHEMA_VERSION!r})"
        )
    shards = raw.get("shards")
    if not isinstance(shards, list):
        raise ValueError(f"sim_cache manifest missing 'shards' list: {mf_path}")

    store: dict[CacheKey, dict[str, Any]] = {}
    for sinfo in shards:
        if not isinstance(sinfo, Mapping):
            raise ValueError(f"corrupt shard entry in {mf_path}: {sinfo!r}")
        rel = str(sinfo.get("rel_path") or "")
        exp_sha = str(sinfo.get("sha256") or "")
        if not rel or not exp_sha:
            raise ValueError(f"shard entry missing rel_path or sha256 in {mf_path}: {sinfo!r}")
        raw_fp = cache_dir / rel
        if raw_fp.is_symlink():
            raise ValueError(f"sim_cache shard must not be a symlink: {raw_fp}")
        fp = _check_within_dir(cache_dir, raw_fp)
        if not fp.is_file():
            raise FileNotFoundError(f"sim_cache shard missing: {fp}")
        if verify_hashes:
            got_sha = _file_sha256(fp)
            if got_sha != exp_sha:
                raise ValueError(f"SHA-256 mismatch on sim_cache shard {rel}: got {got_sha}, expected {exp_sha}")
        df = pq.read_table(fp, columns=list(SHARD_COLS)).to_pandas()
        if "n_rows" in sinfo and int(len(df)) != int(sinfo["n_rows"]):
            raise ValueError(f"row count mismatch on sim_cache shard {rel}: got {len(df)}, manifest {sinfo['n_rows']}")
        for ik, ms, ad, eb, pj in zip(
            df["inchikey14"].astype(str),
            df["model_sha256"].astype(str),
            df["adduct_norm"].astype(str),
            df["energy_bucket"].astype(str),
            df["payload_json"].astype(str),
        ):
            store[(ik, ms, ad, eb)] = json.loads(pj)
    return store, len(shards)


def _write_shard_and_update_manifest(
    cache_dir: Path,
    records: Sequence[tuple[CacheKey, Mapping[str, Any]]],
    *,
    allow_existing_manifest: bool = True,
) -> dict[str, Any]:
    """Write one atomic shard parquet in `<cache_dir>/shards/` and atomically update `manifest.json`."""
    _check_not_readonly_inputs(cache_dir)
    if cache_dir.exists() and not os.access(cache_dir, os.W_OK):
        raise PermissionError(f"sim_cache directory is read-only: {cache_dir}")
    mf_path = cache_dir / "manifest.json"
    if mf_path.exists() and not os.access(mf_path, os.W_OK):
        raise PermissionError(f"sim_cache manifest is read-only: {mf_path}")

    shards_dir = cache_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    now_iso = _utc_now()

    rows = []
    h_key = hashlib.sha256()
    for (ik, ms, ad, eb), payload in sorted(records, key=lambda kv: kv[0]):
        pj = json.dumps(dict(payload), sort_keys=True, separators=(",", ":"))
        h_key.update(f"{ik}|{ms}|{ad}|{eb}|{pj}\n".encode("utf-8"))
        rows.append({
            "inchikey14": ik,
            "model_sha256": ms,
            "adduct_norm": ad,
            "energy_bucket": eb,
            "payload_json": pj,
            "created_utc": now_iso,
        })
    df = pd.DataFrame(rows, columns=list(SHARD_COLS))
    shard_id = h_key.hexdigest()[:16]
    shard_name = f"shard_{shard_id}.parquet"
    rel_path = f"shards/{shard_name}"
    shard_path = shards_dir / shard_name
    _atomic_write_parquet(shard_path, df)
    shard_sha = _file_sha256(shard_path)
    shard_meta = {
        "name": shard_name,
        "rel_path": rel_path,
        "sha256": shard_sha,
        "bytes": int(shard_path.stat().st_size),
        "n_rows": int(len(df)),
        "created_utc": now_iso,
    }

    if allow_existing_manifest and mf_path.is_file():
        manifest = json.loads(mf_path.read_text(encoding="utf-8"))
        existing_shards = [s for s in manifest.get("shards", []) if s.get("rel_path") != rel_path]
    else:
        manifest = {"schema_version": SCHEMA_VERSION, "shards": []}
        existing_shards = []

    existing_shards.append(shard_meta)
    manifest["schema_version"] = SCHEMA_VERSION
    manifest["updated_utc"] = now_iso
    manifest["shards"] = existing_shards
    _atomic_write_json(mf_path, manifest)
    return shard_meta


# --------------------------------------------------------------------------------------------- SimCache class


class SimCache:
    """Read-through content-addressed simulation/score cache with shared read-only base and local worktree overlay."""

    def __init__(
        self,
        *,
        shared_dir: str | Path | None = DEFAULT_SHARED_DIR,
        local_dir: str | Path | None = DEFAULT_LOCAL_DIR,
        verify_hashes: bool = True,
    ) -> None:
        self.shared_dir: Path | None = Path(shared_dir).expanduser().resolve() if shared_dir is not None else None
        self.local_dir: Path | None = Path(local_dir).expanduser().resolve() if local_dir is not None else None
        self.verify_hashes = bool(verify_hashes)

        self._shared: dict[CacheKey, dict[str, Any]] = {}
        self._local: dict[CacheKey, dict[str, Any]] = {}
        self._shared_shards = 0
        self._local_shards = 0

        self._hits_shared = 0
        self._hits_local = 0
        self._misses = 0
        self._puts = 0

        self.reload()

    def reload(self) -> None:
        if self.shared_dir is not None and self.shared_dir.is_dir():
            self._shared, self._shared_shards = _load_cache_dir(self.shared_dir, verify_hashes=self.verify_hashes)
        else:
            self._shared, self._shared_shards = {}, 0

        if self.local_dir is not None and self.local_dir.is_dir():
            if self.shared_dir is not None and self.local_dir == self.shared_dir:
                self._local = {}
                self._local_shards = 0
            else:
                self._local, self._local_shards = _load_cache_dir(self.local_dir, verify_hashes=self.verify_hashes)
        else:
            self._local, self._local_shards = {}, 0

    def lookup_many(self, keys: Sequence[tuple[Any, ...]]) -> dict[CacheKey, dict[str, Any]]:
        """Look up a sequence of `(inchikey14, model_sha256, adduct, energy_bucket)` keys.

        Checks local overlay first, then shared read-only store. Returns `{normalized_key: payload_dict}`
        for all hits.
        """
        found: dict[CacheKey, dict[str, Any]] = {}
        for raw_k in keys:
            if len(raw_k) != 4:
                raise ValueError(f"sim_cache key must be a 4-tuple (inchikey14, model_sha256, adduct, energy_bucket), got {raw_k!r}")
            k = normalize_key(raw_k[0], raw_k[1], raw_k[2], raw_k[3])
            if k in self._local:
                found[k] = dict(self._local[k])
                self._hits_local += 1
            elif k in self._shared:
                found[k] = dict(self._shared[k])
                self._hits_shared += 1
            else:
                self._misses += 1
        return found

    def put_many(
        self,
        entries: Mapping[tuple[Any, ...], Mapping[str, Any]] | Sequence[tuple[tuple[Any, ...], Mapping[str, Any]]],
    ) -> dict[str, Any]:
        """Write new or updated entries ONLY to `self.local_dir` as an atomic shard + manifest update."""
        if self.local_dir is None:
            raise PermissionError("SimCache has no local_dir configured for writes")
        _check_not_readonly_inputs(self.local_dir)

        items = list(entries.items()) if isinstance(entries, Mapping) else list(entries)
        to_write: dict[CacheKey, dict[str, Any]] = {}
        for raw_k, payload in items:
            if len(raw_k) != 4:
                raise ValueError(f"sim_cache key must be a 4-tuple, got {raw_k!r}")
            k = normalize_key(raw_k[0], raw_k[1], raw_k[2], raw_k[3])
            p_dict = dict(payload)
            existing = self._local.get(k, self._shared.get(k))
            if existing is not None and existing == p_dict:
                continue
            to_write[k] = p_dict

        if not to_write:
            return {"written": 0, "shard": None}

        shard_meta = _write_shard_and_update_manifest(self.local_dir, list(to_write.items()), allow_existing_manifest=True)
        self._local.update(to_write)
        self._local_shards += 1
        self._puts += len(to_write)
        return {"written": len(to_write), "shard": shard_meta}

    def stats(self) -> dict[str, Any]:
        unique_keys = set(self._shared.keys()) | set(self._local.keys())
        return {
            "schema_version": SCHEMA_VERSION,
            "shared_dir": str(self.shared_dir) if self.shared_dir is not None else None,
            "local_dir": str(self.local_dir) if self.local_dir is not None else None,
            "shared_entries": len(self._shared),
            "local_entries": len(self._local),
            "total_unique_entries": len(unique_keys),
            "shared_shards": self._shared_shards,
            "local_shards": self._local_shards,
            "hits_shared": self._hits_shared,
            "hits_local": self._hits_local,
            "misses": self._misses,
            "puts": self._puts,
        }


# --------------------------------------------------------------------------------------------- integrator merge & verify


def verify_cache_dir(cache_dir: str | Path) -> dict[str, Any]:
    cdir = Path(cache_dir).expanduser().resolve()
    store, n_shards = _load_cache_dir(cdir, verify_hashes=True)
    return {
        "ok": True,
        "dir": str(cdir),
        "n_shards": n_shards,
        "n_entries": len(store),
    }


def merge_caches(
    src_dirs: Sequence[str | Path],
    dst_dir: str | Path,
    *,
    read_only: bool = False,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Atomically merge verified source sim_cache directories into `dst_dir` and optionally lock read-only."""
    if not src_dirs:
        raise ValueError("at least one --src directory is required")
    dst = Path(dst_dir).expanduser().resolve()
    _check_not_readonly_inputs(dst)
    if dst.exists() and not os.access(dst, os.W_OK):
        raise PermissionError(f"destination sim_cache directory is read-only: {dst}")

    merged: dict[CacheKey, dict[str, Any]] = {}
    if (dst / "manifest.json").is_file():
        existing, _ = _load_cache_dir(dst, verify_hashes=verify_hashes)
        merged.update(existing)

    src_counts: dict[str, int] = {}
    for s in src_dirs:
        s_path = Path(s).expanduser().resolve()
        if not (s_path / "manifest.json").is_file():
            raise FileNotFoundError(f"source sim_cache manifest not found: {s_path / 'manifest.json'}")
        s_store, _ = _load_cache_dir(s_path, verify_hashes=verify_hashes)
        src_counts[str(s_path)] = len(s_store)
        merged.update(s_store)

    if not merged:
        dst.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(dst / "manifest.json", {"schema_version": SCHEMA_VERSION, "updated_utc": _utc_now(), "shards": []})
        shard_meta = None
    else:
        # Compact into a single verified shard in dst and clean up superseded shard files
        old_shards_dir = dst / "shards"
        old_files = set(old_shards_dir.glob("shard_*.parquet")) if old_shards_dir.is_dir() else set()
        shard_meta = _write_shard_and_update_manifest(dst, list(merged.items()), allow_existing_manifest=False)
        keep_path = (dst / shard_meta["rel_path"]).resolve()
        for old_p in old_files:
            if old_p.resolve() != keep_path:
                old_p.unlink(missing_ok=True)

    if read_only:
        _set_tree_read_only(dst)

    return {
        "schema_version": SCHEMA_VERSION,
        "dst": str(dst),
        "sources": src_counts,
        "total_entries": len(merged),
        "shard": shard_meta,
        "read_only": bool(read_only),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Content-addressed simulation/score cache (sim_cache/v1).")
    sub = p.add_subparsers(dest="cmd", required=True)

    pm = sub.add_parser("merge", help="Atomically merge verified source sim_cache dirs into destination cache")
    pm.add_argument("--src", type=Path, action="append", required=True, help="Source sim_cache directory (repeatable)")
    pm.add_argument("--dst", type=Path, required=True, help="Destination sim_cache directory")
    pm.add_argument("--read-only", action="store_true", help="Lock destination cache read-only (chmod a-w) after merge")

    pv = sub.add_parser("verify", help="Verify manifest schema and SHA-256 integrity of a sim_cache directory")
    pv.add_argument("--dir", type=Path, required=True, help="sim_cache directory to verify")

    ps = sub.add_parser("stats", help="Print cache statistics for shared + local overlay")
    ps.add_argument("--shared", type=Path, default=DEFAULT_SHARED_DIR)
    ps.add_argument("--local", type=Path, default=DEFAULT_LOCAL_DIR)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "merge":
        res = merge_caches(args.src, args.dst, read_only=args.read_only)
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "verify":
        res = verify_cache_dir(args.dir)
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "stats":
        sc = SimCache(shared_dir=args.shared, local_dir=args.local)
        print(json.dumps(sc.stats(), indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
