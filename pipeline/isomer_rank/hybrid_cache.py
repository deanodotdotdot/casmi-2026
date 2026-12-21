"""Compact ZSTD-compressed, bit-exact pre-computed `HybridSparse` feature cache.

Stores 128-bit BLAKE2b keys `(hash_hi, hash_lo)` sorted lexicographically alongside the raw
`HybridSparse` arrays (`ok`, `r2_len`, `r3_len`, `r2_idx`, `r2_cnt`, `r3_idx`, `r3_cnt`,
`maccs`, `desc`), each independently compressed via `pyarrow.Codec("zstd")` into a single
binary file (`hybrid_cache.v1.zst`). Zero pickle, zero `allow_pickle`, strict schema & bounds
validation on load.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import time
from typing import Any, Sequence

import numpy as np
import pyarrow as pa

from pipeline.isomer_rank.fingerprint import (
    HYBRID_DESC_DIM,
    HYBRID_MACCS_BYTES,
    HybridSparse,
    hybrid_fingerprints,
)

CACHE_MAGIC = b"HYBFC001"
CACHE_VERSION = 1
_GATHER_CHUNK_MOLS = 200_000
_REQUIRED_ARRAYS: tuple[tuple[str, str, int], ...] = (
    ("hash_hi", "<u8", 1),
    ("hash_lo", "<u8", 1),
    ("ok", "|u1", 1),
    ("r2_len", "<u2", 1),
    ("r3_len", "<u2", 1),
    ("r2_idx", "<u2", 1),
    ("r2_cnt", "<u2", 1),
    ("r3_idx", "<u2", 1),
    ("r3_cnt", "<u2", 1),
    ("maccs", "|u1", 2),
    ("desc", "<f4", 2),
)
_ALLOWED_DTYPES = frozenset({dt for _, dt, _ in _REQUIRED_ARRAYS})


def hash_smiles_128(smiles: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Compute 128-bit BLAKE2b digests for `smiles` unpacked into `(hash_hi, hash_lo)` uint64 arrays."""
    n = len(smiles)
    if n == 0:
        z = np.zeros(0, dtype=np.uint64)
        return z, z.copy()
    b2b = hashlib.blake2b
    buf = b"".join(b2b(s.encode("utf-8"), digest_size=16).digest() for s in smiles)
    pairs = np.frombuffer(buf, dtype=np.dtype("<u8")).reshape(n, 2)
    return (
        np.ascontiguousarray(pairs[:, 0], dtype=np.uint64),
        np.ascontiguousarray(pairs[:, 1], dtype=np.uint64),
    )


def _hash_smiles_safe(smiles: Sequence[Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Hash `smiles`, returning `(hi, lo, str_mask)` where `str_mask` is None if all entries are `str`."""
    try:
        hi, lo = hash_smiles_128(smiles)
        return hi, lo, None
    except AttributeError:
        n = len(smiles)
        str_mask = np.zeros(n, dtype=bool)
        clean: list[str] = []
        for i, s in enumerate(smiles):
            if isinstance(s, str):
                str_mask[i] = True
                clean.append(s)
            else:
                clean.append("")
        hi, lo = hash_smiles_128(clean)
        return hi, lo, str_mask


def _gather_sparse_u16(
    src_offsets: np.ndarray,
    src_idx: np.ndarray,
    src_cnt: np.ndarray,
    positions: np.ndarray,
    chunk_mols: int = _GATHER_CHUNK_MOLS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized, memory-bounded gather of `(lengths, idx, cnt)` for `positions` into a sparse table."""
    pos = np.asarray(positions, dtype=np.int64)
    m = len(pos)
    if m == 0:
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.uint16),
            np.zeros(0, dtype=np.uint16),
        )
    starts = src_offsets[pos]
    lens = src_offsets[pos + 1] - starts
    total = int(lens.sum(dtype=np.int64))
    if total == 0:
        return lens, np.zeros(0, dtype=np.uint16), np.zeros(0, dtype=np.uint16)

    out_idx = np.empty(total, dtype=np.uint16)
    out_cnt = np.empty(total, dtype=np.uint16)
    cursor = 0
    for c0 in range(0, m, chunk_mols):
        c1 = min(c0 + chunk_mols, m)
        l_c = lens[c0:c1]
        tot_c = int(l_c.sum(dtype=np.int64))
        if tot_c == 0:
            continue
        s_c = starts[c0:c1]
        e_c = np.cumsum(l_c, dtype=np.int64)
        src_flat = np.repeat(s_c - (e_c - l_c), l_c) + np.arange(tot_c, dtype=np.int64)
        out_idx[cursor : cursor + tot_c] = src_idx[src_flat]
        out_cnt[cursor : cursor + tot_c] = src_cnt[src_flat]
        cursor += tot_c
    return lens, out_idx, out_cnt


def _scatter_sparse_u16(
    dst_idx: np.ndarray,
    dst_cnt: np.ndarray,
    dst_starts: np.ndarray,
    src_offsets: np.ndarray,
    src_idx: np.ndarray,
    src_cnt: np.ndarray,
    src_positions: np.ndarray,
    chunk_mols: int = _GATHER_CHUNK_MOLS,
) -> None:
    """Vectorized, memory-bounded scatter-copy from `src[src_positions]` into `dst[dst_starts]`."""
    m = len(src_positions)
    if m == 0:
        return
    src_starts = src_offsets[src_positions]
    lens = src_offsets[src_positions + 1] - src_starts
    for c0 in range(0, m, chunk_mols):
        c1 = min(c0 + chunk_mols, m)
        l_c = lens[c0:c1]
        tot_c = int(l_c.sum(dtype=np.int64))
        if tot_c == 0:
            continue
        e_c = np.cumsum(l_c, dtype=np.int64)
        cum_prev = e_c - l_c
        arange_c = np.arange(tot_c, dtype=np.int64)
        src_flat = np.repeat(src_starts[c0:c1] - cum_prev, l_c) + arange_c
        dst_flat = np.repeat(dst_starts[c0:c1] - cum_prev, l_c) + arange_c
        dst_idx[dst_flat] = src_idx[src_flat]
        dst_cnt[dst_flat] = src_cnt[src_flat]


def concat_hybrid_sparse(parts: Sequence[HybridSparse]) -> HybridSparse:
    """Concatenate multiple `HybridSparse` tables cleanly along the molecule axis."""
    if not parts:
        return HybridSparse(
            np.zeros(0, np.int32), np.zeros(0, np.uint16), np.zeros(0, np.uint16),
            np.zeros(0, np.int32), np.zeros(0, np.uint16), np.zeros(0, np.uint16),
            np.zeros((0, HYBRID_MACCS_BYTES), np.uint8), np.zeros((0, HYBRID_DESC_DIM), np.float32),
        )
    if len(parts) == 1:
        return parts[0]
    r2_lens = np.concatenate([
        np.where(p.ok, np.diff(p.r2_offsets), -1).astype(np.int32)
        for p in parts
    ])
    r3_lens = np.concatenate([np.diff(p.r3_offsets).astype(np.int32) for p in parts])
    return HybridSparse(
        r2_lens=r2_lens,
        r2_idx=np.concatenate([p.r2_idx for p in parts]),
        r2_cnt=np.concatenate([p.r2_cnt for p in parts]),
        r3_lens=r3_lens,
        r3_idx=np.concatenate([p.r3_idx for p in parts]),
        r3_cnt=np.concatenate([p.r3_cnt for p in parts]),
        maccs=np.concatenate([p.maccs for p in parts], axis=0),
        desc=np.concatenate([p.desc for p in parts], axis=0),
    )


def save_hybrid_cache(
    path: str | Path,
    smiles: Sequence[str],
    feats: HybridSparse,
    *,
    compression_level: int = 3,
    strip_stereo: bool = False,
) -> dict[str, Any]:
    """Serialize `(smiles, feats)` into a single ZSTD-compressed `hybrid_cache.v1.zst` atomically.

    Keys are 128-bit BLAKE2b `(hash_hi, hash_lo)` sorted lexicographically. Identical duplicate
    SMILES are deduplicated; any hash collision between distinct SMILES raises `RuntimeError`.
    `strip_stereo` tags whether `feats` were computed with `strip_stereo=True` (stereo-invariant
    Ranker v3.1 schema) so training/eval refuses to silently load a mismatched cache.
    """
    if len(smiles) != len(feats):
        raise ValueError(f"smiles length ({len(smiles)}) != feats length ({len(feats)})")
    for idx_i, s in enumerate(smiles):
        if not isinstance(s, str):
            raise TypeError(f"smiles[{idx_i}] must be str, got {type(s).__name__}")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    hi, lo = hash_smiles_128(smiles)
    n_in = len(smiles)
    if n_in > 0:
        order = np.lexsort((lo, hi))
        hi_s = hi[order]
        lo_s = lo[order]
        if n_in > 1:
            dup_mask = (hi_s[1:] == hi_s[:-1]) & (lo_s[1:] == lo_s[:-1])
            if dup_mask.any():
                for pos in np.flatnonzero(dup_mask).tolist():
                    s_a = smiles[int(order[pos])]
                    s_b = smiles[int(order[pos + 1])]
                    if s_a != s_b:
                        raise RuntimeError(
                            f"128-bit BLAKE2b hash collision detected between {s_a!r} and {s_b!r}!"
                        )
                keep = np.r_[True, ~dup_mask]
                order = order[keep]
                hi_s = hi_s[keep]
                lo_s = lo_s[keep]
            # Strictly increasing invariant on (hash_hi, hash_lo)
            strictly_inc = (hi_s[1:] > hi_s[:-1]) | ((hi_s[1:] == hi_s[:-1]) & (lo_s[1:] > lo_s[:-1]))
            if not bool(strictly_inc.all()):
                raise RuntimeError("sorted (hash_hi, hash_lo) invariant violated")
    else:
        order = np.zeros(0, dtype=np.int64)
        hi_s = np.zeros(0, dtype=np.uint64)
        lo_s = np.zeros(0, dtype=np.uint64)

    n_mols = len(order)
    ok_s = np.ascontiguousarray(feats.ok[order], dtype=np.uint8)
    r2_len_raw, r2_idx_s, r2_cnt_s = _gather_sparse_u16(feats.r2_offsets, feats.r2_idx, feats.r2_cnt, order)
    r3_len_raw, r3_idx_s, r3_cnt_s = _gather_sparse_u16(feats.r3_offsets, feats.r3_idx, feats.r3_cnt, order)
    if n_mols > 0 and (int(r2_len_raw.max()) > 65535 or int(r3_len_raw.max()) > 65535):
        raise ValueError("per-molecule fingerprint nnz exceeds uint16 limit (65535)")
    r2_len_s = np.ascontiguousarray(r2_len_raw, dtype=np.uint16)
    r3_len_s = np.ascontiguousarray(r3_len_raw, dtype=np.uint16)
    maccs_s = np.ascontiguousarray(feats.maccs[order], dtype=np.uint8)
    desc_s = np.ascontiguousarray(feats.desc[order], dtype=np.float32)

    arrays_to_write: list[tuple[str, str, np.ndarray]] = [
        ("hash_hi", "<u8", hi_s),
        ("hash_lo", "<u8", lo_s),
        ("ok", "|u1", ok_s),
        ("r2_len", "<u2", r2_len_s),
        ("r3_len", "<u2", r3_len_s),
        ("r2_idx", "<u2", r2_idx_s),
        ("r2_cnt", "<u2", r2_cnt_s),
        ("r3_idx", "<u2", r3_idx_s),
        ("r3_cnt", "<u2", r3_cnt_s),
        ("maccs", "|u1", maccs_s),
        ("desc", "<f4", desc_s),
    ]

    codec = pa.Codec("zstd", compression_level=int(compression_level))
    compressed_blobs: list[bytes] = []
    arrays_meta: dict[str, dict[str, Any]] = {}
    offset = 0
    nbytes_raw_total = 0
    for name, dt_str, arr in arrays_to_write:
        le_arr = np.ascontiguousarray(arr, dtype=np.dtype(dt_str))
        raw_mv = memoryview(b"") if le_arr.size == 0 else memoryview(le_arr).cast("B")
        nbytes_raw = len(raw_mv)
        comp = bytes(codec.compress(pa.py_buffer(raw_mv), asbytes=True))
        nbytes_zstd = len(comp)
        arrays_meta[name] = {
            "dtype": dt_str,
            "shape": [int(d) for d in le_arr.shape],
            "offset": int(offset),
            "nbytes_raw": int(nbytes_raw),
            "nbytes_zstd": int(nbytes_zstd),
        }
        compressed_blobs.append(comp)
        offset += nbytes_zstd
        nbytes_raw_total += nbytes_raw

    strip_stereo_flag = bool(strip_stereo)
    feature_schema = "hybrid_v1_nostereo" if strip_stereo_flag else "hybrid_v1"
    header = {
        "version": CACHE_VERSION,
        "feature_schema": feature_schema,
        "strip_stereo": strip_stereo_flag,
        "n_mols": int(n_mols),
        "codec": "zstd",
        "compression_level": int(compression_level),
        "hash_algo": "blake2b-128",
        "arrays": arrays_meta,
    }
    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    prefix = CACHE_MAGIC + struct.pack("<Q", len(header_bytes)) + header_bytes

    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    h = hashlib.sha256()
    total_written = 0
    try:
        with open(tmp_path, "wb") as f:
            f.write(prefix)
            h.update(prefix)
            total_written += len(prefix)
            for blob in compressed_blobs:
                f.write(blob)
                h.update(blob)
                total_written += len(blob)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    n_ok = int(ok_s.sum())
    return {
        "path": str(out_path),
        "version": CACHE_VERSION,
        "feature_schema": feature_schema,
        "strip_stereo": strip_stereo_flag,
        "n_mols": int(n_mols),
        "n_input_smiles": int(n_in),
        "n_deduplicated": int(n_in - n_mols),
        "n_ok": n_ok,
        "n_invalid": int(n_mols - n_ok),
        "nbytes_raw_total": int(nbytes_raw_total),
        "nbytes_file": int(total_written),
        "compression_ratio": round(nbytes_raw_total / max(total_written, 1), 3),
        "sha256": h.hexdigest(),
        "arrays": arrays_meta,
    }


def read_hybrid_cache_header(path: str | Path) -> dict[str, Any]:
    """Read and validate only the JSON header of a `hybrid_cache.v1.zst` file (O(1), no decompression)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"HybridFeatureCache file not found: {p}")
    file_size = p.stat().st_size
    if file_size < 16:
        raise ValueError(f"HybridFeatureCache file too small ({file_size} bytes): {p}")
    with open(p, "rb") as f:
        magic = f.read(8)
        if magic != CACHE_MAGIC:
            raise ValueError(f"Invalid HybridFeatureCache magic {magic!r} (expected {CACHE_MAGIC!r}) in {p}")
        (header_len,) = struct.unpack("<Q", f.read(8))
        if header_len == 0 or 16 + header_len > file_size:
            raise ValueError(f"Invalid HybridFeatureCache header length {header_len} in {p}")
        header = json.loads(f.read(header_len).decode("utf-8"))
    if not isinstance(header, dict) or header.get("version") != CACHE_VERSION:
        raise ValueError(f"Unsupported HybridFeatureCache version: {header.get('version')!r}")
    if header.get("codec") != "zstd":
        raise ValueError(f"Unsupported HybridFeatureCache codec: {header.get('codec')!r}")
    if not isinstance(header.get("arrays"), dict):
        raise ValueError("Missing 'arrays' table in HybridFeatureCache header")
    return header


class HybridFeatureCache:
    """In-memory sorted 128-bit BLAKE2b index of pre-computed `HybridSparse` features."""

    def __init__(
        self,
        hash_hi: np.ndarray,
        hash_lo: np.ndarray,
        ok: np.ndarray,
        r2_len: np.ndarray,
        r3_len: np.ndarray,
        r2_idx: np.ndarray,
        r2_cnt: np.ndarray,
        r3_idx: np.ndarray,
        r3_cnt: np.ndarray,
        maccs: np.ndarray,
        desc: np.ndarray,
        *,
        header: dict[str, Any] | None = None,
    ):
        self.hash_hi = np.asarray(hash_hi, dtype=np.uint64)
        self.hash_lo = np.asarray(hash_lo, dtype=np.uint64)
        self.ok = np.asarray(ok, dtype=bool)
        self.r2_len = np.asarray(r2_len, dtype=np.uint16)
        self.r3_len = np.asarray(r3_len, dtype=np.uint16)
        self.r2_offsets = np.r_[0, np.cumsum(self.r2_len, dtype=np.int64)]
        self.r3_offsets = np.r_[0, np.cumsum(self.r3_len, dtype=np.int64)]
        self.r2_idx = np.asarray(r2_idx, dtype=np.uint16)
        self.r2_cnt = np.asarray(r2_cnt, dtype=np.uint16)
        self.r3_idx = np.asarray(r3_idx, dtype=np.uint16)
        self.r3_cnt = np.asarray(r3_cnt, dtype=np.uint16)
        self.maccs = np.asarray(maccs, dtype=np.uint8)
        self.desc = np.asarray(desc, dtype=np.float32)
        self.n_mols = int(len(self.hash_hi))
        self.header = header or {}
        self.strip_stereo = bool(self.header.get("strip_stereo", False))
        self.feature_schema = str(
            self.header.get("feature_schema", "hybrid_v1_nostereo" if self.strip_stereo else "hybrid_v1")
        )

        if (
            len(self.hash_lo) != self.n_mols
            or len(self.ok) != self.n_mols
            or len(self.r2_len) != self.n_mols
            or len(self.r3_len) != self.n_mols
            or self.maccs.shape != (self.n_mols, HYBRID_MACCS_BYTES)
            or self.desc.shape != (self.n_mols, HYBRID_DESC_DIM)
            or int(self.r2_offsets[-1]) != len(self.r2_idx)
            or len(self.r2_idx) != len(self.r2_cnt)
            or int(self.r3_offsets[-1]) != len(self.r3_idx)
            or len(self.r3_idx) != len(self.r3_cnt)
        ):
            raise ValueError("HybridFeatureCache internal array shapes are inconsistent")
        if self.n_mols > 1:
            strictly_inc = (self.hash_hi[1:] > self.hash_hi[:-1]) | (
                (self.hash_hi[1:] == self.hash_hi[:-1]) & (self.hash_lo[1:] > self.hash_lo[:-1])
            )
            if not bool(strictly_inc.all()):
                raise ValueError("HybridFeatureCache keys (hash_hi, hash_lo) must be strictly increasing")

    def __len__(self) -> int:
        return self.n_mols

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        expected_strip_stereo: bool | None = None,
        log=None,
    ) -> "HybridFeatureCache":
        """Load a `hybrid_cache.v1.zst` file safely (zero pickle, strict magic/header/size checks).

        When `expected_strip_stereo` is provided, raises `ValueError` immediately if the cache header's
        `strip_stereo` flag (defaulting to `False` for legacy untagged caches) does not match.
        """
        t0 = time.perf_counter()
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"HybridFeatureCache file not found: {p}")
        file_size = p.stat().st_size
        if file_size < 16:
            raise ValueError(f"HybridFeatureCache file too small ({file_size} bytes): {p}")

        codec = pa.Codec("zstd")
        arrays: dict[str, np.ndarray] = {}
        with open(p, "rb") as f:
            magic = f.read(8)
            if magic != CACHE_MAGIC:
                raise ValueError(f"Invalid HybridFeatureCache magic {magic!r} (expected {CACHE_MAGIC!r}) in {p}")
            (header_len,) = struct.unpack("<Q", f.read(8))
            if header_len == 0 or 16 + header_len > file_size:
                raise ValueError(f"Invalid HybridFeatureCache header length {header_len} in {p}")
            header = json.loads(f.read(header_len).decode("utf-8"))
            if not isinstance(header, dict) or header.get("version") != CACHE_VERSION:
                raise ValueError(f"Unsupported HybridFeatureCache version: {header.get('version')!r}")
            if header.get("codec") != "zstd":
                raise ValueError(f"Unsupported HybridFeatureCache codec: {header.get('codec')!r}")
            cache_strip_stereo = bool(header.get("strip_stereo", False))
            if expected_strip_stereo is not None and cache_strip_stereo != bool(expected_strip_stereo):
                raise ValueError(
                    f"HybridFeatureCache stereo-stripping mismatch for {p}: cache has "
                    f"strip_stereo={cache_strip_stereo} (feature_schema={header.get('feature_schema', 'hybrid_v1')!r}), "
                    f"but caller requires strip_stereo={bool(expected_strip_stereo)}. "
                    f"Rebuild cache with build_hybrid_cache.py --strip-stereo {1 if expected_strip_stereo else 0}."
                )
            arr_meta = header.get("arrays")
            if not isinstance(arr_meta, dict):
                raise ValueError("Missing 'arrays' table in HybridFeatureCache header")

            data_start = 16 + header_len
            payload_size = file_size - data_start

            for name, expected_dt, expected_ndim in _REQUIRED_ARRAYS:
                meta = arr_meta.get(name)
                if not isinstance(meta, dict):
                    raise ValueError(f"Missing array {name!r} in HybridFeatureCache header")
                dt_str = str(meta.get("dtype", ""))
                if dt_str not in _ALLOWED_DTYPES or dt_str != expected_dt:
                    raise ValueError(f"Unexpected dtype {dt_str!r} for array {name!r} (expected {expected_dt!r})")
                shape = tuple(int(d) for d in meta["shape"])
                if len(shape) != expected_ndim or any(d < 0 for d in shape):
                    raise ValueError(f"Invalid shape {shape} for array {name!r}")
                offset = int(meta["offset"])
                nbytes_raw = int(meta["nbytes_raw"])
                nbytes_zstd = int(meta["nbytes_zstd"])
                dt = np.dtype(dt_str)
                expected_raw = int(np.prod(shape, dtype=np.int64)) * dt.itemsize
                if expected_raw != nbytes_raw:
                    raise ValueError(f"Array {name!r} nbytes_raw mismatch: {nbytes_raw} != {expected_raw}")
                if offset < 0 or nbytes_zstd < 0 or offset + nbytes_zstd > payload_size:
                    raise ValueError(f"Array {name!r} out of payload bounds: offset={offset}, nbytes_zstd={nbytes_zstd}")
                f.seek(data_start + offset)
                comp = f.read(nbytes_zstd)
                if len(comp) != nbytes_zstd:
                    raise ValueError(f"Truncated read for array {name!r}")
                raw = codec.decompress(comp, decompressed_size=nbytes_raw, asbytes=True)
                del comp
                if len(raw) != nbytes_raw:
                    raise ValueError(f"Decompressed size mismatch for array {name!r}: {len(raw)} != {nbytes_raw}")
                arr = np.frombuffer(raw, dtype=dt).reshape(shape)
                if arr.dtype.byteorder not in ("=", "|"):
                    arr = np.ascontiguousarray(arr, dtype=arr.dtype.newbyteorder("="))
                arrays[name] = arr

        cache = cls(
            hash_hi=arrays["hash_hi"],
            hash_lo=arrays["hash_lo"],
            ok=arrays["ok"],
            r2_len=arrays["r2_len"],
            r3_len=arrays["r3_len"],
            r2_idx=arrays["r2_idx"],
            r2_cnt=arrays["r2_cnt"],
            r3_idx=arrays["r3_idx"],
            r3_cnt=arrays["r3_cnt"],
            maccs=arrays["maccs"],
            desc=arrays["desc"],
            header=header,
        )
        if cache.n_mols != int(header.get("n_mols", -1)):
            raise ValueError(f"n_mols header mismatch: {cache.n_mols} != {header.get('n_mols')}")
        if log is not None:
            log(
                f"hybrid_cache loaded: {cache.n_mols:,} molecules from {p.name} "
                f"(strip_stereo={cache.strip_stereo}, {file_size / 1e6:.1f} MB zstd) "
                f"in {time.perf_counter() - t0:.2f}s"
            )
        return cache

    def _resolve_indices(self, smiles_list: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized O(M log N) lookup returning `(hit_mask: bool[M], hit_idx: int64[M])`."""
        m = len(smiles_list)
        if m == 0 or self.n_mols == 0:
            return np.zeros(m, dtype=bool), np.zeros(m, dtype=np.int64)

        q_hi, q_lo, str_mask = _hash_smiles_safe(smiles_list)
        left = np.searchsorted(self.hash_hi, q_hi, side="left")
        in_bounds = left < self.n_mols
        safe_left = np.minimum(left, self.n_mols - 1)
        hi_match = in_bounds & (self.hash_hi[safe_left] == q_hi)
        if str_mask is not None:
            hi_match &= str_mask

        hit_idx = safe_left.astype(np.int64, copy=True)
        hit_mask = hi_match & (self.hash_lo[safe_left] == q_lo)

        # Exact tie-breaking if multiple cached entries share the same 64-bit hash_hi
        has_hi_tie = (
            hi_match
            & ((left + 1) < self.n_mols)
            & (self.hash_hi[np.minimum(left + 1, self.n_mols - 1)] == q_hi)
        )
        if has_hi_tie.any():
            for ti in np.flatnonzero(has_hi_tie).tolist():
                lo_bound = int(left[ti])
                hi_bound = int(np.searchsorted(self.hash_hi, q_hi[ti], side="right"))
                sub = int(np.searchsorted(self.hash_lo[lo_bound:hi_bound], q_lo[ti], side="left"))
                cand = lo_bound + sub
                if cand < hi_bound and self.hash_lo[cand] == q_lo[ti]:
                    hit_mask[ti] = True
                    hit_idx[ti] = cand
                else:
                    hit_mask[ti] = False
        return hit_mask, hit_idx

    def lookup(
        self,
        smiles_list: Sequence[str],
        *,
        strip_stereo: bool | None = None,
        fallback_processes: int = 8,
        log=None,
        label: str = "",
    ) -> HybridSparse:
        """Look up `smiles_list` in O(M log N), falling back to live `hybrid_fingerprints` for any misses.

        The returned `HybridSparse` is 100% bit-exact identical to calling
        `hybrid_fingerprints(smiles_list, strip_stereo=self.strip_stereo)`.
        """
        if strip_stereo is not None and bool(strip_stereo) != self.strip_stereo:
            raise ValueError(
                f"HybridFeatureCache.lookup requested strip_stereo={bool(strip_stereo)}, "
                f"but cache was built with strip_stereo={self.strip_stereo}"
            )
        t0 = time.perf_counter()
        m = len(smiles_list)
        if m == 0:
            if log is not None:
                tag = f" [{label}]" if label else ""
                log(f"hybrid_cache{tag}: 0/0 hits (100.0%) in 0.0s")
            return concat_hybrid_sparse([])

        hit_mask, hit_idx = self._resolve_indices(smiles_list)
        n_hit = int(hit_mask.sum())
        n_miss = m - n_hit

        if n_miss == 0:
            # 100% hit fast path
            ok_out = self.ok[hit_idx]
            r2_len_raw, r2_idx, r2_cnt = _gather_sparse_u16(self.r2_offsets, self.r2_idx, self.r2_cnt, hit_idx)
            r3_len_raw, r3_idx, r3_cnt = _gather_sparse_u16(self.r3_offsets, self.r3_idx, self.r3_cnt, hit_idx)
            r2_lens = np.where(ok_out, r2_len_raw, -1).astype(np.int32)
            r3_lens = r3_len_raw.astype(np.int32)
            out = HybridSparse(
                r2_lens=r2_lens,
                r2_idx=r2_idx,
                r2_cnt=r2_cnt,
                r3_lens=r3_lens,
                r3_idx=r3_idx,
                r3_cnt=r3_cnt,
                maccs=np.ascontiguousarray(self.maccs[hit_idx], dtype=np.uint8),
                desc=np.ascontiguousarray(self.desc[hit_idx], dtype=np.float32),
            )
        elif n_hit == 0:
            # 100% miss path: deduplicate unique SMILES before live RDKit featurization
            out = _featurize_dedup(
                smiles_list,
                processes=fallback_processes,
                strip_stereo=self.strip_stereo,
                log=log,
                label=label or "hybrid_cache_miss",
            )
        else:
            # Mixed hit + miss splice in exact original order
            hit_positions = np.flatnonzero(hit_mask)
            miss_positions = np.flatnonzero(~hit_mask)
            hi_pos = hit_idx[hit_positions]

            # Deduplicate miss SMILES so repeated misses are only featurized once
            uniq_miss: list[Any] = []
            miss_key_to_uid: dict[tuple[bool, Any], int] = {}
            miss_local_idx = np.empty(n_miss, dtype=np.int64)
            for j, orig_i in enumerate(miss_positions.tolist()):
                s = smiles_list[orig_i]
                key = (True, s) if isinstance(s, str) else (False, None)
                uid = miss_key_to_uid.get(key)
                if uid is None:
                    uid = len(uniq_miss)
                    miss_key_to_uid[key] = uid
                    uniq_miss.append(s if isinstance(s, str) else "")
                miss_local_idx[j] = uid

            miss_feats = hybrid_fingerprints(
                uniq_miss,
                processes=fallback_processes,
                strip_stereo=self.strip_stereo,
                log=log,
                label=f"{label or 'hybrid_cache'}_miss",
            )

            r2_lens = np.empty(m, dtype=np.int32)
            r3_lens = np.empty(m, dtype=np.int32)
            maccs_out = np.empty((m, HYBRID_MACCS_BYTES), dtype=np.uint8)
            desc_out = np.empty((m, HYBRID_DESC_DIM), dtype=np.float32)

            # Populate hit metadata & dense blocks
            h_ok = self.ok[hi_pos]
            r2_lens[hit_positions] = np.where(h_ok, self.r2_len[hi_pos].astype(np.int32), -1)
            r3_lens[hit_positions] = self.r3_len[hi_pos].astype(np.int32)
            maccs_out[hit_positions] = self.maccs[hi_pos]
            desc_out[hit_positions] = self.desc[hi_pos]

            # Populate miss metadata & dense blocks
            m_ok = miss_feats.ok[miss_local_idx]
            m_r2_len = (miss_feats.r2_offsets[miss_local_idx + 1] - miss_feats.r2_offsets[miss_local_idx]).astype(np.int32)
            m_r3_len = (miss_feats.r3_offsets[miss_local_idx + 1] - miss_feats.r3_offsets[miss_local_idx]).astype(np.int32)
            r2_lens[miss_positions] = np.where(m_ok, m_r2_len, -1)
            r3_lens[miss_positions] = m_r3_len
            maccs_out[miss_positions] = miss_feats.maccs[miss_local_idx]
            desc_out[miss_positions] = miss_feats.desc[miss_local_idx]

            # Vectorized scatter-gather for flat r2 & r3 arrays
            r2_off = np.r_[0, np.cumsum(np.maximum(r2_lens, 0), dtype=np.int64)]
            r2_idx = np.empty(int(r2_off[-1]), dtype=np.uint16)
            r2_cnt = np.empty(int(r2_off[-1]), dtype=np.uint16)
            _scatter_sparse_u16(r2_idx, r2_cnt, r2_off[hit_positions], self.r2_offsets, self.r2_idx, self.r2_cnt, hi_pos)
            _scatter_sparse_u16(r2_idx, r2_cnt, r2_off[miss_positions], miss_feats.r2_offsets, miss_feats.r2_idx, miss_feats.r2_cnt, miss_local_idx)

            r3_off = np.r_[0, np.cumsum(np.maximum(r3_lens, 0), dtype=np.int64)]
            r3_idx = np.empty(int(r3_off[-1]), dtype=np.uint16)
            r3_cnt = np.empty(int(r3_off[-1]), dtype=np.uint16)
            _scatter_sparse_u16(r3_idx, r3_cnt, r3_off[hit_positions], self.r3_offsets, self.r3_idx, self.r3_cnt, hi_pos)
            _scatter_sparse_u16(r3_idx, r3_cnt, r3_off[miss_positions], miss_feats.r3_offsets, miss_feats.r3_idx, miss_feats.r3_cnt, miss_local_idx)

            out = HybridSparse(
                r2_lens=r2_lens,
                r2_idx=r2_idx,
                r2_cnt=r2_cnt,
                r3_lens=r3_lens,
                r3_idx=r3_idx,
                r3_cnt=r3_cnt,
                maccs=maccs_out,
                desc=desc_out,
            )

        if log is not None:
            elapsed = time.perf_counter() - t0
            tag = f" [{label}]" if label else ""
            pct = 100.0 * n_hit / m
            if n_miss == 0:
                log(f"hybrid_cache{tag}: {n_hit:,}/{m:,} hits ({pct:.1f}%) in {elapsed:.1f}s")
            else:
                log(f"hybrid_cache{tag}: {n_hit:,}/{m:,} hits ({pct:.1f}%, {n_miss:,} live fallback) in {elapsed:.1f}s")
        return out


def _featurize_dedup(
    smiles_list: Sequence[Any],
    *,
    processes: int,
    strip_stereo: bool = False,
    log=None,
    label: str = "hybrid_fingerprints",
) -> HybridSparse:
    """Compute `HybridSparse` deduplicating repeated strings and restoring exact original order."""
    m = len(smiles_list)
    if m == 0:
        return concat_hybrid_sparse([])
    uniq: list[str] = []
    key_to_uid: dict[tuple[bool, Any], int] = {}
    pos = np.empty(m, dtype=np.int64)
    for i, s in enumerate(smiles_list):
        key = (True, s) if isinstance(s, str) else (False, None)
        uid = key_to_uid.get(key)
        if uid is None:
            uid = len(uniq)
            key_to_uid[key] = uid
            uniq.append(s if isinstance(s, str) else "")
        pos[i] = uid
    if len(uniq) == m:
        return hybrid_fingerprints(uniq, processes=processes, strip_stereo=strip_stereo, log=log, label=label)
    uf = hybrid_fingerprints(uniq, processes=processes, strip_stereo=strip_stereo, log=log, label=label)
    ok_out = uf.ok[pos]
    r2_len_raw, r2_idx, r2_cnt = _gather_sparse_u16(uf.r2_offsets, uf.r2_idx, uf.r2_cnt, pos)
    r3_len_raw, r3_idx, r3_cnt = _gather_sparse_u16(uf.r3_offsets, uf.r3_idx, uf.r3_cnt, pos)
    return HybridSparse(
        r2_lens=np.where(ok_out, r2_len_raw, -1).astype(np.int32),
        r2_idx=r2_idx,
        r2_cnt=r2_cnt,
        r3_lens=r3_len_raw.astype(np.int32),
        r3_idx=r3_idx,
        r3_cnt=r3_cnt,
        maccs=np.ascontiguousarray(uf.maccs[pos], dtype=np.uint8),
        desc=np.ascontiguousarray(uf.desc[pos], dtype=np.float32),
    )
