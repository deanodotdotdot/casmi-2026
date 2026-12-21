"""Retrieval for F7-AnaCross: instrumented reads, the reference structure table, the top-M structural search and the
reference spectra of the relatives.

Every file goes through `Manifest` (pipeline/evaluation/orthogonal_scorecard.OpenedPathManifest): it refuses any CASMI,
sealed_1_3 or external-check path and any path outside the allow-listed roots, and records each file with its size and
SHA-256. The reference file is memory-mapped by pipeline/isomer_rank/reference.Reference; its files are recorded here
before the reader opens them.

Structural search (`struct_topm`): per candidate, the m reference rows of highest stereo-free Morgan r2 2048 Tanimoto
>= tmin within |exact mass difference| <= window, skipping (a) every row the `allowed` mask excludes (the ban, the
validation split, keys without a usable spectrum, or at scoring time every member of the candidate's set) and (b) every
row whose key or ik14 equals one of the candidate's identity codes (strict non-self). Ties: the smaller row first.

Reference spectra (`RefSpectra`): a spectrum is usable when its adduct is a monomer, singly charged adduct
(analogue.monomer_adducts) and it has peaks. The representative spectrum of a (key, polarity) among the visible usable
spectra: non-enveda-180 spectra when there are any, then the canonical adduct ([M+H]+ / [M-H]-) when present, then the
collision energy closest to the median of the known ones (unknown energies last), then the most peaks, then the
smaller position.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from pipeline.evaluation import orthogonal_scorecard as OS
from pipeline.orth_anacross import common as C
from pipeline.paths import OUT

# The reference structure table (built by F7-AnalogueDiff; one row per reference key). Every caller may name another
# file; nothing here reads from another worktree.
ANADIFF_REF_TABLE = OUT / "orth_anacross" / "ref_structs_v1.parquet"
REF_META_NAME = "ref_meta.npz"
REF_META_FORMAT = "orth_anacross_ref_meta/v1"
REF_META_ARRAYS = ("is_e180", "ce_kind", "ce_val", "ce_known")
COMBINED_TABLE_NAME = "clean/combined.parquet"
E180_LIB = "enveda-180"
# Path tokens refused on top of OpenedPathManifest's CASMI / sealed_1_3 lock (a deny-list: nothing here is read).
CASMI_LOCK_EXTRA_TOKENS = ("external_check", "final_slice_t1_outcome")


class Manifest(OS.OpenedPathManifest):
    """OpenedPathManifest plus `record` for files opened by another reader, and the external-check lock."""

    def check(self, path: str | Path) -> Path:
        low = str(path).lower()
        if any(t in low for t in CASMI_LOCK_EXTRA_TOKENS):
            self.refused.append(str(path))
            raise PermissionError(f"orth_anacross lock: refused locked path {str(path)!r}")
        return super().check(path)

    def record(self, path: str | Path, kind: str) -> Path:
        p = self.check(path)
        self._record(p, kind)
        return p

    def read_npz(self, path: str | Path, keys: Sequence[str] | None = None) -> dict[str, np.ndarray]:
        p = self.check(path)
        with open(p, "rb") as fh:
            z = np.load(fh, allow_pickle=False)
            out = {k: z[k] for k in (keys if keys is not None else z.files)}
        self._record(p, "npz")
        return out


def open_reference(man: Manifest, path: str | Path):
    from pipeline.isomer_rank.reference import Reference

    for f in sorted(Path(path).iterdir()):
        if f.is_file():
            man.record(f, "reference_file")
    return Reference(path)


# ----------------------------------------------------------------------------- reference structures


class RefStructs:
    """Every reference key's stereo-stripped structure (the F7-AnalogueDiff table: key, stripped SMILES, ik14 of the
    stripped SMILES, exact mass, packed Morgan r2 2048 fingerprint)."""

    def __init__(self, keys, smiles, ik14, mass, fp) -> None:
        self.keys = np.asarray(keys, dtype=object)
        self.smiles = np.asarray(smiles, dtype=object)
        self.ik14 = np.asarray([k if isinstance(k, str) else "" for k in ik14], dtype=object)
        self.mass = np.asarray(mass, np.float64)
        self.fp = np.ascontiguousarray(fp, dtype=np.uint8)
        self.row = {k: i for i, k in enumerate(self.keys)}
        ids: dict[str, int] = {}
        self.key_code = np.array([ids.setdefault(str(k), len(ids)) for k in self.keys], np.int64)
        self.ik_code = np.array([ids.setdefault(str(k), len(ids)) if k else -1 for k in self.ik14], np.int64)
        self.id_space = ids
        self.mass_order = np.argsort(np.where(np.isfinite(self.mass), self.mass, np.inf), kind="stable").astype(np.int64)
        self.mass_sorted = np.where(np.isfinite(self.mass), self.mass, np.inf)[self.mass_order]
        self.pop = np.bitwise_count(self.fp).sum(-1, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.keys)

    def identity_codes(self, *names: str) -> list[int]:
        """Codes of the given keys / ik14s in this table's identity space (-1 for a name it does not hold)."""
        return [self.id_space.get(str(n), -1) if n else -1 for n in names]

    def rows_of_names(self, names: Iterable[str]) -> np.ndarray:
        """Rows whose key or ik14 is one of `names`."""
        s = {str(n) for n in names if n}
        codes = np.array(sorted(self.id_space[n] for n in s if n in self.id_space), np.int64)
        if not len(codes):
            return np.zeros(0, np.int64)
        return np.flatnonzero(np.isin(self.key_code, codes) | np.isin(self.ik_code, codes))

    @staticmethod
    def load(man: Manifest, path: str | Path = ANADIFF_REF_TABLE) -> "RefStructs":
        return RefStructs.from_frame(man.read_parquet(path))

    @staticmethod
    def from_parquet(path: str | Path) -> "RefStructs":
        """The table read without a manifest (production: pipeline/orth_anacross/prod_scorer.py)."""
        import pyarrow.parquet as pq

        return RefStructs.from_frame(pq.read_table(path, columns=["key", "smiles", "ik14", "mass", "fp"]).to_pandas())

    @staticmethod
    def from_frame(t: pd.DataFrame) -> "RefStructs":
        fp = np.frombuffer(b"".join(t["fp"].tolist()), np.uint8).reshape(len(t), C.FP_BYTES)
        return RefStructs(t["key"].astype(str).to_numpy(), t["smiles"].to_numpy(), t["ik14"].to_numpy(),
                          t["mass"].to_numpy(), fp)


def _popcount64(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


def _topm_kernel(cfp, cmass, cid, rfp, rmass_sorted, rorder, rkey, rik, rpop, allowed, m, tmin, window, out_idx, out_t):
    n = cfp.shape[0]
    w = cfp.shape[1]
    for i in numba.prange(n):
        for k in range(m):
            out_idx[i, k] = -1
            out_t[i, k] = 0.0
        if not np.isfinite(cmass[i]):
            continue
        cp = 0
        for k in range(w):
            cp += _popcount64(cfp[i, k])
        if cp == 0:
            continue
        lo = np.searchsorted(rmass_sorted, cmass[i] - window)
        hi = np.searchsorted(rmass_sorted, cmass[i] + window, side="right")
        for s in range(lo, hi):
            r = rorder[s]
            if allowed[r] == 0 or rpop[r] == 0:
                continue
            skip = False
            for c in range(cid.shape[1]):
                if cid[i, c] >= 0 and (rkey[r] == cid[i, c] or rik[r] == cid[i, c]):
                    skip = True
            if skip:
                continue
            inter = 0
            for k in range(w):
                inter += _popcount64(cfp[i, k] & rfp[r, k])
            t = inter / (cp + rpop[r] - inter)
            if t < tmin or t < out_t[i, m - 1] or (t == out_t[i, m - 1] and out_idx[i, m - 1] >= 0 and out_idx[i, m - 1] < r):
                continue
            pos = m - 1
            while pos > 0 and (out_t[i, pos - 1] < t or (out_t[i, pos - 1] == t and out_idx[i, pos - 1] > r)):
                out_t[i, pos] = out_t[i, pos - 1]
                out_idx[i, pos] = out_idx[i, pos - 1]
                pos -= 1
            out_t[i, pos] = t
            out_idx[i, pos] = r


try:
    import numba

    _popcount64 = numba.njit(inline="always", cache=True)(_popcount64)
    _topm_kernel = numba.njit(parallel=True, nogil=True, cache=True)(_topm_kernel)
except ImportError:  # pragma: no cover
    numba = None


def struct_topm(rs: RefStructs, cand_fp: np.ndarray, cand_mass: np.ndarray, cand_ids: np.ndarray,
                allowed: np.ndarray, m: int, tmin: float = C.STRUCT_MIN_T, window: float = C.STRUCT_WINDOW_DA,
                threads: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """(rows (n, m) into rs, -1 when none; Tanimoto (n, m)), best first. `cand_ids` (n, k) int64 identity codes
    (RefStructs.identity_codes; negatives never match); `allowed` (len(rs),) bool."""
    cfp = np.ascontiguousarray(np.asarray(cand_fp, np.uint8)).view(np.uint64)
    rfp = rs.fp.view(np.uint64)
    out_idx = np.full((len(cfp), m), -1, np.int64)
    out_t = np.zeros((len(cfp), m), np.float64)
    if len(cfp) == 0:
        return out_idx, out_t
    old = numba.get_num_threads()
    numba.set_num_threads(max(1, min(threads, numba.config.NUMBA_NUM_THREADS)))
    try:
        _topm_kernel(cfp, np.asarray(cand_mass, np.float64), np.ascontiguousarray(cand_ids, np.int64), rfp,
                     rs.mass_sorted, rs.mass_order, rs.key_code, rs.ik_code, rs.pop,
                     np.ascontiguousarray(allowed, np.uint8), int(m), float(tmin), float(window), out_idx, out_t)
    finally:
        numba.set_num_threads(old)
    return out_idx, out_t


# ----------------------------------------------------------------------------- reference spectra


def observation_keys_sha256(obs: np.ndarray) -> str:
    """SHA-256 of the reference's per-spectrum observation keys (fixed-width bytes, in file order)."""
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(np.asarray(obs)).tobytes()).hexdigest()


def spectrum_meta_from_frame(ref, meta: pd.DataFrame) -> tuple[dict[str, np.ndarray], int]:
    """Per reference spectrum (ref.n rows): is_e180, ce_kind, ce_val, ce_known from the cleaned table's
    observation_key, ingest_lib and collision_energy_ev columns; and the number of table rows matched."""
    n = ref.n
    out = {"is_e180": np.zeros(n, bool), "ce_kind": np.zeros(n, np.int8), "ce_val": np.zeros(n, np.float32),
           "ce_known": np.zeros(n, bool)}
    pos = ref.spectra_of_observation_keys(meta["observation_key"].astype(str).tolist())
    okp = pos >= 0
    p = pos[okp]
    out["is_e180"][p] = (meta["ingest_lib"].astype(str).to_numpy()[okp] == E180_LIB)
    ces = meta["collision_energy_ev"].to_numpy()[okp]
    for j, v in zip(p, ces):
        k, val, kn = C.ce_features(v)
        out["ce_kind"][j], out["ce_val"][j], out["ce_known"][j] = k, val, kn
    return out, int(okp.sum())


def _extra_parquet_paths(ref) -> list[Path]:
    return [Path(e["path"]) for e in (getattr(ref, "record", None) or {}).get("extra_parquets", []) if e.get("path")]


def spectrum_meta_from_npz(ref, ref_meta: str | Path | Mapping[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Per reference spectrum metadata from a compact ref_meta.npz (pipeline/orth_anacross/build_ref_meta.py), aligned
    to `ref`. When `ref` is the base reference (same count, same observation-key SHA-256) the arrays are used as
    stored. When `ref` carries extra spectra (Reference.with_extra_parquet merges them in key order), the extra
    spectra are found by their observation keys, the base spectra keep their relative order, the stored arrays are
    scattered onto them (checked by the SHA-256 of their observation keys) and every extra spectrum gets
    is_e180=False, ce_kind=0, ce_val=0, ce_known=False. Raises when the file does not describe `ref`'s base."""
    if isinstance(ref_meta, Mapping):
        z = dict(ref_meta)
        src = "mapping"
    else:
        with open(ref_meta, "rb") as fh:
            npz = np.load(fh, allow_pickle=False)
            z = {k: npz[k] for k in npz.files}
        src = str(ref_meta)
    n_base = int(np.asarray(z["n_ref"]).reshape(-1)[0])
    want = str(np.asarray(z["obs_keys_sha256"]).reshape(-1)[0])
    for k in REF_META_ARRAYS:
        if len(z[k]) != n_base:
            raise ValueError(f"ref_meta {src}: {k} has {len(z[k])} rows, n_ref {n_base}")
    obs = np.asarray(ref.spectrum_observation_key)
    info: dict[str, Any] = {"source": src, "n_ref": n_base, "n_reference_spectra": int(ref.n), "extra_spectra": 0}
    if int(ref.n) == n_base and observation_keys_sha256(obs) == want:
        base_pos = None
    else:
        extra_pos: list[np.ndarray] = []
        for ep in _extra_parquet_paths(ref):
            import pyarrow.parquet as pq

            ok = pq.read_table(ep, columns=["observation_key"]).column("observation_key").to_pylist()
            extra_pos.append(ref.spectra_of_observation_keys(ok))
        ex = np.unique(np.concatenate(extra_pos)) if extra_pos else np.zeros(0, np.int64)
        if (ex < 0).any():
            raise ValueError(f"ref_meta {src}: an extra spectrum's observation key is not in the reference")
        keep = np.ones(int(ref.n), bool)
        keep[ex] = False
        base_pos = np.flatnonzero(keep)
        if len(base_pos) != n_base or observation_keys_sha256(obs[base_pos]) != want:
            raise ValueError(f"ref_meta {src} does not describe this reference (n_ref {n_base}, reference spectra "
                             f"{ref.n}, extra spectra {len(ex)}): rebuild it with pipeline/orth_anacross/build_ref_meta.py")
        info["extra_spectra"] = int(len(ex))
    out = {}
    for k, dt in zip(REF_META_ARRAYS, (bool, np.int8, np.float32, bool)):
        a = np.asarray(z[k]).astype(dt, copy=False)
        if base_pos is None:
            out[k] = a.copy()
        else:
            full = np.zeros(int(ref.n), dt)
            full[base_pos] = a
            out[k] = full
    return out, info


class RefSpectra:
    """The reference file's spectra per key: usable rows, enveda-180 and collision-energy metadata, representative
    spectrum per (key, polarity) and the compact peaks of a spectrum. The metadata comes from the cleaned table
    (`meta`: observation_key, ingest_lib, collision_energy_ev) or from a compact ref_meta.npz (`ref_meta_npz`: path or
    mapping of arrays, see spectrum_meta_from_npz); with neither every spectrum is non-enveda-180 with an unknown
    collision energy."""

    def __init__(self, ref, meta: pd.DataFrame | None = None, log=print,
                 ref_meta_npz: str | Path | Mapping[str, Any] | None = None) -> None:
        from pipeline.isomer_rank import analogue as A

        t0 = time.time()
        self.ref = ref
        ok, sign, _shift = A.monomer_adducts(ref.adducts)
        code = np.asarray(ref.spectrum_adduct, np.int64)
        self.off = np.asarray(ref.spectrum_peak_starts, np.int64)
        self.n_peaks = np.diff(self.off)
        self.sign = np.where(ok[code] & (self.n_peaks > 0), sign[code], 0).astype(np.int8)
        self.spec_key = np.asarray(ref.spectrum_key, np.int64)
        assert np.all(np.diff(self.spec_key) >= 0), "reference spectra are not sorted by key"
        self.key_start = np.searchsorted(self.spec_key, np.arange(len(ref.keys) + 1))
        self.adduct_name = np.asarray(ref.adducts, dtype=object)
        self.canonical = np.array([(a == C.CANONICAL_ADDUCT[1]) or (a == C.CANONICAL_ADDUCT[-1]) for a in ref.adducts], bool)[code]
        self.adduct_vocab = np.array([C.adduct_id(a) for a in ref.adducts], np.int8)[code]
        self.prec = np.asarray(ref.spectrum_precursor_mz, np.float64)
        n = ref.n
        if meta is not None and ref_meta_npz is not None:
            raise ValueError("RefSpectra: pass meta or ref_meta_npz, not both")
        self.meta_rows_matched = 0
        self.meta_info: dict[str, Any] = {"source": None}
        if meta is not None:
            arrs, self.meta_rows_matched = spectrum_meta_from_frame(ref, meta)
            self.meta_info = {"source": "frame", "rows_matched": self.meta_rows_matched}
        elif ref_meta_npz is not None:
            arrs, self.meta_info = spectrum_meta_from_npz(ref, ref_meta_npz)
            self.meta_rows_matched = int(self.meta_info["n_ref"])
        else:
            arrs = {"is_e180": np.zeros(n, bool), "ce_kind": np.zeros(n, np.int8), "ce_val": np.zeros(n, np.float32),
                    "ce_known": np.zeros(n, bool)}
        self.is_e180, self.ce_kind, self.ce_val, self.ce_known = (arrs[k] for k in REF_META_ARRAYS)
        self.key_index = {k.decode() if isinstance(k, bytes) else str(k): i for i, k in enumerate(ref.keys)}
        self._rep_cache: dict[tuple[int, int], int] = {}
        log(f"reference spectra: {n:,} rows, {(self.sign != 0).sum():,} usable, {self.is_e180.sum():,} enveda-180, "
            f"metadata rows matched {self.meta_rows_matched:,} ({time.time() - t0:.0f} s)")

    def positions(self, kidx: int) -> np.ndarray:
        """Usable spectrum positions of key index kidx."""
        if kidx < 0:
            return np.zeros(0, np.int64)
        a, b = self.key_start[kidx], self.key_start[kidx + 1]
        p = np.arange(a, b, dtype=np.int64)
        return p[self.sign[p] != 0]

    def _choose(self, p: np.ndarray) -> int:
        if not len(p):
            return -1
        ne = p[~self.is_e180[p]]
        p = ne if len(ne) else p
        ca = p[self.canonical[p]]
        p = ca if len(ca) else p
        known = self.ce_known[p]
        if known.any():
            med = float(np.median(self.ce_val[p[known]]))
            dist = np.where(known, np.abs(self.ce_val[p] - med), np.inf)
        else:
            dist = np.zeros(len(p))
        o = np.lexsort((p, -self.n_peaks[p], dist))
        return int(p[o[0]])

    def representative(self, kidx: int, sign: int, hidden: np.ndarray | None = None) -> int:
        """The representative usable spectrum of (key index, polarity sign +1/-1) not in `hidden` (sorted positions);
        -1 when there is none."""
        p = self.positions(kidx)
        p = p[self.sign[p] == sign]
        if hidden is not None and len(hidden) and len(p):
            vis = ~np.isin(p, hidden)
            if not vis.all():
                return self._choose(p[vis])
        key = (int(kidx), int(sign))
        if key not in self._rep_cache:
            self._rep_cache[key] = self._choose(p)
        return self._rep_cache[key]

    def n_visible(self, kidx: int, hidden: np.ndarray | None = None) -> int:
        p = self.positions(kidx)
        if hidden is not None and len(hidden) and len(p):
            p = p[~np.isin(p, hidden)]
        return int(len(p))

    def e180_only(self, kidx: int, hidden: np.ndarray | None = None) -> bool:
        p = self.positions(kidx)
        if hidden is not None and len(hidden) and len(p):
            p = p[~np.isin(p, hidden)]
        return bool(len(p) and self.is_e180[p].all())

    def record(self, pos: int, top_k: int = C.MAX_R_PEAKS) -> dict:
        """Compact spectrum record of reference position `pos` (top-k peaks, max-normalized)."""
        a, b = self.off[pos], self.off[pos + 1]
        mz, it = C.prep_peaks(np.asarray(self.ref.peak_mz[a:b]), np.asarray(self.ref.peak_intensity[a:b]), top_k)
        return {"mz": mz, "int": it, "prec_mz": float(self.prec[pos]), "adduct": int(self.adduct_vocab[pos]),
                "polarity": 1 if self.sign[pos] > 0 else 2, "ce_kind": int(self.ce_kind[pos]),
                "ce_val": float(self.ce_val[pos]), "ce_known": bool(self.ce_known[pos])}


def read_reference_meta(man: Manifest, combined: str | Path) -> pd.DataFrame:
    return man.read_parquet(combined, columns=["observation_key", "ingest_lib", "collision_energy_ev"])
