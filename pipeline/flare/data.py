"""Zero-leakage data loading, sampling, and parallel compact-graph prefetching for FLARE.

Reuses the exact multi-polarity sim_factory + cleaned combined.parquet + exact-formula hard-negative
sampling logic of Ranker-v2, upgraded with:
  1. Superset zero-leakage ban list (exclude_keys.txt, exclude_alias_keys.txt, final_slice_t1.txt +
     aliases via load_protected, identity_registry protected groups + CASMI/Enveda/TIMS Bench tags,
     and unseen dev primary-denominator answers) enforced by both full key and 14-char prefix, with
     explicit runtime assertions (0 overlap across real train, val, simulated, and hard negatives).
  2. Parallel spawn worker pool with per-worker bounded CompactGraphCache for high-throughput
     Graphormer batch assembly (keeps A100 saturated without uploading multi-GB precomputed graphs).
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import time
from concurrent.futures import Future, ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from clean.adducts import ADDUCTS
from clean.instruments import instrument_class as _instrument_class
from pipeline.flare.graph_data import (
    CompactGraphCache,
    check_simulable_smiles,
    collate_compact_graphs,
    featurize_compact_graph,
    pin_graph_batch,
    strip_stereo_smiles,
    validate_compact_graph_batch,
)
from pipeline.isomer_rank.featurise import (
    ADDUCT_VOCAB,
    ENERGY_BIN_EV,
    ENERGY_UNKNOWN,
    INSTRUMENT_VOCAB,
    INSTRUMENT_VOCAB_V31,
    INTENSITY_TRANSFORMS,
    N_ENERGY_BINS,
    N_PEAKS,
    PRECURSOR_INTENSITY,
    SIMULATED_INSTRUMENT_ID,
    UNKNOWN_ID,
    Batch,
    energy_multihot,
    instrument_id,
)

_ADDUCT_MAP = {a: i for i, a in enumerate(ADDUCTS)}
_INSTRUMENT_MAP = {c: i for i, c in enumerate(INSTRUMENT_VOCAB)}
_INSTRUMENT_MAP_V31 = {c: i for i, c in enumerate(INSTRUMENT_VOCAB_V31)}
LIBRARY_COLUMNS = [
    "molecule_key",
    "adduct",
    "instrument_class",
    "collision_energy_ev",
    "precursor_mz",
    "ms2_mzs",
    "ms2_normalized_intensities",
]
ENVEDA_180 = "enveda-180"
PPM = 5.0


def key_hash(key: str) -> int:
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big")


def read_key_file(path: str | Path, *, required: bool = True) -> set[str]:
    p = Path(path)
    if not p.is_file():
        if required:
            raise FileNotFoundError(f"Required key exclusion file not found: {p}")
        return set()
    return {line.strip() for line in p.read_text().splitlines() if line.strip() and not line.startswith("#")}


def resolve_identity_registry_path(eval_root: str | Path | None = None) -> Path:
    """Resolve `identity_registry.parquet` dynamically via `pipeline.evaluation.catalog.index` (no hardcoded build hash)."""
    from pipeline.evaluation import catalog

    idx = catalog.index(eval_root) if eval_root is not None else catalog.index()
    global_dir = idx.get("global_dir")
    if not global_dir:
        raise FileNotFoundError("evaluation catalog index has no 'global_dir' entry for identity_registry.parquet")
    reg_path = Path(global_dir) / "identity_registry.parquet"
    if not reg_path.is_file():
        raise FileNotFoundError(f"Resolved identity_registry.parquet does not exist: {reg_path}")
    return reg_path


def assert_zero_leakage(
    name: str,
    keys: list[str] | set[str],
    banned: set[str],
    banned14: set[str],
    ik14s: list[str] | None = None,
) -> dict[str, int]:
    """Hard runtime zero-leakage assertion on both full key and 14-char InChIKey block."""
    hit_full = sum(1 for k in keys if k in banned)
    hit_14 = sum(1 for k in keys if k[:14] in banned14)
    hit_ik14 = sum(1 for ik in (ik14s or ()) if ik and ik[:14] in banned14)
    if hit_full or hit_14 or hit_ik14:
        raise RuntimeError(
            f"ZERO-LEAKAGE VIOLATION in {name}: full={hit_full}, key14={hit_14}, ik14={hit_ik14}"
        )
    return {"checked": len(keys), "hit_full": 0, "hit_key14": 0, "hit_ik14": 0}


def build_banned_key_set(
    frozen_dir: Path,
    identity_registry_path: Path | None = None,
    dev_unseen_answer_keys: set[str] | None = None,
    *,
    require_identity_registry: bool = True,
) -> tuple[set[str], dict[str, int]]:
    """Build the superset zero-leakage exclusion set WITHOUT ever reading CASMI spectrum/eval files.

    Fail-closed: raises `FileNotFoundError` if `exclude_keys.txt`, `exclude_alias_keys.txt`,
    `final_slice_t1.txt`, or `identity_registry.parquet` is missing. When `identity_registry_path`
    is None and `require_identity_registry=True`, resolves it dynamically via `resolve_identity_registry_path()`.
    """
    from pipeline.evaluation.identity import load_protected

    fdir = Path(frozen_dir)
    if not (fdir / "final_slice_t1.txt").is_file():
        raise FileNotFoundError(f"Required held-out list not found: {fdir / 'final_slice_t1.txt'}")
    ex_txt = read_key_file(fdir / "exclude_keys.txt", required=True)
    ex_alias = read_key_file(fdir / "exclude_alias_keys.txt", required=True)
    prot = set(load_protected(fdir)["keys"])
    if not prot:
        raise RuntimeError(f"load_protected({fdir}) returned zero protected keys")

    ex_reg: set[str] = set()
    reg_p: Path | None = Path(identity_registry_path) if identity_registry_path is not None else None
    if reg_p is None and require_identity_registry:
        reg_p = resolve_identity_registry_path()
    if reg_p is not None:
        if not reg_p.is_file():
            raise FileNotFoundError(f"Required identity_registry.parquet not found: {reg_p}")
        reg = pq.read_table(reg_p, columns=["key", "datasets", "protected_group"]).to_pandas()
        ds_str = reg["datasets"].astype(str)
        mask = reg["protected_group"].astype(bool) | ds_str.str.contains(
            "casmi2022_transfer|casmi2017|enveda_natural_products|timsbench_plant_standards",
            case=False,
        )
        ex_reg = set(reg.loc[mask, "key"].tolist())

    ex_dev = set(dev_unseen_answer_keys or ())
    banned = ex_txt | ex_alias | prot | ex_reg | ex_dev
    counts = {
        "exclude_keys": len(ex_txt),
        "exclude_alias_keys": len(ex_alias),
        "protected_final_slice_t1": len(prot),
        "identity_registry_banned": len(ex_reg),
        "unseen_dev_answers": len(ex_dev),
        "total_unique": len(banned),
        "total_unique14": len({k[:14] for k in banned}),
    }
    return banned, counts


def verify_banned_keys_cover_holdouts(
    banned: set[str],
    *,
    frozen_dir: Path | None = None,
    identity_registry_path: Path | None = None,
) -> dict[str, int]:
    """Verify a pre-built banned-key set covers 100% of CASMI 2022, CASMI 2017, Enveda, TIMS Bench, and final_slice_t1.

    Raises `FileNotFoundError` if any holdout source is missing and `RuntimeError` if any holdout key or 14-char
    InChIKey prefix is uncovered. Never reads CASMI spectrum or evaluation files directly.
    """
    from pipeline.paths import INPUTS

    fdir = Path(frozen_dir) if frozen_dir is not None else (INPUTS.parent / "legacy-pipeline" / "benchmark" / "frozen")
    reg_p = Path(identity_registry_path) if identity_registry_path is not None else resolve_identity_registry_path()
    required_keys, counts = build_banned_key_set(fdir, reg_p, require_identity_registry=True)
    banned14 = {k[:14] for k in banned}
    missing_full = sorted(required_keys - banned)
    missing_14 = sorted({k[:14] for k in required_keys} - banned14)
    if missing_full or missing_14:
        raise RuntimeError(
            f"Banned key set is incomplete against holdouts: missing_full={len(missing_full)} "
            f"(e.g. {missing_full[:3]}), missing_14={len(missing_14)} (e.g. {missing_14[:3]})"
        )
    return {
        "checked_required": len(required_keys),
        "missing_full": 0,
        "missing_14": 0,
        **counts,
    }


def split_val_neg_pool_keys(
    val_keys: list[str],
    ik14_of: dict[str, str],
    frac: float,
    banned: set[str],
    banned14: set[str],
) -> tuple[set[str], set[str], set[str], set[str]]:
    """Deterministically split internal validation molecules into `(in_keys, out_keys, in_v14, out_v14)`.

    Groups validation molecules by connected components of `{k[:14], ik14_of[k][:14]}` using union-find so
    NO `inchikey14` alias ever splits across `val_in_neg_pool` and `val_out_neg_pool`, and puts BOTH `k[:14]`
    and `inchikey14` into `in_v14` / `out_v14`. Fails closed if any key or 14-char prefix hits `banned`/`banned14`
    or if `in_v14` intersects `out_v14`.
    """
    frac_f = float(frac)
    if not (0.0 <= frac_f <= 1.0):
        raise ValueError(f"val_in_neg_pool_frac must lie in [0, 1], got {frac}")
    if not val_keys:
        return set(), set(), set(), set()

    parent: dict[str, str] = {}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for vk in val_keys:
        k14 = vk[:14]
        parent.setdefault(k14, k14)
        ik = str(ik14_of.get(vk) or "")[:14]
        if ik:
            parent.setdefault(ik, ik)
            _union(k14, ik)

    comp_keys: dict[str, list[str]] = {}
    comp_toks: dict[str, set[str]] = {}
    for vk in val_keys:
        r = _find(vk[:14])
        comp_keys.setdefault(r, []).append(vk)
        toks = comp_toks.setdefault(r, set())
        toks.add(vk[:14])
        ik = str(ik14_of.get(vk) or "")[:14]
        if ik:
            toks.add(ik)

    ordered_roots = sorted(comp_keys.keys(), key=lambda r: key_hash(min(comp_toks[r])))
    n_in_groups = int(round(len(ordered_roots) * frac_f))
    in_roots = set(ordered_roots[:n_in_groups])

    in_keys: set[str] = {vk for r in in_roots for vk in comp_keys[r]}
    out_keys: set[str] = {vk for r in ordered_roots if r not in in_roots for vk in comp_keys[r]}
    in_v14: set[str] = {t for r in in_roots for t in comp_toks[r]}
    out_v14: set[str] = {t for r in ordered_roots if r not in in_roots for t in comp_toks[r]}

    if (
        not in_keys.isdisjoint(out_keys)
        or not in_v14.isdisjoint(out_v14)
        or not in_keys.isdisjoint(banned)
        or not in_v14.isdisjoint(banned14)
        or not out_keys.isdisjoint(banned)
        or not out_v14.isdisjoint(banned14)
    ):
        raise RuntimeError("ZERO-LEAKAGE VIOLATION in split_val_neg_pool_keys")
    return in_keys, out_keys, in_v14, out_v14


def drop_conditions(
    adduct: np.ndarray,
    instrument: np.ndarray,
    energy: np.ndarray,
    p: float,
    rng: np.random.Generator,
    p_energy: float | None = None,
    *,
    preserve_instrument_ids: tuple[int, ...] = (),
):
    adduct, instrument, energy = adduct.copy(), instrument.copy(), energy.copy()
    p_energy = p if p_energy is None else p_energy
    n = len(adduct)
    if p > 0:
        adduct[rng.random(n) < p] = UNKNOWN_ID["adduct"]
        drop_inst = rng.random(n) < p
        if preserve_instrument_ids:
            for pid in preserve_instrument_ids:
                drop_inst &= instrument != int(pid)
        instrument[drop_inst] = UNKNOWN_ID["instrument"]
    if p_energy > 0:
        hit = rng.random(n) < p_energy
        energy[hit] = 0
        energy[hit, ENERGY_UNKNOWN] = 1
    return adduct, instrument, energy


def pin_spec_batch(batch: Batch) -> Batch:
    return Batch(
        batch.spec.pin_memory(),
        batch.adduct.pin_memory(),
        batch.instrument.pin_memory(),
        batch.energy.pin_memory(),
    )


def move_spec_batch(batch: Batch, device: str | torch.device, non_blocking: bool = False) -> Batch:
    return Batch(
        batch.spec.to(device, non_blocking=non_blocking),
        batch.adduct.to(device, non_blocking=non_blocking),
        batch.instrument.to(device, non_blocking=non_blocking),
        batch.energy.to(device, non_blocking=non_blocking),
    )


class SpectrumStore:
    """Flat contiguous spectrum store matching Ranker-v2 vectorized batch assembly."""

    def __init__(
        self,
        mz: np.ndarray,
        it: np.ndarray,
        offsets: np.ndarray,
        precursor: np.ndarray,
        adduct: np.ndarray,
        instrument: np.ndarray,
        energy: np.ndarray,
        molecule: np.ndarray,
        intensity_transform: str = "linear",
    ):
        if intensity_transform not in INTENSITY_TRANSFORMS:
            raise ValueError(f"unknown intensity_transform {intensity_transform!r}")
        self.mz = mz.astype(np.float32, copy=False)
        self.it = it.astype(np.float32, copy=False)
        self.offsets = offsets.astype(np.int64, copy=False)
        self.precursor = precursor.astype(np.float64, copy=False)
        self.adduct = adduct.astype(np.int64, copy=False)
        self.instrument = instrument.astype(np.int64, copy=False)
        self.energy = energy.astype(np.uint8, copy=False)
        self.molecule = molecule.astype(np.int64, copy=False)
        self.intensity_transform = intensity_transform
        self.n = len(precursor)

    def __len__(self) -> int:
        return self.n

    def spectra(self, rows, intensity_transform: str | None = None) -> np.ndarray:
        tf = self.intensity_transform if intensity_transform is None else intensity_transform
        rows = np.asarray(rows, dtype=np.int64)
        n_rows = len(rows)
        if n_rows == 0:
            return np.zeros((0, N_PEAKS + 1, 2), dtype=np.float32)

        out = np.zeros((n_rows, N_PEAKS + 1, 2), dtype=np.float32)
        out[:, 0, 0] = self.precursor[rows]
        out[:, 0, 1] = PRECURSOR_INTENSITY
        starts = self.offsets[rows]
        lengths = self.offsets[rows + 1] - starts

        short_idx = np.flatnonzero((lengths > 0) & (lengths <= N_PEAKS))
        if len(short_idx):
            s_starts = starts[short_idx]
            s_lens = lengths[short_idx]
            ends = np.cumsum(s_lens)
            total = int(ends[-1])
            base = ends - s_lens
            src = np.repeat(s_starts - base, s_lens) + np.arange(total, dtype=np.int64)
            row_id = np.repeat(short_idx, s_lens)
            col_id = np.arange(total, dtype=np.int64) - np.repeat(base, s_lens) + 1
            mz_g = self.mz[src]
            it_g = self.it[src].astype(np.float64)
            it_max = np.maximum.reduceat(it_g, base)
            denom = np.repeat(np.where(it_max > 0.0, it_max, 1.0), s_lens)
            norm = it_g / denom
            if tf == "sqrt":
                norm = np.sqrt(np.clip(norm, 0.0, 1.0))
            out[row_id, col_id, 0] = mz_g
            out[row_id, col_id, 1] = norm

        long_idx = np.flatnonzero(lengths > N_PEAKS)
        for j in long_idx.tolist():
            r = int(rows[j])
            a, b = int(self.offsets[r]), int(self.offsets[r + 1])
            mz = self.mz[a:b].astype(np.float64)
            it = self.it[a:b].astype(np.float64)
            keep = np.sort(np.argsort(it)[-N_PEAKS:])
            mz, it = mz[keep], it[keep]
            it_max = it.max()
            norm = it / it_max if it_max > 0.0 else it
            if tf == "sqrt":
                norm = np.sqrt(np.clip(norm, 0.0, 1.0))
            out[j, 1 : 1 + N_PEAKS, 0] = mz
            out[j, 1 : 1 + N_PEAKS, 1] = norm
        return out

    def batch(
        self,
        rows,
        condition_dropout: float = 0.0,
        rng: np.random.Generator | None = None,
        energy_dropout: float | None = None,
        intensity_transform: str | None = None,
        preserve_instrument_ids: tuple[int, ...] = (),
    ) -> Batch:
        rows = np.asarray(rows, dtype=np.int64)
        adduct, instrument, energy = self.adduct[rows], self.instrument[rows], self.energy[rows]
        if condition_dropout > 0 or (energy_dropout or 0) > 0:
            adduct, instrument, energy = drop_conditions(
                adduct,
                instrument,
                energy,
                condition_dropout,
                rng or np.random.default_rng(),
                energy_dropout,
                preserve_instrument_ids=preserve_instrument_ids,
            )
        return Batch(
            torch.from_numpy(self.spectra(rows, intensity_transform=intensity_transform)),
            torch.from_numpy(adduct.copy()),
            torch.from_numpy(instrument.copy()),
            torch.from_numpy(energy.astype(np.float32)),
        )

    @classmethod
    def from_arrow(
        cls,
        t: pa.Table,
        molecule_index: dict[str, int],
        intensity_transform: str = "linear",
        *,
        instrument_override: str | int | None = None,
        allow_simulated_instrument: bool = False,
    ) -> "SpectrumStore":
        mz_col = t.column("ms2_mzs").combine_chunks()
        it_col = t.column("ms2_normalized_intensities").combine_chunks()
        offsets = mz_col.offsets.to_numpy().astype(np.int64)
        mz = mz_col.flatten().to_numpy(zero_copy_only=False).astype(np.float32)
        it = it_col.flatten().to_numpy(zero_copy_only=False).astype(np.float32)
        precursor = t.column("precursor_mz").to_numpy(zero_copy_only=False).astype(np.float64)
        unk_a = UNKNOWN_ID["adduct"]
        adduct = np.fromiter((_ADDUCT_MAP.get(a, unk_a) for a in t.column("adduct").to_pylist()), np.int64, t.num_rows)
        if instrument_override is not None:
            ov_id = (
                int(instrument_override)
                if isinstance(instrument_override, (int, np.integer))
                else instrument_id(str(instrument_override), allow_simulated=True)
            )
            instrument = np.full(t.num_rows, ov_id, dtype=np.int64)
        else:
            inst_map = _INSTRUMENT_MAP_V31 if allow_simulated_instrument else _INSTRUMENT_MAP
            instrument = np.fromiter(
                (
                    inst_map[a] if a in inst_map else instrument_id(a, allow_simulated=allow_simulated_instrument)
                    for a in t.column("instrument_class").to_pylist()
                ),
                np.int64,
                t.num_rows,
            )
        if t.num_rows:
            e_cache: dict[tuple | None, int] = {}
            e_table: list[np.ndarray] = []
            e_idx = np.empty(t.num_rows, dtype=np.int64)
            for row_i, ev in enumerate(t.column("collision_energy_ev").to_pylist()):
                if ev is None:
                    key: tuple | None = None
                elif isinstance(ev, (list, tuple, np.ndarray)):
                    key = tuple(ev)
                else:
                    key = (ev,)
                idx = e_cache.get(key)
                if idx is None:
                    idx = len(e_table)
                    e_table.append(energy_multihot(ev))
                    e_cache[key] = idx
                e_idx[row_i] = idx
            energy = np.stack(e_table)[e_idx]
        else:
            energy = np.zeros((0, N_ENERGY_BINS + 1), np.uint8)
        molecule = np.fromiter((molecule_index[k] for k in t.column("molecule_key").to_pylist()), np.int64, t.num_rows)
        return cls(mz, it, offsets, precursor, adduct, instrument, energy, molecule, intensity_transform=intensity_transform)

    @classmethod
    def concat(cls, stores: list["SpectrumStore"]) -> "SpectrumStore":
        stores = [s for s in stores if s.n]
        if not stores:
            return cls(
                np.zeros(0, np.float32),
                np.zeros(0, np.float32),
                np.zeros(1, np.int64),
                np.zeros(0),
                np.zeros(0, np.int64),
                np.zeros(0, np.int64),
                np.zeros((0, N_ENERGY_BINS + 1), np.uint8),
                np.zeros(0, np.int64),
            )
        offsets = [stores[0].offsets]
        for s in stores[1:]:
            offsets.append(s.offsets[1:] + offsets[-1][-1])
        return cls(
            np.concatenate([s.mz for s in stores]),
            np.concatenate([s.it for s in stores]),
            np.concatenate(offsets),
            np.concatenate([s.precursor for s in stores]),
            np.concatenate([s.adduct for s in stores]),
            np.concatenate([s.instrument for s in stores]),
            np.concatenate([s.energy for s in stores]),
            np.concatenate([s.molecule for s in stores]),
            intensity_transform=stores[0].intensity_transform,
        )

    def rows_by_molecule(self, n_molecules: int) -> list[np.ndarray]:
        order = np.argsort(self.molecule, kind="stable")
        bounds = np.searchsorted(self.molecule[order], np.arange(n_molecules + 1))
        return [order[bounds[i] : bounds[i + 1]] for i in range(n_molecules)]


def alternate(first: list, second: list) -> list:
    out = []
    for i in range(max(len(first), len(second))):
        if i < len(first):
            out.append(first[i])
        if i < len(second):
            out.append(second[i])
    return out


def interleave(n_first: int, n_second: int) -> list[int]:
    n = n_first + n_second
    return [int((i + 1) * n_second // n > i * n_second // n) for i in range(n)] if n else []


class MoleculeSampler:
    def __init__(
        self,
        rows_by_molecule: list[np.ndarray],
        batch_size: int,
        rng: np.random.Generator,
        masses: np.ndarray | None = None,
        synthetic: np.ndarray | None = None,
        synthetic_cap: float = 0.3,
        batch_mode: str = "mixed",
        row_sampling: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ):
        self.rows = rows_by_molecule
        self.batch_size = int(batch_size)
        self.rng = rng
        self.batch_mode = batch_mode
        self._row_sampling = row_sampling
        self.n = len(rows_by_molecule)
        self.masses = None if masses is None else np.asarray(masses, dtype=np.float64)
        self.synthetic = np.zeros(self.n, bool) if synthetic is None else np.asarray(synthetic, bool)
        self.synthetic_cap = float(synthetic_cap)
        n_syn = int(self.synthetic.sum())
        n_rest = self.n - n_syn
        if self.synthetic_cap >= 1.0 or n_rest == 0:
            self.n_synthetic_kept = n_syn
        else:
            self.n_synthetic_kept = min(n_syn, int(np.floor(self.synthetic_cap / (1.0 - self.synthetic_cap) * n_rest)))
        self.n_epoch = n_rest + self.n_synthetic_kept

    def epoch_molecules(self) -> np.ndarray:
        rest = np.flatnonzero(~self.synthetic)
        syn = np.flatnonzero(self.synthetic)
        if self.n_synthetic_kept < len(syn):
            syn = self.rng.choice(syn, self.n_synthetic_kept, replace=False)
        return np.concatenate([rest, syn])

    def batches_per_epoch(self) -> int:
        b = self.batch_size
        if self.batch_mode == "mixed":
            half = self.n_epoch // 2
            return -(-half // b) + -(-(self.n_epoch - half) // b)
        return -(-self.n_epoch // b)

    def _cut(self, order: np.ndarray) -> list[np.ndarray]:
        return [order[i : i + self.batch_size] for i in range(0, len(order), self.batch_size)]

    def _mass_batches(self, mols: np.ndarray) -> list[np.ndarray]:
        order = mols[np.argsort(self.masses[mols], kind="stable")]
        offset = int(self.rng.integers(self.batch_size)) if len(order) > self.batch_size else 0
        batches = self._cut(np.roll(order, -offset))
        self.rng.shuffle(batches)
        return batches

    def batches(self) -> list[np.ndarray]:
        mols = self.epoch_molecules()
        if self.batch_mode == "random":
            return self._cut(self.rng.permutation(mols))
        if self.batch_mode == "mass":
            return self._mass_batches(mols)
        perm = self.rng.permutation(mols)
        half = len(perm) // 2
        return alternate(self._mass_batches(perm[:half]), self._cut(perm[half:]))

    def epoch(self):
        if self._row_sampling is None:
            for mols in self.batches():
                rows = np.array([self.rows[m][self.rng.integers(len(self.rows[m]))] for m in mols], dtype=np.int64)
                yield mols, rows
        else:
            off, frows, fcdf = self._row_sampling
            for mols in self.batches():
                u = self.rng.random(len(mols))
                rows = np.empty(len(mols), dtype=np.int64)
                for i, m in enumerate(mols):
                    a, b = int(off[m]), int(off[m + 1])
                    pos = a + int(np.searchsorted(fcdf[a:b], u[i], side="right"))
                    rows[i] = frows[pos if pos < b else b - 1]
                yield mols, rows


class SubsetSampler(MoleculeSampler):
    def __init__(
        self,
        rows_by_molecule: list[np.ndarray],
        batch_size: int,
        rng: np.random.Generator,
        masses: np.ndarray,
        n_epoch: int,
        batch_mode: str = "mixed",
        row_sampling: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ):
        super().__init__(rows_by_molecule, batch_size, rng, masses, None, 1.0, batch_mode, row_sampling=row_sampling)
        self.n_epoch = max(0, min(int(n_epoch), self.n))

    def epoch_molecules(self) -> np.ndarray:
        return self.rng.choice(self.n, self.n_epoch, replace=False) if self.n_epoch < self.n else np.arange(self.n)


def build_row_sampling_cdfs(
    rows_by_molecule: list[np.ndarray],
    row_groups: np.ndarray,
    group_weights: dict[int, float],
    n_groups: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_mol = len(rows_by_molecule)
    lengths = np.fromiter((len(r) for r in rows_by_molecule), dtype=np.int64, count=n_mol)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    total = int(offsets[-1])
    if total == 0:
        return offsets, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
    flat_rows = np.concatenate(rows_by_molecule).astype(np.int64, copy=False)
    mol_ids = np.repeat(np.arange(n_mol, dtype=np.int64), lengths)
    grp_ids = np.asarray(row_groups, dtype=np.int64)[flat_rows]
    gw = np.zeros(n_groups, dtype=np.float64)
    for g, w in group_weights.items():
        gw[int(g)] = float(w)
    flat_mg = mol_ids * n_groups + grp_ids
    mg_counts = np.bincount(flat_mg, minlength=n_mol * n_groups)
    row_w = gw[grp_ids] / np.maximum(mg_counts[flat_mg], 1)
    mol_sum = np.bincount(mol_ids, weights=row_w, minlength=n_mol)
    zero_mol = (mol_sum <= 0.0) & (lengths > 0)
    if zero_mol.any():
        row_w = np.where(zero_mol[mol_ids], 1.0, row_w)
        mol_sum = np.where(zero_mol, lengths.astype(np.float64), mol_sum)
    probs = row_w / mol_sum[mol_ids]
    cs_full = np.concatenate([[0.0], np.cumsum(probs)])
    flat_cdf = cs_full[1:] - np.repeat(cs_full[offsets[:-1]], lengths)
    non_empty = lengths > 0
    flat_cdf[offsets[1:][non_empty] - 1] = 1.0
    return offsets, flat_rows, flat_cdf


def resolve_simulated_manifest(manifest_path: Path, molecules_override: str = "") -> tuple[list[tuple[str, Path]], Path]:
    manifest = json.loads(manifest_path.read_text())
    datasets = manifest.get("datasets") or {}
    sources: list[tuple[str, Path]] = []
    for name, info in datasets.items():
        raw = Path(str(info["path"]))
        p = raw if raw.is_file() else (manifest_path.parent / raw.name)
        sources.append((str(name), p))
    if molecules_override:
        mol_path = Path(molecules_override)
    else:
        raw_m = Path(str((manifest.get("molecules_table") or {}).get("path", "simulated_molecules.parquet")))
        mol_path = raw_m if raw_m.is_file() else (manifest_path.parent / raw_m.name)
    return sources, mol_path


def resolve_simulated_manifests(
    manifest_spec: str | Path | list[str | Path],
    molecules_override: str = "",
) -> tuple[list[tuple[str, Path]], list[Path]]:
    """Resolve one or more comma-separated simulation manifests (`sim_factory` + `sim_factory_v2` + future stores).

    Returns `(sources, mol_table_paths)` where `sources` is a list of unique `(source_name, spectra_parquet_path)`
    pairs and `mol_table_paths` is a deduplicated list of `simulated_molecules.parquet` paths.
    """
    if isinstance(manifest_spec, (list, tuple)):
        raw_items = [str(x).strip() for x in manifest_spec if str(x).strip()]
    else:
        raw_items = [x.strip() for x in str(manifest_spec or "").split(",") if x.strip()]
    if not raw_items:
        return [], []

    mol_overrides = [x.strip() for x in str(molecules_override or "").split(",") if x.strip()]
    sources: list[tuple[str, Path]] = []
    seen_names: set[str] = set()
    mol_paths: list[Path] = []
    seen_mol_paths: set[str] = set()

    for idx, item in enumerate(raw_items):
        p = Path(item)
        if not p.is_file():
            raise FileNotFoundError(f"simulated manifest/parquet not found: {p}")
        if p.suffix.lower() == ".json":
            override_i = mol_overrides[idx] if idx < len(mol_overrides) else (mol_overrides[0] if len(mol_overrides) == 1 and len(raw_items) == 1 else "")
            src_i, mp_i = resolve_simulated_manifest(p, override_i)
            tag = p.parent.name or f"m{idx}"
            for sname, spath in src_i:
                out_name = sname if sname not in seen_names else f"{tag}__{sname}"
                seen_names.add(out_name)
                sources.append((out_name, spath))
            mp_key = str(mp_i.resolve())
            if mp_key not in seen_mol_paths:
                seen_mol_paths.add(mp_key)
                mol_paths.append(mp_i)
        else:
            sname = p.stem if p.stem not in seen_names else f"s{idx}__{p.stem}"
            seen_names.add(sname)
            sources.append((sname, p))
            if idx < len(mol_overrides):
                mp_i = Path(mol_overrides[idx])
            elif len(mol_overrides) == 1:
                mp_i = Path(mol_overrides[0])
            else:
                mp_i = p.parent / "simulated_molecules.parquet"
            mp_key = str(mp_i.resolve())
            if mp_key not in seen_mol_paths:
                seen_mol_paths.add(mp_key)
                mol_paths.append(mp_i)
    return sources, mol_paths


def parse_adduct_weights(spec: str, source_names: list[str]) -> dict[int, float] | None:
    spec = (spec or "").strip()
    if not spec:
        return None
    src_idx = {name: i for i, name in enumerate(source_names)}
    out: dict[int, float] = {}
    for item in spec.split(","):
        k, sep, v = item.strip().rpartition(":")
        if not sep or k.strip() not in src_idx:
            raise ValueError(f"cannot parse simulated_adduct_weights {spec!r} for {source_names}")
        out[src_idx[k.strip()]] = float(v.strip())
    return out


def parse_adduct_or_source_weights(spec: str, source_names: list[str]) -> tuple[str, dict[int, float]] | None:
    """Parse simulated sampling weights keyed by EITHER source names OR canonical adduct names (e.g. `[M+H]+:40,...`)."""
    spec = (spec or "").strip()
    if not spec:
        return None
    items = [x.strip() for x in spec.split(",") if x.strip()]
    parsed: list[tuple[str, float]] = []
    for item in items:
        k, sep, v = item.rpartition(":")
        if not sep or not k.strip():
            raise ValueError(f"cannot parse simulated weights item {item!r} in {spec!r}")
        parsed.append((k.strip(), float(v.strip())))
    src_idx = {name: i for i, name in enumerate(source_names)}
    if all(k in src_idx for k, _ in parsed):
        return "source", {src_idx[k]: w for k, w in parsed}
    ad_idx = {a: i for i, a in enumerate(ADDUCT_VOCAB)}
    if all(k in ad_idx or k == "__other__" for k, _ in parsed):
        other_w = 1.0
        raw_map: dict[str, float] = {}
        for k, w in parsed:
            if k == "__other__":
                other_w = w
            else:
                raw_map[k] = w
        return "adduct", {i: float(raw_map.get(a, other_w)) for i, a in enumerate(ADDUCT_VOCAB)}
    raise ValueError(f"cannot parse simulated weights {spec!r} against sources={source_names} or ADDUCT_VOCAB")


class ExactFormulaGraphSampler:
    """Zero-leakage exact-formula constitutional isomer hard-negative sampler returning SMILES for Graphormer."""

    def __init__(
        self,
        keys: list[str],
        ik14s: list[str],
        smiles: list[str],
        mol_fidx: np.ndarray,
        mol_ik14: list[str],
        lib_off: np.ndarray,
        lib_rows: np.ndarray,
        ann_off: np.ndarray,
        ann_rows: np.ndarray,
        pub_off: np.ndarray,
        pub_rows: np.ndarray,
        summary_dict: dict[str, Any],
    ):
        self.keys = keys
        self.keys14 = [k[:14] for k in keys]
        self.ik14s = [ik[:14] for ik in ik14s]
        self.smiles = smiles
        self.mol_fidx = mol_fidx.astype(np.int32, copy=False)
        self.mol_ik14 = [ik[:14] for ik in mol_ik14]
        self.lib_off, self.lib_rows = lib_off, lib_rows
        self.ann_off, self.ann_rows = ann_off, ann_rows
        self.pub_off, self.pub_rows = pub_off, pub_rows
        self.summary = summary_dict

    @classmethod
    def load(
        cls,
        negatives_path: Path,
        train_formulas_path: Path,
        train_keys: list[str],
        banned: set[str],
        banned14: set[str],
        log=print,
        *,
        extra_negatives: list[tuple[int | None, str, str, str]] | None = None,
        strip_stereo: bool = False,
    ) -> "ExactFormulaGraphSampler":
        t0 = time.time()
        tmf = pq.read_table(train_formulas_path, columns=["molecule_key", "formula_key", "inchikey14"])
        tmf_map = dict(
            zip(
                tmf.column("molecule_key").to_pylist(),
                zip(
                    tmf.column("formula_key").to_numpy(zero_copy_only=False).tolist(),
                    tmf.column("inchikey14").to_pylist(),
                ),
            )
        )
        mol_fk = np.zeros(len(train_keys), dtype=np.uint64)
        mol_ik14 = [""] * len(train_keys)
        for i, k in enumerate(train_keys):
            v = tmf_map.get(k)
            if v is not None:
                mol_fk[i] = int(v[0])
                mol_ik14[i] = str(v[1] or "")[:14]
        used_fks = {int(x) for x in np.unique(mol_fk) if x > 0}

        tbl = pq.read_table(
            negatives_path,
            columns=["formula_key", "molecule_key", "inchikey14", "smiles", "annotated", "in_library"],
        )
        fk_all = tbl.column("formula_key").to_numpy(zero_copy_only=False)
        keys_raw = tbl.column("molecule_key").to_pylist()
        ik_raw = tbl.column("inchikey14").to_pylist()
        # Filter strictly to used formulas AND strictly exclude any key/ik14 in banned14
        keep_mask = np.fromiter(
            (
                (int(f) in used_fks)
                and (k not in banned)
                and (k[:14] not in banned14)
                and (not ik or ik[:14] not in banned14)
                for f, k, ik in zip(fk_all, keys_raw, ik_raw)
            ),
            dtype=bool,
            count=len(fk_all),
        )
        dropped_banned = int((~keep_mask).sum())
        tbl = tbl.filter(pa.array(keep_mask))
        fk_kept = tbl.column("formula_key").to_numpy(zero_copy_only=False)
        keys_kept = tbl.column("molecule_key").to_pylist()
        ik_kept = tbl.column("inchikey14").to_pylist()
        smi_kept = tbl.column("smiles").to_pylist()
        ann_kept = tbl.column("annotated").to_numpy(zero_copy_only=False).astype(bool)
        lib_kept = tbl.column("in_library").to_numpy(zero_copy_only=False).astype(bool)

        # Optional injection of non-banned `val_in_neg_pool` decoys (tagged annotated=True, in_library=False -> ann_rows)
        # so production `exact_formula_negatives_clean.parquet` (which pre-stripped val_keys) exposes the in-pool split
        # as decoys identically to unseen annotated hidden-test molecules!
        n_extra_requested = 0
        n_extra_shared_formula = 0
        n_extra_injected = 0
        n_extra_in_sampler = 0
        if extra_negatives:
            existing_fk_k: set[tuple[int, str]] = {(int(f), k) for f, k in zip(fk_kept.tolist(), keys_kept)}
            existing_fk_ik14: set[tuple[int, str]] = {
                (int(f), str(ik)[:14]) for f, ik in zip(fk_kept.tolist(), ik_kept) if ik
            }
            inj_fk: list[int] = []
            inj_keys: list[str] = []
            inj_ik: list[str] = []
            inj_smi: list[str] = []
            for fk_opt, mk, ik_opt, smi in extra_negatives:
                if not mk or not smi:
                    continue
                n_extra_requested += 1
                fk_val = int(fk_opt) if (fk_opt is not None and int(fk_opt) > 0) else 0
                ik14 = str(ik_opt or "")[:14]
                tmf_v = tmf_map.get(mk)
                if tmf_v is not None:
                    if fk_val <= 0:
                        fk_val = int(tmf_v[0])
                    if not ik14:
                        ik14 = str(tmf_v[1] or "")[:14]
                if mk in banned or mk[:14] in banned14 or (ik14 and ik14 in banned14):
                    raise RuntimeError(
                        f"ZERO-LEAKAGE VIOLATION: banned/excluded key passed in extra_negatives: {mk} (ik14={ik14})"
                    )
                if fk_val <= 0 or fk_val not in used_fks:
                    continue
                n_extra_shared_formula += 1
                if (fk_val, mk) in existing_fk_k or (ik14 and (fk_val, ik14) in existing_fk_ik14):
                    n_extra_in_sampler += 1
                    continue
                smi_use = strip_stereo_smiles(smi) if strip_stereo else smi
                if not smi_use:
                    continue
                inj_fk.append(fk_val)
                inj_keys.append(mk)
                inj_ik.append(ik14)
                inj_smi.append(smi_use)
                existing_fk_k.add((fk_val, mk))
                if ik14:
                    existing_fk_ik14.add((fk_val, ik14))
                n_extra_injected += 1
                n_extra_in_sampler += 1

            if inj_keys:
                fk_kept = np.concatenate([fk_kept, np.asarray(inj_fk, dtype=fk_kept.dtype)])
                keys_kept.extend(inj_keys)
                ik_kept.extend(inj_ik)
                smi_kept.extend(inj_smi)
                ann_kept = np.concatenate([ann_kept, np.ones(len(inj_keys), dtype=bool)])
                lib_kept = np.concatenate([lib_kept, np.zeros(len(inj_keys), dtype=bool)])

        assert_zero_leakage("exact_formula_negatives", keys_kept, banned, banned14, ik_kept)

        uniq_fks = np.unique(fk_kept)
        fidx_of_row = np.searchsorted(uniq_fks, fk_kept).astype(np.int32)
        n_f = len(uniq_fks)

        def _csr(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            rows = np.flatnonzero(mask).astype(np.int32)
            if len(rows) == 0:
                return np.zeros(n_f + 1, dtype=np.int64), np.zeros(0, dtype=np.int32)
            fi = fidx_of_row[rows]
            order = np.argsort(fi, kind="stable")
            rows = rows[order]
            counts = np.bincount(fi, minlength=n_f)
            return np.concatenate([[0], np.cumsum(counts, dtype=np.int64)]), rows

        lib_off, lib_rows = _csr(lib_kept)
        ann_off, ann_rows = _csr(ann_kept & ~lib_kept)
        pub_off, pub_rows = _csr(~ann_kept)

        if n_f > 0:
            pos = np.searchsorted(uniq_fks, mol_fk)
            found = (mol_fk > 0) & (pos < n_f) & (uniq_fks[np.minimum(pos, n_f - 1)] == mol_fk)
            mol_fidx = np.where(found, pos, -1).astype(np.int32)
        else:
            mol_fidx = np.full(len(train_keys), -1, dtype=np.int32)

        n_matched = int((mol_fidx >= 0).sum())
        summary = {
            "rows": len(keys_kept),
            "formulas": int(n_f),
            "in_library_rows": int(len(lib_rows)),
            "annotated_nonlib_rows": int(len(ann_rows)),
            "pubchem_only_rows": int(len(pub_rows)),
            "filtered_out_unused_or_banned": dropped_banned,
            "extra_negatives_requested": n_extra_requested,
            "extra_negatives_shared_formula": n_extra_shared_formula,
            "extra_negatives_injected": n_extra_injected,
            "extra_negatives_in_sampler": n_extra_in_sampler,
            "train_molecules_matched": n_matched,
            "train_molecules_total": len(train_keys),
            "runtime_leakage": 0,
            "load_s": round(time.time() - t0, 1),
        }
        log(
            f"exact-formula negatives: {summary['rows']:,} rows across {n_f:,} formulas "
            f"(matched {n_matched:,}/{len(train_keys):,}, extra_in_sampler={n_extra_in_sampler:,}, "
            f"injected={n_extra_injected:,}, runtime_leakage=0, {summary['load_s']} s)"
        )
        return cls(
            keys_kept, ik_kept, smi_kept, mol_fidx, mol_ik14,
            lib_off, lib_rows, ann_off, ann_rows, pub_off, pub_rows, summary,
        )

    def _filter(self, rows: np.ndarray, batch_excluded14: set[str]) -> np.ndarray:
        if len(rows) == 0 or not batch_excluded14:
            return rows
        k14, ik14 = self.keys14, self.ik14s
        keep = [r for r in rows.tolist() if k14[r] not in batch_excluded14 and (not ik14[r] or ik14[r] not in batch_excluded14)]
        return np.array(keep, dtype=np.int32) if len(keep) != len(rows) else rows

    def sample_smiles(
        self,
        molecules: np.ndarray,
        k: int,
        pubchem_share: float,
        library_share: float,
        rng: np.random.Generator,
        batch_excluded14: set[str],
        max_total_neg: int = 384,
    ) -> list[str]:
        """Draw up to `k` exact-formula hard negatives per positive, capped at `max_total_neg` unique SMILES."""
        mols = np.asarray(molecules, dtype=np.int64)
        want_pub = int(round(k * pubchem_share))
        picked: list[np.ndarray] = []

        for m in mols:
            fidx = int(self.mol_fidx[m])
            if fidx < 0:
                continue
            pub_r = self._filter(self.pub_rows[self.pub_off[fidx] : self.pub_off[fidx + 1]], batch_excluded14)
            ann_r = self._filter(self.ann_rows[self.ann_off[fidx] : self.ann_off[fidx + 1]], batch_excluded14)
            lib_r = (
                self._filter(self.lib_rows[self.lib_off[fidx] : self.lib_off[fidx + 1]], batch_excluded14)
                if library_share > 0.0
                else np.zeros(0, dtype=np.int32)
            )
            got_pub = min(want_pub, len(pub_r))
            if got_pub:
                picked.append(pub_r if got_pub >= len(pub_r) else rng.choice(pub_r, got_pub, replace=False))
            want_ann = int(k) - got_pub
            if want_ann > 0:
                if library_share <= 0.0:
                    got_ann = min(want_ann, len(ann_r))
                    if got_ann:
                        picked.append(ann_r if got_ann >= len(ann_r) else rng.choice(ann_r, got_ann, replace=False))
                else:
                    want_lib = int(round(want_ann * library_share))
                    got_lib = min(want_lib, len(lib_r))
                    got_ann = min(want_ann - got_lib, len(ann_r))
                    got_lib = min(want_ann - got_ann, len(lib_r))
                    if got_lib:
                        picked.append(lib_r if got_lib >= len(lib_r) else rng.choice(lib_r, got_lib, replace=False))
                    if got_ann:
                        picked.append(ann_r if got_ann >= len(ann_r) else rng.choice(ann_r, got_ann, replace=False))

        if not picked:
            return []
        uniq = np.unique(np.concatenate(picked))
        if max_total_neg > 0 and len(uniq) > max_total_neg:
            uniq = rng.choice(uniq, max_total_neg, replace=False)

        seen_k: set[str] = set()
        out_smis: list[str] = []
        for r in uniq.tolist():
            kf = self.keys[r]
            if self.keys14[r] in batch_excluded14 or (self.ik14s[r] and self.ik14s[r] in batch_excluded14):
                raise RuntimeError("ExactFormulaGraphSampler self/batch hit invariant violated")
            if kf not in seen_k:
                seen_k.add(kf)
                out_smis.append(self.smiles[r])
        return out_smis

    def sample_smiles_with_owners(
        self,
        molecules: np.ndarray,
        k: int,
        pubchem_share: float,
        library_share: float,
        rng: np.random.Generator,
        batch_excluded14: set[str],
        max_total_neg: int = 1024,
    ) -> tuple[list[str], np.ndarray]:
        """Draw up to `k` exact-formula hard negatives per positive, preserving the owning positive batch index.

        When total draws exceed `max_total_neg`, performs balanced round-robin selection across positives (shuffled
        order) so every positive keeps an even share of its own exact-formula isomers, and deduplicates `(key, owner)`
        cleanly. Returns `(neg_smiles, owner_pos_idx)` where `owner_pos_idx` has shape `(len(neg_smiles),)` int64.
        """
        mols = np.asarray(molecules, dtype=np.int64)
        want_pub = int(round(k * pubchem_share))
        per_pos: list[list[int]] = []

        for m in mols:
            fidx = int(self.mol_fidx[m])
            if fidx < 0:
                per_pos.append([])
                continue
            pub_r = self._filter(self.pub_rows[self.pub_off[fidx] : self.pub_off[fidx + 1]], batch_excluded14)
            ann_r = self._filter(self.ann_rows[self.ann_off[fidx] : self.ann_off[fidx + 1]], batch_excluded14)
            lib_r = (
                self._filter(self.lib_rows[self.lib_off[fidx] : self.lib_off[fidx + 1]], batch_excluded14)
                if library_share > 0.0
                else np.zeros(0, dtype=np.int32)
            )
            chosen: list[np.ndarray] = []
            got_pub = min(want_pub, len(pub_r))
            if got_pub:
                chosen.append(pub_r if got_pub >= len(pub_r) else rng.choice(pub_r, got_pub, replace=False))
            want_ann = int(k) - got_pub
            if want_ann > 0:
                if library_share <= 0.0:
                    got_ann = min(want_ann, len(ann_r))
                    if got_ann:
                        chosen.append(ann_r if got_ann >= len(ann_r) else rng.choice(ann_r, got_ann, replace=False))
                else:
                    want_lib = int(round(want_ann * library_share))
                    got_lib = min(want_lib, len(lib_r))
                    got_ann = min(want_ann - got_lib, len(ann_r))
                    got_lib = min(want_ann - got_ann, len(lib_r))
                    if got_lib:
                        chosen.append(lib_r if got_lib >= len(lib_r) else rng.choice(lib_r, got_lib, replace=False))
                    if got_ann:
                        chosen.append(ann_r if got_ann >= len(ann_r) else rng.choice(ann_r, got_ann, replace=False))
            if chosen:
                rows_p = np.unique(np.concatenate(chosen))
                rng.shuffle(rows_p)
                per_pos.append(rows_p.tolist())
            else:
                per_pos.append([])

        # Balanced round-robin across positives up to max_total_neg
        out_smis: list[str] = []
        out_owners: list[int] = []
        seen_pair: set[tuple[str, int]] = set()
        pos_order = rng.permutation(len(mols)).tolist() if len(mols) else []
        round_i = 0
        cap = int(max_total_neg) if max_total_neg > 0 else (len(mols) * max(int(k), 1))
        while len(out_smis) < cap:
            added = False
            for pos_i in pos_order:
                lst = per_pos[pos_i]
                if round_i < len(lst):
                    r = lst[round_i]
                    if self.keys14[r] in batch_excluded14 or (self.ik14s[r] and self.ik14s[r] in batch_excluded14):
                        raise RuntimeError("ExactFormulaGraphSampler self/batch hit invariant violated")
                    pair = (self.keys[r], pos_i)
                    if pair not in seen_pair:
                        seen_pair.add(pair)
                        out_smis.append(self.smiles[r])
                        out_owners.append(pos_i)
                        if len(out_smis) >= cap:
                            break
                    added = True
            if not added:
                break
            round_i += 1

        return out_smis, np.array(out_owners, dtype=np.int64)


# ---------------------------------------------------------------------------------------------------
# Parallel Graph Featurization Worker Pool (spawn-safe, per-worker bounded LRU cache)
# ---------------------------------------------------------------------------------------------------

_WORKER_CACHE: CompactGraphCache | None = None


def _pin_worker_threads() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def _init_graph_worker(cache_size: int, strip_stereo: bool = False) -> None:
    global _WORKER_CACHE
    _pin_worker_threads()
    _WORKER_CACHE = CompactGraphCache(
        max_size=cache_size,
        canonicalized=False,
        fp16_x=True,
        strip_stereo=bool(strip_stereo),
    )


def _init_feat_worker() -> None:
    _pin_worker_threads()


def _worker_build_step(payload: tuple) -> tuple:
    """Featurize and collate positive + optional hard-negative SMILES inside a spawn worker."""
    if len(payload) == 4:
        pos_smiles, pos_canonicalized, neg_smiles, return_neg_kept = payload
    else:
        pos_smiles, pos_canonicalized, neg_smiles = payload
        return_neg_kept = False
    assert _WORKER_CACHE is not None
    pos_graphs = []
    for s in pos_smiles:
        g = _WORKER_CACHE.get(s) if not pos_canonicalized else _get_canon(_WORKER_CACHE, s)
        if g is None:
            raise RuntimeError(f"positive molecule failed compact graph featurization: {s!r}")
        pos_graphs.append(g)
    pos_batch = collate_compact_graphs(pos_graphs)
    validate_compact_graph_batch(pos_batch)

    neg_batch = None
    kept_neg_idx: list[int] = []
    if neg_smiles:
        neg_graphs = []
        for idx_n, s in enumerate(neg_smiles):
            g = _WORKER_CACHE.get(s)
            if g is not None:
                neg_graphs.append(g)
                kept_neg_idx.append(idx_n)
        if neg_graphs:
            neg_batch = collate_compact_graphs(neg_graphs)
            validate_compact_graph_batch(neg_batch)
    if return_neg_kept:
        return pos_batch, neg_batch, np.array(kept_neg_idx, dtype=np.int64)
    return pos_batch, neg_batch


def _get_canon(cache: CompactGraphCache, smiles: str) -> dict[str, Any] | None:
    if smiles in cache._cache:
        cache.hits += 1
        cache._cache.move_to_end(smiles)
        return cache._cache[smiles]
    cache.misses += 1
    val = featurize_compact_graph(
        smiles,
        canonicalized=True,
        strip_stereo=cache.strip_stereo,
        fp16_x=cache.fp16_x,
    )
    if cache.max_size > 0:
        cache._cache[smiles] = val
        if len(cache._cache) > cache.max_size:
            cache._cache.popitem(last=False)
    return val


def _worker_simulable_chunk(smiles_list: list[str]) -> list[str | None]:
    return [check_simulable_smiles(s, strip_stereo=False) for s in smiles_list]


def _worker_simulable_chunk_strip_stereo(smiles_list: list[str]) -> list[str | None]:
    return [check_simulable_smiles(s, strip_stereo=True) for s in smiles_list]


def filter_simulable_parallel(
    smiles_list: list[str],
    processes: int = 8,
    *,
    strip_stereo: bool = False,
) -> list[str | None]:
    ss = bool(strip_stereo)
    if processes <= 1 or len(smiles_list) < 500:
        return [check_simulable_smiles(s, strip_stereo=ss) for s in smiles_list]
    chunk = 512
    chunks = [smiles_list[i : i + chunk] for i in range(0, len(smiles_list), chunk)]
    fn = _worker_simulable_chunk_strip_stereo if ss else _worker_simulable_chunk
    out: list[str | None] = []
    with get_context("spawn").Pool(processes=processes, initializer=_init_feat_worker) as pool:
        for part in pool.map(fn, chunks):
            out.extend(part)
    return out


class ParallelGraphFeaturizer:
    """Persistent spawn worker pool with bounded per-worker LRU cache for overlapping Graphormer prep with GPU."""

    def __init__(self, workers: int = 8, cache_size_per_worker: int = 80000, *, strip_stereo: bool = False):
        self.workers = int(workers)
        self.cache_size = int(cache_size_per_worker)
        self.strip_stereo = bool(strip_stereo)
        self._pool: ProcessPoolExecutor | None = None
        self._local_cache: CompactGraphCache | None = None

    def start(self) -> None:
        if self.workers > 0 and self._pool is None:
            self._pool = ProcessPoolExecutor(
                max_workers=self.workers,
                mp_context=get_context("spawn"),
                initializer=_init_graph_worker,
                initargs=(self.cache_size, self.strip_stereo),
            )
        elif self.workers <= 0 and self._local_cache is None:
            self._local_cache = CompactGraphCache(
                max_size=self.cache_size,
                canonicalized=False,
                fp16_x=True,
                strip_stereo=self.strip_stereo,
            )

    def submit(
        self,
        pos_smiles: list[str],
        pos_canonicalized: bool = True,
        neg_smiles: list[str] | None = None,
        return_neg_kept: bool = False,
    ) -> Future | tuple:
        payload = (pos_smiles, bool(pos_canonicalized), neg_smiles or [], bool(return_neg_kept))
        if self._pool is not None:
            return self._pool.submit(_worker_build_step, payload)
        assert self._local_cache is not None
        pos_graphs = [_get_canon(self._local_cache, s) if pos_canonicalized else self._local_cache.get(s) for s in pos_smiles]
        pos_batch = collate_compact_graphs([g for g in pos_graphs if g is not None])
        validate_compact_graph_batch(pos_batch)
        neg_batch = None
        kept_neg_idx: list[int] = []
        if neg_smiles:
            ng = []
            for idx_n, s in enumerate(neg_smiles):
                g = self._local_cache.get(s)
                if g is not None:
                    ng.append(g)
                    kept_neg_idx.append(idx_n)
            if ng:
                neg_batch = collate_compact_graphs(ng)
                validate_compact_graph_batch(neg_batch)
        if return_neg_kept:
            return (pos_batch, neg_batch, np.array(kept_neg_idx, dtype=np.int64))
        return (pos_batch, neg_batch)

    def resolve(self, handle: Future | tuple, pin_memory: bool = False) -> tuple:
        res = handle.result() if isinstance(handle, Future) else handle
        if len(res) == 3:
            pos_batch, neg_batch, kept_neg_idx = res
            if pin_memory:
                pos_batch = pin_graph_batch(pos_batch)
                if neg_batch is not None:
                    neg_batch = pin_graph_batch(neg_batch)
            return pos_batch, neg_batch, kept_neg_idx
        pos_batch, neg_batch = res
        if pin_memory:
            pos_batch = pin_graph_batch(pos_batch)
            if neg_batch is not None:
                neg_batch = pin_graph_batch(neg_batch)
        return pos_batch, neg_batch

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None


def _worker_featurize_list(args: tuple) -> tuple[int, list[dict[str, Any] | None]]:
    if len(args) == 4:
        idx, smis, canon, strip_stereo = args
    else:
        idx, smis, canon = args
        strip_stereo = False
    return idx, [featurize_compact_graph(s, canonicalized=canon, strip_stereo=strip_stereo, fp16_x=True) for s in smis]


def featurize_smiles_parallel(
    smiles_list: list[str],
    processes: int = 8,
    canonicalized: bool = False,
    strip_stereo: bool = False,
    log=None,
) -> list[dict[str, Any] | None]:
    """Featurize unique SMILES in parallel with small IPC chunks (256) and 1-thread workers (zero OpenMP livelock)."""
    n = len(smiles_list)
    ss = bool(strip_stereo)
    if processes <= 1 or n < 256:
        return [featurize_compact_graph(s, canonicalized=canonicalized, strip_stereo=ss, fp16_x=True) for s in smiles_list]
    chunk = 256
    tasks = [(i // chunk, smiles_list[i : i + chunk], canonicalized, ss) for i in range(0, n, chunk)]
    ordered: list[list[dict[str, Any] | None] | None] = [None] * len(tasks)
    done = 0
    t0 = time.monotonic()
    with get_context("spawn").Pool(processes=processes, initializer=_init_feat_worker) as pool:
        for idx, part in pool.imap_unordered(_worker_featurize_list, tasks, chunksize=1):
            ordered[idx] = part
            done += len(part)
            if log is not None and (done % 25600 < chunk or done == n):
                log(f"  featurized {done:,}/{n:,} graphs ({done / max(time.monotonic() - t0, 1e-6):.0f} mol/s)")
    out: list[dict[str, Any] | None] = []
    for part in ordered:
        assert part is not None
        out.extend(part)
    return out


class FlareTrainingData:
    """All training & validation data for FLARE with explicit zero-leakage assertions."""

    def __init__(
        self,
        *,
        library_path: Path,
        pool_a_path: Path,
        library_keys_path: Path | None,
        banned_keys_path: Path,
        simulated_manifest: Path | None,
        simulated_molecules_path: Path | None,
        simulated_adduct_weights: str,
        exact_formula_negatives: Path | None,
        train_molecule_formulas: Path | None,
        n_val_molecules: int = 3000,
        val_eval_rest_cap: int = 1000,
        val_eval_syn_cap: int = 400,
        n_train_molecules: int | None = None,
        n_simulated_molecules: int | None = None,
        intensity_transform: str = "linear",
        strip_stereo: bool = False,
        use_simulated_inst_token: bool = False,
        processes: int = 8,
        log=print,
    ):
        t0 = time.time()
        self.strip_stereo = bool(strip_stereo)
        self.use_simulated_inst_token = bool(use_simulated_inst_token)
        self.banned = read_key_file(banned_keys_path, required=True)
        self.banned14 = {k[:14] for k in self.banned}
        if not self.banned:
            raise RuntimeError(f"banned_keys_path is empty: {banned_keys_path}")

        # 1. Read real cleaned library molecule table
        lib_tbl = pq.read_table(library_path, columns=["molecule_key", "normalized_smiles", "exact_mass"] if "exact_mass" in pq.read_schema(library_path).names else ["molecule_key", "normalized_smiles"])
        row_keys = lib_tbl.column("molecule_key").to_pylist()
        row_smiles = lib_tbl.column("normalized_smiles").to_pylist()
        has_mass = "exact_mass" in lib_tbl.column_names
        row_mass = lib_tbl.column("exact_mass").to_numpy(zero_copy_only=False) if has_mass else None
        smiles_of: dict[str, str] = {}
        mass_of: dict[str, float] = {}
        for i, (k, s) in enumerate(zip(row_keys, row_smiles)):
            if k not in smiles_of:
                smiles_of[k] = s
                if row_mass is not None:
                    mass_of[k] = float(row_mass[i])
        all_lib_keys = set(smiles_of.keys())

        # Deterministic hash split strictly excluding ALL banned keys (full AND 14-char prefix!)
        kept = sorted((k for k in all_lib_keys if k not in self.banned and k[:14] not in self.banned14), key=key_hash)
        val_keys_raw = kept[:n_val_molecules]
        train_keys_raw = kept[n_val_molecules:] if n_train_molecules is None else kept[n_val_molecules : n_val_molecules + n_train_molecules]

        # Enforce simulable_smiles on all real train + val molecules
        cand_lib_keys = train_keys_raw + val_keys_raw
        canon_list = filter_simulable_parallel(
            [smiles_of[k] for k in cand_lib_keys],
            processes=processes,
            strip_stereo=self.strip_stereo,
        )
        canon_of: dict[str, str] = {}
        for k, cs in zip(cand_lib_keys, canon_list):
            if cs is not None:
                canon_of[k] = cs

        train_keys = [k for k in train_keys_raw if k in canon_of]
        val_keys = [k for k in val_keys_raw if k in canon_of]
        dropped_unsim = len(cand_lib_keys) - (len(train_keys) + len(val_keys))

        # Identify enveda-180 only molecules
        if library_keys_path is not None and library_keys_path.is_file():
            lk = pq.read_table(library_keys_path)
            e180 = {k for k, e in zip(lk.column("molecule_key").to_pylist(), lk.column("enveda180_only").to_numpy(zero_copy_only=False)) if e}
        else:
            e180 = set()

        # 2. Load scrubbed simulated molecules (100% simulable & zero-leakage verified)
        self.n_library_train = len(train_keys)
        sim_keys: list[str] = []
        sim_sources: list[tuple[str, Path]] = []
        if simulated_manifest is not None and simulated_manifest.is_file():
            sim_sources, sim_mol_path = resolve_simulated_manifest(
                simulated_manifest, str(simulated_molecules_path) if simulated_molecules_path else ""
            )
            st = pq.read_table(sim_mol_path, columns=["molecule_key", "smiles", "exact_mass"])
            s_keys = st.column("molecule_key").to_pylist()
            s_smis = st.column("smiles").to_pylist()
            s_mass = st.column("exact_mass").to_numpy(zero_copy_only=False)
            assert_zero_leakage("simulated_molecules_raw", s_keys, self.banned, self.banned14)
            lib_overlap = sum(1 for k in s_keys if k in all_lib_keys)
            if lib_overlap > 0:
                raise RuntimeError(f"simulated_molecules has {lib_overlap} library overlaps")
            if n_simulated_molecules is not None:
                s_keys = s_keys[:n_simulated_molecules]
                s_smis = s_smis[:n_simulated_molecules]
                s_mass = s_mass[:n_simulated_molecules]
            if self.strip_stereo:
                s_smis_clean = filter_simulable_parallel(s_smis, processes=processes, strip_stereo=True)
                for k, cs, m in zip(s_keys, s_smis_clean, s_mass):
                    if cs is not None:
                        sim_keys.append(k)
                        canon_of[k] = cs
                        mass_of[k] = float(m)
            else:
                for k, s, m in zip(s_keys, s_smis, s_mass):
                    sim_keys.append(k)
                    canon_of[k] = s
                    mass_of[k] = float(m)
            train_keys = train_keys + sim_keys

        # Hard zero-leakage assertions on train & val!
        self.leakage_audit: dict[str, Any] = {
            "banned_total": len(self.banned),
            "banned14_total": len(self.banned14),
            "real_train": assert_zero_leakage("real_train", train_keys[: self.n_library_train], self.banned, self.banned14),
            "sim_train": assert_zero_leakage("sim_train", sim_keys, self.banned, self.banned14),
            "val": assert_zero_leakage("val", val_keys, self.banned, self.banned14),
        }

        self.molecules = train_keys + val_keys
        self.smiles = [canon_of[k] for k in self.molecules]
        self.n_train = len(train_keys)
        self.n_val = len(val_keys)
        self.index = {k: i for i, k in enumerate(self.molecules)}
        self.synthetic = np.fromiter((k in e180 for k in self.molecules), bool, len(self.molecules))
        self.simulated = np.zeros(len(self.molecules), bool)
        self.simulated[self.n_library_train : self.n_train] = True

        # Exact masses for mass-sorted near-isobar batches (from combined/sim or RDKit fallback)
        if any(k not in mass_of for k in self.molecules):
            from rdkit import Chem
            from rdkit.Chem.Descriptors import ExactMolWt

            for k, s in zip(self.molecules, self.smiles):
                if k not in mass_of:
                    mol = Chem.MolFromSmiles(s)
                    mass_of[k] = float(ExactMolWt(mol)) if mol is not None else 0.0
        self.masses = np.array([mass_of[k] for k in self.molecules], dtype=np.float64)

        log(
            f"molecules: {self.n_library_train:,} real train + {len(sim_keys):,} sim train + {self.n_val:,} val "
            f"(banned={len(self.banned):,}, dropped_unsimulable={dropped_unsim}, runtime_leakage=0)"
        )

        # 3. Load real + simulated spectra into flat SpectrumStore
        keep_real = set(self.molecules[: self.n_library_train]) | set(val_keys)
        mask_real = np.fromiter((k in keep_real for k in row_keys), bool, len(row_keys))
        real_parts: list[SpectrumStore] = []
        start = 0
        pf = pq.ParquetFile(library_path)
        for b in pf.iter_batches(batch_size=100_000, columns=LIBRARY_COLUMNS):
            m = mask_real[start : start + b.num_rows]
            start += b.num_rows
            if not m.any():
                continue
            t = pa.Table.from_batches([b]) if m.all() else pa.Table.from_batches([b]).filter(pa.array(m))
            real_parts.append(SpectrumStore.from_arrow(t, self.index, intensity_transform=intensity_transform))
        self.store = SpectrumStore.concat(real_parts)
        n_lib_spectra = self.store.n
        log(f"real spectra loaded: {n_lib_spectra:,} rows, {len(self.store.mz):,} peaks ({time.time() - t0:.1f} s)")

        self.sim_row_sampling = None
        if sim_keys and sim_sources:
            keep_sim = set(sim_keys)
            sim_parts: list[SpectrumStore] = []
            src_parts: list[np.ndarray] = []
            per_src: dict[str, int] = {}
            t_sim = time.time()
            for src_i, (src_name, src_path) in enumerate(sim_sources):
                cnt = 0
                f_sim = pq.ParquetFile(src_path)
                for b in f_sim.iter_batches(batch_size=200_000, columns=LIBRARY_COLUMNS):
                    t = pa.Table.from_batches([b])
                    if n_simulated_molecules is not None or self.strip_stereo:
                        m = np.fromiter((k in keep_sim for k in t.column("molecule_key").to_pylist()), bool, t.num_rows)
                        if not m.any():
                            continue
                        t = t if m.all() else t.filter(pa.array(m))
                    st_part = SpectrumStore.from_arrow(
                        t,
                        self.index,
                        intensity_transform=intensity_transform,
                        instrument_override=SIMULATED_INSTRUMENT_ID if self.use_simulated_inst_token else None,
                    )
                    sim_parts.append(st_part)
                    src_parts.append(np.full(st_part.n, src_i, dtype=np.int16))
                    cnt += st_part.n
                per_src[src_name] = cnt
            sim_store = SpectrumStore.concat(sim_parts)
            sim_src_ids = np.concatenate(src_parts) if src_parts else np.zeros(0, dtype=np.int16)
            self.store = SpectrumStore.concat([self.store, sim_store])
            del sim_store, sim_parts, src_parts
            log(f"simulated spectra loaded: {self.store.n - n_lib_spectra:,} rows {per_src} ({time.time() - t_sim:.1f} s)")
            self.rows = self.store.rows_by_molecule(len(self.molecules))
            w_map = parse_adduct_weights(simulated_adduct_weights, [n for n, _ in sim_sources])
            if w_map is not None:
                full_groups = np.full(self.store.n, -1, dtype=np.int64)
                full_groups[n_lib_spectra:] = sim_src_ids
                self.sim_row_sampling = build_row_sampling_cdfs(
                    self.rows[self.n_library_train : self.n_train], full_groups, w_map, len(sim_sources)
                )
                log(f"simulated weighted sampling: {simulated_adduct_weights}")
        else:
            self.rows = self.store.rows_by_molecule(len(self.molecules))

        # 4. Build validation candidate windows from pool_A (subsetted to val_eval_rest_cap + val_eval_syn_cap)
        self.val_eval_mols: np.ndarray = np.zeros(0, dtype=np.int64)
        self.val_windows: list[tuple[list[int], list[bool]]] = []
        self.val_cand_smiles: list[str] = []
        if self.n_val > 0 and pool_a_path.is_file():
            pool_tbl = pq.read_table(pool_a_path, columns=["molecule_key", "smiles", "exact_mass"])
            p_mass = pool_tbl.column("exact_mass").to_numpy(zero_copy_only=False).astype(np.float64)
            p_keys = pool_tbl.column("molecule_key").to_pylist()
            p_smis = pool_tbl.column("smiles").to_pylist()

            all_val_idx = np.arange(self.n_train, self.n_train + self.n_val, dtype=np.int64)
            val_syn_flag = self.synthetic[all_val_idx]
            rest_idx = all_val_idx[~val_syn_flag][:val_eval_rest_cap]
            syn_idx = all_val_idx[val_syn_flag][:val_eval_syn_cap]
            self.val_eval_mols = np.concatenate([rest_idx, syn_idx])

            v_masses = self.masses[self.val_eval_mols]
            lo = np.searchsorted(p_mass, v_masses * (1.0 - PPM * 1e-6))
            hi = np.searchsorted(p_mass, v_masses * (1.0 + PPM * 1e-6))

            cand_key_to_cid: dict[str, int] = {}
            cand_raw_smis: list[str] = []
            raw_windows: list[tuple[list[int], list[bool]]] = []
            for m_idx, a, b in zip(self.val_eval_mols.tolist(), lo.tolist(), hi.tolist()):
                own_k = self.molecules[m_idx]
                cids: list[int] = []
                is_self: list[bool] = []
                for r in range(a, b):
                    pk = p_keys[r]
                    if pk != own_k and (pk in self.banned or pk[:14] in self.banned14):
                        continue
                    cid = cand_key_to_cid.get(pk)
                    if cid is None:
                        cid = len(cand_raw_smis)
                        cand_key_to_cid[pk] = cid
                        cand_raw_smis.append(p_smis[r])
                    cids.append(cid)
                    is_self.append(pk == own_k)
                # Ensure answer itself is present even if pool_A missed it
                if not any(is_self):
                    cid = cand_key_to_cid.get(own_k)
                    if cid is None:
                        cid = len(cand_raw_smis)
                        cand_key_to_cid[own_k] = cid
                        cand_raw_smis.append(self.smiles[m_idx])
                    cids.append(cid)
                    is_self.append(True)
                raw_windows.append((cids, is_self))

            # Filter validation candidates to simulable SMILES
            val_canon = filter_simulable_parallel(
                cand_raw_smis,
                processes=processes,
                strip_stereo=self.strip_stereo,
            )
            old_to_new: dict[int, int] = {}
            for old_id, cs in enumerate(val_canon):
                if cs is not None:
                    old_to_new[old_id] = len(self.val_cand_smiles)
                    self.val_cand_smiles.append(cs)
            for cids, is_self in raw_windows:
                nc, ns = [], []
                for c, fl in zip(cids, is_self):
                    nid = old_to_new.get(c)
                    if nid is not None:
                        nc.append(nid)
                        ns.append(fl)
                self.val_windows.append((nc, ns))
            log(
                f"validation windows: {len(self.val_eval_mols):,} mols ({len(rest_idx):,} rest, {len(syn_idx):,} e180), "
                f"{len(self.val_cand_smiles):,} unique simulable pool_A candidates, "
                f"median window {np.median([len(w[0]) for w in self.val_windows]):.0f}"
            )

        # 5. Exact-formula constitutional isomer hard negatives
        self.exact_sampler: ExactFormulaGraphSampler | None = None
        if exact_formula_negatives is not None and exact_formula_negatives.is_file():
            tmf_p = train_molecule_formulas or exact_formula_negatives.with_name("train_molecule_formulas.parquet")
            self.exact_sampler = ExactFormulaGraphSampler.load(
                exact_formula_negatives,
                tmf_p,
                self.molecules[: self.n_train],
                self.banned,
                self.banned14,
                log=log,
            )
            self.leakage_audit["exact_formula_negatives"] = self.exact_sampler.summary["runtime_leakage"]

        log(f"FlareTrainingData ready in {time.time() - t0:.1f} s")
