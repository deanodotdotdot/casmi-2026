"""Structure features: Morgan count fingerprints (radius 2, 4,096 bits, count simulation on, chirality off) from
SMILES with RDKit's fingerprint generator, stored sparse (indices and counts) per molecule key in
build/ranker/fingerprints/<set>.parquet, densified on the fly with log1p counts. A SMILES that does not parse is
recorded in the set's `failures` and skipped, never zeroed. `exact_mass` gives the monoisotopic mass of the
structure as drawn, the quantity the pool's `exact_mass` column holds.
"""
from __future__ import annotations

from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

FP_BITS, FP_RADIUS = 4096, 2
_GEN = None
# Precomputed exact log1p LUT for all uint16 counts (bit-identical to np.log1p(cnt.astype(np.float32)))
_LOG1P_LUT = np.log1p(np.arange(65536, dtype=np.float32))


def _generator():
    global _GEN
    if _GEN is None:
        from rdkit import RDLogger
        from rdkit.Chem import rdFingerprintGenerator
        RDLogger.DisableLog("rdApp.*")
        _GEN = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_BITS, countSimulation=True, includeChirality=False)
    return _GEN


def _parse(smiles: str):
    from rdkit import Chem
    return Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None


def _fingerprint_of(mol) -> tuple[np.ndarray, np.ndarray]:
    nz = _generator().GetCountFingerprint(mol).GetNonzeroElements()
    idx = np.fromiter(sorted(nz), dtype=np.uint16, count=len(nz))
    cnt = np.fromiter((min(nz[i], 65535) for i in sorted(nz)), dtype=np.uint16, count=len(nz))
    return idx, cnt


def fingerprint(smiles: str) -> tuple[np.ndarray, np.ndarray] | None:
    """(indices, counts) of the Morgan count fingerprint, both uint16 and sorted by index; None when RDKit cannot parse."""
    mol = _parse(smiles)
    if mol is None:
        return None
    return _fingerprint_of(mol)


def exact_mass(smiles: str) -> float | None:
    """Monoisotopic mass of the structure as drawn (RDKit ExactMolWt); None when it does not parse."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    return None if mol is None else float(Descriptors.ExactMolWt(mol))


def _fp_and_mass(smiles: str):
    """fingerprint(smiles) and exact_mass(smiles) from one parse of the SMILES (the fingerprint leaves the atoms and their
    hydrogens as parsed, so the mass is the one a second parse gives; tests/test_ranker.py checks both on the pool's
    rows; results/rankers/perf/README.md: the second parse was 40 % of the tier-B fingerprinting)."""
    from rdkit.Chem import Descriptors
    mol = _parse(smiles)
    if mol is None:
        return None, None, None
    idx, cnt = _fingerprint_of(mol)
    return idx, cnt, float(Descriptors.ExactMolWt(mol))


def densify(idx: np.ndarray, cnt: np.ndarray, bits: int = FP_BITS) -> np.ndarray:
    """One dense float32 vector with log1p of the counts."""
    out = np.zeros(bits, np.float32)
    out[idx.astype(np.int64)] = np.log1p(cnt.astype(np.float32))
    return out


class FingerprintSet:
    """Sparse fingerprints of a set of molecules keyed by molecule key, with their exact masses."""

    def __init__(self, keys: list[str], offsets: np.ndarray, idx: np.ndarray, cnt: np.ndarray, mass: np.ndarray, failures: list[str] | None = None):
        self.keys = list(keys)
        self.index = {k: i for i, k in enumerate(self.keys)}
        self.offsets, self.idx, self.cnt, self.mass = offsets.astype(np.int64), idx, cnt, mass.astype(np.float64)
        self.failures = list(failures or [])

    def __len__(self) -> int:
        return len(self.keys)

    def __contains__(self, key: str) -> bool:
        return key in self.index

    @classmethod
    def empty(cls) -> "FingerprintSet":
        return cls([], np.zeros(1, np.int64), np.zeros(0, np.uint16), np.zeros(0, np.uint16), np.zeros(0))

    @classmethod
    def compute(cls, keys: list[str], smiles: list[str], processes: int = 1) -> "FingerprintSet":
        """Fingerprint every (key, smiles) pair; parse failures are recorded under `failures`."""
        if processes > 1 and len(smiles) >= 2000:
            with get_context("spawn").Pool(processes) as pool:
                results = pool.map(_fp_and_mass, smiles, chunksize=500)
        else:
            results = [_fp_and_mass(s) for s in smiles]
        ok_keys, idx_parts, cnt_parts, masses, failures = [], [], [], [], []
        for key, (idx, cnt, mass) in zip(keys, results):
            if idx is None:
                failures.append(key)
                continue
            ok_keys.append(key); idx_parts.append(idx); cnt_parts.append(cnt); masses.append(mass)
        lengths = np.fromiter((len(v) for v in idx_parts), np.int64, len(idx_parts))
        offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
        idx = np.concatenate(idx_parts) if idx_parts else np.zeros(0, np.uint16)
        cnt = np.concatenate(cnt_parts) if cnt_parts else np.zeros(0, np.uint16)
        return cls(ok_keys, offsets, idx, cnt, np.array(masses, dtype=np.float64), failures)

    def sparse(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        return self.idx[self.offsets[i]:self.offsets[i + 1]], self.cnt[self.offsets[i]:self.offsets[i + 1]]

    def dense_rows(self, positions) -> np.ndarray:
        """(n, FP_BITS) float32 with log1p counts for the given positions."""
        positions = np.asarray(positions, dtype=np.int64)
        out = np.zeros((len(positions), FP_BITS), np.float32)
        starts = self.offsets[positions]
        lengths = self.offsets[positions + 1] - starts
        ends = np.cumsum(lengths)
        # Gather only the requested sparse rows, including repeats and empty rows, in one pass.
        source = np.repeat(starts - (ends - lengths), lengths) + np.arange(ends[-1] if len(ends) else 0)
        rows = np.repeat(np.arange(len(positions)), lengths)
        out[rows, self.idx[source]] = _LOG1P_LUT[self.cnt[source]]
        return out

    def dense(self, keys) -> np.ndarray:
        return self.dense_rows([self.index[k] for k in keys])

    def tensor(self, keys_or_positions, by_key: bool = True) -> torch.Tensor:
        return torch.from_numpy(self.dense(keys_or_positions) if by_key else self.dense_rows(keys_or_positions))

    def merge(self, other: "FingerprintSet") -> "FingerprintSet":
        """This set plus the molecules of `other` that it lacks."""
        new = [i for i, k in enumerate(other.keys) if k not in self.index]
        if not new:
            return self
        parts_idx = [self.idx] + [other.sparse(i)[0] for i in new]
        parts_cnt = [self.cnt] + [other.sparse(i)[1] for i in new]
        lengths = np.array([len(other.sparse(i)[0]) for i in new], np.int64)
        offsets = np.concatenate([self.offsets, self.offsets[-1] + np.cumsum(lengths)])
        keys = self.keys + [other.keys[i] for i in new]
        mass = np.concatenate([self.mass, other.mass[new]])
        failures = sorted(set(self.failures) | set(other.failures))
        return FingerprintSet(keys, offsets, np.concatenate(parts_idx), np.concatenate(parts_cnt), mass, failures)

    def write(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        lengths = np.diff(self.offsets)
        off32 = pa.array(self.offsets, type=pa.int64())
        t = pa.table({"molecule_key": pa.array(self.keys, pa.string()),
                      "indices": pa.LargeListArray.from_arrays(off32, pa.array(self.idx, pa.uint16())),
                      "counts": pa.LargeListArray.from_arrays(off32, pa.array(self.cnt, pa.uint16())),
                      "exact_mass": pa.array(self.mass, pa.float64())})
        t = t.replace_schema_metadata({"failures": "\n".join(self.failures), "radius": str(FP_RADIUS), "bits": str(FP_BITS), "n": str(len(lengths))})
        pq.write_table(t, path, compression="zstd")

    @classmethod
    def read(cls, path) -> "FingerprintSet":
        t = pq.read_table(path)
        idx, cnt = t.column("indices").combine_chunks(), t.column("counts").combine_chunks()
        failures = (t.schema.metadata or {}).get(b"failures", b"").decode()
        return cls(t.column("molecule_key").to_pylist(), idx.offsets.to_numpy().astype(np.int64), idx.values.to_numpy().astype(np.uint16),
                   cnt.values.to_numpy().astype(np.uint16), t.column("exact_mass").to_numpy(), failures.split("\n") if failures else [])


def ensure_fingerprints(path, keys: list[str], smiles: list[str], processes: int = 1, log=print) -> FingerprintSet:
    """The cached set at `path` extended with the given molecules it lacks (parse failures are remembered too)."""
    path = Path(path)
    have = FingerprintSet.read(path) if path.exists() else FingerprintSet.empty()
    failures = set(have.failures)
    todo = [(k, s) for k, s in dict(zip(keys, smiles)).items() if k not in have.index and k not in failures]
    if not todo:
        return have
    log(f"fingerprinting {len(todo):,} molecules into {path.name} (have {len(have):,})")
    new = FingerprintSet.compute([k for k, _ in todo], [s for _, s in todo], processes)
    merged = have.merge(new)
    merged.write(path)
    return merged
