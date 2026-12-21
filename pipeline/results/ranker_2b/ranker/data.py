"""Training data for the ranker: the cleaned table's spectra as model inputs, the condition vocabularies, the
held-out split and the molecule-first sampler with its cap on synthetic (enveda-180) molecules
(docs/rankers/class2_ranker_plan.md, "Data"; docs/rankers/class2_ranker.md, the 28 October 2026 amendments).

Spectrum preprocessing follows DreaMS's SpectrumPreprocessor (dreams/utils/data.py at the pinned commit) so the
pretrained front end sees what it was trained on: the N_PEAKS most intense peaks in ascending m/z order
(`np.argsort(intensities)[-n:]`, then sorted), zero rows as padding up to N_PEAKS, intensities relative to the base
peak, and the precursor prepended as a pseudo-peak of intensity PRECURSOR_INTENSITY at row 0. One function does
it for training and scoring alike.

Conditions are three integer ids per spectrum: the adduct (clean/adducts.py's vocabulary plus `unknown`), the
instrument class (the classes clean/instruments.py writes plus `unknown`) and the collision energy as 5 eV bins
from 0 to 150 eV plus `unknown`, multi-hot for merged lists (20;40;60 marks three bins; the token is the sum of
their embeddings). During training the adduct and the instrument are replaced by `unknown` with probability `p`
(`condition_dropout`) and the energy with its own, higher probability (`energy_dropout`, 0.5 by default): in the
library a known energy list on a timsTOF spectrum means enveda-180, the synthetic screening library, so the energy
token is a library prior unless it is often hidden (docs/rankers/class2_ranker.md, the 28 October 2026 amendment to
decision 3). The instrument token is off by default for the same reason (`use_instrument_token`).

`library_key_sets` derives, once and cached under build/ranker/, the set of library molecule keys and the subset
whose spectra all come from enveda-180: the synthetic-cap sampling (train.py) and the scoring reports (score.py)
both need it.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from clean.adducts import ADDUCTS
from clean.instruments import instrument_class as _instrument_class

N_PEAKS = 100
PRECURSOR_INTENSITY = 1.1
INTENSITY_TRANSFORMS = ("linear", "sqrt")
ADDUCT_VOCAB = list(ADDUCTS) + ["unknown"]
INSTRUMENT_VOCAB = ["timsTOF", "Orbitrap", "QTOF", "FT-ICR", "ion trap", "QQQ", "unknown"]  # what clean.instruments.instrument_class returns
ENERGY_BIN_EV, ENERGY_MAX_EV = 5.0, 150.0
N_ENERGY_BINS = int(ENERGY_MAX_EV / ENERGY_BIN_EV)  # 30 bins; energies at or above 150 eV fall in the last one
ENERGY_UNKNOWN = N_ENERGY_BINS
VOCAB_SIZES = {"adduct": len(ADDUCT_VOCAB), "instrument": len(INSTRUMENT_VOCAB), "energy": N_ENERGY_BINS + 1}
UNKNOWN_ID = {"adduct": ADDUCT_VOCAB.index("unknown"), "instrument": INSTRUMENT_VOCAB.index("unknown"), "energy": ENERGY_UNKNOWN}
LIBRARY_COLUMNS = ["molecule_key", "adduct", "instrument_class", "collision_energy_ev", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]


def preprocess_spectrum(mz, intensity, precursor_mz: float, n_peaks: int = N_PEAKS, intensity_transform: str = "linear") -> np.ndarray:
    """(n_peaks + 1, 2) float32: row 0 the precursor pseudo-peak, then the kept peaks in ascending m/z, then zeros."""
    if intensity_transform not in INTENSITY_TRANSFORMS:
        raise ValueError(f"unknown intensity_transform {intensity_transform!r}; choose from {INTENSITY_TRANSFORMS}")
    mz, it = np.asarray(mz, dtype=np.float64), np.asarray(intensity, dtype=np.float64)
    if len(mz) > n_peaks:
        keep = np.sort(np.argsort(it)[-n_peaks:])
        mz, it = mz[keep], it[keep]
    out = np.zeros((n_peaks + 1, 2), dtype=np.float32)
    out[0, 0], out[0, 1] = precursor_mz, PRECURSOR_INTENSITY
    if len(mz):
        out[1:1 + len(mz), 0] = mz
        it_max = it.max()
        norm = it / it_max if it_max > 0 else it
        if intensity_transform == "sqrt":
            norm = np.sqrt(np.clip(norm, 0.0, 1.0))
        out[1:1 + len(mz), 1] = norm
    return out


def adduct_id(adduct) -> int:
    return ADDUCT_VOCAB.index(adduct) if adduct in ADDUCTS else UNKNOWN_ID["adduct"]


def instrument_id(instrument_class: str | None) -> int:
    """The id of a class string as the cleaning writes it; any other string is classified first (score-time queries
    carry `instrument_type` strings such as `timsTOF` or `LC-ESI-QTOF`)."""
    if instrument_class in INSTRUMENT_VOCAB:
        return INSTRUMENT_VOCAB.index(instrument_class)
    cls = _instrument_class(instrument_class)
    return INSTRUMENT_VOCAB.index(cls) if cls in INSTRUMENT_VOCAB else UNKNOWN_ID["instrument"]


def energy_multihot(energies) -> np.ndarray:
    """(N_ENERGY_BINS + 1,) uint8: the bins of every known energy, or the unknown row when the list is empty or null."""
    out = np.zeros(N_ENERGY_BINS + 1, dtype=np.uint8)
    if energies is not None:
        for e in energies:
            if e is not None and np.isfinite(e) and e >= 0:
                out[min(int(e // ENERGY_BIN_EV), N_ENERGY_BINS - 1)] = 1
    if not out.any():
        out[ENERGY_UNKNOWN] = 1
    return out


def drop_conditions(adduct: np.ndarray, instrument: np.ndarray, energy: np.ndarray, p: float, rng: np.random.Generator, p_energy: float | None = None):
    """Each condition of each spectrum replaced by `unknown` independently: the adduct and the instrument with probability
    p, the energy with p_energy (p when None); returns copies."""
    adduct, instrument, energy = adduct.copy(), instrument.copy(), energy.copy()
    p_energy = p if p_energy is None else p_energy
    n = len(adduct)
    if p > 0:
        adduct[rng.random(n) < p] = UNKNOWN_ID["adduct"]
        instrument[rng.random(n) < p] = UNKNOWN_ID["instrument"]
    if p_energy > 0:
        hit = rng.random(n) < p_energy
        energy[hit] = 0
        energy[hit, ENERGY_UNKNOWN] = 1
    return adduct, instrument, energy


@dataclass
class Batch:
    spec: torch.Tensor  # (B, N_PEAKS + 1, 2)
    adduct: torch.Tensor  # (B,) long
    instrument: torch.Tensor  # (B,) long
    energy: torch.Tensor  # (B, N_ENERGY_BINS + 1) float

    def to(self, device) -> "Batch":
        return Batch(self.spec.to(device), self.adduct.to(device), self.instrument.to(device), self.energy.to(device))

    def tokens_unknown(self, energy: bool = True, instrument: bool = True) -> "Batch":
        """A copy with the energy and the instrument forced to `unknown` (the adduct stays): the scoring control that
        shows how much of a score the energy and instrument tokens carry."""
        inst = torch.full_like(self.instrument, UNKNOWN_ID["instrument"]) if instrument else self.instrument
        e = self.energy
        if energy:
            e = torch.zeros_like(self.energy)
            e[:, ENERGY_UNKNOWN] = 1
        return Batch(self.spec, self.adduct, inst, e)


class SpectrumStore:
    """Spectra as flat arrays (ragged peak lists, precursor, condition ids, molecule index) with batch assembly."""

    def __init__(self, mz: np.ndarray, it: np.ndarray, offsets: np.ndarray, precursor: np.ndarray, adduct: np.ndarray,
                 instrument: np.ndarray, energy: np.ndarray, molecule: np.ndarray, intensity_transform: str = "linear"):
        if intensity_transform not in INTENSITY_TRANSFORMS:
            raise ValueError(f"unknown intensity_transform {intensity_transform!r}; choose from {INTENSITY_TRANSFORMS}")
        self.mz, self.it, self.offsets = mz.astype(np.float32, copy=False), it.astype(np.float32, copy=False), offsets.astype(np.int64, copy=False)
        self.precursor, self.adduct, self.instrument = precursor.astype(np.float64, copy=False), adduct.astype(np.int64, copy=False), instrument.astype(np.int64, copy=False)
        self.energy, self.molecule = energy.astype(np.uint8, copy=False), molecule.astype(np.int64, copy=False)
        self.intensity_transform = intensity_transform
        self.n = len(precursor)

    def __len__(self) -> int:
        return self.n

    def peaks(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        return self.mz[self.offsets[i]:self.offsets[i + 1]], self.it[self.offsets[i]:self.offsets[i + 1]]

    def spectra(self, rows, intensity_transform: str | None = None) -> np.ndarray:
        tf = self.intensity_transform if intensity_transform is None else intensity_transform
        return np.stack([preprocess_spectrum(*self.peaks(i), self.precursor[i], intensity_transform=tf) for i in rows])

    def batch(self, rows, condition_dropout: float = 0.0, rng: np.random.Generator | None = None, energy_dropout: float | None = None,
              intensity_transform: str | None = None) -> Batch:
        rows = np.asarray(rows, dtype=np.int64)
        adduct, instrument, energy = self.adduct[rows], self.instrument[rows], self.energy[rows]
        if condition_dropout > 0 or (energy_dropout or 0) > 0:
            adduct, instrument, energy = drop_conditions(adduct, instrument, energy, condition_dropout, rng or np.random.default_rng(), energy_dropout)
        return Batch(torch.from_numpy(self.spectra(rows, intensity_transform=intensity_transform)), torch.from_numpy(adduct), torch.from_numpy(instrument),
                     torch.from_numpy(energy.astype(np.float32)))

    @classmethod
    def from_arrow(cls, t: pa.Table, molecule_index: dict[str, int], intensity_transform: str = "linear") -> "SpectrumStore":
        """From a table with LIBRARY_COLUMNS (molecule_key may be absent when `molecule_index` maps row ids instead)."""
        mz_col, it_col = t.column("ms2_mzs").combine_chunks(), t.column("ms2_normalized_intensities").combine_chunks()
        offsets = mz_col.offsets.to_numpy().astype(np.int64)
        mz = mz_col.flatten().to_numpy(zero_copy_only=False).astype(np.float32)
        it = it_col.flatten().to_numpy(zero_copy_only=False).astype(np.float32)
        precursor = t.column("precursor_mz").to_numpy(zero_copy_only=False).astype(np.float64)
        adduct = np.fromiter((adduct_id(a) for a in t.column("adduct").to_pylist()), np.int64, t.num_rows)
        instrument = np.fromiter((instrument_id(a) for a in t.column("instrument_class").to_pylist()), np.int64, t.num_rows)
        energy = np.stack([energy_multihot(e) for e in t.column("collision_energy_ev").to_pylist()]) if t.num_rows else np.zeros((0, N_ENERGY_BINS + 1), np.uint8)
        molecule = np.fromiter((molecule_index[k] for k in t.column("molecule_key").to_pylist()), np.int64, t.num_rows)
        return cls(mz, it, offsets, precursor, adduct, instrument, energy, molecule, intensity_transform=intensity_transform)

    @classmethod
    def concat(cls, stores: list["SpectrumStore"]) -> "SpectrumStore":
        stores = [s for s in stores if s.n]
        if not stores:
            return cls(np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(1, np.int64), np.zeros(0), np.zeros(0, np.int64), np.zeros(0, np.int64),
                       np.zeros((0, N_ENERGY_BINS + 1), np.uint8), np.zeros(0, np.int64))
        offsets = [stores[0].offsets]
        for s in stores[1:]:
            offsets.append(s.offsets[1:] + offsets[-1][-1])
        return cls(np.concatenate([s.mz for s in stores]), np.concatenate([s.it for s in stores]), np.concatenate(offsets),
                   np.concatenate([s.precursor for s in stores]), np.concatenate([s.adduct for s in stores]), np.concatenate([s.instrument for s in stores]),
                   np.concatenate([s.energy for s in stores]), np.concatenate([s.molecule for s in stores]),
                   intensity_transform=stores[0].intensity_transform)

    def rows_by_molecule(self, n_molecules: int) -> list[np.ndarray]:
        order = np.argsort(self.molecule, kind="stable")
        bounds = np.searchsorted(self.molecule[order], np.arange(n_molecules + 1))
        return [order[bounds[i]:bounds[i + 1]] for i in range(n_molecules)]


def key_hash(key: str) -> int:
    """A deterministic 64-bit hash of a molecule key (position-independent)."""
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big")


def molecule_split(keys, exclude: set, n_val: int, n_train: int | None = None) -> tuple[list[str], list[str]]:
    """(training keys, validation keys): the excluded keys removed, the rest ordered by hash; the first n_val are the
    validation molecules, the next n_train (all when None) the training molecules."""
    kept = sorted((k for k in set(keys) if k not in exclude), key=key_hash)
    val = kept[:n_val]
    train = kept[n_val:] if n_train is None else kept[n_val:n_val + n_train]
    return train, val


def read_molecule_table(path, log=print) -> tuple[list[str], list[str], np.ndarray]:
    """(molecule key per row, smiles per row, exact-mass-free) of the whole cleaned table: the two string columns only."""
    t0 = time.time()
    t = pq.read_table(path, columns=["molecule_key", "normalized_smiles"])
    keys, smiles = t.column("molecule_key").to_pylist(), t.column("normalized_smiles").to_pylist()
    log(f"library keys read: {t.num_rows:,} rows, {len(set(keys)):,} molecules ({time.time() - t0:.1f} s)")
    return keys, smiles


def load_spectra(path, keep_keys: set | None, molecule_index: dict[str, int], row_keys: list[str], batch_rows: int = 100_000, log=print) -> SpectrumStore:
    """The spectra of the molecules in `keep_keys` (all when None) as a SpectrumStore, streamed in row batches so a
    subset never materialises the whole table. `row_keys` is the key per row (read_molecule_table)."""
    t0 = time.time()
    mask = np.ones(len(row_keys), bool) if keep_keys is None else np.fromiter((k in keep_keys for k in row_keys), bool, len(row_keys))
    parts, start = [], 0
    f = pq.ParquetFile(path)
    for b in f.iter_batches(batch_size=batch_rows, columns=LIBRARY_COLUMNS):
        m = mask[start:start + b.num_rows]
        start += b.num_rows
        if not m.any():
            continue
        t = pa.Table.from_batches([b]) if m.all() else pa.Table.from_batches([b]).filter(pa.array(m))
        parts.append(SpectrumStore.from_arrow(t, molecule_index))
    store = SpectrumStore.concat(parts)
    log(f"spectra loaded: {store.n:,} rows, {len(store.mz):,} peaks ({time.time() - t0:.1f} s)")
    return store


class MoleculeSampler:
    """An epoch is one pass over the epoch's molecules, each drawing one of its spectra at random.

    The epoch's molecules (`epoch_molecules`): every molecule not flagged `synthetic`, plus a fresh random subset of
    the synthetic ones sized so that they are at most `synthetic_cap` of the epoch. Without the cap, molecule-first
    sampling made the epoch 68 % enveda-180 molecules (55.8 % of the spectra), synthetic screening compounds the hidden
    test does not contain (docs/rankers/class2_ranker.md, the 28 October 2026 amendment to the sampling decision).

    Batches (`batch_mode`): `random`, the molecules in random order, where a batch of 256 holds 0.06 expected
    negatives within 5 ppm of a positive, so batch-negative training mostly learns mass matching; `mass`, the
    molecules sorted by exact mass and cut into contiguous batches from a random offset per epoch (the sorted
    sequence rotated by the offset, so exactly one batch per epoch wraps from the heaviest to the lightest), the
    batch order shuffled, so that the in-batch negatives are near-isobars; `mixed` (the default), the epoch split at
    random into two halves, one cut by mass and one at random, their batches alternating. The loss is unchanged.
    """

    MODES = ("random", "mass", "mixed")

    def __init__(self, rows_by_molecule: list[np.ndarray], batch_size: int, rng: np.random.Generator, masses: np.ndarray | None = None,
                 synthetic: np.ndarray | None = None, synthetic_cap: float = 1.0, batch_mode: str = "random"):
        if batch_mode not in self.MODES:
            raise ValueError(f"batch_mode {batch_mode!r}; choose from {self.MODES}")
        if batch_mode != "random" and masses is None:
            raise ValueError(f"batch_mode {batch_mode!r} needs the molecules' masses")
        self.rows, self.batch_size, self.rng, self.batch_mode = rows_by_molecule, batch_size, rng, batch_mode
        self.n = len(rows_by_molecule)
        self.masses = None if masses is None else np.asarray(masses, dtype=np.float64)
        self.synthetic = np.zeros(self.n, bool) if synthetic is None else np.asarray(synthetic, bool)
        self.synthetic_cap = float(synthetic_cap)
        n_syn = int(self.synthetic.sum())
        n_rest = self.n - n_syn
        if self.synthetic_cap >= 1.0 or n_rest == 0:
            self.n_synthetic_kept = n_syn  # nothing to balance against
        else:
            self.n_synthetic_kept = min(n_syn, int(np.floor(self.synthetic_cap / (1.0 - self.synthetic_cap) * n_rest)))
        self.n_epoch = n_rest + self.n_synthetic_kept

    def epoch_molecules(self) -> np.ndarray:
        """The molecule indices of one epoch: every non-synthetic one and a fresh random subset of the synthetic ones."""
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
        return [order[i:i + self.batch_size] for i in range(0, len(order), self.batch_size)]

    def _mass_batches(self, mols: np.ndarray) -> list[np.ndarray]:
        order = mols[np.argsort(self.masses[mols], kind="stable")]
        offset = int(self.rng.integers(self.batch_size)) if len(order) > self.batch_size else 0
        batches = self._cut(np.roll(order, -offset))
        self.rng.shuffle(batches)
        return batches

    def batches(self) -> list[np.ndarray]:
        """The epoch's batches of molecule indices."""
        mols = self.epoch_molecules()
        if self.batch_mode == "random":
            return self._cut(self.rng.permutation(mols))
        if self.batch_mode == "mass":
            return self._mass_batches(mols)
        perm = self.rng.permutation(mols)
        half = len(perm) // 2
        return alternate(self._mass_batches(perm[:half]), self._cut(perm[half:]))

    def epoch(self):
        """Yields (molecule indices, spectrum rows) per batch; batches may be smaller than batch_size, never empty."""
        for mols in self.batches():
            rows = np.array([self.rows[m][self.rng.integers(len(self.rows[m]))] for m in mols], dtype=np.int64)
            yield mols, rows


class SubsetSampler(MoleculeSampler):
    """A MoleculeSampler whose epoch is a fresh random subset of `n_epoch` of its molecules (all of them when it has no
    more): the simulated molecules' sampler (train.py, `simulated`). Its batches are cut by `batch_mode` as the
    library's are, and hold simulated molecules only."""

    def __init__(self, rows_by_molecule: list[np.ndarray], batch_size: int, rng: np.random.Generator, masses: np.ndarray, n_epoch: int, batch_mode: str = "random"):
        super().__init__(rows_by_molecule, batch_size, rng, masses, None, 1.0, batch_mode)
        self.n_epoch = max(0, min(int(n_epoch), self.n))

    def epoch_molecules(self) -> np.ndarray:
        return self.rng.choice(self.n, self.n_epoch, replace=False) if self.n_epoch < self.n else np.arange(self.n)


class FormulaGroupSampler(SubsetSampler):
    """The simulated molecules' sampler for isomer batches (pipeline/docs/isomer-synthetic-data.md on main, run B).

    An epoch holds `n_epoch` molecules, as SubsetSampler's, cut as `mixed` is: half in batches cut at random, half in
    batches of near-isobars. The near-isobar half is drawn as whole formula groups in place of a cut by mass: a group is
    at most `group_size` molecules of one formula, half of them PubChem-only where the formula has enough of both kinds
    (`pubchem_only`), the rest at random. Formulas are drawn without replacement with weight min(size, group_size), so
    a molecule of a formula no larger than a group is drawn about as often as at random and one of a crowded formula
    less often. The drawn groups are ordered by mass and cut into batches, so a batch holds about
    batch_size / group_size groups of near-isobars and each spectrum is set against its isomers' structures (a batch
    boundary splits at most one group). The random half is drawn from the molecules the groups left. A molecule without
    a formula (key 0) is a group of its own."""

    def __init__(self, rows_by_molecule: list[np.ndarray], batch_size: int, rng: np.random.Generator, masses: np.ndarray, n_epoch: int,
                 formulas: np.ndarray, pubchem_only: np.ndarray, group_size: int = 16):
        super().__init__(rows_by_molecule, batch_size, rng, masses, n_epoch, "mixed")
        formulas, self.pubchem_only = np.asarray(formulas, np.uint64), np.asarray(pubchem_only, bool)
        if len(formulas) != self.n or len(self.pubchem_only) != self.n:
            raise ValueError("one formula and one PubChem-only flag per molecule")
        if group_size < 2:
            raise ValueError(f"group_size {group_size}: a group needs room for two isomers")
        self.group_size = int(group_size)
        code = np.unique(formulas, return_inverse=True)[1].astype(np.int64)
        alone = np.flatnonzero(formulas == 0)
        code[alone] = code.max(initial=-1) + 1 + np.arange(len(alone))
        order = np.argsort(code, kind="stable")
        self.groups = np.split(order, np.flatnonzero(np.diff(code[order])) + 1) if self.n else []
        self.sizes = np.array([len(g) for g in self.groups], np.int64)
        self.weights = np.minimum(self.sizes, self.group_size).astype(np.float64)
        self.group_mass = np.array([self.masses[g[0]] for g in self.groups], np.float64)

    def n_grouped(self) -> int:
        """The molecules an epoch draws as groups: half of it, or all the groups hold when they hold fewer."""
        return min(self.n_epoch // 2, int(self.weights.sum()))

    def batches_per_epoch(self) -> int:
        b, g = self.batch_size, self.n_grouped()
        return -(-g // b) + -(-(self.n_epoch - g) // b)

    def counts(self) -> dict:
        """The groups' sizes, for the run's record."""
        return {"group_size": self.group_size, "formulas": int(len(self.groups)), "formulas_of_two_or_more": int((self.sizes >= 2).sum()),
                "molecules_in_formulas_of_two_or_more": int(self.sizes[self.sizes >= 2].sum()), "molecules_pubchem_only": int(self.pubchem_only.sum())}

    def _group(self, members: np.ndarray) -> np.ndarray:
        if len(members) <= self.group_size:
            return members
        pub = self.pubchem_only[members]
        p, a = members[pub], members[~pub]
        n_p = min(len(p), self.group_size - min(len(a), self.group_size // 2))
        n_a = min(len(a), self.group_size - n_p)
        return np.concatenate([self.rng.choice(a, n_a, replace=False), self.rng.choice(p, n_p, replace=False)])

    def grouped(self, n: int) -> list[np.ndarray]:
        """`n` molecules as whole formula groups (the last one drawn trimmed to fit), in mass order."""
        out, total = [], 0
        for g in np.argsort(self.rng.exponential(size=len(self.groups)) / self.weights):
            if total >= n:
                break
            c = self._group(self.groups[g])
            if total + len(c) > n:
                c = self.rng.permutation(c)[:n - total]
            out.append((self.group_mass[g], int(g), c))
            total += len(c)
        out.sort(key=lambda x: (x[0], x[1]))
        return [c for _, _, c in out]

    def batches(self) -> list[np.ndarray]:
        half = self.n_grouped()
        groups = self.grouped(half)
        order = np.concatenate(groups) if groups else np.zeros(0, np.int64)
        by_group = self._cut(order)
        self.rng.shuffle(by_group)
        left = np.setdiff1d(np.arange(self.n), order)
        return alternate(by_group, self._cut(self.rng.choice(left, self.n_epoch - half, replace=False)))


def alternate(first: list, second: list) -> list:
    """The items of two lists alternating, first[0], second[0], first[1], ..., the longer one's rest at the end."""
    out = []
    for i in range(max(len(first), len(second))):
        if i < len(first):
            out.append(first[i])
        if i < len(second):
            out.append(second[i])
    return out


def near_duplicate_mask(mols: np.ndarray, partners: dict) -> np.ndarray | None:
    """The (B, B) mask of a batch's pairs of molecules whose simulated spectra are nearly the same (`partners`: molecule
    index -> the indices of its near-duplicates), neither to be counted as the other's negative; None when it has none."""
    if not partners:
        return None
    pos = {int(m): i for i, m in enumerate(mols)}
    pairs = [(i, pos[q]) for i, m in enumerate(mols) for q in partners.get(int(m), ()) if q in pos and q != m]
    if not pairs:
        return None
    mask = np.zeros((len(mols), len(mols)), bool)
    i, j = np.array(pairs, np.int64).T
    mask[i, j] = mask[j, i] = True
    return mask


def interleave(n_first: int, n_second: int) -> list[int]:
    """The order of n_first batches of one kind (0) and n_second of another (1), the second kind spread evenly among
    the first: position i holds the second kind when floor((i + 1) * n_second / n) exceeds floor(i * n_second / n)."""
    n = n_first + n_second
    return [int((i + 1) * n_second // n > i * n_second // n) for i in range(n)] if n else []


def simulated_molecule_table(path) -> Path:
    """The molecule table beside a simulated spectra table: <name>_molecules.parquet (molecule_key, smiles)."""
    path = Path(path)
    return path.with_name(path.stem + "_molecules.parquet")


def load_simulated(path, keep_keys: set, molecule_index: dict[str, int], batch_rows: int = 200_000, log=print) -> SpectrumStore:
    """The simulated spectra of the molecules in `keep_keys` as a SpectrumStore: a table with LIBRARY_COLUMNS, read as
    the cleaned table is (pipeline/results/simulated_finetune/scripts/training_table.py made it: cleaned as every
    spectrum is, then cut to the N_PEAKS most intense)."""
    t0 = time.time()
    parts = []
    f = pq.ParquetFile(path)
    for b in f.iter_batches(batch_size=batch_rows, columns=LIBRARY_COLUMNS):
        t = pa.Table.from_batches([b])
        m = np.fromiter((k in keep_keys for k in t.column("molecule_key").to_pylist()), bool, t.num_rows)
        if not m.any():
            continue
        parts.append(SpectrumStore.from_arrow(t if m.all() else t.filter(pa.array(m)), molecule_index))
    store = SpectrumStore.concat(parts)
    log(f"simulated spectra loaded: {store.n:,} rows, {len(store.mz):,} peaks ({time.time() - t0:.1f} s)")
    return store


def query_batch(mzs: list, its: list, precursors: list, adducts: list, instruments: list, energies: list,
                intensity_transform: str = "linear") -> Batch:
    """Model inputs for already-cleaned query spectra (the benchmark's query files, or the test file after cleaning)."""
    spec = np.stack([preprocess_spectrum(m, i, p, intensity_transform=intensity_transform) for m, i, p in zip(mzs, its, precursors)])
    return Batch(torch.from_numpy(spec), torch.tensor([adduct_id(a) for a in adducts]), torch.tensor([instrument_id(i) for i in instruments]),
                 torch.from_numpy(np.stack([energy_multihot(e) for e in energies]).astype(np.float32)))


def exclude_keys(path) -> set[str]:
    return {line.strip() for line in open(path) if line.strip()}


ENVEDA_180 = "enveda-180"


def library_key_sets(library_path, cache_dir, log=print) -> tuple[set[str], set[str]]:
    """(every molecule key of the cleaned table, the keys whose spectra all have ingest_lib == "enveda-180"), from
    `cache_dir`/library_keys.parquet when it exists, else derived from the table and cached (0.3 s to derive)."""
    cache = Path(cache_dir) / "library_keys.parquet"
    if cache.exists():
        t = pq.read_table(cache)
        keys, e180 = t.column("molecule_key").to_pylist(), t.column("enveda180_only").to_numpy(zero_copy_only=False)
        return set(keys), {k for k, e in zip(keys, e180) if e}
    t0 = time.time()
    t = pq.read_table(library_path, columns=["molecule_key", "ingest_lib"])
    is_e180 = pc.equal(t.column("ingest_lib"), ENVEDA_180)
    g = pa.table({"molecule_key": t.column("molecule_key"), "e": is_e180}).group_by("molecule_key").aggregate([("e", "min")])
    keys = g.column("molecule_key").to_pylist()
    only = g.column("e_min").to_numpy(zero_copy_only=False).astype(bool)
    cache.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"molecule_key": pa.array(keys, pa.string()), "enveda180_only": pa.array(only)}), cache)
    log(f"library keys: {len(keys):,} molecules, {int(only.sum()):,} with enveda-180 spectra only ({time.time() - t0:.1f} s; cached to {cache})")
    return set(keys), {k for k, e in zip(keys, only) if e}


def adduct_polarity(adduct) -> str | None:
    """'positive' or 'negative' from the sign of the adduct's charge (clean.adducts.ADDUCTS); None for an adduct
    outside the vocabulary, which has no polarity."""
    if adduct not in ADDUCTS:
        return None
    return "positive" if ADDUCTS[adduct][0] > 0 else "negative"


def molecule_polarities(library_path, keys: set[str] | None = None, log=print) -> dict[str, tuple[bool, bool]]:
    """{molecule key: (has a negative-mode spectrum, has a positive-mode spectrum)} over the cleaned table's rows (those
    of `keys` when given): a spectrum's polarity is the sign of its adduct's charge (adduct_polarity); a row whose
    adduct is outside the vocabulary counts for neither. Two columns read, about a second for the whole table."""
    t0 = time.time()
    t = pq.read_table(library_path, columns=["molecule_key", "adduct"])
    if keys is not None:
        t = t.filter(pc.is_in(t.column("molecule_key"), value_set=pa.array(sorted(keys), pa.string())))
    neg = [a for a, (z, _, _) in ADDUCTS.items() if z < 0]
    pos = [a for a, (z, _, _) in ADDUCTS.items() if z > 0]
    flags = pa.table({"molecule_key": t.column("molecule_key"), "neg": pc.is_in(t.column("adduct"), value_set=pa.array(neg, pa.string())),
                      "pos": pc.is_in(t.column("adduct"), value_set=pa.array(pos, pa.string()))})
    g = flags.group_by("molecule_key").aggregate([("neg", "max"), ("pos", "max")])
    out = dict(zip(g.column("molecule_key").to_pylist(), zip(g.column("neg_max").to_pylist(), g.column("pos_max").to_pylist())))
    n_neg, n_both = sum(v[0] for v in out.values()), sum(v[0] and v[1] for v in out.values())
    log(f"polarities: {len(out):,} molecules, {n_neg:,} with a negative-mode spectrum ({n_both:,} with both polarities) ({time.time() - t0:.1f} s)")
    return out


def table_counts(t: pa.Table) -> dict:
    return {"rows": t.num_rows, "molecules": len(pc.unique(t.column("molecule_key")))}
