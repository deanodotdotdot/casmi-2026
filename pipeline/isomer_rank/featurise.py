"""The contrastive ranker's spectrum featuriser: a cleaned query spectrum and its conditions as model inputs. Copied on
11 November 2026 from the archive's legacy-pipeline/ranker/data.py (preprocess_spectrum, the vocabularies, adduct_id,
instrument_id, energy_multihot, Batch, query_batch), the training data code left out; the arithmetic is unchanged.

The spectrum (DreaMS's SpectrumPreprocessor): the N_PEAKS most intense peaks (`np.argsort(intensities)[-n:]`, then
back in ascending m/z), intensities relative to the base peak, the precursor m/z prepended as a pseudo-peak of
intensity PRECURSOR_INTENSITY at row 0, zero rows as padding up to N_PEAKS + 1 rows; float32. The peaks are the cleaned
ones, never cleaned here: the pipeline's spectra step (pipeline/spectra) cleans the competition's raw file once, as
every training spectrum was cleaned, and passes the dev tiers' query files (rows of the cleaned table) through.

The conditions, three integer ids per spectrum, as the archive's run-time path fed them
(legacy-pipeline/predict/run.py, load_views, from test.parquet's own columns):
  adduct      clean/adducts.py's vocabulary (its 51 names, in its order) plus `unknown`; the stage passes the canonical
              name (clean.adducts.norm_adduct of the file's label)
  instrument  the classes clean/instruments.py writes plus `unknown`, from the file's `instrument_type` string. The
              archived checkpoint has no instrument table (`use_instrument_token` false), so this id is computed and
              not read
  energy      the collision energy as 5 eV bins from 0 to 150 eV plus `unknown`, multi-hot for a list (the file's
              `collision_energy_ev`); the token is the sum of the marked bins' rows, `unknown` when the list is empty
              or null
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from clean.adducts import ADDUCTS
from clean.instruments import instrument_class as _instrument_class

N_PEAKS = 100
PRECURSOR_INTENSITY = 1.1
INTENSITY_TRANSFORMS = ("linear", "sqrt")
ADDUCT_VOCAB = list(ADDUCTS) + ["unknown"]
INSTRUMENT_VOCAB = ["timsTOF", "Orbitrap", "QTOF", "FT-ICR", "ion trap", "QQQ", "unknown"]  # what clean.instruments.instrument_class returns
VALID_INSTRUMENT_OVERRIDES: tuple[str, ...] = (
    "unknown",
    "timsTOF",
    "Orbitrap",
    "QTOF",
    "timsTOF->QTOF",
    "timsTOF->unknown",
)
INSTRUMENT_OVERRIDE_SLUGS: dict[str, str] = {
    "unknown": "unk",
    "timsTOF": "tims",
    "Orbitrap": "orb",
    "QTOF": "qtof",
    "timsTOF->QTOF": "t2q",
    "timsTOF->unknown": "t2u",
}
SLUG_TO_INSTRUMENT_OVERRIDE: dict[str, str] = {v: k for k, v in INSTRUMENT_OVERRIDE_SLUGS.items()}
SIMULATED_INSTRUMENT_TOKEN = "simulated_timsTOF"
INSTRUMENT_VOCAB_V31 = INSTRUMENT_VOCAB + [SIMULATED_INSTRUMENT_TOKEN]
SIMULATED_INSTRUMENT_ID = len(INSTRUMENT_VOCAB)  # index 7 (indices 0..6 match legacy INSTRUMENT_VOCAB exactly)
ENERGY_BIN_EV, ENERGY_MAX_EV = 5.0, 150.0
N_ENERGY_BINS = int(ENERGY_MAX_EV / ENERGY_BIN_EV)  # 30 bins; energies at or above 150 eV fall in the last one
ENERGY_UNKNOWN = N_ENERGY_BINS
VOCAB_SIZES = {"adduct": len(ADDUCT_VOCAB), "instrument": len(INSTRUMENT_VOCAB), "energy": N_ENERGY_BINS + 1}
VOCAB_SIZES_V31 = {**VOCAB_SIZES, "instrument": len(INSTRUMENT_VOCAB_V31)}
UNKNOWN_ID = {"adduct": ADDUCT_VOCAB.index("unknown"), "instrument": INSTRUMENT_VOCAB.index("unknown"), "energy": ENERGY_UNKNOWN}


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


def instrument_id(instrument_class: str | None, *, allow_simulated: bool = False) -> int:
    """The id of a class string as the cleaning writes it; any other string is classified first (score-time queries
    carry `instrument_type` strings such as `timsTOF` or `LC-ESI-QTOF`). When `allow_simulated=True`, maps
    `SIMULATED_INSTRUMENT_TOKEN` (`"simulated_timsTOF"`) to `SIMULATED_INSTRUMENT_ID` (7); legacy callers keep
    indices strictly in `0..6`."""
    if instrument_class == SIMULATED_INSTRUMENT_TOKEN or (
        isinstance(instrument_class, str) and instrument_class.strip().lower().startswith("simulated")
    ):
        return SIMULATED_INSTRUMENT_ID if allow_simulated else UNKNOWN_ID["instrument"]
    if instrument_class in INSTRUMENT_VOCAB:
        return INSTRUMENT_VOCAB.index(instrument_class)
    cls = _instrument_class(instrument_class)
    return INSTRUMENT_VOCAB.index(cls) if cls in INSTRUMENT_VOCAB else UNKNOWN_ID["instrument"]


def validate_instrument_override(override: str | None) -> str | None:
    """Validate a global or targeted (`src->dst`) query-spectrum instrument override."""
    if override is None:
        return None
    val = str(override).strip()
    if not val:
        return None
    if val not in VALID_INSTRUMENT_OVERRIDES:
        raise ValueError(f"instrument_override {override!r}: must be None or one of {VALID_INSTRUMENT_OVERRIDES}")
    return val


def apply_instrument_override(instruments, override: str | None) -> list:
    """Apply a global or targeted (`src->dst`) instrument override to query instrument labels.

    - `override is None` or `""`: returns `list(instruments)` unchanged.
    - `"src->dst"` (e.g. `"timsTOF->QTOF"`, `"timsTOF->unknown"`): remaps ONLY entries whose
      normalized `instrument_id(x)` matches `instrument_id(src)` to `dst`, leaving all other
      instruments (e.g. `"Orbitrap"`, `"QTOF"`, `"unknown"`) untouched.
    - Plain class name (`"unknown"`, `"timsTOF"`, `"Orbitrap"`, `"QTOF"`): overrides every entry.
    """
    ov = validate_instrument_override(override)
    inst_list = list(instruments)
    if ov is None:
        return inst_list
    if "->" in ov:
        src, dst = ov.split("->", 1)
        src_id = instrument_id(src)
        return [dst if instrument_id(x) == src_id else x for x in inst_list]
    return [ov] * len(inst_list)


def energy_multihot(energies) -> np.ndarray:
    """(N_ENERGY_BINS + 1,) uint8: the bins of every known energy, or the unknown row when the list is empty or null."""
    out = np.zeros(N_ENERGY_BINS + 1, dtype=np.uint8)
    if energies is not None and not isinstance(energies, (bool, np.bool_)):
        if isinstance(energies, (int, float, np.number)):
            items = (energies,)
        elif isinstance(energies, str):
            items = (energies,)
        else:
            items = energies
        for e in items:
            if e is None or isinstance(e, (bool, np.bool_)):
                continue
            try:
                ef = float(e)
            except (TypeError, ValueError):
                continue
            if np.isfinite(ef) and ef >= 0:
                out[min(int(ef // ENERGY_BIN_EV), N_ENERGY_BINS - 1)] = 1
    if not out.any():
        out[ENERGY_UNKNOWN] = 1
    return out


@dataclass
class Batch:
    spec: torch.Tensor  # (B, N_PEAKS + 1, 2)
    adduct: torch.Tensor  # (B,) long
    instrument: torch.Tensor  # (B,) long
    energy: torch.Tensor  # (B, N_ENERGY_BINS + 1) float

    def to(self, device) -> "Batch":
        return Batch(self.spec.to(device), self.adduct.to(device), self.instrument.to(device), self.energy.to(device))


def query_batch(mzs: list, its: list, precursors: list, adducts: list, instruments: list, energies: list,
                intensity_transform: str = "linear") -> Batch:
    """Model inputs for already-cleaned query spectra."""
    spec = np.stack([preprocess_spectrum(m, i, p, intensity_transform=intensity_transform) for m, i, p in zip(mzs, its, precursors)])
    return Batch(torch.from_numpy(spec), torch.tensor([adduct_id(a) for a in adducts]), torch.tensor([instrument_id(i) for i in instruments]),
                 torch.from_numpy(np.stack([energy_multihot(e) for e in energies]).astype(np.float32)))
