"""GLACIER simulations at an adduct the vendored `simulate` refuses (predict.scorers.glacier.simulate accepts only the
release checkpoints' trained adducts, [M+H]+ and [M+Na]+): the model run with one adduct's condition embedding and the
fragment rows' masses of another (results/rankers/glacier2/README.md, "What the checkpoint supports").

`simulate_as(model, smiles, energy, embed, mass)` is predict.scorers.glacier.simulate at batch 1 with two changes: any
adduct of the vocabulary (predict.scorers.glacier._chem.ion2onehot_pos) may be the embedding, and the rows' masses are
recomputed for `mass`. GLACIER's rows per fragment are 2 charge modes x 13 hydrogen shifts (_model.py: fragment mass +
k H + adduct_mass_shifts[mode], mode 0 = ion2mass[adduct], mode 1 = -/+ the electron for a positive/negative adduct), so
mode-0 rows move by ion2mass[mass] - ion2mass[embed] and mode-1 rows by the electron terms' difference; with
embed == mass nothing moves, and for [M+H]+ and [M+Na]+ the result equals glacier.simulate's exactly (tests/test_glacier2.py).
"""
from __future__ import annotations

import math
import warnings

import numpy as np

from predict.scorers.glacier import Simulation, merge_rows
from predict.scorers.glacier import _chem as C


def mode_shifts(adduct: str) -> tuple[float, float]:
    """The two charge modes' mass terms of `adduct` (what _model.predict_mol puts in adduct_mass_shift)."""
    return C.ion2mass[adduct], (-C.ELECTRON_MASS if C.is_positive_adduct(adduct) else C.ELECTRON_MASS)


def simulate_as(model, smiles: str, energy: float, embed: str, mass: str | None = None, instrument: str = "QTOF",
                device: str = "cpu") -> Simulation | None:
    """One simulation (batch 1) of `smiles` at `energy` eV (NaN: the merged embedding) with the condition embedding of
    adduct `embed` and the ion masses of adduct `mass` (default `embed`); None when the SMILES cannot be simulated."""
    import torch
    mass = mass or embed
    for a in (embed, mass):
        if a not in C.ion2onehot_pos or a not in C.ion2mass:
            raise ValueError(f"adduct {a!r} is not in GLACIER's vocabulary")
    if C.is_positive_adduct(embed) != C.is_positive_adduct(mass):
        raise ValueError("embedding and mass adducts of different polarity")
    e = float("nan") if energy is None else float(energy)
    if not math.isnan(e) and (not math.isfinite(e) or e < 0):
        raise ValueError("collision energy must be a nonnegative finite value in eV (or None)")
    canon = C.normalize_smiles(smiles)
    if canon is None:
        return None
    from rdkit import Chem
    n_atoms = Chem.MolFromSmiles(canon).GetNumAtoms()
    with torch.inference_mode(), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*nested tensors is in prototype.*")
        res = model.predict_mol([canon], [e], [embed], device, [instrument])
    spec = res["spec"][0].detach().cpu().numpy().astype(np.float64)
    frag_rows = res["frag"][0].detach().cpu().numpy().astype(bool)
    per = 2 * model.output_size
    n_rows = len(spec)
    frag_idx = np.arange(n_rows) // per
    fragments = frag_rows[::per, :n_atoms] if n_rows else np.zeros((0, n_atoms), bool)
    if mass != embed and n_rows:
        (a0, a1), (b0, b1) = mode_shifts(embed), mode_shifts(mass)
        mode = (np.arange(n_rows) % per) // model.output_size  # 0: the adduct-bearing mode, 1: the electron-only mode
        moved = spec[:, 0] > 0  # rows the model clamped to mass 0 stay there
        spec[:, 0] = np.where(moved, spec[:, 0] + np.where(mode == 0, b0 - a0, b1 - a1), spec[:, 0])
    pos = spec[:, 1] > 0
    mz, it = merge_rows(spec[:, 0], spec[:, 1], float(model.upper_limit), int(model.num_bins))
    return Simulation(canon, e, mz, it, spec[pos, 0], spec[pos, 1], frag_idx[pos], fragments)
