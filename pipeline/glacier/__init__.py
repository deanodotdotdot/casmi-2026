"""GLACIER, the fragment-level MS/MS simulator (https://arxiv.org/abs/2606.29161), vendored for CPU inference with
torch, numpy, scipy and RDKit only (no ms-pred, DGL, torch_scatter or Lightning).

A copy of the archive's package (legacy: `predict/scorers/glacier/`), made on 11 November 2026: the seven model files
(`_model.py`, `_features.py`, `_decoder.py`, `_graphormer.py`, `_dag.py`, `_chem.py`, `_nn.py`) byte for byte, and
`Simulation`, `load`, `merge_rows`, `simulate` and `strongest` of this file as the archive has them (a test holds both
to the originals). The archive's scorer is not copied: this package simulates, and `bulk.py` runs it over a list of
structures.

Provenance: MIST's GLACIER compatibility implementation (https://github.com/coleygroup/MIST at 48e339be,
src/mist/glacier/: model.py, features.py, decoder.py, predict.py), which matches the release checkpoints
glacier_{msg,canopus}.ckpt of Zenodo record 23303289, and the ms-pred pieces it imports (https://github.com/coleygroup/ms-pred
at 708148c2a8eb0c32120644436fefd2fe90cd2214, the revision MIST pins). Each module's header names its sources and its
changes; the licences are LICENSE-MIST.txt, LICENSE-ms-pred.txt and LICENSE-Graphormer.txt. The checkpoint is read with
torch.load(..., weights_only=True) and loaded strictly.

  model = load(path, threads=4)
  sims = simulate(model, smiles_list, energies, adduct="[M+H]+", instrument="QTOF")

`simulate` returns, per (SMILES, energy) pair, a Simulation (None when the SMILES cannot be simulated: unparsable, an
element the model does not know, more than 100 heavy atoms): the merged peak list (m/z ascending, intensity) and the
fragment-level rows. The merge is the one GLACIER's training loss applies to a predicted spectrum (ms-pred's
JointModel._coalesce_unbinned_spectra_sparse): rows with a positive intensity binned at upper_limit / (num_bins - 1)
Da (0.0100 Da for the release checkpoint) from 0, the max intensity per bin; each peak's m/z is that of the row
holding the bin's max. Intensities are the model's sigmoid outputs (not renormalised).

The release checkpoint was trained on MassSpecGym: [M+H]+ and [M+Na]+ only, Orbitrap and QTOF (legacy:
`results/rankers/glacier2/README.md`, "What the checkpoint supports"). A molecule of MassSpecGym is one it has seen.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
from pipeline.paths import INPUTS, OUT  # noqa: E402 (pipeline/paths.py: the shared inputs, this checkout's outputs)

CHECKPOINT = INPUTS / "glacier" / "glacier_msg.ckpt"  # copied once by `bulk.py install` (into CHECKPOINT_OUT)
CHECKPOINT_OUT = OUT / "glacier" / "glacier_msg.ckpt"
CHECKPOINT_SOURCE = INPUTS / "rankers" / "glacier" / "kaggle_dataset" / "glacier_msg.ckpt"  # the archive's download (Zenodo 23303289)
CHECKPOINT_SHA256 = "f43322c71802eafd1fe35886598df9b95649c9074a24d5fb5b84733159ea8fdb"

ADDUCTS = ("[M+H]+", "[M+Na]+")  # the release checkpoints' trained adducts (MassSpecGym: [M+H]+ and [M+Na]+)
INSTRUMENTS = ("Orbitrap", "QTOF")
STORE_TOP = 256  # a simulation keeps its 256 strongest merged peaks (GLACIER merges to about 1,300 positive peaks)


@dataclass
class Simulation:
    smiles: str  # the canonical SMILES the model saw (MIST's normalize_glacier_smiles)
    energy: float  # eV; NaN for the model's "merged / unknown energy" embedding
    mz: np.ndarray  # merged peaks, ascending
    intensity: np.ndarray
    rows_mz: np.ndarray  # fragment-level rows with a positive intensity: 2 charge modes x 13 hydrogen shifts per fragment
    rows_intensity: np.ndarray
    rows_fragment: np.ndarray  # the row's fragment index (into `fragments`)
    fragments: np.ndarray  # (n_fragments, n_atoms) bool atom membership


def load(path, threads: int | None = None, device: str = "cpu"):
    """The GLACIER model of a release checkpoint, strictly loaded, in eval mode without gradients. Only Graphormer
    checkpoints with membership attention (the release ones) are supported."""
    import torch

    from ._model import CheckpointGLACIER
    if threads:
        torch.set_num_threads(int(threads))
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if not {"state_dict", "hyper_parameters"} <= set(ck):
        raise ValueError("expected a GLACIER Lightning checkpoint (state_dict and hyper_parameters)")
    config, state = ck["hyper_parameters"], ck["state_dict"]
    if config.get("encoder_type", "graphormer") != "graphormer" or "inten_group_embed.weight" not in state:
        raise ValueError("only Graphormer GLACIER checkpoints with membership attention are vendored")
    model = CheckpointGLACIER(**config)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False)


def merge_rows(mz: np.ndarray, inten: np.ndarray, upper_limit: float, num_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """GLACIER's coalescing of fragment rows into a spectrum: positive rows binned (bin = floor(mz * scale) + 1 with
    scale = (num_bins - 1) / upper_limit, kept below num_bins), the max intensity per bin, at the m/z of the row holding
    it (the first such row on a tie); ascending."""
    mz, inten = np.asarray(mz, np.float64), np.asarray(inten, np.float64)
    scale = (num_bins - 1) / float(upper_limit)
    b = np.floor(mz * scale).astype(np.int64) + 1
    ok = (inten > 0) & (b >= 0) & (b < num_bins)
    mz, inten, b = mz[ok], inten[ok], b[ok]
    if len(mz) == 0:
        return np.zeros(0), np.zeros(0)
    o = np.lexsort((np.arange(len(b)), -inten, b))  # per bin: the strongest row first
    b, mz, inten = b[o], mz[o], inten[o]
    first = np.r_[True, b[1:] != b[:-1]]
    return mz[first], inten[first]


def simulate(model, smiles, energies, adduct: str = "[M+H]+", instrument: str = "QTOF", batch_size: int = 16,
             device: str = "cpu") -> list:
    """One Simulation (or None) per (smiles[i], energies[i]) pair; `energies` in eV (None or NaN: the model's merged
    embedding), a scalar for all. Pairs are run in batches of `batch_size` sorted by heavy-atom count (as ms-pred's
    predictor sorts), so the output can differ in the last float bits from a run with another batch composition."""
    import torch
    if adduct not in ADDUCTS:
        raise ValueError(f"adduct {adduct!r}: the release checkpoints were trained on {ADDUCTS}")
    if instrument not in INSTRUMENTS:
        raise ValueError(f"instrument {instrument!r}: one of {INSTRUMENTS}")
    from ._chem import normalize_smiles
    smiles = list(smiles)
    if np.ndim(energies) == 0:
        energies = [energies] * len(smiles)
    energies = [float("nan") if e is None else float(e) for e in energies]
    if len(energies) != len(smiles):
        raise ValueError("smiles and energies differ in length")
    for e in energies:
        if not math.isnan(e) and (not math.isfinite(e) or e < 0):
            raise ValueError("collision energy must be a nonnegative finite value in eV (or None)")
    canon = [normalize_smiles(s) for s in smiles]
    from rdkit import Chem
    size = {c: Chem.MolFromSmiles(c).GetNumAtoms() for c in set(canon) if c is not None}
    todo = sorted((i for i, c in enumerate(canon) if c is not None), key=lambda i: (size[canon[i]], canon[i], energies[i], i))
    out = [None] * len(smiles)
    upper, nbins = float(model.upper_limit), int(model.num_bins)
    for a in range(0, len(todo), batch_size):
        idx = todo[a:a + batch_size]
        with torch.inference_mode(), warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*nested tensors is in prototype.*")  # torch's encoder fast path
            res = model.predict_mol([canon[i] for i in idx], [energies[i] for i in idx], [adduct] * len(idx), device,
                                    [instrument] * len(idx))
        for j, i in enumerate(idx):
            spec = res["spec"][j].detach().cpu().numpy().astype(np.float64)
            frag_rows = res["frag"][j].detach().cpu().numpy().astype(bool)
            n_rows = len(spec)
            per = 2 * model.output_size  # rows per fragment (charge modes x hydrogen shifts)
            frag_idx = np.arange(n_rows) // per
            n_atoms = size[canon[i]]
            fragments = frag_rows[::per, :n_atoms] if n_rows else np.zeros((0, n_atoms), bool)
            pos = spec[:, 1] > 0
            mz, it = merge_rows(spec[:, 0], spec[:, 1], upper, nbins)
            out[i] = Simulation(canon[i], energies[i], mz, it, spec[pos, 0], spec[pos, 1], frag_idx[pos], fragments)
    return out


def strongest(mz, it) -> tuple[np.ndarray, np.ndarray]:
    """A simulation as kept (in memory and in the disk cache alike): its STORE_TOP strongest merged peaks, m/z ascending."""
    mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
    if len(mz) > STORE_TOP:
        o = np.sort(np.argsort(-it, kind="stable")[:STORE_TOP])
        mz, it = mz[o], it[o]
    return mz, it
