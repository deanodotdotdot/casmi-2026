"""ICEBERG, the fragment-DAG MS/MS simulator (Goldman et al. 2024; Wang et al. 2025, ICEBERG 2.0), vendored for CPU
inference with torch, numpy and RDKit only (no ms-pred, DGL, torch_scatter or Lightning).

Weights: FOAM's MassSpecGym-trained ICEBERG, Zenodo record 18502041 (CC BY 4.0): msg_gen.ckpt (the fragment generator,
run results/dag_msg_allev/split_rnd1) and msg_inten_cosine.ckpt (the intensity model, run
results/dag_inten_msg/split_1_rnd1_cosine), trained by ms-pred's configs dag_train_msg_allev.yaml and
dag_inten_train_msg_allev.yaml (dataset-name msg, split.tsv; results/rankers/iceberg/README.md, "Eligibility").
Code: ms-pred (https://github.com/coleygroup/ms-pred, MIT, LICENSE-ms-pred.txt) at fc25cec6 (branch fix-deps, which
FOAM's README installs; its inference code equals 3d08224, the commit that added those configs). Each module's header
names its sources and its changes. The checkpoints are read with torch.load(..., weights_only=True) and loaded strictly.

  model = load(gen_path, inten_path, threads=4)
  sim = simulate(model, smiles, energy=35.0, adduct="[M+H]+", instrument="QTOF")

`simulate` returns a Simulation (None when the SMILES cannot be simulated: unparsable, an element outside the model's
vocabulary, more than _chem.MAX_ATOMS heavy atoms, a bond or valence the fragment engine rejects): the spectrum
JointModel.predict_mol returns (binned_out False, threshold 0, max_nodes 100, the publisher's elucidation settings,
configs/iceberg/iceberg_elucidation.yaml): per fragment and hydrogen shift, the bin's intensity times the position's
pooling weight; positive rows only, rows whose m/z agree within MERGE_DA merged by summing (ms-pred merges a fragment's
own rows by this rule; here rows of different fragments at one m/z too, one m/z being one peak), m/z ascending.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

ADDUCTS = ("[M+H]+", "[M+Na]+")  # MassSpecGym's adducts, the only ones the checkpoints were trained on
INSTRUMENTS = ("Orbitrap", "QTOF")
MERGE_DA = 1e-4
THRESHOLD, MAX_NODES = 0.0, 100


@dataclass
class Simulation:
    smiles: str  # the root SMILES the model saw (_chem.root_smiles)
    energy: float
    mz: np.ndarray  # merged peaks, ascending
    intensity: np.ndarray
    n_fragments: int  # fragments of the predicted DAG


@dataclass
class Iceberg:
    gen: object
    inten: object


def load(gen_path, inten_path, threads: int | None = None) -> Iceberg:
    """Both models of the release checkpoints, strictly loaded, in eval mode without gradients."""
    import torch

    from ._model import FragGNN, IntenGNN
    if threads:
        torch.set_num_threads(int(threads))
    out = []
    for path, cls in ((gen_path, FragGNN), (inten_path, IntenGNN)):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if not {"state_dict", "hyper_parameters"} <= set(ck):
            raise ValueError(f"{path}: expected a Lightning checkpoint (state_dict and hyper_parameters)")
        m = cls(**ck["hyper_parameters"])
        m.load_state_dict(ck["state_dict"], strict=True)
        out.append(m.eval().requires_grad_(False))
    return Iceberg(*out)


def merge_peaks(mz: np.ndarray, inten: np.ndarray, tol: float = MERGE_DA) -> tuple[np.ndarray, np.ndarray]:
    """Positive rows sorted by m/z (stable), consecutive rows within `tol` of their group's first m/z summed; the group
    keeps that first m/z."""
    mz, inten = np.asarray(mz, np.float64), np.asarray(inten, np.float64)
    ok = inten > 0
    mz, inten = mz[ok], inten[ok]
    if len(mz) == 0:
        return np.zeros(0), np.zeros(0)
    o = np.argsort(mz, kind="stable")
    mz, inten = mz[o], inten[o]
    out_m, out_i = [mz[0]], [inten[0]]
    for m, i in zip(mz[1:], inten[1:]):
        if m - out_m[-1] < tol:
            out_i[-1] += i
        else:
            out_m.append(m)
            out_i.append(i)
    return np.array(out_m), np.array(out_i)


def simulate_many(model: Iceberg, smiles: str, adducts, energy: float = 35.0, instrument: str = "QTOF") -> list:
    """One Simulation (or None) per adduct of `adducts` for one SMILES; the root SMILES is computed once."""
    import torch

    from ._chem import root_smiles
    from ._model import predict
    adducts = list(adducts)
    for adduct in adducts:
        if adduct not in ADDUCTS:
            raise ValueError(f"adduct {adduct!r}: the MassSpecGym checkpoints were trained on {ADDUCTS}")
    if instrument not in INSTRUMENTS:
        raise ValueError(f"instrument {instrument!r}: one of {INSTRUMENTS}")
    energy = float(energy)
    if not math.isfinite(energy) or energy < 0:
        raise ValueError("collision energy must be a nonnegative finite value in eV")
    root = root_smiles(smiles)
    out = []
    for adduct in adducts:
        if root is None:
            out.append(None)
            continue
        try:
            with torch.inference_mode():
                res = predict(model.gen, model.inten, root, energy, adduct, instrument, threshold=THRESHOLD, max_nodes=MAX_NODES)
        except (ValueError, KeyError, IndexError, RuntimeError):  # inputs ms-pred itself would fail on (unknown bond, valence)
            out.append(None)
            continue
        m, i = merge_peaks(res["mz"].double().numpy(), res["unbinned"].double().numpy())
        out.append(Simulation(root, energy, m, i, int(res["n_fragments"])))
    return out


def simulate(model: Iceberg, smiles: str, energy: float = 35.0, adduct: str = "[M+H]+", instrument: str = "QTOF") -> Simulation | None:
    """One simulation (see the module docstring), or None."""
    return simulate_many(model, smiles, [adduct], energy, instrument)[0]


from ._scorer import SCORER  # noqa: E402,F401  (predict.scorers.load("iceberg"))
