"""The GLACIER columns of the channel's candidates (pre-registered in results/rankers/class3_simfeat/PREREGISTRATION.md).

Per molecule, its comparable spectra are the glacier scorer's [M+H]+ family (predict.scorers.glacier._scorer.measured_spectra:
[M+H]+ itself and the proxies [M+NH4]+, [M-H2O+H]+ and [M-2H2O+H]+, each cut below its [M+H]+ ion or precursor minus
1.5 Da, peaks at or above 0.5 % of the base peak, the 60 strongest, sqrt intensities), the spectrum as the pipeline
cleaned it. [M+Na]+, [M+K]+ and every negative spectrum are not compared (no column of theirs: the glacier scorer's
[M+Na]+ column carried little signal, results/rankers/glacier/README.md, and the checkpoint never trained [M+K]+ or a
negative adduct, results/rankers/glacier2/README.md). Per candidate, its GLACIER simulation as the glacier scorer makes it
([M+H]+, 35 eV, QTOF, batch 1, the 256 strongest merged peaks) is compared with each of them by the glacier scorer's
cosine (matched peaks one to one within max(0.01 Da, 15 ppm), the simulation's 100 strongest peaks below the cut).

  gl_cos       the mean cosine over the molecule's [M+H]+-family spectra
  gl_cos_max   the largest of them
  gl_rank, gl_z, gl_gap   gl_cos's rank, z and gap among the molecule's candidates (predict.class3.channel.within, the
                          arithmetic of the rk_ columns)

NaN (never infinity) where the candidate cannot be simulated (GLACIER refuses its SMILES: unparsable, an element the
model does not know, more than 100 heavy atoms) or the molecule has no [M+H]+-family spectrum.
"""
from __future__ import annotations

import numpy as np

ADDUCT, ENERGY, INSTRUMENT = "[M+H]+", 35.0, "QTOF"
COLUMNS = ("gl_cos", "gl_cos_max", "gl_rank", "gl_z", "gl_gap")


def h_spectra(rows) -> list:
    """The molecule's comparable [M+H]+-family spectra (glacier's Measured objects), the other adducts dropped."""
    from predict.scorers.glacier._scorer import measured_spectra
    return [m for m in measured_spectra(rows) if m.adduct == ADDUCT]


def sim_key(smiles: str) -> tuple:
    """The glacier scorer's cache key of a candidate's simulation."""
    return (smiles, ADDUCT, ENERGY)


def molecule_columns(spectra: list, sims: list) -> np.ndarray:
    """(len(sims), len(COLUMNS)) for one molecule's candidates: `spectra` its h_spectra, `sims` each candidate's kept
    simulation (mz, intensity) or None."""
    from predict.class3.channel import within
    from predict.scorers.glacier._scorer import cosine
    n = len(sims)
    X = np.full((n, len(COLUMNS)), np.nan)
    if n == 0 or not spectra:
        return X
    for i, s in enumerate(sims):
        if s is None:
            continue
        v = np.array([cosine(sp, s[0], s[1]) for sp in spectra], np.float64)
        X[i, 0] = float(v.mean())
        X[i, 1] = float(v.max())
    X[:, 2], X[:, 3], X[:, 4] = within(X[:, 0])
    return X
