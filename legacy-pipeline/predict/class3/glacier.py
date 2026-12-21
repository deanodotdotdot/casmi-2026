"""The channel's GLACIER columns (feature A; results/rankers/class3_ab/README.md): GLACIER's simulated spectrum of each
generated candidate compared with the molecule's measured spectra. One implementation for the table builder
(rankers/class3_ab/tables.py) and serving (predict.class3.channel.Channel, when a variant's class3 block sets
"glacier": true). The arithmetic is rankers/class3_simfeat/features.py's, moved here unchanged.

Per molecule, its comparable spectra are the glacier scorer's [M+H]+ family (predict.scorers.glacier._scorer.measured_spectra:
[M+H]+ itself and the proxies [M+NH4]+, [M-H2O+H]+ and [M-2H2O+H]+, each cut below its [M+H]+ ion or precursor minus
1.5 Da, peaks at or above 0.5 % of the base peak, the 60 strongest, sqrt intensities), the spectrum as the pipeline
cleaned it. [M+Na]+, [M+K]+ and negative spectra are not compared. Per candidate, its GLACIER simulation as the glacier
scorer makes it ([M+H]+, 35 eV, QTOF, batch 1, the 256 strongest merged peaks; GlacierScorer.simulate, the scorer's own
model, cache and worker layout) is compared with each of them by the glacier scorer's cosine.

  gl_cos       the mean cosine over the molecule's [M+H]+-family spectra
  gl_cos_max   the largest of them
  gl_rank, gl_z, gl_gap   gl_cos's rank, z and gap among the molecule's candidates (predict.class3.channel.within, the
                          arithmetic of the rk_ columns)

NaN (never infinity) where the candidate cannot be simulated or the molecule has no [M+H]+-family spectrum. Only the
candidates of molecules with such a spectrum are simulated.
"""
from __future__ import annotations

import numpy as np

ADDUCT, ENERGY = "[M+H]+", 35.0
COLUMNS = ("gl_cos", "gl_cos_max", "gl_rank", "gl_z", "gl_gap")


def h_spectra(rows) -> list:
    """The molecule's comparable [M+H]+-family spectra (glacier's Measured objects), the other adducts dropped."""
    from predict.scorers.glacier._scorer import measured_spectra
    return [m for m in measured_spectra(rows) if m.adduct == ADDUCT]


def sim_key(smiles: str) -> tuple:
    """The glacier scorer's cache key of a candidate's simulation ((SMILES, adduct, energy key): GlacierScorer.sims)."""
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


def scorer(ctx):
    """The glacier scorer (predict.scorers.glacier.SCORER: the re-ranker's own instance, so that its model, cache and
    worker layout are shared), prepared with `ctx` (anything with .processes and .log)."""
    from predict.scorers.glacier import SCORER
    SCORER.prepare(ctx)
    return SCORER


def columns_of(molecules: dict, sc, log=print) -> dict:
    """{molecule_id: (n, len(COLUMNS))} for {molecule_id: (candidates' SMILES, the molecule's cleaned rows)}: the
    simulations of every molecule's candidates in one call (sc.simulate: its cache, one pair at a time), then each
    molecule's columns."""
    spectra = {m: h_spectra(rows) for m, (_, rows) in molecules.items()}
    pairs = [sim_key(s) for m, (smiles, _) in molecules.items() if spectra[m] for s in smiles]
    if pairs:
        sc.simulate(pairs, log)
    return {m: molecule_columns(spectra[m], [sc.sims.get(sim_key(s)) for s in smiles] if spectra[m] else [None] * len(smiles))
            for m, (smiles, _) in molecules.items()}
