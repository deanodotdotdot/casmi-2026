"""A trivial scorer for the harness's tests and smoke runs (rankers/README.md): each candidate's heavy-atom count and
its z-score within the molecule's candidates, plus the share of the molecule's spectra whose precursor is positive.
It carries no evidence about the answer beyond what the base features have; never ship it in a submitted model."""
from __future__ import annotations

import numpy as np

from predict.scorers import Context, MoleculeInput, Scorer


class ExampleScorer(Scorer):
    name = "example"
    columns = ("example_heavy", "example_heavy_z", "example_positive_share")
    version = "1"

    def __init__(self):
        self.cache: dict[str, float] = {}

    def heavy(self, smiles: str) -> float:
        if smiles not in self.cache:
            from rdkit import Chem
            m = Chem.MolFromSmiles(smiles)
            self.cache[smiles] = float(m.GetNumHeavyAtoms()) if m is not None else np.nan
        return self.cache[smiles]

    def score(self, molecules: list[MoleculeInput], ctx: Context) -> dict[str, np.ndarray]:
        out = {}
        for m in molecules:
            h = np.array([self.heavy(s) for s in m.smiles], np.float64)
            sd = np.nanstd(h) if len(h) else 0.0
            z = (h - np.nanmean(h)) / sd if sd > 0 else np.zeros(len(h))
            pos = float((m.rows["ionization_mode"].astype(str) == "positive").mean()) if len(m.rows) else np.nan
            out[m.molecule_id] = np.column_stack([h, z, np.full(len(h), pos)]) if len(h) else np.zeros((0, 3))
        return out


SCORER = ExampleScorer()
