"""gate: the molecule-level gate columns (predict/gate.py; results/rankers/gate/README.md, fix 1) as a scorer, so that
the score tables, the stacked test, the readers and the prediction path treat them as any scorer's columns.

It reads no spectrum, no library and no pool: only the columns predict.gate.INPUTS of the molecule's assembled feature
matrix (MoleculeInput.matrix; the contract's matrix scorers, predict/scorers/__init__.py), which the prediction path
passes from the re-ranker's matrix (FEATURES, then the preceding scorers' columns: frag2, glacier and analogue must
come before it in the variant's rerank.extra) and rankers/score.py from the candidate table and those scorers' score
tables. Every row of a list gets the list's values."""
from __future__ import annotations

import numpy as np

from predict import gate as G
from predict.scorers import Context, MoleculeInput, Scorer


class GateScorer(Scorer):
    name = "gate"
    version = "1"
    columns = tuple(f"gate_{c}" for c in G.COLUMNS)
    matrix_inputs = G.INPUTS

    def score(self, molecules: list[MoleculeInput], ctx: Context) -> dict[str, np.ndarray]:
        out = {}
        for m in molecules:
            if m.matrix is None:
                raise ValueError(f"gate: molecule {m.molecule_id} came without its matrix columns {G.INPUTS}")
            M = np.asarray(m.matrix, np.float64)
            if M.shape != (len(m.keys), len(G.INPUTS)):
                raise ValueError(f"gate: molecule {m.molecule_id}: matrix of shape {M.shape} for {len(m.keys)} keys and {len(G.INPUTS)} inputs")
            out[m.molecule_id] = G.gate_rows(M) if len(m.keys) else np.zeros((0, len(self.columns)))
        return out


SCORER = GateScorer()
