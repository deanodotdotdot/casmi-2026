"""formula: the formula-level evidence of predict/formula.py as re-ranker columns (rankers/README.md;
results/rankers/formula/README.md). The same score the formula order of predict/merge.py (step 6c) adds over the whole
window, here over the molecule's candidate list (S4's first TOP keys): per candidate, the scores of its formula and
where that formula stands among the list's formulas.

Per molecule: its usable spectra (frag2's spectrum_of on the cleaned rows: the contract forbids a second cleaning) and
its consensus neutral mass (the median over its spectra of predict.search.neutral_mass, as predict.merge.molecule_query
computes it). Per candidate: its formula, the heavy-atom composition of its SMILES (predict.formula.composition) and the
hydrogens that give the consensus mass (predict.formula.hydrogens: within the 5 or 10 ppm window the same count as the
pool's exact mass gives). Columns:
  formula_explained, formula_precision, formula_llr   predict.formula's three scores of the candidate's formula
  formula_llr_rank, formula_llr_gap                    its rank (1 + the list's formulas strictly above) and gap (minus the
                                                       best other formula; the best's gap to the second) by llr
  formula_explained_rank, formula_explained_gap        the same by the explained share
  formula_n_close                                      the list's formulas within predict.formula.MARGIN of the best llr
  formula_group_n                                      the list's candidates of the candidate's formula (not `formula_group`,
                                                       predict.rerank.FEATURES' window-wide count of the same name)
NaN where a value does not exist (no usable spectrum, a SMILES the parser cannot read, an element outside the table).
The values depend on the candidate set, never on the order of the keys (the formulas are taken in sorted order).
"""
from __future__ import annotations

import time

import numpy as np

from predict import formula as F
from predict.scorers import Context, MoleculeInput, Scorer

COLUMNS = ("formula_explained", "formula_precision", "formula_llr", "formula_llr_rank", "formula_llr_gap", "formula_explained_rank",
           "formula_explained_gap", "formula_n_close", "formula_group_n")


def consensus_mass(rows) -> float:
    """The median over the molecule's spectra of the neutral mass (predict.merge.molecule_query's), NaN without one."""
    from predict.search import neutral_mass
    out = []
    if rows is None or len(rows) == 0:
        return float("nan")
    for p, a in zip(rows["precursor_mz"], rows["adduct"]):
        try:
            m = neutral_mass(p, a)
        except Exception:  # noqa: BLE001  (an adduct outside the vocabulary)
            continue
        if m is not None and np.isfinite(m):
            out.append(float(m))
    return float(np.median(out)) if out else float("nan")


def specs_of(rows) -> list:
    if rows is None or len(rows) == 0:
        return []
    return [(mz if mz is not None else [], it if it is not None else [], p, a)
            for mz, it, p, a in zip(rows["ms2_mzs"], rows["ms2_normalized_intensities"], rows["precursor_mz"], rows["adduct"])]


def molecule_columns(smiles: list, rows) -> np.ndarray:
    """(len(smiles), len(COLUMNS)) for one molecule's candidates."""
    n = len(smiles)
    X = np.full((n, len(COLUMNS)), np.nan)
    if n == 0:
        return X
    m0 = consensus_mass(rows)
    comps = [F.composition(s) for s in smiles]
    tab = F.window_table(comps, np.full(n, m0), F.spectra_of_specs(specs_of(rows)), "llr")
    idx, has = tab["index"], tab["index"] >= 0
    X[:, 0:3] = tab["row_scores"]
    X[:, 3], X[:, 4] = tab["rank"], tab["gap"]
    if len(tab["formulas"]):
        r, g, _ = F.relative(tab["scores"][:, 0])
        X[has, 5], X[has, 6] = r[idx[has]], g[idx[has]]
    X[has, 7] = tab["n_close"] if np.isfinite(tab["scores"][:, 2]).any() else np.nan
    X[:, 8] = tab["group"]
    return X


class FormulaScorer(Scorer):
    name = "formula"
    columns = COLUMNS
    version = "2"  # 2: the column formula_group renamed formula_group_n (it duplicated a re-ranker feature's name)

    def __init__(self):
        self.timing = {"molecules": 0, "candidates": 0, "seconds": 0.0}

    def score(self, molecules: list[MoleculeInput], ctx: Context) -> dict[str, np.ndarray]:
        t = time.time()
        out = {}
        for m in molecules:
            o = np.argsort(np.array(m.smiles, dtype=object).astype(str), kind="stable")  # sorted SMILES: no dependence on the keys' order
            X = molecule_columns([m.smiles[i] for i in o], m.rows)
            res = np.empty_like(X)
            res[o] = X
            out[m.molecule_id] = res
            self.timing["candidates"] += len(m.keys)
        self.timing["molecules"] += len(molecules)
        self.timing["seconds"] += time.time() - t
        return out


SCORER = FormulaScorer()
