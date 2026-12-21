"""The likelihood version of adductfit (predict/scorers/adductfit.py, `llr` and `llr_spec`): per test adduct a and binary
group f (adductfit.FLAGS), the rate at which tier-2 answers observed under a carry f against the rate among their
same-formula rivals, as log-likelihood ratios (a naive-Bayes table, as rankers/frag2/losses.py fits frag2's loss_nb).

Counting (`fit`): every molecule with an answer among its rows and at least one same-formula rival (the answer's heavy
-atom composition, the table's `composition`) counts once per distinct test adduct of its spectra, and once in the
pooled table whatever its adducts; its answer rows weigh 1 in all (their mean flags) and so do its rivals (their mean
flags), as frag2's losses weigh them. Each 2x2 cell is add-PRIOR smoothed:
  p_answer = (answers carrying f + PRIOR) / (answers + 2 PRIOR), p_rival likewise,
  present = log(p_answer / p_rival), absent = log((1 - p_answer) / (1 - p_rival)).
A candidate whose SMILES RDKit cannot parse (NaN flags) is left out of the counts.

The tier-2 out-of-fold readings score each molecule with a table fitted without it (the stack's five GroupKFold folds,
build/rankers/hygiene/test_fold{k}.txt); the shipped table (predict/scorers/adductfit_params.json) is fitted on every
tier-2 class-2 molecule and is written only for stage 2.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from predict.scorers import adductfit as A  # noqa: E402

PRIOR = 1.0


def _cells(c: np.ndarray, prior: float) -> dict:
    """c: (2 [rival, answer], 2 [absent, present], len(FLAGS)) weighted counts -> the table entry."""
    n_ans, n_riv = c[1].sum(axis=0), c[0].sum(axis=0)
    pa = (c[1, 1] + prior) / (n_ans + 2 * prior)
    pr = (c[0, 1] + prior) / (n_riv + 2 * prior)
    return {"present": np.log(pa / pr).round(6).tolist(), "absent": np.log((1 - pa) / (1 - pr)).round(6).tolist(),
            "answer_rate": pa.round(4).tolist(), "rival_rate": pr.round(4).tolist()}


def fit(df: pd.DataFrame, flags_of: dict, adducts_of: dict, prior: float = PRIOR, molecules=None) -> dict:
    """The table from class-2 rows `df` (molecule_id, candidate_key, composition, is_answer), `flags_of` (candidate key
    -> flags aligned with FLAGS, NaN for an unparsable SMILES) and `adducts_of` (molecule -> its distinct test adducts);
    `molecules`: count only these."""
    nf = len(A.FLAGS)
    counts = {a: np.zeros((2, 2, nf)) for a in A.ADDUCTS}
    pooled = np.zeros((2, 2, nf))
    n_mol = {a: 0 for a in A.ADDUCTS}
    used = []
    keep = None if molecules is None else set(molecules)
    for mid, g in df.groupby("molecule_id", sort=True):
        if keep is not None and mid not in keep:
            continue
        isa = g["is_answer"].to_numpy(bool)
        if not isa.any():
            continue
        comp = g["composition"].to_numpy()[isa][0]
        same = g["composition"].to_numpy() == comp
        riv = same & ~isa
        if not riv.any():
            continue
        adducts = [a for a in adducts_of.get(mid, []) if a in counts]
        if not adducts:
            continue
        F = np.array([flags_of[k] for k in g["candidate_key"]], np.float64).reshape(len(g), nf)
        fa, fr = F[isa], F[riv]
        fa, fr = fa[~np.isnan(fa).any(axis=1)], fr[~np.isnan(fr).any(axis=1)]
        if not len(fa) or not len(fr):
            continue
        ma, mr = fa.mean(axis=0), fr.mean(axis=0)
        cell = np.zeros((2, 2, nf))
        cell[1, 1], cell[1, 0], cell[0, 1], cell[0, 0] = ma, 1 - ma, mr, 1 - mr
        for a in adducts:
            counts[a] += cell
            n_mol[a] += 1
        pooled += cell
        used.append(mid)
    table = {"flags": list(A.FLAGS), "prior": prior, "molecules": len(used), "adducts": {}, "pooled": None}
    for a in A.ADDUCTS:
        table["adducts"][a] = {"molecules": n_mol[a], **_cells(counts[a], prior)}
    table["pooled"] = {"molecules": len(used), **_cells(pooled, prior)}
    return table
