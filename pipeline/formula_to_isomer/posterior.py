"""The lookup's probability for each of a molecule's formulas, the confidence it gives the stage, and the cut that
follows it. Pure numpy; the stage (stage.py) and the reading on the evaluation datasets
(pipeline/results/formula_to_isomer/scripts/posterior_cut.py) both call it, so the reading measures the stage's own
arithmetic.

The model. The stage hands on known structures only, so it asks one question: given that the answer is a known
structure filed under one of the molecule's scored formulas, which formula is it? Two things answer it:

  the prior       every known structure is equally likely before the spectra are read, so a formula with n(f)
                  structures in the index starts with a share proportional to n(f);
  the evidence    the formula scorer's llr, scaled by one fitted number A.

  posterior(f)  =  n(f) * exp(A * llr(f))  /  the same summed over the molecule's scored formulas with a structure

  confidence    =  the posterior summed over the formulas handed on: the probability that the answer's formula is
                   among them, if the answer is a known structure of a scored formula. It does not see a formula the
                   enumerator never wrote, and it does not see a structure the index does not hold.
  share(f)      =  posterior(f) / n(f): the posterior of one structure of the formula. It falls along the scorer's
                   order (llr descending), so "share at least t" is always a prefix of that order.

The cut by share (`rule="share"`, the stage's default since 12 November 2026: RULE). The fixed cut (`rule="top"`)
hands on the first `top` formulas of every molecule. The cut by share hands on a formula while share(f) >= MIN_SHARE,
the first formula always, and never more than `top`. For a fixed total
number of candidates over all molecules this is the cut with the most posterior in it: a candidate is kept exactly when
its own probability is above one threshold, the same for every molecule. A molecule whose scorer is decisive gets few
formulas, one whose scores are flat gets many.

A and MIN_SHARE are fitted offline (the reading named above; its record is PROVENANCE) and shipped here as code.
"""
from __future__ import annotations

import numpy as np

A = 4.8  # the scale of the scorer's llr in the posterior; fitted, see PROVENANCE
MIN_SHARE = 1.4e-5  # the least posterior of one structure for its formula to be handed on by the cut by share; see PROVENANCE
TOP_SHARE = 100  # the most formulas the cut by share hands on for one molecule
RULES = ("top", "share")
RULE = "share"  # the stage's default cut since 12 November 2026 (the refit test: pipeline/results/formula_to_isomer/posterior_cut.md); "top" before
PROVENANCE = ("pipeline/results/formula_to_isomer/posterior_cut.json (scripts/posterior_cut.py fit, 11 November 2026): A is the maximum of the mean log "
              "posterior of the answer's formula over the 11,423 molecules of folds 0 to 4 of the evaluation datasets, each dataset group weighted equally "
              "(4.80; 6.4 on the timsTOF natural products and the public natural products alone, 3.1 on the GNPS uploads alone); MIN_SHARE is the threshold "
              "at which the cut by share hands on as many candidates in all as the fixed cut of 20 on those molecules (1.38e-5)")


def posterior(code, llr, entries, a: float = A) -> np.ndarray:
    """(n,) float64: each formula's posterior within its molecule. `code` is the molecule of each row (0 .. m - 1),
    `llr` the scorer's score (finite), `entries` the number of known structures filed under the formula. A formula
    without a structure has posterior 0; so has every formula of a molecule in which none has one."""
    code = np.asarray(code, np.int64)
    llr = np.asarray(llr, np.float64)
    n = np.asarray(entries, np.float64)
    if len(code) == 0:
        return np.zeros(0)
    m = int(code.max()) + 1
    best = np.full(m, -np.inf)
    np.maximum.at(best, code, np.where(n > 0, llr, -np.inf))  # the best llr among the molecule's formulas with a structure
    with np.errstate(invalid="ignore", over="ignore"):
        w = np.where(n > 0, n * np.exp(a * (llr - best[code])), 0.0)
    total = np.bincount(code, weights=w, minlength=m)[code]
    return np.divide(w, total, out=np.zeros(len(w)), where=total > 0)


def share(post, entries) -> np.ndarray:
    """(n,) float64: the posterior of one structure of each formula (0 for a formula without one)."""
    n = np.asarray(entries, np.float64)
    return np.divide(np.asarray(post, np.float64), n, out=np.zeros(len(n)), where=n > 0)


def confidence(code, post, taken, n_molecules: int) -> np.ndarray:
    """(n_molecules,) float64: the posterior on the formulas handed on, per molecule; 0 for a molecule with none."""
    return np.minimum(np.bincount(np.asarray(code, np.int64), weights=np.where(taken, post, 0.0), minlength=n_molecules), 1.0)
