"""Which ISDB rows a condition hides (pure functions; tests/test_class3_isdbref.py).

An ISDB row is hidden exactly when the same structure would be hidden as a library row or pool row:

  class 3, tier t   the tier's molecule keys and their alias keys (benchmark.conditions.hidden_candidate_keys(t,
                    "class3"): what the pool hides) and the InChIKey first blocks of the tier's answers' SMILES; a row is
                    hidden when its metric key or its record's own InChIKey first block is in that set
  radius t (r0.7)   per molecule, also every structure whose Morgan Tanimoto (radius 2, 2,048 bits) to the answer is >= t
                    (benchmark.class3_radius.core.hidden: NaN never hides; an empty fingerprint has Tanimoto 0)
  class 1           nothing: class 1 hides only the query spectra and their twins, and ISDB holds no measured spectrum

Hiding is by structure: when any row of a metric key is hidden, every row of that key (both polarities) is hidden.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=None)
def hidden_keys(tier: int) -> frozenset:
    """The class-3 hidden key set of a tier: the pool's (molecule keys and aliases) and the answers' own InChIKey first
    blocks."""
    import pandas as pd
    from benchmark.conditions import hidden_candidate_keys
    from predict.class3.generate import inchikey14
    from rankers.class3_isdbref import inp
    ans = pd.read_parquet(inp(f"build/benchmark/tier{tier}_answers.parquet"), columns=["smiles"])
    own = {inchikey14(s) for s in ans["smiles"]}
    return frozenset(set(hidden_candidate_keys(tier, "class3")) | {k for k in own if k})


def class3_hidden_rows(metric_keys, ik14, hidden: frozenset | set) -> np.ndarray:
    """(n,) bool: the rows the class-3 condition hides (metric key or own InChIKey first block in `hidden`), widened to
    every row of a hidden metric key."""
    mk = np.asarray(metric_keys, dtype=object)
    ik = np.asarray(ik14, dtype=object)
    h = np.fromiter((a in hidden or b in hidden for a, b in zip(mk, ik)), bool, len(mk))
    return widen(mk, h)


def widen(metric_keys, hidden_rows, codes=None) -> np.ndarray:
    """Every row of a metric key that has a hidden row (`codes`: the rows' factorized keys, when already computed)."""
    h = np.asarray(hidden_rows, bool)
    if codes is not None:
        hc = np.zeros(int(codes.max(initial=-1)) + 1, bool)
        hc[codes[h]] = True
        return hc[codes]
    mk = np.asarray(metric_keys, dtype=object)
    hk = set(mk[h])
    return np.fromiter((k in hk for k in mk), bool, len(mk)) if hk else np.zeros(len(mk), bool)


def radius_hidden_rows(answer_fp_u8, fp_u8: np.ndarray, t: float, pop=None, fp64_=None) -> np.ndarray:
    """(n,) bool: rows whose fingerprint has Tanimoto >= t to the answer's (None: nothing hidden). `fp64_` and `pop` are
    the rows' uint64 view and popcounts when already computed."""
    from benchmark.class3_radius.core import Condition, fp64, hidden, tanimoto_one
    n = len(fp_u8) if fp64_ is None else len(fp64_)
    if answer_fp_u8 is None:
        return np.zeros(n, bool)
    B = fp64(fp_u8) if fp64_ is None else fp64_
    sim = tanimoto_one(fp64(np.asarray(answer_fp_u8, np.uint8)[None, :])[0], B, pop)
    return hidden(Condition(f"r{t}", t), sim, np.zeros(n, bool))


def visible_rows(refs, base_hidden: np.ndarray, answer_fp_u8=None, t: float | None = None, pop=None, fp64_=None) -> np.ndarray:
    """(n,) bool: the ISDB rows visible to one molecule: not hidden by the class-3 set (`base_hidden`, class3_hidden_rows)
    and, at a radius t, not within it of the answer; hiding widened to whole structures."""
    h = np.asarray(base_hidden, bool).copy()
    if t is not None:
        h |= radius_hidden_rows(answer_fp_u8, refs.fp, t, pop, fp64_)
        h = widen(refs.molecule_key, h, getattr(refs, "key_code", None))
    return ~h
