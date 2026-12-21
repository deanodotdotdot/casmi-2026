"""The ranked candidate lists for one molecule, from its query spectra, the visible library and the pool.

  precursor_count  library molecules with a spectrum of the same adduct within PPM_LIBRARY of a query's precursor,
                   ranked by how many of the molecule's query spectra they match, then by reference count
  formula_random   the pool within PPM_FORMULA of the consensus neutral mass, in random order (one permutation
                   per molecule from the caller's generator)
  cosine_library   library spectra of the same adduct within PPM_LIBRARY, the exact cosine, per candidate molecule
                   the maximum over the query's spectra, best first
  cosine_padded    cosine_library, then formula_random candidates to fill the slots
  router           cosine_padded when the best cosine reaches THRESHOLD, otherwise formula_random first and the
                   cosine candidates after it
  merge, merge_tierA, merge_nolib, merge_random, merge_prior, merge_rerank
                   the library's hits and the class-2 ranker's window in one list (predict/merge.py, parameters in
                   predict/merge_params.json; merge_rerank re-ranks merge_prior's first 100 with predict/rerank.py); they need the ranker and are run by predict.run.predict_merge and
                   benchmark/baselines.py's merge hook, not by `rank`

`rank` computes every anchor list at once (the cosine only when asked); `guesses` turns a list into the submitted SMILES.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from predict.search import PPM_FORMULA, PPM_LIBRARY, Library, neutral_mass, similarities
from predict.submission import FALLBACK_GUESS, MAX_GUESSES

ANCHORS = ["precursor_count", "formula_random", "cosine_library", "cosine_padded", "router"]
MERGE_METHODS = list(json.loads((Path(__file__).resolve().parent / "merge_params.json").read_text())["variants"])  # predict.merge.VARIANTS
METHODS = ANCHORS + MERGE_METHODS
THRESHOLD = 0.7  # the router's confidence cut on the best cosine


class Pool:
    """The candidate pool sorted by exact mass, with one SMILES per metric key."""

    def __init__(self, df: pd.DataFrame):
        s = df.sort_values("exact_mass").reset_index(drop=True)
        self.mass = s.exact_mass.to_numpy()
        self.keys = s.molecule_key.to_numpy()
        self.smiles_of = dict(zip(df.molecule_key, df.smiles))

    @classmethod
    def read(cls, path, tiers: str | None = None) -> "Pool":
        """The pool file; `tiers` keeps only rows whose `tier` is one of the given letters (pool/README.md), when the
        file has that column (the benchmark's base pool has none and is taken whole)."""
        schema = pq.read_schema(path)
        columns = ["molecule_key", "smiles", "exact_mass"] + (["tier"] if "tier" in schema.names else [])
        df = pd.read_parquet(path, columns=columns)
        if tiers and "tier" in df.columns:
            df = df[df.tier.isin(list(tiers))]
        return cls(df.drop(columns=["tier"], errors="ignore"))

    def window(self, mass: float, ppm: float = PPM_FORMULA) -> np.ndarray:
        lo, hi = np.searchsorted(self.mass, [mass * (1 - ppm * 1e-6), mass * (1 + ppm * 1e-6)])
        return self.keys[lo:hi]


def reference_counts(lib: Library, visible: np.ndarray | None = None) -> dict:
    """Reference spectra per molecule key (the precursor_count tie-break): over the whole library, or over the rows
    where `visible` is true (the benchmark: the condition's visible library, so that the tie-break never counts a
    reference the condition hides)."""
    keys = np.asarray(lib.molecule_key, dtype=object)
    return Counter(keys if visible is None else keys[np.asarray(visible, bool)])


def rank(specs: list, lib: Library, index: dict, pool: Pool, ref_count: dict, forbidden: set, rng: np.random.Generator,
         want_cosine: bool = True) -> dict[str, list[str]]:
    """anchor method -> ranked molecule keys for one molecule. `specs` are the entries of `search.queries`; `index` is
    the visible library's index; `forbidden` keys are never proposed (the benchmark's class 3)."""
    m0 = float(np.median([neutral_mass(mz, a) for a, mz, _, _, _ in specs]))
    formula_keys = [k for k in pool.window(m0) if k not in forbidden]
    formula_random = [formula_keys[i] for i in rng.permutation(len(formula_keys))]
    count, best = defaultdict(int), defaultdict(float)
    for a, mz, qv, qn, (qm, qi) in specs:
        rows = Library.window(index, a, mz, PPM_LIBRARY)
        if len(rows) == 0:
            continue
        sims = similarities(lib, rows, qv, qn, qm, qi) if want_cosine else np.zeros(len(rows))
        seen = set()
        for r, c in zip(rows, sims):
            k = lib.molecule_key[r]
            if k in forbidden:
                continue
            if k not in seen:
                count[k] += 1; seen.add(k)
            if c > best[k]:
                best[k] = float(c)
    by_count = sorted(count, key=lambda k: (-count[k], -ref_count.get(k, 0), k))
    by_cosine = sorted(best, key=lambda k: (-best[k], k))
    padded = by_cosine + [k for k in formula_random if k not in best]
    confident = bool(best) and max(best.values()) >= THRESHOLD
    in_formula = set(formula_random)
    return {"precursor_count": by_count, "formula_random": formula_random, "cosine_library": by_cosine, "cosine_padded": padded,
            "router": padded if confident else formula_random + [k for k in by_cosine if k not in in_formula]}


def guesses(keys: list[str], smiles_of: dict) -> list[str]:
    """The submitted SMILES for a ranked key list: at most MAX_GUESSES, never empty."""
    return [smiles_of[k] for k in keys[:MAX_GUESSES] if k in smiles_of] or [FALLBACK_GUESS]
