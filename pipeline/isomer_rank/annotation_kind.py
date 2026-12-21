"""The annotated class's share divided by the kind of annotation a candidate has: the scorer `npflag` of the ranking
stage (weight `npflag` of a set; the set ranker-glacier-fragments-analogues-npflag).

A candidate is *natural-product flagged* when the isomer index marks it in COCONUT or in the taxonomy sources
(`in_coconut` or `in_taxonomy`; in the index `in_taxonomy` is set exactly when `n_taxa` > 0). The annotated class keeps
its share of the prior (two thirds) and divides it among the molecule's annotated candidates in proportion to
exp(npflag) for a flagged candidate and 1 for an annotated candidate without the flag; the PubChem-only class keeps its
third, divided equally as before. So the classes keep their shares exactly (score.class_term with `spread`), and the
weight moves annotated candidates only against each other. A set's `npflag_before_shortlist` says whether the ranker's
score that draws the shortlist reads the division too (false: the shortlist is the default's).

The experiment that chose the weight: pipeline/results/isomer_rank/annotated_subclass.md.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

RULE = ("the annotated class's share of the prior divided among the molecule's annotated candidates in proportion to exp(npflag) for a candidate "
        "in_coconut or in_taxonomy and 1 for every other annotated candidate; the PubChem-only class's share divided equally, so that the classes keep "
        "their shares exactly")
FLAGS = ("in_coconut", "in_taxonomy")


def flagged(col: dict) -> np.ndarray:
    """(n,) bool: in_coconut or in_taxonomy, given a mapping of column name to (n,) array (a missing value is False)."""
    out = None
    for f in FLAGS:
        x = np.asarray(col[f], bool)  # a null flag (None) reads False, as score.annotated reads it
        out = x.copy() if out is None else (out | x)
    return out


def spread(annotated, is_flagged, w: float) -> np.ndarray:
    """(n,) the spread of score.class_term: exp(w) for an annotated flagged candidate, 1 for every other candidate."""
    w = float(w)
    if not np.isfinite(w):
        raise ValueError(f"npflag {w}: a finite weight")
    return np.where(np.asarray(annotated, bool) & np.asarray(is_flagged, bool), np.exp(w), 1.0)


# the second column (the set ranker-glacier-fragments-analogues-npflag-obtainable): a key that COCONUT holds in two or more
# collections and that a vendor sells (a vendor-like synonym or a vendor's collection), read from a table of keys built from
# COCONUT's CSV by pipeline/results/isomer_rank/scripts/coconut_fields.py obtainable-table
OBTAINABLE_RULE = ("the annotated class's share also divided in proportion to exp(npobt) for a candidate whose key COCONUT holds in two or more "
                   "collections and a vendor sells (a vendor-like synonym or a vendor's collection: the table of keys), multiplied with npflag's")
TABLE = "isomer_rank/coconut_obtainable.parquet"  # under the built inputs (pipeline/paths.py)


def default_table() -> Path:
    """The built inputs' table, or this checkout's own build of it when the shared one is not there."""
    from pipeline import paths
    shared = paths.INPUTS / TABLE
    return shared if shared.exists() else paths.OUT / TABLE


def obtainable(keys, table) -> np.ndarray:
    """(n,) bool: each key is in the table's `key` column."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    held = pq.read_table(table, columns=["key"]).column("key").combine_chunks().cast(pa.string())
    keys = keys if isinstance(keys, pa.Array) else pa.array(list(keys), pa.string())
    return pc.is_in(keys.cast(pa.string()), value_set=held).to_numpy(zero_copy_only=False).astype(bool)
