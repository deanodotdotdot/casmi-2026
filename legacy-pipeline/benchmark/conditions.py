"""The novelty-class conditions, made by hiding rows of the cleaned table and keys of the candidate pool.

class1    the query spectra are hidden; every other spectrum of the molecule stays (public references exist)
class1_kN the query spectra are hidden and at most N frozen references per molecule stay (N = 1, 3, 10)
class2    every spectrum of the molecule is hidden; the molecule stays in the candidate pool
class3    every spectrum is hidden and the molecule is removed from the candidate pool, with its aliases (the pool rows
          of the same metric key under other keys: benchmark/aliases.py, benchmark/frozen/alias_keys_t<tier>.json)

Under every condition the query spectra's twins are hidden too: rows of the same molecule that are a query spectrum
under another observation key (the same peak list at 4 decimals, or within 1e-4 peak by peak; benchmark/peak_hash.py,
build/benchmark/peak_twins.parquet). The cleaned table's deduplication missed them (results/benchmark/hygiene/README.md,
F2); class 2 and 3 hide them with the molecule, the class-1 conditions hide them even when they are a kept reference.

A method receives the visible library (`library_mask`) and the forbidden candidate keys (`hidden_candidate_keys`)
and must not look at anything else about the query molecules.
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402

from benchmark import FROZEN  # noqa: E402

CONDITIONS = ["class1", "class1_k1", "class1_k3", "class1_k10", "class2", "class3"]


@lru_cache(maxsize=None)
def frozen(tier: int) -> dict:
    return json.loads((FROZEN / f"tier{tier}.json").read_text())


def molecule_keys(tier: int) -> set[str]:
    return {m["molecule_key"] for m in frozen(tier)["molecules"].values()}


def query_observation_keys(tier: int) -> set[str]:
    return {k for m in frozen(tier)["molecules"].values() for k in m["query_observation_keys"]}


@lru_cache(maxsize=None)
def twin_observation_keys(tier: int) -> frozenset[str]:
    """The observation keys of the rows that are a query spectrum of the tier under another key (benchmark/peak_hash.py's
    peak_twins.parquet: same molecule, same 4-decimal peak list or within 1e-4 peak by peak)."""
    from benchmark.peak_hash import twins
    t = twins()
    return frozenset(t.loc[t["tier"] == tier, "twin_observation_key"])


def library_mask(table_molecule_keys, table_observation_keys, tier: int, condition: str) -> np.ndarray:
    """Boolean mask over the rows of the cleaned table: True where a row is visible to a method under `condition`. The
    query spectra and their twins (twin_observation_keys) are hidden under every condition."""
    if condition not in CONDITIONS:
        raise ValueError(condition)
    mk = np.asarray(table_molecule_keys, dtype=object)
    ok = np.asarray(table_observation_keys, dtype=object)
    tier_keys, qkeys = molecule_keys(tier), query_observation_keys(tier)
    in_tier = np.fromiter((k in tier_keys for k in mk), bool, len(mk))
    hidden = qkeys | twin_observation_keys(tier)
    visible = ~np.fromiter((k in hidden for k in ok), bool, len(ok))
    if condition in ("class2", "class3"):
        visible &= ~in_tier
    elif condition.startswith("class1_k"):
        kept = {k for m in frozen(tier)["molecules"].values() for k in m["references_kept"][condition[8:]]}
        visible &= ~in_tier | np.fromiter((k in kept for k in ok), bool, len(ok))  # a kept twin stays hidden (above)
    return visible


@lru_cache(maxsize=None)
def alias_keys(tier: int) -> frozenset[str]:
    """The pool keys of the tier's answers under other keys (benchmark/frozen/alias_keys_t<tier>.json, written by
    benchmark/aliases.py: tautomers keyed by their own InChIKey block whose metric key is the answer's)."""
    path = FROZEN / f"alias_keys_t{tier}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run .venv/bin/python -I benchmark/aliases.py")
    return frozenset(k for v in json.loads(path.read_text()).values() for k in v)


def hidden_candidate_keys(tier: int, condition: str) -> set[str]:
    """Pool keys a method must not propose (class 3: the query molecules are outside every database): the molecules'
    keys and their aliases (alias_keys)."""
    return set(molecule_keys(tier)) | set(alias_keys(tier)) if condition == "class3" else set()
