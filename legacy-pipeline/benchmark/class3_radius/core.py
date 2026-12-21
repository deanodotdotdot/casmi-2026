"""The radius condition's pure pieces: conditions, Tanimoto on packed fingerprints, generic Murcko scaffolds, the
analogue post-filter, the channel's choice with radius-hidden pool rows, and the reciprocal rank of a chosen list.

A condition hides, per molecule, the standard class-3 set (the tier's molecules and their aliases:
benchmark.conditions.hidden_candidate_keys and library_mask) plus every structure s with
  radius t     Tanimoto(s, answer) >= t (Morgan radius 2, 2,048 bits; predict.scorers.analogue.fingerprint)
  scaffold    the same generic Murcko scaffold as the answer (an acyclic answer has no scaffold to share: the variant
              then hides nothing beyond the standard set)
  exact       nothing more (the standard condition)
Hiding at any t is a superset of exact hiding, and a larger t hides a subset of what a smaller t hides.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_ANALOGUES = 100  # predict.scorers.analogue.N_ANALOGUES: the analogues a molecule keeps (the channel reads all of them)
RELATIVES = 20  # predict.class3.channel.RELATIVES: the analogues with a SMILES that the generator edits


@dataclass(frozen=True)
class Condition:
    name: str
    t: float | None = None  # hide Tanimoto >= t
    scaffold: bool = False  # hide the answer's generic Murcko scaffold

    @property
    def exact(self) -> bool:
        return self.t is None and not self.scaffold


CONDITIONS = (Condition("exact"), Condition("r0.9", 0.9), Condition("r0.8", 0.8), Condition("r0.7", 0.7), Condition("r0.6", 0.6),
              Condition("r0.5", 0.5), Condition("scaffold", scaffold=True))
BY_NAME = {c.name: c for c in CONDITIONS}
RADII = tuple(c for c in CONDITIONS if c.t is not None)


def hidden(cond: Condition, sim, same_scaffold) -> np.ndarray:
    """Whether `cond` hides structures with Tanimoto `sim` to the answer and `same_scaffold` (beyond the standard set).
    NaN similarity (no fingerprint) never hides by radius."""
    sim = np.asarray(sim, np.float64)
    out = np.zeros(sim.shape, bool)
    if cond.t is not None:
        out |= np.nan_to_num(sim, nan=-1.0) >= cond.t
    if cond.scaffold:
        out |= np.asarray(same_scaffold, bool)
    return out


# ------------------------------------------------------------------------------------------------------ fingerprints

def fp64(fp_u8: np.ndarray) -> np.ndarray:
    """(n, 32) uint64 view of (n, 256) packed fingerprints (numpy.packbits rows)."""
    a = np.ascontiguousarray(fp_u8, np.uint8)
    return a.reshape(len(a), -1).view(np.uint64)


def popcount64(a: np.ndarray) -> np.ndarray:
    return np.bitwise_count(a).sum(axis=-1, dtype=np.int64)


def tanimoto_one(q64: np.ndarray, B64: np.ndarray, popB: np.ndarray | None = None) -> np.ndarray:
    """(n,) Tanimoto of one packed fingerprint (32 uint64) against B64 (n, 32); 0 where both are empty."""
    if popB is None:
        popB = popcount64(B64)
    inter = np.bitwise_count(B64 & q64[None, :]).sum(axis=1, dtype=np.int64)
    union = int(np.bitwise_count(q64).sum()) + popB - inter
    return np.where(union > 0, inter / np.maximum(union, 1), 0.0)


def fingerprint(smiles: str):
    """The analogue scorer's packed Morgan fingerprint (uint8, 256), or None."""
    from predict.scorers.analogue import fingerprint as fp
    return fp(smiles)


def generic_scaffold(smiles: str) -> str | None:
    """The generic Murcko scaffold's canonical SMILES ("" for an acyclic structure, None when RDKit cannot read it)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if m is None:
        return None
    if m.GetRingInfo().NumRings() == 0:
        return ""
    try:
        g = MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(m))
        return Chem.MolToSmiles(g)
    except Exception:  # noqa: BLE001
        return None


def same_scaffold(answer_scaffold: str | None, scaffolds) -> np.ndarray:
    """Whether each of `scaffolds` is the answer's (never for an acyclic or unreadable answer)."""
    s = np.asarray(list(scaffolds), dtype=object)
    if not answer_scaffold:
        return np.zeros(len(s), bool)
    return s == answer_scaffold


# ------------------------------------------------------------------------------------------------- the analogue list

def filter_analogues(analogues: dict, hide: set, n: int = N_ANALOGUES) -> dict:
    """The first `n` analogues of a deep list (best first) that `hide` leaves visible, in order: the list the served search
    returns under the larger mask when the deep list holds at least `n` visible analogues or is the search's whole list."""
    out = {}
    for k, v in analogues.items():
        if len(out) >= n:
            break
        if k not in hide:
            out[k] = v
    return out


# --------------------------------------------------------------------------------------------------- the pool rows

def visible_pool_row(key, mass: float, pool_rows: dict, row_hidden=None, ppm: float = 1.0) -> bool:
    """predict.class3.generate.is_pool_row on {key: [(mass, row id)]}, a row counting only when `row_hidden(row id)` is
    false (the radius hides it). Without row_hidden it is is_pool_row."""
    if key is None or key not in pool_rows:
        return False
    for m, r in pool_rows[key]:
        if abs(m - mass) <= ppm * 1e-6 * mass and not (row_hidden is not None and row_hidden(r)):
            return True
    return False


def select_radius(scored: list, threshold: float, n: int, pool_rows: dict, forbidden=frozenset(), row_hidden=None) -> list:
    """predict.class3.channel.select with the radius condition's pool: a candidate that is a pool row at its own mass is
    left to the pool only when that row is visible (not in `forbidden`, the standard hidden keys, and not hidden by the
    radius through `row_hidden`). Without row_hidden it is select."""
    from predict.class3.generate import inchikey14
    from predict.merge import metric_key
    out, seen = [], set()
    for c, p in scored:
        if len(out) >= n or p < threshold:
            break
        if c.key is None:
            c.key = metric_key(c.smiles)
        if c.key is None or c.key in seen:
            continue
        if c.inchikey14 is None:
            c.inchikey14 = inchikey14(c.smiles)
        if any(k not in forbidden and visible_pool_row(k, c.mass, pool_rows, row_hidden) for k in (c.key, c.inchikey14)):
            continue
        seen.add(c.key)
        out.append(c)
    return out


def reciprocal_rank(chosen_kc: list, accepted: list, slots) -> tuple[float, int]:
    """(1/slot, slot) of the first chosen candidate the competition's scorer accepts as the answer (benchmark.scorer:
    its (metric key, heavy-atom composition) equals an accepted structure's), the chosen at `slots` in order; (0, 0)
    without one. Exact for the class-3 condition when the pool's list never holds the answer and has at least
    slots[-1] - 1 keys."""
    for slot, (key, comp) in zip(slots, chosen_kc):
        if key is not None and any(key == ak and comp == ac for ak, ac in accepted):
            return 1.0 / slot, int(slot)
    return 0.0, 0
