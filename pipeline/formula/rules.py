"""The physical validity rules of a molecular formula (pipeline/docs/per-query-formula-enumeration.md, the
decisions of 9 November 2026): the element set, at least one carbon, even-electron parity, and a ring-and-double-bond
equivalent (RDBE) that is a non-negative integer. They are arithmetic facts about whether the atoms can form one neutral
closed-shell molecule, not statistics about which molecules are common, and every tool that decomposes a mass applies
them. Measured on the dev sets (pipeline/formula/recall.py; pipeline/results/formula/README.md) they cost 1 tier-1 answer of
2,146 (a silicon compound, by the element set) and 10 tier-2 answers of 3,172 (six permanently charged molecules, by
parity; two arsenic, one boron and one selenium compound, by the element set).

  ELEMENTS   the ten elements in the order every count array uses: C, H, N, O, P, S, F, Cl, Br, I
  MASSES     their monoisotopic masses, from pipeline.formula.elements.MASS (the legacy formula scorer's table,
             which the legacy pool's hydrogen counts use too), in that order
  parity     H + N + P + X even, X = F + Cl + Br + I: the nitrogen rule for a neutral even-electron molecule. An odd
             sum is a radical or an ion (CH3 against CH4)
  rdbe       C - (H + X)/2 + (N + P)/2 + 1: the rings plus double bonds a structure of the formula must have. An
             integer whenever the parity holds; at least 0 for any molecule (C6H14 is hexane at 0, benzene is 4,
             C6H16 cannot exist). It is SENIOR's third condition with the ground valences C 4, N 3, P 3, S 2, O 2; the
             same condition with the maximal valences N 5, P 5, S 6 (H + X <= 2C + 3N + 3P + 4S + 2, `senior_max`) is
             implied by it, so it needs no check of its own
  valid      the rules on an (n, 10) array of counts: carbon >= 1, parity, RDBE >= 0. The element set is the array's
             shape: a formula outside it has no counts (parse_formula gives None)
  pack_keys / unpack_keys   the formula key: the ten counts packed into one unsigned 64-bit integer, C in the top bits
             (KEY_WIDTHS: C 7, H 11, N 7, O 7, P 6, S 6, F 6, Cl 6, Br 4, I 4 bits, in ELEMENTS order; KEY_LAYOUT names
             the version). Each field holds the largest count a formula under pool.MASS_RANGE's 1,200 Da can carry, and
             pack_keys raises when a count overflows its field. The stage's tables carry the key instead of a string: a
             join or a membership test is one integer compare, 60 times cheaper than formatting a Hill string
             (pipeline/results/formula/README.md), and sorting by key sorts by C, then H, then the other elements
  formula_string / parse_formula   the Hill string of a count vector ("C27H30O16": C, H, then the other elements
             alphabetically, absent ones left out) for display, and back; None for a charge sign, an unknown element or
             a bad string
"""
from __future__ import annotations

import re

import numpy as np

from pipeline.formula.elements import MASS

VERSION = "1"
ELEMENTS = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I")
INDEX = {e: i for i, e in enumerate(ELEMENTS)}
MASSES = np.array([MASS[e] for e in ELEMENTS], dtype=np.float64)
HALOGENS = ("F", "Cl", "Br", "I")
HILL = ("C", "H") + tuple(sorted(e for e in ELEMENTS if e not in ("C", "H")))  # C, H, then alphabetical
KEY_LAYOUT = "u64-C7H11N7O7P6S6F6Cl6Br4I4-v1"
KEY_WIDTHS = np.array([7, 11, 7, 7, 6, 6, 6, 6, 4, 4], np.int64)  # bits per element, ELEMENTS order; 64 in all
KEY_SHIFTS = (64 - np.cumsum(KEY_WIDTHS)).astype(np.int64)  # C in the top bits
KEY_MAX = (1 << KEY_WIDTHS) - 1  # the largest count each field holds
assert int(KEY_WIDTHS.sum()) == 64
_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")


def _arr(counts) -> np.ndarray:
    a = np.asarray(counts)
    if a.ndim == 1:
        a = a[None, :]
    if a.ndim != 2 or a.shape[1] != len(ELEMENTS):
        raise ValueError(f"counts must be (n, {len(ELEMENTS)}) in ELEMENTS order; got shape {a.shape}")
    return a.astype(np.int64, copy=False)


def halogens(counts) -> np.ndarray:
    a = _arr(counts)
    return sum(a[:, INDEX[e]] for e in HALOGENS)


def parity(counts) -> np.ndarray:
    """H + N + P + X even."""
    a = _arr(counts)
    return (a[:, INDEX["H"]] + a[:, INDEX["N"]] + a[:, INDEX["P"]] + halogens(a)) % 2 == 0


def rdbe(counts) -> np.ndarray:
    """C - (H + X)/2 + (N + P)/2 + 1, as a float array (a half-integer when the parity fails)."""
    a = _arr(counts)
    return a[:, INDEX["C"]] - (a[:, INDEX["H"]] + halogens(a)) / 2.0 + (a[:, INDEX["N"]] + a[:, INDEX["P"]]) / 2.0 + 1.0


def senior_max(counts) -> np.ndarray:
    """SENIOR's third condition with the maximal valences (N 5, P 5, S 6): H + X <= 2C + 3N + 3P + 4S + 2. Implied by
    RDBE >= 0; kept for the tests that check the implication."""
    a = _arr(counts)
    return a[:, INDEX["H"]] + halogens(a) <= 2 * a[:, INDEX["C"]] + 3 * a[:, INDEX["N"]] + 3 * a[:, INDEX["P"]] + 4 * a[:, INDEX["S"]] + 2


def valid(counts) -> np.ndarray:
    """Carbon >= 1, parity, RDBE >= 0 (an integer by the parity), per row."""
    a = _arr(counts)
    r = rdbe(a)
    return (a[:, INDEX["C"]] >= 1) & parity(a) & (r >= 0) & (np.abs(r - np.round(r)) < 1e-9)


def failing_rule(counts) -> list[str | None]:
    """Per row, the first rule the formula fails ("carbon", "parity", "rdbe"), or None when it passes."""
    a = _arr(counts)
    out = []
    for row, p, r in zip(a, parity(a), rdbe(a)):
        if row[INDEX["C"]] < 1:
            out.append("carbon")
        elif not p:
            out.append("parity")
        elif r < 0:
            out.append("rdbe")
        else:
            out.append(None)
    return out


def mass_of(counts) -> np.ndarray:
    """Monoisotopic masses of the rows."""
    return _arr(counts).astype(np.float64) @ MASSES


def pack_keys(counts) -> np.ndarray:
    """The uint64 formula keys of the rows (KEY_LAYOUT); raises when a count does not fit its field."""
    a = _arr(counts)
    if (a < 0).any() or (a > KEY_MAX[None, :]).any():
        bad = np.flatnonzero(((a < 0) | (a > KEY_MAX[None, :])).any(axis=1))
        raise ValueError(f"{len(bad)} formulas have a count outside the key layout {KEY_LAYOUT} (first: {a[bad[0]].tolist()})")
    key = np.zeros(len(a), np.uint64)
    for i in range(len(ELEMENTS)):
        key |= a[:, i].astype(np.uint64) << np.uint64(KEY_SHIFTS[i])
    return key


def unpack_keys(keys) -> np.ndarray:
    """The (n, 10) int64 counts of uint64 keys."""
    k = np.asarray(keys, np.uint64).ravel()
    out = np.zeros((len(k), len(ELEMENTS)), np.int64)
    for i in range(len(ELEMENTS)):
        out[:, i] = ((k >> np.uint64(KEY_SHIFTS[i])) & np.uint64(KEY_MAX[i])).astype(np.int64)
    return out


def formula_strings(counts) -> list[str]:
    """The Hill strings of the rows, for display (numpy's string functions: the symbol alone for a count of one, the
    symbol and the count above one, nothing for zero)."""
    a = _arr(counts)
    out = np.full(len(a), "", dtype="U1")
    for e in HILL:
        n = a[:, INDEX[e]]
        piece = np.where(n == 0, "", np.where(n == 1, e, np.strings.add(e, n.astype(str))))
        out = np.strings.add(out, piece)
    return out.tolist()


def formula_string(counts) -> str:
    """The Hill string of one count vector."""
    a = _arr(counts)
    if len(a) != 1:
        raise ValueError("one count vector")
    return formula_strings(a)[0]


def parse_formula(text) -> np.ndarray | None:
    """The counts of a plain Hill formula over the ten elements ("C8H15N7O2S2"); None for a non-string, an empty
    string, a charge sign or anything else the ten elements do not spell (a charged or isotope-labelled formula, an
    element outside the set)."""
    if not isinstance(text, str) or not text:
        return None
    counts = np.zeros(len(ELEMENTS), np.int64)
    pos = 0
    for m in _TOKEN.finditer(text):
        if m.start() != pos:
            return None
        pos = m.end()
        e, n = m.group(1), m.group(2)
        if e not in INDEX:
            return None
        counts[INDEX[e]] += int(n) if n else 1
    if pos != len(text):
        return None
    return counts
