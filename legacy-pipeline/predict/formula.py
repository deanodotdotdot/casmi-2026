"""A formula-level score: how well the subformulae of a candidate's molecular formula explain a molecule's fragment
peaks under each spectrum's adduct (results/rankers/formula/README.md). One score per distinct formula of a window,
cheap enough for every row of it; the window order of a merge variant with a `formula_order` block
(predict/merge.py) adds `weight` times its z over the window to S4's order score, and the scorer
predict/scorers/formula.py serves the same numbers to the re-ranker's trees. numpy only (no RDKit): the composition
is read from the SMILES string and the hydrogen count from the pool's exact mass.

The pieces:
  composition   the heavy-atom composition of a SMILES ("C8N4O2"), parsed from the string: every atom outside brackets
                of the organic subset (B C N O P S F Cl Br I, aromatic b c n o p s) and every bracket atom's element,
                hydrogens (H, [2H], [3H]) and the wildcard left out. It equals predict.adjust.composition (RDKit) for
                every SMILES RDKit parses (tests/test_formula.py checks a sample of the pool); a SMILES it cannot read
                gives None.
  formula       the composition plus a hydrogen count, round((exact mass - heavy mass) / H): within a 5 or 10 ppm
                window two rows of one heavy composition have one formula (a hydrogen is 1.008 Da).
  the space     every heavy-atom sub-vector v of the formula (each element from 0 to its count, at least one heavy
                atom) that passes the element-ratio bounds RATIO (Kind and Fiehn's ratios, loosened by a constant for
                small fragments; a carbon-free fragment only as a small inorganic ion: PO3, H2PO4, HSO4, NO3, Cl,
                ...), with hydrogens h between two ring-double-bond-equivalent bounds: at most min(H of the formula,
                the H at RDBE 0) + 1, the RDBE (sum of n_e (valence_e - 2) / 2 + 1 with the lowest valences) at or
                above 0 as SIRIUS's RDBE >= -0.5 for the ion, and at least the H at RDBE_MAX (0.75 per carbon, 0.5 per
                N or P, + 1: a fully fused aromatic system) - 1, so that a bare C5 is not a fragment; the +-1 is
                frag2's hydrogen shift. The neutral-equivalent masses m(v) + h m(H), sorted, are cached per formula
                (at most MAX_IONS; a larger space gives NaN).
  a spectrum    frag2's usable spectrum (predict/scorers/frag2.py spectrum_of: a singly charged ion of one molecule,
                peaks at least FLOOR of the base peak, below the precursor minus BELOW_PRECURSOR, the MAX_PEAKS
                strongest, weights sqrt(intensity) normalised to 1) with its charge carriers (a proton for positive,
                minus one for negative, Na+ or K+ kept on the fragment for [M+Na]+ and [M+K]+). A peak is explained by
                a formula when some ion of its space plus a carrier is within max(TOL_DA, TOL_PPM m/z) (frag2's 5 mDa
                or 10 ppm).
Per formula and spectrum:
  explained     sum_p w_p [p explained]: the intensity share the formula's plausible subformulae explain
  precision     the share of the formula's distinct ions in the spectrum's fragment region (from its lowest peak to
                the precursor region) that some peak matches: a formula with a larger space explains more by chance
                and pays for it here
  llr           sum_p w_p of log(PI / q) for an explained peak and log((1 - PI) / (1 - q)) for another, q the share of
                the region the formula's ion windows cover (frag2's per-peak likelihood ratio against chance)
Per molecule, each averaged over its usable spectra (nanmean, as frag2); NaN without a usable spectrum or for a formula
outside the element table or the space cap. Within a window (`window_table`): each formula's rank by the primary score
(1 + the formulas strictly above), its gap to the best other formula (the best's gap is to the second; NaN alone), and
per molecule the formulas within MARGIN of the best.
"""
from __future__ import annotations

import re
from collections import OrderedDict

import numpy as np

# monoisotopic masses (the most common isotope) and the lowest valences of the elements a formula may hold
MASS = {"H": 1.00782503207, "C": 12.0, "N": 14.0030740048, "O": 15.99491461956, "P": 30.97376163, "S": 31.97207100, "F": 18.99840322,
        "Cl": 34.96885268, "Br": 78.9183371, "I": 126.904473, "Si": 27.9769265325, "B": 11.0093054, "Se": 79.9165213, "As": 74.9215965,
        "Na": 22.9897692809, "K": 38.96370668, "Li": 7.01600455, "Ge": 73.9211778, "Te": 129.9062244, "Sn": 119.9021947}
VALENCE = {"H": 1, "C": 4, "Si": 4, "Ge": 4, "Sn": 4, "N": 3, "P": 3, "As": 3, "B": 3, "O": 2, "S": 2, "Se": 2, "Te": 2, "F": 1, "Cl": 1,
           "Br": 1, "I": 1, "Na": 1, "K": 1, "Li": 1}
H = MASS["H"]
HALOGENS = ("F", "Cl", "Br", "I")
# element-ratio bounds of a fragment, n_e <= a * C + b (Kind and Fiehn's extended ratios a, loosened by b for small
# fragments; an element without an entry: at most `b` of OTHER)
RATIO = {"N": (4, 1), "O": (3, 4), "P": (2, 1), "S": (3, 1), "F": (6, 3), "Cl": (2, 1), "Br": (2, 1), "I": (2, 1), "Si": (1, 1)}
OTHER = (1, 1)
# the largest plausible RDBE of a fragment: 1 + the sum of n_e * RDBE_MAX[e] (0.75 per carbon: a fully fused aromatic
# system; 0.5 per N or P in a ring), so that a bare C5 or C10H2 is not a fragment
RDBE_MAX = {"C": 0.75, "Si": 0.75, "N": 0.5, "P": 0.5, "B": 0.5}
TOL_DA, TOL_PPM = 0.005, 10.0  # frag2's tolerance
FLOOR, MAX_PEAKS, BELOW_PRECURSOR = 0.01, 40, 1.5  # frag2's spectrum
PI = 0.6  # frag2's LLR_PI: the chance a peak is explained by the true formula
MAX_IONS = 4_000_000
MARGIN = 0.05  # formulas within this of the best primary score count as close
PRIMARY = "explained"  # the window order's score (predict/merge.py formula_order.score may name another)
SCORES = ("explained", "precision", "llr")

_BRACKET = re.compile(r"\[([^\]]*)\]")
_ORGANIC = re.compile(r"Cl|Br|[BCNOPSFI]|[bcnops]")
_BRACKET_ELEMENT = re.compile(r"^\d*([A-Z][a-z]?|[a-z][a-z]?|\*)")
_AROMATIC2 = {"se": "Se", "as": "As", "te": "Te"}


def composition(smiles) -> str | None:
    """The heavy-atom composition of a SMILES string ("C8N4O2", elements sorted as predict.adjust.composition sorts
    them), read from the string; None for a non-string, an empty string or a bracket atom it cannot read."""
    if not isinstance(smiles, str) or not smiles:
        return None
    counts: dict[str, int] = {}
    for m in _BRACKET.finditer(smiles):
        e = _BRACKET_ELEMENT.match(m.group(1))
        if e is None:
            return None
        el = e.group(1)
        if el[0].islower():
            el = _AROMATIC2.get(el) or el[0].upper()
        if el in ("H", "*"):
            continue
        counts[el] = counts.get(el, 0) + 1
    rest = _BRACKET.sub(" ", smiles)
    if "[" in rest or "]" in rest:
        return None
    for m in _ORGANIC.finditer(rest):
        el = m.group(0)
        el = el.upper() if el.islower() else el
        counts[el] = counts.get(el, 0) + 1
    return "".join(f"{el}{counts[el]}" for el in sorted(counts))  # "" without a heavy atom, as RDKit's


_COMP = re.compile(r"([A-Z][a-z]?)(\d+)")


def parse_composition(comp: str) -> dict[str, int] | None:
    """{element: count} of a composition string, None when it does not parse."""
    if not isinstance(comp, str) or not comp:
        return None
    parts = _COMP.findall(comp)
    if "".join(f"{e}{n}" for e, n in parts) != comp:
        return None
    return {e: int(n) for e, n in parts}


def hydrogens(comp: str, mass: float) -> int | None:
    """The hydrogen count of the formula of heavy composition `comp` and exact mass `mass` (None outside the element
    table, for a non-finite mass, or a count below 0)."""
    c = parse_composition(comp)
    if c is None or not np.isfinite(mass) or any(e not in MASS for e in c):
        return None
    h = int(round((float(mass) - sum(MASS[e] * n for e, n in c.items())) / H))
    return h if h >= 0 else None


def formula_string(comp: str, h: int) -> str:
    """The formula of a composition and a hydrogen count, in the composition's element order with H appended."""
    return f"{comp}H{int(h)}"


# ------------------------------------------------------------------------------------------------------------ the space

_SPACE: OrderedDict = OrderedDict()  # formula -> sorted neutral-equivalent ion masses (or None)
_SPACE_ENTRIES = 4096


def space(comp: str, h_total: int) -> np.ndarray | None:
    """The sorted neutral-equivalent masses m(v) + h m(H) of the formula's plausible fragments (the module's docstring),
    cached per formula; None outside the element table or above MAX_IONS."""
    key = (comp, int(h_total))
    if key in _SPACE:
        _SPACE.move_to_end(key)
        return _SPACE[key]
    out = _build_space(comp, int(h_total))
    _SPACE[key] = out
    while len(_SPACE) > _SPACE_ENTRIES:
        _SPACE.popitem(last=False)
    return out


def _build_space(comp: str, h_total: int) -> np.ndarray | None:
    c = parse_composition(comp)
    if c is None or any(e not in MASS for e in c):
        return None
    els = sorted(c)
    shape = tuple(c[e] + 1 for e in els)
    n = int(np.prod(shape, dtype=np.float64))
    if n > MAX_IONS:
        return None
    V = np.indices(shape, dtype=np.int32).reshape(len(els), -1).T  # (n, k) heavy sub-vectors
    V = V[V.sum(axis=1) > 0]
    carbon = V[:, els.index("C")] if "C" in els else np.zeros(len(V), np.int32)
    ok = np.ones(len(V), bool)
    for j, e in enumerate(els):
        if e == "C":
            continue
        a, b = RATIO.get(e, OTHER)
        ok &= V[:, j] <= a * carbon + b
    V = V[ok]
    if len(V) == 0:
        return np.zeros(0)
    mass = V.astype(np.float64) @ np.array([MASS[e] for e in els])
    h0 = 2 + V @ np.array([VALENCE[e] - 2 for e in els], np.int64)  # H at RDBE 0 with the lowest valences
    unsat = (V @ np.array([RDBE_MAX.get(e, 0.0) for e in els])) + 1.0  # the largest plausible RDBE of the fragment
    hmax = np.minimum(h0, h_total) + 1  # frag2's hydrogen shift of +1 (the ion's RDBE >= -0.5)
    hmin = np.maximum(np.ceil(h0 - 2 * unsat - 1e-9).astype(np.int64) - 1, 0)  # and of -1 below the RDBE ceiling
    keep = hmax >= hmin
    mass, hmax, hmin = mass[keep], hmax[keep], hmin[keep]
    counts = hmax - hmin + 1
    if int(counts.sum()) > MAX_IONS:
        return None
    base = np.repeat(mass + hmin * H, counts)
    hs = np.arange(int(counts.sum())) - np.repeat(np.cumsum(counts) - counts, counts)
    return np.sort(base + hs * H)


# --------------------------------------------------------------------------------------------------------- the spectra

def spectrum(mz, it, precursor_mz, adduct):
    """frag2's usable spectrum (predict.scorers.frag2.spectrum_of): (m/z ascending, weights summing to 1, carriers,
    lowest peak, top of the fragment region), or None."""
    from predict.scorers.frag2 import spectrum_of
    s = spectrum_of(mz, it, precursor_mz, adduct)
    if s is None:
        return None
    return s.mz, s.w, tuple(s.carriers), float(s.lo), float(s.hi)


def spectra_of_specs(specs) -> list:
    """The usable spectra of a molecule's (mz, it, precursor_mz, adduct) tuples, in order."""
    out = []
    for mz, it, p, a in specs:
        s = spectrum(mz if mz is not None else [], it if it is not None else [], p, a)
        if s is not None:
            out.append(s)
    return out


def _tol(mz):
    return np.maximum(TOL_DA, TOL_PPM * 1e-6 * np.asarray(mz, np.float64))


class Targets:
    """A molecule's usable spectra flattened for one pass per formula: every (spectrum, carrier, peak) as a target m/z
    minus the carrier with its tolerance, grouped by (spectrum, carrier) with each group's fragment region (from the
    spectrum's lowest peak to the top of its fragment region, minus the carrier) and each spectrum's chance terms."""

    def __init__(self, spectra: list):
        self.n_spectra = len(spectra)
        t, tol, grp, spec, peak, r0, r1, w, widths = [], [], [], [], [], [], [], [], []
        g = 0
        offset = 0
        for i, (mz, wt, carriers, lo, hi) in enumerate(spectra):
            tl = _tol(mz)
            for c in carriers:
                t.append(mz - c)
                tol.append(tl)
                grp.append(np.full(len(mz), g, np.int64))
                peak.append(offset + np.arange(len(mz)))
                r0.append(lo - c - 1e-9)
                r1.append(hi - c)
                spec.append(i)
                g += 1
            w.append(wt)
            widths.append((float(_tol(0.5 * (lo + hi))), max(hi - lo, 1.0)))
            offset += len(mz)
        self.t = np.concatenate(t) if t else np.zeros(0)
        self.tol = np.concatenate(tol) if tol else np.zeros(0)
        self.group = np.concatenate(grp) if grp else np.zeros(0, np.int64)
        self.peak = np.concatenate(peak) if peak else np.zeros(0, np.int64)
        self.r0, self.r1 = np.asarray(r0, np.float64), np.asarray(r1, np.float64)
        self.group_spectrum = np.asarray(spec, np.int64)
        self.w = np.concatenate(w) if w else np.zeros(0)
        self.peak_spectrum = np.repeat(np.arange(len(spectra)), [len(x[0]) for x in spectra]) if spectra else np.zeros(0, np.int64)
        self.tol_mid = np.array([x[0] for x in widths]) if widths else np.zeros(0)
        self.width = np.array([x[1] for x in widths]) if widths else np.zeros(0)
        self.n_groups = g


def molecule_scores(ions: np.ndarray, tg: Targets) -> np.ndarray:
    """(3,) explained, precision and llr of one formula's sorted neutral-equivalent ions against a molecule's targets,
    each the mean over its usable spectra (the module's docstring); NaN without a spectrum."""
    if tg.n_spectra == 0:
        return np.full(len(SCORES), np.nan)
    a = np.searchsorted(ions, tg.t - tg.tol, "left")
    b = np.searchsorted(ions, tg.t + tg.tol, "right")
    hit = np.zeros(len(tg.w), bool)
    hit[tg.peak[b > a]] = True
    explained = np.bincount(tg.peak_spectrum, weights=tg.w * hit, minlength=tg.n_spectra)
    r0 = np.searchsorted(ions, tg.r0, "left")
    r1 = np.searchsorted(ions, tg.r1, "right")
    # the region's distinct ions some peak matches: per group the union of the peaks' index ranges (sorted targets, so
    # the ranges' ends do not decrease), clipped to the region
    lo, hi = np.clip(a, r0[tg.group], r1[tg.group]), np.clip(b, r0[tg.group], r1[tg.group])
    prev = np.empty_like(hi)
    if len(hi):
        prev[1:] = hi[:-1]
        first = np.r_[True, tg.group[1:] != tg.group[:-1]]
        prev[first] = r0[tg.group[first]]
    covered = np.maximum(0, hi - np.maximum(lo, prev))
    n_hit_g = np.bincount(tg.group, weights=covered, minlength=tg.n_groups)
    n_region_g = (r1 - r0).astype(np.float64)
    n_hit = np.bincount(tg.group_spectrum, weights=n_hit_g, minlength=tg.n_spectra)
    n_region = np.bincount(tg.group_spectrum, weights=n_region_g, minlength=tg.n_spectra)
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(n_region > 0, n_hit / n_region, np.nan)
    q = np.clip(n_region * 2 * tg.tol_mid / tg.width, 1e-3, 0.95)
    llr = np.log(PI / q) * explained + np.log((1 - PI) / (1 - q)) * (1 - explained)
    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.array([explained.mean(), np.nanmean(prec), llr.mean()])


def spectrum_scores(ions: np.ndarray, sp) -> tuple[float, float, float]:
    """(explained, precision, llr) of one formula's ions against one usable spectrum (molecule_scores of one)."""
    return tuple(float(x) for x in molecule_scores(ions, Targets([sp])))


def formula_scores(formulas, spectra) -> np.ndarray:
    """(len(formulas), 3): explained, precision and llr of each (composition, hydrogens) formula against a molecule's
    usable spectra (spectra_of_specs, or their Targets), averaged over the spectra; NaN without a spectrum or a space."""
    tg = spectra if isinstance(spectra, Targets) else Targets(spectra)
    out = np.full((len(formulas), len(SCORES)), np.nan)
    if tg.n_spectra == 0:
        return out
    for i, (comp, h) in enumerate(formulas):
        if comp is None or h is None:
            continue
        ions = space(comp, h)
        if ions is None:
            continue
        out[i] = molecule_scores(ions, tg)
    return out


# ----------------------------------------------------------------------------------------------------------- a window

def row_formulas(comps, masses) -> tuple[list, np.ndarray]:
    """The distinct formulas of a window's rows and each row's index into them (-1 for a row without one): the
    formula of a composition takes its hydrogen count from the first row of the composition with a finite mass, in
    the order of the sorted (composition, mass) pairs, so that the result does not depend on the rows' order."""
    comps = list(comps)
    masses = np.asarray(masses, np.float64)
    idx = np.full(len(comps), -1, np.int64)
    by_comp: dict[str, list] = {}
    for i, c in enumerate(comps):
        if c is not None and np.isfinite(masses[i]):
            by_comp.setdefault(c, []).append(i)
    formulas, keys = [], sorted(by_comp)
    for j, c in enumerate(keys):
        rows = by_comp[c]
        h = hydrogens(c, float(np.min(masses[rows])))
        formulas.append((c, h))
        idx[rows] = j
    return formulas, idx


def relative(v: np.ndarray, margin: float = MARGIN) -> tuple[np.ndarray, np.ndarray, int]:
    """(rank, gap, n_close) of each formula's score among the window's: rank 1 + the formulas strictly above, gap the
    value minus the best other (NaN alone or for NaN), n_close the formulas within `margin` of the best (0 without a
    score)."""
    v = np.asarray(v, np.float64)
    rank, gap = np.full(len(v), np.nan), np.full(len(v), np.nan)
    ok = ~np.isnan(v)
    if not ok.any():
        return rank, gap, 0
    x = v[ok]
    s = np.sort(x)
    rank[ok] = 1 + (len(x) - np.searchsorted(s, x, "right"))
    if len(x) >= 2:
        best, second = s[-1], s[-2]
        gap[ok] = x - np.where(x == best, second, best)
    return rank, gap, int((x >= s[-1] - margin).sum())


def window_table(comps, masses, spectra, score: str = PRIMARY) -> dict:
    """A window's formula evidence per row: {"formulas", "index" (row -> formula, -1 none), "scores" (n_formulas, 3),
    "row_scores" (rows, 3; NaN without a formula), "rank" and "gap" of each row's formula by `score` among the window's
    formulas, "n_close", "group" (the window's rows of the row's formula)}."""
    formulas, idx = row_formulas(comps, masses)
    sc = formula_scores(formulas, spectra)
    j = SCORES.index(score)
    rank, gap, n_close = relative(sc[:, j]) if len(formulas) else (np.zeros(0), np.zeros(0), 0)
    has = idx >= 0
    rows = np.full((len(idx), len(SCORES)), np.nan)
    rows[has] = sc[idx[has]]
    r_rank, r_gap, group = np.full(len(idx), np.nan), np.full(len(idx), np.nan), np.full(len(idx), np.nan)
    r_rank[has], r_gap[has] = rank[idx[has]], gap[idx[has]]
    if has.any():
        group[has] = np.bincount(idx[has], minlength=len(formulas))[idx[has]]
    return {"formulas": formulas, "index": idx, "scores": sc, "row_scores": rows, "rank": r_rank, "gap": r_gap, "n_close": n_close, "group": group}


BY = ("rows", "formulas")  # what the order's z standardises over


def order_term(row_score: np.ndarray, index=None, by: str = "rows") -> np.ndarray:
    """The term a formula_order adds, times its weight, to S4's order score: the z of the rows' formula scores over the
    window's rows with a score (by "rows"), or over the window's distinct formulas with a score, each once, given to
    their rows (by "formulas"; `index` maps each row to its formula, -1 none, as window_table's); predict.merge.standardise
    either way, 0 for a row without a score."""
    from predict.merge import standardise
    v = np.asarray(row_score, np.float64)
    out = np.zeros(len(v))
    ok = ~np.isnan(v)
    if by == "rows":
        if ok.sum() >= 2:
            out[ok] = standardise(v[ok])
        return out
    if by != "formulas":
        raise ValueError(f"by {by!r}: one of {BY}")
    idx = np.asarray(index, np.int64)
    ok &= idx >= 0
    if not ok.any():
        return out
    ids, first = np.unique(idx[ok], return_index=True)  # the formulas in index order (window_table's sorted compositions)
    z = standardise(v[ok][first])
    out[ok] = z[np.searchsorted(ids, idx[ok])]
    return out
