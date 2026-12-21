"""The spectra's evidence on the enumerated formulas, by peak decomposition (pipeline/results/formula_rank/scorer_rank.md).

The committed formula scorer (legacy-pipeline/predict/formula.py) enumerates every plausible subformula of a formula, sorts their
masses and asks which peaks fall within tolerance of one. Measured on the formula stage's tables it orders the
formulas well below 700 Da and fails above: its chance term, the share of the fragment region the formula's ion
windows cover, is clipped at 0.95, and past the clip its score falls as a formula explains more; and a formula above
900 Da has millions of subformulae, at half a second each. This module keeps the scorer's definitions of a fragment
and of a usable spectrum and changes three things:

  decomposition  the subformulae are never enumerated. A fragment is a hetero-atom sub-vector a (N, O, P, S, F, Cl, Br,
                 I, each from 0 to the formula's count) with c carbons and h hydrogens, under the committed rules: the
                 element-ratio bounds RATIO on (a, c), at least one heavy atom, and h between the two RDBE bounds
                 (that module's docstring; frag2's hydrogen shift of +-1 included). For fixed (a, c) the allowed
                 ions are an arithmetic progression base + h m(H), h in [hmin, hmax], base = m(a) + 12 c, so a peak's
                 neutral-equivalent mass t matches the pair iff (t - base) mod m(H) is within tolerance of 0 and
                 round((t - base) / m(H)) lies in [hmin, hmax]. The pairs are built without a filter: the ratio bounds
                 give each hetero vector its least carbon count and the RDBE bounds its largest, c <= 2 (H + 2 + its
                 halogens). They are sorted once per formula by (phase bin, base), the phase base mod m(H) cut into
                 PHASE_BINS bins, and a peak reads the pairs of the two or three bins its tolerance spans whose base
                 lies within (hmax m(H) + tolerance) below it. A formula with more than MAX_PAIRS pairs gets NaN.
  deviation      a matched peak is scored by how far it lands from the ion, not only that it landed: under the true
                 formula the deviation d is normal with sigma = SIGMA_FRACTION x tolerance (the window is +-3 sigma),
                 under chance it is uniform over the window; gamma(d) = the ratio of the two densities, 2.39 at d = 0
                 and 0.03 at the window's edge.
  chance         per peak, not per region, and never clipped: q_p = 1 - exp(-lambda_p), lambda_p the formula's ion
                 density around the peak times the hit window's width 2 tol, summed over the peak's carriers (the
                 Poisson approximation of a union of windows). By default (CHANCE_WINDOW None) the density is over the
                 peak's whole Dalton, from a histogram of the pairs' progressions (an estimate a few percent high,
                 counting at least the matched ion, which may lie across the Dalton's edge). With `window` = w the
                 density is instead the exact count of the formula's ions within w tolerances of the peak, read from
                 the pairs by the phase search that finds the match, over 2 w tol. Checked against the observed hit
                 rate of the tables' wrong formulas, the Dalton density is two to three times too low at low mass and
                 four to seven times too high above 700 Da (ions cluster by mass defect within a Dalton) and the count
                 within 5 tolerances is within 0.02 in every band; but the window ranks the answer worse on both dev
                 tiers: the Dalton density is nearly the same at every peak of a formula, so dividing each hit by it
                 prices the formula's density, which favours the answer, among the sparsest formulas of its table,
                 while the local count is nearly the same for every formula that hits a peak and carries no such
                 prior (pipeline/results/formula_rank/scorer_rank.md, "The chance band" and "The window chance term").
  prior          a term for the formula itself, once, not per hit: PRIOR x log(ion count) is subtracted from llr_hits
                 and llr (PRIOR = 0 by default, the measured default order). The answer is among the sparsest
                 formulas of its table (the 7th percentile by pair count), and the Dalton density, nearly the same at
                 every peak of a formula, priced that density on every hit; the prior makes it one explicit term, so
                 that the chance term can be the calibrated window. Measured on tier 1 at 0.2, it restores under the
                 window what the window lost in the first ten and on the test-like slice but not first place, and is
                 a wash at the top under the Dalton (pipeline/results/formula_rank/scorer_rank.md, "A density prior as its own
                 term"); the default stays 0.
Per peak p with weight w_p (frag2's sqrt intensity, summing to 1 per spectrum), under the model that the true formula
explains a peak with probability PI by a true fragment (deviation ~ normal) and otherwise the peak is noise, which a
formula matches by chance with probability q_p (deviation ~ uniform):
  explained    sum_p w_p [p matched]                                            (the committed scorer's explained)
  llr_hits     sum_p w_p log(PI / q_p + 1 - PI) over matched peaks + log(1 - PI) over the others: the committed llr
               with the chance model repaired and nothing else (a hit under a formula whose ions cover the Dalton is
               worth nothing, a miss always costs log(1 - PI), so the score grows with what is explained; under a
               window w a matched peak has at least its own ion in it, so q_p >= 1 - exp(-1 / w), 0.18 at w = 5, and
               a hit is worth at most log(PI / 0.18 + 1 - PI) = 1.3)
  llr          the same with PI gamma(d_p) / q_p for a matched peak: the deviation term added
  deviation    the w-weighted mean of |d_p| / tol_p over the matched peaks (a diagnostic; NaN without a match)
  log_ions     log of the formula's ion count, the size of its ion space (the sum over its pairs of the hydrogen range)
  log_pairs    log of the formula's pair count
the first four each the mean over the molecule's usable spectra, as the committed scorer averages, and llr_hits and
llr less PRIOR x log_ions; the two logs are the formula's alone. NaN throughout without a usable spectrum.
PI is frag2's 0.6 by default; it is a property of the spectra, not a knob, and `pi` can be given to the scoring functions
(pipeline/results/formula_rank/scripts/pi_estimate.py estimates it from labelled spectra as the answers' chance-corrected hit rate).
formula_scores computes these through a compiled pass over the pairs (numba; the last section of this module) whose
scores are bit for bit those of reference_scores, the path through pairs, match and molecule_scores.
Nothing here is wired into serving.
"""
from __future__ import annotations

import numpy as np

from pipeline.formula import elements
from pipeline.formula_rank import spectra as SP
from pipeline.formula.rules import ELEMENTS

try:
    from numba import njit
    COMPILED = True
except ImportError:  # pragma: no cover
    COMPILED = False

PI = SP.PI
SIGMA_FRACTION = 1.0 / 3.0
MAX_PAIRS = 2_000_000
PHASE_BINS = 64  # the phase (base mod m(H)) is cut into this many bins; a tolerance (at most 12 mDa) spans two or three
KEY_SCALE = 4096.0  # the sort key bin * KEY_SCALE + base: every base is below it
CHANCE_WINDOW: float | None = None  # the chance term's density: None for the peak's whole Dalton (the default; the measured
# order), a number for the exact ion count within that many tolerances of the peak (5 is calibrated and ranks worse)
PRIOR = 0.0  # the density prior's strength: PRIOR x log(ion count) is subtracted from llr_hits and llr (0: none, the measured default)
SCORES = ("explained", "llr_hits", "llr", "deviation", "log_ions", "log_pairs")
VERSION = "4"  # 4: a hetero vector's mass is summed element by element instead of by a matrix product, whose last bit depended on
# the linear algebra library's threads; the scores are revision 3's except where an ion sat within 1e-12 Da of a tolerance or a
# Dalton edge. 3: the pi, window and prior parameters and the two log columns; the default scores were revision 1's

H = elements.MASS["H"]
_C, _H = ELEMENTS.index("C"), ELEMENTS.index("H")
HETERO = tuple(j for j, e in enumerate(ELEMENTS) if e not in ("C", "H"))
_HET_MASS = np.array([elements.MASS[ELEMENTS[j]] for j in HETERO])
_HET_VAL2 = np.array([elements.VALENCE[ELEMENTS[j]] - 2 for j in HETERO], np.int64)  # H at RDBE 0: 2 + sum n_e (valence_e - 2)
_HET_HALOGEN = np.array([ELEMENTS[j] in elements.HALOGENS for j in HETERO], np.int64)
_HET_RATIO = [elements.RATIO.get(ELEMENTS[j], elements.OTHER) for j in HETERO]
_PHASE_WIDTH = H / PHASE_BINS
_GAMMA0 = 2.0 / (SIGMA_FRACTION * np.sqrt(2.0 * np.pi))  # gamma at d = 0
_LOG_MISS = float(np.log(1.0 - PI))


class Pairs:
    """A formula's (hetero vector, carbon) pairs sorted by `key` = phase bin * KEY_SCALE + base: `base`, `hmin`,
    `hmax` in that order, `hcap` the largest hmax; `hist[n]` the pairs whose progression has an ion in [n, n + 1)."""

    __slots__ = ("n", "key", "base", "hmin", "hmax", "hcap", "hist")

    def __init__(self, base: np.ndarray, hmin: np.ndarray, hmax: np.ndarray):
        self.n = len(base)
        if self.n == 0:
            self.key = self.base = np.zeros(0)
            self.hmin = self.hmax = np.zeros(0, np.int64)
            self.hcap, self.hist = 0, np.zeros(1, np.int64)
            return
        ph = base - np.floor(base / H) * H
        key = np.floor(ph / _PHASE_WIDTH) * KEY_SCALE + base
        order = np.argsort(key, kind="stable")
        self.key, self.base, self.hmin, self.hmax = key[order], base[order], hmin[order], hmax[order]
        self.hcap = int(hmax.max())
        lo = np.floor(base + hmin * H).astype(np.int64)
        hi = np.floor(base + hmax * H).astype(np.int64) + 1
        d = np.bincount(lo, minlength=int(hi.max()) + 1) - np.bincount(hi, minlength=int(hi.max()) + 1)
        self.hist = np.cumsum(d)


def _hetero(counts):
    """A formula's hetero vectors with the carbon counts each admits: (mass, the H count at RDBE 0 less 2 less 2 c, halogens,
    the least carbon count, the number of carbon counts, the formula's H, the number of pairs), one entry per vector;
    None above MAX_PAIRS or for counts that are not ten non-negative integers."""
    counts = np.asarray(counts, np.int64).ravel()
    if counts.shape != (len(ELEMENTS),) or (counts < 0).any():
        return None
    c_tot, h_tot = int(counts[_C]), int(counts[_H])
    het = [k for k, j in enumerate(HETERO) if counts[j] > 0]
    shape = tuple(int(counts[HETERO[k]]) + 1 for k in het)
    n_a = int(np.prod(shape, dtype=np.float64)) if het else 1
    if n_a > MAX_PAIRS:
        return None
    A = np.indices(shape, dtype=np.int64).reshape(len(het), -1).T if het else np.zeros((1, 0), np.int64)
    m_a = np.zeros(len(A))
    for k, het_k in enumerate(het):  # summed element by element, in HETERO's order: a matrix product's last bit is the linear
        m_a = m_a + A[:, k] * _HET_MASS[het_k]  # algebra library's and its thread count's (pipeline/results/formula_rank/mass_sum_check.json)
    h0_a = A @ _HET_VAL2[het]  # the hetero atoms' part of the H count at RDBE 0
    x_a = A @ _HET_HALOGEN[het]
    # the carbon counts a hetero vector admits: at least the ratio bounds' n_e <= a c + b, at least what keeps the H
    # ceiling min(2 + 2 c + h0_a, H) + 1 at or above 0 (a halogen-rich fragment needs carbons to bind them), at most
    # what keeps the H floor ceil(c / 2 - halogens) - 1 at or below the ceiling H + 1; the zero vector needs a carbon
    c_min = np.maximum(0, -((h0_a + 3) // 2))  # ceil((halogens - N - P - 3) / 2)
    for k, het_k in enumerate(het):
        a, b = _HET_RATIO[het_k]
        c_min = np.maximum(c_min, -((b - A[:, k]) // a))  # ceil((n - b) / a)
    c_min[0] = max(c_min[0], 1)
    c_max = np.minimum(c_tot, 2 * (h_tot + 2 + x_a))
    cnt = np.maximum(0, c_max - c_min + 1)
    total = int(cnt.sum())
    if total > MAX_PAIRS:
        return None
    return m_a, h0_a, x_a, c_min, cnt, h_tot, total


def pairs(counts) -> Pairs | None:
    """The pairs of a formula given as counts over ELEMENTS (C H N O P S F Cl Br I); None above MAX_PAIRS or for
    counts that are not ten non-negative integers."""
    het = _hetero(counts)
    if het is None:
        return None
    m_a, h0_a, x_a, c_min, cnt, h_tot, total = het
    if total == 0:
        return Pairs(np.zeros(0), np.zeros(0, np.int64), np.zeros(0, np.int64))
    ai = np.repeat(np.arange(len(m_a)), cnt)
    c = np.arange(total) - np.repeat(np.cumsum(cnt) - cnt, cnt) + np.repeat(c_min, cnt)
    base = m_a[ai] + 12.0 * c
    hmax = np.minimum(2 + 2 * c + h0_a[ai], h_tot) + 1
    hmin = np.maximum((c + 1) // 2 - x_a[ai] - 1, 0)
    return Pairs(base, hmin, hmax)


def ions(p: Pairs) -> np.ndarray:
    """The sorted neutral-equivalent ion masses the pairs stand for (the committed scorer's space), materialised."""
    counts = p.hmax - p.hmin + 1
    base = np.repeat(p.base + p.hmin * H, counts)
    hs = np.arange(int(counts.sum())) - np.repeat(np.cumsum(counts) - counts, counts)
    return np.sort(base + hs * H)


def match(p: Pairs, t: np.ndarray, tol: np.ndarray, chunk: int = 2_000_000,
          window: float | None = CHANCE_WINDOW) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Per target (neutral-equivalent mass t, tolerance tol): the smallest |deviation| of an ion within tolerance (inf
    without one), the formula's ions in the target's Dalton [floor(t), floor(t) + 1) as the histogram estimates them,
    and, unless `window` is None, the exact count of its ions within ±window·tol (the chance term's density)."""
    t = np.asarray(t, np.float64)
    tol = np.asarray(tol, np.float64)
    nt = len(t)
    best = np.full(nt, np.inf)
    n_win = None if window is None else np.zeros(nt, np.int64)
    if p.n == 0 or nt == 0:
        return best, np.zeros(nt, np.int64), n_win
    w = tol if window is None else window * tol
    if (2.0 * w >= H).any():
        raise ValueError("the chance window must stay within one hydrogen step")
    n_band = p.hist[np.clip(np.floor(t).astype(np.int64), 0, len(p.hist) - 1)]
    pt = t - np.floor(t / H) * H
    b_lo = np.floor((pt - w) / _PHASE_WIDTH).astype(np.int64)
    b_hi = np.floor((pt + w) / _PHASE_WIDTH).astype(np.int64)
    # every (target, bin) the search half-width w spans, the bins taken modulo PHASE_BINS; within a bin the bases from
    # t - hcap m(H) - w to t + w
    nb = b_hi - b_lo + 1
    J = np.repeat(np.arange(nt), nb)
    b = (np.arange(int(nb.sum())) - np.repeat(np.cumsum(nb) - nb, nb) + np.repeat(b_lo, nb)) % PHASE_BINS
    lo = np.searchsorted(p.key, b * KEY_SCALE + t[J] - p.hcap * H - w[J], "left")
    hi = np.searchsorted(p.key, b * KEY_SCALE + t[J] + w[J], "right")
    n = hi - lo
    cum = np.cumsum(n)
    start = 0
    while start < len(n):
        stop = int(np.searchsorted(cum, (cum[start - 1] if start else 0) + chunk, "right"))
        stop = max(stop, start + 1)
        nn = n[start:stop]
        total = int(nn.sum())
        if total:
            JJ = np.repeat(J[start:stop], nn)
            idx = np.arange(total) - np.repeat(np.cumsum(nn) - nn, nn) + np.repeat(lo[start:stop], nn)
            r = t[JJ] - p.base[idx]
            hs = np.rint(r / H)
            dev = np.abs(r - hs * H)
            ok = (hs >= p.hmin[idx]) & (hs <= p.hmax[idx]) & (dev <= w[JJ])
            if ok.any():
                if n_win is not None:
                    n_win += np.bincount(JJ[ok], minlength=nt)
                hit = ok & (dev <= tol[JJ])
                if hit.any():
                    np.minimum.at(best, JJ[hit], dev[hit])
        start = stop
    return best, n_band, n_win


def peak_terms(p: Pairs, tg: SP.Targets, window: float | None = CHANCE_WINDOW) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per peak of a molecule's Targets, over its carriers: whether an ion of the pairs lies within tolerance, the chance
    term q (the formula's ions within `window` tolerances of the peak, as a Poisson probability of one within the hit
    window; `window=None`, the default, is the Dalton density) and the relative deviation |d| / tol of the closest ion (0
    without one)."""
    return _terms(*match(p, tg.t, tg.tol, window=window), tg, window)


def _terms(best: np.ndarray, n_band: np.ndarray, n_win: np.ndarray | None, tg: SP.Targets, window: float | None):
    """peak_terms from a match's three arrays (per target: the closest ion's deviation, the Dalton's ion count, the
    window's ion count)."""
    npk = len(tg.w)
    dev = np.full(npk, np.inf)
    np.minimum.at(dev, tg.peak, best)
    if window is None:  # the default: the Dalton histogram's density, counting at least the matched ion (it may lie in the next Dalton)
        n_band = np.where(np.isfinite(best), np.maximum(n_band, 1), n_band)
        cover = 2.0 * n_band * tg.tol
    else:  # the density over ±window·tol times the hit window 2 tol
        cover = n_win / window
    lam = np.zeros(npk)
    np.add.at(lam, tg.peak, cover)  # the hit window's expected ion count, summed over the peak's carriers
    tol_p = np.zeros(npk)
    tol_p[tg.peak] = tg.tol
    hit = np.isfinite(dev)
    q = np.maximum(1.0 - np.exp(-lam), 1e-9)
    rel = np.where(hit, dev / np.maximum(tol_p, 1e-12), 0.0)
    return hit, q, rel


def molecule_scores(p: Pairs, tg: SP.Targets, pi: float = PI, window: float | None = CHANCE_WINDOW,
                    prior: float = PRIOR) -> np.ndarray:
    """(6,) SCORES of one formula's pairs against a molecule's Targets (pipeline.formula_rank.spectra): explained, llr_hits, llr and
    deviation each the mean over its usable spectra, llr_hits and llr less `prior` x log_ions, then log_ions and
    log_pairs; NaN without a spectrum. `pi` is the model's probability that the true formula explains a peak: the
    module's PI unless given (pipeline/results/formula_rank/scripts/pi_estimate.py estimates it from labelled spectra);
    `window` the chance term's (peak_terms); `prior` the density prior's strength (the module's PRIOR unless given)."""
    if tg.n_spectra == 0:
        return np.full(len(SCORES), np.nan)
    log_ions = np.log(max(int((p.hmax - p.hmin + 1).sum()), 1))
    log_pairs = np.log(max(p.n, 1))
    return _scores(*peak_terms(p, tg, window), log_ions, log_pairs, tg, pi, prior)


def _scores(hit: np.ndarray, q: np.ndarray, rel: np.ndarray, log_ions: float, log_pairs: float, tg: SP.Targets, pi: float, prior: float) -> np.ndarray:
    """molecule_scores from a formula's peak terms and its two logs."""
    gamma = _GAMMA0 * np.exp(-0.5 * (rel / SIGMA_FRACTION) ** 2)
    log_miss = np.log(1.0 - pi)
    llr_hits = np.where(hit, np.log(pi / q + 1.0 - pi), log_miss)
    llr = np.where(hit, np.log(pi * gamma / q + 1.0 - pi), log_miss)
    explained = np.bincount(tg.peak_spectrum, weights=tg.w * hit, minlength=tg.n_spectra)
    a = np.bincount(tg.peak_spectrum, weights=tg.w * llr_hits, minlength=tg.n_spectra)
    b = np.bincount(tg.peak_spectrum, weights=tg.w * llr, minlength=tg.n_spectra)
    wh = float((tg.w * hit).sum())
    deviation = float((tg.w * hit * rel).sum() / wh) if wh > 0 else np.nan
    return np.array([explained.mean(), a.mean() - prior * log_ions, b.mean() - prior * log_ions, deviation, log_ions, log_pairs])


def reference_scores(counts, spectra, pi: float = PI, window: float | None = CHANCE_WINDOW, prior: float = PRIOR) -> np.ndarray:
    """formula_scores as the module defines them, one formula at a time through pairs, match and molecule_scores: the
    reference the compiled pass is checked against (pipeline/tests/test_formula_rank.py), and what formula_scores
    runs without numba."""
    tg = spectra if isinstance(spectra, SP.Targets) else SP.Targets(spectra)
    counts = np.asarray(counts, np.int64)
    if counts.ndim == 1:
        counts = counts[None, :]
    out = np.full((len(counts), len(SCORES)), np.nan)
    if tg.n_spectra == 0:
        return out
    for i in range(len(counts)):
        p = pairs(counts[i])
        if p is not None:
            out[i] = molecule_scores(p, tg, pi, window, prior)
    return out


# ------------------------------------------------------------------------------------------------- the compiled pass
#
# pairs() materialises a formula's pairs and sorts them, and that is the scorer's cost above 700 Da (a formula there has
# 10,000 to 2 million pairs, and a molecule's table has up to millions of formulas). The pass below visits the same
# pairs in the same order without storing them: per pair it adds to the Dalton histogram and looks up, among the
# molecule's targets sorted by phase once, the few whose phase lies within the search half-width of the pair's, and
# applies match()'s own test to those. Every float that reaches a score is computed by the expression pairs() and
# match() use, in their order, so the three arrays it returns are match()'s, bit for bit; the phases only select which
# targets are tested, with a slack far above their rounding.

_PHASE_SLACK = 1e-6  # added to the half-width when targets are looked up by phase: the lookup only has to be a superset
_PHASE_STEP = 12.0 - np.floor(12.0 / H) * H  # the phase moves by this (mod H) per carbon
_RATIO_A = np.array([r[0] for r in _HET_RATIO], np.int64)
_RATIO_B = np.array([r[1] for r in _HET_RATIO], np.int64)
_TOO_MANY, _OUTSIDE = -2, -1


def _scan_py(dims, mass, val2, halogen, ratio_a, ratio_b, c_tot, h_tot, max_pairs, t, tol, w, counting, ext, ext_target, start, bin_width,
             w_max, best, n_band, n_win, diff, info):
    """One formula's pairs against a molecule's targets: fills `best` (the smallest deviation of an ion within tolerance,
    inf without one), `n_band` (the pairs with an ion in each target's Dalton) and, when `counting`, `n_win` (the ions
    within each target's search half-width w); info[0] is the number of pairs. Returns the size of the ion space (the
    sum of the hydrogen ranges), _TOO_MANY above `max_pairs`, _OUTSIDE for a pair outside the histogram (pairs() would
    raise). `dims` are the formula's hetero counts plus one, visited in the order of np.indices(dims), the last element
    fastest, and `mass`, `val2`, `halogen`, `ratio_a`, `ratio_b` those elements' constants; `ext` are
    the targets' phases, each also a hydrogen step below and above, sorted, `ext_target` the target of each, `start`
    the first of them at or above each bin of width `bin_width` from -H; `diff` is a zeroed work array longer than the
    formula's largest ion's Dalton + 2."""
    n_t = len(t)
    n_ext = len(ext)
    n_bins = len(start)
    size = len(diff)
    k_het = len(dims)
    vector = np.zeros(k_het, np.int64)
    n_a = 1
    for k in range(k_het):
        n_a *= dims[k]
    inv_h = 1.0 / H
    inv_bin = 1.0 / bin_width
    t_min, t_max = np.inf, -np.inf  # no pair wholly above or below every target is looked up
    for s in range(n_t):
        t_min = min(t_min, t[s])
        t_max = max(t_max, t[s])
    t_min -= w_max + _PHASE_SLACK
    t_max += w_max + _PHASE_SLACK
    ions = 0
    pairs = 0
    hi_max = -1
    for i in range(n_a):
        if i:
            for k in range(k_het - 1, -1, -1):
                vector[k] += 1
                if vector[k] < dims[k]:
                    break
                vector[k] = 0
        h0 = 0
        x = 0
        c_min = 0
        m = 0.0
        for k in range(k_het):
            n = vector[k]
            m = m + n * mass[k]  # _hetero's sum, in its order
            h0 += n * val2[k]
            x += n * halogen[k]
            need = -((ratio_b[k] - n) // ratio_a[k])  # ceil((n - b) / a)
            if need > c_min:
                c_min = need
        need = -((h0 + 3) // 2)
        if need > c_min:
            c_min = need
        if i == 0 and c_min < 1:
            c_min = 1
        c_max = min(c_tot, 2 * (h_tot + 2 + x))
        if c_max < c_min:
            continue
        pairs += c_max - c_min + 1
        if pairs > max_pairs:
            return _TOO_MANY
        base = m + 12.0 * c_min
        ph = base - np.floor(base / H) * H - _PHASE_STEP
        for c in range(c_min, c_max + 1):
            base = m + 12.0 * c
            hmax = min(2 + 2 * c + h0, h_tot) + 1
            hmin = max((c + 1) // 2 - x - 1, 0)
            ions += hmax - hmin + 1
            lo = int(np.floor(base + hmin * H))
            hi = int(np.floor(base + hmax * H)) + 1
            if lo < 0 or hi < 0 or lo >= size or hi >= size:
                return _OUTSIDE
            diff[lo] += 1
            diff[hi] -= 1
            if hi > hi_max:
                hi_max = hi
            ph += _PHASE_STEP
            if ph >= H:
                ph -= H
            top = base + hmax * H  # the pair's ions run from base + hmin H to here
            if n_t == 0 or base + hmin * H > t_max or top < t_min:
                continue
            a = ph - w_max - _PHASE_SLACK
            b = ph + w_max + _PHASE_SLACK
            q = int((a + H) * inv_bin)
            if q < 0:
                q = 0
            elif q >= n_bins:
                q = n_bins - 1
            j = start[q]
            while j < n_ext and ext[j] < a:
                j += 1
            while j < n_ext and ext[j] <= b:
                s = ext_target[j]
                r = t[s] - base
                # this target's own half-width and the pair's mass range, before any rounding
                if abs(ext[j] - ph) <= w[s] + _PHASE_SLACK and r >= -w_max - _PHASE_SLACK and t[s] <= top + w_max + _PHASE_SLACK:
                    # match() takes rint(r / H); r times the reciprocal rounds to the same integer wherever the ion is
                    # within w of the target (r / H is then within 0.06 of it), and elsewhere nothing is recorded
                    hs = np.rint(r * inv_h)
                    dev = abs(r - hs * H)
                    if hs >= hmin and hs <= hmax and dev <= w[s]:
                        if counting:
                            n_win[s] += 1
                        if dev <= tol[s] and dev < best[s]:
                            best[s] = dev
                j += 1
    info[0] = pairs
    # the Dalton histogram, as Pairs builds it: the pairs whose progression has an ion in [n, n + 1), read at each target
    if hi_max >= 0:
        acc = 0
        for n in range(hi_max + 1):
            acc += diff[n]
            diff[n] = acc
        for s in range(n_t):
            n = int(np.floor(t[s]))
            n = 0 if n < 0 else (hi_max if n > hi_max else n)
            n_band[s] = diff[n]
    return ions


_scan = njit(cache=True)(_scan_py) if COMPILED else _scan_py


class Scan:
    """A molecule's targets prepared for the compiled pass (their phases sorted once), and the pass per formula."""

    def __init__(self, tg: SP.Targets, window: float | None = CHANCE_WINDOW):
        self.tg, self.window = tg, window
        self.t = np.ascontiguousarray(tg.t, np.float64)
        self.tol = np.ascontiguousarray(tg.tol, np.float64)
        self.w = self.tol if window is None else window * self.tol
        nt = len(self.t)
        ph = self.t - np.floor(self.t / H) * H
        ext = np.concatenate([ph - H, ph, ph + H])  # a window shorter than H holds each target once, wrapped or not
        order = np.argsort(ext, kind="stable")
        self.ext = np.ascontiguousarray(ext[order])
        self.ext_target = np.ascontiguousarray(np.tile(np.arange(nt, dtype=np.int64), 3)[order])
        n_bins = max(64, 12 * nt)
        self.bin_width = 3.0 * H / n_bins
        self.start = np.searchsorted(self.ext, -H + self.bin_width * np.arange(n_bins), "left").astype(np.int64)
        self.w_max = float(self.w.max()) if nt else 0.0
        self.too_wide = bool((2.0 * self.w >= H).any())
        self._info = np.zeros(1, np.int64)

    def match(self, counts):
        """(match()'s three arrays, the size of the ion space, the number of pairs) of a formula given as counts over
        ELEMENTS; None above MAX_PAIRS or for counts that are not ten non-negative integers, as pairs()."""
        counts = np.asarray(counts, np.int64).ravel()
        if counts.shape != (len(ELEMENTS),) or (counts < 0).any():
            return None
        c_tot, h_tot = int(counts[_C]), int(counts[_H])
        het = [k for k, j in enumerate(HETERO) if counts[j] > 0]
        shape = tuple(int(counts[HETERO[k]]) + 1 for k in het)
        n_a = int(np.prod(shape, dtype=np.float64)) if het else 1
        if n_a > MAX_PAIRS:
            return None
        nt = len(self.t)
        best = np.full(nt, np.inf)
        n_band = np.zeros(nt, np.int64)
        n_win = None if self.window is None else np.zeros(nt, np.int64)
        heaviest = float(sum((n - 1) * m for n, m in zip(shape, _HET_MASS[het])))  # the whole hetero vector
        diff = np.zeros(int(heaviest + 12.0 * c_tot + (h_tot + 2) * H) + 8, np.int64)  # above every ion's Dalton
        ions = _scan(np.array(shape, np.int64), _HET_MASS[het], _HET_VAL2[het], _HET_HALOGEN[het], _RATIO_A[het], _RATIO_B[het], c_tot, h_tot, MAX_PAIRS, self.t, self.tol, self.w,
                     n_win is not None, self.ext, self.ext_target, self.start, self.bin_width, self.w_max, best, n_band,
                     n_win if n_win is not None else n_band, diff, self._info)
        if ions == _TOO_MANY:
            return None
        if ions == _OUTSIDE:
            raise ValueError("a pair's ions lie outside the Dalton histogram")
        pairs = int(self._info[0])
        if pairs and nt and self.too_wide:
            raise ValueError("the chance window must stay within one hydrogen step")
        return best, n_band, n_win, int(ions), pairs

    def scores(self, counts, pi: float = PI, prior: float = PRIOR) -> np.ndarray:
        """molecule_scores of a formula given as counts over ELEMENTS; NaN where pairs() gives None."""
        m = self.match(counts)
        if m is None:
            return np.full(len(SCORES), np.nan)
        best, n_band, n_win, ions, pairs = m
        return _scores(*_terms(best, n_band, n_win, self.tg, self.window), np.log(max(ions, 1)), np.log(max(pairs, 1)), self.tg, pi, prior)


def formula_scores(counts, spectra, pi: float = PI, window: float | None = CHANCE_WINDOW, prior: float = PRIOR) -> np.ndarray:
    """(n, 6): SCORES of each formula (rows of counts over ELEMENTS) against a molecule's usable spectra
    (pipeline.formula_rank.spectra.spectra_of_specs, or their Targets), under `pi`, the chance `window` and the density `prior`
    (molecule_scores); NaN without a spectrum or above MAX_PAIRS. Computed by the compiled pass, whose scores are
    reference_scores' exactly; without numba it is reference_scores."""
    if not COMPILED:
        return reference_scores(counts, spectra, pi, window, prior)
    tg = spectra if isinstance(spectra, SP.Targets) else SP.Targets(spectra)
    counts = np.asarray(counts, np.int64)
    if counts.ndim == 1:
        counts = counts[None, :]
    out = np.full((len(counts), len(SCORES)), np.nan)
    if tg.n_spectra == 0:
        return out
    scan = Scan(tg, window)
    for i in range(len(counts)):
        out[i] = scan.scores(counts[i], pi, prior)
    return out
