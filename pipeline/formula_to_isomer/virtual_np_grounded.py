"""Grounded 1-step biosynthetic virtual natural product generator (Track 2, Workstream 2A).

Unlike the archived ungrounded generator (`exp-virtual-nps`), which expanded popularity-sorted
parents with no measured spectral evidence, this module grounds every virtual candidate in
measured reference-library MS2 spectra (`build/isomer_rank/reference/`):

  1. For each query molecule's top candidate formula(s) F_query, find known reference-library
     molecules (`in_library` in `index.arrow`) whose neutral formula F_parent = F_query - ΔF
     differs by an exact 1-step biosynthetic ΔFormula.
  2. Strictly honor the `noref` / `twins` hide lists (`mol_idx * ref.n + ref_spec_idx`) so zero
     hidden/answer reference spectra can ever leak as parents.
  3. Score each (query spectrum, parent reference spectrum) pair by fast numba modified
     (mass-shifted) cosine and modified spectral entropy similarity, matching peaks both
     directly (|mz_q - mz_p| <= tol) and shifted (|mz_q - mz_p - delta_mz| <= tol), with
     precursor-peak stripping and minimum matched-peak shrinkage.
  4. Take only the top-K spectral-neighbour parents above a modified-cosine threshold and apply
     ONLY the curated biosynthetic SMIRKS reactions whose exact ΔFormula matches
     F_query - F_parent.
  5. Verify RDKit sanitization, single-component neutrality, exact formula conservation,
     GLACIER/FLARE simulability, and exact `structures.competition_key()` deduplication against
     known index keys (supporting leak-free Condition B by exempting `deleted_keys` from the
     index-exclusion set).

Zero imports from `pipeline.results.*` — safe for offline Kaggle `code.zip`.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
import os
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pipeline.formula import rules
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR, COMPILED, LN4, SLACK, TOL_DA, njit, prange
from pipeline.isomer_rank.library_match import COMPATIBLE_ADDUCTS
from pipeline.isomer_rank.reference import Reference

VERSION = "2.0"

# GLACIER / FLARE graph simulability constraints (mirrored locally so formula_to_isomer never imports torch)
MIN_HEAVY_ATOMS = 3
MAX_HEAVY_ATOMS = 100
MAX_DEGREE = 8
_Z_TO_IDX = {6: 0, 1: 1, 7: 2, 8: 3, 15: 4, 16: 5, 9: 6, 17: 7, 35: 8, 53: 9}

DEFAULT_TOP_FORMULAS = 2
DEFAULT_MAX_PARENTS_PER_MOL = 12
DEFAULT_MIN_PARENT_MODCOS = 0.25
DEFAULT_MIN_MATCHED_PEAKS = 2
DEFAULT_MAX_PRODUCTS_PER_PARENT = 16
DEFAULT_MAX_VIRTUAL_PER_MOL = 48


def _delta(**elems: int) -> tuple[int, ...]:
    """10-element delta tuple in rules.ELEMENTS order (C, H, N, O, P, S, F, Cl, Br, I)."""
    vec = [0] * len(rules.ELEMENTS)
    for el, cnt in elems.items():
        vec[rules.INDEX[el]] = int(cnt)
    return tuple(vec)


@dataclass(frozen=True)
class Reaction:
    """One curated 1-step biosynthetic transformation."""
    name: str
    smirks: str
    delta: tuple[int, ...]
    category: str
    priority: int = 1
    max_products_per_parent: int = DEFAULT_MAX_PRODUCTS_PER_PARENT


# Curated 1-step natural-product biosynthetic SMIRKS catalog.
# Starts from the 59 reactions of `exp-virtual-nps` and adds forward biosynthetic counterparts
# (+C6H8O6 glucuronidation, +C5H8 prenylation, +C3H2O3 malonylation, +CO2 carboxylation,
# +CO formylation, +C2H4 O-ethylation) that are safe under spectral parent grounding.
CURATED_REACTIONS: tuple[Reaction, ...] = (
    # --- Methylation / Demethylation (+CH2 / -CH2) ---
    Reaction("o_methylation", "[O;H1;!$(O-[*]=O):1]>>[O:1]C", _delta(C=1, H=2), "methylation", 1, 16),
    Reaction("ester_methylation", "[C:1](=[O:2])[O;H1:3]>>[C:1](=[O:2])[O:3]C", _delta(C=1, H=2), "methylation", 1, 8),
    Reaction("n_methylation", "[N;H1,H2;!$(N=*):1]>>[N:1]C", _delta(C=1, H=2), "methylation", 1, 12),
    Reaction("c_methylation_arom", "[c;H1:1]>>[c:1]C", _delta(C=1, H=2), "methylation", 2, 10),
    Reaction("o_demethylation", "[#6:1][O;X2:2][CH3]>>[#6:1][O;H1:2]", _delta(C=-1, H=-2), "demethylation", 1, 12),
    Reaction("n_demethylation_aliph", "[N;X3:1][CH3]>>[N:1]", _delta(C=-1, H=-2), "demethylation", 1, 8),
    Reaction("n_demethylation_arom", "[n;X3:1][CH3]>>[nH:1]", _delta(C=-1, H=-2), "demethylation", 1, 8),
    Reaction("c_demethylation_arom", "[c:1][CH3]>>[c:1]", _delta(C=-1, H=-2), "demethylation", 1, 10),
    Reaction("c_demethylation_aliph", "[C;X4,X3;!$(C=O):1][CH3]>>[C:1]", _delta(C=-1, H=-2), "demethylation", 2, 12),
    # --- Hydroxylation / Epoxidation / Deoxygenation (+O / -O) ---
    Reaction("hydroxylation_arom", "[c;H1:1]>>[c:1]O", _delta(O=1), "hydroxylation", 2, 12),
    Reaction("hydroxylation_aliph", "[C;X4;H1,H2,H3;!$(C-[O,N,S]):1]>>[C:1]O", _delta(O=1), "hydroxylation", 3, 12),
    Reaction("epoxidation", "[C;!a:1]=[C;!a:2]>>[C:1]1[O][C:2]1", _delta(O=1), "hydroxylation", 2, 8),
    Reaction("aldehyde_to_acid", "[C;H1:1]=[O:2]>>[C:1](=[O:2])O", _delta(O=1), "hydroxylation", 1, 6),
    Reaction("dehydroxylation_arom", "[c:1][O;H1]>>[c:1]", _delta(O=-1), "deoxygenation", 1, 12),
    Reaction("dehydroxylation_aliph", "[C;!$(C=O):1][O;H1]>>[C:1]", _delta(O=-1), "deoxygenation", 1, 14),
    Reaction("de_epoxidation", "[C:1]1[O;X2][C:2]1>>[C:1]=[C:2]", _delta(O=-1), "deoxygenation", 1, 8),
    Reaction("n_deoxygenation", "[#7+:1][O-]>>[#7;+0:1]", _delta(O=-1), "deoxygenation", 1, 6),
    # --- Redox (+H2 / -H2 / +H2-O / -H2+O) ---
    Reaction("hydrogenation_cc", "[C;!a:1]=[C;!a:2]>>[C:1]-[C:2]", _delta(H=2), "redox", 1, 12),
    Reaction("hydrogenation_co", "[C;!$(C-[O,N,S]):1]=[O:2]>>[C:1]-[O;H1:2]", _delta(H=2), "redox", 1, 10),
    Reaction("dehydrogenation_co", "[C;X4;H1,H2;!$(C-[O;H1]-[*]):1]-[O;H1:2]>>[C:1]=[O:2]", _delta(H=-2), "redox", 2, 10),
    Reaction("dehydrogenation_cc", "[C;X4;H1,H2,H3:1]-[C;X4;H1,H2,H3:2]>>[C:1]=[C:2]", _delta(H=-2), "redox", 3, 12),
    Reaction("carbonyl_to_methylene", "[C;!$(C-[O,N,S]):1]=O>>[C:1]", _delta(H=2, O=-1), "redox", 1, 8),
    Reaction("acid_to_alcohol", "[C:1](=O)[O;H1:2]>>[C;H2:1][O;H1:2]", _delta(H=2, O=-1), "redox", 1, 8),
    Reaction("alcohol_to_acid", "[C;X4;H2:1][O;H1:2]>>[C:1](=O)[O;H1:2]", _delta(H=-2, O=1), "redox", 1, 8),
    # --- Hydration / Dehydration (+H2O / -H2O) ---
    Reaction("dehydration", "[C;X4;H1,H2,H3:1]-[C;X4;!$(C=O):2][O;H1]>>[C:1]=[C:2]", _delta(H=-2, O=-1), "hydration", 2, 12),
    Reaction("hydration_cc", "[C;!a:1]=[C;!a:2]>>[C:1]([O;H1])-[C:2]", _delta(H=2, O=1), "hydration", 2, 12),
    Reaction("lactone_hydrolysis", "([C;R:1](=[O:2])[O;R:3][#6;R:4])>>([C:1](=[O:2])O.[O;H1:3][#6:4])", _delta(H=2, O=1), "hydration", 1, 6),
    Reaction("coumarin_hydrolysis", "([c;R1:5]:[c;R1:6]:[c;R1:1](=[O:2])[o;R1:3][c;R:4])>>([C:5]=[C:6][C:1](=[O:2])O.[O;H1:3][c:4])", _delta(H=2, O=1), "hydration", 1, 6),
    # --- Methoxylation / Demethoxylation (+CH2O / -CH2O) ---
    Reaction("methoxylation_arom", "[c;H1:1]>>[c:1]OC", _delta(C=1, H=2, O=1), "methoxylation", 2, 10),
    Reaction("demethoxylation_arom", "[c:1]O[CH3]>>[c:1]", _delta(C=-1, H=-2, O=-1), "methoxylation", 1, 10),
    Reaction("demethoxylation_aliph", "[C;!$(C=O):1]O[CH3]>>[C:1]", _delta(C=-1, H=-2, O=-1), "methoxylation", 1, 8),
    Reaction("dehydroxymethylation", "[#6:1][CH2][O;H1]>>[#6:1]", _delta(C=-1, H=-2, O=-1), "methoxylation", 1, 8),
    # --- Acetylation / Acylation (forward + surgical reverse cleavages) ---
    Reaction("o_acetylation", "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)C", _delta(C=2, H=2, O=1), "acylation", 2, 12),
    Reaction("n_acetylation", "[N;H1,H2;!$(N=*);!$(N-C=O):1]>>[N:1]C(=O)C", _delta(C=2, H=2, O=1), "acylation", 1, 8),
    Reaction("o_deacetylation", "[#6:1][O;X2:2]C(=O)[CH3]>>[#6:1][O;H1:2]", _delta(C=-2, H=-2, O=-1), "acylation", 1, 8),
    Reaction("n_deacetylation", "[#7:1]C(=O)[CH3]>>[#7:1]", _delta(C=-2, H=-2, O=-1), "acylation", 1, 6),
    Reaction("o_malonylation", "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)CC(=O)O", _delta(C=3, H=2, O=3), "acylation", 2, 8),
    Reaction("o_demalonylation", "[#6:1][O;X2:2]C(=O)[CH2]C(=O)[O;H1]>>[#6:1][O;H1:2]", _delta(C=-3, H=-2, O=-3), "acylation", 1, 6),
    Reaction("o_decoumaroylation", "[#6:1][O;X2:2]C(=O)[CH1]=[CH1]c1ccc([O;H1])cc1>>[#6:1][O;H1:2]", _delta(C=-9, H=-6, O=-2), "acylation", 1, 6),
    Reaction("o_decaffeoylation", "[#6:1][O;X2:2]C(=O)[CH1]=[CH1]c1ccc([O;H1])c([O;H1])c1>>[#6:1][O;H1:2]", _delta(C=-9, H=-6, O=-3), "acylation", 1, 6),
    Reaction("o_deferuloylation", "[#6:1][O;X2:2]C(=O)[CH1]=[CH1]c1ccc([O;H1])c(O[CH3])c1>>[#6:1][O;H1:2]", _delta(C=-10, H=-8, O=-3), "acylation", 1, 6),
    Reaction("o_degalloylation", "[#6:1][O;X2:2]C(=O)c1cc([O;H1])c([O;H1])c([O;H1])c1>>[#6:1][O;H1:2]", _delta(C=-7, H=-4, O=-4), "acylation", 1, 6),
    Reaction("o_debenzoylation", "[#6:1][O;X2:2]C(=O)c1ccccc1>>[#6:1][O;H1:2]", _delta(C=-7, H=-4, O=-1), "acylation", 1, 6),
    # --- Glycosylation / Deglycosylation ---
    Reaction("o_hexosylation", "[O;H1:1]>>[O:1]C1OC(CO)C(O)C(O)C1O", _delta(C=6, H=10, O=5), "glycosylation", 2, 10),
    Reaction("o_deoxyhexosylation", "[O;H1:1]>>[O:1]C1OC(C)C(O)C(O)C1O", _delta(C=6, H=10, O=4), "glycosylation", 2, 10),
    Reaction("o_pentosylation", "[O;H1:1]>>[O:1]C1OCC(O)C(O)C1O", _delta(C=5, H=8, O=4), "glycosylation", 2, 10),
    Reaction("o_glucuronidation", "[O;H1:1]>>[O:1]C1OC(C(=O)O)C(O)C(O)C1O", _delta(C=6, H=8, O=6), "glycosylation", 2, 10),
    Reaction("o_deglycosylation_hex", "[#6:1][O;X2:2][C;R1]1[O;R1][C;R1]([CH2][O;H1])[C;R1]([O;H1])[C;R1]([O;H1])[C;R1]1([O;H1])>>[#6:1][O;H1:2]", _delta(C=-6, H=-10, O=-5), "deglycosylation", 1, 8),
    Reaction("c_deglycosylation_hex", "[c:1][C;R1]1[O;R1][C;R1]([CH2][O;H1])[C;R1]([O;H1])[C;R1]([O;H1])[C;R1]1([O;H1])>>[c:1]", _delta(C=-6, H=-10, O=-5), "deglycosylation", 1, 6),
    Reaction("o_dedeoxyhexosylation", "[#6:1][O;X2:2][C;R1]1[O;R1][C;R1]([CH3])[C;R1]([O;H1])[C;R1]([O;H1])[C;R1]1([O;H1])>>[#6:1][O;H1:2]", _delta(C=-6, H=-10, O=-4), "deglycosylation", 1, 8),
    Reaction("o_depentosylation_pyr", "[#6:1][O;X2:2][C;R1]1[O;R1][CH2;R1][C;R1]([O;H1])[C;R1]([O;H1])[C;R1]1([O;H1])>>[#6:1][O;H1:2]", _delta(C=-5, H=-8, O=-4), "deglycosylation", 1, 8),
    Reaction("o_depentosylation_fur", "[#6:1][O;X2:2][C;R1]1[O;R1][C;R1]([CH2][O;H1])[C;R1]([O;H1])[C;R1]1([O;H1])>>[#6:1][O;H1:2]", _delta(C=-5, H=-8, O=-4), "deglycosylation", 1, 6),
    Reaction("o_deglucuronidation", "[#6:1][O;X2:2][C;R1]1[O;R1][C;R1](C(=O)[O;H1])[C;R1]([O;H1])[C;R1]([O;H1])[C;R1]1([O;H1])>>[#6:1][O;H1:2]", _delta(C=-6, H=-8, O=-6), "deglycosylation", 1, 6),
    # --- Sulfation / Prenylation / Carboxylation / Chain / Halogenation ---
    Reaction("o_sulfation", "[O;H1;!$(O-C=O):1]>>[O:1]S(=O)(=O)O", _delta(O=3, S=1), "conjugation", 1, 8),
    Reaction("o_desulfation", "[#6:1][O;X2:2]S(=O)(=O)[O;H1]>>[#6:1][O;H1:2]", _delta(O=-3, S=-1), "conjugation", 1, 6),
    Reaction("c_prenylation_arom", "[c;H1:1]>>[c:1]CC=C(C)C", _delta(C=5, H=8), "prenylation", 2, 8),
    Reaction("o_prenylation", "[O;H1;!$(O-C=O):1]>>[O:1]CC=C(C)C", _delta(C=5, H=8), "prenylation", 2, 8),
    Reaction("deprenylation", "[c,O:1][CH2][CH1]=[C]([CH3])[CH3]>>[c,O:1]", _delta(C=-5, H=-8), "prenylation", 1, 8),
    Reaction("carboxylation_arom", "[c;H1:1]>>[c:1]C(=O)O", _delta(C=1, O=2), "carboxylation", 2, 6),
    Reaction("decarboxylation", "[#6:1]C(=O)[O;H1]>>[#6:1]", _delta(C=-1, O=-2), "carboxylation", 1, 6),
    Reaction("formylation_arom", "[c;H1:1]>>[c:1]C=O", _delta(C=1, O=1), "carboxylation", 2, 6),
    Reaction("deformylation", "[#6,#7,#8:1][CH1]=O>>[#6,#7,#8:1]", _delta(C=-1, O=-1), "carboxylation", 1, 6),
    Reaction("o_ethylation", "[O;H1;!$(O-C=O):1]>>[O:1]CC", _delta(C=2, H=4), "chain", 2, 8),
    Reaction("o_deethylation", "[#6:1][O;X2:2][CH2][CH3]>>[#6:1][O;H1:2]", _delta(C=-2, H=-4), "chain", 1, 6),
    Reaction("chain_shorten_c2", "[#6;!R:1][CH2;!R][CH2;!R][CH3:2]>>[#6:1][CH3:2]", _delta(C=-2, H=-4), "chain", 1, 6),
    Reaction("chlorination_arom", "[c;H1:1]>>[c:1]Cl", _delta(H=-1, Cl=1), "halogenation", 2, 8),
    Reaction("dechlorination_arom", "[c:1]Cl>>[c:1]", _delta(H=1, Cl=-1), "halogenation", 1, 6),
)

REACTIONS_BY_NAME: dict[str, Reaction] = {r.name: r for r in CURATED_REACTIONS}
REACTIONS_BY_DELTA: dict[tuple[int, ...], tuple[Reaction, ...]] = {}
for _r in CURATED_REACTIONS:
    REACTIONS_BY_DELTA.setdefault(_r.delta, ())
    REACTIONS_BY_DELTA[_r.delta] = (*REACTIONS_BY_DELTA[_r.delta], _r)

UNIQUE_DELTAS: tuple[tuple[int, ...], ...] = tuple(REACTIONS_BY_DELTA.keys())
DELTA_MASSES: dict[tuple[int, ...], float] = {
    d: float(np.asarray(d, dtype=np.float64) @ rules.MASSES) for d in UNIQUE_DELTAS
}

_COMPILED_RXNS: dict[str, object] = {}
_UNCHARGER = None


# ---------------------------------------------------------------------------
# Fast Numba Modified (Mass-Shifted) Cosine & Modified Entropy Similarity
# ---------------------------------------------------------------------------

@njit(cache=True)
def _prefix_below_prec(mz, prec, below_precursor):
    n = mz.shape[0]
    if n == 0 or not np.isfinite(below_precursor) or below_precursor <= 0.0 or not np.isfinite(prec) or prec <= 0.0:
        return n
    cut = prec - below_precursor
    lo = 0
    hi = n
    while lo < hi:
        mid = (lo + hi) >> 1
        if mz[mid] <= cut:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def _modified_cosine_one(am, ai, ap, bm, bi, bp, delta_mz, tol, below_precursor):
    """Greedy 1-to-1 modified (mass-shifted) cosine between sorted spectra A (query) and B (parent).

    Matches peak pairs (i, j) when either:
      - direct:  |am[i] - bm[j]| <= tol
      - shifted: |am[i] - (bm[j] + delta_mz)| <= tol
    taking the strongest sqrt(ai[i]) * sqrt(bi[j]) pairs first (stable mergesort), using each
    peak at most once. Returns (cosine_score, n_matched_peaks).
    """
    na = _prefix_below_prec(am, ap, below_precursor)
    nb = _prefix_below_prec(bm, bp, below_precursor)
    if na == 0 or nb == 0:
        return 0.0, 0
    am = am[:na]
    ai = ai[:na]
    bm = bm[:nb]
    bi = bi[:nb]
    use_shift = abs(delta_mz) > 1e-6

    # Pass 1: count candidate edges (direct + shifted)
    n = 0
    j0 = 0
    for i in range(na):
        while j0 < nb and bm[j0] < am[i] - tol - SLACK:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= am[i] + tol + SLACK:
            if abs(am[i] - bm[j]) <= tol:
                n += 1
            j += 1
    if use_shift:
        j0 = 0
        for i in range(na):
            target = am[i] - delta_mz
            while j0 < nb and bm[j0] < target - tol - SLACK:
                j0 += 1
            j = j0
            while j < nb and bm[j] <= target + tol + SLACK:
                if abs(target - bm[j]) <= tol:
                    # Avoid double-counting an edge already matched directly
                    if abs(am[i] - bm[j]) > tol:
                        n += 1
                j += 1
    if n == 0:
        return 0.0, 0

    sa = np.empty(na, np.float64)
    norm_a = 0.0
    for i in range(na):
        v = ai[i]
        if np.isfinite(v) and v > 0.0:
            sa[i] = np.sqrt(v)
            norm_a += v
        else:
            sa[i] = 0.0
    sb = np.empty(nb, np.float64)
    norm_b = 0.0
    for j in range(nb):
        v = bi[j]
        if np.isfinite(v) and v > 0.0:
            sb[j] = np.sqrt(v)
            norm_b += v
        else:
            sb[j] = 0.0
    denom = np.sqrt(norm_a) * np.sqrt(norm_b)
    if not np.isfinite(denom) or denom <= 0.0:
        return 0.0, 0

    # Pass 2: collect edges
    pi = np.empty(n, np.int64)
    pj = np.empty(n, np.int64)
    w = np.empty(n, np.float64)
    k = 0
    j0 = 0
    for i in range(na):
        while j0 < nb and bm[j0] < am[i] - tol - SLACK:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= am[i] + tol + SLACK:
            if abs(am[i] - bm[j]) <= tol:
                pi[k] = i
                pj[k] = j
                w[k] = sa[i] * sb[j]
                k += 1
            j += 1
    if use_shift:
        j0 = 0
        for i in range(na):
            target = am[i] - delta_mz
            while j0 < nb and bm[j0] < target - tol - SLACK:
                j0 += 1
            j = j0
            while j < nb and bm[j] <= target + tol + SLACK:
                if abs(target - bm[j]) <= tol and abs(am[i] - bm[j]) > tol:
                    pi[k] = i
                    pj[k] = j
                    w[k] = sa[i] * sb[j]
                    k += 1
                j += 1

    order = np.argsort(-w, kind="mergesort")
    used_a = np.zeros(na, np.bool_)
    used_b = np.zeros(nb, np.bool_)
    s = 0.0
    matched = 0
    for t in range(k):
        p = order[t]
        if used_a[pi[p]] or used_b[pj[p]]:
            continue
        if w[p] <= 0.0:
            continue
        used_a[pi[p]] = True
        used_b[pj[p]] = True
        s += w[p]
        matched += 1
    score = s / denom
    if score > 1.0:
        score = 1.0
    return score, matched


@njit(parallel=True, cache=True)
def _pair_modified_cosines(
    q, r, delta_mz, qmz, qit, qoff, qprec, rmz, rit, roff, rprec, tol, below_precursor, min_matched
):
    n = q.shape[0]
    scores = np.empty(n, np.float64)
    matches = np.empty(n, np.int32)
    for p in prange(n):
        a = q[p]
        b = r[p]
        dmz = delta_mz[p]
        if not np.isfinite(dmz):
            dmz = qprec[a] - rprec[b]
        sc, mp = _modified_cosine_one(
            qmz[qoff[a] : qoff[a + 1]],
            qit[qoff[a] : qoff[a + 1]],
            qprec[a],
            rmz[roff[b] : roff[b + 1]],
            rit[roff[b] : roff[b + 1]],
            rprec[b],
            dmz,
            tol,
            below_precursor,
        )
        if min_matched > 1 and mp < min_matched:
            sc = sc * (mp / float(min_matched))
        scores[p] = sc
        matches[p] = mp
    return scores, matches


def modified_cosine(
    am,
    ai,
    bm,
    bi,
    *,
    delta_mz: float | None = None,
    precursor_a: float = np.nan,
    precursor_b: float = np.nan,
    tol: float = TOL_DA,
    below_precursor: float = BELOW_PRECURSOR,
    min_matched_peaks: int = 1,
) -> tuple[float, int]:
    """Modified (mass-shifted) cosine between two spectra; sorts each by m/z first."""
    am, ai, bm, bi = (np.ascontiguousarray(x, np.float64) for x in (am, ai, bm, bi))
    oa, ob = np.argsort(am, kind="stable"), np.argsort(bm, kind="stable")
    if delta_mz is None:
        dmz = float(precursor_a - precursor_b) if (np.isfinite(precursor_a) and np.isfinite(precursor_b)) else 0.0
    else:
        dmz = float(delta_mz)
    sc, mp = _modified_cosine_one(
        am[oa], ai[oa], float(precursor_a), bm[ob], bi[ob], float(precursor_b), dmz, float(tol), float(below_precursor)
    )
    if min_matched_peaks > 1 and mp < min_matched_peaks:
        sc = float(sc) * (int(mp) / float(min_matched_peaks))
    return float(sc), int(mp)


def pair_modified_cosines(
    q,
    r,
    delta_mz,
    qmz,
    qit,
    qoff,
    qprec,
    rmz,
    rit,
    roff,
    rprec,
    *,
    tol: float = TOL_DA,
    below_precursor: float = BELOW_PRECURSOR,
    min_matched_peaks: int = DEFAULT_MIN_MATCHED_PEAKS,
) -> tuple[np.ndarray, np.ndarray]:
    """Batch parallel modified cosine for (q[k], r[k]) pairs with mass shift delta_mz[k]."""
    if len(q) == 0:
        return np.zeros(0, np.float64), np.zeros(0, np.int32)
    return _pair_modified_cosines(
        np.asarray(q, np.int64),
        np.asarray(r, np.int64),
        np.asarray(delta_mz, np.float64),
        np.asarray(qmz, np.float64),
        np.asarray(qit, np.float64),
        np.asarray(qoff, np.int64),
        np.asarray(qprec, np.float64),
        np.asarray(rmz, np.float64),
        np.asarray(rit, np.float64),
        np.asarray(roff, np.int64),
        np.asarray(rprec, np.float64),
        float(tol),
        float(below_precursor),
        int(min_matched_peaks),
    )


# ---------------------------------------------------------------------------
# Fast Reference-Library Parent Index (in_library subset of index.arrow)
# ---------------------------------------------------------------------------

class RefParentIndex:
    """In-memory index of reference-library molecules (`in_library` in `index.arrow`) grouped by
    `formula_key`, linking each parent to its position in `Reference.keys`."""

    def __init__(
        self,
        idx: Index,
        ref: Reference,
        *,
        np_only: bool = False,
        exclude_keys: set[str] | frozenset[str] | None = None,
    ):
        t0 = time.time()
        in_lib = idx.table.column("in_library")
        mask = pc.equal(in_lib, True)
        if np_only:
            np_mask = pc.or_(pc.equal(idx.table.column("in_coconut"), True), pc.equal(idx.table.column("in_taxonomy"), True))
            mask = pc.and_(mask, np_mask)
        sub = idx.table.select(["formula_key", "key", "smiles", "in_coconut", "in_taxonomy", "n_taxa"]).filter(mask).combine_chunks()
        fkeys = sub.column("formula_key").to_numpy(zero_copy_only=False).astype(np.uint64)
        keys = sub.column("key").to_pylist()
        smiles = sub.column("smiles").to_pylist()
        in_coco = sub.column("in_coconut").to_numpy(zero_copy_only=False).astype(bool)
        in_tax = sub.column("in_taxonomy").to_numpy(zero_copy_only=False).astype(bool)
        ref_kidx = ref.key_index(sub.column("key"))

        keep = ref_kidx >= 0
        n_excl = 0
        if exclude_keys:
            excl_set = exclude_keys if isinstance(exclude_keys, (set, frozenset)) else frozenset(exclude_keys)
            not_excl = np.fromiter((k not in excl_set for k in keys), dtype=bool, count=len(keys))
            n_excl = int((keep & (~not_excl)).sum())
            keep = keep & not_excl
        self.n_excluded_keys = int(n_excl)
        fkeys = fkeys[keep]
        ref_kidx = ref_kidx[keep]
        in_coco = in_coco[keep]
        in_tax = in_tax[keep]
        keep_idx = np.flatnonzero(keep)
        keys_kept = [keys[i] for i in keep_idx]
        smiles_kept = [smiles[i] for i in keep_idx]

        order = np.argsort(fkeys, kind="mergesort")
        self.formula_keys_all = fkeys[order]
        self.ref_key_idx = ref_kidx[order]
        self.is_np = (in_coco | in_tax)[order]
        self.keys = [keys_kept[i] for i in order]
        self.smiles = [smiles_kept[i] for i in order]

        if len(self.formula_keys_all):
            first = np.r_[True, self.formula_keys_all[1:] != self.formula_keys_all[:-1]]
            self.unique_fkeys = self.formula_keys_all[first]
            self.starts = np.r_[np.flatnonzero(first), len(self.formula_keys_all)].astype(np.int64)
        else:
            self.unique_fkeys = np.zeros(0, np.uint64)
            self.starts = np.zeros(1, np.int64)
        self.n_parents = int(len(self.keys))
        self.seconds_to_build = round(time.time() - t0, 2)

    def span(self, formula_key: int) -> tuple[int, int]:
        fk = np.uint64(formula_key)
        i = int(np.searchsorted(self.unique_fkeys, fk))
        if i < len(self.unique_fkeys) and self.unique_fkeys[i] == fk:
            return int(self.starts[i]), int(self.starts[i + 1])
        return 0, 0

    def spans(self, formula_keys: np.ndarray) -> np.ndarray:
        k = np.asarray(formula_keys, np.uint64).ravel()
        out = np.zeros((len(k), 2), np.int64)
        if len(self.unique_fkeys) == 0 or len(k) == 0:
            return out
        i = np.searchsorted(self.unique_fkeys, k)
        found = (i < len(self.unique_fkeys)) & (self.unique_fkeys[np.minimum(i, len(self.unique_fkeys) - 1)] == k)
        out[found, 0] = self.starts[i[found]]
        out[found, 1] = self.starts[i[found] + 1]
        return out


# ---------------------------------------------------------------------------
# Stage 1: Parent-Spectrum Grounding
# ---------------------------------------------------------------------------

def parent_formula_key(target_counts: np.ndarray, delta: tuple[int, ...]) -> int | None:
    """Exact uint64 formula key for F_parent = F_target - delta, or None if invalid/out-of-range."""
    c_p = target_counts - np.asarray(delta, dtype=np.int64)
    if (c_p < 0).any() or (c_p > rules.KEY_MAX).any():
        return None
    if not rules.valid(c_p)[0]:
        return None
    return int(rules.pack_keys(c_p)[0])


def find_grounded_parents(
    mol_ids: Sequence[str],
    mol_top_formulas: Mapping[str, Sequence[int]],
    spectra: Mapping[str, Any],
    ref: Reference,
    parent_index: RefParentIndex,
    *,
    hidden: np.ndarray | None = None,
    visible: np.ndarray | None = None,
    excluded_parent_keys_by_mol: Mapping[str, set[str]] | None = None,
    deltas: Sequence[tuple[int, ...]] = UNIQUE_DELTAS,
    max_parents_per_mol: int = DEFAULT_MAX_PARENTS_PER_MOL,
    min_modcos: float = DEFAULT_MIN_PARENT_MODCOS,
    min_matched_peaks: int = DEFAULT_MIN_MATCHED_PEAKS,
    cross_adduct: bool = True,
    tol: float = TOL_DA,
    below_precursor: float = BELOW_PRECURSOR,
    np_parents_only: bool = False,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Find top-K spectral-neighbour reference parents for each query molecule.

    Strictly enforces `hidden` (from `library_match.read_hide`) so zero hidden reference spectra
    can ever be read as parents.

    Returns:
      - `parents_by_mol`: `{mol_id: [{"target_fkey", "delta", "parent_key", "parent_smiles",
        "parent_is_np", "modcos", "n_matched", "n_query_spec_matched"}, ...]}` sorted by
        `modcos` descending.
      - `stats`: counts and timing dict.
    """
    t0 = time.time()
    n_mol = len(mol_ids)
    mol_to_idx = {str(m): i for i, m in enumerate(mol_ids)}

    smol = np.asarray(spectra["mol"], np.int64)
    n_qspec = len(smol)
    qprec = np.asarray(spectra["precursor_mz"], np.float64)
    acode = np.array([ref.adduct_code.get(a, -1) for a in spectra["adduct"]], np.int64)
    compat_acode = (
        np.array([ref.adduct_code.get(COMPATIBLE_ADDUCTS.get(a, ""), -1) for a in spectra["adduct"]], np.int64)
        if cross_adduct
        else np.full(n_qspec, -1, np.int64)
    )

    # Group query spectrum indices by mol_idx
    spec_order = np.argsort(smol, kind="stable")
    spec_per = np.bincount(smol, minlength=n_mol) if n_qspec else np.zeros(n_mol, np.int64)
    spec_first = np.r_[0, np.cumsum(spec_per)][:-1]

    # Collect candidate (mol_idx, target_fkey, delta_idx, parent_row) tuples
    cand_mol: list[int] = []
    cand_tfk: list[int] = []
    cand_didx: list[int] = []
    cand_prow: list[int] = []
    delta_list = list(deltas)
    delta_arr_mass = np.array([DELTA_MASSES.get(d, float(np.asarray(d, np.float64) @ rules.MASSES)) for d in delta_list], np.float64)

    for mi, mid in enumerate(mol_ids):
        if spec_per[mi] == 0:
            continue
        fkeys = mol_top_formulas.get(str(mid), ())
        if not fkeys:
            continue
        seen_mol_pfk: set[tuple[int, int, int]] = set()
        excl_pkeys = excluded_parent_keys_by_mol.get(str(mid), ()) if excluded_parent_keys_by_mol else ()
        for tfk in fkeys:
            tfk_i = int(tfk)
            t_counts = rules.unpack_keys([tfk_i])[0]
            for di, d in enumerate(delta_list):
                pfk = parent_formula_key(t_counts, d)
                if pfk is None:
                    continue
                a, b = parent_index.span(pfk)
                if b <= a:
                    continue
                for prow in range(a, b):
                    if np_parents_only and not parent_index.is_np[prow]:
                        continue
                    if excl_pkeys and parent_index.keys[prow] in excl_pkeys:
                        continue
                    key_id = (tfk_i, di, prow)
                    if key_id in seen_mol_pfk:
                        continue
                    seen_mol_pfk.add(key_id)
                    cand_mol.append(mi)
                    cand_tfk.append(tfk_i)
                    cand_didx.append(di)
                    cand_prow.append(prow)

    n_cands = len(cand_mol)
    stats: dict[str, Any] = {
        "n_molecules": n_mol,
        "candidate_mol_parent_pairs": n_cands,
        "reference_pairs_raw": 0,
        "reference_pairs_hidden": 0,
        "reference_pairs_scored": 0,
        "molecules_with_grounded_parent": 0,
    }
    if n_cands == 0:
        stats["seconds"] = round(time.time() - t0, 2)
        return {str(m): [] for m in mol_ids}, stats

    c_mol = np.asarray(cand_mol, np.int64)
    c_tfk = np.asarray(cand_tfk, np.uint64)
    c_didx = np.asarray(cand_didx, np.int64)
    c_prow = np.asarray(cand_prow, np.int64)
    c_rkidx = parent_index.ref_key_idx[c_prow]

    # Expand to (cand_idx, qspec_idx)
    k = spec_per[c_mol]
    tot_cs = int(k.sum())
    base_cand = np.repeat(np.arange(n_cands, dtype=np.int64), k)
    base_qspec = spec_order[np.repeat(spec_first[c_mol], k) + (np.arange(tot_cs, dtype=np.int64) - np.repeat(np.cumsum(k) - k, k))]

    def _expand(ic: np.ndarray, iq: np.ndarray, ref_acodes: np.ndarray):
        start, stop = ref.groups(c_rkidx[ic], ref_acodes)
        has = stop > start
        ic, iq, start, stop = ic[has], iq[has], start[has], stop[has]
        m = stop - start
        if len(m) == 0:
            z = np.zeros(0, np.int64)
            return z, z, z, 0, 0
        pi = np.repeat(np.arange(len(ic), dtype=np.int64), m)
        pr = np.repeat(start, m) + (np.arange(int(m.sum()), dtype=np.int64) - np.repeat(np.cumsum(m) - m, m))
        raw_n = int(len(pr))
        pc_arr = ic[pi]
        pq_arr = iq[pi]
        n_hid = 0
        if hidden is not None and len(pr):
            # Strict hide-list enforcement: mol_idx * ref.n + ref_spec_idx
            shown = ~np.isin(c_mol[pc_arr] * ref.n + pr, hidden)
            n_hid = int((~shown).sum())
            pc_arr, pq_arr, pr = pc_arr[shown], pq_arr[shown], pr[shown]
        if visible is not None and len(pr):
            shown = np.asarray(visible, bool)[pr]
            pc_arr, pq_arr, pr = pc_arr[shown], pq_arr[shown], pr[shown]
        return pc_arr, pq_arr, pr, raw_n, n_hid

    ec, eq, er, raw_e, hid_e = _expand(base_cand, base_qspec, acode[base_qspec])
    if cross_adduct and len(base_qspec):
        cc, cq, cr, raw_c, hid_c = _expand(base_cand, base_qspec, compat_acode[base_qspec])
    else:
        z = np.zeros(0, np.int64)
        cc, cq, cr, raw_c, hid_c = z, z, z, 0, 0

    all_c = np.concatenate([ec, cc]) if (len(ec) or len(cc)) else np.zeros(0, np.int64)
    all_q = np.concatenate([eq, cq]) if (len(eq) or len(cq)) else np.zeros(0, np.int64)
    all_r = np.concatenate([er, cr]) if (len(er) or len(cr)) else np.zeros(0, np.int64)

    stats["reference_pairs_raw"] = int(raw_e + raw_c)
    stats["reference_pairs_hidden"] = int(hid_e + hid_c)
    stats["reference_pairs_scored"] = int(len(all_r))
    if len(all_r) == 0:
        stats["seconds"] = round(time.time() - t0, 2)
        return {str(m): [] for m in mol_ids}, stats

    dmz_pairs = delta_arr_mass[c_didx[all_c]]
    scores, matches = pair_modified_cosines(
        all_q,
        all_r,
        dmz_pairs,
        spectra["mz"],
        spectra["it"],
        spectra["off"],
        qprec,
        ref.peak_mz,
        ref.peak_intensity,
        ref.spectrum_peak_starts,
        ref.spectrum_precursor_mz,
        tol=tol,
        below_precursor=below_precursor,
        min_matched_peaks=min_matched_peaks,
    )

    # Reduce to best score per (cand_idx, qspec_idx), then max across query spectra per cand_idx
    # (Also track how many query spectra matched >= min_modcos)
    best_cand_score = np.zeros(n_cands, np.float64)
    best_cand_match = np.zeros(n_cands, np.int32)
    np.maximum.at(best_cand_score, all_c, scores)
    # Track matched peaks at the best-scoring pair for each cand_idx
    pass_idx = np.flatnonzero(best_cand_score >= min_modcos)
    if len(pass_idx) > 0:
        # Compute best_cand_match only for passing pairs
        pass_mask = np.isin(all_c, pass_idx)
        pc_p = all_c[pass_mask]
        sc_p = scores[pass_mask]
        mp_p = matches[pass_mask]
        is_best = np.abs(sc_p - best_cand_score[pc_p]) <= 1e-12
        np.maximum.at(best_cand_match, pc_p[is_best], mp_p[is_best])

    # Group passing parents by molecule, deduplicate by (target_fkey, delta, parent_key), keep top-K
    by_mol: dict[str, list[dict[str, Any]]] = {str(m): [] for m in mol_ids}
    grouped: dict[int, list[tuple[float, int, int, int, int]]] = defaultdict(list)
    for ci in pass_idx:
        grouped[int(c_mol[ci])].append(
            (float(best_cand_score[ci]), int(best_cand_match[ci]), int(c_tfk[ci]), int(c_didx[ci]), int(c_prow[ci]))
        )

    for mi, rows in grouped.items():
        rows.sort(key=lambda x: (-x[0], -x[1], parent_index.keys[x[4]]))
        mid = str(mol_ids[mi])
        out_list: list[dict[str, Any]] = []
        seen_pk_tfk: set[tuple[str, int, int]] = set()
        for sc, mp, tfk, di, prow in rows:
            pk = parent_index.keys[prow]
            sig = (pk, tfk, di)
            if sig in seen_pk_tfk:
                continue
            seen_pk_tfk.add(sig)
            out_list.append({
                "target_fkey": int(tfk),
                "delta": delta_list[di],
                "delta_mass": float(delta_arr_mass[di]),
                "parent_key": pk,
                "parent_smiles": parent_index.smiles[prow],
                "parent_is_np": bool(parent_index.is_np[prow]),
                "modcos": round(float(sc), 6),
                "n_matched": int(mp),
            })
            if len(out_list) >= max_parents_per_mol:
                break
        by_mol[mid] = out_list

    stats["molecules_with_grounded_parent"] = int(sum(1 for v in by_mol.values() if v))
    stats["seconds"] = round(time.time() - t0, 2)
    return by_mol, stats


# ---------------------------------------------------------------------------
# Stage 2: Targeted 1-Step SMIRKS Generation & Exact Deduplication
# ---------------------------------------------------------------------------

def _compile_reaction(rxn: Reaction):
    compiled = _COMPILED_RXNS.get(rxn.name)
    if compiled is None:
        from rdkit.Chem import AllChem
        compiled = AllChem.ReactionFromSmarts(rxn.smirks)
        compiled.Initialize()
        _COMPILED_RXNS[rxn.name] = compiled
    return compiled


def _get_uncharger():
    global _UNCHARGER
    if _UNCHARGER is None:
        from rdkit.Chem.MolStandardize import rdMolStandardize
        _UNCHARGER = rdMolStandardize.Uncharger()
    return _UNCHARGER


def _mol_neutral_counts(mol) -> np.ndarray | None:
    counts = np.zeros(len(rules.ELEMENTS), dtype=np.int64)
    q = 0
    for atom in mol.GetAtoms():
        z = atom.GetAtomicNum()
        idx = _Z_TO_IDX.get(z)
        if idx is None:
            return None
        counts[idx] += 1
        counts[1] += atom.GetTotalNumHs()
        q += atom.GetFormalCharge()
    counts[1] -= q
    if counts[1] < 0 or (counts > rules.KEY_MAX).any():
        return None
    return counts


def _is_simulable_mol(mol) -> bool:
    from rdkit import Chem
    n_atoms = mol.GetNumAtoms()
    if n_atoms < MIN_HEAVY_ATOMS or n_atoms > MAX_HEAVY_ATOMS or mol.GetNumBonds() < 1:
        return False
    for atom in mol.GetAtoms():
        if atom.GetDegree() >= MAX_DEGREE or atom.GetNumRadicalElectrons() != 0:
            return False
    try:
        copy = Chem.Mol(mol)
        Chem.Kekulize(copy, clearAromaticFlags=True)
    except Exception:
        return False
    return True


def _prepare_parent_mol(smiles: str):
    from rdkit import Chem
    if not smiles or "." in smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    for atom in mol.GetAtoms():
        if atom.GetIsotope() != 0:
            atom.SetIsotope(0)
    if Chem.GetFormalCharge(mol) != 0:
        try:
            u = _get_uncharger().uncharge(mol)
            if u is not None:
                mol = u
        except Exception:
            pass
    return mol


def apply_reaction_to_mol(
    pmol,
    rxn: Reaction,
    target_counts: np.ndarray,
    max_products: int | None = None,
) -> list[str]:
    """Run one compiled SMIRKS reaction on `pmol`, returning unique stereo-stripped canonical
    SMILES passing RDKit sanitization, single-component check, exact formula conservation, and
    GLACIER/FLARE simulability."""
    from rdkit import Chem
    compiled = _compile_reaction(rxn)
    limit = rxn.max_products_per_parent if max_products is None else int(max_products)
    try:
        raw_prods = compiled.RunReactants((pmol,), maxProducts=max(limit * 3, 48))
    except Exception:
        return []
    if not raw_prods:
        return []
    out: list[str] = []
    seen_smi: set[str] = set()
    for tup in raw_prods:
        if not tup:
            continue
        prod = tup[0]
        if prod is None:
            continue
        if rxn.name == "coumarin_hydrolysis":
            prod.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(prod)
            for atom in prod.GetAtoms():
                if not atom.IsInRing():
                    atom.SetIsAromatic(False)
            for bond in prod.GetBonds():
                if not bond.IsInRing() and bond.GetIsAromatic():
                    bond.SetIsAromatic(False)
                    bond.SetBondType(Chem.BondType.SINGLE)
        try:
            Chem.SanitizeMol(prod)
        except Exception:
            continue
        if len(Chem.GetMolFrags(prod)) != 1:
            continue
        counts = _mol_neutral_counts(prod)
        if counts is None or not np.array_equal(counts, target_counts):
            continue
        if not _is_simulable_mol(prod):
            continue
        Chem.RemoveStereochemistry(prod)
        try:
            smi = Chem.MolToSmiles(prod, canonical=True)
        except Exception:
            continue
        if not smi or "." in smi or ";" in smi or any(ch.isspace() for ch in smi):
            continue
        if smi in seen_smi:
            continue
        seen_smi.add(smi)
        out.append(smi)
        if len(out) >= limit:
            break
    return out


def _generate_for_molecule_worker(task: tuple) -> tuple[str, list[dict[str, Any]]]:
    """Worker function: apply exact-ΔFormula SMIRKS to a molecule's grounded parents and
    deduplicate against known index keys (excluding `deleted_keys` in Condition B)."""
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")

    mid, parents, known_keys_by_fkey, deleted_keys, max_virtual = task
    if not parents:
        return mid, []

    agg: dict[str, dict[str, Any]] = {}
    pmol_cache: dict[str, Any] = {}
    counts_cache: dict[int, np.ndarray] = {}

    for p in parents:
        tfk = int(p["target_fkey"])
        delta = tuple(p["delta"])
        rxns = REACTIONS_BY_DELTA.get(delta, ())
        if not rxns:
            continue
        psmi = p["parent_smiles"]
        if psmi not in pmol_cache:
            pmol_cache[psmi] = _prepare_parent_mol(psmi)
        pmol = pmol_cache[psmi]
        if pmol is None:
            continue
        if tfk not in counts_cache:
            counts_cache[tfk] = rules.unpack_keys([tfk])[0]
        t_counts = counts_cache[tfk]
        known_set = known_keys_by_fkey.get(tfk, set())

        for rxn in rxns:
            prods = apply_reaction_to_mol(pmol, rxn, t_counts)
            for smi in prods:
                # Exact competition_key check
                ckey = structures.competition_key(smi)
                if not ckey:
                    continue
                if ckey in known_set and ckey not in deleted_keys:
                    continue
                rec = agg.get(ckey)
                modcos = float(p["modcos"])
                if rec is None:
                    agg[ckey] = {
                        "molecule_id": mid,
                        "key": ckey,
                        "smiles": smi,
                        "formula_key": tfk,
                        "parent_modcos": modcos,
                        "parent_n_matched": int(p["n_matched"]),
                        "best_parent_key": p["parent_key"],
                        "best_reaction": rxn.name,
                        "parent_is_np": bool(p["parent_is_np"]),
                        "n_routes": 1,
                        "parent_keys": {p["parent_key"]},
                    }
                else:
                    rec["n_routes"] += 1
                    rec["parent_keys"].add(p["parent_key"])
                    if modcos > rec["parent_modcos"]:
                        rec["parent_modcos"] = modcos
                        rec["parent_n_matched"] = int(p["n_matched"])
                        rec["best_parent_key"] = p["parent_key"]
                        rec["best_reaction"] = rxn.name
                        rec["parent_is_np"] = bool(p["parent_is_np"])

    # Rank deterministically by parent_modcos desc, n_parents desc, n_routes desc, key asc
    rows = []
    for rec in agg.values():
        rec["n_parents"] = len(rec.pop("parent_keys"))
        rows.append(rec)
    rows.sort(key=lambda r: (-r["parent_modcos"], -r["n_parents"], -r["n_routes"], r["key"]))
    return mid, rows[:max_virtual]


def generate_grounded_virtual_candidates(
    parents_by_mol: Mapping[str, list[dict[str, Any]]],
    idx: Index,
    *,
    deleted_keys_by_mol: Mapping[str, set[str]] | None = None,
    max_virtual_per_mol: int = DEFAULT_MAX_VIRTUAL_PER_MOL,
    processes: int | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Generate deduplicated, contract-valid 1-step virtual NPs from grounded parents.

    In Condition A (production), pass `deleted_keys_by_mol=None`: all keys present in `idx` at
    `target_fkey` are excluded so every emitted virtual candidate is strictly Class-3 novel.
    In Condition B (Leave-Answer-Out), pass `deleted_keys_by_mol={mol_id: set(answer_keys)}`:
    all `idx` keys EXCEPT the molecule's deleted answer key(s) are excluded, faithfully
    simulating deletion of the answer from the index with zero leakage.
    """
    t0 = time.time()
    # Collect all distinct target formula keys needed
    needed_fkeys: set[int] = set()
    for plist in parents_by_mol.values():
        for p in plist:
            needed_fkeys.add(int(p["target_fkey"]))

    # Pre-fetch known index keys per target formula_key once
    known_by_fkey: dict[int, set[str]] = {}
    for fk in sorted(needed_fkeys):
        a, b = idx.span(fk)
        if b > a:
            known_by_fkey[fk] = set(idx.table.column("key").slice(a, b - a).to_pylist())
        else:
            known_by_fkey[fk] = set()

    tasks = []
    for mid, plist in parents_by_mol.items():
        if not plist:
            continue
        mol_fkeys = {int(p["target_fkey"]) for p in plist}
        local_known = {fk: known_by_fkey[fk] for fk in mol_fkeys}
        del_keys = set(deleted_keys_by_mol.get(mid, ())) if deleted_keys_by_mol else set()
        tasks.append((mid, plist, local_known, del_keys, int(max_virtual_per_mol)))

    out: dict[str, list[dict[str, Any]]] = {str(m): [] for m in parents_by_mol}
    n_proc = min(processes or (os.cpu_count() or 1), 16, max(1, len(tasks)))
    if n_proc > 1 and len(tasks) >= 8:
        with ProcessPoolExecutor(n_proc, mp_context=get_context("spawn")) as ex:
            for mid, rows in ex.map(_generate_for_molecule_worker, tasks, chunksize=max(1, len(tasks) // (n_proc * 4))):
                out[mid] = rows
    else:
        for t in tasks:
            mid, rows = _generate_for_molecule_worker(t)
            out[mid] = rows

    n_total = sum(len(v) for v in out.values())
    n_mols_with = sum(1 for v in out.values() if v)
    stats = {
        "molecules_processed": len(parents_by_mol),
        "molecules_with_virtual": int(n_mols_with),
        "total_virtual_candidates": int(n_total),
        "mean_virtual_per_mol": round(n_total / max(1, len(parents_by_mol)), 2),
        "seconds": round(time.time() - t0, 2),
    }
    return out, stats


# ---------------------------------------------------------------------------
# Idea #51b: Parent-Grounded Novel Formula Proposal (Zero-Known-Isomer Rescue)
# ---------------------------------------------------------------------------

def propose_novel_formulas(
    mol_ids: Sequence[str],
    windows_by_mol: Mapping[str, Sequence[tuple[float, float]]],
    spectra: Mapping[str, Any],
    ref: Reference,
    parent_index: RefParentIndex,
    *,
    known_formula_keys: np.ndarray | None = None,
    hidden: np.ndarray | None = None,
    excluded_parent_keys_by_mol: Mapping[str, set[str]] | None = None,
    deltas: Sequence[tuple[int, ...]] = UNIQUE_DELTAS,
    min_modcos: float = 0.65,
    min_matched_peaks: int = DEFAULT_MIN_MATCHED_PEAKS,
    cross_adduct: bool = True,
    tol: float = TOL_DA,
    below_precursor: float = BELOW_PRECURSOR,
) -> dict[str, dict[int, dict[str, Any]]]:
    """Propose parent-grounded novel formulas `F_novel = F_parent + delta` inside each molecule's
    neutral mass windows when `F_novel` is absent from `known_formula_keys`.

    Strictly enforces `hidden` (`mol_idx * ref.n + ref_spec_idx`) and `excluded_parent_keys_by_mol`
    so zero hidden/answer reference spectra can ever leak as parents.

    Returns `{mol_id: {formula_key: {"formula_key", "max_modcos", "max_matched", "best_parent_key", "n_parents"}}}`.
    """
    out: dict[str, dict[int, dict[str, Any]]] = {str(m): {} for m in mol_ids}
    if not mol_ids or parent_index.n_parents == 0:
        return out

    ufk = parent_index.unique_fkeys
    ucounts = rules.unpack_keys(ufk)
    umasses = rules.mass_of(ucounts)
    m_order = np.argsort(umasses, kind="mergesort")
    s_masses = umasses[m_order]
    s_ufk = ufk[m_order]
    s_ucounts = ucounts[m_order]
    s_starts = parent_index.starts[m_order]
    s_ends = parent_index.starts[m_order + 1]

    delta_arr = np.asarray(list(deltas), dtype=np.int64)
    if len(delta_arr) == 0:
        return out
    delta_masses = np.array([float(d @ rules.MASSES) for d in delta_arr], dtype=np.float64)

    known_sorted = (
        np.asarray(known_formula_keys, dtype=np.uint64)
        if known_formula_keys is not None and len(known_formula_keys) > 0
        else None
    )

    def _is_known_fk(fk_int: int) -> bool:
        if known_sorted is None:
            return False
        pos = int(np.searchsorted(known_sorted, np.uint64(fk_int)))
        return pos < len(known_sorted) and int(known_sorted[pos]) == fk_int

    n_mol = len(mol_ids)
    smol = np.asarray(spectra["mol"], np.int64)
    n_qspec = len(smol)
    spec_order = np.argsort(smol, kind="stable")
    spec_per = np.bincount(smol, minlength=n_mol) if n_qspec else np.zeros(n_mol, np.int64)
    spec_first = np.r_[0, np.cumsum(spec_per)][:-1]
    acode = np.array([ref.adduct_code.get(a, -1) for a in spectra["adduct"]], np.int64)
    compat_acode = (
        np.array([ref.adduct_code.get(COMPATIBLE_ADDUCTS.get(a, ""), -1) for a in spectra["adduct"]], np.int64)
        if cross_adduct
        else np.full(n_qspec, -1, np.int64)
    )

    cand_mol: list[int] = []
    cand_nfk: list[int] = []
    cand_didx: list[int] = []
    cand_prow: list[int] = []

    for mi, mid in enumerate(mol_ids):
        if spec_per[mi] == 0:
            continue
        wins = windows_by_mol.get(str(mid), ())
        if not wins:
            continue
        excl_p = excluded_parent_keys_by_mol.get(str(mid), ()) if excluded_parent_keys_by_mol else ()
        seen_pair: set[tuple[int, int]] = set()
        for lo, hi in wins:
            for di, dm in enumerate(delta_masses):
                i0 = int(np.searchsorted(s_masses, float(lo) - dm, side="left"))
                i1 = int(np.searchsorted(s_masses, float(hi) - dm, side="right"))
                if i1 <= i0:
                    continue
                d_vec = delta_arr[di]
                for idx_u in range(i0, i1):
                    nc = s_ucounts[idx_u] + d_vec
                    if (nc < 0).any() or (nc > rules.KEY_MAX).any():
                        continue
                    if not rules.valid(nc)[0]:
                        continue
                    nfk = int(rules.pack_keys(nc)[0])
                    if _is_known_fk(nfk):
                        continue
                    a_p, b_p = int(s_starts[idx_u]), int(s_ends[idx_u])
                    for prow in range(a_p, b_p):
                        if excl_p and parent_index.keys[prow] in excl_p:
                            continue
                        key_pair = (nfk, prow)
                        if key_pair in seen_pair:
                            continue
                        seen_pair.add(key_pair)
                        cand_mol.append(mi)
                        cand_nfk.append(nfk)
                        cand_didx.append(di)
                        cand_prow.append(prow)

    n_cands = len(cand_mol)
    if n_cands == 0:
        return out

    c_mol = np.asarray(cand_mol, np.int64)
    c_nfk = np.asarray(cand_nfk, np.uint64)
    c_didx = np.asarray(cand_didx, np.int64)
    c_prow = np.asarray(cand_prow, np.int64)
    c_rkidx = parent_index.ref_key_idx[c_prow]

    k = spec_per[c_mol]
    tot_cs = int(k.sum())
    base_cand = np.repeat(np.arange(n_cands, dtype=np.int64), k)
    base_qspec = spec_order[
        np.repeat(spec_first[c_mol], k)
        + (np.arange(tot_cs, dtype=np.int64) - np.repeat(np.cumsum(k) - k, k))
    ]

    def _expand(ic: np.ndarray, iq: np.ndarray, ref_acodes: np.ndarray):
        start, stop = ref.groups(c_rkidx[ic], ref_acodes)
        has = stop > start
        ic, iq, start, stop = ic[has], iq[has], start[has], stop[has]
        m = stop - start
        if len(m) == 0:
            z = np.zeros(0, np.int64)
            return z, z, z
        pi = np.repeat(np.arange(len(ic), dtype=np.int64), m)
        pr = np.repeat(start, m) + (np.arange(int(m.sum()), dtype=np.int64) - np.repeat(np.cumsum(m) - m, m))
        pc_arr, pq_arr = ic[pi], iq[pi]
        if hidden is not None and len(pr):
            shown = ~np.isin(c_mol[pc_arr] * ref.n + pr, hidden)
            pc_arr, pq_arr, pr = pc_arr[shown], pq_arr[shown], pr[shown]
        return pc_arr, pq_arr, pr

    ec, eq, er = _expand(base_cand, base_qspec, acode[base_qspec])
    if cross_adduct and len(base_qspec):
        cc, cq, cr = _expand(base_cand, base_qspec, compat_acode[base_qspec])
    else:
        z = np.zeros(0, np.int64)
        cc, cq, cr = z, z, z

    all_c = np.concatenate([ec, cc]) if (len(ec) or len(cc)) else np.zeros(0, np.int64)
    all_q = np.concatenate([eq, cq]) if (len(eq) or len(cq)) else np.zeros(0, np.int64)
    all_r = np.concatenate([er, cr]) if (len(er) or len(cr)) else np.zeros(0, np.int64)
    if len(all_c) == 0:
        return out

    pair_dmz = delta_masses[c_didx[all_c]]
    scores, matches = pair_modified_cosines(
        all_q,
        all_r,
        pair_dmz,
        spectra["mz"],
        spectra["it"],
        spectra["off"],
        spectra["precursor_mz"],
        ref.peak_mz,
        ref.peak_intensity,
        ref.spectrum_peak_starts,
        ref.spectrum_precursor_mz,
        tol=tol,
        below_precursor=below_precursor,
        min_matched_peaks=min_matched_peaks,
    )
    ok = (scores >= float(min_modcos)) & (matches >= int(min_matched_peaks))
    for ci, sc, mp in zip(all_c[ok].tolist(), scores[ok].tolist(), matches[ok].tolist()):
        mid = str(mol_ids[int(c_mol[ci])])
        nfk = int(c_nfk[ci])
        pkey = parent_index.keys[int(c_prow[ci])]
        rec = out[mid].get(nfk)
        if rec is None or sc > rec["max_modcos"]:
            out[mid][nfk] = {
                "formula_key": nfk,
                "max_modcos": float(sc),
                "max_matched": int(mp),
                "best_parent_key": pkey,
                "n_parents": 1 if rec is None else rec["n_parents"] + 1,
            }
        else:
            rec["n_parents"] += 1
    return out
