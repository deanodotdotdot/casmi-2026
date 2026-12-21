"""The score of a known isomer and the order of a molecule's candidates (pipeline/docs/isomer-reranking.md, "The
recommendation" and section 3): the prior, the ranking stage's third step (pipeline/docs/ranking-stage-decoupled.md,
section 4), the ranker's score (the shortlist's), and the order the combiner (combiner.py) uses. Pure numpy; the stage and the
offline fit (fit.py) both call it, so the fit is fitted on exactly the score the stage writes.

  score(c)    = prior(c) + formula(c) + spectral(c) [+ simulated(c)]
  prior(c)    = log(share of c's class / the molecule's candidates of that class) + lambda * pop(c)
                with an organism exponent w > 0: log(share of c's class * (1 + n_taxa(c))^w / the sum of (1 + n_taxa)^w over
                the molecule's candidates of that class) + lambda * pop(c) (pipeline/docs/ranking-evidence-model.md, section 10)
  formula(c)  = a * formula_llr(c)
  spectral(c) = b * cosine(c): the contrastive ranker's cosine (contrastive.py), raw; none in the formula-only set (b = 0)
  simulated(c) = c * glacier(c): GLACIER's simulated-spectrum cosine of the molecule's first 100
              candidates by the score without it (simulated.py; the combiner adds it, not this module)
  pop(c)      = log1p(pmid_count) + log1p(patent_count)

- The class is *annotated* when any of ANNOTATION_FLAGS is set, otherwise *PubChem-only*. `in_library` is not among
  them and is read nowhere here: every dev answer is a library molecule, a test molecule without a public spectrum is
  not. The PubChem-only class holds the share Q of the prior, the annotated class 1 - Q, each divided equally among the
  molecule's candidates of the class, counted over ALL the molecule's candidates (every formula handed on). A class
  without a candidate takes nothing: the molecule's candidates all have the other class's term.
- Q is the user's decision of 10 November 2026 (one third), a parameter, not fitted; `a`, `lambda` and (the ranker's) `b`
  are fitted offline (fit.py) and shipped in weights.py.
- The order (`order`): the candidates whose library cosine (stage.py) is at least CUTOFF are placed first, by that
  cosine descending; every other candidate follows by the score descending. Ties fall to the formula's rank, then to
  the contract's order (the competition key within a formula), for every set of weights. Two options: `shortlisted`,
  the rows set before every other row after the library hits (for a later combiner; no shipped set uses it); and
  `first`, the annotated candidates set before the PubChem-only ones (ANNOTATED_FIRST_RULE, stage.py --annotated-first).
- "Annotated first" is the limit of a PubChem-only share of 0 (17 November 2026, pipeline/docs/pubchem-only-share.md).
  q = 0 itself gives every PubChem-only candidate a class term of minus infinity, which loses their order among
  themselves, the shortlist's choice among them and their other terms, so the stage refuses it and orders by the
  class first instead: within one class of a molecule the class term is one constant whatever the share, so each
  class's order at the run's share is the limit's.
"""
from __future__ import annotations

import numpy as np

Q = 1.0 / 3.0  # the PubChem-only class's share of the prior: the user's decision, 10 November 2026
CUTOFF = 0.7  # the library rule's cut-off: the legacy pipeline's, chosen on its dev set of public libraries (legacy: results/merge/README.md)
LIB_WEIGHT = 25.0  # opt-in continuous library mode: smooth bonus slope above LIB_FLOOR (log-odds scale)
LIB_FLOOR = 0.45  # opt-in continuous library mode: similarity floor below which library bonus is 0
MULTI_ADDUCT_BONUS = 2.0  # opt-in continuous library mode: extra log-odds bonus per additional matched query adduct beyond 1
ANNOTATION_FLAGS = ("in_coconut", "in_taxonomy", "in_pathway", "in_pubchemlite", "in_chebi", "in_norman", "chebi_id", "drugbank", "hmdb", "kegg",
                    "lipidmaps", "metabolights", "metabolomics_workbench")  # the index's source flags, in_library left out
CLASS_RULE = ("annotated: any of ANNOTATION_FLAGS (in_library is never read); PubChem-only otherwise. The PubChem-only class holds the share q "
              "of the prior and the annotated class 1 - q, each divided equally among the molecule's candidates of the class (all its formulas)")
POP_RULE = "log1p(pmid_count) + log1p(patent_count)"
ORGANISM_RULE = ("each class's share spread over the molecule's candidates of the class in proportion to (1 + n_taxa)^w, the organism "
                 "exponent w (0: equally, the class term as before)")
ORDER_RULE = ("library cosine >= cutoff first, by the cosine descending; then every other candidate by score descending; ties: formula_rank, "
              "then the candidates' contract order")
ANNOTATED_FIRST_RULE = ("annotated first, the limit of a PubChem-only share of 0: after the library hits every annotated candidate of a molecule before "
                        "every PubChem-only one, in the shortlist and in the order, each class by the score at the run's share (within a class the class "
                        "term is one constant, so the order inside each class does not depend on the share)")


def annotated(flags: dict) -> np.ndarray:
    """(n,) bool: any of ANNOTATION_FLAGS, given a mapping of flag name to (n,) bool array."""
    out = None
    for f in ANNOTATION_FLAGS:
        x = np.asarray(flags[f], bool)
        out = x.copy() if out is None else (out | x)
    return out


def pop(pmid_count, patent_count) -> np.ndarray:
    return np.log1p(np.maximum(np.asarray(pmid_count, np.float64), 0)) + np.log1p(np.maximum(np.asarray(patent_count, np.float64), 0))


def class_term(is_annotated, mol, q: float = Q, n_molecules: int | None = None, spread=None) -> np.ndarray:
    """(n,) float64: log(share of the candidate's class / the molecule's candidates of that class). `mol` is each
    candidate's molecule code (0 .. n_molecules - 1). q = 0 or 1 gives -inf to the class without a share. With `spread`
    (a positive weight per candidate) the class's share is divided in proportion to it, not equally."""
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q {q}: a share between 0 and 1")
    ann = np.asarray(is_annotated, bool)
    mol = np.asarray(mol, np.int64)
    m = int(mol.max()) + 1 if n_molecules is None and len(mol) else int(n_molecules or 0)
    if spread is not None:
        w = np.asarray(spread, np.float64)
        if (w <= 0).any() or not np.isfinite(w).all():
            raise ValueError("a spread is a positive finite weight per candidate")
        s_ann = np.bincount(mol, weights=np.where(ann, w, 0.0), minlength=m)
        s_pub = np.bincount(mol, weights=np.where(ann, 0.0, w), minlength=m)
        with np.errstate(divide="ignore"):
            return np.log(w) + np.where(ann, np.log(1.0 - q) - np.log(np.maximum(s_ann[mol], 1e-300)), np.log(q) - np.log(np.maximum(s_pub[mol], 1e-300)))
    n_all = np.bincount(mol, minlength=m)
    n_ann = np.bincount(mol, weights=ann, minlength=m).astype(np.int64)
    n_pub = n_all - n_ann
    with np.errstate(divide="ignore"):
        return np.where(ann, np.log(1.0 - q) - np.log(np.maximum(n_ann[mol], 1)), np.log(q) - np.log(np.maximum(n_pub[mol], 1)))


def per_row(w, mol) -> np.ndarray | float:
    """A weight given once (a scalar) or per molecule (an array indexed by molecule code), as one value per row."""
    w = np.asarray(w, np.float64)
    return float(w) if w.ndim == 0 else w[np.asarray(mol, np.int64)]


def organism_spread(n_taxa, w, mol) -> np.ndarray | None:
    """(1 + n_taxa)^w per candidate (the organism prior's spread), w once or per molecule; None when w is 0 throughout."""
    w = np.asarray(w, np.float64)
    if not w.any():
        return None
    return np.exp(per_row(w, mol) * np.log1p(np.maximum(np.asarray(n_taxa, np.float64), 0.0)))


def prior(is_annotated, mol, pmid_count, patent_count, lam, q: float = Q, n_molecules: int | None = None, n_taxa=None, organism=0.0,
          spread=None) -> np.ndarray:
    """The prior per candidate (the stage's third step): the class term at the share q, spread by the organism
    exponent `organism` (once or per molecule; it needs `n_taxa`) and by `spread` (a positive weight per candidate,
    multiplied in: the class-share form of natural-product-likeness, structure_prior.SHARE_RULE), plus lam (once or per
    molecule) times pop."""
    org = None if n_taxa is None else organism_spread(n_taxa, organism, mol)
    if org is None and np.asarray(organism, np.float64).any():
        raise ValueError("an organism exponent needs the candidates' n_taxa")
    both = org if spread is None else (np.asarray(spread, np.float64) if org is None else org * np.asarray(spread, np.float64))
    return class_term(is_annotated, mol, q, n_molecules, both) + per_row(lam, mol) * pop(pmid_count, patent_count)


def terms(is_annotated, mol, formula_llr, pmid_count, patent_count, a, lam, q: float = Q, n_molecules: int | None = None,
          cosine=None, b=0.0, n_taxa=None, organism=0.0, spread=None) -> dict:
    """The score and its terms per candidate: prior, formula, spectral (b * cosine; None without a cosine) and
    score. `organism` is the organism exponent (once or per molecule), which needs `n_taxa`; `spread` a positive weight
    per candidate that divides each class's share (prior). The shortlist's score (shortlist.py); the stage's own score
    is the combiner's, which adds the same terms in the same order."""
    prior_ = prior(is_annotated, mol, pmid_count, patent_count, lam, q, n_molecules, n_taxa, organism, spread)
    formula = per_row(a, mol) * np.asarray(formula_llr, np.float64)
    if cosine is None:
        return {"prior": prior_, "formula": formula, "spectral": None, "score": prior_ + formula}
    spectral = per_row(b, mol) * np.asarray(cosine, np.float64)
    return {"prior": prior_, "formula": formula, "spectral": spectral, "score": prior_ + formula + spectral}


def load_excluded_keys(path) -> np.ndarray:
    """Load sorted distinct ASCII S14 competition keys to exclude from direct library matching (`.npy` or `.txt`).
    Pure NumPy (torch-free) so `--e180-exclude-keys` works in all library modes and with `--weights formula-only`."""
    from pathlib import Path
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"excluded keys file not found: {p}")
    if p.suffix.lower() == ".npy":
        arr = np.load(p, allow_pickle=False)
        if not isinstance(arr, np.ndarray) or arr.ndim != 1 or arr.dtype.kind not in ("S", "U"):
            raise ValueError(
                f"{p}: expected 1D string/bytes numpy array of competition keys, "
                f"got type={type(arr).__name__} dtype={getattr(arr, 'dtype', None)} shape={getattr(arr, 'shape', None)}"
            )
        arr = np.asarray(arr, dtype="S14")
    else:
        lines = [ln.strip() for ln in p.read_text().splitlines() if ln.strip()]
        arr = np.array([ln.encode("ascii") for ln in lines], dtype="S14")
    if len(arr) > 1 and not bool(np.all(arr[1:] > arr[:-1])):
        arr = np.unique(arr)
    return arr


def mask_excluded_keys(keys, excluded_sorted: np.ndarray) -> np.ndarray:
    """Return bool mask of `keys` that are members of `excluded_sorted` (sorted S14 array)."""
    excl = np.asarray(excluded_sorted, dtype="S14")
    if hasattr(keys, "to_pylist"):
        k_list = keys.to_pylist()
    else:
        k_list = list(keys)
    n = len(k_list)
    if n == 0 or len(excl) == 0:
        return np.zeros(n, dtype=bool)
    k_arr = np.array(
        [bytes(x)[:14] if isinstance(x, (bytes, bytearray, np.bytes_)) else str(x).encode("ascii", errors="ignore")[:14] for x in k_list],
        dtype="S14",
    )
    idx = np.searchsorted(excl, k_arr)
    in_bounds = idx < len(excl)
    hit = np.zeros(n, dtype=bool)
    hit[in_bounds] = excl[idx[in_bounds]] == k_arr[in_bounds]
    return hit


def _parse_finite_float(val, name: str) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name} {val!r}: boolean is not allowed")
    try:
        out = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} {val!r}: must be a finite float") from exc
    if not np.isfinite(out):
        raise ValueError(f"{name} {val!r}: must be a finite float")
    return out


def continuous_library_bonus(sim, n_adducts=None, lib_weight: float = LIB_WEIGHT, lib_floor: float = LIB_FLOOR,
                             multi_adduct_bonus: float = MULTI_ADDUCT_BONUS) -> np.ndarray:
    """Opt-in continuous library bonus added directly to `score(c)` in `library_mode="continuous"`:
      bonus(c) = lib_weight * max(0, sim(c) - lib_floor) + multi_adduct_bonus * max(0, n_adducts(c) - 1)
    0.0 wherever `sim` is NaN or <= `lib_floor`."""
    w = _parse_finite_float(lib_weight, "lib_weight")
    if w < 0.0:
        raise ValueError(f"lib_weight {lib_weight!r}: finite float >= 0")
    fl = _parse_finite_float(lib_floor, "lib_floor")
    if not (0.0 <= fl <= 1.0):
        raise ValueError(f"lib_floor {lib_floor!r}: finite float in [0, 1]")
    ma = _parse_finite_float(multi_adduct_bonus, "multi_adduct_bonus")
    if ma < 0.0:
        raise ValueError(f"multi_adduct_bonus {multi_adduct_bonus!r}: finite float >= 0")
    s = np.asarray(sim, np.float64)
    ok = np.isfinite(s) & (s > fl)
    bonus = np.where(ok, w * np.maximum(0.0, np.where(ok, s - fl, 0.0)), 0.0)
    if n_adducts is not None and ma != 0.0:
        na = np.asarray(n_adducts, np.int64)
        bonus = bonus + np.where(ok & (na > 1), ma * np.maximum(0, na - 1), 0.0)
    return bonus


def order(mol, score, formula_rank, library=None, cutoff: float | np.ndarray = CUTOFF, shortlisted=None, first=None,
          library_tie_band: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """(the rows in the stage's order: by molecule code, then the rule; promoted per row). `library` is the library
    cosine per row, NaN where the candidate has no reference spectrum (or None: no library). `cutoff` is a scalar
    threshold (default CUTOFF) or an optional per-row float64 threshold array of length `len(mol)` (used by opt-in
    `e180_library_policy='high_gate'`). `shortlisted`, when given
    (bool per row), sets the shortlisted rows before every other row after the library hits, whatever their scores; the
    library hits keep their own order. `first`, when given (bool per row: the annotated candidates, ANNOTATED_FIRST_RULE),
    sets those rows before the others of their molecule after the library hits (and within the shortlisted rows and
    within the others when `shortlisted` is given too), whatever their scores. When `library_tie_band > 0`, promoted
    candidates within the same similarity band of width `library_tie_band` tie on library similarity and are ordered by
    `score` descending (0.0 keeps exact legacy ordering). The sort is stable: rows that tie on every key keep the
    candidates' order."""
    mol = np.asarray(mol, np.int64)
    n = len(mol)
    score = np.asarray(score, np.float64)
    lib = np.full(n, np.nan) if library is None else np.asarray(library, np.float64)
    cut_arr = np.asarray(cutoff, np.float64)
    if cut_arr.ndim > 0 and len(cut_arr) != n:
        raise ValueError(f"per-row cutoff length {len(cut_arr)} != len(mol) {n}")
    promoted = np.nan_to_num(lib, nan=-np.inf) >= cut_arr
    band = _parse_finite_float(library_tie_band, "library_tie_band")
    if band < 0.0:
        raise ValueError(f"library_tie_band {library_tie_band}: must be a finite value >= 0")
    if band > 0.0:
        if promoted.any():
            n_mol = int(mol.max()) + 1 if n else 0
            max_lib = np.full(n_mol, -np.inf)
            np.maximum.at(max_lib, mol[promoted], lib[promoted])
            tier = np.where(promoted, np.floor(np.maximum(0.0, max_lib[mol] - np.nan_to_num(lib, nan=0.0)) / band + 1e-12), 0.0)
            hit = -tier
        else:
            hit = np.zeros(n, np.float64)
    else:
        hit = np.where(promoted, lib, 0.0)
    rows = np.arange(n)
    keys = ((rows, np.asarray(formula_rank, np.int64), -score) + (() if first is None else (~np.asarray(first, bool),))
            + (() if shortlisted is None else (~np.asarray(shortlisted, bool),)) + (-hit, ~promoted, mol))
    perm = np.lexsort(keys)
    return perm, promoted
