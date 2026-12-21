"""The batch's own analogues (17 November 2026; pipeline/results/isomer_rank/batch_analogues.md): a second pass of the
ranking stage that lets the molecules of one run inform each other.

A test file is a batch of molecules from one laboratory's collection, and such collections hold series. When two queries
of the batch are spectral relatives, their answers tend to be structural relatives (measured on the evaluation datasets:
the record). The analogue term (analogue_term.py) reads relatives in the library; this term reads them in the batch,
whose structures are unknown: each relative is represented by its own first candidate under the stage's first pass.

  relatives   every pair of the run's molecules: the best entropy similarity over their spectra of one polarity
              (analogue.py's measure: peaks within TOL_DA directly or shifted by the precursor m/z difference, read below
              the precursor m/z minus LOSS_MIN, monomer singly charged adducts), neutral masses within WINDOW_DA, at least
              MIN_MATCHED matched peaks; ties of the similarity go to the smaller |shift|. Each molecule's N_RELATIVES
              best, best first (ties: the earlier molecule in the run's order). Each pair is measured once, the earlier
              molecule of the run's sorted ids as the query.
  first pass  the stage's score with every other scorer of the set (the term at 0), ordered as the stage orders it with
              the library off: each molecule's first SCOPE rows are the term's scope, and each molecule's first row is its
              first candidate.
  K(c)        for a candidate c of molecule A's scope: the mean of the POOL largest values over A's relatives B of
              s(A, B)^POWER * T(c, first candidate of B), T the Tanimoto of Morgan fingerprints (analogue.fingerprint,
              radius 2, 2,048 bits; 1 for the same competition key; 0 for a SMILES RDKit cannot read); fewer relatives
              than POOL: the mean of those there are.
  batch(c)    log((EPS + K(c)) / (EPS + the mean of K over the scope's readable candidates of c's formula)): a ratio
              against the formula's isomers, as ana with the equal centring.
  zero        outside the scope, for a candidate RDKit cannot read, and for every candidate of a molecule without a
              relative.

The stage adds ba * batch to the score of the scope's rows and orders again (combiner.py; the column `analogue` holds
an * ana + ba * batch). A molecule's place then depends on the other molecules of the run: the run is the batch. The
weight ba is fitted by the conditional log-likelihood of the answer among the shortlisted candidates of its formula,
every other weight held (pipeline/results/isomer_rank/scripts/batch_analogues.py).
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from pipeline.isomer_rank import analogue as A

SCOPE = 100
N_RELATIVES = 10
POOL = 3
POWER = 3
EPS = 0.05
MIN_MATCHED = A.MIN_MATCHED
WINDOW_DA = A.WINDOW_DA
ZERO_DA = A.ZERO_DA
RULE = ("batch = log((EPS + K) / (EPS + the mean of K over c's formula in the scope)), K(c) = the mean of the POOL largest values over the molecule's "
        "N_RELATIVES best relatives B in the run (the entropy similarity s over spectra of one polarity under a mass shift, neutral masses within "
        "WINDOW_DA, at least MIN_MATCHED matched peaks) of s^POWER * Tanimoto(c, B's first candidate under the first pass); the scope: each "
        "molecule's first SCOPE rows by the first pass's score, library off")


def _row(a, sp_off, mz, w, e, prec, mass, sign, start, tol, window, min_matched, ent_out, shift_out, pi, pj, pw, used_q, used_r):
    """The best entropy similarity (ties: the smaller |shift|) of molecule a against every later molecule, over their
    spectra (spectra of molecule m at start[m]:start[m+1]); written to ent_out[b] and shift_out[b] (-1 when no pair of
    spectra has min_matched matched peaks)."""
    n_mol = len(start) - 1
    for b in range(a + 1, n_mol):
        best_e, best_abs, best_shift = -1.0, 0.0, 0.0
        for q in range(start[a], start[a + 1]):
            for r in range(start[b], start[b + 1]):
                if sign[q] != sign[r] or abs(mass[q] - mass[r]) > window:
                    continue
                q0, q1, r0, r1 = sp_off[q], sp_off[q + 1], sp_off[r], sp_off[r + 1]
                c, ent, m = A._modified_cosine(mz[q0:q1], w[q0:q1], prec[q], e[q0:q1], mz[r0:r1], w[r0:r1], prec[r], e[r0:r1], tol, pi, pj, pw,
                                               used_q, used_r)
                if m < min_matched:
                    continue
                d = mass[q] - mass[r]
                if ent > best_e or (ent == best_e and abs(d) < best_abs):
                    best_e, best_abs, best_shift = ent, abs(d), d
        ent_out[b] = best_e
        shift_out[b] = best_shift


if A.COMPILED:
    from numba import njit
    _row = njit(nogil=True, cache=True)(_row)


def relatives(spectra: list[list[tuple]], n_relatives: int = N_RELATIVES, processes: int = 1) -> tuple[list[np.ndarray], list[np.ndarray], dict]:
    """Each molecule's best relatives among the others: `spectra` per molecule (in the run's order) its
    analogue.query_spectra. Returns per molecule (codes of its relatives, best first; their similarities) and counts."""
    n = len(spectra)
    mzs, ws, es, prec, mass, sign, start = [], [], [], [], [], [], [0]
    for specs in spectra:
        for mz, it, p, m, s in specs:
            x = np.sqrt(it)
            mzs.append(mz)
            ws.append(x / np.sqrt(x @ x))
            es.append(A._entropy_weights(it))
            prec.append(p)
            mass.append(m)
            sign.append(s)
        start.append(len(mzs))
    lens = np.array([len(x) for x in mzs], np.int64)
    sp_off = np.r_[0, np.cumsum(lens)].astype(np.int64)
    flat = (np.concatenate(mzs) if mzs else np.zeros(0), np.concatenate(ws) if ws else np.zeros(0), np.concatenate(es) if es else np.zeros(0))
    prec, mass, sign, start = np.array(prec, np.float64), np.array(mass, np.float64), np.array(sign, np.int64), np.array(start, np.int64)
    longest = int(lens.max()) if len(lens) else 1
    ent = np.full((n, n), -1.0)
    shift = np.zeros((n, n))

    def one(a):
        size = 2 * longest * longest
        _row(a, sp_off, flat[0], flat[1], flat[2], prec, mass, sign, start, A.TOL_DA, WINDOW_DA, MIN_MATCHED, ent[a], shift[a],
             np.empty(size, np.int64), np.empty(size, np.int64), np.empty(size, np.float64), np.zeros(longest, np.bool_), np.zeros(longest, np.bool_))

    if processes > 1 and n > 1:
        with ThreadPoolExecutor(processes) as ex:
            list(ex.map(one, range(n)))
    else:
        for a in range(n):
            one(a)
    iu = np.triu_indices(n, 1)
    ent[(iu[1], iu[0])] = ent[iu]
    codes, sims = [], []
    for a in range(n):
        row = ent[a]
        ok = np.flatnonzero(row >= 0)
        o = ok[np.lexsort((ok, -row[ok]))][:n_relatives]
        codes.append(o)
        sims.append(row[o])
    pairs = int((ent[iu] >= 0).sum())
    return codes, sims, {"pairs_measured": int(len(iu[0])), "pairs_with_matched_peaks": pairs,
                         "molecules_with_a_relative_at_0.5": int(sum(bool(len(s) and s[0] >= 0.5) for s in sims))}


def molecule_term(fps: np.ndarray, valid: np.ndarray, keys: np.ndarray, formula_key: np.ndarray, rel_fps: list[np.ndarray], rel_keys: list,
                  sims: np.ndarray, eps: float = EPS) -> np.ndarray:
    """batch of one molecule's scope candidates (`fps` packed fingerprints, `valid` readable, `keys`, `formula_key`)
    given its relatives' first candidates (`rel_fps` each (N_FP_BYTES,), None when unreadable; `rel_keys`) and
    similarities `sims`."""
    n = len(fps)
    out = np.zeros(n)
    if n == 0 or len(rel_fps) == 0 or not valid.any():
        return out
    ok = np.array([f is not None for f in rel_fps], bool)  # an unreadable first candidate: a relative with T = 0
    R = np.stack([f if f is not None else np.zeros(A.N_FP_BYTES, np.uint8) for f in rel_fps])
    T = A.tanimoto(fps, R)
    T = np.where(np.asarray(keys, object)[:, None] == np.asarray(rel_keys, object)[None, :], 1.0, T)
    T[~valid] = 0.0
    T[:, ~ok] = 0.0
    V = T * (np.asarray(sims, np.float64) ** POWER)[None, :]
    K = -np.sort(-V, axis=1)[:, :POOL].mean(1)
    fk = np.asarray(formula_key)
    for k in np.unique(fk):
        v = np.flatnonzero((fk == k) & valid)
        if len(v):
            out[v] = np.log(eps + K[v]) - np.log(eps + K[v].mean())
    return out


def terms(perm: np.ndarray, mol: np.ndarray, n_mol: int, keys: np.ndarray, formula_key: np.ndarray, smiles_of, spectra: list[list[tuple]],
          scope: int = SCOPE, eps: float = EPS, processes: int = 1, log=print) -> tuple[np.ndarray, dict]:
    """The scorer batch: one value per row (zero outside the scope) and the record. `perm` is the first pass's order of
    the rows (combiner.order with the library off: each molecule's rows together, best first), `mol` each row's
    molecule code, `smiles_of(rows)` the SMILES of the given sorted rows, `spectra` each molecule's
    analogue.query_spectra."""
    t0 = time.time()
    codes, sims, counts = relatives(spectra, processes=processes)
    t1 = time.time()
    pm = mol[perm]
    starts = np.searchsorted(pm, np.arange(n_mol + 1))
    rank = np.arange(len(perm)) - starts[pm]
    in_scope = perm[rank < scope]
    o = np.argsort(in_scope, kind="stable")
    smiles = np.empty(len(in_scope), object)
    smiles[o] = smiles_of(in_scope[o])
    fp_of = {s: A.fingerprint(s) for s in set(smiles)}
    keys = np.asarray(keys, object)
    scope_mol = mol[in_scope]
    bounds = np.searchsorted(scope_mol, np.arange(n_mol + 1))  # in_scope keeps the order of perm: molecule by molecule
    first_fp, first_key = [None] * n_mol, [None] * n_mol
    for m in range(n_mol):
        if bounds[m + 1] > bounds[m]:
            first_fp[m] = fp_of[smiles[bounds[m]]]
            first_key[m] = keys[in_scope[bounds[m]]]
    out = np.zeros(len(mol))
    with_term = 0
    for m in range(n_mol):
        lo, hi = bounds[m], bounds[m + 1]
        if hi == lo or len(codes[m]) == 0:
            continue
        rows = in_scope[lo:hi]
        f = [fp_of[s] for s in smiles[lo:hi]]
        valid = np.array([x is not None for x in f], bool)
        fps = np.stack([x if x is not None else np.zeros(A.N_FP_BYTES, np.uint8) for x in f])
        rel = [b for b in codes[m] if first_key[b] is not None]  # a relative without a candidate is left out
        if not rel:
            continue
        s = np.array([sims[m][list(codes[m]).index(b)] for b in rel])
        out[rows] = molecule_term(fps, valid, keys[rows], np.asarray(formula_key)[rows], [first_fp[b] for b in rel], [first_key[b] for b in rel], s, eps)
        with_term += bool(np.any(out[rows] != 0))
    info = {"rule": RULE, "scope": scope, "relatives": N_RELATIVES, "pool": POOL, "power": POWER, "eps": eps, "window_da": WINDOW_DA,
            "min_matched": MIN_MATCHED, "molecules": n_mol, "molecules_with_a_term": int(with_term), **counts,
            "seconds": {"relatives": round(t1 - t0, 1), "terms": round(time.time() - t1, 1)}}
    log(f"  batch relatives: {counts['pairs_with_matched_peaks']:,} of {counts['pairs_measured']:,} pairs of molecules with {MIN_MATCHED} matched peaks, "
        f"{counts['molecules_with_a_relative_at_0.5']:,} of {n_mol:,} molecules with a relative at 0.5 ({info['seconds']['relatives']} s); terms of "
        f"{with_term:,} molecules ({info['seconds']['terms']} s)")
    return out, info
