"""Reference library matching, hide-list loading, and synthetic `e180` gating for `isomer_rank`.

Zero imports from `pipeline.results.*` — safe for offline Kaggle `code.zip`.
"""
from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from pipeline.formula_rank.stage import sha256
from pipeline.isomer_rank import score
from pipeline.isomer_rank.cosine import (
    BELOW_PRECURSOR,
    COMPILED,
    SLACK,
    TOL_DA,
    _effective_precursors,
    _prefix_below,
    fragment_pair_cosines,
    njit,
    pair_cosines,
    pair_entropy_similarities,
    pair_matched_peaks,
    prange,
)
from pipeline.isomer_rank.reference import Reference

DEFAULT_LIGHT_PRECURSOR_MZ = 350.0


@njit(cache=True)
def _linear_fragment_cosine(am, ai, ap, bm, bi, bp, tol, below_precursor):
    """Precursor-stripped unweighted (linear-intensity) fragment cosine with greedy 1-to-1 peak matching."""
    na = _prefix_below(am, ap, below_precursor)
    nb = _prefix_below(bm, bp, below_precursor)
    if na == 0 or nb == 0:
        return 0.0
    am = am[:na]
    bm = bm[:nb]
    a_sq = 0.0
    for i in range(na):
        v = ai[i]
        if np.isfinite(v) and v > 0.0:
            a_sq += v * v
    b_sq = 0.0
    for j in range(nb):
        v = bi[j]
        if np.isfinite(v) and v > 0.0:
            b_sq += v * v
    denom = np.sqrt(a_sq) * np.sqrt(b_sq)
    if not np.isfinite(denom) or denom <= 0.0:
        return 0.0
    n = 0
    j0 = 0
    for i in range(na):
        while j0 < nb and bm[j0] < am[i] - tol - SLACK:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= am[i] + tol + SLACK:
            if abs(am[i] - bm[j]) <= tol and np.isfinite(ai[i]) and ai[i] > 0.0 and np.isfinite(bi[j]) and bi[j] > 0.0:
                n += 1
            j += 1
    if n == 0:
        return 0.0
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
            if abs(am[i] - bm[j]) <= tol and np.isfinite(ai[i]) and ai[i] > 0.0 and np.isfinite(bi[j]) and bi[j] > 0.0:
                pi[k] = i
                pj[k] = j
                w[k] = ai[i] * bi[j]
                k += 1
            j += 1
    order = np.argsort(-w, kind="mergesort")
    used_a = np.zeros(na, np.bool_)
    used_b = np.zeros(nb, np.bool_)
    dot = 0.0
    for t in range(n):
        p = order[t]
        if used_a[pi[p]] or used_b[pj[p]]:
            continue
        used_a[pi[p]] = True
        used_b[pj[p]] = True
        dot += w[p]
    val = dot / denom
    if val < 0.0:
        return 0.0
    if val > 1.0:
        return 1.0
    return val


@njit(parallel=True, cache=True)
def _linear_fragment_pair_cosines(q, r, qmz, qit, qoff, qprec, rmz, rit, roff, rprec, tol, below_precursor, min_precursor):
    out = np.empty(q.shape[0], np.float64)
    for p in prange(q.shape[0]):
        a, b = q[p], r[p]
        ap, bp = _effective_precursors(qprec[a], rprec[b], min_precursor)
        out[p] = _linear_fragment_cosine(
            qmz[qoff[a]:qoff[a + 1]], qit[qoff[a]:qoff[a + 1]], ap,
            rmz[roff[b]:roff[b + 1]], rit[roff[b]:roff[b + 1]], bp,
            tol, below_precursor,
        )
    return out


def linear_fragment_pair_cosines(
    q,
    r,
    qmz,
    qit,
    qoff,
    qprec,
    rmz,
    rit,
    roff,
    rprec,
    tol: float = TOL_DA,
    below_precursor: float = BELOW_PRECURSOR,
    min_precursor: bool = False,
) -> np.ndarray:
    """(n,) float64: precursor-stripped unweighted linear fragment cosines for pairs `(q[k], r[k])`."""
    if len(q) == 0:
        return np.zeros(0, np.float64)
    return _linear_fragment_pair_cosines(
        np.asarray(q, np.int64), np.asarray(r, np.int64),
        np.asarray(qmz), np.asarray(qit), np.asarray(qoff), np.asarray(qprec, np.float64),
        np.asarray(rmz), np.asarray(rit), np.asarray(roff), np.asarray(rprec, np.float64),
        float(tol), float(below_precursor), bool(min_precursor),
    )


def effective_library_cutoff(
    base_cutoff: float,
    mol: np.ndarray,
    spectra: dict,
    *,
    e180_mask: np.ndarray | None = None,
    e180_high_gate_cutoff: float = 0.90,
    light_cutoff: float | None = None,
    light_precursor_mz: float = DEFAULT_LIGHT_PRECURSOR_MZ,
) -> np.ndarray:
    """Compute per-candidate promotion cutoff combining `base_cutoff`, optional light-precursor cutoff, and `e180` high_gate."""
    n = len(mol)
    eff = np.full(n, float(base_cutoff), dtype=np.float64)
    if light_cutoff is not None and n > 0 and "precursor_mz" in spectra and len(spectra["mol"]) > 0:
        smol = np.asarray(spectra["mol"], dtype=np.int64)
        qprec = np.asarray(spectra["precursor_mz"], dtype=np.float64)
        n_mol = int(max(int(mol.max()), int(smol.max()))) + 1
        mol_min_prec = np.full(n_mol, np.inf, dtype=np.float64)
        valid = np.isfinite(qprec) & (qprec > 0.0)
        if valid.any():
            np.fmin.at(mol_min_prec, smol[valid], qprec[valid])
        row_light = mol_min_prec[mol] <= float(light_precursor_mz)
        eff = np.where(row_light, np.maximum(eff, float(light_cutoff)), eff)
    if e180_mask is not None and n > 0:
        eff = np.where(np.asarray(e180_mask, dtype=bool), np.maximum(float(e180_high_gate_cutoff), eff), eff)
    return eff

LIBRARY_MODES = ("legacy", "fragment_max", "continuous")
LIBRARY_METRICS = ("cosine", "entropy", "hybrid")
LIBRARY_PROMOTION_GUARDS = ("none", "a4b_dem_b2_s25_t95")
PROMO_GUARD_SPECS: dict[str, dict[str, float]] = {
    "a4b_dem_b2_s25_t95": {"base_bonus": 2.0, "slope": 25.0, "lock_cutoff": 0.95},
}
E180_LIBRARY_POLICIES = ("off", "exclude", "high_gate")
COMPATIBLE_ADDUCTS = {  # opt-in cross-adduct reference fallback for precursor-stripped fragment matching
    "[M+NH4]+": "[M+H]+",
    "[M-H2O+H]+": "[M+H]+",
    "[M+CH2O2-H]-": "[M-H]-",
}


def read_hide(path, molecules: list[str], ref: Reference) -> tuple[np.ndarray, dict]:
    """The hide file as sorted codes molecule * ref.n + reference spectrum, and its counts."""
    h = pq.read_table(path, columns=["molecule_id", "observation_key"]).to_pandas()
    pos = {m: i for i, m in enumerate(molecules)}
    known = h.molecule_id.isin(pos)
    h = h[known]
    rows = ref.spectra_of_observation_keys(h.observation_key.tolist())
    codes = np.unique(h.molecule_id.map(pos).to_numpy(np.int64)[rows >= 0] * ref.n + rows[rows >= 0])
    return codes, {
        "path": str(path),
        "sha256": sha256(path),
        "rows": int(len(known)),
        "rows_of_other_molecules": int((~known).sum()),
        "molecules": int(h.molecule_id.nunique()),
        "observation_keys_not_in_the_reference": int((rows < 0).sum()),
        "pairs_hidden": int(len(codes)),
    }


def library_cosines(
    ref: Reference,
    mol: np.ndarray,
    key_index: np.ndarray,
    spectra: dict,
    hidden: np.ndarray | None,
    log=print,
    visible: np.ndarray | None = None,
    combine: str = "mean",
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Per candidate (rows of `mol`, `key_index`): the library cosine (NaN without a visible reference under one of its
    molecule's query adducts) and the number of query spectra it was read over; and the counts and seconds."""
    if combine not in ("mean", "max"):
        raise ValueError(f"combine {combine!r}: mean or max")
    t0 = time.time()
    n = len(mol)
    lib = np.full(n, np.nan)
    n_spec = np.zeros(n, np.int32)
    cand = np.flatnonzero(key_index >= 0)
    counts = {"candidates_with_a_reference_key": int(len(cand))}
    smol = spectra["mol"]
    order = np.argsort(smol, kind="stable")
    n_mol = int(max(mol.max() if n else -1, smol.max() if len(smol) else -1)) + 1
    per = np.bincount(smol, minlength=n_mol)
    first = np.r_[0, np.cumsum(per)][:-1]
    acode = np.array([ref.adduct_code.get(a, -1) for a in spectra["adduct"]], np.int64)
    k = per[mol[cand]]
    item_cand = np.repeat(cand, k)
    item_spec = order[np.repeat(first[mol[cand]], k) + (np.arange(int(k.sum())) - np.repeat(np.cumsum(k) - k, k))]
    start, stop = ref.groups(key_index[item_cand], acode[item_spec])
    has = stop > start
    item_cand, item_spec, start, stop = item_cand[has], item_spec[has], start[has], stop[has]
    counts["candidate_spectrum_pairs_with_a_reference_under_the_adduct"] = int(len(item_cand))
    m = stop - start
    pair_item = np.repeat(np.arange(len(item_cand)), m)
    pair_ref = np.repeat(start, m) + (np.arange(int(m.sum())) - np.repeat(np.cumsum(m) - m, m))
    counts["reference_pairs"] = int(len(pair_ref))
    if hidden is not None and len(pair_ref):
        shown = ~np.isin(mol[item_cand[pair_item]] * ref.n + pair_ref, hidden)
        counts["reference_pairs_hidden"] = int((~shown).sum())
        pair_item, pair_ref = pair_item[shown], pair_ref[shown]
    if visible is not None and len(pair_ref):
        shown = np.asarray(visible, bool)[pair_ref]
        counts["reference_pairs_hidden_from_every_molecule"] = int((~shown).sum())
        pair_item, pair_ref = pair_item[shown], pair_ref[shown]
    t1 = time.time()
    cos = pair_cosines(
        item_spec[pair_item],
        pair_ref,
        spectra["mz"],
        spectra["it"],
        spectra["off"],
        ref.peak_mz,
        ref.peak_intensity,
        ref.spectrum_peak_starts,
        TOL_DA,
    )
    t2 = time.time()
    counts["cosines_computed"] = int(len(cos))
    if len(cos):
        seg = np.flatnonzero(np.r_[True, pair_item[1:] != pair_item[:-1]])
        items = pair_item[seg]
        best = np.maximum.reduceat(cos, seg)
        c = item_cand[items]
        total = np.bincount(c, weights=best, minlength=n)
        cnt = np.bincount(c, minlength=n)
        got = cnt > 0
        lib[got] = total[got] / cnt[got]
        n_spec[got] = cnt[got]
        if combine == "max":
            top = np.full(n, -np.inf)
            np.maximum.at(top, c, best)
            lib[got] = top[got]
    counts["candidates_with_a_library_cosine"] = int(np.isfinite(lib).sum())
    timing = {"pairs": round(t1 - t0, 2), "cosines": round(t2 - t1, 2), "reduce": round(time.time() - t2, 2)}
    log(
        f"  library: {counts['candidates_with_a_reference_key']:,} candidates with a reference key, {counts['cosines_computed']:,} cosines "
        f"({timing['cosines']} s{'' if COMPILED else ', numba missing: in Python'}), {counts['candidates_with_a_library_cosine']:,} candidates with a library cosine"
    )
    return lib, n_spec, {"counts": counts, "timing_s": timing}


def _pair_metric(
    q,
    r,
    qmz,
    qit,
    qoff,
    qprec,
    rmz,
    rit,
    roff,
    rprec,
    metric: str,
    below_precursor: float,
    min_precursor: bool,
    min_matched_peaks: int | np.ndarray,
    min_linear_cosine: float = 0.0,
) -> np.ndarray:
    """Compute precursor-stripped pair similarities (`cosine`, `entropy`, or `hybrid`) with coverage-aware shrinkage
    when `min_matched_peaks > 1` (scalar int or per-pair int array) and optional dual-metric linear-cosine floor."""
    if len(q) == 0:
        return np.zeros(0, np.float64)
    if metric == "cosine":
        sim = fragment_pair_cosines(q, r, qmz, qit, qoff, qprec, rmz, rit, roff, rprec, TOL_DA, below_precursor, min_precursor)
    elif metric == "entropy":
        sim = pair_entropy_similarities(q, r, qmz, qit, qoff, qprec, rmz, rit, roff, rprec, TOL_DA, below_precursor, min_precursor)
    elif metric == "hybrid":
        c = fragment_pair_cosines(q, r, qmz, qit, qoff, qprec, rmz, rit, roff, rprec, TOL_DA, below_precursor, min_precursor)
        e = pair_entropy_similarities(q, r, qmz, qit, qoff, qprec, rmz, rit, roff, rprec, TOL_DA, below_precursor, min_precursor)
        sim = 0.5 * (c + e)
    else:
        raise ValueError(f"library metric {metric!r}: one of {LIBRARY_METRICS}")
    mm = np.asarray(min_matched_peaks)
    if (mm.ndim == 0 and int(mm) > 1) or (mm.ndim > 0 and len(mm) > 0 and int(mm.max()) > 1):
        mp = pair_matched_peaks(q, r, qmz, qit, qoff, qprec, rmz, rit, roff, rprec, TOL_DA, below_precursor, min_precursor)
        if mm.ndim == 0:
            sim = np.where(mp >= int(mm), sim, sim * (mp / float(int(mm))))
        else:
            sim = np.where((mm <= 1) | (mp >= mm), sim, sim * (mp / np.maximum(mm.astype(np.float64), 1.0)))
    mlc = float(min_linear_cosine)
    if mlc > 0.0:
        lcos = linear_fragment_pair_cosines(q, r, qmz, qit, qoff, qprec, rmz, rit, roff, rprec, TOL_DA, below_precursor, min_precursor)
        sim = np.where(lcos >= mlc, sim, 0.0)
    return sim


def _adduct_polarities(adducts) -> np.ndarray:
    """Map adduct strings to +1 (positive), -1 (negative), or 0 (unknown)."""
    out = np.zeros(len(adducts), dtype=np.int8)
    for i, a in enumerate(adducts):
        s = str(a).strip() if a is not None else ""
        if s.endswith("+"):
            out[i] = 1
        elif s.endswith("-"):
            out[i] = -1
    return out


def library_matches(
    ref: Reference,
    mol: np.ndarray,
    key_index: np.ndarray,
    spectra: dict,
    hidden: np.ndarray | None,
    log=print,
    visible: np.ndarray | None = None,
    metric: str = "entropy",
    cross_adduct: bool = True,
    below_precursor: float = BELOW_PRECURSOR,
    min_matched_peaks: int = 2,
    adduct_floor: float = score.LIB_FLOOR,
    exact_out: dict | None = None,
    per_candidate_min_matched: np.ndarray | None = None,
    polarity_blend: float = 1.0,
    min_linear_cosine: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Opt-in precursor-stripped, coverage-aware library matching for `library_mode` in (`fragment_max`, `continuous`)."""
    if metric not in LIBRARY_METRICS:
        raise ValueError(f"library metric {metric!r}: one of {LIBRARY_METRICS}")
    if isinstance(polarity_blend, (bool, np.bool_)) or not np.isfinite(float(polarity_blend)) or not (0.0 <= float(polarity_blend) <= 1.0):
        raise ValueError(f"polarity_blend {polarity_blend!r}: finite float in [0, 1]")
    if isinstance(min_linear_cosine, (bool, np.bool_)) or not np.isfinite(float(min_linear_cosine)) or not (0.0 <= float(min_linear_cosine) <= 1.0):
        raise ValueError(f"min_linear_cosine {min_linear_cosine!r}: finite float in [0, 1]")
    pb = float(polarity_blend)
    mlc = float(min_linear_cosine)
    t0 = time.time()
    n = len(mol)
    lib = np.full(n, np.nan)
    n_spec = np.zeros(n, np.int32)
    n_adducts = np.zeros(n, np.int32)
    cand = np.flatnonzero(key_index >= 0)
    counts = {"candidates_with_a_reference_key": int(len(cand)), "exact_reference_pairs": 0, "cross_adduct_reference_pairs": 0}
    smol = spectra["mol"]
    n_qspec = len(smol)
    qprec = np.asarray(spectra["precursor_mz"], np.float64) if "precursor_mz" in spectra else np.full(n_qspec, np.nan, np.float64)
    order = np.argsort(smol, kind="stable")
    n_mol = int(max(mol.max() if n else -1, smol.max() if n_qspec else -1)) + 1
    per = np.bincount(smol, minlength=n_mol)
    first = np.r_[0, np.cumsum(per)][:-1]
    acode = np.array([ref.adduct_code.get(a, -1) for a in spectra["adduct"]], np.int64)
    k = per[mol[cand]]
    base_cand = np.repeat(cand, k)
    base_spec = order[np.repeat(first[mol[cand]], k) + (np.arange(int(k.sum())) - np.repeat(np.cumsum(k) - k, k))]

    def expand_groups(ic, ispec, ref_acodes):
        start, stop = ref.groups(key_index[ic], ref_acodes)
        has = stop > start
        ic, ispec, start, stop = ic[has], ispec[has], start[has], stop[has]
        m = stop - start
        if len(m) == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64), 0, 0, 0
        pi = np.repeat(np.arange(len(ic)), m)
        pr = np.repeat(start, m) + (np.arange(int(m.sum())) - np.repeat(np.cumsum(m) - m, m))
        raw_n = int(len(pr))
        pc_arr, ps_arr = ic[pi], ispec[pi]
        n_hidden, n_vis_hidden = 0, 0
        if hidden is not None and len(pr):
            shown = ~np.isin(mol[pc_arr] * ref.n + pr, hidden)
            n_hidden = int((~shown).sum())
            pc_arr, ps_arr, pr = pc_arr[shown], ps_arr[shown], pr[shown]
        if visible is not None and len(pr):
            shown = np.asarray(visible, bool)[pr]
            n_vis_hidden = int((~shown).sum())
            pc_arr, ps_arr, pr = pc_arr[shown], ps_arr[shown], pr[shown]
        return pc_arr, ps_arr, pr, raw_n, n_hidden, n_vis_hidden

    ec, es, er, raw_e, hid_e, vhid_e = expand_groups(base_cand, base_spec, acode[base_spec])
    counts["exact_reference_pairs"] = raw_e
    raw_c, hid_c, vhid_c = 0, 0, 0
    if cross_adduct and len(base_spec):
        compat = np.array([ref.adduct_code.get(COMPATIBLE_ADDUCTS.get(a, ""), -1) for a in spectra["adduct"]], np.int64)
        cc, cs, cr, raw_c, hid_c, vhid_c = expand_groups(base_cand, base_spec, compat[base_spec])
    else:
        cc, cs, cr = np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64)
    counts["cross_adduct_reference_pairs"] = raw_c
    counts["reference_pairs"] = int(raw_e + raw_c)
    if hidden is not None:
        counts["reference_pairs_hidden"] = int(hid_e + hid_c)
    if visible is not None:
        counts["reference_pairs_hidden_from_every_molecule"] = int(vhid_e + vhid_c)

    t1 = time.time()
    mm_e = per_candidate_min_matched[ec] if per_candidate_min_matched is not None else min_matched_peaks
    mm_c = per_candidate_min_matched[cc] if per_candidate_min_matched is not None else min_matched_peaks
    sim_e = _pair_metric(
        es, er, spectra["mz"], spectra["it"], spectra["off"], qprec,
        ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts, ref.spectrum_precursor_mz,
        metric, below_precursor, False, mm_e, min_linear_cosine=mlc,
    )
    sim_c = _pair_metric(
        cs, cr, spectra["mz"], spectra["it"], spectra["off"], qprec,
        ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts, ref.spectrum_precursor_mz,
        metric, below_precursor, True, mm_c, min_linear_cosine=mlc,
    )
    if mlc > 0.0:
        counts["min_linear_cosine"] = mlc
    t2 = time.time()
    if exact_out is not None:
        lib_exact = np.full(n, np.nan)
        if len(sim_e):
            top_e = np.full(n, -np.inf)
            np.fmax.at(top_e, ec, sim_e)
            got_e = np.isfinite(top_e)
            lib_exact[got_e] = top_e[got_e]
        exact_out["exact"] = lib_exact
    all_c = np.concatenate([ec, cc]) if len(cr) else ec
    all_s = np.concatenate([es, cs]) if len(cr) else es
    all_sim = np.concatenate([sim_e, sim_c]) if len(cr) else sim_e
    counts["cosines_computed"] = int(len(all_sim))
    if len(all_sim):
        top = np.full(n, -np.inf)
        np.fmax.at(top, all_c, all_sim)
        if pb < 1.0:
            q_pol = _adduct_polarities(spectra["adduct"])
            p_pol = q_pol[all_s]
            pos_m = p_pol == 1
            neg_m = p_pol == -1
            unk_m = p_pol == 0
            top_pos = np.full(n, -np.inf)
            top_neg = np.full(n, -np.inf)
            top_unk = np.full(n, -np.inf)
            if pos_m.any():
                np.fmax.at(top_pos, all_c[pos_m], all_sim[pos_m])
            if neg_m.any():
                np.fmax.at(top_neg, all_c[neg_m], all_sim[neg_m])
            if unk_m.any():
                np.fmax.at(top_unk, all_c[unk_m], all_sim[unk_m])
            has_both = np.isfinite(top_pos) & np.isfinite(top_neg)
            if has_both.any():
                sp = np.where(has_both, top_pos, 0.0)
                sn = np.where(has_both, top_neg, 0.0)
                blended = pb * np.maximum(sp, sn) + (1.0 - pb) * np.minimum(sp, sn)
                top = np.where(has_both, np.fmax(blended, top_unk), top)
            counts["polarity_blend"] = pb
            counts["candidates_polarity_blended"] = int(has_both.sum())
        got = np.isfinite(top)
        lib[got] = top[got]
        cs_codes = np.unique(all_c * max(n_qspec, 1) + all_s)
        n_spec[:] = np.bincount(cs_codes // max(n_qspec, 1), minlength=n).astype(np.int32)
        above = all_sim > float(adduct_floor)
        if above.any():
            uniq_add = {a: i for i, a in enumerate(sorted(set(spectra["adduct"])))}
            q_aid = np.array([uniq_add[a] for a in spectra["adduct"]], np.int64)
            na_dim = max(len(uniq_add), 1)
            ca_codes = np.unique(all_c[above] * na_dim + q_aid[all_s[above]])
            n_adducts[:] = np.bincount(ca_codes // na_dim, minlength=n).astype(np.int32)
    counts["candidates_with_a_library_cosine"] = int(np.isfinite(lib).sum())
    timing = {"pairs": round(t1 - t0, 2), "cosines": round(t2 - t1, 2), "reduce": round(time.time() - t2, 2)}
    log(
        f"  library ({metric}, max, cross_adduct={cross_adduct}): {counts['candidates_with_a_reference_key']:,} candidates with a reference key, "
        f"{counts['cosines_computed']:,} pairs ({timing['cosines']} s), {counts['candidates_with_a_library_cosine']:,} candidates with a library match"
    )
    return lib, n_spec, n_adducts, {"counts": counts, "timing_s": timing}


def validate_library_promotion_guard(
    library_promotion_guard: str | None,
    *,
    library_mode: str = "fragment_max",
) -> str | None:
    """Validate optional neural-guarded library promotion policy; normalizes None/'none' to None."""
    if library_promotion_guard is None:
        return None
    if isinstance(library_promotion_guard, (bool, np.bool_)) or not isinstance(library_promotion_guard, str):
        raise ValueError(f"library_promotion_guard {library_promotion_guard!r}: one of {LIBRARY_PROMOTION_GUARDS} or None")
    g = library_promotion_guard.strip()
    if g not in LIBRARY_PROMOTION_GUARDS:
        raise ValueError(f"library_promotion_guard {library_promotion_guard!r}: one of {LIBRARY_PROMOTION_GUARDS} or None")
    if g == "none":
        return None
    if library_mode != "fragment_max":
        raise ValueError(f"library_promotion_guard {g!r} applies only when library_mode='fragment_max' (got {library_mode!r})")
    return g


def order_with_promotion_guard(
    mol,
    total_score,
    formula_rank,
    library=None,
    cutoff: float | np.ndarray = score.CUTOFF,
    *,
    shortlisted=None,
    first=None,
    library_tie_band: float = 0.0,
    library_promotion_guard: str | None = None,
    telemetry_out: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Order candidates per molecule with optional neural-guarded library promotion (`A4B_dem_b2.0_s25_t95`).

    When `library_promotion_guard` is None/'none' or `library` is None, delegates directly to `score.order`
    with 100% bit-exact OFF parity.

    Under `a4b_dem_b2_s25_t95`:
      - Non-promoted candidates (`lib < cut`): 100% unchanged (0% prior shrinkage).
      - High-confidence hits (`lib >= 0.95`): remain hard-promoted above all non-locked candidates.
      - Borderline promoted hits (`cut <= lib < 0.95`): receive calibrated finite log-odds bonus
        `B(c) = 2.0 + 25.0 * (lib(c) - cut(c))` added to `total_score(c)` for ordering (original scores
        are never mutated).
      - `promoted` boolean flag is set True ONLY on hard-locked rows (`lib >= 0.95`) or on leading
        contiguous promoted-eligible rows at the top of a molecule's ranking, so overridden false
        promotions have `promoted=False` and unblock downstream `deep_reach`.
    """
    guard = validate_library_promotion_guard(library_promotion_guard, library_mode="fragment_max")
    if guard is None or library is None or len(mol) == 0:
        return score.order(
            mol, total_score, formula_rank, library, cutoff,
            shortlisted=shortlisted, first=first, library_tie_band=library_tie_band,
        )

    spec = PROMO_GUARD_SPECS[guard]
    b0 = float(spec["base_bonus"])
    b1 = float(spec["slope"])
    tau_lock = float(spec["lock_cutoff"])
    if b0 < 0.0 or b1 < 0.0:
        raise ValueError(f"promotion guard {guard!r} requires non-negative bonus weights")

    mol_arr = np.asarray(mol, np.int64)
    n = len(mol_arr)
    tot_arr = np.asarray(total_score, np.float64)
    tot_clean = np.nan_to_num(tot_arr, nan=-1e9)
    fr_arr = np.asarray(formula_rank, np.int64)
    lib_arr = np.asarray(library, np.float64)
    cut_arr = np.full(n, float(cutoff), np.float64) if np.ndim(cutoff) == 0 else np.asarray(cutoff, np.float64)
    if cut_arr.ndim > 0 and len(cut_arr) != n:
        raise ValueError(f"per-row cutoff length {len(cut_arr)} != len(mol) {n}")

    raw_prom = np.isfinite(lib_arr) & (lib_arr >= cut_arr)
    if not raw_prom.any():
        if telemetry_out is not None:
            telemetry_out.update({
                "guard": guard,
                "base_bonus": b0,
                "slope": b1,
                "lock_cutoff": tau_lock,
                "raw_promoted_candidates": 0,
                "raw_promoted_molecules": 0,
                "hard_locked_molecules": 0,
                "kept_promoted_molecules": 0,
                "overridden_molecules": 0,
                "reordered_rank1_molecules": 0,
            })
        return score.order(
            mol_arr, tot_arr, fr_arr, None, cut_arr,
            shortlisted=shortlisted, first=first, library_tie_band=0.0,
        )

    hard_mask = raw_prom & (lib_arr >= tau_lock)
    soft_mask = raw_prom & (~hard_mask)
    bonus = np.where(soft_mask, b0 + b1 * np.maximum(0.0, np.nan_to_num(lib_arr, nan=0.0) - cut_arr), 0.0)
    eff_score = np.where(soft_mask, tot_clean + bonus, tot_arr)
    hard_lib = np.where(hard_mask, lib_arr, np.nan)

    # Note: `first` (`annotated_first=True`, off by default) sorts annotated rows ahead of non-annotated rows
    # for non-locked (`cut <= lib < tau_lock`) candidates, matching non-promoted ordering semantics.
    perm, hard_prom = score.order(
        mol_arr, eff_score, fr_arr, hard_lib, cut_arr,
        shortlisted=shortlisted, first=first, library_tie_band=library_tie_band,
    )

    promoted = hard_prom.copy()
    pm = mol_arr[perm]
    starts = np.flatnonzero(np.r_[True, pm[1:] != pm[:-1]])
    ends = np.r_[starts[1:], n]

    n_raw_prom_mols = 0
    n_hard_mols = 0
    n_kept_soft_mols = 0
    n_overridden_mols = 0
    for a, b in zip(starts, ends):
        m_rows = perm[int(a):int(b)]
        if not bool(raw_prom[m_rows].any()):
            continue
        n_raw_prom_mols += 1
        if hard_prom[m_rows[0]]:
            n_hard_mols += 1
            continue
        if not raw_prom[m_rows[0]]:
            n_overridden_mols += 1
            continue
        n_kept_soft_mols += 1
        for r in m_rows:
            if raw_prom[r]:
                promoted[r] = True
            else:
                break

    if telemetry_out is not None:
        perm_leg, _ = score.order(
            mol_arr, tot_arr, fr_arr, lib_arr, cut_arr,
            shortlisted=shortlisted, first=first, library_tie_band=library_tie_band,
        )
        n_r1_changed = int(np.sum(perm[starts] != perm_leg[starts]))
        telemetry_out.update({
            "guard": guard,
            "base_bonus": b0,
            "slope": b1,
            "lock_cutoff": tau_lock,
            "raw_promoted_candidates": int(raw_prom.sum()),
            "raw_promoted_molecules": int(n_raw_prom_mols),
            "hard_locked_molecules": int(n_hard_mols),
            "kept_promoted_molecules": int(n_kept_soft_mols),
            "overridden_molecules": int(n_overridden_mols),
            "reordered_rank1_molecules": int(n_r1_changed),
        })
    return perm, promoted


def validate_library_options(
    *,
    reference,
    hide,
    library_mode: str,
    library_metric: str,
    library_min_matched: int,
    library_cutoff: float | None = None,
    library_light_cutoff: float | None = None,
    library_light_precursor_mz: float = DEFAULT_LIGHT_PRECURSOR_MZ,
    library_polarity_blend: float = 1.0,
    library_min_linear_cosine: float = 0.0,
    library_tie_band: float,
    library_promotion_guard: str | None = None,
    lib_weight: float,
    lib_floor: float,
    multi_adduct_bonus: float,
    e180_exclude_keys,
    e180_library_policy: str | None,
    e180_high_gate_cutoff: float,
    e180_high_gate_min_matched: int,
) -> dict[str, Any]:
    """Validate all reference-library and `e180` gating options upfront."""
    if isinstance(hide, (bool, np.bool_)):
        if bool(hide):
            raise ValueError("hide=True is invalid; pass None, False (nolib), or a hide file path")
        hide = None
    if hide is not None and reference is None:
        raise ValueError("a hide file names reference spectra; it needs the reference file")
    if library_mode not in LIBRARY_MODES:
        raise ValueError(f"library_mode {library_mode!r}: one of {LIBRARY_MODES}")
    if library_metric not in LIBRARY_METRICS:
        raise ValueError(f"library_metric {library_metric!r}: one of {LIBRARY_METRICS}")
    if isinstance(library_min_matched, (bool, np.bool_)) or not isinstance(library_min_matched, (int, np.integer)) or int(library_min_matched) < 0:
        raise ValueError(f"library_min_matched {library_min_matched!r}: integer >= 0")
    library_min_matched = int(library_min_matched)
    eff_lib_cutoff: float | None = None
    if library_cutoff is not None:
        if isinstance(library_cutoff, (bool, np.bool_)):
            raise ValueError(f"library_cutoff {library_cutoff!r}: finite float in [0, 1] or None")
        try:
            eff_lib_cutoff = float(library_cutoff)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"library_cutoff {library_cutoff!r}: finite float in [0, 1] or None") from exc
        if not np.isfinite(eff_lib_cutoff) or not (0.0 <= eff_lib_cutoff <= 1.0):
            raise ValueError(f"library_cutoff {library_cutoff!r}: finite float in [0, 1] or None")
        if library_mode == "continuous":
            raise ValueError("library_cutoff cannot be combined with library_mode='continuous'")
    if isinstance(library_polarity_blend, (bool, np.bool_)):
        raise ValueError(f"library_polarity_blend {library_polarity_blend!r}: finite float in [0, 1]")
    try:
        pol_blend_f = float(library_polarity_blend)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"library_polarity_blend {library_polarity_blend!r}: finite float in [0, 1]") from exc
    if not np.isfinite(pol_blend_f) or not (0.0 <= pol_blend_f <= 1.0):
        raise ValueError(f"library_polarity_blend {library_polarity_blend!r}: finite float in [0, 1]")
    if pol_blend_f != 1.0 and library_mode not in ("fragment_max", "continuous"):
        raise ValueError(f"library_polarity_blend {library_polarity_blend} applies only when library_mode in ('fragment_max', 'continuous') (got {library_mode!r})")
    eff_light_cutoff: float | None = None
    if library_light_cutoff is not None:
        if isinstance(library_light_cutoff, (bool, np.bool_)):
            raise ValueError(f"library_light_cutoff {library_light_cutoff!r}: finite float in [0, 1] or None")
        try:
            eff_light_cutoff = float(library_light_cutoff)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"library_light_cutoff {library_light_cutoff!r}: finite float in [0, 1] or None") from exc
        if not np.isfinite(eff_light_cutoff) or not (0.0 <= eff_light_cutoff <= 1.0):
            raise ValueError(f"library_light_cutoff {library_light_cutoff!r}: finite float in [0, 1] or None")
        if library_mode == "continuous":
            raise ValueError("library_light_cutoff cannot be combined with library_mode='continuous'")
    if isinstance(library_light_precursor_mz, (bool, np.bool_)):
        raise ValueError(f"library_light_precursor_mz {library_light_precursor_mz!r}: finite float > 0")
    try:
        light_prec_f = float(library_light_precursor_mz)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"library_light_precursor_mz {library_light_precursor_mz!r}: finite float > 0") from exc
    if not np.isfinite(light_prec_f) or light_prec_f <= 0.0:
        raise ValueError(f"library_light_precursor_mz {library_light_precursor_mz!r}: finite float > 0")
    if isinstance(library_min_linear_cosine, (bool, np.bool_)):
        raise ValueError(f"library_min_linear_cosine {library_min_linear_cosine!r}: finite float in [0, 1]")
    try:
        min_lcos_f = float(library_min_linear_cosine)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"library_min_linear_cosine {library_min_linear_cosine!r}: finite float in [0, 1]") from exc
    if not np.isfinite(min_lcos_f) or not (0.0 <= min_lcos_f <= 1.0):
        raise ValueError(f"library_min_linear_cosine {library_min_linear_cosine!r}: finite float in [0, 1]")
    if min_lcos_f > 0.0 and library_mode not in ("fragment_max", "continuous"):
        raise ValueError(f"library_min_linear_cosine {library_min_linear_cosine} applies only when library_mode in ('fragment_max', 'continuous') (got {library_mode!r})")
    if isinstance(library_tie_band, (bool, np.bool_)):
        raise ValueError(f"library_tie_band {library_tie_band!r}: must be a finite value >= 0")
    try:
        tie_band_f = float(library_tie_band)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"library_tie_band {library_tie_band!r}: must be a finite value >= 0") from exc
    if not np.isfinite(tie_band_f) or tie_band_f < 0.0:
        raise ValueError(f"library_tie_band {library_tie_band}: must be a finite value >= 0")
    if tie_band_f > 0.0 and library_mode != "fragment_max":
        raise ValueError(f"library_tie_band {library_tie_band} applies only when library_mode='fragment_max' (got {library_mode!r})")
    eff_promo_guard = validate_library_promotion_guard(library_promotion_guard, library_mode=library_mode)
    for _ln, _lv, _lo, _hi in (
        ("lib_weight", lib_weight, 0.0, float("inf")),
        ("lib_floor", lib_floor, 0.0, 1.0),
        ("multi_adduct_bonus", multi_adduct_bonus, 0.0, float("inf")),
    ):
        if isinstance(_lv, (bool, np.bool_)):
            raise ValueError(f"{_ln} {_lv!r}: finite float in [{_lo}, {_hi}]")
        try:
            _lf = float(_lv)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{_ln} {_lv!r}: finite float in [{_lo}, {_hi}]") from exc
        if not np.isfinite(_lf) or not (_lo <= _lf <= _hi):
            raise ValueError(f"{_ln} {_lv!r}: finite float in [{_lo}, {_hi}]")
    if library_mode != "continuous" and (
        float(lib_weight) != score.LIB_WEIGHT
        or float(lib_floor) != score.LIB_FLOOR
        or float(multi_adduct_bonus) != score.MULTI_ADDUCT_BONUS
    ):
        raise ValueError(f"lib_weight/lib_floor/multi_adduct_bonus apply only when library_mode='continuous' (got {library_mode!r})")

    if e180_library_policy is not None and e180_library_policy not in E180_LIBRARY_POLICIES:
        raise ValueError(f"e180_library_policy {e180_library_policy!r}: one of {E180_LIBRARY_POLICIES}")
    eff_e180_policy = (
        e180_library_policy
        if e180_library_policy is not None
        else ("exclude" if e180_exclude_keys is not None else "off")
    )
    if eff_e180_policy in ("exclude", "high_gate") and e180_exclude_keys is None:
        raise ValueError(f"e180_library_policy={eff_e180_policy!r} requires e180_exclude_keys")
    if eff_e180_policy != "off" and e180_exclude_keys is not None and not Path(e180_exclude_keys).is_file():
        raise FileNotFoundError(f"{e180_exclude_keys}: e180_exclude_keys file does not exist")
    if isinstance(e180_high_gate_cutoff, (bool, np.bool_)) or not np.isfinite(float(e180_high_gate_cutoff)) or not (0.0 <= float(e180_high_gate_cutoff) <= 1.0):
        raise ValueError(f"e180_high_gate_cutoff {e180_high_gate_cutoff!r}: finite float in [0, 1]")
    if isinstance(e180_high_gate_min_matched, (bool, np.bool_)) or not isinstance(e180_high_gate_min_matched, (int, np.integer)) or int(e180_high_gate_min_matched) < 0:
        raise ValueError(f"e180_high_gate_min_matched {e180_high_gate_min_matched!r}: integer >= 0")

    return {
        "library_min_matched": library_min_matched,
        "library_cutoff": eff_lib_cutoff,
        "library_light_cutoff": eff_light_cutoff,
        "library_light_precursor_mz": light_prec_f,
        "library_polarity_blend": pol_blend_f,
        "library_min_linear_cosine": min_lcos_f,
        "library_promotion_guard": eff_promo_guard,
        "eff_e180_policy": eff_e180_policy,
        "e180_high_gate_min_matched": int(e180_high_gate_min_matched),
    }


def apply_library_matching(
    *,
    reference,
    mol: np.ndarray,
    keys,
    molecules: list[str],
    spec: dict,
    hide,
    total_score: np.ndarray,
    library_mode: str,
    library_metric: str,
    library_cross_adduct: bool,
    library_min_matched: int,
    library_polarity_blend: float = 1.0,
    library_min_linear_cosine: float = 0.0,
    lib_weight: float,
    lib_floor: float,
    multi_adduct_bonus: float,
    e180_exclude_keys,
    eff_e180_policy: str,
    e180_high_gate_cutoff: float,
    e180_high_gate_min_matched: int,
    listnet_cfg: dict | None,
    log=print,
) -> dict[str, Any]:
    """Run reference library matching, hide filtering, `e180` gating, and optional continuous bonus."""
    n = len(mol)
    lib_info = None
    library = np.full(n, np.nan)
    lib_exact = np.full(n, np.nan)
    lib_spectra = np.zeros(n, np.int32)
    lib_adducts = np.zeros(n, np.int32)
    hide_info = None
    e180_info = None
    e180_mask: np.ndarray | None = None
    seconds: float | None = None
    out_score = total_score

    if reference is not None:
        t1 = time.time()
        ref = reference if isinstance(reference, Reference) else Reference(reference)
        t_open = time.time() - t1
        key_index = ref.key_index(keys)
        if eff_e180_policy != "off" and e180_exclude_keys is not None:
            excl_keys = score.load_excluded_keys(e180_exclude_keys)
            e180_mask = score.mask_excluded_keys(keys, excl_keys)
            n_excl_with_ref = int((e180_mask & (key_index >= 0)).sum())
            if eff_e180_policy == "exclude":
                key_index = np.where(e180_mask, -1, key_index)
            e180_info = {
                "policy": eff_e180_policy,
                "path": str(Path(e180_exclude_keys).resolve()),
                "sha256": sha256(Path(e180_exclude_keys)),
                "keys_loaded": int(len(excl_keys)),
                "candidates_matched_e180": n_excl_with_ref,
                "candidates_excluded": n_excl_with_ref if eff_e180_policy == "exclude" else 0,
                **({"high_gate_cutoff": float(e180_high_gate_cutoff), "high_gate_min_matched": int(e180_high_gate_min_matched)}
                   if eff_e180_policy == "high_gate" else {}),
            }
            if eff_e180_policy == "exclude":
                log(f"  e180 library filter (exclude): excluded {n_excl_with_ref:,} candidates matching {len(excl_keys):,} synthetic keys")
            else:
                log(
                    f"  e180 library filter (high_gate): gating {n_excl_with_ref:,} synthetic-only candidates at "
                    f"cutoff={float(e180_high_gate_cutoff):.2f}, min_matched={int(e180_high_gate_min_matched)}"
                )
        hidden = None
        if hide is not None:
            hidden, hide_info = read_hide(hide, molecules, ref)
        per_cand_mm = (
            np.where(e180_mask, max(int(e180_high_gate_min_matched), int(library_min_matched)), int(library_min_matched)).astype(np.int64)
            if (eff_e180_policy == "high_gate" and e180_mask is not None) else None
        )
        if listnet_cfg is not None:
            lp_cfg = listnet_cfg.get("library_promotion") or {}
            ln_metric = str(lp_cfg.get("metric", "entropy"))
            ln_cross = bool(lp_cfg.get("cross_adduct", True))
            ln_min_m = int(lp_cfg.get("min_matched_peaks", 2))
            exact_out: dict = {}
            library, lib_spectra, lib_adducts, lib_info = library_matches(
                ref, mol, key_index, spec, hidden, log, metric=ln_metric, cross_adduct=ln_cross,
                below_precursor=BELOW_PRECURSOR, min_matched_peaks=ln_min_m, adduct_floor=lib_floor,
                exact_out=exact_out, per_candidate_min_matched=per_cand_mm,
            )
            lib_exact = exact_out["exact"]
        elif library_mode == "legacy":
            library, lib_spectra, lib_info = library_cosines(ref, mol, key_index, spec, hidden, log)
        else:
            library, lib_spectra, lib_adducts, lib_info = library_matches(
                ref, mol, key_index, spec, hidden, log, metric=library_metric, cross_adduct=library_cross_adduct,
                below_precursor=BELOW_PRECURSOR, min_matched_peaks=library_min_matched, adduct_floor=lib_floor,
                per_candidate_min_matched=per_cand_mm, polarity_blend=library_polarity_blend,
                min_linear_cosine=library_min_linear_cosine,
            )
            if library_mode == "continuous":
                lib_bonus = score.continuous_library_bonus(
                    library, lib_adducts, lib_weight=lib_weight, lib_floor=lib_floor, multi_adduct_bonus=multi_adduct_bonus
                )
                out_score = out_score + lib_bonus
                lib_info["counts"]["candidates_with_continuous_bonus"] = int((lib_bonus > 0).sum())
        if e180_info is not None:
            lib_info["counts"]["candidates_excluded_e180"] = e180_info["candidates_excluded"]
        lib_info["timing_s"]["open"] = round(t_open, 2)
        lib_info["reference"] = {
            "path": str(ref.path),
            "version": ref.record["version"],
            "git_commit": ref.record.get("git_commit"),
            "source": ref.record["source"],
            "key": {k: v for k, v in ref.record["key"].items() if k != "examples"},
            "spectra": ref.record["counts"]["spectra"],
            "keys": ref.record["counts"]["keys"],
            "files_sha256": {f: v["sha256"] for f, v in ref.record["files"].items()},
        }
        seconds = round(time.time() - t1, 1)

    return {
        "library": library,
        "lib_exact": lib_exact,
        "lib_spectra": lib_spectra,
        "lib_adducts": lib_adducts,
        "lib_info": lib_info,
        "hide_info": hide_info,
        "e180_info": e180_info,
        "e180_mask": e180_mask,
        "score": out_score,
        "seconds": seconds,
    }


def library_record_block(
    *,
    reference,
    library_mode: str,
    library_metric: str,
    library_cross_adduct: bool,
    library_min_matched: int,
    library_cutoff: float | None = None,
    library_light_cutoff: float | None = None,
    library_light_precursor_mz: float = DEFAULT_LIGHT_PRECURSOR_MZ,
    library_polarity_blend: float = 1.0,
    library_min_linear_cosine: float = 0.0,
    library_tie_band: float,
    library_promotion_guard: str | None = None,
    library_promotion_guard_info: dict[str, Any] | None = None,
    lib_weight: float,
    lib_floor: float,
    multi_adduct_bonus: float,
    listnet_info: dict | None,
    ln_meta: dict | None,
) -> dict | None:
    """Build `record['config']['library']` for `isomer_rank`."""
    if reference is None:
        return None
    if listnet_info is not None and ln_meta is not None:
        return {
            "mode": f"listnet_{ln_meta['promo_mode']}",
            "cosine": f"cosine.py: precursor-stripped ({BELOW_PRECURSOR} Da) {ln_meta['metric']} within {TOL_DA} Da",
            "per_candidate": f"best match (max) across query spectra (cross_adduct={ln_meta['cross']}, min_matched={ln_meta['min_m']})",
            "library_metric": ln_meta["metric"],
            "cross_adduct": bool(ln_meta["cross"]),
            "min_matched_peaks": int(ln_meta["min_m"]),
            "library_cutoff": float(ln_meta["promo_cut"]),
            "library_tie_band": float(ln_meta["promo_tb"]),
            "compiled": COMPILED,
        }
    pb = float(library_polarity_blend)
    per_cand_desc = (
        "the mean over the query spectra with a visible reference of the candidate under their own adduct of the best "
        "cosine over those references; a cosine of 0 counts, a spectrum without a reference is left out"
        if library_mode == "legacy"
        else (
            f"best match (max) across query spectra, blended across polarities ({pb:.2f}*max+{1.0 - pb:.2f}*min when both "
            f"+/- polarities have visible refs; cross_adduct={library_cross_adduct}, min_matched={library_min_matched})"
            if pb < 1.0
            else f"best match (max) across query spectra (cross_adduct={library_cross_adduct}, min_matched={library_min_matched})"
        )
    )
    return {
        "mode": library_mode,
        "cosine": (
            f"cosine.py: square-rooted intensities, peaks within {TOL_DA} Da, each used once, strongest products first"
            if library_mode == "legacy"
            else f"cosine.py: precursor-stripped ({BELOW_PRECURSOR} Da) {library_metric} within {TOL_DA} Da"
        ),
        "per_candidate": per_cand_desc,
        **(
            {"library_metric": library_metric, "cross_adduct": bool(library_cross_adduct), "min_matched_peaks": int(library_min_matched)}
            if library_mode != "legacy"
            else {}
        ),
        **({"library_cutoff": float(library_cutoff)} if library_cutoff is not None else {}),
        **(
            {"library_light_cutoff": float(library_light_cutoff), "library_light_precursor_mz": float(library_light_precursor_mz)}
            if library_light_cutoff is not None
            else {}
        ),
        **({"library_polarity_blend": pb} if (library_mode != "legacy" and pb < 1.0) else {}),
        **({"library_min_linear_cosine": float(library_min_linear_cosine)} if (library_mode != "legacy" and float(library_min_linear_cosine) > 0.0) else {}),
        **({"library_tie_band": float(library_tie_band)} if library_mode == "fragment_max" else {}),
        **(
            {
                "library_promotion_guard": str(library_promotion_guard),
                **({"library_promotion_guard_stats": dict(library_promotion_guard_info)} if library_promotion_guard_info else {}),
            }
            if (library_mode == "fragment_max" and library_promotion_guard not in (None, "none"))
            else {}
        ),
        **(
            {"lib_weight": float(lib_weight), "lib_floor": float(lib_floor), "multi_adduct_bonus": float(multi_adduct_bonus)}
            if library_mode == "continuous"
            else {}
        ),
        "compiled": COMPILED,
    }
