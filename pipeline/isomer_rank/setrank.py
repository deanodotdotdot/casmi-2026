"""Structure 3: Two-Stage Zero-Identity Listwise SetRank + Soft-Capped Tie-Breaking Prior.

Implements a strict architectural separation between query-dependent spectral physics (Stage A)
and identity/documentation priors (Stage B), alongside parameter-free rank-aggregation baselines:

  A. Strict Zero-Identity Feature Contract (`SPECTRAL_FEATURE_SCHEMA`, `validate_feature_columns`):
     - Individual contrastive ranker cosines (`sim67`, `sim67_timstof`, `final30B`, or any custom
       ranker list) + ensemble mean, disagreement std, within-shortlist z-score, gap-to-max, and
       tie-safe average rank percentile.
     - Rich polarity-separated GLACIER peak-comparison features (positive and negative separately):
       matched-peak cosine, weighted spectral entropy, forward query intensity coverage (`fwd_cov`),
       and reverse missing simulated peak intensity (`rev_miss`), plus within-shortlist z-scores,
       gaps-to-max, presence masks, and combined routed `glacier_hybrid`.
     - Physics-only MS/MS terms (`formula_llr` delta/z/is_top, `frag_water`, `loss`) and molecule-level
       physical query context (`n_pos/neg_spectra`, `mean_pos/neg_peaks`, `mean_query_entropy`,
       shortlist size, unique formulas).
     - Optional continuous library (`lib_exact_sim`, `lib_any_sim`, `lib_gap_to_max`, `has_lib_hit`)
       and analogue (`analogue_sim`) feature groups for clean controlled ablations.
     - Hard forbidden-column guard that raises `ValueError` if any molecule-identity or prior column
       (`smiles`, `key`, `inchikey`, `annotated`, `obtainable`, `np_score`, `np_share`, `pubmed`,
       `coconut`, `prior`, `dataset`, `fold`, `is_answer`, ...) is ever passed to Stage A.

  B. Parameter-Free Baselines (`rank_product_score`, `rrf_score`, `zscore_sum_score`):
     - Zero learned parameters, tie-safe average ranks, active-modality masking.

  C. Stage A Model (`SetRankNet`):
     - Compact (~88k params) permutation-equivariant Pre-Norm Transformer Encoder over each
       molecule's shortlist (K <= 100) with ZERO positional embeddings, plus optional MLP-only
       (`use_attention=False`) and residual-to-zscore (`residual_zscore=True`) variants.
     - Supports both ListNet Softmax Cross-Entropy (`listnet_ce_loss`) and MRR@25-weighted
       LambdaRank (`lambdarank_mrr_loss`), strict nested inner-validation early stopping, and
       mandatory null-query collapse verification.

  D. Stage B Soft-Capped Tie-Breaking Prior (`apply_bounded_prior`):
     - `final_score(c) = stage_a(c) + delta_max * tanh(prior(c) / delta_max)`
     - Strictly bounded: `|final_score - stage_a| <= delta_max` for arbitrarily large priors.
"""
from __future__ import annotations

import math
import multiprocessing as mp
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pipeline.isomer_rank import simulated

try:
    from numba import njit as _njit
except ImportError:  # pragma: no cover
    def _njit(*a, **k):
        return (lambda f: f) if not (a and callable(a[0])) else a[0]


# ---------------------------------------------------------------------------- A. Zero-Identity Guard & Feature Schema

DEFAULT_RANKER_NAMES: tuple[str, ...] = ("sim67", "sim67_timstof", "final30b")

FORBIDDEN_COLUMNS: frozenset[str] = frozenset({
    "smiles", "glacier_smiles", "key", "molecule_key", "metric_key", "inchikey", "inchi_key",
    "molecule_id", "case_id", "component_id", "annotated", "is_annotated", "obtainable",
    "np_score", "np_value", "np_share", "npflag", "npobt", "pubmed", "pmid_count",
    "patent_count", "n_taxa", "coconut", "in_coconut", "in_taxonomy", "in_pathway",
    "in_pubchemlite", "in_chebi", "in_norman", "chebi_id", "drugbank", "hmdb", "kegg",
    "lipidmaps", "metabolights", "metabolomics_workbench", "in_library", "pubchem_only",
    "in_pubchem", "prior", "prior_total", "dataset", "dataset_id", "fold", "scaffold_fold",
    "is_answer", "answer", "trained_on", "pfs", "score_release", "orig_row",
})

FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "smiles", "inchikey", "inchi_key", "annotated", "obtainable",
    "np_score", "np_share", "np_value", "npflag", "npobt",
    "pubmed", "pmid", "patent", "coconut", "prior", "dataset",
    "fold", "is_answer", "trained_on", "pubchem", "taxa", "taxonomy",
    "drugbank", "hmdb", "kegg", "chebi", "lipidmaps", "metabolights",
    "norman", "in_library",
)


def validate_feature_columns(columns: Iterable[str]) -> list[str]:
    """Enforce the strict zero-identity Stage A feature contract.

    Raises `ValueError` if ANY column matches a forbidden identity, metadata, split, target,
    or structure/documentation prior column name or substring.
    """
    cols = [str(c) for c in columns]
    bad: list[str] = []
    for c in cols:
        low = c.strip().lower()
        if (
            low in FORBIDDEN_COLUMNS
            or low == "key"
            or low.endswith("_key")
            or any(tok in low for tok in FORBIDDEN_SUBSTRINGS)
        ):
            bad.append(c)
    if bad:
        raise ValueError(
            f"Forbidden identity/prior/metadata column(s) passed to zero-identity Stage A: {bad}"
        )
    return cols


def build_feature_schema(
    ranker_names: Sequence[str] = DEFAULT_RANKER_NAMES,
    include_library: bool = False,
    include_analogue: bool = False,
    include_duel: bool = False,
    include_ppm: bool = False,
) -> tuple[list[str], dict[str, list[str]]]:
    """Return `(feature_names, feature_groups)` for Stage A, validated against the forbidden guard."""
    rnames = [str(r) for r in ranker_names]
    if not rnames:
        raise ValueError("ranker_names must contain at least one ranker")

    groups: dict[str, list[str]] = {}

    ranker_cols: list[str] = []
    for r in rnames:
        ranker_cols.append(f"cos_{r}")
        ranker_cols.append(f"cos_{r}_gap_to_max")
    ranker_cols.extend([
        "cos_mean",
        "cos_std",
        "cos_mean_z",
        "cos_mean_gap_to_max",
        "cos_mean_rank_pct",
    ])
    groups["rankers"] = ranker_cols

    groups["glacier_sim"] = [
        "glacier_pos_cos",
        "glacier_pos_ent",
        "glacier_pos_present",
        "glacier_pos_hyb_z",
        "glacier_pos_hyb_gap_to_max",
        "glacier_neg_cos",
        "glacier_neg_ent",
        "glacier_neg_present",
        "glacier_neg_hyb_z",
        "glacier_neg_hyb_gap_to_max",
        "glacier_hybrid",
        "glacier_hybrid_z",
        "glacier_hybrid_gap_to_max",
        "glacier_hybrid_rank_pct",
    ]

    groups["glacier_cov_miss"] = [
        "glacier_pos_fwd_cov",
        "glacier_pos_fwd_cov_z",
        "glacier_pos_fwd_cov_gap_to_max",
        "glacier_pos_rev_miss",
        "glacier_pos_rev_miss_z",
        "glacier_pos_rev_miss_gap_to_max",
        "glacier_neg_fwd_cov",
        "glacier_neg_fwd_cov_z",
        "glacier_neg_fwd_cov_gap_to_max",
        "glacier_neg_rev_miss",
        "glacier_neg_rev_miss_z",
        "glacier_neg_rev_miss_gap_to_max",
        "glacier_fwd_cov",
        "glacier_fwd_cov_z",
        "glacier_fwd_cov_gap_to_max",
        "glacier_rev_miss",
        "glacier_rev_miss_z",
        "glacier_rev_miss_gap_to_max",
    ]

    groups["physics_ms2"] = [
        "formula_llr_delta",
        "formula_llr_z",
        "is_top_formula",
        "frag_water",
        "frag_water_z",
        "frag_water_gap_to_max",
        "loss",
        "loss_z",
    ]

    groups["query_context"] = [
        "log1p_n_pos_spectra",
        "log1p_n_neg_spectra",
        "log1p_mean_pos_peaks",
        "log1p_mean_neg_peaks",
        "mean_query_entropy",
        "has_pos_query",
        "has_neg_query",
        "log1p_n_candidates_in_shortlist",
        "log1p_n_unique_formulas_in_shortlist",
    ]

    if include_library:
        groups["library"] = [
            "lib_exact_sim",
            "lib_any_sim",
            "lib_gap_to_max",
            "has_lib_hit",
            "lib_excess_above_floor",
        ]

    if include_analogue:
        groups["analogue"] = [
            "analogue_sim",
            "analogue_sim_z",
            "analogue_sim_gap_to_max",
        ]

    if include_duel:
        groups["peak_duel"] = [
            "duel_hyb_w25_norm",
            "duel_ent_w25_norm",
            "duel_hyb_w25_norm_fid",
            "duel_ent_w25_norm_fid",
        ]

    if include_ppm:
        groups["ms1_ppm"] = [
            "ppm_ll_mean",
            "ppm_ll_gap_to_max",
            "ppm_ll_z",
            "ppm_dual_min_ll_gap",
            "ppm_dual_ll_diff",
        ]

    all_cols = [c for gcols in groups.values() for c in gcols]
    validate_feature_columns(all_cols)
    return all_cols, groups


SPECTRAL_FEATURE_SCHEMA, SPECTRAL_FEATURE_GROUPS = build_feature_schema(
    ranker_names=DEFAULT_RANKER_NAMES,
    include_library=False,
    include_analogue=False,
)


# ------------------------------------------------------------------------ Rich GLACIER Peak Metrics (Numba-accelerated)

@_njit(cache=True)
def _rich_peak_match_core(
    mmz: np.ndarray,
    mw: np.ndarray,
    smz: np.ndarray,
    sit: np.ndarray,
    tol_da: float,
    tol_ppm: float,
) -> tuple[float, float, float]:
    """Compute `(cosine, fwd_cov, rev_miss)` using exact 1-to-1 greedy peak matching.

    - `mmz`: measured m/z (sorted ascending)
    - `mw`: unit-norm sqrt intensities of measured peaks (`sum(mw**2) == 1`)
    - `smz, sit`: simulated peaks below cut, top `SIMULATED_TOP` (sorted ascending by m/z)
    - `fwd_cov`: fraction of measured linear intensity (`mw**2`) matched to simulated peaks
    - `rev_miss`: fraction of simulated linear intensity (`sit`) NOT matched to any measured peak
    """
    na = mmz.shape[0]
    nb = smz.shape[0]
    if na == 0 or nb == 0:
        return 0.0, 0.0, 1.0

    # Precompute sqrt-intensity norm and linear sums
    b = np.empty(nb, np.float64)
    nb_sq = 0.0
    sim_lin_sum = 0.0
    for j in range(nb):
        v = sit[j]
        if v > 0.0 and np.isfinite(v):
            b[j] = np.sqrt(v)
            nb_sq += v
            sim_lin_sum += v
        else:
            b[j] = 0.0
    if nb_sq <= 0.0 or sim_lin_sum <= 0.0:
        return 0.0, 0.0, 1.0
    nb_norm = np.sqrt(nb_sq)

    meas_lin_sum = 0.0
    for i in range(na):
        meas_lin_sum += mw[i] * mw[i]
    if meas_lin_sum <= 0.0:
        return 0.0, 0.0, 1.0

    # Count candidate matching pairs (two-pointer scan on sorted m/z)
    n_pairs = 0
    j0 = 0
    for i in range(na):
        tol = tol_ppm * 1e-6 * mmz[i]
        if tol < tol_da:
            tol = tol_da
        lo = mmz[i] - tol
        hi = mmz[i] + tol
        while j0 < nb and smz[j0] < lo - 1e-9:
            j0 += 1
        j = j0
        while j < nb and smz[j] <= hi + 1e-9:
            if abs(mmz[i] - smz[j]) <= tol:
                n_pairs += 1
            j += 1
    if n_pairs == 0:
        return 0.0, 0.0, 1.0

    pi = np.empty(n_pairs, np.int64)
    pj = np.empty(n_pairs, np.int64)
    prod = np.empty(n_pairs, np.float64)
    k = 0
    j0 = 0
    for i in range(na):
        tol = tol_ppm * 1e-6 * mmz[i]
        if tol < tol_da:
            tol = tol_da
        lo = mmz[i] - tol
        hi = mmz[i] + tol
        while j0 < nb and smz[j0] < lo - 1e-9:
            j0 += 1
        j = j0
        while j < nb and smz[j] <= hi + 1e-9:
            if abs(mmz[i] - smz[j]) <= tol:
                pi[k] = i
                pj[k] = j
                prod[k] = mw[i] * b[j]
                k += 1
            j += 1

    # Stable descending sort on prod (exact tie order matches simulated.cosine lexsort)
    order = np.argsort(-prod, kind="mergesort")
    used_i = np.zeros(na, np.bool_)
    used_j = np.zeros(nb, np.bool_)
    dot_sum = 0.0
    matched_meas = 0.0
    matched_sim = 0.0
    for t in range(n_pairs):
        idx = order[t]
        ii = pi[idx]
        jj = pj[idx]
        if not used_i[ii] and not used_j[jj]:
            used_i[ii] = True
            used_j[jj] = True
            dot_sum += prod[idx]
            matched_meas += mw[ii] * mw[ii]
            v = sit[jj]
            if v > 0.0 and np.isfinite(v):
                matched_sim += v

    cos_val = dot_sum / nb_norm
    if cos_val < 0.0:
        cos_val = 0.0
    elif cos_val > 1.0:
        cos_val = 1.0
    fwd_cov = matched_meas / meas_lin_sum
    if fwd_cov < 0.0:
        fwd_cov = 0.0
    elif fwd_cov > 1.0:
        fwd_cov = 1.0
    rev_miss = 1.0 - (matched_sim / sim_lin_sum)
    if rev_miss < 0.0:
        rev_miss = 0.0
    elif rev_miss > 1.0:
        rev_miss = 1.0
    return cos_val, fwd_cov, rev_miss


def rich_spectrum_metrics(
    cut: float,
    mmz: np.ndarray,
    mw: np.ndarray,
    smz: np.ndarray,
    sit: np.ndarray,
) -> tuple[float, float, float, float]:
    """Compare one measured spectrum against one simulated spectrum.

    Returns `(cos, ent, fwd_cov, rev_miss)` using GLACIER's exact peak cutoff (`smz <= cut`),
    top-`SIMULATED_TOP` peak filter, and `max(TOL_DA, TOL_PPM)` 1-to-1 greedy matching.
    """
    keep = smz <= cut
    smz_f, sit_f = smz[keep], sit[keep]
    if len(smz_f) > simulated.SIMULATED_TOP:
        o = np.sort(np.argsort(-sit_f, kind="stable")[: simulated.SIMULATED_TOP])
        smz_f, sit_f = smz_f[o], sit_f[o]
    if len(smz_f) == 0 or len(mmz) == 0:
        return 0.0, 0.0, 0.0, 1.0

    # Ensure ascending m/z for two-pointer scan
    if len(smz_f) > 1 and (np.diff(smz_f) < 0).any():
        o = np.argsort(smz_f, kind="stable")
        smz_f, sit_f = smz_f[o], sit_f[o]

    mmz_c = np.ascontiguousarray(mmz, np.float64)
    mw_c = np.ascontiguousarray(mw, np.float64)
    smz_c = np.ascontiguousarray(smz_f, np.float64)
    sit_c = np.ascontiguousarray(sit_f, np.float64)

    cos_val, fwd_cov, rev_miss = _rich_peak_match_core(
        mmz_c, mw_c, smz_c, sit_c, simulated.TOL_DA, simulated.TOL_PPM
    )
    ent_val = float(
        simulated._glacier_entropy_core(
            mmz_c, np.ascontiguousarray(mw_c * mw_c, np.float64),
            smz_c, sit_c, simulated.TOL_DA, simulated.TOL_PPM
        )
    )
    return float(cos_val), float(ent_val), float(fwd_cov), float(rev_miss)


RICH_GLACIER_COLS: tuple[str, ...] = (
    "glacier_pos_cos",
    "glacier_pos_ent",
    "glacier_pos_fwd_cov",
    "glacier_pos_rev_miss",
    "glacier_pos_present",
    "glacier_neg_cos",
    "glacier_neg_ent",
    "glacier_neg_fwd_cov",
    "glacier_neg_rev_miss",
    "glacier_neg_present",
    "glacier_hybrid",
    "glacier_fwd_cov",
    "glacier_rev_miss",
)


def candidate_routed_rich_metrics(
    spectra: list,
    smiles: str,
    pos_sims_by_energy: dict[float, dict],
    neg_sims: dict,
    neg_sims_by_key: dict[tuple[str, float, str], dict] | None = None,
    entropy_weight: float = 0.5,
    pos_sims_by_key: dict[tuple[str, float], dict] | None = None,
) -> tuple[float, ...]:
    """Compute polarity-separated rich GLACIER metrics + combined routed `glacier_hybrid`,
    `glacier_fwd_cov`, and `glacier_rev_miss`.

    Returns a 13-tuple matching `RICH_GLACIER_COLS`.
    """
    pos_cos, pos_ent, pos_fwd, pos_rev = [], [], [], []
    neg_cos, neg_ent, neg_fwd, neg_rev = [], [], [], []
    all_hyb, all_fwd, all_rev = [], [], []
    merged_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
    ew = float(entropy_weight)

    for entry in spectra:
        cut, mmz, mw, shift, fam, plan = entry[:6]
        if fam == "N":
            if neg_sims_by_key is not None:
                neg_ad = entry[6] if len(entry) >= 7 and entry[6] is not None else "[M-H]-"
                neg_inst = entry[7] if len(entry) >= 8 and entry[7] is not None else "timsTOF"
                if len(plan) == 1:
                    ev = plan[0][0]
                    smz, sit = neg_sims_by_key[(neg_ad, ev, neg_inst)][smiles]
                    smz = np.asarray(smz, np.float64)
                    sit = np.asarray(sit, np.float64)
                else:
                    mkey = ("N", neg_ad, neg_inst, plan)
                    if mkey not in merged_cache:
                        parts = [
                            (
                                neg_sims_by_key[(neg_ad, ev, neg_inst)][smiles][0],
                                neg_sims_by_key[(neg_ad, ev, neg_inst)][smiles][1],
                                wt,
                            )
                            for ev, wt in plan
                        ]
                        merged_cache[mkey] = simulated.merge_energy_spectra(parts)
                    smz, sit = merged_cache[mkey]
            else:
                smz, sit = neg_sims[smiles]
                smz = np.asarray(smz, np.float64) + shift
                sit = np.asarray(sit, np.float64)
            c, e, fc, rm = rich_spectrum_metrics(cut, mmz, mw, smz, sit)
            neg_cos.append(c)
            neg_ent.append(e)
            neg_fwd.append(fc)
            neg_rev.append(rm)
            all_hyb.append((1.0 - ew) * c + ew * e)
            all_fwd.append(fc)
            all_rev.append(rm)
        else:
            if pos_sims_by_key is not None:
                pos_ad = entry[6] if len(entry) >= 7 and entry[6] is not None else "[M+H]+"
                if len(plan) == 1:
                    ev = plan[0][0]
                    d_ev = pos_sims_by_key.get((pos_ad, ev))
                    if d_ev is None:
                        d_ev = pos_sims_by_key[("[M+H]+", ev)]
                    smz, sit = d_ev[smiles]
                    smz = np.asarray(smz, np.float64)
                    sit = np.asarray(sit, np.float64)
                else:
                    mkey = ("H", pos_ad, plan)
                    if mkey not in merged_cache:
                        parts = []
                        for ev, wt in plan:
                            d_ev = pos_sims_by_key.get((pos_ad, ev))
                            if d_ev is None:
                                d_ev = pos_sims_by_key[("[M+H]+", ev)]
                            parts.append((d_ev[smiles][0], d_ev[smiles][1], wt))
                        merged_cache[mkey] = simulated.merge_energy_spectra(parts)
                    smz, sit = merged_cache[mkey]
            else:
                if len(plan) == 1:
                    ev = plan[0][0]
                    smz, sit = pos_sims_by_energy[ev][smiles]
                    smz = np.asarray(smz, np.float64)
                    sit = np.asarray(sit, np.float64)
                else:
                    mkey = ("H", plan)
                    if mkey not in merged_cache:
                        parts = [
                            (pos_sims_by_energy[ev][smiles][0], pos_sims_by_energy[ev][smiles][1], wt)
                            for ev, wt in plan
                        ]
                        merged_cache[mkey] = simulated.merge_energy_spectra(parts)
                    smz, sit = merged_cache[mkey]
            c, e, fc, rm = rich_spectrum_metrics(cut, mmz, mw, smz, sit)
            pos_cos.append(c)
            pos_ent.append(e)
            pos_fwd.append(fc)
            pos_rev.append(rm)
            all_hyb.append((1.0 - ew) * c + ew * e)
            all_fwd.append(fc)
            all_rev.append(rm)

    if pos_cos:
        p_c, p_e, p_f, p_r, p_pr = (
            float(np.mean(pos_cos)), float(np.mean(pos_ent)),
            float(np.mean(pos_fwd)), float(np.mean(pos_rev)), 1.0,
        )
    else:
        p_c = p_e = p_f = p_r = p_pr = 0.0

    if neg_cos:
        n_c, n_e, n_f, n_r, n_pr = (
            float(np.mean(neg_cos)), float(np.mean(neg_ent)),
            float(np.mean(neg_fwd)), float(np.mean(neg_rev)), 1.0,
        )
    else:
        n_c = n_e = n_f = n_r = n_pr = 0.0

    hyb = float(np.mean(all_hyb)) if all_hyb else 0.0
    afwd = float(np.mean(all_fwd)) if all_fwd else 0.0
    arev = float(np.mean(all_rev)) if all_rev else 0.0
    return (p_c, p_e, p_f, p_r, p_pr, n_c, n_e, n_f, n_r, n_pr, hyb, afwd, arev)


_RICH_STATE: tuple = ()


def _rich_worker(task: list) -> list:
    spectra, pos_sims_by_energy, neg_sims, neg_sims_by_key, ew, pos_sims_by_key = _RICH_STATE
    return [
        (r, candidate_routed_rich_metrics(spectra[m], s, pos_sims_by_energy, neg_sims, neg_sims_by_key, ew, pos_sims_by_key))
        for r, m, s in task
    ]


def routed_rich_metrics(
    mol: np.ndarray,
    smiles: np.ndarray,
    spectra: dict,
    pos_sims_by_energy: dict[float, dict],
    neg_sims: dict,
    processes: int = 1,
    neg_sims_by_key: dict[tuple[str, float, str], dict] | None = None,
    entropy_weight: float = 0.5,
    pos_sims_by_key: dict[tuple[str, float], dict] | None = None,
) -> np.ndarray:
    """Parallel extraction of the 11 rich GLACIER metrics (`RICH_GLACIER_COLS`) per candidate row."""
    global _RICH_STATE
    n = len(mol)
    out = np.zeros((n, len(RICH_GLACIER_COLS)), dtype=np.float64)
    if n == 0:
        return out
    # Warm up Numba JIT before fork so child processes inherit compiled machine code
    _dummy_mz = np.array([100.0], np.float64)
    _dummy_w = np.array([1.0], np.float64)
    _rich_peak_match_core(_dummy_mz, _dummy_w, _dummy_mz, _dummy_w, simulated.TOL_DA, simulated.TOL_PPM)
    simulated._glacier_entropy_core(_dummy_mz, _dummy_w, _dummy_mz, _dummy_w, simulated.TOL_DA, simulated.TOL_PPM)

    _RICH_STATE = (spectra, pos_sims_by_energy, neg_sims, neg_sims_by_key, float(entropy_weight), pos_sims_by_key)
    items = list(zip(range(n), np.asarray(mol, np.int64).tolist(), list(smiles)))
    try:
        if processes > 1 and n > 1000:
            chunk = max(500, (n + processes * 4 - 1) // (processes * 4))
            tasks = [items[a : a + chunk] for a in range(0, n, chunk)]
            with mp.get_context("fork").Pool(processes) as pool:
                for part in pool.imap(_rich_worker, tasks, chunksize=1):
                    for r, vals in part:
                        out[r] = vals
        else:
            for r, vals in _rich_worker(items):
                out[r] = vals
    finally:
        _RICH_STATE = ()
    return out


# ---------------------------------------------------------------------- Within-Shortlist Tie-Safe Relative Transforms

def tie_safe_average_ranks_desc(x: np.ndarray) -> np.ndarray:
    """1-based descending average ranks (strictly permutation-equivariant even on exact ties!)."""
    x = np.asarray(x, np.float64)
    n = len(x)
    if n == 0:
        return np.zeros(0, np.float64)
    if n == 1:
        return np.ones(1, np.float64)
    order = np.argsort(-x, kind="mergesort")
    sorted_x = x[order]
    # Group exact equal values and assign their average 1-based rank
    ranks_sorted = np.empty(n, np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_r = 0.5 * ((i + 1) + j)
        ranks_sorted[i:j] = avg_r
        i = j
    ranks = np.empty(n, np.float64)
    ranks[order] = ranks_sorted
    return ranks


def _within_zscore(x: np.ndarray, clip: float = 6.0) -> np.ndarray:
    x = np.asarray(x, np.float64)
    if len(x) <= 1:
        return np.zeros_like(x)
    mu = float(np.mean(x))
    sd = float(np.std(x))
    if not np.isfinite(sd) or sd < 1e-8:
        return np.zeros_like(x)
    return np.clip((x - mu) / sd, -clip, clip)


def _within_gap_to_max(x: np.ndarray, clip_min: float = -20.0) -> np.ndarray:
    x = np.asarray(x, np.float64)
    if len(x) == 0:
        return np.zeros(0, np.float64)
    mx = float(np.max(x))
    return np.clip(x - mx, clip_min, 0.0)


def _within_rank_pct(x: np.ndarray) -> np.ndarray:
    n = len(x)
    if n <= 1:
        return np.ones(n, np.float64)
    r = tie_safe_average_ranks_desc(x)
    return 1.0 - (r - 1.0) / float(n - 1)


def spectrum_shannon_entropy(intensities: np.ndarray) -> float:
    """Shannon spectral entropy of one query spectrum's peak intensities."""
    it = np.asarray(intensities, np.float64)
    it = it[np.isfinite(it) & (it > 0.0)]
    if len(it) == 0:
        return 0.0
    p = it / float(it.sum())
    return float(-np.sum(p * np.log(p)))


def extract_query_context_per_molecule(
    spectra_by_mol: dict[int, list],
    n_molecules: int,
) -> dict[str, np.ndarray]:
    """Compute physical query-spectrum context features per molecule (zero candidate identity!)."""
    n_pos = np.zeros(n_molecules, np.float64)
    n_neg = np.zeros(n_molecules, np.float64)
    mean_pos_peaks = np.zeros(n_molecules, np.float64)
    mean_neg_peaks = np.zeros(n_molecules, np.float64)
    mean_ent = np.zeros(n_molecules, np.float64)

    for m, entries in spectra_by_mol.items():
        if not (0 <= m < n_molecules) or not entries:
            continue
        p_peaks, n_peaks, ents = [], [], []
        for entry in entries:
            mmz, mw, fam = entry[1], entry[2], entry[4]
            ents.append(spectrum_shannon_entropy(mw * mw))
            if fam == "H":
                p_peaks.append(len(mmz))
            elif fam == "N":
                n_peaks.append(len(mmz))
        n_pos[m] = float(len(p_peaks))
        n_neg[m] = float(len(n_peaks))
        if p_peaks:
            mean_pos_peaks[m] = float(np.mean(p_peaks))
        if n_peaks:
            mean_neg_peaks[m] = float(np.mean(n_peaks))
        if ents:
            mean_ent[m] = float(np.mean(ents))

    return {
        "log1p_n_pos_spectra": np.log1p(n_pos),
        "log1p_n_neg_spectra": np.log1p(n_neg),
        "log1p_mean_pos_peaks": np.log1p(mean_pos_peaks),
        "log1p_mean_neg_peaks": np.log1p(mean_neg_peaks),
        "mean_query_entropy": mean_ent,
        "has_pos_query": (n_pos > 0).astype(np.float64),
        "has_neg_query": (n_neg > 0).astype(np.float64),
    }


def build_shortlist_features(
    mol_codes: np.ndarray,
    ranker_cosines: dict[str, np.ndarray],
    rich_glacier: np.ndarray,
    formula_llr: np.ndarray,
    formula_key: np.ndarray,
    frag_water: np.ndarray,
    loss: np.ndarray,
    query_ctx: dict[str, np.ndarray],
    ranker_names: Sequence[str] | None = None,
    lib_exact_sim: np.ndarray | None = None,
    lib_any_sim: np.ndarray | None = None,
    analogue_sim: np.ndarray | None = None,
    duel_features: dict[str, np.ndarray] | None = None,
    ppm_features: dict[str, np.ndarray] | None = None,
    extra_check_columns: Iterable[str] | None = None,
) -> tuple[np.ndarray, list[str], dict[str, list[str]]]:
    """Construct the strictly zero-identity Stage A feature matrix `(N, D)` over shortlisted rows.

    All within-shortlist normalizations (`z-score`, `gap_to_max`, `rank_pct`) are strictly
    permutation-equivariant and computed independently per molecule.
    """
    if extra_check_columns is not None:
        validate_feature_columns(extra_check_columns)

    rnames = list(ranker_names) if ranker_names is not None else list(ranker_cosines.keys())
    validate_feature_columns([f"cos_{r}" for r in rnames])

    include_library = (lib_exact_sim is not None or lib_any_sim is not None)
    include_analogue = analogue_sim is not None
    include_duel = duel_features is not None
    include_ppm = ppm_features is not None
    feat_names, feat_groups = build_feature_schema(
        ranker_names=rnames,
        include_library=include_library,
        include_analogue=include_analogue,
        include_duel=include_duel,
        include_ppm=include_ppm,
    )

    mol = np.asarray(mol_codes, np.int64)
    n = len(mol)
    d = len(feat_names)
    col_idx = {c: i for i, c in enumerate(feat_names)}
    X = np.zeros((n, d), dtype=np.float32)
    if n == 0:
        return X, feat_names, feat_groups

    # Prepare clean float64 raw vectors
    r_arrays = [np.nan_to_num(np.asarray(ranker_cosines[r], np.float64), nan=0.0) for r in rnames]
    r_stack = np.stack(r_arrays, axis=1)  # (N, R)
    cos_mean = np.mean(r_stack, axis=1)
    cos_std = np.std(r_stack, axis=1) if len(rnames) > 1 else np.zeros(n, np.float64)

    rg = np.nan_to_num(np.asarray(rich_glacier, np.float64), nan=0.0)
    if rg.shape != (n, len(RICH_GLACIER_COLS)):
        raise ValueError(f"rich_glacier shape {rg.shape} != ({n}, {len(RICH_GLACIER_COLS)})")
    g_pos_cos, g_pos_ent, g_pos_fwd, g_pos_rev, g_pos_pr = rg[:, 0], rg[:, 1], rg[:, 2], rg[:, 3], rg[:, 4]
    g_neg_cos, g_neg_ent, g_neg_fwd, g_neg_rev, g_neg_pr = rg[:, 5], rg[:, 6], rg[:, 7], rg[:, 8], rg[:, 9]
    g_hyb, g_all_fwd, g_all_rev = rg[:, 10], rg[:, 11], rg[:, 12]
    g_pos_hyb = 0.5 * (g_pos_cos + g_pos_ent)
    g_neg_hyb = 0.5 * (g_neg_cos + g_neg_ent)

    fllr = np.nan_to_num(np.asarray(formula_llr, np.float64), nan=0.0)
    fkey = np.asarray(formula_key)
    fw = np.nan_to_num(np.asarray(frag_water, np.float64), nan=0.0)
    lo = np.nan_to_num(np.asarray(loss, np.float64), nan=0.0)

    if include_library:
        l_ex = np.clip(np.nan_to_num(np.asarray(lib_exact_sim if lib_exact_sim is not None else lib_any_sim, np.float64), nan=0.0), 0.0, 1.0)
        l_any = np.clip(np.nan_to_num(np.asarray(lib_any_sim if lib_any_sim is not None else lib_exact_sim, np.float64), nan=0.0), 0.0, 1.0)
    if include_analogue:
        ana = np.nan_to_num(np.asarray(analogue_sim, np.float64), nan=0.0)
    if include_duel:
        d_hyb = np.nan_to_num(np.asarray(duel_features["hyb_idf_w25_norm_margin"], np.float64), nan=0.0)
        d_ent = np.nan_to_num(np.asarray(duel_features["ent_idf_w25_norm_margin"], np.float64), nan=0.0)
    if include_ppm:
        p_mean = np.nan_to_num(np.asarray(ppm_features["ppm_ll_mean"], np.float64), nan=0.0)
        p_dmin = np.nan_to_num(np.asarray(ppm_features["ppm_dual_min_ll"], np.float64), nan=0.0)
        p_ddiff = np.nan_to_num(np.asarray(ppm_features["ppm_dual_ll_diff"], np.float64), nan=0.0)
        p_has_dual = np.asarray(ppm_features["ppm_has_dual"], dtype=bool)

    # Group rows by molecule_id without relying on row order (exact permutation equivariance!)
    order = np.argsort(mol, kind="mergesort")
    sorted_mol = mol[order]
    bounds = np.flatnonzero(np.r_[True, sorted_mol[1:] != sorted_mol[:-1], True])

    for b in range(len(bounds) - 1):
        idx = order[bounds[b] : bounds[b + 1]]
        m = int(mol[idx[0]])
        k_cand = len(idx)

        # Rankers
        for ri, rname in enumerate(rnames):
            rv = r_stack[idx, ri]
            X[idx, col_idx[f"cos_{rname}"]] = rv
            X[idx, col_idx[f"cos_{rname}_gap_to_max"]] = _within_gap_to_max(rv)
        cm = cos_mean[idx]
        X[idx, col_idx["cos_mean"]] = cm
        X[idx, col_idx["cos_std"]] = cos_std[idx]
        X[idx, col_idx["cos_mean_z"]] = _within_zscore(cm)
        X[idx, col_idx["cos_mean_gap_to_max"]] = _within_gap_to_max(cm)
        X[idx, col_idx["cos_mean_rank_pct"]] = _within_rank_pct(cm)

        # GLACIER sim
        X[idx, col_idx["glacier_pos_cos"]] = g_pos_cos[idx]
        X[idx, col_idx["glacier_pos_ent"]] = g_pos_ent[idx]
        X[idx, col_idx["glacier_pos_present"]] = g_pos_pr[idx]
        X[idx, col_idx["glacier_pos_hyb_z"]] = _within_zscore(g_pos_hyb[idx])
        X[idx, col_idx["glacier_pos_hyb_gap_to_max"]] = _within_gap_to_max(g_pos_hyb[idx])

        X[idx, col_idx["glacier_neg_cos"]] = g_neg_cos[idx]
        X[idx, col_idx["glacier_neg_ent"]] = g_neg_ent[idx]
        X[idx, col_idx["glacier_neg_present"]] = g_neg_pr[idx]
        X[idx, col_idx["glacier_neg_hyb_z"]] = _within_zscore(g_neg_hyb[idx])
        X[idx, col_idx["glacier_neg_hyb_gap_to_max"]] = _within_gap_to_max(g_neg_hyb[idx])

        gh = g_hyb[idx]
        X[idx, col_idx["glacier_hybrid"]] = gh
        X[idx, col_idx["glacier_hybrid_z"]] = _within_zscore(gh)
        X[idx, col_idx["glacier_hybrid_gap_to_max"]] = _within_gap_to_max(gh)
        X[idx, col_idx["glacier_hybrid_rank_pct"]] = _within_rank_pct(gh)

        # GLACIER cov/miss
        pf = g_pos_fwd[idx]
        pr = g_pos_rev[idx]
        X[idx, col_idx["glacier_pos_fwd_cov"]] = pf
        X[idx, col_idx["glacier_pos_fwd_cov_z"]] = _within_zscore(pf)
        X[idx, col_idx["glacier_pos_fwd_cov_gap_to_max"]] = _within_gap_to_max(pf)
        X[idx, col_idx["glacier_pos_rev_miss"]] = pr
        X[idx, col_idx["glacier_pos_rev_miss_z"]] = _within_zscore(pr)
        X[idx, col_idx["glacier_pos_rev_miss_gap_to_max"]] = _within_gap_to_max(pr)

        nf = g_neg_fwd[idx]
        nr = g_neg_rev[idx]
        X[idx, col_idx["glacier_neg_fwd_cov"]] = nf
        X[idx, col_idx["glacier_neg_fwd_cov_z"]] = _within_zscore(nf)
        X[idx, col_idx["glacier_neg_fwd_cov_gap_to_max"]] = _within_gap_to_max(nf)
        X[idx, col_idx["glacier_neg_rev_miss"]] = nr
        X[idx, col_idx["glacier_neg_rev_miss_z"]] = _within_zscore(nr)
        X[idx, col_idx["glacier_neg_rev_miss_gap_to_max"]] = _within_gap_to_max(nr)

        af = g_all_fwd[idx]
        ar = g_all_rev[idx]
        X[idx, col_idx["glacier_fwd_cov"]] = af
        X[idx, col_idx["glacier_fwd_cov_z"]] = _within_zscore(af)
        X[idx, col_idx["glacier_fwd_cov_gap_to_max"]] = _within_gap_to_max(af)
        X[idx, col_idx["glacier_rev_miss"]] = ar
        X[idx, col_idx["glacier_rev_miss_z"]] = _within_zscore(ar)
        X[idx, col_idx["glacier_rev_miss_gap_to_max"]] = _within_gap_to_max(ar)

        # Physics MS/MS
        fl = fllr[idx]
        fl_delta = _within_gap_to_max(fl, clip_min=-20.0)
        X[idx, col_idx["formula_llr_delta"]] = fl_delta
        X[idx, col_idx["formula_llr_z"]] = _within_zscore(fl)
        X[idx, col_idx["is_top_formula"]] = (fl >= float(np.max(fl)) - 1e-12).astype(np.float32)

        fwi = fw[idx]
        X[idx, col_idx["frag_water"]] = fwi
        X[idx, col_idx["frag_water_z"]] = _within_zscore(fwi)
        X[idx, col_idx["frag_water_gap_to_max"]] = _within_gap_to_max(fwi)

        loi = lo[idx]
        X[idx, col_idx["loss"]] = loi
        X[idx, col_idx["loss_z"]] = _within_zscore(loi)

        # Query context (repeated identically across candidates of molecule m)
        for qcol in (
            "log1p_n_pos_spectra",
            "log1p_n_neg_spectra",
            "log1p_mean_pos_peaks",
            "log1p_mean_neg_peaks",
            "mean_query_entropy",
            "has_pos_query",
            "has_neg_query",
        ):
            X[idx, col_idx[qcol]] = float(query_ctx[qcol][m])
        X[idx, col_idx["log1p_n_candidates_in_shortlist"]] = math.log1p(k_cand)
        X[idx, col_idx["log1p_n_unique_formulas_in_shortlist"]] = math.log1p(len(np.unique(fkey[idx])))

        # Optional library
        if include_library:
            le_i = l_ex[idx]
            la_i = l_any[idx]
            X[idx, col_idx["lib_exact_sim"]] = le_i
            X[idx, col_idx["lib_any_sim"]] = la_i
            X[idx, col_idx["lib_gap_to_max"]] = _within_gap_to_max(la_i) if float(np.max(la_i)) > 0.0 else 0.0
            X[idx, col_idx["has_lib_hit"]] = (la_i >= 0.7).astype(np.float32)
            X[idx, col_idx["lib_excess_above_floor"]] = np.maximum(0.0, la_i - 0.45)

        # Optional analogue
        if include_analogue:
            an_i = ana[idx]
            X[idx, col_idx["analogue_sim"]] = an_i
            X[idx, col_idx["analogue_sim_z"]] = _within_zscore(an_i)
            X[idx, col_idx["analogue_sim_gap_to_max"]] = _within_gap_to_max(an_i)

        # Optional top-K differential peak duel + fidelity-gated interaction
        if include_duel:
            g_max_mol = float(np.max(gh)) if len(gh) else 0.0
            dh_i = d_hyb[idx]
            de_i = d_ent[idx]
            X[idx, col_idx["duel_hyb_w25_norm"]] = dh_i
            X[idx, col_idx["duel_ent_w25_norm"]] = de_i
            X[idx, col_idx["duel_hyb_w25_norm_fid"]] = dh_i * g_max_mol
            X[idx, col_idx["duel_ent_w25_norm_fid"]] = de_i * g_max_mol

        # Optional calibrated MS1 precursor ppm error physics
        if include_ppm:
            pm_i = p_mean[idx]
            X[idx, col_idx["ppm_ll_mean"]] = pm_i
            X[idx, col_idx["ppm_ll_gap_to_max"]] = _within_gap_to_max(pm_i, clip_min=-20.0)
            X[idx, col_idx["ppm_ll_z"]] = _within_zscore(pm_i)
            if p_has_dual[idx[0]]:
                X[idx, col_idx["ppm_dual_min_ll_gap"]] = _within_gap_to_max(p_dmin[idx], clip_min=-20.0)
                X[idx, col_idx["ppm_dual_ll_diff"]] = p_ddiff[idx]
            else:
                X[idx, col_idx["ppm_dual_min_ll_gap"]] = 0.0
                X[idx, col_idx["ppm_dual_ll_diff"]] = 0.0

    return X, feat_names, feat_groups


# ---------------------------------------------------------------------------- B. Parameter-Free Combiners

def _active_modality_matrix(
    modalities: dict[str, np.ndarray],
) -> tuple[list[str], list[np.ndarray]]:
    validate_feature_columns(modalities.keys())
    names = list(modalities.keys())
    arrs = [np.nan_to_num(np.asarray(modalities[k], np.float64), nan=0.0) for k in names]
    return names, arrs


def rank_product_score(
    mol_codes: np.ndarray,
    modalities: dict[str, np.ndarray],
) -> np.ndarray:
    """Parameter-free Rank-Product combiner: `- (1 / M_active) * sum_m log(rank_m(c))`.

    Uses tie-safe 1-based descending average ranks per active modality (std > 1e-12) within each
    molecule. Strictly permutation-equivariant and strictly zero-parameter.
    """
    mol = np.asarray(mol_codes, np.int64)
    _, arrs = _active_modality_matrix(modalities)
    n = len(mol)
    out = np.zeros(n, dtype=np.float64)
    if n == 0 or not arrs:
        return out
    order = np.argsort(mol, kind="mergesort")
    sorted_mol = mol[order]
    bounds = np.flatnonzero(np.r_[True, sorted_mol[1:] != sorted_mol[:-1], True])
    for b in range(len(bounds) - 1):
        idx = order[bounds[b] : bounds[b + 1]]
        acc = np.zeros(len(idx), dtype=np.float64)
        active = 0
        for a in arrs:
            v = a[idx]
            if len(v) > 1 and float(np.std(v)) > 1e-12:
                r = tie_safe_average_ranks_desc(v)
                acc -= np.log(r)
                active += 1
        if active > 0:
            out[idx] = acc / float(active)
    return out


def rrf_score(
    mol_codes: np.ndarray,
    modalities: dict[str, np.ndarray],
    k: float = 60.0,
) -> np.ndarray:
    """Parameter-free Reciprocal-Rank Fusion: `sum_m 1 / (k + rank_m(c))` over active modalities.

    Standard fixed `k=60` (also testable at `k=10` without tuning). Strictly permutation-equivariant.
    """
    if float(k) <= 0.0:
        raise ValueError(f"RRF constant k must be > 0, got {k}")
    mol = np.asarray(mol_codes, np.int64)
    _, arrs = _active_modality_matrix(modalities)
    n = len(mol)
    out = np.zeros(n, dtype=np.float64)
    if n == 0 or not arrs:
        return out
    kf = float(k)
    order = np.argsort(mol, kind="mergesort")
    sorted_mol = mol[order]
    bounds = np.flatnonzero(np.r_[True, sorted_mol[1:] != sorted_mol[:-1], True])
    for b in range(len(bounds) - 1):
        idx = order[bounds[b] : bounds[b + 1]]
        acc = np.zeros(len(idx), dtype=np.float64)
        for a in arrs:
            v = a[idx]
            if len(v) > 1 and float(np.std(v)) > 1e-12:
                r = tie_safe_average_ranks_desc(v)
                acc += 1.0 / (kf + r)
        out[idx] = acc
    return out


def zscore_sum_score(
    mol_codes: np.ndarray,
    modalities: dict[str, np.ndarray],
    clip: float = 6.0,
) -> np.ndarray:
    """Parameter-free equal-weight Z-score sum over active spectral modalities within each molecule."""
    mol = np.asarray(mol_codes, np.int64)
    _, arrs = _active_modality_matrix(modalities)
    n = len(mol)
    out = np.zeros(n, dtype=np.float64)
    if n == 0 or not arrs:
        return out
    order = np.argsort(mol, kind="mergesort")
    sorted_mol = mol[order]
    bounds = np.flatnonzero(np.r_[True, sorted_mol[1:] != sorted_mol[:-1], True])
    for b in range(len(bounds) - 1):
        idx = order[bounds[b] : bounds[b + 1]]
        acc = np.zeros(len(idx), dtype=np.float64)
        active = 0
        for a in arrs:
            v = a[idx]
            if len(v) > 1 and float(np.std(v)) > 1e-12:
                acc += _within_zscore(v, clip=clip)
                active += 1
        if active > 0:
            out[idx] = acc / math.sqrt(float(active))
    return out


# ---------------------------------------------------------------------------- C. Stage A: Permutation-Equivariant SetRank

class FastSDPAMHA(nn.Module):
    """Permutation-equivariant multi-head self-attention via PyTorch `scaled_dot_product_attention`."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.dropout = float(dropout)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model)
        self.proj = nn.Linear(self.d_model, self.d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """`x`: `(B, K, D)`, `mask`: `(B, K)` bool (`True` = valid candidate)."""
        B, K, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, K, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, K, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, K, self.n_heads, self.head_dim).transpose(1, 2)
        attn_mask = mask[:, None, None, :]  # (B, 1, 1, K) bool: valid keys only
        dp = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dp)
        y = y.transpose(1, 2).contiguous().view(B, K, D)
        return self.proj(y)


class SetRankBlock(nn.Module):
    """Pre-Norm Transformer block without positional embeddings (or pointwise MLP when `use_attention=False`)."""

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        dim_ff: int = 192,
        dropout: float = 0.2,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        self.use_attention = bool(use_attention)
        self.norm1 = nn.LayerNorm(d_model)
        if self.use_attention:
            self.attn = FastSDPAMHA(d_model=d_model, n_heads=n_heads, dropout=dropout)
        else:
            self.attn = None
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """`h`: `(B, K, d_model)`, `mask`: `(B, K)` bool (`True` = valid candidate)."""
        m_f = mask.unsqueeze(-1).to(h.dtype)
        if self.use_attention:
            attn_out = self.attn(self.norm1(h), mask)
            attn_out = torch.where(mask.unsqueeze(-1), attn_out, torch.zeros_like(attn_out))
            h = h + self.drop1(attn_out)
            h = h * m_f
        h = h + self.ffn(self.norm2(h))
        return h * m_f


class SetRankNet(nn.Module):
    """Compact permutation-equivariant listwise Transformer for zero-identity spectral ranking.

    - Strictly zero positional embeddings: shuffling candidate rows permutes outputs identically.
    - Strictly padding-masked: masked candidates (`mask=False`) never affect unmasked scores.
    - Stores training-split feature normalization stats (`feat_mean`, `feat_std`, `feat_active`)
      as buffers so features unseen/constant during training (e.g., negative GLACIER on GNPS-only
      LODO) cleanly contribute zero at test time.
    - Supports three residual modes (`residual_mode`):
        * `"none"`: pure from-scratch listwise Transformer.
        * `"zscore"`: warm-started at uniform equal-weight blend of core spectral z-scores.
        * `"linear_gated"`: zero-identity linear log-odds backbone + gated listwise Transformer
          residual (`lin(x_norm) + tanh(res_gate) * transformer(x_norm)`).
      Setting `n_layers=0` with `residual_mode="linear_gated"` yields a pure zero-identity linear
      ListNet baseline for clean attribution.
    """

    def __init__(
        self,
        in_features: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dim_ff: int = 192,
        dropout: float = 0.2,
        use_attention: bool = True,
        residual_zscore: bool = False,
        residual_mode: str | None = None,
        residual_indices: Sequence[int] | None = None,
        feature_names: Sequence[str] | None = None,
    ) -> None:
        super().__init__()
        if feature_names is not None:
            validate_feature_columns(feature_names)
            if len(feature_names) != int(in_features):
                raise ValueError(f"len(feature_names)={len(feature_names)} != in_features={in_features}")
        if residual_mode is None:
            residual_mode = "zscore" if residual_zscore else "none"
        if residual_mode not in ("none", "zscore", "linear_gated"):
            raise ValueError(f"residual_mode must be 'none', 'zscore', or 'linear_gated', got {residual_mode!r}")

        self.in_features = int(in_features)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.dim_ff = int(dim_ff)
        self.dropout = float(dropout)
        self.use_attention = bool(use_attention)
        self.residual_mode = str(residual_mode)
        self.residual_zscore = (self.residual_mode == "zscore")
        self.feature_names = list(feature_names) if feature_names is not None else []

        self.register_buffer("feat_mean", torch.zeros(self.in_features, dtype=torch.float32))
        self.register_buffer("feat_std", torch.ones(self.in_features, dtype=torch.float32))
        self.register_buffer("feat_active", torch.ones(self.in_features, dtype=torch.float32))
        res_idx = list(residual_indices) if residual_indices is not None else []
        self.register_buffer("res_indices", torch.tensor(res_idx, dtype=torch.long))

        if self.residual_mode == "linear_gated":
            self.lin = nn.Linear(self.in_features, 1, bias=False)
            nn.init.zeros_(self.lin.weight)
        else:
            self.lin = None

        if self.n_layers > 0:
            self.input_proj = nn.Sequential(
                nn.Linear(self.in_features, self.d_model),
                nn.LayerNorm(self.d_model),
                nn.GELU(),
                nn.Dropout(self.dropout),
            )
            self.blocks = nn.ModuleList([
                SetRankBlock(
                    d_model=self.d_model,
                    n_heads=self.n_heads,
                    dim_ff=self.dim_ff,
                    dropout=self.dropout,
                    use_attention=self.use_attention,
                )
                for _ in range(self.n_layers)
            ])
            self.final_norm = nn.LayerNorm(self.d_model)
            self.head = nn.Linear(self.d_model, 1)
        else:
            self.input_proj = None
            self.blocks = nn.ModuleList()
            self.final_norm = None
            self.head = None

        if self.residual_mode == "zscore":
            self.res_alpha = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
            if self.head is not None:
                nn.init.normal_(self.head.weight, mean=0.0, std=0.01)
                nn.init.zeros_(self.head.bias)
        elif self.residual_mode == "linear_gated":
            self.res_gate = nn.Parameter(torch.tensor(0.2, dtype=torch.float32))
            if self.head is not None:
                nn.init.normal_(self.head.weight, mean=0.0, std=0.01)
                nn.init.zeros_(self.head.bias)

    def set_norm_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        m = np.asarray(mean, dtype=np.float32)
        raw_s = np.asarray(std, dtype=np.float32)
        active = (raw_s >= 1e-6).astype(np.float32)
        s = np.where(raw_s < 1e-6, 1.0, raw_s).astype(np.float32)
        self.feat_mean.copy_(torch.from_numpy(m))
        self.feat_std.copy_(torch.from_numpy(s))
        self.feat_active.copy_(torch.from_numpy(active))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Return `(B, K)` scalar logits (0.0 on masked positions)."""
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input (B, K, D), got shape {tuple(x.shape)}")
        B, K, D = x.shape
        if D != self.in_features:
            raise ValueError(f"Expected D={self.in_features}, got {D}")
        if mask is None:
            mask = torch.ones((B, K), dtype=torch.bool, device=x.device)
        else:
            mask = mask.to(dtype=torch.bool, device=x.device)

        m_f = mask.unsqueeze(-1).to(x.dtype)
        xn = (((x - self.feat_mean) / self.feat_std) * self.feat_active) * m_f

        if self.n_layers > 0:
            h = self.input_proj(xn) * m_f
            for blk in self.blocks:
                h = blk(h, mask)
            tr_logits = self.head(self.final_norm(h)).squeeze(-1)
        else:
            tr_logits = torch.zeros((B, K), dtype=x.dtype, device=x.device)

        if self.residual_mode == "linear_gated":
            lin_logits = self.lin(xn).squeeze(-1)
            logits = lin_logits + (torch.tanh(self.res_gate) * tr_logits if self.n_layers > 0 else 0.0)
        elif self.residual_mode == "zscore" and self.res_indices.numel() > 0:
            anchor = x[:, :, self.res_indices].mean(dim=-1)
            logits = self.res_alpha * anchor + tr_logits
        else:
            logits = tr_logits

        return torch.where(mask, logits, torch.zeros_like(logits))


def listnet_ce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Listwise Softmax Cross-Entropy over valid shortlist candidates (handles >=1 accepted answers).

    For molecules with at least one positive candidate in the shortlist, minimizes the negative
    marginal log-probability `-log(sum_{i in positives} softmax(logits)_i)` (calibrated log-odds!).
    """
    neg_inf = torch.tensor(-1e9, dtype=logits.dtype, device=logits.device)
    masked_logits = torch.where(mask, logits, neg_inf)
    log_probs = F.log_softmax(masked_logits, dim=-1)

    pos_mask = (labels > 0.5) & mask
    has_pos = pos_mask.any(dim=-1)
    if not has_pos.any():
        return logits.sum() * 0.0

    # Marginal log-probability of ranking any accepted answer first
    lp_pos = torch.where(pos_mask, log_probs, neg_inf)
    nll = -torch.logsumexp(lp_pos[has_pos], dim=-1)

    if label_smoothing > 0.0:
        valid_counts = mask[has_pos].sum(dim=-1).clamp(min=1).to(logits.dtype)
        mean_lp = (torch.where(mask[has_pos], log_probs[has_pos], torch.zeros_like(log_probs[has_pos])).sum(dim=-1) / valid_counts)
        nll = (1.0 - float(label_smoothing)) * nll - float(label_smoothing) * mean_lp

    return nll.mean()


def lambdarank_mrr_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    cutoff: int = 25,
    sigma: float = 1.0,
) -> torch.Tensor:
    """Pairwise/listwise LambdaRank loss weighted by `|Delta RR@cutoff|` directly targeting MRR@25."""
    B, K = logits.shape
    neg_inf = torch.tensor(-1e9, dtype=logits.dtype, device=logits.device)
    scores_det = torch.where(mask, logits.detach(), neg_inf)

    # Current 1-based rank of each candidate under detached logits
    order = torch.argsort(scores_det, dim=-1, descending=True)
    ranks = torch.empty_like(order, dtype=logits.dtype)
    ar = torch.arange(1, K + 1, device=logits.device, dtype=logits.dtype).unsqueeze(0).expand(B, K)
    ranks.scatter_(1, order, ar)

    # Smooth RR@cutoff gain (exact 1/r up to cutoff, tiny 0.05/r tail so answers beyond 25 climb in!)
    rr = torch.where(ranks <= float(cutoff), 1.0 / ranks, 0.05 / ranks)

    pos_mask = (labels > 0.5) & mask
    neg_mask = (labels <= 0.5) & mask
    pair_mask = pos_mask.unsqueeze(2) & neg_mask.unsqueeze(1)  # (B, K, K)
    has_pair = pair_mask.any(dim=(1, 2))
    if not has_pair.any():
        return logits.sum() * 0.0

    # |Delta RR| weight for swapping positive i and negative j (true LambdaRank: do NOT cancel |Delta RR| by dividing by sum(delta_rr)!)
    delta_rr = torch.abs(rr.unsqueeze(2) - rr.unsqueeze(1)).clamp(min=0.005)
    diff = float(sigma) * (logits.unsqueeze(2) - logits.unsqueeze(1))
    pair_loss = F.softplus(-diff) * delta_rr * pair_mask.to(logits.dtype)

    # Normalize per molecule by number of positive candidates so top-rank |Delta RR| swaps dominate cleanly
    n_pos = pos_mask.sum(dim=-1).clamp(min=1).to(logits.dtype)
    mol_loss = pair_loss.sum(dim=(1, 2)) / n_pos
    return mol_loss[has_pair].mean()


# ---------------------------------------------------------------------------- D. Stage B: Soft-Capped Prior

def apply_bounded_prior(
    stage_a_score: np.ndarray,
    prior: np.ndarray,
    delta_max: float,
    mol_codes: np.ndarray | None = None,
    center_prior: bool = True,
    stage_a_norm: str = "none",
    global_scale: float | None = None,
) -> np.ndarray:
    """Apply Stage B soft-capped tie-breaking prior strictly separated from Stage A.

      final_score(c) = s_a(c) + delta_max * tanh(p(c) / delta_max)

    Guarantees:
      - Exact identity when `delta_max == 0.0` (returns `s_a` unchanged).
      - Strictly bounded: `|final_score(c) - s_a(c)| <= delta_max` for arbitrarily large priors.
      - Monotonically non-decreasing in `prior(c)`.
      - Uncapped exact linear addition `s_a(c) + p(c)` when `delta_max == inf`.
    """
    dmax = float(delta_max)
    if np.isnan(dmax) or dmax < 0.0:
        raise ValueError(f"delta_max must be >= 0 (or inf), got {delta_max}")
    if stage_a_norm not in ("none", "global_std", "per_molecule_std"):
        raise ValueError(f"stage_a_norm must be 'none', 'global_std', or 'per_molecule_std', got {stage_a_norm!r}")

    sa = np.asarray(stage_a_score, dtype=np.float64).copy()
    pr = np.nan_to_num(np.asarray(prior, dtype=np.float64), nan=0.0).copy()
    if len(sa) != len(pr):
        raise ValueError(f"stage_a_score len {len(sa)} != prior len {len(pr)}")
    if len(sa) == 0:
        return sa

    # Optional Stage A logit-scale standardization
    if stage_a_norm == "global_std":
        scale = float(global_scale) if (global_scale is not None and global_scale > 1e-8) else float(np.std(sa))
        if np.isfinite(scale) and scale > 1e-8:
            sa = sa / scale
    elif stage_a_norm == "per_molecule_std":
        if mol_codes is None:
            sd = float(np.std(sa))
            if sd > 1e-8:
                sa = (sa - float(np.mean(sa))) / sd
        else:
            mol = np.asarray(mol_codes, np.int64)
            order = np.argsort(mol, kind="mergesort")
            sm = mol[order]
            bounds = np.flatnonzero(np.r_[True, sm[1:] != sm[:-1], True])
            for b in range(len(bounds) - 1):
                idx = order[bounds[b] : bounds[b + 1]]
                v = sa[idx]
                sd = float(np.std(v))
                if sd > 1e-8:
                    sa[idx] = (v - float(np.mean(v))) / sd
                else:
                    sa[idx] = 0.0

    if dmax == 0.0:
        return sa

    # Optional per-molecule prior centering so tanh saturates symmetrically around molecule baseline
    if center_prior:
        if mol_codes is None:
            pr = pr - float(np.mean(pr))
        else:
            mol = np.asarray(mol_codes, np.int64)
            order = np.argsort(mol, kind="mergesort")
            sm = mol[order]
            bounds = np.flatnonzero(np.r_[True, sm[1:] != sm[:-1], True])
            for b in range(len(bounds) - 1):
                idx = order[bounds[b] : bounds[b + 1]]
                pr[idx] = pr[idx] - float(np.mean(pr[idx]))

    if math.isinf(dmax):
        return sa + pr

    return sa + dmax * np.tanh(pr / dmax)


# ---------------------------------------------------------------------------- E. Tensor Packing, CV Splits & Training

@dataclass
class PackedShortlists:
    """Padded batchable representation of molecules' shortlists for fast CPU SetRank training/inference."""
    X: np.ndarray            # (M, K_max, D) float32
    mask: np.ndarray         # (M, K_max) bool
    labels: np.ndarray       # (M, K_max) float32 (1.0 if accepted answer)
    row_indices: np.ndarray  # (M, K_max) int64 (-1 on padding) -> maps back to flat shortlist rows
    mol_ids: list[str]
    datasets: np.ndarray     # (M,) str
    folds: np.ndarray        # (M,) str
    feature_names: list[str]
    feature_groups: dict[str, list[str]] = field(default_factory=dict)


def pack_shortlists(
    X_flat: np.ndarray,
    mol_codes: np.ndarray,
    is_answer: np.ndarray,
    mol_ids: Sequence[str],
    mol_datasets: Sequence[str],
    mol_folds: Sequence[str],
    feature_names: Sequence[str],
    feature_groups: dict[str, list[str]] | None = None,
    max_k: int | None = None,
) -> PackedShortlists:
    """Pack flat shortlisted rows into `(M, K_max, D)` padded arrays with row-index back-pointers."""
    validate_feature_columns(feature_names)
    mol = np.asarray(mol_codes, np.int64)
    y = np.asarray(is_answer, np.float32)
    M = len(mol_ids)
    D = X_flat.shape[1]
    if M == 0:
        return PackedShortlists(
            X=np.zeros((0, 0, D), np.float32),
            mask=np.zeros((0, 0), bool),
            labels=np.zeros((0, 0), np.float32),
            row_indices=np.full((0, 0), -1, np.int64),
            mol_ids=[],
            datasets=np.array([], dtype=object),
            folds=np.array([], dtype=object),
            feature_names=list(feature_names),
            feature_groups=dict(feature_groups or {}),
        )

    order = np.argsort(mol, kind="mergesort")
    sm = mol[order]
    bounds = np.flatnonzero(np.r_[True, sm[1:] != sm[:-1], True])
    counts = np.zeros(M, dtype=np.int64)
    mol_slices: dict[int, np.ndarray] = {}
    for b in range(len(bounds) - 1):
        idx = order[bounds[b] : bounds[b + 1]]
        m = int(mol[idx[0]])
        mol_slices[m] = idx
        counts[m] = len(idx)

    k_max = int(counts.max()) if max_k is None else max(int(max_k), int(counts.max()))
    X_pad = np.zeros((M, k_max, D), dtype=np.float32)
    mask = np.zeros((M, k_max), dtype=bool)
    labels = np.zeros((M, k_max), dtype=np.float32)
    row_idx = np.full((M, k_max), -1, dtype=np.int64)

    for m, idx in mol_slices.items():
        k = len(idx)
        X_pad[m, :k, :] = X_flat[idx]
        mask[m, :k] = True
        labels[m, :k] = y[idx]
        row_idx[m, :k] = idx

    return PackedShortlists(
        X=X_pad,
        mask=mask,
        labels=labels,
        row_indices=row_idx,
        mol_ids=list(mol_ids),
        datasets=np.asarray(mol_datasets, dtype=object),
        folds=np.asarray(mol_folds, dtype=object),
        feature_names=list(feature_names),
        feature_groups=dict(feature_groups or {}),
    )


def make_nested_cv_splits(
    folds: Sequence[str],
    dev_folds: Sequence[str] = ("0", "1", "2", "3", "4"),
) -> dict[str, dict[str, np.ndarray]]:
    """Create strict 5-fold nested splits (`train`, `inner_val`, `outer_test`).

    Hard guarantees:
      - Any row with `fold == 'external_check'` (or not in `dev_folds`) is STRICTLY EXCLUDED
        from every `train` and `inner_val` split!
      - Inside each outer fold `k`, exactly 1 of the remaining 4 dev folds (`(k + 1) % 5`) is
        held out for early stopping / epoch selection (`inner_val`), leaving `outer_test` 100% untouched.
      - Zero overlap between `train`, `inner_val`, and `outer_test`.
    """
    f_arr = np.asarray([str(x) for x in folds], dtype=object)
    dfolds = [str(f) for f in dev_folds]
    if "external_check" in dfolds:
        raise ValueError("external_check must NEVER be included in dev_folds")
    splits: dict[str, dict[str, np.ndarray]] = {}
    n_f = len(dfolds)
    for i, test_f in enumerate(dfolds):
        val_f = dfolds[(i + 1) % n_f]
        train_fs = {f for f in dfolds if f != test_f and f != val_f}
        tr_idx = np.flatnonzero(np.isin(f_arr, list(train_fs)))
        va_idx = np.flatnonzero(f_arr == val_f)
        te_idx = np.flatnonzero(f_arr == test_f)
        # Belt-and-suspenders disjointness & external_check exclusion assertions
        assert len(set(tr_idx.tolist()) & set(va_idx.tolist())) == 0
        assert len(set(tr_idx.tolist()) & set(te_idx.tolist())) == 0
        assert len(set(va_idx.tolist()) & set(te_idx.tolist())) == 0
        assert not np.any(f_arr[tr_idx] == "external_check")
        assert not np.any(f_arr[va_idx] == "external_check")
        splits[test_f] = {"train": tr_idx, "inner_val": va_idx, "outer_test": te_idx, "val_fold": val_f}
    return splits


def make_lodo_split(
    datasets: Sequence[str],
    folds: Sequence[str],
    train_datasets: Sequence[str],
    test_datasets: Sequence[str],
    val_fold: str = "4",
) -> dict[str, np.ndarray]:
    """Create a strict Leave-One-Dataset-Out zero-shot transfer split.

    - Trains ONLY on `train_datasets` with `fold in {'0','1','2','3','4'}` (strictly excluding
      `external_check`!), holding out `val_fold` for early stopping.
    - Evaluates zero-shot on ALL molecules of `test_datasets`.
    """
    ds_arr = np.asarray([str(x) for x in datasets], dtype=object)
    f_arr = np.asarray([str(x) for x in folds], dtype=object)
    if set(train_datasets) & set(test_datasets):
        raise ValueError(f"LODO train/test datasets must be disjoint: {train_datasets} vs {test_datasets}")
    in_tr_ds = np.isin(ds_arr, list(train_datasets))
    valid_dev = np.isin(f_arr, ["0", "1", "2", "3", "4"])
    tr_idx = np.flatnonzero(in_tr_ds & valid_dev & (f_arr != str(val_fold)))
    va_idx = np.flatnonzero(in_tr_ds & valid_dev & (f_arr == str(val_fold)))
    te_idx = np.flatnonzero(np.isin(ds_arr, list(test_datasets)))
    assert len(set(tr_idx.tolist()) & set(va_idx.tolist())) == 0
    assert len(set(tr_idx.tolist()) & set(te_idx.tolist())) == 0
    assert len(set(va_idx.tolist()) & set(te_idx.tolist())) == 0
    assert not np.any(f_arr[tr_idx] == "external_check")
    assert not np.any(f_arr[va_idx] == "external_check")
    return {"train": tr_idx, "inner_val": va_idx, "outer_test": te_idx}


def _shortlist_mrr_at_k(
    scores: np.ndarray,
    labels: np.ndarray,
    mask: np.ndarray,
    cutoff: int = 25,
) -> float:
    """Fast exact MRR@cutoff over packed molecules (deterministic tie break by index)."""
    if len(scores) == 0:
        return 0.0
    rr_sum = 0.0
    for i in range(len(scores)):
        m = mask[i]
        if not m.any():
            continue
        s = scores[i, m]
        y = labels[i, m]
        if not (y > 0.5).any():
            continue
        order = np.argsort(-s, kind="mergesort")
        top_y = y[order[:cutoff]]
        hits = np.flatnonzero(top_y > 0.5)
        if len(hits):
            rr_sum += 1.0 / float(hits[0] + 1)
    return rr_sum / float(len(scores))


@dataclass
class TrainConfig:
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    dim_ff: int = 128
    dropout: float = 0.25
    use_attention: bool = True
    residual_zscore: bool = False
    residual_mode: str | None = None  # None -> ("zscore" if residual_zscore else "none"), or "linear_gated"
    loss_name: str = "listnet_ce"  # "listnet_ce" or "lambdarank_mrr"
    lr: float = 1.5e-3
    lr_lin: float = 2e-2
    weight_decay: float = 1e-2
    weight_decay_lin: float = 1e-2
    batch_size: int = 128
    max_epochs: int = 30
    patience: int = 8
    grad_clip: float = 1.0
    seed: int = 42
    lib_dropout_prob: float = 0.0
    lib_feature_indices: tuple[int, ...] = ()
    alt_X_train: np.ndarray | None = None  # optional alternate view (e.g. noref) for target-ref dropout mix!
    alt_mix_prob: float = 0.0
    alt_val_blend: bool = False  # if True and alt_X_train given, inner-val early stopping averages primary & alt MRR@25


def train_setrank_model(
    packed: PackedShortlists,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    cfg: TrainConfig,
    feature_mask: np.ndarray | None = None,
) -> tuple[SetRankNet, dict]:
    """Train one `SetRankNet` strictly on `train_idx`, selecting best epoch by `val_idx` MRR@25."""
    validate_feature_columns(packed.feature_names)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    X_all = packed.X
    if feature_mask is not None:
        fm = np.asarray(feature_mask, dtype=bool)
        X_all = X_all[:, :, fm]
        fnames = [c for c, keep in zip(packed.feature_names, fm) if keep]
    else:
        fnames = list(packed.feature_names)

    D = X_all.shape[2]
    # Filter train molecules to those that actually contain an accepted answer in the shortlist
    tr_has_pos = packed.labels[train_idx].sum(axis=1) > 0.5
    tr_use = train_idx[tr_has_pos]
    if len(tr_use) == 0:
        raise ValueError("No training molecules have an accepted answer in the shortlist")

    # Compute normalization statistics strictly on training valid rows (zero leakage!)
    tr_X = X_all[tr_use]
    tr_m = packed.mask[tr_use]
    valid_feats = tr_X[tr_m]
    mean = valid_feats.mean(axis=0).astype(np.float32)
    std = valid_feats.std(axis=0).astype(np.float32)

    rmode = cfg.residual_mode if cfg.residual_mode is not None else ("zscore" if cfg.residual_zscore else "none")
    # Identify core spectral z-score feature indices if residual_mode == "zscore"
    res_indices: list[int] = []
    if rmode == "zscore":
        for cname in ("cos_mean_z", "glacier_hybrid_z", "formula_llr_z", "frag_water_z"):
            if cname in fnames:
                res_indices.append(fnames.index(cname))

    model = SetRankNet(
        in_features=D,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        dim_ff=cfg.dim_ff,
        dropout=cfg.dropout,
        use_attention=cfg.use_attention,
        residual_mode=rmode,
        residual_indices=res_indices,
        feature_names=fnames,
    )
    model.set_norm_stats(mean, std)

    if rmode == "linear_gated":
        lin_params = [p for n, p in model.named_parameters() if n.startswith("lin.")]
        tr_params = [p for n, p in model.named_parameters() if not n.startswith("lin.")]
        param_groups = [{"params": lin_params, "lr": cfg.lr_lin, "weight_decay": cfg.weight_decay_lin}]
        if tr_params:
            param_groups.append({"params": tr_params, "lr": cfg.lr, "weight_decay": cfg.weight_decay})
        optimizer = torch.optim.AdamW(param_groups)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.max_epochs, 1), eta_min=min(cfg.lr, cfg.lr_lin) * 0.05)

    alt_X = None
    if cfg.alt_X_train is not None and cfg.alt_mix_prob > 0.0:
        alt_X = cfg.alt_X_train[:, :, feature_mask] if feature_mask is not None else cfg.alt_X_train

    va_X_t = torch.from_numpy(X_all[val_idx])
    va_alt_t = torch.from_numpy(alt_X[val_idx]) if (alt_X is not None and cfg.alt_val_blend) else None
    va_m_t = torch.from_numpy(packed.mask[val_idx])
    va_y_np = packed.labels[val_idx]
    va_m_np = packed.mask[val_idx]

    rng = np.random.default_rng(cfg.seed)
    best_val_mrr = -1.0
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_improve = 0

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        perm = rng.permutation(tr_use)
        ep_loss = 0.0
        n_batches = 0
        for start in range(0, len(perm), cfg.batch_size):
            b_idx = perm[start : start + cfg.batch_size]
            xb_np = X_all[b_idx].copy()
            # Optional target-reference dropout mixing (e.g., swap molecule features to noref view)
            if alt_X is not None and cfg.alt_mix_prob > 0.0:
                swap = rng.random(len(b_idx)) < cfg.alt_mix_prob
                if swap.any():
                    xb_np[swap] = alt_X[b_idx[swap]]
            # Optional full-molecule library feature dropout augmentation
            if cfg.lib_dropout_prob > 0.0 and cfg.lib_feature_indices:
                drop_m = rng.random(len(b_idx)) < cfg.lib_dropout_prob
                if drop_m.any():
                    for li in cfg.lib_feature_indices:
                        xb_np[drop_m, :, li] = 0.0

            xb = torch.from_numpy(xb_np)
            mb = torch.from_numpy(packed.mask[b_idx])
            yb = torch.from_numpy(packed.labels[b_idx])

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb, mb)
            if cfg.loss_name == "listnet_ce":
                loss = listnet_ce_loss(logits, yb, mb)
            elif cfg.loss_name == "lambdarank_mrr":
                loss = lambdarank_mrr_loss(logits, yb, mb, cutoff=25)
            else:
                raise ValueError(f"Unknown loss_name {cfg.loss_name!r}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            ep_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        # Inner validation MRR@25 check
        model.eval()
        with torch.no_grad():
            va_scores = model(va_X_t, va_m_t).numpy()
            val_mrr = _shortlist_mrr_at_k(va_scores, va_y_np, va_m_np, cutoff=25)
            if va_alt_t is not None:
                va_alt_scores = model(va_alt_t, va_m_t).numpy()
                val_mrr = 0.5 * (val_mrr + _shortlist_mrr_at_k(va_alt_scores, va_y_np, va_m_np, cutoff=25))
        if val_mrr > best_val_mrr + 1e-6:
            best_val_mrr = val_mrr
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    info = {
        "best_epoch": int(best_epoch),
        "best_inner_val_mrr25": round(float(best_val_mrr), 5),
        "n_train_mols": int(len(tr_use)),
        "n_val_mols": int(len(val_idx)),
        "n_params": int(model.num_parameters()),
    }
    return model, info


def predict_setrank_padded(
    model: SetRankNet,
    X: np.ndarray,
    mask: np.ndarray,
    batch_size: int = 256,
    feature_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Predict `(M, K_max)` float64 Stage A logits from a trained `SetRankNet`."""
    model.eval()
    X_in = X[:, :, feature_mask] if feature_mask is not None else X
    M, K, _ = X_in.shape
    out = np.zeros((M, K), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, M, batch_size):
            end = min(M, start + batch_size)
            xb = torch.from_numpy(X_in[start:end])
            mb = torch.from_numpy(mask[start:end])
            out[start:end] = model(xb, mb).numpy().astype(np.float64)
    return out


def unpack_padded_scores(
    padded_scores: np.ndarray,
    packed: PackedShortlists,
    n_flat_rows: int,
    mol_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Map `(M_sub, K_max)` padded scores back onto flat shortlist row array."""
    out = np.full(n_flat_rows, np.nan, dtype=np.float64)
    m_list = range(len(packed.mol_ids)) if mol_indices is None else mol_indices
    for local_i, m in enumerate(m_list):
        valid = packed.mask[m]
        ridx = packed.row_indices[m, valid]
        out[ridx] = padded_scores[local_i, valid]
    return out


def null_query_control(
    model: SetRankNet,
    packed: PackedShortlists,
    mol_indices: np.ndarray,
    feature_mask: np.ndarray | None = None,
    seed: int = 0,
    cutoff: int = 25,
) -> dict:
    """Mandatory Null-Query Collapse Control.

    Runs TWO strict null-query checks on `mol_indices`:
      1. **Zeroed candidate differences**: All candidate features set to 0.0 -> verifies
         max within-molecule logit spread `< 1e-5` (exact constant tie -> exact random chance).
      2. **Randomly permuted candidate-to-feature assignment**: Within each molecule, randomly
         permutes the candidate feature rows (breaking spectrum-to-candidate correspondence while
         preserving full feature distributions and non-degenerate logit variance) -> computes
         actual MRR@25 against true answers and compares against exact analytic random chance
         `E[RR@cutoff | shortlist]`.
    """
    X_sub = packed.X[mol_indices].copy()
    m_sub = packed.mask[mol_indices]
    y_sub = packed.labels[mol_indices]

    # 1. Exact zeroed-features collapse check
    X_zero = np.zeros_like(X_sub)
    zero_scores = predict_setrank_padded(model, X_zero, m_sub, feature_mask=feature_mask)
    max_spread = 0.0
    for i in range(len(mol_indices)):
        valid = m_sub[i]
        if valid.sum() > 1:
            sp = float(zero_scores[i, valid].max() - zero_scores[i, valid].min())
            if sp > max_spread:
                max_spread = sp

    # Exact analytic random chance MRR@cutoff on these molecules
    harmonic = np.cumsum(1.0 / np.arange(1, max(cutoff, 1) + 1))
    exp_rr = []
    for i in range(len(mol_indices)):
        k = int(m_sub[i].sum())
        n_pos = int((y_sub[i, m_sub[i]] > 0.5).sum())
        if k == 0 or n_pos == 0:
            exp_rr.append(0.0)
        elif n_pos == 1:
            exp_rr.append(float(harmonic[min(k, cutoff) - 1]) / float(k))
        else:
            # Exact expected RR@cutoff for hypergeometric first-hit rank
            # P(first hit at rank r) = (n_pos / (k - r + 1)) * prod_{t=0}^{r-2} (1 - n_pos / (k - t))
            surv = 1.0
            e_val = 0.0
            for r in range(1, min(k, cutoff) + 1):
                if k - r + 1 < n_pos:
                    break
                p_hit = surv * (n_pos / float(k - r + 1))
                e_val += p_hit / float(r)
                surv *= 1.0 - (n_pos / float(k - r + 1))
            exp_rr.append(float(e_val))
    analytic_random_mrr = float(np.mean(exp_rr)) if exp_rr else 0.0

    # 2. Randomly permuted candidate features across each molecule's shortlist (full non-degenerate logits!)
    rng = np.random.default_rng(seed)
    X_perm = X_sub.copy()
    for i in range(len(mol_indices)):
        valid_idx = np.flatnonzero(m_sub[i])
        if len(valid_idx) > 1:
            perm = rng.permutation(valid_idx)
            X_perm[i, valid_idx, :] = X_sub[i, perm, :]
    perm_scores = predict_setrank_padded(model, X_perm, m_sub, feature_mask=feature_mask)
    # Break any exact score ties randomly when scoring permuted control
    perm_scores_jitter = perm_scores + rng.uniform(-1e-12, 1e-12, size=perm_scores.shape)
    permuted_mrr = _shortlist_mrr_at_k(perm_scores_jitter, y_sub, m_sub, cutoff=cutoff)

    # Zeroed scores evaluated with random tie-breaking
    zero_scores_jitter = zero_scores + rng.uniform(-1e-12, 1e-12, size=zero_scores.shape)
    zeroed_mrr = _shortlist_mrr_at_k(zero_scores_jitter, y_sub, m_sub, cutoff=cutoff)

    return {
        "molecules": int(len(mol_indices)),
        "zeroed_max_logit_spread": float(max_spread),
        "analytic_random_mrr25": round(analytic_random_mrr, 5),
        "zeroed_random_tie_mrr25": round(zeroed_mrr, 5),
        "permuted_features_mrr25": round(permuted_mrr, 5),
        "passed": bool(
            max_spread < 1e-5
            and permuted_mrr <= analytic_random_mrr + 0.015
            and zeroed_mrr <= analytic_random_mrr + 0.015
        ),
    }


# ----------------------------------------------------------------- F. Calibrated MS1 PPM Physics, E180 Filter & Linear ListNet Artifact

TIMSTOF_PPM_CENTERS: dict[str, float] = {
    "[M+H]+": 2.0,
    "[M-H]-": 0.6,
    "[M+Na]+": 1.3,
    "[M+CH2O2-H]-": 0.3,
    "[M-H2O+H]+": 1.3,
    "[M+NH4]+": 1.3,
}
PPM_SIGMA: float = 2.75
PPM_CLIP: float = 10.0


def _ppm_center_for(inst_class: str, adduct: str, charge_sign: int) -> float:
    """Conservative instrument + adduct precursor ppm offset center (0.0 for Orbitrap/QTOF/unknown)."""
    if inst_class == "timsTOF":
        if adduct in TIMSTOF_PPM_CENTERS:
            return TIMSTOF_PPM_CENTERS[adduct]
        return 1.3 if charge_sign > 0 else 0.5
    return 0.0


def compute_calibrated_ppm_features(
    spectra_path,
    molecules: Sequence[str],
    mol_codes: np.ndarray,
    formula_keys: np.ndarray,
    sigma: float = PPM_SIGMA,
    clip_ppm: float = PPM_CLIP,
    dataset_instrument_override: str | None = None,
) -> dict[str, np.ndarray]:
    """Compute strictly zero-identity calibrated continuous MS1 precursor ppm log-likelihood features.

    For each usable spectrum `s` of molecule `m`, compares observed neutral mass `M_obs` (from
    `precursor_mz` and canonical `adduct`) against candidate formula monoisotopic neutral mass `M_c`
    (unpacked from `formula_key`), centers conservatively by `(instrument_class, adduct)`, and
    evaluates smooth Gaussian log-likelihood `-0.5 * (clip(err - mu, -clip, clip) / sigma)^2`.

    Returns dict of arrays aligned to `mol_codes`:
      - `ppm_ll_mean`: mean log-likelihood over all usable spectra of molecule `m`
      - `ppm_dual_min_ll`: `min(mean_pos_ll, mean_neg_ll)` when molecule has both pos & neg spectra (else 0.0)
      - `ppm_dual_ll_diff`: `min(mean_pos_ll, mean_neg_ll) - max(mean_pos_ll, mean_neg_ll)` (<= 0, else 0.0)
      - `ppm_has_dual`: bool mask indicating molecules with both pos and neg usable precursors
    """
    import pyarrow.parquet as pq

    from clean.adducts import ADDUCTS, norm_adduct
    from clean.instruments import instrument_class
    from pipeline.formula.rules import mass_of, unpack_keys
    from pipeline.formula.stage import neutral_mass

    mol = np.asarray(mol_codes, dtype=np.int64)
    fkey = np.asarray(formula_keys, dtype=np.uint64)
    n = len(mol)
    out_mean = np.zeros(n, dtype=np.float64)
    out_dmin = np.zeros(n, dtype=np.float64)
    out_ddiff = np.zeros(n, dtype=np.float64)
    out_dual = np.zeros(n, dtype=bool)
    if n == 0 or not molecules:
        return {
            "ppm_ll_mean": out_mean,
            "ppm_dual_min_ll": out_dmin,
            "ppm_dual_ll_diff": out_ddiff,
            "ppm_has_dual": out_dual,
        }

    schema_names = pq.read_schema(spectra_path).names
    cols = ["molecule_id", "adduct", "precursor_mz"]
    has_inst = "instrument_type" in schema_names
    if has_inst:
        cols.append("instrument_type")
    t = pq.read_table(
        spectra_path, columns=cols,
        filters=[("molecule_id", "in", list(molecules))],
    )
    pos_map = {str(m): i for i, m in enumerate(molecules)}
    mids = t.column("molecule_id").to_pylist()
    adds = t.column("adduct").to_pylist()
    precs = t.column("precursor_mz").to_pylist()
    insts = t.column("instrument_type").to_pylist() if has_inst else [None] * t.num_rows

    # Collect per-molecule list of (obs_neutral_mass, mu_ppm, charge_sign)
    specs_by_mol: dict[int, list[tuple[float, float, int]]] = {}
    for mid, raw_a, raw_p, raw_i in zip(mids, adds, precs, insts):
        mi = pos_map.get(str(mid))
        if mi is None:
            continue
        a = norm_adduct(raw_a)
        if a is None or a not in ADDUCTS:
            continue
        try:
            p = float(raw_p)
        except (TypeError, ValueError):
            continue
        if not (np.isfinite(p) and p > 0.0):
            continue
        nm = neutral_mass(p, a)
        if not (np.isfinite(nm) and nm > 0.0):
            continue
        z_sign = 1 if ADDUCTS[a][0] > 0 else -1
        if dataset_instrument_override is not None:
            ic = dataset_instrument_override
        else:
            ic = instrument_class(str(raw_i)) if (raw_i is not None and str(raw_i).strip() and str(raw_i) != "nan") else ""
        mu = _ppm_center_for(ic, a, z_sign)
        specs_by_mol.setdefault(mi, []).append((nm, mu, z_sign))

    # Vectorized mass unpacking for unique formula_keys only
    uniq_fk, inv_fk = np.unique(fkey, return_inverse=True)
    uniq_masses = mass_of(unpack_keys(uniq_fk))
    cand_mass = uniq_masses[inv_fk]

    inv_sig = 1.0 / float(sigma)
    c_lim = float(clip_ppm)

    order = np.argsort(mol, kind="mergesort")
    sm = mol[order]
    bounds = np.flatnonzero(np.r_[True, sm[1:] != sm[:-1], True])

    for b in range(len(bounds) - 1):
        idx = order[bounds[b] : bounds[b + 1]]
        m = int(mol[idx[0]])
        sp_list = specs_by_mol.get(m)
        if not sp_list:
            continue
        # Evaluate only on unique formulas within this molecule's candidates
        m_fk = fkey[idx]
        u_fk, u_first, u_inv = np.unique(m_fk, return_index=True, return_inverse=True)
        u_mass = cand_mass[idx[u_first]]  # (U,)
        obs_m = np.array([x[0] for x in sp_list], dtype=np.float64)[:, None]   # (S, 1)
        mu_v = np.array([x[1] for x in sp_list], dtype=np.float64)[:, None]    # (S, 1)
        z_v = np.array([x[2] for x in sp_list], dtype=np.int8)                 # (S,)

        err = ((obs_m - u_mass[None, :]) / np.maximum(u_mass[None, :], 1e-6)) * 1e6
        centered = np.clip(err - mu_v, -c_lim, c_lim)
        ll = -0.5 * ((centered * inv_sig) ** 2)  # (S, U)

        mean_ll_u = ll.mean(axis=0)
        out_mean[idx] = mean_ll_u[u_inv]

        pos_m = z_v > 0
        neg_m = z_v < 0
        if pos_m.any() and neg_m.any():
            pos_ll = ll[pos_m].mean(axis=0)
            neg_ll = ll[neg_m].mean(axis=0)
            dmin_u = np.minimum(pos_ll, neg_ll)
            dmax_u = np.maximum(pos_ll, neg_ll)
            out_dmin[idx] = dmin_u[u_inv]
            out_ddiff[idx] = (dmin_u - dmax_u)[u_inv]
            out_dual[idx] = True

    return {
        "ppm_ll_mean": out_mean,
        "ppm_dual_min_ll": out_dmin,
        "ppm_dual_ll_diff": out_ddiff,
        "ppm_has_dual": out_dual,
    }


def load_excluded_keys(path) -> np.ndarray:
    """Load sorted ASCII S14 competition keys to exclude from direct library matching (`.npy` or `.txt`)."""
    from pipeline.isomer_rank.score import load_excluded_keys as _load
    return _load(path)


def mask_excluded_keys(keys, excluded_sorted: np.ndarray) -> np.ndarray:
    """Return bool mask of `keys` that are members of `excluded_sorted` (sorted S14 array)."""
    from pipeline.isomer_rank.score import mask_excluded_keys as _mask
    return _mask(keys, excluded_sorted)


def extract_linear_listnet_params(model: SetRankNet) -> dict:
    """Extract human-readable pure-NumPy parameters from a trained `L=0` `linear_gated` `SetRankNet`."""
    if model.n_layers != 0 or model.residual_mode != "linear_gated" or model.lin is None:
        raise ValueError("extract_linear_listnet_params requires n_layers=0 and residual_mode='linear_gated'")
    fnames = list(model.feature_names)
    validate_feature_columns(fnames)
    w = model.lin.weight.detach().cpu().numpy().reshape(-1).astype(np.float64)
    mean = model.feat_mean.detach().cpu().numpy().astype(np.float64)
    std = model.feat_std.detach().cpu().numpy().astype(np.float64)
    active = model.feat_active.detach().cpu().numpy().astype(np.float64)
    return {
        "feature_names": fnames,
        "weights": {name: float(val) for name, val in zip(fnames, w)},
        "feat_mean": {name: float(val) for name, val in zip(fnames, mean)},
        "feat_std": {name: float(val) for name, val in zip(fnames, std)},
        "feat_active": {name: float(val) for name, val in zip(fnames, active)},
    }


def score_linear_listnet(X_flat: np.ndarray, feature_names: Sequence[str], params: dict) -> np.ndarray:
    """Pure-NumPy inference for an `L=0` Zero-Identity Linear ListNet artifact (zero torch required!).

    Matches `SetRankNet(n_layers=0, residual_mode='linear_gated')` within float32 rounding (`< 1e-6`).
    """
    model_fnames = list(params["feature_names"])
    validate_feature_columns(model_fnames)
    fnames_in = list(feature_names)
    if fnames_in != model_fnames:
        col_map = {c: i for i, c in enumerate(fnames_in)}
        missing = [c for c in model_fnames if c not in col_map]
        if missing:
            raise ValueError(f"Input feature matrix missing required ListNet feature(s): {missing}")
        X_use = np.asarray(X_flat[:, [col_map[c] for c in model_fnames]], dtype=np.float32)
    else:
        X_use = np.asarray(X_flat, dtype=np.float32)

    w = np.array([float(params["weights"][c]) for c in model_fnames], dtype=np.float32)
    mean = np.array([float(params["feat_mean"][c]) for c in model_fnames], dtype=np.float32)
    std = np.array([float(params["feat_std"][c]) for c in model_fnames], dtype=np.float32)
    active = np.array([float(params["feat_active"][c]) for c in model_fnames], dtype=np.float32)
    xn = ((X_use - mean) / std) * active
    return (xn @ w).astype(np.float64)


def order_with_library_mode(
    mol: np.ndarray,
    total_score: np.ndarray,
    formula_rank: np.ndarray,
    lib_exact: np.ndarray | None,
    lib_any: np.ndarray | None,
    mode: str = "hybrid_exact",
    cutoff: float = 0.85,
    tie_band: float = 0.05,
    shortlisted: np.ndarray | None = None,
    first: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Order candidates under Wave 2 library promotion policies:
      - `continuous`: no hard promotion cutoff (`order_lib = None`); Stage A + Stage B ranks all rows.
      - `hybrid_exact`: hard-promote ONLY exact-adduct library hits `lib_exact >= cutoff`
        (tie-broken within `tie_band` by `total_score` descending); all `< cutoff` and cross-adduct
        matches stay inside continuous Stage A + Stage B.
      - `legacy_cutoff`: hard-promote `lib_any >= cutoff` (default 0.70, optional `tie_band`).
    """
    from pipeline.isomer_rank import score as S

    if mode == "continuous":
        return S.order(mol, total_score, formula_rank, None, cutoff=float(cutoff), shortlisted=shortlisted, first=first, library_tie_band=0.0)
    if mode == "hybrid_exact":
        return S.order(mol, total_score, formula_rank, lib_exact, cutoff=float(cutoff), shortlisted=shortlisted, first=first, library_tie_band=float(tie_band))
    if mode == "legacy_cutoff":
        return S.order(mol, total_score, formula_rank, lib_any, cutoff=float(cutoff), shortlisted=shortlisted, first=first, library_tie_band=float(tie_band))
    raise ValueError(f"Unknown library promotion mode {mode!r}: expected 'continuous', 'hybrid_exact', or 'legacy_cutoff'")

