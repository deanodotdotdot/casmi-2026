"""Spectral-FC: Zero-Prior Formula-Level Spectral Consensus Aggregation.

Computes formula-level spectral consensus `fc(F)` strictly from pure MS2 spectral scores
(ZERO database priors, ZERO MS1 formula LLR double-counting), with exact `0.0` delta on
single-formula queries (`n_formulas < 2`) and exact per-molecule `stdR == 1.0` (`0%` prior
shrinkage) when blended via `PS.blend(..., mode="zscore")`.

Supports multiple aggregation modes, including isomer-count-invariant estimators that avoid
order-statistic inflation for large isomer sets:
  - `max`:            max_{c in F} z_c
  - `max_evd10`:      max_{c in F} z_c - 1.0 * sqrt(2 * log(n_F))
  - `max_evd05`:      max_{c in F} z_c - 0.5 * sqrt(2 * log(n_F))
  - `max_blom`:       max_{c in F} z_c - E[max(Z_1..Z_{n_F})]  (Blom normal order-stat)
  - `top3_mean`:      mean of top min(3, n_F) scores in F
  - `top20pct_mean`:  mean of top max(1, ceil(0.20 * n_F)) scores in F (count-invariant!)
  - `lse_mean_t05`:   tau * (logsumexp(z_F / tau) - log(n_F)), tau=0.5 (count-invariant!)
  - `lse_mean_t10`:   tau * (logsumexp(z_F / tau) - log(n_F)), tau=1.0 (count-invariant!)
  - `lse_raw_t10`:    tau * logsumexp(z_F / tau), tau=1.0 (un-normalized control)
"""
from __future__ import annotations

import math
from typing import Mapping

import numpy as np
from scipy.special import ndtri

from pipeline.orth_anacross import prod_scorer as PS

AGG_MODES = (
    "max",
    "max_evd10",
    "max_evd05",
    "max_blom",
    "top3_mean",
    "top20pct_mean",
    "lse_mean_t05",
    "lse_mean_t10",
    "lse_raw_t10",
)


def _blom_expected_max(n: int) -> float:
    """Accurate expectation of max of `n` i.i.d. N(0, 1) draws (Blom formula; 0.0 at n=1)."""
    if n <= 1:
        return 0.0
    p = (float(n) - 0.375) / (float(n) + 0.25)
    return float(ndtri(p))


def compute_formula_consensus_one_mol(
    spec_scores: np.ndarray,
    formula_keys: np.ndarray,
    agg_mode: str = "top20pct_mean",
    *,
    min_formulas: int = 2,
    std_eps: float = 1e-12,
) -> tuple[np.ndarray, bool]:
    """Compute zero-prior formula consensus vector `(n_cand,)` for one molecule's shortlist.

    Returns `(fc_vec, active)` where:
      - `active` is False and `fc_vec` is all zeros whenever `n_unique_formulas < min_formulas`
        or fewer than 2 finite spectral scores exist or formula consensus has zero variance.
      - When active, `fc_vec` is centered across formulas (zero mean across unique formulas
        and finite everywhere) so single-formula queries strictly receive `0.0` delta.
    """
    if agg_mode not in AGG_MODES:
        raise ValueError(f"Unknown agg_mode={agg_mode!r}; expected one of {AGG_MODES}")

    s = np.asarray(spec_scores, dtype=np.float64)
    fk = np.asarray(formula_keys)
    n = len(s)
    zeros = np.zeros(n, dtype=np.float64)
    if n < 2:
        return zeros, False

    fin = np.isfinite(s)
    if int(fin.sum()) < 2:
        return zeros, False

    # Count distinct formulas that have at least one finite spectral score
    uniq_f = np.unique(fk[fin])
    if len(uniq_f) < int(min_formulas):
        return zeros, False

    # Standardize spectral scores within the molecule's finite shortlist (sigma = 1.0, strictly zero-prior!)
    sv = s[fin]
    sd = float(sv.std())
    if sd < std_eps:
        return zeros, False
    z = np.full(n, np.nan, dtype=np.float64)
    z[fin] = (sv - float(sv.mean())) / sd

    # Estimate within-formula spread sigma_w for EVD normalization (fallback 0.7 if no multi-isomer formula)
    w_vars = []
    for f in uniq_f:
        zf = z[(fk == f) & fin]
        if len(zf) >= 2:
            w_vars.append(float(np.var(zf, ddof=1)))
    sigma_w = float(np.sqrt(np.mean(w_vars))) if w_vars else 0.7

    fc_by_f: dict[int, float] = {}
    for f in uniq_f:
        zf = z[(fk == f) & fin]
        nf = len(zf)
        if nf == 0:
            continue
        if agg_mode == "max":
            val = float(np.max(zf))
        elif agg_mode == "max_evd10":
            val = float(np.max(zf)) - sigma_w * math.sqrt(2.0 * math.log(max(nf, 1)))
        elif agg_mode == "max_evd05":
            val = float(np.max(zf)) - 0.5 * sigma_w * math.sqrt(2.0 * math.log(max(nf, 1)))
        elif agg_mode == "max_blom":
            val = float(np.max(zf)) - sigma_w * _blom_expected_max(nf)
        elif agg_mode == "top3_mean":
            k = min(3, nf)
            top_k = np.partition(zf, nf - k)[nf - k:]
            val = float(np.mean(top_k))
        elif agg_mode == "top20pct_mean":
            k = max(1, int(math.ceil(0.20 * nf)))
            top_k = np.partition(zf, nf - k)[nf - k:]
            val = float(np.mean(top_k))
        elif agg_mode == "lse_mean_t05":
            tau = 0.5
            mx = float(np.max(zf))
            val = mx + tau * math.log(float(np.mean(np.exp(np.clip((zf - mx) / tau, -500.0, 0.0)))))
        elif agg_mode == "lse_mean_t10":
            tau = 1.0
            mx = float(np.max(zf))
            val = mx + tau * math.log(float(np.mean(np.exp(np.clip((zf - mx) / tau, -500.0, 0.0)))))
        elif agg_mode == "lse_raw_t10":
            tau = 1.0
            mx = float(np.max(zf))
            val = mx + tau * math.log(float(np.sum(np.exp(np.clip((zf - mx) / tau, -500.0, 0.0)))))
        else:
            raise ValueError(agg_mode)
        fc_by_f[int(f)] = val

    if len(fc_by_f) < int(min_formulas):
        return zeros, False

    f_mean = float(np.mean(list(fc_by_f.values())))
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        fi = int(fk[i])
        if fi in fc_by_f:
            out[i] = fc_by_f[fi] - f_mean

    if float(np.std(out)) < std_eps:
        return zeros, False
    return out, True


def blend_spectral_fc_one_mol(
    tot_sl: np.ndarray,
    prior_sl: np.ndarray,
    spec_source_sl: np.ndarray,
    formula_keys_sl: np.ndarray,
    *,
    agg_mode: str,
    weight: float,
    min_formulas: int = 2,
    keep1: bool = False,
    frank_sl: np.ndarray | None = None,
    row_order: np.ndarray | None = None,
) -> tuple[np.ndarray, bool, float]:
    """Apply `Spectral-FC` to one molecule's shortlist with exact `stdR == 1.0` (`0%` prior shrinkage).

    Returns `(tot_new_sl, active, stdr_abs_err)`.
    """
    if float(weight) < 0.0:
        raise ValueError(f"Spectral-FC weight must be >= 0, got {weight}")
    tot_sl = np.asarray(tot_sl, dtype=np.float64)
    if float(weight) == 0.0 or len(tot_sl) < 2:
        return tot_sl.copy(), False, 0.0

    fc, active = compute_formula_consensus_one_mol(
        spec_source_sl, formula_keys_sl, agg_mode=agg_mode, min_formulas=min_formulas
    )
    if not active:
        return tot_sl.copy(), False, 0.0

    prior_arr = np.nan_to_num(np.asarray(prior_sl, dtype=np.float64), nan=0.0)
    sp_base = np.nan_to_num(tot_sl, nan=0.0) - prior_arr
    mol0 = np.zeros(len(tot_sl), dtype=np.int64)
    cov = np.ones(len(tot_sl), dtype=bool)

    sp_new, _ = PS.blend(sp_base, fc, mol0, float(weight), mode="zscore", covered=cov)
    s0 = float(np.std(sp_base))
    s1 = float(np.std(sp_new))
    stdr_err = abs(s1 / s0 - 1.0) if s0 > 1e-12 else 0.0

    tot_cand = tot_sl + (sp_new - sp_base)
    if keep1:
        from pipeline.isomer_rank import idf_modcos_ana as IMA
        fr = np.zeros(len(tot_sl), dtype=np.int64) if frank_sl is None else np.asarray(frank_sl, dtype=np.int64)
        tot_cand, _ = IMA.apply_keep1_projection(tot_sl, tot_cand, fr, row_order=row_order)
    return tot_cand, True, float(stdr_err)
