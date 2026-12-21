"""Shared, tested helpers for `judge.py cube --hook` scripts.

Design invariants:
  - Pure NumPy + stdlib (zero PyTorch/RDKit imports, zero imports from `pipeline.results.*`).
  - Safe shortlist mask extraction: `judge.py` passes `ctx["short"]` as a 1D integer array of
    row indices (`np.flatnonzero(sub["in_shortlist"])`). Calling `np.asarray(ctx["short"], dtype=bool)`
    silently turns every non-zero index into `True` and index `0` into `False`. Always use
    `shortlist_mask(n, ctx)` or `shortlist_indices(n, ctx)`.
  - Exact per-molecule variance lock (`std(sp_new) == std(sp_base)` and
    `mean(sp_new) == mean(sp_base)` on every blended molecule -> `0.00%` prior shrinkage,
    `w >= 0` non-negative evidence weight, frozen priors untouched).
  - Strict CASMI lock helper (`assert_no_casmi_dataset`).
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from pipeline.subformula_ranker.conditional_blend import (
    DEFAULT_H1_FRAC,
    DEFAULT_W_BASE,
    VALID_CONDITIONAL_MODES,
    compute_molecule_weight,
    zscore_1d,
)


DEFAULT_WEIGHT_SET: str = (
    "ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable"
)


def assert_no_casmi_dataset(ds: str) -> None:
    """Raise `PermissionError` if `ds` names a locked CASMI external-check dataset."""
    if "casmi" in str(ds).lower():
        raise PermissionError(f"STRICT CASMI LOCK: dev04_cube hook refused dataset {ds!r}")


def shortlist_mask(n: int, ctx: Mapping[str, Any]) -> np.ndarray:
    """Convert `ctx["short"]` (or `ctx["candidates"]["in_shortlist"]`) to an exact bool mask of length `n`.

    Handles all valid forms without ever casting integer indices to `bool`:
      1. `ctx["short"]` is a 1D integer index array (the standard `judge.py:743` contract).
      2. `ctx["short"]` is a 1D boolean mask of length `n`.
      3. `ctx["short"]` is an empty sequence/array (returns all-False mask of length `n`).
      4. `ctx["short"]` is omitted or `None`, and `ctx["candidates"]` has an `"in_shortlist"` column.

    Raises:
      KeyError: if neither `ctx["short"]` nor `ctx["candidates"]["in_shortlist"]` is present.
      ValueError: if `n < 0` or dimensions/lengths are invalid.
      IndexError: if any integer shortlist index is out of `[0, n)`.
      TypeError: if a non-empty `ctx["short"]` has neither boolean nor integer dtype.
    """
    n_int = int(n)
    if n_int < 0:
        raise ValueError(f"n must be >= 0, got {n!r}")

    raw_short = ctx.get("short") if isinstance(ctx, Mapping) else None
    if raw_short is None:
        cand = ctx.get("candidates") if isinstance(ctx, Mapping) else None
        if cand is not None and "in_shortlist" in cand:
            col = np.asarray(cand["in_shortlist"], dtype=bool)
            if col.ndim != 1 or len(col) != n_int:
                raise ValueError(
                    f"candidates['in_shortlist'] shape {col.shape} does not match n={n_int}"
                )
            return col.copy()
        raise KeyError("ctx must contain 'short' or candidates['in_shortlist']")

    arr = np.asarray(raw_short)
    if arr.ndim != 1:
        raise ValueError(f"ctx['short'] must be 1D, got shape {arr.shape}")

    if arr.size == 0:
        return np.zeros(n_int, dtype=bool)

    if np.issubdtype(arr.dtype, np.bool_):
        if len(arr) != n_int:
            raise ValueError(
                f"Boolean ctx['short'] length {len(arr)} does not match n={n_int}"
            )
        return arr.astype(bool, copy=True)

    if np.issubdtype(arr.dtype, np.integer):
        idx = arr.astype(np.int64, copy=False)
        if n_int == 0 or int(np.min(idx)) < 0 or int(np.max(idx)) >= n_int:
            raise IndexError(
                f"Integer ctx['short'] indices out of bounds for n={n_int} "
                f"(min={int(np.min(idx))}, max={int(np.max(idx))})"
            )
        mask = np.zeros(n_int, dtype=bool)
        mask[idx] = True
        return mask

    raise TypeError(
        f"ctx['short'] must have boolean or integer dtype, got {arr.dtype!r}"
    )


def shortlist_indices(n: int, ctx: Mapping[str, Any]) -> np.ndarray:
    """Return sorted unique integer row indices of shortlisted candidates in `[0, n)`."""
    return np.flatnonzero(shortlist_mask(n, ctx))


def shortlist_zscore(
    raw: np.ndarray,
    mol_short: np.ndarray,
    n_mol: int,
) -> np.ndarray:
    """Compute finite-safe per-molecule z-scores strictly over shortlisted candidates.

    Non-finite entries map to `0.0`. Molecules with fewer than 2 finite shortlisted values
    or `std <= 1e-12` map to `0.0`. Matches `pipeline.subformula_ranker.scorer._zscore_1d`.
    """
    raw_arr = np.asarray(raw, dtype=np.float64)
    mol_arr = np.asarray(mol_short, dtype=np.int64)
    if raw_arr.ndim != 1 or mol_arr.ndim != 1 or len(raw_arr) != len(mol_arr):
        raise ValueError(
            f"1D length mismatch: raw={raw_arr.shape}, mol_short={mol_arr.shape}"
        )

    n = len(raw_arr)
    out = np.zeros(n, dtype=np.float64)
    if n == 0 or int(n_mol) <= 0:
        return out

    order = np.argsort(mol_arr, kind="mergesort")
    m_sorted = mol_arr[order]
    starts = np.searchsorted(m_sorted, np.arange(int(n_mol)))
    ends = np.r_[starts[1:], len(m_sorted)]

    for mi in range(int(n_mol)):
        a, b = int(starts[mi]), int(ends[mi])
        if b - a < 2:
            continue
        idx = order[a:b]
        out[idx] = zscore_1d(raw_arr[idx])

    if not np.all(np.isfinite(out)):
        raise FloatingPointError("Non-finite values produced by shortlist_zscore")
    return out


def extract_shortlist_spectral_base(
    tot_base: np.ndarray,
    ctx: Mapping[str, Any],
    sl_idx: np.ndarray,
) -> np.ndarray:
    """Recover the base spectral term on `sl_idx` by subtracting frozen `prior` and `a * formula_llr`.

    Matches `pipeline/evaluation/judge.py:671,693,746` exactly: defaults `weight_set` to
    `DEFAULT_WEIGHT_SET` (ENS4) when omitted and reads `spec.get("use_fix3_formula", True)`.
    """
    from pipeline.isomer_rank import combiner

    cand = ctx["candidates"]
    prior = np.nan_to_num(cand["prior"].to_numpy(dtype=np.float64), nan=0.0)
    spec = ctx.get("spec") or {}
    weight_set = spec.get("weight_set") or DEFAULT_WEIGHT_SET
    a_w = float(combiner.resolve(weight_set)["a"])
    use_f3 = bool(spec.get("use_fix3_formula", True))
    preferred_col = "formula_llr_fix3" if use_f3 else "formula_llr_legacy"
    if preferred_col in cand.columns:
        fllr = np.nan_to_num(cand[preferred_col].to_numpy(dtype=np.float64), nan=0.0)
    elif "formula_llr" in cand.columns:
        fllr = np.nan_to_num(cand["formula_llr"].to_numpy(dtype=np.float64), nan=0.0)
    else:
        fllr = np.zeros(len(cand), dtype=np.float64)
    tot_sl = np.nan_to_num(np.asarray(tot_base, dtype=np.float64)[sl_idx], nan=0.0)
    return tot_sl - prior[sl_idx] - a_w * fllr[sl_idx]


def apply_variance_locked_channel_blend(
    sp_base: np.ndarray,
    z_channel: np.ndarray,
    mol_short: np.ndarray,
    n_mol: int,
    *,
    weight: float,
    z_secondary: np.ndarray | None = None,
    secondary_frac: float = 0.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Blend one (or two) shortlist z-scored channel(s) into `sp_base` with exact variance lock.

    Enforces `weight >= 0.0` and preserves exact per-molecule `std(sp_new) == std(sp_base)` and
    `mean(sp_new) == mean(sp_base)` (`stdR == 1.0`, `0%` prior shrinkage). When `weight == 0.0`,
    returns a bit-exact copy of `sp_base`.
    """
    w = float(weight)
    sf = float(secondary_frac)
    if w < 0.0 or not math.isfinite(w):
        raise ValueError(f"weight must be finite and >= 0, got {weight!r}")
    if sf < 0.0 or sf > 1.0 or not math.isfinite(sf):
        raise ValueError(f"secondary_frac must be finite and in [0, 1], got {secondary_frac!r}")

    sp_f64 = np.asarray(sp_base, dtype=np.float64)
    z1_f64 = np.nan_to_num(np.asarray(z_channel, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    mol_i64 = np.asarray(mol_short, dtype=np.int64)
    if not (len(sp_f64) == len(z1_f64) == len(mol_i64)):
        raise ValueError(
            f"Length mismatch: sp_base={len(sp_f64)}, z_channel={len(z1_f64)}, mol_short={len(mol_i64)}"
        )

    if z_secondary is not None:
        z2_f64 = np.nan_to_num(
            np.asarray(z_secondary, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
        )
        if len(z2_f64) != len(sp_f64):
            raise ValueError(f"Length mismatch: z_secondary={len(z2_f64)} vs sp_base={len(sp_f64)}")
        z_blend = (1.0 - sf) * z1_f64 + sf * z2_f64
    else:
        z_blend = z1_f64

    if w == 0.0 or len(sp_f64) == 0 or int(n_mol) <= 0:
        return sp_f64.copy(), {
            "weight": w,
            "secondary_frac": sf,
            "molecules_blended": 0,
            "mean_std_ratio": 1.0,
            "max_abs_std_ratio_err": 0.0,
            "noop": True,
        }

    out = sp_f64.copy()
    order = np.argsort(mol_i64, kind="mergesort")
    m_sorted = mol_i64[order]
    starts = np.searchsorted(m_sorted, np.arange(int(n_mol)))
    ends = np.r_[starts[1:], len(m_sorted)]

    blended_mols = 0
    ratios: list[float] = []
    for mi in range(int(n_mol)):
        a, b = int(starts[mi]), int(ends[mi])
        if b - a < 2:
            continue
        idx = order[a:b]
        sb = sp_f64[idx]
        zb = z_blend[idx]
        if not np.any(zb != 0.0):
            continue
        std_b = float(np.std(sb))
        if std_b <= 1e-12:
            continue
        mean_b = float(np.mean(sb))
        sp_raw = sb + (w * std_b) * zb
        std_r = float(np.std(sp_raw))
        if std_r > 1e-12:
            sp_new = mean_b + (sp_raw - float(np.mean(sp_raw))) * (std_b / std_r)
            out[idx] = sp_new
            ratios.append(float(np.std(sp_new)) / std_b)
            blended_mols += 1

    mean_ratio = float(np.mean(ratios)) if ratios else 1.0
    max_err = float(np.max(np.abs(np.asarray(ratios, dtype=np.float64) - 1.0))) if ratios else 0.0
    if max_err > 1e-6:
        raise RuntimeError(f"Variance lock violated: max_abs_std_ratio_err={max_err:.3e}")

    return out, {
        "weight": w,
        "secondary_frac": sf,
        "molecules_blended": blended_mols,
        "mean_std_ratio": round(mean_ratio, 8),
        "max_abs_std_ratio_err": round(max_err, 12),
        "noop": False,
    }


def apply_conditional_pubchem_blend(
    sp_base: np.ndarray,
    raw_primary: np.ndarray,
    mol_short: np.ndarray,
    n_mol: int,
    *,
    base_score: np.ndarray | None = None,
    is_pubchem_only: np.ndarray | None = None,
    raw_secondary: np.ndarray | None = None,
    mode: str = "mol_top1_pubchem",
    w_base: float = DEFAULT_W_BASE,
    w_pub: float = 0.25,
    secondary_frac: float = DEFAULT_H1_FRAC,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Recompute shortlist z-scores from raw channel(s) and apply conditional PubChem variance-locked blend.

    Every candidate in molecule `m` receives the same non-negative scalar weight `w_m >= 0`
    (determined by `mode` in `{"uniform", "mol_top1_pubchem", "mol_top3_pubchem_frac"}`),
    preserving exact `std(sp_new) == std(sp_base)` (`stdR == 1.0`, `0%` prior shrinkage).
    """
    if mode not in VALID_CONDITIONAL_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_CONDITIONAL_MODES}")

    wb = float(w_base)
    wp = float(w_pub)
    sf = float(secondary_frac)
    if wb < 0.0 or not math.isfinite(wb):
        raise ValueError(f"w_base must be finite and >= 0, got {w_base!r}")
    if wp < 0.0 or not math.isfinite(wp):
        raise ValueError(f"w_pub must be finite and >= 0, got {w_pub!r}")
    if sf < 0.0 or sf > 1.0 or not math.isfinite(sf):
        raise ValueError(f"secondary_frac must be finite and in [0, 1], got {secondary_frac!r}")

    sp_f64 = np.asarray(sp_base, dtype=np.float64)
    mol_i64 = np.asarray(mol_short, dtype=np.int64)
    n = len(sp_f64)
    if len(mol_i64) != n or len(raw_primary) != n:
        raise ValueError(
            f"Length mismatch: sp_base={n}, raw_primary={len(raw_primary)}, mol_short={len(mol_i64)}"
        )

    z1 = shortlist_zscore(raw_primary, mol_i64, n_mol)
    if raw_secondary is not None:
        if len(raw_secondary) != n:
            raise ValueError(f"Length mismatch: raw_secondary={len(raw_secondary)} vs sp_base={n}")
        z2 = shortlist_zscore(raw_secondary, mol_i64, n_mol)
        z_blend = (1.0 - sf) * z1 + sf * z2
    else:
        z_blend = z1

    if mode != "uniform":
        if base_score is None or is_pubchem_only is None:
            raise ValueError(f"mode={mode!r} requires both base_score and is_pubchem_only")
        base_f64 = np.asarray(base_score, dtype=np.float64)
        pub_b = np.asarray(is_pubchem_only, dtype=bool)
        if len(base_f64) != n or len(pub_b) != n:
            raise ValueError(
                f"Length mismatch: base_score={len(base_f64)}, is_pubchem_only={len(pub_b)}, sp_base={n}"
            )
    else:
        base_f64 = None
        pub_b = None

    if (wb == 0.0 and (mode == "uniform" or wp == 0.0)) or n == 0 or int(n_mol) <= 0:
        return sp_f64.copy(), {
            "mode": mode,
            "w_base": wb,
            "w_pub": wp,
            "secondary_frac": sf,
            "molecules_blended": 0,
            "molecules_elevated": 0,
            "mean_std_ratio": 1.0,
            "max_abs_std_ratio_err": 0.0,
            "noop": True,
        }

    out = sp_f64.copy()
    order = np.argsort(mol_i64, kind="mergesort")
    m_sorted = mol_i64[order]
    starts = np.searchsorted(m_sorted, np.arange(int(n_mol)))
    ends = np.r_[starts[1:], len(m_sorted)]

    blended_mols = 0
    elevated_mols = 0
    ratios: list[float] = []
    for mi in range(int(n_mol)):
        a, b = int(starts[mi]), int(ends[mi])
        if b - a < 2:
            continue
        idx = order[a:b]
        w_m = (
            wb
            if mode == "uniform"
            else compute_molecule_weight(
                base_f64[idx],  # type: ignore[index]
                pub_b[idx],  # type: ignore[index]
                mode=mode,
                w_base=wb,
                w_pub=wp,
            )
        )
        if w_m <= 0.0:
            continue
        sb = sp_f64[idx]
        zb = z_blend[idx]
        if not np.any(zb != 0.0):
            continue
        std_b = float(np.std(sb))
        if std_b <= 1e-12:
            continue
        mean_b = float(np.mean(sb))
        sp_raw = sb + (w_m * std_b) * zb
        std_r = float(np.std(sp_raw))
        if std_r > 1e-12:
            sp_new = mean_b + (sp_raw - float(np.mean(sp_raw))) * (std_b / std_r)
            out[idx] = sp_new
            ratios.append(float(np.std(sp_new)) / std_b)
            blended_mols += 1
            if w_m > wb + 1e-12:
                elevated_mols += 1

    mean_ratio = float(np.mean(ratios)) if ratios else 1.0
    max_err = float(np.max(np.abs(np.asarray(ratios, dtype=np.float64) - 1.0))) if ratios else 0.0
    if max_err > 1e-6:
        raise RuntimeError(f"Variance lock violated: max_abs_std_ratio_err={max_err:.3e}")

    return out, {
        "mode": mode,
        "w_base": wb,
        "w_pub": wp,
        "secondary_frac": sf,
        "molecules_blended": blended_mols,
        "molecules_elevated": elevated_mols,
        "mean_std_ratio": round(mean_ratio, 8),
        "max_abs_std_ratio_err": round(max_err, 12),
        "noop": False,
    }
