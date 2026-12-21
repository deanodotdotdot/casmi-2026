"""Pure-NumPy per-molecule variance-locked conditional blending for W13-C1.

Design invariants:
- Pure NumPy + stdlib (zero PyTorch/RDKit imports, zero imports from `pipeline.results.*`).
- Exact per-molecule variance lock (`std(sp_new) == std(sp_base)` and
  `mean(sp_new) == mean(sp_base)` on every blended molecule -> `0.00%` prior shrinkage,
  `max_abs_std_ratio_err < 1e-12`).
- Zero candidate-level prior distortion: every candidate in molecule `m` receives the
  same non-negative scalar weight `w_m >= 0`.
- `mode="uniform"` is bit-exact with `pipeline.subformula_ranker.scorer.apply_variance_locked_blend`.
- `compute_shortlist_zscores` recomputes `z_h2` and `z_h1_bce` strictly over each
  molecule's shortlisted candidates (exact production parity with `scorer.py:97-108,473-474`)
  and guarantees zero NaN/Inf.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

VALID_CONDITIONAL_MODES: tuple[str, ...] = (
    "uniform",
    "mol_top1_pubchem",
    "mol_top3_pubchem_frac",
)
DEFAULT_W_BASE: float = 0.015
DEFAULT_H1_FRAC: float = 0.25


def zscore_1d(vals: np.ndarray) -> np.ndarray:
    """Finite-safe z-score within one molecule's shortlisted candidates (non-finite -> 0.0).

    Bit-exact with `pipeline.subformula_ranker.scorer._zscore_1d`.
    """
    arr = np.asarray(vals, dtype=np.float64)
    out = np.zeros(len(arr), dtype=np.float64)
    fin = np.isfinite(arr)
    if int(fin.sum()) < 2:
        return out
    v = arr[fin]
    mu = float(np.mean(v))
    sd = float(np.std(v))
    if sd > 1e-12:
        out[fin] = (v - mu) / sd
    return out


def compute_shortlist_zscores(
    h2: np.ndarray,
    h1_bce: np.ndarray,
    mol_short: np.ndarray,
    n_mol: int,
    *,
    h1_frac: float = DEFAULT_H1_FRAC,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact per-molecule shortlist z-scores `(z_h2, z_h1_bce, z_blend)` from raw scores.

    Recomputes z-scores strictly over each molecule's shortlisted rows (never over all
    pre-shortlist candidates), matching `scorer.py:97-108,473-474`, and verifies zero NaN/Inf.
    """
    hf = float(h1_frac)
    if hf < 0.0 or hf > 1.0 or not math.isfinite(hf):
        raise ValueError(f"h1_frac must be finite and in [0, 1], got {h1_frac!r}")

    h2_arr = np.asarray(h2, dtype=np.float64)
    h1_arr = np.asarray(h1_bce, dtype=np.float64)
    mol_arr = np.asarray(mol_short, dtype=np.int64)
    if not (len(h2_arr) == len(h1_arr) == len(mol_arr)):
        raise ValueError(
            f"Length mismatch: h2={len(h2_arr)}, h1_bce={len(h1_arr)}, mol_short={len(mol_arr)}"
        )

    n = len(h2_arr)
    z_h2 = np.zeros(n, dtype=np.float64)
    z_h1 = np.zeros(n, dtype=np.float64)
    if n == 0 or n_mol <= 0:
        return z_h2, z_h1, np.zeros(n, dtype=np.float64)

    order = np.argsort(mol_arr, kind="mergesort")
    m_sorted = mol_arr[order]
    starts = np.searchsorted(m_sorted, np.arange(n_mol))
    ends = np.r_[starts[1:], len(m_sorted)]

    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        if b - a < 2:
            continue
        idx = order[a:b]
        z_h2[idx] = zscore_1d(h2_arr[idx])
        z_h1[idx] = zscore_1d(h1_arr[idx])

    z_blend = (1.0 - hf) * z_h2 + hf * z_h1
    if not (np.all(np.isfinite(z_h2)) and np.all(np.isfinite(z_h1)) and np.all(np.isfinite(z_blend))):
        raise FloatingPointError("Non-finite values produced by compute_shortlist_zscores")
    return z_h2, z_h1, z_blend


def compute_molecule_weight(
    base_score_m: np.ndarray,
    is_pubchem_only_m: np.ndarray,
    *,
    mode: str,
    w_base: float,
    w_pub: float,
) -> float:
    """Compute one non-negative scalar weight `w_m >= 0` for all candidates of molecule `m`."""
    if mode == "uniform":
        return float(w_base)

    n = len(base_score_m)
    if n == 0:
        return float(w_base)

    scores = np.where(np.isfinite(base_score_m), base_score_m, -np.inf)
    if mode == "mol_top1_pubchem":
        top1 = int(np.argmax(scores))
        return float(w_pub) if bool(is_pubchem_only_m[top1]) else float(w_base)

    if mode == "mol_top3_pubchem_frac":
        k = min(3, n)
        # Negate with mergesort so ties preserve index order, matching argmax for k=1.
        top_k = np.argsort(-scores, kind="mergesort")[:k]
        frac_pub = float(np.mean(is_pubchem_only_m[top_k]))
        return float(w_base + frac_pub * (w_pub - w_base))

    raise ValueError(f"Unsupported conditional blend mode {mode!r}; expected one of {VALID_CONDITIONAL_MODES}")


def apply_conditional_variance_locked_blend(
    sp_base: np.ndarray,
    z_h2: np.ndarray,
    z_h1_bce: np.ndarray,
    mol_short: np.ndarray,
    n_mol: int,
    *,
    base_score: np.ndarray | None = None,
    is_pubchem_only: np.ndarray | None = None,
    mode: str = "uniform",
    w_base: float = DEFAULT_W_BASE,
    w_pub: float = 0.25,
    h1_frac: float = DEFAULT_H1_FRAC,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Blend per-molecule shortlist z-scored W13-C1 channels with exact variance lock.

    Modes:
      - `"uniform"`: applies constant `w_base` to every molecule (bit-exact with
        `pipeline.subformula_ranker.scorer.apply_variance_locked_blend`).
      - `"mol_top1_pubchem"`: inspects pre-W13-C1 shortlist `top1 = argmax(base_score)`;
        uses `w_pub` if `is_pubchem_only[top1]` else `w_base`.
      - `"mol_top3_pubchem_frac"`: soft continuous molecule-level interpolation
        `w_m = w_base + frac_pub_top3 * (w_pub - w_base)`.

    In all modes, every candidate of molecule `m` receives the same scalar `w_m >= 0`,
    preserving exact `std(sp_new) == std(sp_base)` and `mean(sp_new) == mean(sp_base)`
    (`0.00%` prior shrinkage, zero candidate-level prior distortion).
    """
    if mode not in VALID_CONDITIONAL_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_CONDITIONAL_MODES}")

    wb = float(w_base)
    wp = float(w_pub)
    hf = float(h1_frac)
    if wb < 0.0 or not math.isfinite(wb):
        raise ValueError(f"w_base must be finite and >= 0, got {w_base!r}")
    if wp < 0.0 or not math.isfinite(wp):
        raise ValueError(f"w_pub must be finite and >= 0, got {w_pub!r}")
    if hf < 0.0 or hf > 1.0 or not math.isfinite(hf):
        raise ValueError(f"h1_frac must be finite and in [0, 1], got {h1_frac!r}")

    sp_base_f64 = np.asarray(sp_base, dtype=np.float64)
    mol_arr = np.asarray(mol_short, dtype=np.int64)
    n_rows = len(sp_base_f64)

    zh2_f64 = np.nan_to_num(np.asarray(z_h2, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    zh1_f64 = np.nan_to_num(np.asarray(z_h1_bce, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if not (len(zh2_f64) == n_rows and len(zh1_f64) == n_rows and len(mol_arr) == n_rows):
        raise ValueError(
            f"Length mismatch: sp_base={n_rows}, z_h2={len(zh2_f64)}, "
            f"z_h1_bce={len(zh1_f64)}, mol_short={len(mol_arr)}"
        )

    base_score_f64: np.ndarray | None = None
    is_pub_bool: np.ndarray | None = None
    if mode != "uniform":
        if base_score is None or is_pubchem_only is None:
            raise ValueError(f"mode={mode!r} requires both base_score and is_pubchem_only")
        base_score_f64 = np.asarray(base_score, dtype=np.float64)
        is_pub_bool = np.asarray(is_pubchem_only, dtype=bool)
        if len(base_score_f64) != n_rows or len(is_pub_bool) != n_rows:
            raise ValueError(
                f"Length mismatch: sp_base={n_rows}, base_score={len(base_score_f64)}, "
                f"is_pubchem_only={len(is_pub_bool)}"
            )

    if n_rows == 0 or n_mol <= 0 or (mode == "uniform" and wb == 0.0) or (wb == 0.0 and wp == 0.0):
        return sp_base_f64.copy(), {
            "mode": mode,
            "w_base": wb,
            "w_pub": wp,
            "h1_frac": hf,
            "molecules_blended": 0,
            "molecules_elevated": 0,
            "mean_weight_blended": 0.0,
            "mean_std_ratio": 1.0,
            "max_abs_std_ratio_err": 0.0,
            "noop": True,
        }

    out = sp_base_f64.copy()
    z_blend = (1.0 - hf) * zh2_f64 + hf * zh1_f64

    order = np.argsort(mol_arr, kind="mergesort")
    m_sorted = mol_arr[order]
    starts = np.searchsorted(m_sorted, np.arange(n_mol))
    ends = np.r_[starts[1:], len(m_sorted)]

    blended_mols = 0
    elevated_mols = 0
    weights_used: list[float] = []
    ratios: list[float] = []

    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        if b - a < 2:
            continue
        idx = order[a:b]
        if mode == "uniform":
            w_m = wb
        else:
            assert base_score_f64 is not None and is_pub_bool is not None
            w_m = compute_molecule_weight(
                base_score_f64[idx],
                is_pub_bool[idx],
                mode=mode,
                w_base=wb,
                w_pub=wp,
            )
        if w_m == 0.0:
            continue
        sb = sp_base_f64[idx]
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
            weights_used.append(w_m)
            blended_mols += 1
            if w_m > wb + 1e-15:
                elevated_mols += 1

    mean_ratio = float(np.mean(ratios)) if ratios else 1.0
    max_err = float(np.max(np.abs(np.asarray(ratios, dtype=np.float64) - 1.0))) if ratios else 0.0
    mean_w = float(np.mean(weights_used)) if weights_used else 0.0
    return out, {
        "mode": mode,
        "w_base": wb,
        "w_pub": wp,
        "h1_frac": hf,
        "molecules_blended": blended_mols,
        "molecules_elevated": elevated_mols,
        "mean_weight_blended": mean_w,
        "mean_std_ratio": mean_ratio,
        "max_abs_std_ratio_err": max_err,
        "noop": False,
    }


def blend_from_raw_w13c1(
    sp_base: np.ndarray,
    h2: np.ndarray,
    h1_bce: np.ndarray,
    mol_short: np.ndarray,
    n_mol: int,
    *,
    base_score: np.ndarray | None = None,
    is_pubchem_only: np.ndarray | None = None,
    mode: str = "uniform",
    w_base: float = DEFAULT_W_BASE,
    w_pub: float = 0.25,
    h1_frac: float = DEFAULT_H1_FRAC,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute exact per-molecule shortlist z-scores from raw `(h2, h1_bce)` and blend."""
    z_h2, z_h1, _ = compute_shortlist_zscores(h2, h1_bce, mol_short, n_mol, h1_frac=h1_frac)
    return apply_conditional_variance_locked_blend(
        sp_base,
        z_h2,
        z_h1,
        mol_short,
        n_mol,
        base_score=base_score,
        is_pubchem_only=is_pubchem_only,
        mode=mode,
        w_base=w_base,
        w_pub=w_pub,
        h1_frac=h1_frac,
    )
