"""Wave 14 Task Card T10: False-Promotion Guard (Part A Reach Unlock & Part B Marginal Veto / #76 FDR).

Modular, zero-prior, offline-safe production guards for library promotions:
  - Part A (`compute_reach_promo_unlock_mask`, `admit_with_rank1_lock`):
      When a molecule has `promoted == True` known candidate(s) and W13-C1 Head-2
      disagrees with the promoted candidate (`gap_h2 > tau_gap`), keep the promoted
      known candidate strictly LOCKED at Rank 1 (`H_top1 == 0.0000`), while unlocking
      Track 2 novel admission at Places `>= 2`.
  - Part B (`compute_matsuda_fdr_curve`, `apply_marginal_promo_veto`,
      `apply_soft_rank2_demotion`):
      1. Matsuda (2024, doi:10.5702/massspectrometry.A0155) 2nd-rank decoy FDR
         estimator `FDR_hat(c) = N_rank2(c) / N_rank1(c)`.
      2. Dual-family zero-prior disagreement (`shortlist_z(w13c1_h2) < -tau_w13`
         AND `shortlist_z(glacier_v2) < -tau_g2`) strictly on marginal promotions
         in `[eff_cut, 0.85)`. NEVER touches `lib_sim >= 0.85`.

Invariants:
  - Zero imports from `pipeline.results.*` or `legacy-pipeline/`.
  - Exact `0%` prior shrinkage, zero candidate-prior features.
  - Shortlist z-scoring matches `pipeline/subformula_ranker/scorer.py:97-108`.
  - Disabled defaults (`enable_false_promo_guard=False`, `reach_promo_unlock_gap=None`)
    are 100% bit-exact no-ops.
"""
from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Mapping, Sequence

import numpy as np

from pipeline.isomer_rank import local_isomer_reranker as LIR

MARGINAL_PROMO_UPPER: float = 0.85
DEFAULT_REACH_UNLOCK_GAP: float = 0.05


def shortlist_zscore_1d(vals: np.ndarray) -> np.ndarray:
    """Finite-safe z-score within one molecule's shortlisted candidates.

    Matches `pipeline.subformula_ranker.scorer._zscore_1d` (`scorer.py:97-108`)
    on finite entries; non-finite entries map to `0.0`.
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


def compute_shortlist_z_per_mol(
    mol: np.ndarray,
    n_mol: int,
    values: np.ndarray,
    *,
    in_shortlist: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-molecule shortlist z-scores strictly over shortlisted candidates.

    Returns `(z_vals, is_valid)` where `z_vals` has `scorer.py:97-108` parity on
    shortlisted finite candidates and `is_valid` is True iff the candidate is in the
    shortlist, has a finite raw value, and its molecule has >= 2 finite shortlist values.
    """
    mol_arr = np.asarray(mol, dtype=np.int64)
    val_arr = np.asarray(values, dtype=np.float64)
    n = len(val_arr)
    z_out = np.zeros(n, dtype=np.float64)
    valid_out = np.zeros(n, dtype=bool)
    if n == 0 or n_mol <= 0:
        return z_out, valid_out

    if in_shortlist is None:
        sl_mask = np.ones(n, dtype=bool)
    else:
        sl_mask = np.asarray(in_shortlist, dtype=bool)

    order = np.argsort(mol_arr, kind="mergesort")
    m_sorted = mol_arr[order]
    starts = np.searchsorted(m_sorted, np.arange(n_mol), side="left")
    ends = np.searchsorted(m_sorted, np.arange(n_mol), side="right")

    for m in range(n_mol):
        s, e = int(starts[m]), int(ends[m])
        if s >= e:
            continue
        idx = order[s:e]
        idx_sl = idx[sl_mask[idx]]
        if len(idx_sl) < 2:
            continue
        v = val_arr[idx_sl]
        fin = np.isfinite(v)
        if int(fin.sum()) < 2:
            continue
        z = shortlist_zscore_1d(v)
        z_out[idx_sl] = z
        valid_out[idx_sl] = fin

    return z_out, valid_out


def compute_reach_promo_unlock_mask(
    mol: np.ndarray,
    n_mol: int,
    promoted: np.ndarray,
    w13c1_h2: np.ndarray | None,
    *,
    in_shortlist: np.ndarray | None = None,
    tau_gap: float | None = None,
    gap_mode: str = "raw",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-molecule boolean mask unlocking Track 2 admission at Places >= 2.

    When `tau_gap is None` or `w13c1_h2 is None`, returns an all-False mask (exact no-op).
    For each molecule `m` with `promoted == True` candidate(s):
      - Restricts strictly to `in_shortlist` candidates (all candidates of `m` if None).
      - Computes `gap_h2 = max_shortlist_score - max_promoted_score` where `score` is
        raw `w13c1_h2` when `gap_mode == "raw"` or shortlist-z-scored `z_h2` when
        `gap_mode == "zscore"`.
      - Marks `unlock[m] = True` iff `gap_h2` is finite and `gap_h2 > float(tau_gap)`.

    Returns `(unlock_mask, gap_per_mol)` of shapes `(n_mol,)`.
    """
    unlock = np.zeros(n_mol, dtype=bool)
    gaps = np.full(n_mol, np.nan, dtype=np.float64)
    if tau_gap is None or w13c1_h2 is None or n_mol <= 0:
        return unlock, gaps

    tau = float(tau_gap)
    if not math.isfinite(tau):
        raise ValueError(f"tau_gap must be finite or None, got {tau_gap!r}")
    if gap_mode not in ("raw", "zscore"):
        raise ValueError(f"gap_mode must be 'raw' or 'zscore', got {gap_mode!r}")

    mol_arr = np.asarray(mol, dtype=np.int64)
    prom_arr = np.asarray(promoted, dtype=bool)
    h2_arr = np.asarray(w13c1_h2, dtype=np.float64)
    n = len(mol_arr)
    if n == 0:
        return unlock, gaps
    if len(prom_arr) != n or len(h2_arr) != n:
        raise ValueError("mol, promoted, and w13c1_h2 must have identical length")

    sl_mask = np.ones(n, dtype=bool) if in_shortlist is None else np.asarray(in_shortlist, dtype=bool)

    order = np.argsort(mol_arr, kind="mergesort")
    m_sorted = mol_arr[order]
    starts = np.searchsorted(m_sorted, np.arange(n_mol), side="left")
    ends = np.searchsorted(m_sorted, np.arange(n_mol), side="right")

    for m in range(n_mol):
        s, e = int(starts[m]), int(ends[m])
        if s >= e:
            continue
        idx = order[s:e]
        prom_idx = idx[prom_arr[idx]]
        if len(prom_idx) == 0:
            continue

        idx_sl = idx[sl_mask[idx]]
        if len(idx_sl) < 2:
            continue
        v_sl = h2_arr[idx_sl]
        fin_sl = np.isfinite(v_sl)
        if int(fin_sl.sum()) < 2:
            continue

        # Map promoted candidates strictly inside shortlist score space (scorer.py:587 parity)
        prom_in_sl = prom_arr[idx_sl] & fin_sl
        if not np.any(prom_in_sl):
            continue
        if gap_mode == "zscore":
            sc_sl = shortlist_zscore_1d(v_sl)
            max_sl = float(np.max(sc_sl[fin_sl]))
            max_prom = float(np.max(sc_sl[prom_in_sl]))
        else:
            max_sl = float(np.max(v_sl[fin_sl]))
            max_prom = float(np.max(v_sl[prom_in_sl]))

        gap = max_sl - max_prom
        gaps[m] = gap
        if math.isfinite(gap) and gap > tau:
            unlock[m] = True

    return unlock, gaps


def admit_with_rank1_lock(
    known_rows: Sequence[Mapping[str, Any]],
    novel_rows: Sequence[Mapping[str, Any]],
    specialist_probs: Sequence[float],
    policy: LIR.SpecialistAdmissionPolicy,
    *,
    unlock_places_ge2: bool = False,
    top_k: int = LIR.CUT,
) -> list[dict[str, Any]]:
    """Run `admit_specialist_candidates` with optional Places >= 2 unlock while locking Rank 1.

    When `unlock_places_ge2=False` or no known row is promoted, delegates directly to
    `LIR.admit_specialist_candidates` (100% bit-exact).

    When `unlock_places_ge2=True` and `known_rows` has a promoted candidate:
      - Keeps Rank 1 strictly locked (`tier1_prob=None`, `protect_top_m >= 1`).
      - Allows Track 2 novel admission at Places >= 2 (tiered + tail_kmax).
      - Restores original `promoted` flags on surviving known rows and enforces
        `merged[0]["key"] == known_rows[0]["key"]` (`H_top1 == 0.0000`).
    """
    if not known_rows:
        return []
    has_prom = any(bool(r.get("promoted", False)) for r in known_rows)
    if (not unlock_places_ge2) or (not has_prom) or (not novel_rows):
        return LIR.admit_specialist_candidates(
            known_rows, novel_rows, specialist_probs, policy, top_k=top_k
        )

    orig_prom_by_key = {str(r["key"]): bool(r.get("promoted", False)) for r in known_rows}
    rank1_key = str(known_rows[0]["key"])

    # Disable Tier-1 Place-1 override so Rank 1 promoted hit is unconditionally locked.
    locked_policy = replace(
        policy,
        tier1_prob=None,
        protect_top_m=max(1, int(policy.protect_top_m)),
    )
    unprom_known = [{**dict(r), "promoted": False} for r in known_rows]
    merged = LIR.admit_specialist_candidates(
        unprom_known, novel_rows, specialist_probs, locked_policy, top_k=top_k
    )

    for row in merged:
        if not row.get("is_generated", False):
            row["promoted"] = bool(orig_prom_by_key.get(str(row["key"]), False))

    if merged and str(merged[0]["key"]) != rank1_key:
        # Safe production fallback: preserve Rank-1 lock unconditionally without crashing
        return LIR.admit_specialist_candidates(
            known_rows, novel_rows, specialist_probs, policy, top_k=top_k
        )
    return merged


def compute_matsuda_fdr_curve(
    mol: np.ndarray,
    n_mol: int,
    lib_sim: np.ndarray,
    cutoffs: Sequence[float],
    *,
    keys: Sequence[str] | np.ndarray | None = None,
    mol_mask: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Compute Matsuda (2024) 2nd-rank decoy FDR estimator across cutoffs.

    For each query molecule (optionally filtered by `mol_mask`), finds the 1st and 2nd
    highest library similarity scores across distinct candidate structures:
      `FDR_hat(c) = N_rank2(c) / N_rank1(c)`
    where `N_rank1(c)` is the number of queries with 1st-best library hit `>= c`, and
    `N_rank2(c)` is the number of queries with 2nd-best distinct-structure hit `>= c`.
    """
    mol_arr = np.asarray(mol, dtype=np.int64)
    lib_arr = np.asarray(lib_sim, dtype=np.float64)
    if mol_mask is None:
        m_keep = np.ones(n_mol, dtype=bool)
    else:
        m_keep = np.asarray(mol_mask, dtype=bool)
        if len(m_keep) != n_mol:
            raise ValueError(f"mol_mask length {len(m_keep)} != n_mol {n_mol}")

    top1 = np.full(n_mol, -np.inf, dtype=np.float64)
    top2 = np.full(n_mol, -np.inf, dtype=np.float64)

    if len(mol_arr) > 0 and n_mol > 0:
        order = np.argsort(mol_arr, kind="mergesort")
        m_sorted = mol_arr[order]
        starts = np.searchsorted(m_sorted, np.arange(n_mol), side="left")
        ends = np.searchsorted(m_sorted, np.arange(n_mol), side="right")

        for m in range(n_mol):
            if not m_keep[m]:
                continue
            s, e = int(starts[m]), int(ends[m])
            if s >= e:
                continue
            idx = order[s:e]
            v = lib_arr[idx]
            fin = np.isfinite(v)
            if not np.any(fin):
                continue
            idx_f = idx[fin]
            v_f = v[fin]
            if keys is not None:
                best_by_key: dict[str, float] = {}
                for ii, val in zip(idx_f, v_f):
                    k = str(keys[int(ii)])
                    prev = best_by_key.get(k)
                    if prev is None or val > prev:
                        best_by_key[k] = float(val)
                vals = sorted(best_by_key.values(), reverse=True)
            else:
                vals = np.sort(v_f)[::-1].tolist()
            if len(vals) >= 1:
                top1[m] = float(vals[0])
            if len(vals) >= 2:
                top2[m] = float(vals[1])

    sel = m_keep
    t1 = top1[sel]
    t2 = top2[sel]
    out: list[dict[str, Any]] = []
    for c in cutoffs:
        cf = float(c)
        n1 = int(np.sum(t1 >= cf))
        n2 = int(np.sum(t2 >= cf))
        fdr_hat = float(n2 / n1) if n1 > 0 else 0.0
        out.append(
            {
                "cutoff": cf,
                "n_queries": int(np.sum(sel)),
                "n_rank1": n1,
                "n_rank2": n2,
                "fdr_hat": fdr_hat,
            }
        )
    return out


def compute_marginal_veto_mask(
    mol: np.ndarray,
    n_mol: int,
    lib_sim: np.ndarray,
    eff_cut: float | np.ndarray,
    w13c1_h2: np.ndarray | None,
    glacier_v2: np.ndarray | None,
    *,
    in_shortlist: np.ndarray | None = None,
    tau_w13: float | None = None,
    tau_g2: float | None = None,
    marginal_upper: float = MARGINAL_PROMO_UPPER,
) -> np.ndarray:
    """Identify marginal library promotions in `[eff_cut, marginal_upper)` failing dual-family check.

    Hard invariants:
      - NEVER flags any candidate with `lib_sim >= marginal_upper` (default `0.85`).
      - Zero candidate-prior features; uses only shortlist-z-scored `w13c1_h2` and `glacier_v2`.
      - Requires finite raw scores in every active neural family (abstains on NaN/missing).
      - When both `tau_w13 is None` and `tau_g2 is None`, returns all-False (exact no-op).
    """
    lib_arr = np.asarray(lib_sim, dtype=np.float64)
    n = len(lib_arr)
    veto = np.zeros(n, dtype=bool)
    if n == 0 or n_mol <= 0:
        return veto
    if tau_w13 is None and tau_g2 is None:
        return veto

    upper = float(marginal_upper)
    if not math.isfinite(upper) or upper > MARGINAL_PROMO_UPPER + 1e-12:
        raise ValueError(
            f"marginal_upper must be finite and <= {MARGINAL_PROMO_UPPER}, got {marginal_upper!r}"
        )

    cut_arr = np.asarray(eff_cut, dtype=np.float64)
    if cut_arr.ndim == 0:
        cut_arr = np.full(n, float(cut_arr), dtype=np.float64)

    fin_lib = np.isfinite(lib_arr)
    marginal = fin_lib & (lib_arr >= cut_arr) & (lib_arr < upper)
    if not np.any(marginal):
        return veto

    fail = np.ones(n, dtype=bool)
    if tau_w13 is not None:
        if w13c1_h2 is None:
            return veto
        z_w13, valid_w13 = compute_shortlist_z_per_mol(
            mol, n_mol, w13c1_h2, in_shortlist=in_shortlist
        )
        fail &= valid_w13 & (z_w13 < -float(tau_w13))

    if tau_g2 is not None:
        if glacier_v2 is None:
            return veto
        z_g2, valid_g2 = compute_shortlist_z_per_mol(
            mol, n_mol, glacier_v2, in_shortlist=in_shortlist
        )
        fail &= valid_g2 & (z_g2 < -float(tau_g2))

    veto = marginal & fail
    # Hard safety assertion: never touch lib_sim >= 0.85
    veto &= lib_arr < MARGINAL_PROMO_UPPER
    return veto


def apply_marginal_promo_veto(
    mol: np.ndarray,
    n_mol: int,
    lib_sim: np.ndarray | None,
    eff_cut: float | np.ndarray,
    w13c1_h2: np.ndarray | None,
    glacier_v2: np.ndarray | None,
    *,
    enable_false_promo_guard: bool = False,
    in_shortlist: np.ndarray | None = None,
    tau_w13: float | None = None,
    tau_g2: float | None = None,
    marginal_upper: float = MARGINAL_PROMO_UPPER,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Unpromote vetoed marginal `[eff_cut, 0.85)` candidates by setting `lib_sim = NaN`.

    When `enable_false_promo_guard=False` or `lib_sim is None`, returns `(lib_sim, all_false)`
    without mutating or copying `lib_sim`.
    """
    if (not enable_false_promo_guard) or lib_sim is None:
        n = 0 if lib_sim is None else len(lib_sim)
        return lib_sim, np.zeros(n, dtype=bool)

    veto = compute_marginal_veto_mask(
        mol=mol,
        n_mol=n_mol,
        lib_sim=lib_sim,
        eff_cut=eff_cut,
        w13c1_h2=w13c1_h2,
        glacier_v2=glacier_v2,
        in_shortlist=in_shortlist,
        tau_w13=tau_w13,
        tau_g2=tau_g2,
        marginal_upper=marginal_upper,
    )
    if not np.any(veto):
        return np.asarray(lib_sim, dtype=np.float64).copy(), veto

    out_lib = np.asarray(lib_sim, dtype=np.float64).copy()
    out_lib[veto] = np.nan
    return out_lib, veto


def apply_soft_rank2_demotion(
    mol: np.ndarray,
    n_mol: int,
    perm: np.ndarray,
    promoted: np.ndarray,
    veto_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Soft Rank-2 Demotion: if a molecule's Rank-1 promoted hit is in `veto_mask`,
    swap Rank 1 and Rank 2 (demoting the marginal hit to Rank 2 instead of unpromoting it).

    Only affects molecules with >= 2 candidates where Rank 1 is both `promoted` and `veto_mask`,
    and Rank 2 is NOT in `veto_mask`.
    """
    perm_out = np.asarray(perm, dtype=np.int64).copy()
    prom_out = np.asarray(promoted, dtype=bool).copy()
    if len(perm_out) == 0 or not np.any(veto_mask):
        return perm_out, prom_out

    pm = np.asarray(mol, dtype=np.int64)[perm_out]
    starts = np.searchsorted(pm, np.arange(n_mol), side="left")
    ends = np.searchsorted(pm, np.arange(n_mol), side="right")

    for m in range(n_mol):
        s, e = int(starts[m]), int(ends[m])
        if e - s < 2:
            continue
        i0 = int(perm_out[s])
        i1 = int(perm_out[s + 1])
        if prom_out[i0] and veto_mask[i0] and (not veto_mask[i1]):
            perm_out[s], perm_out[s + 1] = i1, i0
            prom_out[i0] = False
    return perm_out, prom_out
