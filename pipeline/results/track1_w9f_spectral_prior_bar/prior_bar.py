"""Post-shortlist spectral-plausibility prior bar (#53a), near-tie npobt bar (#53b),
and standalone delta_max prior-spread soft cap (#53c) for W9-F kill-test.

Pure NumPy, zero production-file modifications, strict shortlist invariance
(`delta == 0.0` for all `~in_shortlist` rows), and strict `lambda * pop` preservation
in #53a (graveyard guard `w9d-patent-norman-prior-hygiene-03dec`).
"""
from __future__ import annotations

import numpy as np

LAM_BASE: float = 0.0143
Q_BASE: float = 1.0 / 3.0
NP_ANN_W: float = 0.5654
NP_PUB_W: float = 2.47
NPFLAG_W: float = 3.4011973816621555
NPOBT_W: float = 1.0986122886681098


def compute_shortlist_gap(
    mol_arr: np.ndarray,
    n_mol: int,
    in_shortlist: np.ndarray,
    sp_f: np.ndarray,
    *,
    shuffled: bool = False,
    seed: int = 20261203,
) -> np.ndarray:
    """Compute `gap(c) = max_{j in shortlist(mol)} sp_f(j) - sp_f(c) >= 0` for shortlisted rows
    (`0.0` for non-shortlisted rows). When `shuffled=True`, randomly permutes `gap` strictly
    within each molecule's shortlist (matched negative control)."""
    mol = np.asarray(mol_arr, dtype=np.int64)
    sl = np.asarray(in_shortlist, dtype=bool)
    sf = np.asarray(sp_f, dtype=np.float64)
    n = len(mol)
    gap = np.zeros(n, dtype=np.float64)
    if n == 0 or not sl.any():
        return gap

    max_sp = np.full(n_mol, -np.inf, dtype=np.float64)
    np.maximum.at(max_sp, mol[sl], sf[sl])
    gap[sl] = np.maximum(0.0, max_sp[mol[sl]] - sf[sl])

    if shuffled:
        rng = np.random.default_rng(int(seed))
        # Group shortlisted indices by molecule deterministically
        sl_idx = np.flatnonzero(sl)
        order = np.argsort(mol[sl_idx], kind="mergesort")
        sl_sorted = sl_idx[order]
        m_sorted = mol[sl_sorted]
        starts = np.searchsorted(m_sorted, np.arange(n_mol))
        ends = np.r_[starts[1:], len(sl_sorted)]
        for mi in range(n_mol):
            a, b = int(starts[mi]), int(ends[mi])
            if b - a > 1:
                idx_m = sl_sorted[a:b]
                gap[idx_m] = rng.permutation(gap[idx_m])
    return gap


def compute_pubchem_baseline(
    mol_arr: np.ndarray,
    n_mol: int,
    in_shortlist: np.ndarray,
    prior_db: np.ndarray,
    is_annotated: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Per-molecule `PubChem-only` baseline of `prior_db = prior - lam * pop` over shortlisted rows.

    Returns `(b_pub, n_zero_pub_mols)` where `b_pub` has shape `(n_mol,)`:
      - When a molecule has >= 1 PubChem-only shortlisted candidate: median of `prior_db`
        over its PubChem-only shortlisted candidates.
      - Deterministic fallback when a molecule has 0 PubChem-only shortlisted candidates:
        minimum of `prior_db` over all its shortlisted candidates (0.0 if shortlist is empty).
    """
    mol = np.asarray(mol_arr, dtype=np.int64)
    sl = np.asarray(in_shortlist, dtype=bool)
    pdb = np.asarray(prior_db, dtype=np.float64)
    ann = np.asarray(is_annotated, dtype=bool)

    b_pub = np.zeros(n_mol, dtype=np.float64)
    n_zero_pub = 0
    if len(mol) == 0 or not sl.any():
        return b_pub, n_mol

    sl_idx = np.flatnonzero(sl)
    order = np.argsort(mol[sl_idx], kind="mergesort")
    sl_sorted = sl_idx[order]
    m_sorted = mol[sl_sorted]
    starts = np.searchsorted(m_sorted, np.arange(n_mol))
    ends = np.r_[starts[1:], len(sl_sorted)]

    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        if b <= a:
            n_zero_pub += 1
            continue
        idx_m = sl_sorted[a:b]
        pub_m = idx_m[~ann[idx_m]]
        if len(pub_m) > 0:
            b_pub[mi] = float(np.median(pdb[pub_m]))
        else:
            n_zero_pub += 1
            b_pub[mi] = float(np.min(pdb[idx_m]))
    return b_pub, n_zero_pub


def apply_53a_spectral_bar(
    mol_arr: np.ndarray,
    n_mol: int,
    in_shortlist: np.ndarray,
    sp_f: np.ndarray,
    prior: np.ndarray,
    pop_term: np.ndarray,
    is_annotated: np.ndarray,
    *,
    tau: float,
    scale: float,
    decay: str = "exp",
    shuffled_gap: bool = False,
    seed: int = 20261203,
) -> np.ndarray:
    """#53a: Spectral-disagreement bar on annotated/vendor prior (`class_term + npflag + npobt`).

    Preserves `pop_term = lam * pop` identically and leaves non-shortlisted rows untouched (`delta == 0.0`).
    For shortlisted annotated candidates with `gap(c) > tau`, decays `excess = max(0, prior_db - b_pub(mol))`:
      - `decay == "exp"`:   `mult = exp(-(gap - tau) / scale)`
      - `decay == "hinge"`: `mult = max(0.0, 1.0 - (gap - tau) / scale)`
    Returns `delta` to add to `tot` (`delta == 0.0` when `tau == inf`).
    """
    n = len(mol_arr)
    if np.isposinf(tau):
        return np.zeros(n, dtype=np.float64)
    if scale <= 0.0 or not np.isfinite(scale):
        raise ValueError(f"scale must be finite > 0, got {scale!r}")
    if decay not in ("exp", "hinge"):
        raise ValueError(f"unsupported decay {decay!r}")

    mol = np.asarray(mol_arr, dtype=np.int64)
    sl = np.asarray(in_shortlist, dtype=bool)
    ann = np.asarray(is_annotated, dtype=bool)
    prior_db = np.asarray(prior, dtype=np.float64) - np.asarray(pop_term, dtype=np.float64)

    gap = compute_shortlist_gap(mol, n_mol, sl, sp_f, shuffled=shuffled_gap, seed=seed)
    b_pub, _ = compute_pubchem_baseline(mol, n_mol, sl, prior_db, ann)

    excess = np.where(sl & ann, np.maximum(0.0, prior_db - b_pub[mol]), 0.0)
    over = np.maximum(0.0, gap - float(tau))
    if decay == "exp":
        mult = np.where(gap > float(tau), np.exp(-over / float(scale)), 1.0)
    else:
        mult = np.where(gap > float(tau), np.maximum(0.0, 1.0 - over / float(scale)), 1.0)
    delta = -(1.0 - mult) * excess
    delta = np.where(sl, delta, 0.0)
    return delta


def apply_53b_npobt_bar(
    mol_arr: np.ndarray,
    n_mol: int,
    in_shortlist: np.ndarray,
    sp_f: np.ndarray,
    is_annotated: np.ndarray,
    is_obtainable: np.ndarray,
    *,
    m_thresh: float,
    ramp: str = "step",
    npobt_w: float = NPOBT_W,
    shuffled_gap: bool = False,
    seed: int = 20261203,
) -> np.ndarray:
    """#53b: Near-tie bar on the `+1.10` (`log 3`) `npobt` vendor boost.

    Restricts `npobt_w` for shortlisted `is_annotated & is_obtainable` candidates based on `gap(c)`:
      - `ramp == "step"`:        `gate = 1.0` if `gap <= m_thresh` else `0.0`
      - `ramp == "linear_0_m"`:  `gate = clip(1.0 - gap / m_thresh, 0.0, 1.0)`
      - `ramp == "exp_after_m"`: `gate = 1.0` if `gap <= m_thresh` else `exp(-(gap - m_thresh) / m_thresh)`
    Returns `delta = -npobt_w * (1.0 - gate)` on shortlisted `annotated & obtainable` rows (`0.0` elsewhere).
    """
    n = len(mol_arr)
    if np.isposinf(m_thresh):
        return np.zeros(n, dtype=np.float64)
    if m_thresh <= 0.0 or not np.isfinite(m_thresh):
        raise ValueError(f"m_thresh must be finite > 0, got {m_thresh!r}")
    if ramp not in ("step", "linear_0_m", "exp_after_m"):
        raise ValueError(f"unsupported ramp {ramp!r}")

    sl = np.asarray(in_shortlist, dtype=bool)
    ann = np.asarray(is_annotated, dtype=bool)
    obt = np.asarray(is_obtainable, dtype=bool)
    gap = compute_shortlist_gap(mol_arr, n_mol, sl, sp_f, shuffled=shuffled_gap, seed=seed)

    m_f = float(m_thresh)
    if ramp == "step":
        gate = np.where(gap <= m_f, 1.0, 0.0)
    elif ramp == "linear_0_m":
        gate = np.clip(1.0 - gap / m_f, 0.0, 1.0)
    else:
        over = np.maximum(0.0, gap - m_f)
        gate = np.where(gap <= m_f, 1.0, np.exp(-over / m_f))

    active = sl & ann & obt
    return np.where(active, -float(npobt_w) * (1.0 - gate), 0.0)


def apply_53c_prior_cap(
    mol_arr: np.ndarray,
    n_mol: int,
    in_shortlist: np.ndarray,
    prior: np.ndarray,
    *,
    delta_max: float,
    cap_type: str = "tanh",
) -> np.ndarray:
    """#53c: Standalone `delta_max` prior-spread soft/hard cap on shortlisted candidates.

    Bounds `diff(c) = prior(c) - min_{j in shortlist(mol)} prior(j) >= 0`:
      - `cap_type == "tanh"`: `capped = delta_max * tanh(diff / delta_max)`
      - `cap_type == "hard"`: `capped = min(diff, delta_max)`
    Returns `delta = (p_min + capped) - prior` on shortlisted rows (`0.0` elsewhere).
    """
    n = len(mol_arr)
    if np.isposinf(delta_max):
        return np.zeros(n, dtype=np.float64)
    if delta_max <= 0.0 or not np.isfinite(delta_max):
        raise ValueError(f"delta_max must be finite > 0, got {delta_max!r}")
    if cap_type not in ("tanh", "hard"):
        raise ValueError(f"unsupported cap_type {cap_type!r}")

    mol = np.asarray(mol_arr, dtype=np.int64)
    sl = np.asarray(in_shortlist, dtype=bool)
    pr = np.asarray(prior, dtype=np.float64)
    if n == 0 or not sl.any():
        return np.zeros(n, dtype=np.float64)

    p_min = np.full(n_mol, np.inf, dtype=np.float64)
    np.minimum.at(p_min, mol[sl], pr[sl])
    diff = np.where(sl, np.maximum(0.0, pr - p_min[mol]), 0.0)
    dm = float(delta_max)
    if cap_type == "tanh":
        capped = dm * np.tanh(diff / dm)
    else:
        capped = np.minimum(diff, dm)
    delta = np.where(sl, (p_min[mol] + capped) - pr, 0.0)
    return delta


def build_counterfactual_state(
    mol_arr: np.ndarray,
    n_mol: int,
    in_shortlist: np.ndarray,
    is_ans: np.ndarray,
    prior: np.ndarray,
    pop_term: np.ndarray,
    is_annotated: np.ndarray,
    is_obtainable: np.ndarray,
    np_vals: np.ndarray,
    mol_mask_apply: np.ndarray,
    *,
    mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct exact post-shortlist counterfactual `(prior_cf, pop_cf, ann_cf, obt_cf)` for
    molecules where `mol_mask_apply[mi]` is True, leaving rivals' flags/literature untouched.

    Modes:
      - `"pseudo_pubchem_only"` (`rare_view.md:269`): re-class each targeted annotated answer
        as PubChem-only (`ann=False`, `obt=False`, `pmid=patent=0 -> pop=0`), computing its
        exact PubChem-only class term from `C_pub(m) = prior_db(j) - NP_PUB_W * np_score(j)`
        plus the exact normalization shift `-log1p(exp(NP_PUB_W * np_ans + C_pub) / Q_BASE)`.
      - `"pseudo_non_obt"`: set `is_obtainable=False` on each targeted obtainable annotated
        answer and subtract `NPOBT_W` from its prior.
    """
    if mode not in ("pseudo_pubchem_only", "pseudo_non_obt"):
        raise ValueError(f"unsupported counterfactual mode {mode!r}")

    mol = np.asarray(mol_arr, dtype=np.int64)
    sl = np.asarray(in_shortlist, dtype=bool)
    ans = np.asarray(is_ans, dtype=bool)
    pr_cf = np.asarray(prior, dtype=np.float64).copy()
    pop_cf = np.asarray(pop_term, dtype=np.float64).copy()
    ann_cf = np.asarray(is_annotated, dtype=bool).copy()
    obt_cf = np.asarray(is_obtainable, dtype=bool).copy()
    npv = np.asarray(np_vals, dtype=np.float64)
    apply_m = np.asarray(mol_mask_apply, dtype=bool)
    prior_db = pr_cf - pop_cf

    if mode == "pseudo_non_obt":
        target = sl & ans & ann_cf & obt_cf & apply_m[mol]
        obt_cf[target] = False
        pr_cf[target] = pr_cf[target] - NPOBT_W
        return pr_cf, pop_cf, ann_cf, obt_cf

    # pseudo_pubchem_only
    order = np.argsort(mol, kind="mergesort")
    m_sorted = mol[order]
    starts = np.searchsorted(m_sorted, np.arange(n_mol))
    ends = np.r_[starts[1:], len(order)]

    for mi in range(n_mol):
        if not apply_m[mi]:
            continue
        a, b = int(starts[mi]), int(ends[mi])
        if b <= a:
            continue
        idx_m = order[a:b]
        ans_rows = idx_m[ans[idx_m] & sl[idx_m]]
        if len(ans_rows) == 0:
            continue
        ai = int(ans_rows[0])
        if not ann_cf[ai]:
            # Already PubChem-only: zero its literature counts only
            pr_cf[ai] = pr_cf[ai] - pop_cf[ai]
            pop_cf[ai] = 0.0
            continue

        # Estimate exact C_pub(mi) from existing PubChem-only rows of this molecule
        pub_rows = idx_m[~ann_cf[idx_m]]
        # Missing NP_score falls back to molecule mean of finite np_vals (matching structure_prior.share_spread)
        fin_m = np.isfinite(npv[idx_m])
        mol_np_mean = float(np.mean(npv[idx_m[fin_m]])) if fin_m.any() else 0.0
        np_ans = float(npv[ai]) if np.isfinite(npv[ai]) else mol_np_mean

        if len(pub_rows) > 0:
            np_pub = np.where(np.isfinite(npv[pub_rows]), npv[pub_rows], mol_np_mean)
            c_pub_old = float(np.median(prior_db[pub_rows] - NP_PUB_W * np_pub))
            # Exact normalization shift from adding the answer into PubChem-only class
            log_ratio = NP_PUB_W * np_ans + c_pub_old - np.log(Q_BASE)
            shift = float(np.logaddexp(0.0, log_ratio))  # log(1 + exp(log_ratio))
            c_pub_new = c_pub_old - shift
            pr_cf[pub_rows] = pr_cf[pub_rows] - shift
            pr_cf[ai] = NP_PUB_W * np_ans + c_pub_new
        else:
            # Sole PubChem-only candidate in molecule -> takes full share Q_BASE
            pr_cf[ai] = float(np.log(Q_BASE))

        ann_cf[ai] = False
        obt_cf[ai] = False
        pop_cf[ai] = 0.0

    return pr_cf, pop_cf, ann_cf, obt_cf
