"""Shared 0-CU library-promotion guard mechanisms (Arms 1-4) for Wave 22B (`w22b-lib-promotion-guard`).

All functions are pure NumPy, operate molecule-by-molecule on post-BDN `0.501` scores without
modifying spectral-to-prior ratios (0% prior shrinkage, non-negative library evidence weights >= 0),
and expose a unified `(perm, promoted)` contract identical to `pipeline.isomer_rank.score.order`.

Zero CASMI reads. Zero production file edits.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from pipeline.isomer_rank import score as rank_score

_BASE_SCORE_ORDER = rank_score.order


@dataclass(frozen=True)
class GuardConfig:
    """Self-contained specification for one library-promotion policy (Baseline or Arms 1-4)."""

    name: str
    arm: str  # "baseline" | "arm1" | "arm2" | "arm3" | "arm4a" | "arm4b"

    # --- Arm 1: Pure library cutoff / quality tightening ---
    cutoff_override: float | None = None
    light_cutoff_override: float | None = None
    cross_cutoff_bump: float = 0.0  # added to cutoff for cross-adduct-only matches (or >= 1.0 to disable)
    aux_lib_col: str | None = None  # e.g. "lib_v2_lcos60", "lib_v2_lcos70", "lib_v2_mm5", "lib_v2_exact"
    max_prom_count: int | None = None  # if n_prom > max_prom_count, demote all promoted (ambiguity filter)

    # --- Arm 2: Neural-disagreement veto / Rank-2 hedge on borderline promotions ---
    tau_lock: float = 0.0  # lib >= tau_lock is locked (never vetoed); <= 0 disables Arm 2 veto; >= 1.01 vets all
    veto_metric: str = "dscore"  # "dscore" | "z_score" | "dsp" | "z_sp" | "rank" | "not_in_sl"
    veto_thr: float = 1e9  # threshold for veto_metric (strict >= for gaps, > for rank)
    veto_action: str = "demote"  # "demote" | "hedge_r2"
    min_sp_lead: float | None = None  # optional zero-prior guard: require sp(r1) - sp(c) >= min_sp_lead to veto
    veto_only_multi: bool = False  # if True, veto only when n_prom >= 2
    veto_multi_scale: float = 1.0  # multiply veto_thr by this when n_prom >= 2 (e.g. 0.5 = easier to veto ambiguous)

    # --- Arm 3: Neural-guided ordering inside multi-candidate promoted bands ---
    tie_band: float = 0.0  # exact score.order library_tie_band
    prom_blend_mode: str = "none"  # "none" | "score" | "z_score" | "z_sp" | "sp"
    prom_blend_alpha: float = 0.0  # within promoted band, order by lib + alpha * signal (non-negative)

    # --- Arm 4B: Unified finite log-odds bonus on promoted candidates ONLY ---
    soft_bonus_base: float | None = None  # if not None, promoted c with lib < tau_lock gets tot + b0 + b1*(lib - cut)
    soft_bonus_slope: float = 0.0
    soft_bonus_ambig_scale: float = 1.0  # multiply bonus when n_prom >= 2
    soft_bonus_hedge_r2: bool = False  # if unpromoted neural R1 wins Rank 1, hedge top promoted at Rank 2
    soft_bonus_use_sp: bool = False  # if True, compare pure sp_pf margin instead of tot (no prior advantage)


def _shortlist_zscore(vals: np.ndarray, in_sl: np.ndarray | None) -> np.ndarray:
    """Standardize candidate scores using the molecule's shortlist mean/std (fallback to all finite)."""
    v = np.asarray(vals, dtype=np.float64)
    n = len(v)
    if n < 2:
        return np.zeros(n, dtype=np.float64)
    ref_mask = np.isfinite(v) if in_sl is None else (np.isfinite(v) & np.asarray(in_sl, dtype=bool))
    if ref_mask.sum() < 2:
        ref_mask = np.isfinite(v)
    if ref_mask.sum() < 2:
        return np.zeros(n, dtype=np.float64)
    ref_v = v[ref_mask]
    mu = float(ref_v.mean())
    sd = float(ref_v.std())
    if sd < 1e-12:
        return np.zeros(n, dtype=np.float64)
    out = np.zeros(n, dtype=np.float64)
    fin = np.isfinite(v)
    out[fin] = (v[fin] - mu) / sd
    return out


def order_molecule_guarded(
    tot: np.ndarray,
    frank: np.ndarray,
    lib: np.ndarray | None,
    cut: float | np.ndarray,
    cfg: GuardConfig,
    *,
    sp_pf: np.ndarray | None = None,
    in_sl: np.ndarray | None = None,
    is_light: bool = False,
    lib_exact: np.ndarray | None = None,
    rng_null: np.random.Generator | None = None,
    null_mode: str = "shuffle_neural",
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(perm, promoted)` for one molecule under `cfg`, matching `score.order` contract.

    Parameters
    ----------
    tot : (M,) float64
        Post-BDN `0.501` candidate scores (unchanged; 0% prior shrinkage).
    frank : (M,) int64
        Formula rank tie-breaker.
    lib : (M,) float64 or None
        Library similarity scores (NaN if no match).
    cut : float or (M,) float64
        Base per-candidate promotion cutoff (e.g. 0.75 / 0.80 light / 0.90 e180).
    cfg : GuardConfig
        Promotion guard policy.
    sp_pf : (M,) float64 or None
        Zero-prior spectral+formula score (`tot - prior`). Falls back to `tot` if None.
    in_sl : (M,) bool or None
        Shortlist membership mask (for stable z-score standardization & `not_in_sl` checks).
    is_light : bool
        Whether the molecule is light (`<= 348/350 Da`) for Arm 1 `light_cutoff_override`.
    lib_exact : (M,) float64 or None
        Same-adduct-only library similarity (for Arm 1 `cross_cutoff_bump`).
    rng_null : np.random.Generator or None
        Optional RNG for P3 shuffled-spectrum null control.
    null_mode : str
        - `"shuffle_neural"`: permute the neural signal seen by the guard's veto/tie-break logic
          within the shortlist (keeping actual post-demotion ranking from real `tot` so we test
          whether the guard's decision signal itself has real discriminative power!).
        - `"shuffle_all_neural"`: permute the neural signal seen by the guard AND inside Arm 3.
    """
    n = len(tot)
    if n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=bool)

    tot_clean = np.nan_to_num(np.asarray(tot, dtype=np.float64), nan=-1e9)
    fr_arr = np.asarray(frank, dtype=np.int64)
    mol0 = np.zeros(n, dtype=np.int64)

    if lib is None:
        return _BASE_SCORE_ORDER(mol0, tot_clean, fr_arr, None, 0.75)

    lib_arr = np.asarray(lib, dtype=np.float64)
    cut_arr = (
        np.full(n, float(cut), dtype=np.float64)
        if np.ndim(cut) == 0
        else np.asarray(cut, dtype=np.float64).copy()
    )

    # Exact baseline fast path (bit-for-bit identical to rank_score.order!)
    if cfg.arm == "baseline":
        return _BASE_SCORE_ORDER(mol0, tot_clean, fr_arr, lib_arr, cut_arr)

    # --- Step 1: Effective cutoff (Arm 1 overrides) ---
    if cfg.cutoff_override is not None:
        cut_arr = np.maximum(cut_arr, float(cfg.cutoff_override))
    if cfg.light_cutoff_override is not None and is_light:
        cut_arr = np.maximum(cut_arr, float(cfg.light_cutoff_override))
    if cfg.cross_cutoff_bump > 0.0 and lib_exact is not None:
        lex = np.asarray(lib_exact, dtype=np.float64)
        is_cross_only = np.isfinite(lib_arr) & (~(np.isfinite(lex) & (lex >= cut_arr)))
        cut_arr = np.where(is_cross_only, np.minimum(1.01, cut_arr + float(cfg.cross_cutoff_bump)), cut_arr)

    raw_prom = np.isfinite(lib_arr) & (lib_arr >= cut_arr)
    if not raw_prom.any():
        return _BASE_SCORE_ORDER(mol0, tot_clean, fr_arr, None, 0.75)

    n_prom = int(raw_prom.sum())

    # Arm 1 ambiguity count filter
    if cfg.max_prom_count is not None and n_prom > int(cfg.max_prom_count):
        return _BASE_SCORE_ORDER(mol0, tot_clean, fr_arr, None, 0.75)

    # Pure Arm 1 fast path (no neural interaction)
    if cfg.arm == "arm1":
        return _BASE_SCORE_ORDER(mol0, tot_clean, fr_arr, lib_arr, cut_arr)

    # Build neural decision views (optionally permuted for P3 null control!)
    sp_clean = (
        np.nan_to_num(np.asarray(sp_pf, dtype=np.float64), nan=-1e9)
        if sp_pf is not None
        else tot_clean
    )
    in_sl_arr = np.asarray(in_sl, dtype=bool) if in_sl is not None else np.ones(n, dtype=bool)

    tot_dec = tot_clean
    sp_dec = sp_clean
    sl_dec = in_sl_arr
    if rng_null is not None:
        # Permute candidate-to-neural correspondence within shortlist (and separately outside shortlist)
        # so neural scores seen by the guard carry ZERO true spectrum-to-candidate information!
        perm_null = np.arange(n, dtype=np.int64)
        sl_idx = np.flatnonzero(in_sl_arr)
        if len(sl_idx) > 1:
            perm_null[sl_idx] = rng_null.permutation(sl_idx)
        tot_dec = tot_clean[perm_null]
        sp_dec = sp_clean[perm_null]
        if null_mode == "shuffle_full":
            # Also permute non-shortlist vs shortlist membership among top candidates
            sl_dec = in_sl_arr[perm_null]

    # --- Arm 4B: Unified Finite Log-Odds Bonus on Promoted Candidates ONLY ---
    if cfg.soft_bonus_base is not None:
        b0 = float(cfg.soft_bonus_base)
        b1 = float(cfg.soft_bonus_slope)
        if b0 < 0.0 or b1 < 0.0:
            raise ValueError("Library bonus weights must be >= 0")
        amb_s = float(cfg.soft_bonus_ambig_scale) if n_prom >= 2 else 1.0

        # Candidates above tau_lock stay hard-promoted (if tau_lock > 0 and <= 1.0)
        hard_mask = raw_prom & (lib_arr >= float(cfg.tau_lock)) if (cfg.tau_lock > 0.0 and cfg.tau_lock <= 1.0) else np.zeros(n, dtype=bool)
        soft_mask = raw_prom & (~hard_mask)

        # Compute effective combined score for ordering
        eff_score = tot_clean.copy()
        if soft_mask.any():
            bonus = np.where(
                soft_mask,
                amb_s * (b0 + b1 * np.maximum(0.0, np.nan_to_num(lib_arr, nan=0.0) - cut_arr)),
                0.0,
            )
            if rng_null is not None:
                # Under P3 null: decide whether neural R1 beats each soft-promoted candidate using
                # shuffled `tot_dec`! If neural R1 beats it under `tot_dec + bonus`, demote it;
                # otherwise keep it promoted. This isolates the neural signal cleanly!
                dec_score = tot_dec + bonus
                if cfg.soft_bonus_use_sp:
                    dec_score = sp_dec + bonus
                r1_dec = int(np.lexsort((np.arange(n), fr_arr, -dec_score))[0])
                if not soft_mask[r1_dec] and not hard_mask.any():
                    # Guard thinks unpromoted won -> demote soft_mask (or hedge_r2)
                    if cfg.soft_bonus_hedge_r2:
                        return _apply_hedge_r2(tot_clean, fr_arr, lib_arr, raw_prom, cfg, tot_dec=tot_dec, sp_dec=sp_dec, in_sl=sl_dec)
                    return _BASE_SCORE_ORDER(mol0, tot_clean, fr_arr, None, 0.75)
                # Guard thinks promoted won -> keep promoted (ordered by dec_score within promoted!)
                return _order_promoted_band(tot_clean, fr_arr, lib_arr, raw_prom, dec_score=dec_score)

            if cfg.soft_bonus_use_sp:
                # Zero-prior check: compare sp_pf + bonus vs max unpromoted sp_pf
                sp_eff = sp_clean + bonus
                top_p = int(np.flatnonzero(soft_mask)[np.argmax(sp_eff[soft_mask])])
                unp_idx = np.flatnonzero(~raw_prom)
                if len(unp_idx) > 0 and float(sp_clean[unp_idx].max()) > float(sp_eff[top_p]) and not hard_mask.any():
                    if cfg.soft_bonus_hedge_r2:
                        return _apply_hedge_r2(tot_clean, fr_arr, lib_arr, raw_prom, cfg, tot_dec=tot_dec, sp_dec=sp_dec, in_sl=sl_dec)
                    return _BASE_SCORE_ORDER(mol0, tot_clean, fr_arr, None, 0.75)
                # Promoted wins (or hard_mask present): order hard first, then soft by sp_eff, then rest by tot
                return _order_hard_soft(tot_clean, fr_arr, lib_arr, hard_mask, soft_mask, sp_eff)

            eff_score = tot_clean + bonus

        if hard_mask.any():
            # Hard-promoted stay on top (ordered by lib desc / tie_band), rest by eff_score
            perm, prom = _BASE_SCORE_ORDER(
                mol0, eff_score, fr_arr, np.where(hard_mask, lib_arr, np.nan), cut_arr,
                library_tie_band=float(cfg.tie_band),
            )
            return perm, prom

        # No hard-promoted candidates: rank by eff_score
        rows = np.arange(n, dtype=np.int64)
        perm = np.lexsort((rows, fr_arr, -eff_score))
        top_is_prom = bool(raw_prom[perm[0]])
        if not top_is_prom and cfg.soft_bonus_hedge_r2:
            # Neural R1 won Rank 1; hedge best promoted candidate at Rank 2!
            prom_idx = np.flatnonzero(raw_prom)
            best_p = int(prom_idx[np.lexsort((prom_idx, fr_arr[prom_idx], -eff_score[prom_idx]))[0]])
            r1 = int(perm[0])
            rest = [int(r) for r in perm[1:] if int(r) != best_p]
            new_perm = np.array([r1, best_p, *rest], dtype=np.int64)
            new_prom = np.zeros(n, dtype=bool)
            new_prom[best_p] = True
            return new_perm, new_prom

        # Mark only leading contiguous promoted candidates as promoted=True (so LIR never blocks deep slots)
        new_prom = np.zeros(n, dtype=bool)
        for r in perm:
            if raw_prom[r]:
                new_prom[r] = True
            else:
                break
        return perm, new_prom

    # --- Step 2 (Arm 3 / Arm 4A): Order within the promoted band ---
    prom_idx = np.flatnonzero(raw_prom)
    if len(prom_idx) >= 2 and (cfg.tie_band > 0.0 or cfg.prom_blend_mode != "none"):
        prom_order_local = _rank_within_promoted(
            prom_idx, tot_dec, sp_dec, fr_arr, lib_arr, sl_dec,
            tie_band=float(cfg.tie_band),
            blend_mode=str(cfg.prom_blend_mode),
            blend_alpha=float(cfg.prom_blend_alpha),
        )
        prom_sorted = prom_idx[prom_order_local]
    else:
        # Exact legacy order inside promoted band: lib desc, tot desc, frank asc, row asc
        loc_ord = np.lexsort((prom_idx, fr_arr[prom_idx], -tot_clean[prom_idx], -lib_arr[prom_idx]))
        prom_sorted = prom_idx[loc_ord]

    # Pure Arm 3 fast path (no veto)
    if cfg.arm == "arm3" or cfg.tau_lock <= 0.0:
        return _assemble_prom_plus_rest(prom_sorted, tot_clean, fr_arr, n)

    # --- Step 3 (Arm 2 / Arm 4A): Neural-disagreement veto / Rank-2 hedge ---
    if cfg.veto_only_multi and n_prom < 2:
        return _assemble_prom_plus_rest(prom_sorted, tot_clean, fr_arr, n)

    # Evaluate neural disagreement against each promoted candidate (or top promoted candidate)
    z_tot_dec = _shortlist_zscore(tot_dec, sl_dec)
    z_sp_dec = _shortlist_zscore(sp_dec, sl_dec)

    rows_all = np.arange(n, dtype=np.int64)
    perm_tot_dec = np.lexsort((rows_all, fr_arr, -tot_dec))
    perm_sp_dec = np.lexsort((rows_all, fr_arr, -sp_dec))
    r1_tot_dec = int(perm_tot_dec[0])
    r1_sp_dec = int(perm_sp_dec[0])
    rank_tot_dec = np.empty(n, dtype=np.int64)
    rank_tot_dec[perm_tot_dec] = np.arange(1, n + 1, dtype=np.int64)

    eff_thr = float(cfg.veto_thr) * (float(cfg.veto_multi_scale) if n_prom >= 2 else 1.0)

    def _is_vetoed(c_idx: int) -> bool:
        if float(lib_arr[c_idx]) >= float(cfg.tau_lock):
            return False
        if cfg.min_sp_lead is not None:
            # Zero-prior spectral agreement guard: never veto purely from DB prior!
            if float(sp_dec[r1_tot_dec] - sp_dec[c_idx]) < float(cfg.min_sp_lead):
                return False
        m = cfg.veto_metric
        if m == "dscore":
            return float(tot_dec[r1_tot_dec] - tot_dec[c_idx]) >= eff_thr
        if m == "z_score":
            return float(z_tot_dec[r1_tot_dec] - z_tot_dec[c_idx]) >= eff_thr
        if m == "dsp":
            return float(sp_dec[r1_sp_dec] - sp_dec[c_idx]) >= eff_thr
        if m == "z_sp":
            return float(z_sp_dec[r1_sp_dec] - z_sp_dec[c_idx]) >= eff_thr
        if m == "rank":
            return int(rank_tot_dec[c_idx]) > int(round(eff_thr))
        if m == "not_in_sl":
            return not bool(sl_dec[c_idx])
        raise ValueError(f"Unknown veto_metric: {m!r}")

    if cfg.veto_action == "demote":
        kept_prom = [int(c) for c in prom_sorted if not _is_vetoed(int(c))]
        if not kept_prom:
            return _BASE_SCORE_ORDER(mol0, tot_clean, fr_arr, None, 0.75)
        return _assemble_prom_plus_rest(np.asarray(kept_prom, dtype=np.int64), tot_clean, fr_arr, n)

    if cfg.veto_action == "hedge_r2":
        top_p = int(prom_sorted[0])
        if not _is_vetoed(top_p):
            # Also demote any secondary vetoed candidates behind top_p so clean top-k
            kept_prom = [top_p] + [int(c) for c in prom_sorted[1:] if not _is_vetoed(int(c))]
            return _assemble_prom_plus_rest(np.asarray(kept_prom, dtype=np.int64), tot_clean, fr_arr, n)
        # Top promoted candidate `top_p` IS vetoed!
        # Check if any OTHER promoted candidate survives (not vetoed) -> if so, promote it!
        survivors = [int(c) for c in prom_sorted[1:] if not _is_vetoed(int(c))]
        if survivors:
            return _assemble_prom_plus_rest(np.asarray(survivors, dtype=np.int64), tot_clean, fr_arr, n)
        # All promoted candidates vetoed -> Rank 1 = real neural R1, Rank 2 = top_p hedge!
        perm_real = np.lexsort((rows_all, fr_arr, -tot_clean))
        r1_real = int(perm_real[0])
        if r1_real == top_p:
            # Already Rank 1 under neural ranker anyway
            return _BASE_SCORE_ORDER(mol0, tot_clean, fr_arr, None, 0.75)
        rest = [int(r) for r in perm_real[1:] if int(r) != top_p]
        new_perm = np.array([r1_real, top_p, *rest], dtype=np.int64)
        new_prom = np.zeros(n, dtype=bool)
        new_prom[top_p] = True
        return new_perm, new_prom

    raise ValueError(f"Unknown veto_action: {cfg.veto_action!r}")


def _rank_within_promoted(
    prom_idx: np.ndarray,
    tot: np.ndarray,
    sp_pf: np.ndarray,
    frank: np.ndarray,
    lib: np.ndarray,
    in_sl: np.ndarray,
    *,
    tie_band: float,
    blend_mode: str,
    blend_alpha: float,
) -> np.ndarray:
    """Return local ordering indices into `prom_idx`."""
    p_lib = lib[prom_idx]
    p_tot = tot[prom_idx]
    p_fr = frank[prom_idx]
    if blend_mode != "none" and blend_alpha > 0.0:
        if blend_mode == "score":
            sig = p_tot
        elif blend_mode == "sp":
            sig = sp_pf[prom_idx]
        elif blend_mode == "z_score":
            sig = _shortlist_zscore(tot, in_sl)[prom_idx]
        elif blend_mode == "z_sp":
            sig = _shortlist_zscore(sp_pf, in_sl)[prom_idx]
        else:
            raise ValueError(f"Unknown prom_blend_mode: {blend_mode!r}")
        comb = p_lib + float(blend_alpha) * sig
        return np.lexsort((prom_idx, p_fr, -p_tot, -comb))
    if tie_band > 0.0:
        max_l = float(np.max(p_lib))
        tier = np.floor(np.maximum(0.0, max_l - p_lib) / float(tie_band) + 1e-12)
        return np.lexsort((prom_idx, p_fr, -p_tot, tier))
    return np.lexsort((prom_idx, p_fr, -p_tot, -p_lib))


def _assemble_prom_plus_rest(
    prom_sorted: np.ndarray,
    tot_clean: np.ndarray,
    fr_arr: np.ndarray,
    n: int,
) -> tuple[np.ndarray, np.ndarray]:
    prom_mask = np.zeros(n, dtype=bool)
    prom_mask[prom_sorted] = True
    rest_idx = np.flatnonzero(~prom_mask)
    if len(rest_idx):
        rest_ord = np.lexsort((rest_idx, fr_arr[rest_idx], -tot_clean[rest_idx]))
        rest_sorted = rest_idx[rest_ord]
        perm = np.concatenate([prom_sorted, rest_sorted]).astype(np.int64)
    else:
        perm = prom_sorted.astype(np.int64)
    return perm, prom_mask


def _order_promoted_band(
    tot_clean: np.ndarray,
    fr_arr: np.ndarray,
    lib_arr: np.ndarray,
    raw_prom: np.ndarray,
    *,
    dec_score: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    prom_idx = np.flatnonzero(raw_prom)
    loc_ord = np.lexsort((prom_idx, fr_arr[prom_idx], -tot_clean[prom_idx], -dec_score[prom_idx]))
    return _assemble_prom_plus_rest(prom_idx[loc_ord], tot_clean, fr_arr, len(tot_clean))


def _order_hard_soft(
    tot_clean: np.ndarray,
    fr_arr: np.ndarray,
    lib_arr: np.ndarray,
    hard_mask: np.ndarray,
    soft_mask: np.ndarray,
    sp_eff: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(tot_clean)
    h_idx = np.flatnonzero(hard_mask)
    h_sorted = h_idx[np.lexsort((h_idx, fr_arr[h_idx], -tot_clean[h_idx], -lib_arr[h_idx]))] if len(h_idx) else np.zeros(0, dtype=np.int64)
    s_idx = np.flatnonzero(soft_mask)
    s_sorted = s_idx[np.lexsort((s_idx, fr_arr[s_idx], -tot_clean[s_idx], -sp_eff[s_idx]))] if len(s_idx) else np.zeros(0, dtype=np.int64)
    prom_sorted = np.concatenate([h_sorted, s_sorted]).astype(np.int64)
    return _assemble_prom_plus_rest(prom_sorted, tot_clean, fr_arr, n)


def _apply_hedge_r2(
    tot_clean: np.ndarray,
    fr_arr: np.ndarray,
    lib_arr: np.ndarray,
    raw_prom: np.ndarray,
    cfg: GuardConfig,
    *,
    tot_dec: np.ndarray,
    sp_dec: np.ndarray,
    in_sl: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(tot_clean)
    prom_idx = np.flatnonzero(raw_prom)
    loc_ord = np.lexsort((prom_idx, fr_arr[prom_idx], -tot_dec[prom_idx], -lib_arr[prom_idx]))
    top_p = int(prom_idx[loc_ord[0]])
    rows_all = np.arange(n, dtype=np.int64)
    perm_real = np.lexsort((rows_all, fr_arr, -tot_clean))
    r1_real = int(perm_real[0])
    if r1_real == top_p:
        return perm_real, np.zeros(n, dtype=bool)
    rest = [int(r) for r in perm_real[1:] if int(r) != top_p]
    new_perm = np.array([r1_real, top_p, *rest], dtype=np.int64)
    new_prom = np.zeros(n, dtype=bool)
    new_prom[top_p] = True
    return new_perm, new_prom


def build_arm_catalog() -> list[GuardConfig]:
    """Build principled, low-dimensional, pre-registered candidate catalog across Arms 1, 2, 3, 4A, 4B."""
    arms: list[GuardConfig] = [
        GuardConfig(name="baseline_0501", arm="baseline"),
    ]

    # --- ARM 1: Pure library cutoff / quality tightening (no neural interaction) ---
    for cut in (0.78, 0.80, 0.82, 0.85, 0.88, 0.90, 0.92):
        arms.append(GuardConfig(name=f"A1_cut{cut:.2f}", arm="arm1", cutoff_override=cut))
    for lcut in (0.85, 0.88, 0.90):
        arms.append(GuardConfig(name=f"A1_lcut{lcut:.2f}", arm="arm1", light_cutoff_override=lcut))
    for col, tag in (
        ("lib_v2_lcos60", "lcos60"),
        ("lib_v2_lcos65", "lcos65"),
        ("lib_v2_lcos70", "lcos70"),
        ("lib_v2_lcos75", "lcos75"),
        ("lib_v2_mm5", "mm5"),
        ("lib_v2_mm6", "mm6"),
        ("lib_v2_exact", "same_adduct_only"),
    ):
        arms.append(GuardConfig(name=f"A1_{tag}", arm="arm1", aux_lib_col=col))
    for bump in (0.05, 0.10):
        arms.append(GuardConfig(name=f"A1_crossbump{bump:.2f}", arm="arm1", cross_cutoff_bump=bump))
    for mpc in (1, 2):
        arms.append(GuardConfig(name=f"A1_maxprom{mpc}", arm="arm1", max_prom_count=mpc))

    # --- ARM 2: Neural-disagreement veto & Rank-2 hedge (clean low-dim grid) ---
    # 2A: Raw score_0501 margin (with and without zero-prior spectral agreement guard!)
    for action, atag in (("demote", "dem"), ("hedge_r2", "hr2")):
        for tau in (0.88, 0.90, 0.95, 1.01):
            t_tag = "all" if tau > 1.0 else f"t{int(round(tau * 100))}"
            for thr in (1.5, 2.0, 2.5, 3.0, 4.0):
                arms.append(GuardConfig(
                    name=f"A2_{atag}_dsc{thr:.1f}_{t_tag}", arm="arm2",
                    tau_lock=tau, veto_metric="dscore", veto_thr=thr, veto_action=action,
                ))
            for thr in (1.0, 1.5, 2.0, 2.5, 3.0):
                for sp_l, stag in ((0.0, "sp0"), (0.5, "sp05"), (1.0, "sp10")):
                    arms.append(GuardConfig(
                        name=f"A2_{atag}_dsc{thr:.1f}_{stag}_{t_tag}", arm="arm2",
                        tau_lock=tau, veto_metric="dscore", veto_thr=thr, veto_action=action,
                        min_sp_lead=sp_l,
                    ))
    # 2B: Shortlist z-score margin (with and without zero-prior spectral agreement guard!)
    for action, atag in (("demote", "dem"), ("hedge_r2", "hr2")):
        for tau in (0.90, 0.95, 1.01):
            t_tag = "all" if tau > 1.0 else f"t{int(round(tau * 100))}"
            for thr in (0.50, 0.75, 1.00, 1.50, 2.00):
                arms.append(GuardConfig(
                    name=f"A2_{atag}_zsc{thr:.2f}_{t_tag}", arm="arm2",
                    tau_lock=tau, veto_metric="z_score", veto_thr=thr, veto_action=action,
                ))
                arms.append(GuardConfig(
                    name=f"A2_{atag}_zsc{thr:.2f}_sp0_{t_tag}", arm="arm2",
                    tau_lock=tau, veto_metric="z_score", veto_thr=thr, veto_action=action,
                    min_sp_lead=0.0,
                ))
    # 2C: Pure zero-prior spectral margin (dsp & z_sp)
    for action, atag in (("demote", "dem"), ("hedge_r2", "hr2")):
        for tau in (0.90, 0.95, 1.01):
            t_tag = "all" if tau > 1.0 else f"t{int(round(tau * 100))}"
            for thr in (1.5, 2.5, 3.5):
                arms.append(GuardConfig(
                    name=f"A2_{atag}_dsp{thr:.1f}_{t_tag}", arm="arm2",
                    tau_lock=tau, veto_metric="dsp", veto_thr=thr, veto_action=action,
                ))
            for thr in (0.75, 1.25, 1.75):
                arms.append(GuardConfig(
                    name=f"A2_{atag}_zsp{thr:.2f}_{t_tag}", arm="arm2",
                    tau_lock=tau, veto_metric="z_sp", veto_thr=thr, veto_action=action,
                ))
    # 2D: Rank-based veto (with optional sp0 guard)
    for action, atag in (("demote", "dem"), ("hedge_r2", "hr2")):
        for tau in (0.88, 0.90, 0.95, 1.01):
            t_tag = "all" if tau > 1.0 else f"t{int(round(tau * 100))}"
            for rmax in (1, 2, 3):
                arms.append(GuardConfig(
                    name=f"A2_{atag}_rk{rmax}_{t_tag}", arm="arm2",
                    tau_lock=tau, veto_metric="rank", veto_thr=float(rmax), veto_action=action,
                ))
                arms.append(GuardConfig(
                    name=f"A2_{atag}_rk{rmax}_sp0_{t_tag}", arm="arm2",
                    tau_lock=tau, veto_metric="rank", veto_thr=float(rmax), veto_action=action,
                    min_sp_lead=0.0,
                ))

    # --- ARM 3: Neural-guided ordering inside multi-candidate promoted bands ---
    for tb in (0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 1.00):
        arms.append(GuardConfig(name=f"A3_tb{tb:.2f}", arm="arm3", tie_band=tb))
    for bm, alphas in (
        ("z_score", (0.02, 0.05, 0.10, 0.20, 0.50)),
        ("z_sp", (0.02, 0.05, 0.10, 0.20, 0.50)),
        ("score", (0.01, 0.02, 0.05, 0.10)),
    ):
        for al in alphas:
            arms.append(GuardConfig(
                name=f"A3_bl_{bm}_a{al:.2f}", arm="arm3",
                prom_blend_mode=bm, prom_blend_alpha=al,
            ))

    # --- ARM 4A: Explicit Hybrid (Arm 3 blend + Arm 2 veto/Rank-2 hedge + optional max_prom_count=2) ---
    for bm, al, btag in (
        ("z_score", 0.10, "bz10"),
        ("score", 0.01, "bs01"),
        ("score", 0.02, "bs02"),
    ):
        for mpc, mtag in ((None, ""), (2, "_mp2")):
            for action, atag in (("hedge_r2", "hr2"), ("demote", "dem")):
                for tau in (0.90, 0.95, 1.01):
                    t_tag = "all" if tau > 1.0 else f"t{int(round(tau * 100))}"
                    for thr in (1.5, 2.0, 2.5, 3.0):
                        for sp_l, stag in ((None, ""), (0.0, "_sp0"), (0.5, "_sp05")):
                            arms.append(GuardConfig(
                                name=f"A4A_{btag}{mtag}_{atag}_dsc{thr:.1f}{stag}_{t_tag}", arm="arm4a",
                                prom_blend_mode=bm, prom_blend_alpha=al, max_prom_count=mpc,
                                tau_lock=tau, veto_metric="dscore", veto_thr=thr,
                                veto_action=action, min_sp_lead=sp_l,
                            ))
                    for thr in (0.50, 0.75, 1.00):
                        arms.append(GuardConfig(
                            name=f"A4A_{btag}{mtag}_{atag}_zsc{thr:.2f}_sp0_{t_tag}", arm="arm4a",
                            prom_blend_mode=bm, prom_blend_alpha=al, max_prom_count=mpc,
                            tau_lock=tau, veto_metric="z_score", veto_thr=thr,
                            veto_action=action, min_sp_lead=0.0,
                        ))

    # --- ARM 4B: Unified Finite Log-Odds Bonus on Promoted Candidates ONLY ---
    for hr2, htag in ((False, "dem"), (True, "hr2")):
        for tau in (0.90, 0.95, 1.01):
            t_tag = "all" if tau > 1.0 else f"t{int(round(tau * 100))}"
            for b0, b1 in (
                (1.5, 0.0), (2.0, 0.0), (2.5, 0.0), (3.0, 0.0), (4.0, 0.0),
                (1.0, 15.0), (1.5, 15.0), (2.0, 15.0), (2.0, 25.0),
            ):
                arms.append(GuardConfig(
                    name=f"A4B_{htag}_b{b0:.1f}_s{int(b1)}_{t_tag}", arm="arm4b",
                    tau_lock=tau, soft_bonus_base=b0, soft_bonus_slope=b1,
                    soft_bonus_hedge_r2=hr2,
                ))
            for b0, b1, amb in ((1.5, 15.0, 0.5), (2.0, 15.0, 0.5), (2.5, 0.0, 0.5)):
                arms.append(GuardConfig(
                    name=f"A4B_{htag}_b{b0:.1f}_s{int(b1)}_amb5_{t_tag}", arm="arm4b",
                    tau_lock=tau, soft_bonus_base=b0, soft_bonus_slope=b1,
                    soft_bonus_ambig_scale=amb, soft_bonus_hedge_r2=hr2,
                ))

    return arms
