"""Official `judge.py cube --hook` hooks for W8-C (Ideas #44 and #43) on top of `wave_d_s4_t1a_v2`.

Used to produce official `judge.py cube --tier dev04 --out-json` records for the dropped
experiments under `pipeline/results/track1a_w8c_lib_guards/`.
Zero CASMI reads; zero writes to shared `INPUTS`.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

from pipeline import config as CFG
from pipeline.isomer_rank import library_match as LM
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra, resolve
from pipeline.paths import INPUTS
from pipeline.results.track1a_library_v2.t1a_v2_cube_hook import apply_t1a_v2_library
from pipeline.results.track1a_w8c_lib_guards.idea43_killtest import (
    BIN_WIDTH,
    N_BINS,
    WeightedRefView,
    _apply_bin_weights_to_peaks,
    _count_corpus_bin_df,
    build_allowed_corpus_mask,
    make_idf_weights,
    make_random_permuted_weights,
)
from pipeline.results.track1a_w8c_lib_guards.idea44_killtest import order_promoted_group


@lru_cache(maxsize=1)
def _ref() -> Reference:
    return Reference(INPUTS / "isomer_rank" / "reference")


@lru_cache(maxsize=1)
def _cfg() -> CFG.PipelineConfig:
    return CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2")


@lru_cache(maxsize=8)
def _spectra(ds: str, mols_tuple: tuple[str, ...]) -> dict:
    run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
    return read_spectra(resolve(run_dir / "spectra"), list(mols_tuple))


@lru_cache(maxsize=1)
def _corpus_df() -> tuple[np.ndarray, int]:
    ref = _ref()
    allowed_spec, _ = build_allowed_corpus_mask(ref)
    return _count_corpus_bin_df(
        ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts,
        ref.spectrum_precursor_mz, allowed_spec, BELOW_PRECURSOR, BIN_WIDTH, N_BINS,
    )


@lru_cache(maxsize=4)
def _weighted_ref_and_w(gamma: float, random_seed: int | None) -> tuple[WeightedRefView, np.ndarray]:
    ref = _ref()
    df_bins, n_used = _corpus_df()
    bw = make_idf_weights(df_bins, n_used, gamma)
    if random_seed is not None:
        bw = make_random_permuted_weights(bw, df_bins, random_seed)
    w_it = _apply_bin_weights_to_peaks(ref.peak_mz, ref.peak_intensity, bw, BIN_WIDTH, N_BINS)
    return WeightedRefView(ref, w_it), bw


def apply_idea44_neartie(ds: str, ctx: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
    """Idea #44 best in-sample variant (`pair_spf_d0.03_a0.02`) strictly inside `promoted == True` on `t1a_v2`.

    Preserves the promoted/unpromoted boundary 100% identically to `t1a_v2`; reassigns monotonic
    values strictly >= `eff_cut` inside `promoted == True` so `score.order` reproduces exact
    intra-promoted ordering.
    """
    tot, lib, eff_cut = apply_t1a_v2_library(ds, ctx)
    if ctx["mode"] == "nolib" or lib is None:
        return tot, lib, eff_cut

    spec_cfg = ctx.get("spec") or {}
    delta = float(spec_cfg.get("hook_delta", 0.03))
    alpha = float(spec_cfg.get("hook_alpha", 0.02))

    mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
    sub = ctx["candidates"]
    prior = np.nan_to_num(sub["prior"].to_numpy(np.float64), nan=0.0)
    sp_plus_f = tot - prior
    frank = sub["formula_rank"].to_numpy(np.int64)
    cut_arr = np.broadcast_to(np.asarray(eff_cut, dtype=np.float64), lib.shape)
    promoted = np.nan_to_num(lib, nan=-np.inf) >= cut_arr

    lib_out = np.array(lib, dtype=np.float64, copy=True)
    prom_by_mol: dict[int, list[int]] = {}
    for r in np.flatnonzero(promoted).tolist():
        prom_by_mol.setdefault(int(mol_arr[r]), []).append(r)

    for mi, rs in prom_by_mol.items():
        if len(rs) < 2:
            continue
        rows = np.asarray(rs, dtype=np.int64)
        ordered = order_promoted_group(
            rows, lib, sp_plus_f, tot, frank, {},
            use_shared=False, mode="pairwise", delta=delta, alpha=alpha,
        )
        # Assign strictly decreasing values >= max(cut_arr[rows]) + 0.01 so promoted boundary is 100% invariant
        base_hi = float(np.max(cut_arr[rows])) + 0.05
        k = len(ordered)
        for pos, r in enumerate(ordered.tolist()):
            lib_out[r] = base_hi + (k - pos) * 1e-4

    return tot, lib_out, eff_cut


def apply_idea43_idf_dual(ds: str, ctx: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
    """Idea #43 dual-metric IDF-entropy guard (or matched random-weight control) on top of `t1a_v2`."""
    tot, lib, eff_cut = apply_t1a_v2_library(ds, ctx)
    if ctx["mode"] == "nolib" or lib is None:
        return tot, lib, eff_cut

    spec_cfg = ctx.get("spec") or {}
    gamma = float(spec_cfg.get("hook_gamma", 2.0))
    floor = float(spec_cfg.get("hook_idf_floor", 0.75))
    rand_seed = spec_cfg.get("hook_random_seed", None)
    rand_seed = None if rand_seed in (None, "none", "None") else int(rand_seed)

    cfg = _cfg()
    ref = _ref()
    w_ref, bw = _weighted_ref_and_w(gamma, rand_seed)
    mols = list(ctx["mols"])
    mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
    sub = ctx["candidates"]
    e180_mask = sub["e180_mask"].to_numpy(dtype=bool)
    key_index = ref.key_index(sub["key"].astype(str).tolist())
    sp = _spectra(ds, tuple(mols))
    run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
    hidden, _ = LM.read_hide(run_dir / f"hide_{ctx['mode']}.parquet", mols, ref)
    min_m = int(cfg.library_min_matched)
    per_cand_mm = np.where(e180_mask, max(int(cfg.e180_high_gate_min_matched), min_m), min_m).astype(np.int64)

    sp_w = dict(sp)
    sp_w["it"] = _apply_bin_weights_to_peaks(sp["mz"], sp["it"], bw, BIN_WIDTH, N_BINS).astype(np.float64)
    lib_w, _, _, _ = LM.library_matches(
        w_ref, mol_arr, key_index, sp_w, hidden, log=lambda *a: None,
        metric=str(cfg.library_metric), cross_adduct=bool(cfg.library_cross_adduct),
        below_precursor=BELOW_PRECURSOR, min_matched_peaks=min_m,
        adduct_floor=float(cfg.lib_floor), per_candidate_min_matched=per_cand_mm,
        polarity_blend=float(cfg.library_polarity_blend), min_linear_cosine=0.0,
    )
    lib_out = np.where(np.nan_to_num(lib_w, nan=-1.0) >= floor, lib, 0.0)
    return tot, lib_out, eff_cut
