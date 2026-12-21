"""Official `judge.py cube --hook` for Wave 6 Experiment W6-A (Track 1A):
asymmetric `cross_adduct_cutoff` on `COMPATIBLE_ADDUCTS` cross-adduct fallbacks.

Strictly dev folds 0-4 only (refuses CASMI). Zero ground-truth labels read.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

from pipeline import config as CFG
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.isomer_rank import library_match as LM
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra, resolve
from pipeline.paths import INPUTS


@lru_cache(maxsize=1)
def _get_ref() -> Reference:
    return Reference(INPUTS / "isomer_rank" / "reference")


@lru_cache(maxsize=4)
def _get_cfg(profile: str) -> CFG.PipelineConfig:
    return CFG.PipelineConfig.from_profile(profile)


@lru_cache(maxsize=8)
def _get_spectra(ds: str, mols_tuple: tuple[str, ...]) -> dict:
    run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
    return read_spectra(resolve(run_dir / "spectra"), list(mols_tuple))


def _apply_with_profile(
    ds: str,
    ctx: dict[str, Any],
    *,
    profile: str,
    cross_adduct_cutoff: float,
    use_t1c: bool,
) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
    if "casmi" in str(ds).lower():
        raise PermissionError(f"STRICT CASMI LOCK: w6a hook refused dataset {ds!r}")
    mode = ctx["mode"]
    tot = ctx["tot"]
    if mode == "nolib":
        if use_t1c:
            return BDN.cube_hook_recommended(ds, ctx)
        return tot, None, ctx["lib_cut"]

    cfg = _get_cfg(profile)
    ref = _get_ref()
    mols = list(ctx["mols"])
    mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
    sub = ctx["candidates"]
    keys = sub["key"].astype(str).tolist()
    e180_mask = sub["e180_mask"].to_numpy(dtype=bool)
    key_index = ref.key_index(keys)

    spec = _get_spectra(ds, tuple(mols))
    run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
    hidden, _ = LM.read_hide(run_dir / f"hide_{mode}.parquet", mols, ref)

    min_m = int(cfg.library_min_matched)
    e180_mm = int(cfg.e180_high_gate_min_matched)
    per_cand_mm = np.where(e180_mask, max(e180_mm, min_m), min_m).astype(np.int64)

    ex_out: dict[str, Any] = {}
    lib, _, _, _ = LM.library_matches(
        ref,
        mol_arr,
        key_index,
        spec,
        hidden,
        log=lambda *a: None,
        metric=str(cfg.library_metric),
        cross_adduct=bool(cfg.library_cross_adduct),
        below_precursor=BELOW_PRECURSOR,
        min_matched_peaks=min_m,
        adduct_floor=float(cfg.lib_floor),
        exact_out=ex_out,
        per_candidate_min_matched=per_cand_mm,
        polarity_blend=float(cfg.library_polarity_blend),
        min_linear_cosine=float(cfg.library_min_linear_cosine),
    )

    eff_cut = LM.effective_library_cutoff(
        float(cfg.library_cutoff),
        mol_arr,
        spec,
        e180_mask=e180_mask,
        e180_high_gate_cutoff=float(cfg.e180_high_gate_cutoff),
        light_cutoff=cfg.library_light_cutoff,
        light_precursor_mz=float(cfg.library_light_precursor_mz),
        cross_adduct_cutoff=float(cross_adduct_cutoff),
        lib_exact=ex_out["exact_blended"],
    )
    if use_t1c:
        ctx_next = dict(ctx)
        ctx_next["tot"] = tot
        ctx_next["lib_sim"] = lib
        ctx_next["lib_cut"] = eff_cut
        return BDN.cube_hook_recommended(ds, ctx_next)
    return tot, lib, eff_cut


def apply_w6a_t1a_083(ds: str, ctx: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
    """`wave_d_s4_t1a` + `cross_adduct_cutoff=0.83`."""
    return _apply_with_profile(ds, ctx, profile="wave_d_s4_t1a", cross_adduct_cutoff=0.83, use_t1c=False)


def apply_w6a_t1a_v2_t1c_083(ds: str, ctx: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
    """`wave_d_s4_t1a_v2_t1c` + `cross_adduct_cutoff=0.83`."""
    return _apply_with_profile(ds, ctx, profile="wave_d_s4_t1a_v2_t1c", cross_adduct_cutoff=0.83, use_t1c=True)
