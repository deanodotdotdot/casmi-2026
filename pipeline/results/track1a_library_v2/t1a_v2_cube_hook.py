"""Official `judge.py cube --hook` calling production `library_match.library_matches` and
`library_match.effective_library_cutoff` for Track 1A Phase 2 (`wave_d_s4_t1a_v2`):
  - `library_min_linear_cosine = 0.50` (dual-metric base-peak intensity agreement floor)
  - `library_light_cutoff = 0.80` for `precursor_mz <= 350.0 Da`
on top of `wave_d_s4_t1a` (`library_cutoff=0.75, library_min_matched=4, library_polarity_blend=0.75`).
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

V2_MIN_LINEAR_COSINE = 0.50
V2_LIGHT_CUTOFF = 0.80
V2_LIGHT_PRECURSOR_MZ = 350.0


@lru_cache(maxsize=1)
def _get_ref() -> Reference:
    return Reference(INPUTS / "isomer_rank" / "reference")


@lru_cache(maxsize=1)
def _get_t1a_v2_cfg() -> CFG.PipelineConfig:
    return CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2")


@lru_cache(maxsize=8)
def _get_spectra(ds: str, mols_tuple: tuple[str, ...]) -> dict:
    run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
    return read_spectra(resolve(run_dir / "spectra"), list(mols_tuple))


def apply_t1a_v2_library(ds: str, ctx: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
    """Recompute library similarities using production `library_match` with `wave_d_s4_t1a_v2` profile options."""
    mode = ctx["mode"]
    tot = ctx["tot"]
    if mode == "nolib":
        return tot, None, ctx["lib_cut"]

    cfg = _get_t1a_v2_cfg()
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
    )
    return tot, lib, eff_cut
