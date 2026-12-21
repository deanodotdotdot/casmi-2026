"""Official `judge.py cube --hook` calling production `library_match.library_matches` for `wave_d_s4_t1a`."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from pipeline import config as CFG
from pipeline.isomer_rank import library_match as LM
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra, resolve
from pipeline.paths import INPUTS


@lru_cache(maxsize=1)
def _get_ref() -> Reference:
    return Reference(INPUTS / "isomer_rank" / "reference")


@lru_cache(maxsize=1)
def _get_t1a_cfg() -> CFG.PipelineConfig:
    return CFG.PipelineConfig.from_profile("wave_d_s4_t1a")


@lru_cache(maxsize=8)
def _get_spectra(ds: str, mols_tuple: tuple[str, ...]) -> dict:
    run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
    return read_spectra(resolve(run_dir / "spectra"), list(mols_tuple))


def apply_t1a_library(ds: str, ctx: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
    """Recompute library similarities using production `library_match.library_matches` with `wave_d_s4_t1a` options."""
    mode = ctx["mode"]
    tot = ctx["tot"]
    if mode == "nolib":
        return tot, None, ctx["lib_cut"]

    cfg = _get_t1a_cfg()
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
    )

    base_cut = float(cfg.library_cutoff)
    e180_cut = float(cfg.e180_high_gate_cutoff)
    eff_cut = np.where(e180_mask, max(e180_cut, base_cut), base_cut).astype(np.float64)
    return tot, lib, eff_cut
