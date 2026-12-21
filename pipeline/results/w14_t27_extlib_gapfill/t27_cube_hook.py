"""`judge.py cube --tier dev04 --hook` for Wave 14 Task T27 (`0iso_high_gate_82` GNPS Multiplex overlay).

Runs `wave_d_s4_t1a_v2_t1c` (Track 1A v2 library rule + Track 1C RECOMMENDED_CONFIG batch delta
networking) with the held-out-free `extlib_gapfill_0iso.parquet` overlay gated at `cutoff >= 0.82`,
`min_matched >= 4`, `min_linear_cosine >= 0.50` (`noref` masks answer keys in `combined.parquet` while
keeping independent Multiplex spectra unmasked for Experiment A; `twins` keeps both visible for Experiment B).

Strict CASMI lock: refuses any CASMI dataset.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import sys
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from clean.extlib_gapfill import apply_extlib_promotion_policy  # noqa: E402
from pipeline import config as CFG  # noqa: E402
from pipeline.isomer_rank import batch_delta_net as BDN  # noqa: E402
from pipeline.isomer_rank import library_match as LM  # noqa: E402
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.isomer_rank.stage import read_spectra, resolve  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.w14_t27_extlib_gapfill.eval_t27_extlib_gapfill import (  # noqa: E402
    build_inmemory_reference_from_table,
)

OVERLAY_0ISO_PATH = OUT / "w14_t27_extlib_gapfill" / "extlib_gapfill_0iso.parquet"
OVERLAY_CUTOFF = 0.82


@lru_cache(maxsize=1)
def _get_cfg() -> CFG.PipelineConfig:
    return CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2_t1c")


@lru_cache(maxsize=1)
def _get_base_ref() -> Reference:
    return Reference(INPUTS / "isomer_rank" / "reference")


@lru_cache(maxsize=1)
def _get_overlay_ref() -> Reference:
    return build_inmemory_reference_from_table(pq.read_table(OVERLAY_0ISO_PATH), "extlib_0iso")


@lru_cache(maxsize=8)
def _get_spectra(ds: str, mols_tuple: tuple[str, ...]) -> dict:
    return read_spectra(resolve(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra"), list(mols_tuple))


def apply_t27_0iso_overlay(ds: str, ctx: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
    """`wave_d_s4_t1a_v2_t1c` + `extlib_gapfill_0iso.parquet` gated at `>= 0.82`."""
    if "casmi" in str(ds).lower():
        raise PermissionError(f"STRICT CASMI LOCK: refused {ds!r}")
    cfg = _get_cfg()
    mode = str(ctx["mode"])
    tot = np.asarray(ctx["tot"], dtype=np.float64).copy()

    if mode == "nolib":
        lib = None
        eff_cut = ctx["lib_cut"]
    else:
        base_ref = _get_base_ref()
        ov_ref = _get_overlay_ref()
        mols = list(ctx["mols"])
        mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
        sub = ctx["candidates"]
        keys = sub["key"].astype(str).tolist()
        e180_mask = sub["e180_mask"].to_numpy(dtype=bool)
        sp = _get_spectra(ds, tuple(mols))

        # Base combined.parquet library matching (exact t1a_v2)
        base_kidx = base_ref.key_index(keys)
        hide_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{mode}.parquet"
        hidden, _ = LM.read_hide(hide_path, mols, base_ref)
        min_m = int(cfg.library_min_matched)
        e180_mm = int(cfg.e180_high_gate_min_matched)
        per_cand_mm = np.where(e180_mask, max(e180_mm, min_m), min_m).astype(np.int64)
        lib_base, _, _, _ = LM.library_matches(
            base_ref, mol_arr, base_kidx, sp, hidden, log=lambda *a: None,
            metric=str(cfg.library_metric), cross_adduct=bool(cfg.library_cross_adduct),
            below_precursor=BELOW_PRECURSOR, min_matched_peaks=min_m,
            adduct_floor=float(cfg.lib_floor), per_candidate_min_matched=per_cand_mm,
            polarity_blend=float(cfg.library_polarity_blend),
            min_linear_cosine=float(cfg.library_min_linear_cosine),
        )
        eff_cut_base = LM.effective_library_cutoff(
            float(cfg.library_cutoff), mol_arr, sp,
            e180_mask=e180_mask, e180_high_gate_cutoff=float(cfg.e180_high_gate_cutoff),
            light_cutoff=cfg.library_light_cutoff, light_precursor_mz=float(cfg.library_light_precursor_mz),
        )

        # Unambiguous 0-isomer GNPS Multiplex overlay (high-cutoff >= 0.82)
        ov_kidx = ov_ref.key_index(keys)
        if (ov_kidx >= 0).any():
            lib_ov, _, _, _ = LM.library_matches(
                ov_ref, mol_arr, ov_kidx, sp, None, log=lambda *a: None,
                metric=str(cfg.library_metric), cross_adduct=bool(cfg.library_cross_adduct),
                below_precursor=BELOW_PRECURSOR, min_matched_peaks=min_m,
                adduct_floor=float(cfg.lib_floor), per_candidate_min_matched=None,
                polarity_blend=float(cfg.library_polarity_blend),
                min_linear_cosine=float(cfg.library_min_linear_cosine),
            )
            lib, eff_cut, _ = apply_extlib_promotion_policy(
                lib_base, eff_cut_base, lib_ov,
                policy_kind="high_gate", cutoff=OVERLAY_CUTOFF,
            )
        else:
            lib, eff_cut = lib_base, eff_cut_base

    ctx2 = dict(ctx)
    ctx2["tot"] = tot
    ctx2["lib_sim"] = lib
    ctx2["lib_cut"] = eff_cut
    return BDN.cube_hook_recommended(ds, ctx2)
