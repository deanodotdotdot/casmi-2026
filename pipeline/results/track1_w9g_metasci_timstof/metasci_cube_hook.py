"""`judge.py cube --tier dev04 --hook` for W9-G Idea #54 (MetaSci MSV000101494 timsTOF Pro 2 standards).

Runs exact `wave_d_s4_t1a_v2_t1c` (Track 1A v2 library rule + Track 1C RECOMMENDED_CONFIG
batch delta networking) using the worktree-isolated augmented Reference (`reference_plus_metasci/`)
and leak-free augmented hide masks (`hide/<ds>/hide_{noref,twins}.parquet`).

Strict CASMI lock: refuses any CASMI dataset.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pipeline import config as CFG  # noqa: E402
from pipeline.isomer_rank import batch_delta_net as BDN  # noqa: E402
from pipeline.isomer_rank import library_match as LM  # noqa: E402
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.isomer_rank.stage import read_spectra, resolve  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

WORK = OUT / "metasci_msv000101494"
REF_AUG_DIR = WORK / "reference_plus_metasci"
HIDE_AUG_DIR = WORK / "hide"


@lru_cache(maxsize=1)
def _get_cfg() -> CFG.PipelineConfig:
    return CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2_t1c")


@lru_cache(maxsize=2)
def _get_aug_ref() -> Reference:
    return Reference(REF_AUG_DIR)


@lru_cache(maxsize=8)
def _get_spectra(ds: str, mols_tuple: tuple[str, ...]) -> dict:
    return read_spectra(resolve(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra"), list(mols_tuple))


def apply_metasci_ref(ds: str, ctx: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
    """`wave_d_s4_t1a_v2_t1c` with augmented `reference_plus_metasci/` and leak-free hide masks."""
    if "casmi" in str(ds).lower():
        raise PermissionError(f"STRICT CASMI LOCK: refused {ds!r}")
    cfg = _get_cfg()
    mode = str(ctx["mode"])
    tot = np.asarray(ctx["tot"], dtype=np.float64).copy()

    if mode == "nolib":
        lib = None
        eff_cut = ctx["lib_cut"]
    else:
        ref = _get_aug_ref()
        mols = list(ctx["mols"])
        mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
        sub = ctx["candidates"]
        keys = sub["key"].astype(str).tolist()
        e180_mask = sub["e180_mask"].to_numpy(dtype=bool)
        key_index = ref.key_index(keys)
        sp = _get_spectra(ds, tuple(mols))
        hide_path = HIDE_AUG_DIR / ds / f"hide_{mode}.parquet"
        hidden, _ = LM.read_hide(hide_path, mols, ref)
        min_m = int(cfg.library_min_matched)
        e180_mm = int(cfg.e180_high_gate_min_matched)
        per_cand_mm = np.where(e180_mask, max(e180_mm, min_m), min_m).astype(np.int64)
        lib, _, _, _ = LM.library_matches(
            ref, mol_arr, key_index, sp, hidden, log=lambda *a: None,
            metric=str(cfg.library_metric), cross_adduct=bool(cfg.library_cross_adduct),
            below_precursor=BELOW_PRECURSOR, min_matched_peaks=min_m,
            adduct_floor=float(cfg.lib_floor), per_candidate_min_matched=per_cand_mm,
            polarity_blend=float(cfg.library_polarity_blend),
            min_linear_cosine=float(cfg.library_min_linear_cosine),
        )
        eff_cut = LM.effective_library_cutoff(
            float(cfg.library_cutoff), mol_arr, sp,
            e180_mask=e180_mask, e180_high_gate_cutoff=float(cfg.e180_high_gate_cutoff),
            light_cutoff=cfg.library_light_cutoff, light_precursor_mz=float(cfg.library_light_precursor_mz),
        )

    ctx2 = dict(ctx)
    ctx2["tot"] = tot
    ctx2["lib_sim"] = lib
    ctx2["lib_cut"] = eff_cut
    return BDN.cube_hook_recommended(ds, ctx2)
