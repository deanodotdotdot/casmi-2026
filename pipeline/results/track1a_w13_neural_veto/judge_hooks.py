"""Official `judge.py cube --hook` adapter for W13-A1 (Zero-Prior Pure-Neural Library Veto).

Provides hooks for `pipeline/evaluation/judge.py cube --tier dev04 --preset wave_d_s4_t1a`:
  - `hook_hv_r10_t1a`: Hard Veto (`pure_rank > 10` on marginal `[cut, 0.85)`) on `wave_d_s4_t1a`.
  - `hook_hv_z20_t1a`: Hard Veto (`pure_zgap < -2.0` on marginal `[cut, 0.85)`) on `wave_d_s4_t1a`.
  - `hook_hv_r10_t1a_v2_t1c`: Hard Veto (`pure_rank > 10` on marginal `[cut, 0.85)`) stacked on `wave_d_s4_t1a_v2_t1c`.
  - `hook_hv_z20_t1a_v2_t1c`: Hard Veto (`pure_zgap < -2.0` on marginal `[cut, 0.85)`) stacked on `wave_d_s4_t1a_v2_t1c`.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pyarrow.parquet as pq

from pipeline import config as CFG
from pipeline.evaluation import judge
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.isomer_rank import library_match as LM
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra, resolve
from pipeline.paths import INPUTS
from pipeline.results.track1a_w13_neural_veto.common import compute_pure_neural_scores

_NEURAL_CACHE: dict[str, dict[str, Any]] = {}
_T1AV2_LIB_CACHE: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
_CUBE_STATE: dict[str, Any] = {}


def _get_neural(ds: str) -> dict[str, Any]:
    if ds not in _NEURAL_CACHE:
        if "base" not in _CUBE_STATE:
            cube_dir = INPUTS / "dev04_cube"
            spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
            needed = judge.needed_channels_for_spec(spec)
            _CUBE_STATE["cube_dir"] = cube_dir
            _CUBE_STATE["spec"] = spec
            _CUBE_STATE["mols_df"] = pq.read_table(cube_dir / "molecules.parquet").to_pandas()
            _CUBE_STATE["base"] = pq.read_table(cube_dir / "base_candidates.parquet").to_pandas()
            _CUBE_STATE["channels"] = {
                c: pq.read_table(cube_dir / "channels" / f"{c}.parquet").to_pandas() for c in needed
            }
        _NEURAL_CACHE[ds] = compute_pure_neural_scores(
            _CUBE_STATE["base"],
            _CUBE_STATE["mols_df"],
            _CUBE_STATE["channels"],
            _CUBE_STATE["spec"],
            ds,
            cube_dir=_CUBE_STATE["cube_dir"],
        )
    return _NEURAL_CACHE[ds]


def _get_t1av2_lib(ds: str, ctx: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    mode = str(ctx["mode"])
    key = (ds, mode)
    if key not in _T1AV2_LIB_CACHE:
        if "ref" not in _CUBE_STATE:
            _CUBE_STATE["ref"] = Reference(INPUTS / "isomer_rank" / "reference")
            _CUBE_STATE["cfg_v2"] = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2_t1c")
        ref = _CUBE_STATE["ref"]
        cfg = _CUBE_STATE["cfg_v2"]
        mols = list(ctx["mols"])
        mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
        sub = ctx["candidates"]
        e180_mask = sub["e180_mask"].to_numpy(dtype=bool)
        keys = sub["key"].astype(str).tolist()
        run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        sp_path = resolve(run_dir / "spectra")
        sp = read_spectra(sp_path, mols)
        key_index = ref.key_index(keys)
        hidden, _ = LM.read_hide(run_dir / f"hide_{mode}.parquet", mols, ref)
        min_m = int(cfg.library_min_matched)
        e180_mm = int(cfg.e180_high_gate_min_matched)
        per_cand_mm = np.where(e180_mask, max(e180_mm, min_m), min_m).astype(np.int64)
        lib_v2, _, _, _ = LM.library_matches(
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
        _T1AV2_LIB_CACHE[key] = (lib_v2, eff_cut)
    lib_v2, eff_cut = _T1AV2_LIB_CACHE[key]
    return lib_v2.copy(), eff_cut.copy()


def _apply_veto(
    ds: str,
    ctx: dict[str, Any],
    *,
    use_t1av2_t1c: bool,
    rank_threshold: int | None = None,
    zgap_threshold: float | None = None,
    marginal_upper: float = 0.85,
) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
    mode = str(ctx["mode"])
    tot = np.asarray(ctx["tot"], dtype=np.float64).copy()
    lib = ctx["lib_sim"]
    cut = ctx["lib_cut"]

    if use_t1av2_t1c:
        if mode != "nolib":
            lib, cut = _get_t1av2_lib(ds, ctx)
        ctx_c = dict(ctx)
        ctx_c["tot"] = tot
        ctx_c["lib_sim"] = lib
        ctx_c["lib_cut"] = cut
        tot, lib, cut = BDN.cube_hook_recommended(ds, ctx_c)

    if mode == "nolib" or lib is None:
        return tot, lib, cut

    neu = _get_neural(ds)
    lib_arr = np.asarray(lib, dtype=np.float64).copy()
    cut_arr = np.asarray(cut, dtype=np.float64)
    if cut_arr.ndim == 0:
        cut_arr = np.full(len(lib_arr), float(cut_arr), dtype=np.float64)
    base_prom = np.nan_to_num(lib_arr, nan=-np.inf) >= cut_arr
    marginal = base_prom & (lib_arr < float(marginal_upper))

    fail = np.zeros(len(lib_arr), dtype=bool)
    if rank_threshold is not None:
        pr = neu["pure_rank"]
        fail |= (pr > 0) & (pr > int(rank_threshold))
    if zgap_threshold is not None:
        pz = neu["pure_zgap"]
        fail |= np.isfinite(pz) & (pz < -float(zgap_threshold))

    lib_arr[marginal & fail] = np.nan
    return tot, lib_arr, cut


def hook_hv_r10_t1a(ds: str, ctx: dict[str, Any]):
    return _apply_veto(ds, ctx, use_t1av2_t1c=False, rank_threshold=10)


def hook_hv_z20_t1a(ds: str, ctx: dict[str, Any]):
    return _apply_veto(ds, ctx, use_t1av2_t1c=False, zgap_threshold=2.0)


def hook_hv_r10_t1a_v2_t1c(ds: str, ctx: dict[str, Any]):
    return _apply_veto(ds, ctx, use_t1av2_t1c=True, rank_threshold=10)


def hook_hv_z20_t1a_v2_t1c(ds: str, ctx: dict[str, Any]):
    return _apply_veto(ds, ctx, use_t1av2_t1c=True, zgap_threshold=2.0)
