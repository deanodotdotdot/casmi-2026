"""Official `judge.py cube --tier dev04 --hook ...` hooks for W10-D (Ideas #67 and #68).

All hooks strictly enforce zero CASMI reads and run on top of `wave_d_s4_t1a_v2_t1c`.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from pipeline import config as CFG
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.isomer_rank import library_match as LM
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra, resolve
from pipeline.paths import INPUTS
from pipeline.results.track1a_w10d_lib_guards.common import (
    compute_library_pairs,
    load_reference_energies,
    read_query_energies,
    reduce_pairs_with_ce_blend,
)
from pipeline.results.track1a_w10d_lib_guards.exp68_promiscuity_guard import (
    CAP_CUTOFF,
    SIM_RELEVANT_FLOOR,
    TANIMOTO_DEDUP,
    _build_fp_cache,
    compute_kth_distinct_per_row,
)

_STATE: dict[str, Any] = {}


def _get_ref_and_ce():
    if "ref" not in _STATE:
        ref = Reference(INPUTS / "isomer_rank" / "reference")
        ref_mean, ref_min, ref_max = load_reference_energies(ref)
        _STATE["ref"] = ref
        _STATE["ref_ce_mean"] = ref_mean
        _STATE["cfg"] = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2_t1c")
    return _STATE["ref"], _STATE["ref_ce_mean"], _STATE["cfg"]


def make_hook_67(w_ce: float, delta_ce: float):
    def hook(ds: str, ctx: dict[str, Any]):
        mode = ctx["mode"]
        if mode == "nolib":
            return BDN.cube_hook_recommended(ds, ctx)
        ref, ref_ce_mean, cfg = _get_ref_and_ce()
        sub = ctx["candidates"]
        mols = list(ctx["mols"])
        mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
        e180_mask = sub["e180_mask"].to_numpy(dtype=bool)
        key_index = ref.key_index(sub["key"].astype(str).tolist())
        run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        sp_path = resolve(run_dir / "spectra")
        sp = read_spectra(sp_path, mols)
        q_ce_mean, _, _ = read_query_energies(sp_path, mols)
        hidden, _ = LM.read_hide(run_dir / f"hide_{mode}.parquet", mols, ref)
        min_m = int(cfg.library_min_matched)
        e180_mm = int(cfg.e180_high_gate_min_matched)
        per_cand_mm = np.where(e180_mask, max(e180_mm, min_m), min_m).astype(np.int64)
        pairs = compute_library_pairs(
            ref, mol_arr, key_index, sp, hidden,
            metric=str(cfg.library_metric), cross_adduct=bool(cfg.library_cross_adduct),
            below_precursor=BELOW_PRECURSOR, min_matched_peaks=min_m,
            per_candidate_min_matched=per_cand_mm,
            min_linear_cosine=float(cfg.library_min_linear_cosine),
        )
        all_s, all_r = pairs["all_s"], pairs["all_r"]
        if len(all_s):
            qc = q_ce_mean[all_s]
            rc = ref_ce_mean[all_r]
            matched = np.isfinite(qc) & np.isfinite(rc) & (np.abs(qc - rc) <= float(delta_ce))
        else:
            matched = np.zeros(0, dtype=bool)
        lib, _ = reduce_pairs_with_ce_blend(
            len(mol_arr), pairs, polarity_blend=float(cfg.library_polarity_blend),
            w_ce=float(w_ce), matched_mask=matched,
        )
        eff_cut = LM.effective_library_cutoff(
            float(cfg.library_cutoff), mol_arr, sp,
            e180_mask=e180_mask, e180_high_gate_cutoff=float(cfg.e180_high_gate_cutoff),
            light_cutoff=cfg.library_light_cutoff, light_precursor_mz=float(cfg.library_light_precursor_mz),
        )
        ctx2 = dict(ctx)
        ctx2["lib_sim"] = lib
        ctx2["lib_cut"] = eff_cut
        return BDN.cube_hook_recommended(ds, ctx2)

    return hook


def make_hook_68(k: int, margin: float):
    def hook(ds: str, ctx: dict[str, Any]):
        mode = ctx["mode"]
        if mode == "nolib":
            return BDN.cube_hook_recommended(ds, ctx)
        ref, _, cfg = _get_ref_and_ce()
        sub = ctx["candidates"]
        mols = list(ctx["mols"])
        mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
        e180_mask = sub["e180_mask"].to_numpy(dtype=bool)
        key_index = ref.key_index(sub["key"].astype(str).tolist())
        run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        sp_path = resolve(run_dir / "spectra")
        sp = read_spectra(sp_path, mols)
        hidden, _ = LM.read_hide(run_dir / f"hide_{mode}.parquet", mols, ref)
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
        base_cut = LM.effective_library_cutoff(
            float(cfg.library_cutoff), mol_arr, sp,
            e180_mask=e180_mask, e180_high_gate_cutoff=float(cfg.e180_high_gate_cutoff),
            light_cutoff=cfg.library_light_cutoff, light_precursor_mz=float(cfg.library_light_precursor_mz),
        )
        rel = np.isfinite(lib) & (lib >= SIM_RELEVANT_FLOOR)
        smiles_arr = sub["smiles"].astype(str).to_numpy()
        fp_cache = _build_fp_cache(smiles_arr[rel].tolist()) if rel.any() else {}
        kth = compute_kth_distinct_per_row(
            mol_arr,
            sub["formula_key"].astype(str).to_numpy(),
            sub["key"].astype(str).to_numpy(),
            smiles_arr,
            lib,
            fp_cache,
            k_values=(int(k),),
            tanimoto_thresh=TANIMOTO_DEDUP,
        )[int(k)]
        has_k = np.isfinite(kth)
        eff_cut = np.maximum(base_cut, np.where(has_k, np.minimum(CAP_CUTOFF, kth + float(margin)), 0.0))
        ctx2 = dict(ctx)
        ctx2["lib_sim"] = lib
        ctx2["lib_cut"] = eff_cut
        return BDN.cube_hook_recommended(ds, ctx2)

    return hook


hook_67_w085_d15 = make_hook_67(0.85, 15.0)
hook_68_k2_m003 = make_hook_68(2, 0.03)
