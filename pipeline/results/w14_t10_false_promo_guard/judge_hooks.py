"""Official `judge.py cube --hook` adapters for Wave 14 T10 (`false_promo_guard`).

Hooks for `pipeline/evaluation/judge.py cube --tier dev04 --preset wave_d_s4_t1a`:
  - `hook_baseline_t1av2_t1c_w13c1`: Baseline (`wave_d_s4_t1a_v2_t1c` + W13-C1 variance-locked).
  - `hook_part_b_dual_unpromote`: Part B diagnostic (`unpromote`, `tau_w13=0.0, tau_g2=0.0`, strictly `[eff_cut, 0.85)`).

Note: `dev04_cube` does not run Track 2 admission, so Part A is evaluated directly via `judge.py lao` (`step5_dev04_lao_eval.py`), NOT via `dev04_cube`.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from pipeline import config as CFG
from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.results.w14_t10_false_promo_guard import false_promo_guard as FPG
from pipeline.isomer_rank import library_match as LM
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra, resolve
from pipeline.paths import INPUTS
from pipeline.subformula_ranker import scorer as SR_SCORER

_CACHE: dict[str, Any] = {}
_T1AV2_LIB: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
W13C1_PQ = INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet"


def _ensure_loaded() -> None:
    if "ref" in _CACHE:
        return
    _CACHE["ref"] = Reference(INPUTS / "isomer_rank" / "reference")
    _CACHE["cfg_v2"] = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2_t1c")
    df_w = pq.read_table(W13C1_PQ, columns=["dataset", "molecule_id", "key", "h2", "h1_bce"]).to_pandas()
    DC.assert_no_casmi(df_w["dataset"].unique().tolist())
    w_map: dict[tuple[str, str], dict[str, tuple[float, float]]] = {}
    for (ds, mid), grp in df_w.groupby(["dataset", "molecule_id"], sort=False):
        d: dict[str, tuple[float, float]] = {}
        for k, h2, h1 in zip(
            grp["key"].astype(str),
            grp["h2"].to_numpy(dtype=np.float64),
            grp["h1_bce"].to_numpy(dtype=np.float64),
        ):
            if k not in d or (math.isfinite(h2) and (not math.isfinite(d[k][0]) or h2 > d[k][0])):
                d[k] = (float(h2), float(h1))
        w_map[(str(ds), str(mid))] = d
    _CACHE["w13"] = w_map
    g2_df = pq.read_table(
        INPUTS / "dev04_cube" / "channels" / "glacier_v2.parquet",
        columns=["dataset", "molecule_id", "orig_row", "g2_hybrid"],
    ).to_pandas()
    DC.assert_no_casmi(g2_df["dataset"].unique().tolist())
    _CACHE["g2_by_ds"] = {
        str(ds): {
            (str(m), int(r)): float(v)
            for m, r, v in zip(grp["molecule_id"], grp["orig_row"], grp["g2_hybrid"])
        }
        for ds, grp in g2_df.groupby("dataset", sort=False)
    }


def _get_t1av2_lib(ds: str, ctx: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    _ensure_loaded()
    mode = str(ctx["mode"])
    key = (ds, mode)
    if key not in _T1AV2_LIB:
        ref = _CACHE["ref"]
        cfg = _CACHE["cfg_v2"]
        mols = list(ctx["mols"])
        mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
        sub = ctx["candidates"]
        e180_mask = sub["e180_mask"].to_numpy(dtype=bool)
        keys = sub["key"].astype(str).tolist()
        run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        sp = read_spectra(resolve(run_dir / "spectra"), mols)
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
        _T1AV2_LIB[key] = (lib_v2, eff_cut)
    l_v2, c_v2 = _T1AV2_LIB[key]
    return l_v2.copy(), c_v2.copy()


def _run_hook(
    ds: str,
    ctx: dict[str, Any],
    *,
    enable_part_b: bool = False,
    tau_w13: float = 0.0,
    tau_g2: float = 0.0,
) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
    _ensure_loaded()
    mode = str(ctx["mode"])
    mols = list(ctx["mols"])
    n_mol = len(mols)
    mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
    sub = ctx["candidates"]
    in_sl = sub["in_shortlist"].to_numpy(dtype=bool)
    keys = sub["key"].astype(str).tolist()

    tot = np.asarray(ctx["tot"], dtype=np.float64).copy()
    lib = ctx["lib_sim"]
    cut = ctx["lib_cut"]
    if mode != "nolib":
        lib, cut = _get_t1av2_lib(ds, ctx)

    # W13-C1 raw scores + variance-locked blend (weight=0.015, h1_frac=0.25)
    n = len(sub)
    h2_raw = np.full(n, np.nan, dtype=np.float64)
    h1_raw = np.full(n, np.nan, dtype=np.float64)
    w_map = _CACHE["w13"]
    for i, (m_i, k) in enumerate(zip(mol_arr, keys)):
        wm = w_map.get((ds, mols[int(m_i)]))
        if wm is not None:
            v = wm.get(k)
            if v is not None:
                h2_raw[i], h1_raw[i] = v[0], v[1]

    sl_idx = np.nonzero(in_sl)[0]
    sp_col = np.asarray(ctx["sp"], dtype=np.float64) if ("sp" in ctx and ctx["sp"] is not None) else None
    if len(sl_idx) > 0 and sp_col is not None:
        z_h2, _ = FPG.compute_shortlist_z_per_mol(mol_arr, n_mol, h2_raw, in_shortlist=in_sl)
        z_h1, _ = FPG.compute_shortlist_z_per_mol(mol_arr, n_mol, h1_raw, in_shortlist=in_sl)
        sp_new, _ = SR_SCORER.apply_variance_locked_blend(
            sp_col[sl_idx], z_h2[sl_idx], z_h1[sl_idx], mol_arr[sl_idx], n_mol, weight=0.015, h1_frac=0.25
        )
        tot[sl_idx] = tot[sl_idx] + (sp_new - sp_col[sl_idx])

    ctx_c = dict(ctx)
    ctx_c["tot"] = tot
    ctx_c["lib_sim"] = lib
    ctx_c["lib_cut"] = cut
    tot, lib, cut = BDN.cube_hook_recommended(ds, ctx_c)

    if enable_part_b and mode != "nolib" and lib is not None:
        g2_map = _CACHE["g2_by_ds"].get(ds, {})
        g2_raw = np.array(
            [g2_map.get((str(m), int(r)), np.nan) for m, r in zip(sub["molecule_id"], sub["orig_row"])],
            dtype=np.float64,
        )
        lib, _ = FPG.apply_marginal_promo_veto(
            mol=mol_arr,
            n_mol=n_mol,
            lib_sim=lib,
            eff_cut=cut,
            w13c1_h2=h2_raw,
            glacier_v2=g2_raw,
            enable_false_promo_guard=True,
            in_shortlist=in_sl,
            tau_w13=tau_w13,
            tau_g2=tau_g2,
        )
    return tot, lib, cut


def hook_baseline_t1av2_t1c_w13c1(ds: str, ctx: dict[str, Any]):
    return _run_hook(ds, ctx, enable_part_b=False)


def hook_part_b_dual_unpromote(ds: str, ctx: dict[str, Any]):
    return _run_hook(ds, ctx, enable_part_b=True, tau_w13=0.0, tau_g2=0.0)
