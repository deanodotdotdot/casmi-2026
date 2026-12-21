"""Official `judge.py cube --hook` for Wave 14-1 T11 (spectrum-only W13-C1 regime routing).

STRICT CASMI LOCK:
  - Refuses any dataset containing `"casmi"` with `PermissionError`.
  - Computes shortlist z-scores strictly from RAW `h2` and `h1_bce` per molecule (exact production parity).
  - Applies `scv2.apply_regime_subformula_blend` with exact `0%` prior shrinkage (`stdR == 1.000000`)
    BEFORE Track 1A-v2 library matching and Track 1C BDN (exact production stage order).

Environment variables:
  - `T11_REGIME_WEIGHTS_JSON`: JSON dict mapping regime -> weight >= 0 (e.g. `{"missing_glacier": 0.30}`).
  - `T11_REGIME_H1_JSON`: optional JSON dict mapping regime -> h1_frac in [0, 1].
  - `T11_DEFAULT_WEIGHT`: default weight for regimes not in dict (default `"0.015"`).
  - `T11_DEFAULT_H1_FRAC`: default h1_frac (default `"0.25"`).
  - `T11_FOLD_WEIGHTS_JSON`: optional JSON dict `{fold_str: {regime: weight}}` for strict OOF judging.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pipeline.isomer_rank import combiner
from pipeline.isomer_rank import spectral_combiner_v2 as scv2
from pipeline.paths import INPUTS
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c

DEFAULT_W13C1_PARQUET = INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet"
_RAW_CACHE: dict[str, dict[tuple[str, str, int], tuple[float, float]]] | None = None
_RAW_CACHE_PATH: Path | None = None


def _load_raw_w13c1(path: Path) -> dict[str, dict[tuple[str, str, int], tuple[float, float]]]:
    global _RAW_CACHE, _RAW_CACHE_PATH
    if _RAW_CACHE is None or _RAW_CACHE_PATH != path:
        df = pd.read_parquet(
            path,
            columns=["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce"],
        )
        cache: dict[str, dict[tuple[str, str, int], tuple[float, float]]] = {}
        for ds, grp in df.groupby("dataset", sort=False):
            mids = grp["molecule_id"].astype(str).to_numpy()
            keys = grp["key"].astype(str).to_numpy()
            rows = grp["orig_row"].to_numpy(dtype=np.int64)
            h2 = grp["h2"].to_numpy(dtype=np.float64)
            h1 = grp["h1_bce"].to_numpy(dtype=np.float64)
            cache[str(ds)] = {
                (mids[i], keys[i], int(rows[i])): (float(h2[i]), float(h1[i]))
                for i in range(len(grp))
            }
        _RAW_CACHE = cache
        _RAW_CACHE_PATH = path
    return _RAW_CACHE


def apply_t11_regime_subformula(ds: str, ctx: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
    """Apply spectrum-only W13-C1 regime routing (exact stdR == 1.0) then `wave_d_s4_t1a_v2_t1c`."""
    if "casmi" in str(ds).lower():
        raise PermissionError(f"STRICT CASMI LOCK: T11 hook refused dataset {ds!r}")

    default_w = float(os.environ.get("T11_DEFAULT_WEIGHT", "0.015"))
    default_h1 = float(os.environ.get("T11_DEFAULT_H1_FRAC", "0.25"))
    rw_env = os.environ.get("T11_REGIME_WEIGHTS_JSON", "").strip()
    rh_env = os.environ.get("T11_REGIME_H1_JSON", "").strip()
    fw_env = os.environ.get("T11_FOLD_WEIGHTS_JSON", "").strip()
    rw = json.loads(rw_env) if rw_env else None
    rh = json.loads(rh_env) if rh_env else None
    fw = json.loads(fw_env) if fw_env else None

    if default_w == 0.0 and rw is None and fw is None:
        return apply_t1a_v2_t1c(ds, ctx)

    pq_path = Path(os.environ.get("W13C1_SCORES_PARQUET", str(DEFAULT_W13C1_PARQUET)))
    ds_map = _load_raw_w13c1(pq_path).get(str(ds), {})
    if not ds_map:
        return apply_t1a_v2_t1c(ds, ctx)

    cand = ctx["candidates"]
    short = np.asarray(ctx["short"], dtype=np.int64)
    if short.dtype == bool:
        sl_idx = np.flatnonzero(short)
    else:
        sl_idx = short
    if len(sl_idx) == 0:
        return apply_t1a_v2_t1c(ds, ctx)

    mids = cand["molecule_id"].astype(str).to_numpy()
    keys = cand["key"].astype(str).to_numpy()
    rows = cand["orig_row"].to_numpy(dtype=np.int64)
    raw_h2 = np.full(len(sl_idx), np.nan, dtype=np.float64)
    raw_h1 = np.full(len(sl_idx), np.nan, dtype=np.float64)
    for j, r in enumerate(sl_idx):
        pair = ds_map.get((mids[r], keys[r], int(rows[r])))
        if pair is not None:
            raw_h2[j], raw_h1[j] = pair

    tot_in = np.asarray(ctx["tot"], dtype=np.float64)
    prior = np.nan_to_num(cand["prior"].to_numpy(dtype=np.float64), nan=0.0)
    spec = ctx.get("spec") or {}
    a_w = float(combiner.resolve(spec.get("weight_set")).get("a", 0.0)) if spec.get("weight_set") else 0.0
    fllr_col = "formula_llr_fix3" if bool(spec.get("use_fix3_formula", True)) else "formula_llr_legacy"
    fllr = np.nan_to_num(cand[fllr_col].to_numpy(dtype=np.float64), nan=0.0) if fllr_col in cand.columns else np.zeros(len(cand), dtype=np.float64)
    sp_base_sl = np.nan_to_num(tot_in[sl_idx], nan=0.0) - prior[sl_idx] - a_w * fllr[sl_idx]

    mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
    s_mol = mol_arr[sl_idx]
    mol_meta = ctx["molecules"]
    n_mol = len(mol_meta)
    regimes = mol_meta["regime"].astype(str).tolist()

    # Spectrum-only missing_glacier detection from raw GLACIER presence (pre-backfill)
    has_gl_sl = cand["has_glacier"].to_numpy(dtype=bool)[sl_idx]
    gl_proxy = np.where(has_gl_sl, 1.0, np.nan)
    missing_gl_mask = scv2.detect_missing_glacier_molecules(gl_proxy, s_mol, n_mol)

    if fw is not None:
        folds = mol_meta["fold"].astype(str).tolist()
        sp_new_sl = sp_base_sl.copy()
        for f_val, f_rw in fw.items():
            f_mask = np.array([f == str(f_val) for f in folds], dtype=bool)
            if not f_mask.any():
                continue
            sp_f, bstats = scv2.apply_regime_subformula_blend(
                sp_base_sl,
                raw_h2,
                raw_h1,
                s_mol,
                n_mol,
                regimes,
                missing_glacier_mask=missing_gl_mask,
                regime_subformula_weights=f_rw,
                regime_subformula_h1_frac=rh,
                default_weight=default_w,
                default_h1_frac=default_h1,
            )
            assert float(bstats["max_abs_std_ratio_err"]) < 1e-8
            row_f = f_mask[s_mol]
            sp_new_sl[row_f] = sp_f[row_f]
    else:
        sp_new_sl, bstats = scv2.apply_regime_subformula_blend(
            sp_base_sl,
            raw_h2,
            raw_h1,
            s_mol,
            n_mol,
            regimes,
            missing_glacier_mask=missing_gl_mask,
            regime_subformula_weights=rw,
            regime_subformula_h1_frac=rh,
            default_weight=default_w,
            default_h1_frac=default_h1,
        )
        assert float(bstats["max_abs_std_ratio_err"]) < 1e-8

    tot_new = tot_in.copy()
    tot_new[sl_idx] = tot_in[sl_idx] + (sp_new_sl - sp_base_sl)
    ctx_next = dict(ctx)
    ctx_next["tot"] = tot_new
    return apply_t1a_v2_t1c(ds, ctx_next)
