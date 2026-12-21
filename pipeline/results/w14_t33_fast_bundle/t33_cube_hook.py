"""Official `judge.py cube --tier dev04 --hook` for Wave 14 T33 (`T07 + T08 + T27`).

STRICT CASMI LOCK:
  - Refuses any dataset containing `"casmi"` with `PermissionError`.
  - Safely resolves `ctx["short"]` (integer indices from `judge.py:743` OR boolean mask).
  - Stacks:
    1. T07 bugfixed W13-C1 raw scores (`w13c1_v2_dev04_scores_t07.parquet`), z-scored strictly over
       each molecule's shortlisted candidates.
    2. T08 conditional variance-locked blend (`mol_top1_pubchem`, exact `stdR == 1.0`, `0%` prior shrinkage).
    3. T27 0-isomer external library gap-fill (`extlib_gapfill_0iso.parquet`, `cutoff >= 0.82`,
       `min_matched >= 4`, firing ONLY on molecules with zero primary-library promotion).
    4. Track 1C batch delta networking (`BDN.cube_hook_recommended`).
"""
from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline import config as CFG  # noqa: E402
from pipeline.isomer_rank import batch_delta_net as BDN  # noqa: E402
from pipeline.isomer_rank import combiner  # noqa: E402
from pipeline.isomer_rank import library_match as LM  # noqa: E402
from pipeline.isomer_rank import score as rank_score  # noqa: E402
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.isomer_rank.stage import read_spectra, resolve  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c  # noqa: E402
from pipeline.subformula_ranker.conditional_blend import (  # noqa: E402
    DEFAULT_H1_FRAC,
    blend_from_raw_w13c1,
)

T07_SCORES_PQ = INPUTS / "w14_t07_w13c1_bugfixes" / "w13c1_v2_dev04_scores_t07.parquet"
EXTLIB_0ISO_PQ = INPUTS / "w14_t27_extlib_gapfill" / "extlib_gapfill_0iso.parquet"
FLAGS_PQ = INPUTS / "eval_boardsim_ac" / "candidate_index_flags.parquet"

_RAW_CACHE: dict[str, dict[tuple[str, str, int], tuple[float, float]]] | None = None
_RAW_CACHE_PATH: Path | None = None
_ANN_KEYS_CACHE: set[str] | None = None


def _shortlist_indices(cand: pd.DataFrame, short_raw: Any) -> np.ndarray:
    arr = np.asarray(short_raw)
    if arr.dtype == bool and len(arr) == len(cand):
        return np.flatnonzero(arr)
    if "in_shortlist" in cand.columns:
        return np.flatnonzero(cand["in_shortlist"].to_numpy(dtype=bool))
    return arr.astype(np.int64, copy=False)


def _load_raw_scores(path: Path) -> dict[str, dict[tuple[str, str, int], tuple[float, float]]]:
    global _RAW_CACHE, _RAW_CACHE_PATH
    if _RAW_CACHE is None or _RAW_CACHE_PATH != path:
        df = pd.read_parquet(
            path,
            columns=["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce"],
        )
        cache: dict[str, dict[tuple[str, str, int], tuple[float, float]]] = {}
        for ds, grp in df.groupby("dataset", sort=False):
            if "casmi" in str(ds).lower():
                raise PermissionError(f"STRICT CASMI LOCK: refused dataset {ds!r} in scores parquet")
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


def _load_annotated_keys() -> set[str]:
    global _ANN_KEYS_CACHE
    if _ANN_KEYS_CACHE is None:
        df = pq.read_table(FLAGS_PQ).to_pandas()
        ann = np.zeros(len(df), dtype=bool)
        for col in rank_score.ANNOTATION_FLAGS:
            if col in df.columns:
                ann |= df[col].fillna(False).to_numpy(dtype=bool)
        _ANN_KEYS_CACHE = set(df.loc[ann, "key"].astype(str).tolist())
    return _ANN_KEYS_CACHE


@lru_cache(maxsize=1)
def _get_cfg() -> CFG.PipelineConfig:
    return CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2_t1c")


@lru_cache(maxsize=1)
def _get_extlib_ref() -> Reference:
    return Reference.from_parquet(EXTLIB_0ISO_PQ)


@lru_cache(maxsize=8)
def _get_spectra(ds: str, mols_tuple: tuple[str, ...]) -> dict:
    return read_spectra(resolve(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra"), list(mols_tuple))


def apply_t33_t07_t08_t27(
    ds: str, ctx: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
    """Apply `wave_d_s4_t1a_v2_t1c` + T07 + T08 + T27 on `dev04_cube`."""
    if "casmi" in str(ds).lower():
        raise PermissionError(f"STRICT CASMI LOCK: T33 hook refused dataset {ds!r}")

    # 1. Start from T1A v2 base (before BDN so T07+T08+T27 feed into BDN cleanly)
    tot_base, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)

    mode = os.environ.get("T33_COND_MODE", "mol_top1_pubchem").strip()
    w_base = float(os.environ.get("T33_W_BASE", "0.02"))
    w_pub = float(os.environ.get("T33_W_PUB", "0.35"))
    h1_frac = float(os.environ.get("T33_H1_FRAC", str(DEFAULT_H1_FRAC)))
    enable_t27 = os.environ.get("T33_ENABLE_T27", "1").strip().lower() not in ("0", "false", "off")
    extlib_cutoff = float(os.environ.get("T33_EXTLIB_CUTOFF", "0.82"))
    extlib_mm = int(os.environ.get("T33_EXTLIB_MIN_MATCHED", "4"))

    cand = ctx["candidates"]
    sl_idx = _shortlist_indices(cand, ctx["short"])
    mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
    n_mol = len(ctx["mols"])

    tot_new = tot_base.copy()
    if (w_base > 0.0 or (mode != "uniform" and w_pub > 0.0)) and len(sl_idx) > 0:
        pq_path = Path(os.environ.get("T33_T07_SCORES_PARQUET", str(T07_SCORES_PQ)))
        ds_map = _load_raw_scores(pq_path).get(str(ds), {})
        if ds_map:
            mids = cand["molecule_id"].astype(str).to_numpy()
            keys = cand["key"].astype(str).to_numpy()
            rows = cand["orig_row"].to_numpy(dtype=np.int64)
            h2_sl = np.full(len(sl_idx), np.nan, dtype=np.float64)
            h1_sl = np.full(len(sl_idx), np.nan, dtype=np.float64)
            for j, r in enumerate(sl_idx):
                pair = ds_map.get((mids[r], keys[r], int(rows[r])))
                if pair is not None:
                    h2_sl[j], h1_sl[j] = pair

            ann_keys = _load_annotated_keys()
            is_pub_sl = np.array([keys[r] not in ann_keys for r in sl_idx], dtype=bool)

            prior = np.nan_to_num(cand["prior"].to_numpy(dtype=np.float64), nan=0.0)
            spec = ctx.get("spec") or {}
            a_w = (
                float(combiner.resolve(spec.get("weight_set")).get("a", 0.0))
                if spec.get("weight_set")
                else 0.0
            )
            fllr = (
                np.nan_to_num(cand["formula_llr"].to_numpy(dtype=np.float64), nan=0.0)
                if "formula_llr" in cand.columns
                else np.zeros(len(cand), dtype=np.float64)
            )
            tot_base_sl = np.nan_to_num(tot_base[sl_idx], nan=0.0)
            sp_base_sl = tot_base_sl - prior[sl_idx] - a_w * fllr[sl_idx]

            sp_new_sl, bstats = blend_from_raw_w13c1(
                sp_base_sl,
                h2_sl,
                h1_sl,
                mol_arr[sl_idx],
                n_mol,
                base_score=tot_base_sl,
                is_pubchem_only=is_pub_sl,
                mode=mode,
                w_base=w_base,
                w_pub=w_pub,
                h1_frac=h1_frac,
            )
            if float(bstats.get("max_abs_std_ratio_err", 0.0)) > 1e-6:
                raise RuntimeError(f"Variance lock violated: {bstats}")
            tot_new[sl_idx] = tot_base[sl_idx] + (sp_new_sl - sp_base_sl)

    # 2. T27 0-isomer external library gap-fill (ONLY on molecules with zero primary promotion)
    lib_out = lib_v
    cut_out = cut_v
    if enable_t27 and str(ctx.get("mode", "")) != "nolib" and lib_v is not None:
        cfg = _get_cfg()
        ext_ref = _get_extlib_ref()
        eff_cut_arr = (
            np.asarray(cut_v, dtype=np.float64)
            if np.ndim(cut_v) > 0
            else np.full(len(mol_arr), float(cut_v), dtype=np.float64)
        )
        prim_prom = np.isfinite(lib_v) & (lib_v >= eff_cut_arr)
        mol_has_prim = np.bincount(mol_arr, weights=prim_prom.astype(np.int64), minlength=n_mol) > 0
        keys_list = cand["key"].astype(str).tolist()
        ext_kidx = ext_ref.key_index(keys_list)
        ext_kidx = np.where(mol_has_prim[mol_arr], -1, ext_kidx)
        if (ext_kidx >= 0).any():
            sp = _get_spectra(ds, tuple(list(ctx["mols"])))
            lib_ext, _, _, _ = LM.library_matches(
                ext_ref,
                mol_arr,
                ext_kidx,
                sp,
                None,
                log=lambda *a: None,
                metric=str(cfg.library_metric),
                cross_adduct=bool(cfg.library_cross_adduct),
                below_precursor=BELOW_PRECURSOR,
                min_matched_peaks=extlib_mm,
                adduct_floor=float(cfg.lib_floor),
                polarity_blend=float(cfg.library_polarity_blend),
                min_linear_cosine=float(cfg.library_min_linear_cosine),
            )
            ext_pass = np.isfinite(lib_ext) & (lib_ext >= extlib_cutoff) & (~mol_has_prim[mol_arr])
            if ext_pass.any():
                lib_out = np.asarray(lib_v, dtype=np.float64).copy()
                cut_out = eff_cut_arr.copy()
                lib_out[ext_pass] = np.fmax(np.nan_to_num(lib_out[ext_pass], nan=-np.inf), lib_ext[ext_pass])
                cut_out[ext_pass] = np.minimum(cut_out[ext_pass], extlib_cutoff)

    return tot_new, lib_out, cut_out
