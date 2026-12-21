"""Official `judge.py cube --hook` for Wave 14 T08 (`W13-C1` conditional variance-locked weighting).

STRICT CASMI LOCK:
  - Refuses any dataset containing `"casmi"` with `PermissionError`.
  - Applies `wave_d_s4_t1a_v2_t1c` with 0% prior shrinkage and frozen priors, then blends
    raw `h2` and `h1_bce` recomputed strictly over each molecule's shortlist via
    `pipeline.subformula_ranker.conditional_blend.blend_from_raw_w13c1`.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.isomer_rank import combiner
from pipeline.isomer_rank import score as rank_score
from pipeline.paths import INPUTS
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c
from pipeline.subformula_ranker.conditional_blend import (
    DEFAULT_H1_FRAC,
    DEFAULT_W_BASE,
    blend_from_raw_w13c1,
)

DEFAULT_SCORES_PQ = INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet"
DEFAULT_FLAGS_PQ = INPUTS / "eval_boardsim_ac" / "candidate_index_flags.parquet"

_RAW_CACHE: dict[str, dict[tuple[str, str, int], tuple[float, float]]] | None = None
_RAW_CACHE_PATH: Path | None = None
_ANN_KEYS_CACHE: set[str] | None = None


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
        df = pq.read_table(DEFAULT_FLAGS_PQ).to_pandas()
        ann = np.zeros(len(df), dtype=bool)
        for col in rank_score.ANNOTATION_FLAGS:
            if col in df.columns:
                ann |= df[col].fillna(False).to_numpy(dtype=bool)
        _ANN_KEYS_CACHE = set(df.loc[ann, "key"].astype(str).tolist())
    return _ANN_KEYS_CACHE


def apply_w13c1_cond_weight(
    ds: str, ctx: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
    """Apply `wave_d_s4_t1a_v2_t1c` + molecule-level conditional W13-C1 variance-locked blend."""
    if "casmi" in str(ds).lower():
        raise PermissionError(f"STRICT CASMI LOCK: T08 hook refused dataset {ds!r}")

    tot_base, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
    mode = os.environ.get("W13C1_COND_MODE", "mol_top1_pubchem").strip()
    w_base = float(os.environ.get("W13C1_W_BASE", str(DEFAULT_W_BASE)))
    w_pub = float(os.environ.get("W13C1_W_PUB", "0.25"))
    h1_frac = float(os.environ.get("W13C1_H1_FRAC", str(DEFAULT_H1_FRAC)))

    if w_base == 0.0 and w_pub == 0.0:
        return tot_base, lib_v, cut_v

    pq_path = Path(os.environ.get("W13C1_SCORES_PARQUET", str(DEFAULT_SCORES_PQ)))
    ds_map = _load_raw_scores(pq_path).get(str(ds), {})
    if not ds_map:
        return tot_base, lib_v, cut_v

    cand = ctx["candidates"]
    short = np.asarray(ctx["short"], dtype=bool)
    sl_idx = np.flatnonzero(short)
    if len(sl_idx) == 0:
        return tot_base, lib_v, cut_v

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

    mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
    n_mol = len(ctx["mols"])
    sp_new_sl, _ = blend_from_raw_w13c1(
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
    tot_new = tot_base.copy()
    tot_new[sl_idx] = tot_base[sl_idx] + (sp_new_sl - sp_base_sl)
    return tot_new, lib_v, cut_v
