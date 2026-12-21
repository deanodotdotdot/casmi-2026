"""Official `judge.py cube --tier dev04 --hook ...` hooks for W9-F (Idea #53: #53a/#53b/#53c).

All hooks strictly enforce zero CASMI reads and run on top of `wave_d_s4_t1a_v2_t1c`.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq

from pipeline.isomer_rank import score
from pipeline.paths import INPUTS
from pipeline.results.track1_w9d_analogue_prior.common import make_t1a_v2_t1c_judge_hook
from pipeline.results.track1_w9d_analogue_prior.exp50ab_prior_hygiene import load_index_metadata
from pipeline.results.track1_w9f_spectral_prior_bar import prior_bar as PB

_META_CACHE: dict[str, Any] = {}
_MOL_FOLD_MAP: dict[str, str] | None = None


def _get_mol_folds() -> dict[str, str]:
    global _MOL_FOLD_MAP
    if _MOL_FOLD_MAP is None:
        mols_df = pq.read_table(INPUTS / "dev04_cube" / "molecules.parquet", columns=["molecule_id", "fold"]).to_pandas()
        _MOL_FOLD_MAP = dict(zip(mols_df["molecule_id"].astype(str), mols_df["fold"].astype(str)))
    return _MOL_FOLD_MAP


def _get_ds_meta(ds: str, ctx: Mapping[str, Any]) -> dict[str, Any]:
    if ds not in _META_CACHE:
        sub = ctx["candidates"]
        keys = sub["key"].astype(str).to_numpy()
        uniq = list(dict.fromkeys(keys.tolist()))
        pool_df, _ = load_index_metadata(uniq)
        al = pool_df.reindex(keys)
        ann = np.zeros(len(keys), dtype=bool)
        for f in score.ANNOTATION_FLAGS:
            ann |= al[f].fillna(False).to_numpy(dtype=bool)
        obt = al["is_obtainable"].fillna(False).to_numpy(dtype=bool)
        pmid = al["pmid_count"].fillna(0).to_numpy(dtype=np.float64)
        pat = al["patent_count"].fillna(0).to_numpy(dtype=np.float64)
        pop_term = PB.LAM_BASE * score.pop(pmid, pat)
        prior = sub["prior"].to_numpy(dtype=np.float64)
        in_sl = sub["in_shortlist"].to_numpy(dtype=bool)
        _META_CACHE[ds] = {
            "ann": ann,
            "obt": obt,
            "pop_term": pop_term,
            "prior": prior,
            "in_sl": in_sl,
        }
    return _META_CACHE[ds]


def _delta_53a_oof_pubchem(ds: str, ctx: Mapping[str, Any]) -> np.ndarray:
    """Strict 5-fold OOF #53a selector (folds 0,1,4 -> hinge tau=8 sc=2; fold 2 -> exp tau=6 sc=4; fold 3 -> hinge tau=6 sc=4)."""
    fold_specs = {
        "0": ("hinge", 8.0, 2.0),
        "1": ("hinge", 8.0, 2.0),
        "2": ("exp", 6.0, 4.0),
        "3": ("hinge", 6.0, 4.0),
        "4": ("hinge", 8.0, 2.0),
    }
    meta = _get_ds_meta(ds, ctx)
    mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
    mols = list(ctx["mols"])
    n_mol = len(mols)
    tot = np.asarray(ctx["tot"], dtype=np.float64)
    sp_f = tot - meta["prior"]
    fmap = _get_mol_folds()
    mol_folds = np.array([fmap.get(str(m), "") for m in mols], dtype=object)
    row_folds = mol_folds[mol_arr]

    out = np.zeros(len(mol_arr), dtype=np.float64)
    for spec in sorted(set(fold_specs.values())):
        decay, tau, scale = spec
        d_all = PB.apply_53a_spectral_bar(
            mol_arr, n_mol, meta["in_sl"], sp_f, meta["prior"], meta["pop_term"], meta["ann"],
            tau=tau, scale=scale, decay=decay,
        )
        matching_folds = [f for f, s in fold_specs.items() if s == spec]
        mask = np.isin(row_folds, matching_folds)
        out[mask] = d_all[mask]
    return out


def _delta_53a_exp_tau6_sc4(ds: str, ctx: Mapping[str, Any]) -> np.ndarray:
    meta = _get_ds_meta(ds, ctx)
    mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
    sp_f = np.asarray(ctx["tot"], dtype=np.float64) - meta["prior"]
    return PB.apply_53a_spectral_bar(
        mol_arr, len(ctx["mols"]), meta["in_sl"], sp_f, meta["prior"], meta["pop_term"], meta["ann"],
        tau=6.0, scale=4.0, decay="exp",
    )


def _delta_53b_exp_m3(ds: str, ctx: Mapping[str, Any]) -> np.ndarray:
    meta = _get_ds_meta(ds, ctx)
    mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
    sp_f = np.asarray(ctx["tot"], dtype=np.float64) - meta["prior"]
    return PB.apply_53b_npobt_bar(
        mol_arr, len(ctx["mols"]), meta["in_sl"], sp_f, meta["ann"], meta["obt"],
        m_thresh=3.0, ramp="exp_after_m",
    )


def _delta_53c_tanh_dmax85(ds: str, ctx: Mapping[str, Any]) -> np.ndarray:
    meta = _get_ds_meta(ds, ctx)
    mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
    return PB.apply_53c_prior_cap(
        mol_arr, len(ctx["mols"]), meta["in_sl"], meta["prior"],
        delta_max=8.5, cap_type="tanh",
    )


hook_53a_oof_pubchem = make_t1a_v2_t1c_judge_hook(tot_delta_fn=_delta_53a_oof_pubchem)
hook_53a_exp_tau6_sc4 = make_t1a_v2_t1c_judge_hook(tot_delta_fn=_delta_53a_exp_tau6_sc4)
hook_53b_exp_m3 = make_t1a_v2_t1c_judge_hook(tot_delta_fn=_delta_53b_exp_m3)
hook_53c_tanh_dmax85 = make_t1a_v2_t1c_judge_hook(tot_delta_fn=_delta_53c_tanh_dmax85)
