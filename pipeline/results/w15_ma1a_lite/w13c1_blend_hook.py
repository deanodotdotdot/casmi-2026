"""The shipped W13-C1 blend (`w14_fast_bundle`: T08 `mol_top1_pubchem`, `w_base=0.02`, `w_pub=0.35`, `h1_frac=0.25`,
`stdR == 1.0`, 0% prior shrinkage) as a `judge.py cube` hook and a `boardsim_ac --split dev_2_3` reading.

Adapted from `pipeline/results/w14_t28_w13c1_3seed/eval_w13c1_3seed.py` (`make_dev04_cube_hook`, `run_boardsim_eval`),
which cannot be imported on `main` (it imports the unmerged `ensemble_scorer`). Dependencies are `main` modules only.
The shortlist comes from `candidates.in_shortlist` (never `np.asarray(ctx["short"], dtype=bool)`). The spectral term
is recovered with `cube_hooks.extract_shortlist_spectral_base`, which subtracts the prior and `a * formula_llr_fix3`
(or `formula_llr_legacy`) exactly as `judge.py` builds the total, so the blend's `stdR == 1.0` holds on the real
spectral term. (The round-1 T28 hook read a `formula_llr` column the cube does not have and fell back to zero.)
"""
from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import cube_hooks as CH
from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import score as rank_score
from pipeline.paths import INPUTS
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c
from pipeline.subformula_ranker.conditional_blend import blend_from_raw_w13c1

SHIPPED = {"mode": "mol_top1_pubchem", "w_base": 0.02, "w_pub": 0.35, "h1_frac": 0.25}
SHIPPED_PROFILE = "w14_fast_bundle"
CAND_FLAGS_PQ: Path = INPUTS / "eval_boardsim_ac" / "candidate_index_flags.parquet"
SCORE_COLUMNS = ["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce"]
_CACHE: dict[str, Any] = {}

Lookup = Mapping[str, Mapping[tuple[str, str, int], tuple[float, float]]]


def build_scores_lookup(scores: pd.DataFrame) -> dict[str, dict[tuple[str, str, int], tuple[float, float]]]:
    out: dict[str, dict[tuple[str, str, int], tuple[float, float]]] = {}
    for ds, g in scores.groupby("dataset", sort=False):
        DC.assert_no_casmi([str(ds)])
        out[str(ds)] = {(m, k, int(r)): (float(a), float(b)) for m, k, r, a, b in zip(
            g["molecule_id"].astype(str), g["key"].astype(str), g["orig_row"].astype(np.int64), g["h2"], g["h1_bce"])}
    return out


def load_annotated_key_set(flags_pq: Path = CAND_FLAGS_PQ) -> set[str]:
    if "ann" not in _CACHE:
        df = pq.read_table(flags_pq).to_pandas()
        ann = np.zeros(len(df), dtype=bool)
        for col in rank_score.ANNOTATION_FLAGS:
            if col in df.columns:
                ann |= df[col].fillna(False).to_numpy(dtype=bool)
        _CACHE["ann"] = set(df.loc[ann, "key"].astype(str))
    return _CACHE["ann"]


def make_cube_hook(lookup: Lookup, *, ann_keys: set[str], stats: dict[str, Any] | None = None,
                   **blend: Any) -> Callable[[str, dict[str, Any]], tuple[np.ndarray, Any, Any]]:
    cfg = {**SHIPPED, **blend}

    def _hook(ds: str, ctx: dict[str, Any]):
        DC.assert_no_casmi([ds])
        tot_base, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
        ds_map = lookup.get(str(ds), {})
        cand = ctx["candidates"]
        if not ds_map:
            return tot_base, lib_v, cut_v
        sl_idx = np.flatnonzero(cand["in_shortlist"].to_numpy(dtype=bool))
        if len(sl_idx) == 0:
            return tot_base, lib_v, cut_v
        mids, keys = cand["molecule_id"].astype(str).to_numpy(), cand["key"].astype(str).to_numpy()
        rows = cand["orig_row"].to_numpy(dtype=np.int64)
        h2 = np.full(len(sl_idx), np.nan)
        h1 = np.full(len(sl_idx), np.nan)
        for j, r in enumerate(sl_idx):
            pair = ds_map.get((mids[r], keys[r], int(rows[r])))
            if pair is not None:
                h2[j], h1[j] = pair
        is_pub = np.array([keys[r] not in ann_keys for r in sl_idx], dtype=bool)
        tot_sl = np.nan_to_num(np.asarray(tot_base, dtype=np.float64)[sl_idx], nan=0.0)
        sp_base = CH.extract_shortlist_spectral_base(tot_base, ctx, sl_idx)
        sp_new, info = blend_from_raw_w13c1(sp_base, h2, h1, np.asarray(ctx["mol_arr"], dtype=np.int64)[sl_idx],
                                            len(ctx["mols"]), base_score=tot_sl, is_pubchem_only=is_pub, **cfg)
        if stats is not None:
            stats["max_abs_std_ratio_err"] = max(stats.get("max_abs_std_ratio_err", 0.0), float(info["max_abs_std_ratio_err"]))
        out = np.asarray(tot_base, dtype=np.float64).copy()
        out[sl_idx] = tot_sl + (sp_new - sp_base)
        return out, lib_v, cut_v

    return _hook


def apply_cube_hook(ds: str, ctx: dict[str, Any]):
    """`judge.py cube --hook` entry point; scores from `MA1A_SCORES_PARQUET` (a development-only filtered copy)."""
    p = os.environ["MA1A_SCORES_PARQUET"]
    if _CACHE.get("path") != p:
        _CACHE.update(path=p, fn=make_cube_hook(build_scores_lookup(pd.read_parquet(p, columns=SCORE_COLUMNS)),
                                                ann_keys=load_annotated_key_set()))
    return _CACHE["fn"](ds, ctx)


def read_board_manifest() -> pd.DataFrame:
    """The installed `boardsim_ac` manifest, read with a pushed `fold in {0..4, holdout}` predicate (its 2,508 dev04
    rows and 47 MetaSci holdout rows; the read must return every row of the file, so nothing else is in it), with
    congener clusters assigned exactly as `boardsim_ac_data.build_timstof_np_expanded_manifest` does."""
    from pipeline.evaluation import boardsim_ac_data as BAD

    p = INPUTS / "eval_boardsim_ac" / "timstof_np_expanded.parquet"
    df = pq.read_table(p, filters=[("fold", "in", ["0", "1", "2", "3", "4", "holdout"])]).to_pandas()
    if len(df) != pq.read_metadata(p).num_rows:
        raise PermissionError(f"{p} holds rows outside folds 0-4 and the MetaSci holdout")
    BAD.assert_no_casmi(df["dataset"].astype(str).unique().tolist())  # boardsim's lock (allows the MetaSci holdout)
    if "cluster_id" not in df.columns or "board_split" not in df.columns:
        df = BAD.assign_congener_clusters(df)
    return df


def run_boardsim_dev23(scores: pd.DataFrame, *, cube_dir: Path, manifest_full: pd.DataFrame | None = None) -> dict[str, Any]:
    """`boardsim_ac` on `dev_2_3` only: the shipped profile with W13-C1 off vs the same profile with these scores.
    `cube_dir` must be the development-only cube copy (the evaluation runs this inside the read guard)."""
    from pipeline.evaluation import boardsim_ac as BAC
    from pipeline.evaluation import boardsim_ac_data as BAD

    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest_full = read_board_manifest() if manifest_full is None else manifest_full
    manifest = BAD.filter_manifest_by_split(manifest_full, split="dev_2_3", sealed_confirm_locked=False)
    boards = BAC.sample_virtual_boards(manifest, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
    bctx = BAC.BoardSimContext(manifest, cube_dir=Path(cube_dir), cache_dir=BAC.DEFAULT_CACHE_DIR, load_reach=True,
                               load_bdn=True)
    spec0 = replace(BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1"), name="base_no_w13c1",
                    subformula_ranker_weight=0.0, subformula_ranker_conditional_mode=None,
                    subformula_ranker_conditional_weight=None)
    pairs: dict[str, Any] = {}
    res0 = BAC.evaluate_profile_across_boards(bctx, boards, spec0, precomputed_bdn_pairs=pairs)
    lookup: dict[tuple[str, str], dict[str, tuple[float, float]]] = {}
    for r in scores.itertuples(index=False):
        lookup.setdefault((str(r.dataset), str(r.molecule_id)), {})[str(r.key)] = (float(r.h2), float(r.h1_bce))
    err = {"max": 0.0}
    orig = BAC._prepare_molecule_stage1_stage2

    def wrapped(c_ctx, ds, mid, stratum, sp_spec, **kw):
        df, excl = orig(c_ctx, ds, mid, stratum, sp_spec, **kw)
        mm = lookup.get((str(ds), str(mid)))
        if df.empty or not mm:
            return df, excl
        sl = np.flatnonzero(df["in_shortlist"].to_numpy(dtype=bool))
        if len(sl) < 2:
            return df, excl
        ks = df["key"].astype(str).to_numpy()[sl]
        h2 = np.array([mm.get(k, (np.nan, np.nan))[0] for k in ks])
        h1 = np.array([mm.get(k, (np.nan, np.nan))[1] for k in ks])
        if not (np.isfinite(h2).any() or np.isfinite(h1).any()):
            return df, excl
        masked = c_ctx.mol_info[(ds, mid)]["truth_keys"] if stratum == "Class2B_unannot" else None
        is_pub = np.array([not BAC._is_key_annotated(k, c_ctx.flags_by_key, masked_keys=masked) for k in ks], dtype=bool)
        sp_all = df["sp_all"].to_numpy(dtype=np.float64).copy()
        tot = df["tot_base"].to_numpy(dtype=np.float64).copy()
        old = sp_all[sl].copy()
        new, info = blend_from_raw_w13c1(old, h2, h1, np.zeros(len(sl), dtype=np.int64), 1, base_score=tot[sl],
                                         is_pubchem_only=is_pub, **SHIPPED)
        err["max"] = max(err["max"], float(info["max_abs_std_ratio_err"]))
        sp_all[sl] = new
        tot[sl] += new - old
        df["sp_all"], df["tot_base"] = sp_all, tot
        df["sp_plus_f"] = sp_all + df["formula"].to_numpy(dtype=np.float64)
        return df, excl

    BAC._prepare_molecule_stage1_stage2 = wrapped
    try:
        res = BAC.evaluate_profile_across_boards(bctx, boards, replace(spec0, name="w13c1_scores_shipped_blend"),
                                                 precomputed_bdn_pairs=pairs)
    finally:
        BAC._prepare_molecule_stage1_stage2 = orig
    return {"split": "dev_2_3", **SHIPPED, "max_abs_std_ratio_err": err["max"], "vs_base_no_w13c1": BAC.compare_profiles(res, res0),
            "casmi_files_read": 0}
