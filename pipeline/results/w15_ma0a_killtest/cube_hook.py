"""MA-0A `judge.py cube --hook`: the `w14_full` dev04 cube stack with a swappable W13-C1 score cache.

Stack (identical to `pipeline/results/w14_t33_fast_bundle/t33_cube_hook.py:apply_t33_t07_t08_t27`, which is the
dev04-cube form of `w14_full`; T15/T35 act on Stage-2 Reach rows that the cube does not hold):
  1. `wave_d_s4_t1a_v2_t1c` (Track 1A v2 library rule + Track 1C batch networking),
  2. W13-C1 raw `(h2, h1_bce)` from `MA0A_SCORES_PARQUET` (default: the shipped T07 cache), z-scored strictly over each
     molecule's shortlist, blended with the T08 conditional variance lock (`mol_top1_pubchem`,
     `w_base=0.02`, `w_pub=0.35`, `h1_frac=0.25`, `stdR == 1.0`, `0%` prior shrinkage, `w >= 0`),
  3. T27 0-isomer external library gap-fill (`>= 0.82`, `min_matched >= 4`).

Optional sub-experiment A1 route (graveyard #102): when `MA0A_W_NOGLACIER` is set to a finite value `>= 0` (or
`MA0A_W_NOGLACIER_BY_FOLD` maps each dev fold to its out-of-fold weight), every molecule with no GLACIER v2 score on
any shortlisted row (`has_glacier == False` on all of them) gets that weight instead of its T08 weight; every molecule
with `has_glacier == True` keeps its T08 weight and path unchanged.

Uses `pipeline.evaluation.cube_hooks` (`shortlist_mask`, `extract_shortlist_spectral_base`,
`apply_conditional_pubchem_blend`, `apply_variance_locked_channel_blend`). Refuses any CASMI dataset.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation.cube_hooks import (
    apply_conditional_pubchem_blend,
    apply_variance_locked_channel_blend,
    compute_molecule_weight,
    assert_no_casmi_dataset,
    extract_shortlist_spectral_base,
    shortlist_mask,
    shortlist_zscore,
)
from pipeline.isomer_rank import combiner
from pipeline.isomer_rank import library_match as LM
from pipeline.isomer_rank import score as rank_score
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR
from pipeline.paths import INPUTS
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c
from pipeline.results.w14_t33_fast_bundle import t33_cube_hook as T33H

T07_SCORES_PQ = INPUTS / "w14_t07_w13c1_bugfixes" / "w13c1_v2_dev04_scores_t07.parquet"
FLAGS_PQ = INPUTS / "eval_boardsim_ac" / "candidate_index_flags.parquet"

_RAW: dict[str, dict[str, dict[tuple[str, str, int], tuple[float, float]]]] = {}
_ANN: set[str] | None = None
LAST_STATS: dict[str, Any] = {}


def load_raw_scores(path: Path) -> dict[str, dict[tuple[str, str, int], tuple[float, float]]]:
    key = str(path)
    if key not in _RAW:
        low = key.lower()
        if "casmi" in low or "sealed" in low:
            raise PermissionError(f"STRICT LOCK: refused scores path {path}")
        df = pd.read_parquet(path, columns=["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce"])
        cache: dict[str, dict[tuple[str, str, int], tuple[float, float]]] = {}
        for ds, grp in df.groupby("dataset", sort=False):
            assert_no_casmi_dataset(str(ds))
            mids = grp["molecule_id"].astype(str).to_numpy()
            keys = grp["key"].astype(str).to_numpy()
            rows = grp["orig_row"].to_numpy(dtype=np.int64)
            h2 = grp["h2"].to_numpy(dtype=np.float64)
            h1 = grp["h1_bce"].to_numpy(dtype=np.float64)
            cache[str(ds)] = {(mids[i], keys[i], int(rows[i])): (float(h2[i]), float(h1[i])) for i in range(len(grp))}
        _RAW[key] = cache
    return _RAW[key]


def annotated_keys() -> set[str]:
    global _ANN
    if _ANN is None:
        df = pq.read_table(FLAGS_PQ).to_pandas()
        ann = np.zeros(len(df), dtype=bool)
        for col in rank_score.ANNOTATION_FLAGS:
            if col in df.columns:
                ann |= df[col].fillna(False).to_numpy(dtype=bool)
        _ANN = set(df.loc[ann, "key"].astype(str).tolist())
    return _ANN


def no_glacier_molecules(has_glacier_sl: np.ndarray, mol_sl: np.ndarray, n_mol: int) -> np.ndarray:
    """(n_mol,) bool: True where no shortlisted row of the molecule has a GLACIER v2 score."""
    any_gl = np.bincount(mol_sl, weights=np.asarray(has_glacier_sl, dtype=np.float64), minlength=n_mol) > 0
    has_rows = np.bincount(mol_sl, minlength=n_mol) > 0
    return has_rows & ~any_gl


def blend_with_no_glacier_route(
    sp_base: np.ndarray,
    h2: np.ndarray,
    h1: np.ndarray,
    mol_sl: np.ndarray,
    n_mol: int,
    *,
    base_score: np.ndarray,
    is_pub: np.ndarray,
    no_glacier_mol: np.ndarray,
    w_base: float,
    w_pub: float,
    h1_frac: float,
    w_no_glacier: float | np.ndarray | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """T08 conditional blend; molecules flagged `no_glacier_mol` take their `w_no_glacier` weight instead.

    `w_no_glacier` is None (route off: exact T08), one finite weight `>= 0`, or an `(n_mol,)` array of weights
    (NaN = keep the T08 weight). `has_glacier` molecules always keep the exact T08 path.
    """
    if w_no_glacier is None:
        return apply_conditional_pubchem_blend(
            sp_base, h2, mol_sl, n_mol, base_score=base_score, is_pubchem_only=is_pub, raw_secondary=h1,
            mode="mol_top1_pubchem", w_base=w_base, w_pub=w_pub, secondary_frac=h1_frac,
        )
    w_mol = np.full(n_mol, np.nan) if np.ndim(w_no_glacier) else np.full(n_mol, float(w_no_glacier))
    if np.ndim(w_no_glacier):
        w_mol[:] = np.asarray(w_no_glacier, dtype=np.float64)
    w_mol = np.where(np.asarray(no_glacier_mol, dtype=bool), w_mol, np.nan)
    fin = w_mol[np.isfinite(w_mol)]
    if np.any(fin < 0.0):
        raise ValueError("w_no_glacier must be >= 0")
    routed_row = np.isfinite(w_mol)[mol_sl]
    keep = ~routed_row
    out = np.asarray(sp_base, dtype=np.float64).copy()
    errs = [0.0]
    st1: dict[str, Any] = {"molecules_blended": 0}
    if keep.any():
        out_k, st1 = apply_conditional_pubchem_blend(
            out[keep], h2[keep], mol_sl[keep], n_mol, base_score=base_score[keep], is_pubchem_only=is_pub[keep],
            raw_secondary=h1[keep], mode="mol_top1_pubchem", w_base=w_base, w_pub=w_pub, secondary_frac=h1_frac,
        )
        out[keep] = out_k
        errs.append(float(st1.get("max_abs_std_ratio_err", 0.0)))
    n_routed = 0
    for w in np.unique(fin):
        rows = np.isfinite(w_mol[mol_sl]) & (w_mol[mol_sl] == w)
        if not rows.any():
            continue
        z1 = shortlist_zscore(h2[rows], mol_sl[rows], n_mol)
        z2 = shortlist_zscore(h1[rows], mol_sl[rows], n_mol)
        out_n, st2 = apply_variance_locked_channel_blend(
            out[rows], z1, mol_sl[rows], n_mol, weight=float(w), z_secondary=z2, secondary_frac=h1_frac,
        )
        out[rows] = out_n
        n_routed += int(st2.get("molecules_blended", 0))
        errs.append(float(st2.get("max_abs_std_ratio_err", 0.0)))
    return out, {"has_glacier": st1, "n_routed_blended": n_routed, "max_abs_std_ratio_err": max(errs),
                 "n_no_glacier_mols": int(np.asarray(no_glacier_mol).sum())}


def spectral_base(tot_base: np.ndarray, ctx: dict[str, Any], sl_idx: np.ndarray) -> np.ndarray:
    """The pure spectral shortlist term the T08 blend variance-locks.

    Default (`MA0A_SPBASE=fix3`): `cube_hooks.extract_shortlist_spectral_base`, which subtracts the frozen prior and
    `a * formula_llr_fix3`, as production's pure spectral `new_sp_short` does.
    `MA0A_SPBASE=t33` reproduces the earlier T33/T34 cube hooks for HISTORICAL comparison only: they subtract
    `a * cand["formula_llr"]`, a column the cube does not have, so the formula term stays inside the locked base
    (a bug; not used for any MA-0A conclusion).
    """
    if os.environ.get("MA0A_SPBASE", "fix3").strip().lower() != "t33":
        return extract_shortlist_spectral_base(tot_base, ctx, sl_idx)
    cand = ctx["candidates"]
    prior = np.nan_to_num(cand["prior"].to_numpy(dtype=np.float64), nan=0.0)
    spec = ctx.get("spec") or {}
    a_w = float(combiner.resolve(spec.get("weight_set")).get("a", 0.0)) if spec.get("weight_set") else 0.0
    fllr = (
        np.nan_to_num(cand["formula_llr"].to_numpy(dtype=np.float64), nan=0.0)
        if "formula_llr" in cand.columns
        else np.zeros(len(cand), dtype=np.float64)
    )
    tot_sl = np.nan_to_num(np.asarray(tot_base, dtype=np.float64)[sl_idx], nan=0.0)
    return tot_sl - prior[sl_idx] - a_w * fllr[sl_idx]


def apply_ma0a(ds: str, ctx: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
    """`judge.py cube --hook pipeline.results.w15_ma0a_killtest.cube_hook:apply_ma0a`."""
    assert_no_casmi_dataset(ds)
    tot_base, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)

    w_base = float(os.environ.get("MA0A_W_BASE", "0.02"))
    w_pub = float(os.environ.get("MA0A_W_PUB", "0.35"))
    h1_frac = float(os.environ.get("MA0A_H1_FRAC", "0.25"))
    w_ng_env = os.environ.get("MA0A_W_NOGLACIER", "").strip()
    w_ng: float | np.ndarray | None = float(w_ng_env) if w_ng_env not in ("", "none", "None", "off") else None
    by_fold_env = os.environ.get("MA0A_W_NOGLACIER_BY_FOLD", "").strip()
    if by_fold_env:
        # Out-of-fold route: each molecule takes the weight chosen on the other four folds ("null" = keep T08)
        by_fold = json.loads(by_fold_env)
        folds = ctx["molecules"]["fold"].astype(str).to_numpy()
        w_ng = np.array([np.nan if by_fold.get(f) is None else float(by_fold[f]) for f in folds], dtype=np.float64)
    enable_t27 = os.environ.get("MA0A_ENABLE_T27", "1").strip().lower() not in ("0", "false", "off")
    pq_path = Path(os.environ.get("MA0A_SCORES_PARQUET", str(T07_SCORES_PQ)))

    cand = ctx["candidates"]
    n = len(cand)
    sl_idx = np.flatnonzero(shortlist_mask(n, ctx))
    mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
    n_mol = len(ctx["mols"])
    tot_new = np.asarray(tot_base, dtype=np.float64).copy()

    ds_map = load_raw_scores(pq_path).get(str(ds), {})
    if ds_map and len(sl_idx) > 0:
        mids = cand["molecule_id"].astype(str).to_numpy()
        keys = cand["key"].astype(str).to_numpy()
        rows = cand["orig_row"].to_numpy(dtype=np.int64)
        h2 = np.full(len(sl_idx), np.nan)
        h1 = np.full(len(sl_idx), np.nan)
        for j, r in enumerate(sl_idx):
            pair = ds_map.get((mids[r], keys[r], int(rows[r])))
            if pair is not None:
                h2[j], h1[j] = pair
        ann = annotated_keys()
        is_pub = np.array([keys[r] not in ann for r in sl_idx], dtype=bool)
        tot_sl = np.nan_to_num(np.asarray(tot_base, dtype=np.float64)[sl_idx], nan=0.0)
        sp_base = spectral_base(tot_base, ctx, sl_idx)
        mol_sl = mol_arr[sl_idx]
        hg = cand["has_glacier"].to_numpy(dtype=bool)[sl_idx] if "has_glacier" in cand.columns else np.ones(len(sl_idx), bool)
        ng_mol = no_glacier_molecules(hg, mol_sl, n_mol)
        sp_new, st = blend_with_no_glacier_route(
            sp_base, h2, h1, mol_sl, n_mol, base_score=tot_sl, is_pub=is_pub, no_glacier_mol=ng_mol,
            w_base=w_base, w_pub=w_pub, h1_frac=h1_frac, w_no_glacier=w_ng,
        )
        if float(st.get("max_abs_std_ratio_err", 0.0)) > 1e-6:
            raise RuntimeError(f"Variance lock violated: {st}")
        tot_new[sl_idx] = np.asarray(tot_base, dtype=np.float64)[sl_idx] + (sp_new - sp_base)
        # T08 weight each no-GLACIER molecule would take (w_pub when the base top-1 is PubChem-only)
        t08_w_ng = {}
        for mi in np.flatnonzero(ng_mol):
            r_m = mol_sl == mi
            if r_m.sum() >= 2:
                t08_w_ng[str(ctx["molecules"]["molecule_id"].iat[int(mi)])] = float(compute_molecule_weight(
                    tot_sl[r_m], is_pub[r_m], mode="mol_top1_pubchem", w_base=w_base, w_pub=w_pub))
        LAST_STATS[f"{ds}:{ctx.get('mode')}"] = {"n_no_glacier_mols": int(ng_mol.sum()),
                                                 "t08_weight_no_glacier": t08_w_ng,
                                                 "max_abs_std_ratio_err": float(st.get("max_abs_std_ratio_err", 0.0))}

    lib_out, cut_out = lib_v, cut_v
    if enable_t27 and str(ctx.get("mode", "")) != "nolib" and lib_v is not None:
        cfg = T33H._get_cfg()
        ext_ref = T33H._get_extlib_ref()
        eff_cut = np.asarray(cut_v, dtype=np.float64) if np.ndim(cut_v) > 0 else np.full(len(mol_arr), float(cut_v))
        prim = np.isfinite(lib_v) & (lib_v >= eff_cut)
        mol_has_prim = np.bincount(mol_arr, weights=prim.astype(np.int64), minlength=n_mol) > 0
        ext_kidx = ext_ref.key_index(cand["key"].astype(str).tolist())
        ext_kidx = np.where(mol_has_prim[mol_arr], -1, ext_kidx)
        if (ext_kidx >= 0).any():
            sp = T33H._get_spectra(ds, tuple(list(ctx["mols"])))
            lib_ext, _, _, _ = LM.library_matches(
                ext_ref, mol_arr, ext_kidx, sp, None, log=lambda *a: None,
                metric=str(cfg.library_metric), cross_adduct=bool(cfg.library_cross_adduct),
                below_precursor=BELOW_PRECURSOR, min_matched_peaks=4, adduct_floor=float(cfg.lib_floor),
                polarity_blend=float(cfg.library_polarity_blend), min_linear_cosine=float(cfg.library_min_linear_cosine),
            )
            ok = np.isfinite(lib_ext) & (lib_ext >= 0.82) & (~mol_has_prim[mol_arr])
            if ok.any():
                lib_out = np.asarray(lib_v, dtype=np.float64).copy()
                cut_out = eff_cut.copy()
                lib_out[ok] = np.fmax(np.nan_to_num(lib_out[ok], nan=-np.inf), lib_ext[ok])
                cut_out[ok] = np.minimum(cut_out[ok], 0.82)
    return tot_new, lib_out, cut_out
