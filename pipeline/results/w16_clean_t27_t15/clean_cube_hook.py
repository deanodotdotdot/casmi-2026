"""`judge.py cube --tier dev04 --hook` for Wave 16 Exp 3: T27 stacked on the clean bases (0 CU, dev folds 0-4 only).

Bases (selected by `W16_BASE`):
  - `w30`  : clean `w15_ma1a_cv2_0492` (combiner_v2 4-channel swap: flare_v1 dropped, MA-1A pure h2 at 30%,
             `sp_sweep_4ch_w30_h0` from the w15 study's saved scores; no external W13-C1, no T08).
  - `0492` : clean `0.492` (`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`: shipped combiner_v2 + W13-C1 v2
             uniform w=0.015, h1=0.25; `sp_0492_exact` from the same file).
  `W16_T27=1` adds T27 (`extlib_gapfill_0iso.parquet`, cutoff >= 0.82, min_matched >= 4), firing only on molecules
  with zero primary-library promotion, in production order (fusion.py:1931-1985): primary library -> T27 ->
  batch delta networking -> ordering with the lowered per-candidate cutoff.

Composition per dataset and mode (production order):
  1. Track 1A v2 library rule (`apply_t1a_v2_library`, cached per dataset/mode: independent of `tot`).
  2. Shortlist neural spectral swap: `tot[sl] += sp_base - sp_shipped_cv2` (prior, formula and frag/loss/ana untouched).
  3. Optional T27 overlay on `lib` / per-candidate `cut`.
  4. Track 1C batch delta networking (`BDN.cube_hook_recommended`).
#59v2 and #22 are Stage-2 Reach fallbacks; the dev04 cube does not model them (Cond A in-DB ranking only).

Strict locks: refuses any CASMI dataset; reads only dev folds 0-4 rows of the saved score file.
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
import pyarrow.parquet as pq  # noqa: E402

from pipeline import config as CFG  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.isomer_rank import batch_delta_net as BDN  # noqa: E402
from pipeline.isomer_rank import library_match as LM  # noqa: E402
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.isomer_rank.stage import read_spectra, resolve  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.results.track1a_library_v2.t1a_v2_cube_hook import apply_t1a_v2_library  # noqa: E402

CV2_OOF_PQ = Path(
    os.environ.get(
        "W16_CV2_OOF",
        str(ROOT.parent / "mass-spec-w15-ma1a-combiner-v2" / "build" / "w15_ma1a_combiner_v2" / "oof_neural_scores.parquet"),
    )
)
EXTLIB_0ISO_PQ = INPUTS / "w14_t27_extlib_gapfill" / "extlib_gapfill_0iso.parquet"
BASE_COLS = {"w30": "sp_sweep_4ch_w30_h0", "0492": "sp_0492_exact", "shipped": "sp_shipped_cv2"}

_LIB_CACHE: dict[tuple[str, str, int], tuple[Any, Any]] = {}
STATS: dict[str, Any] = {"sl_rows": 0, "sl_missing": 0, "t27_cands_promoted": 0, "t27_mols_promoted": {}}


@lru_cache(maxsize=1)
def _sp_lut() -> dict[str, dict[tuple[str, str, int], np.ndarray]]:
    cols = ["dataset", "molecule_id", "key", "orig_row", *BASE_COLS.values()]
    df = pq.read_table(CV2_OOF_PQ, columns=cols).to_pandas()
    bad = set(df["dataset"].astype(str).unique()) - set(DC.DEV_DATASETS)
    if bad:
        raise PermissionError(f"STRICT CASMI LOCK: non-dev datasets in {CV2_OOF_PQ}: {sorted(bad)}")
    out: dict[str, dict[tuple[str, str, int], np.ndarray]] = {}
    vals = df[list(BASE_COLS.values())].to_numpy(np.float64)
    for ds, idx in df.groupby("dataset", sort=False).indices.items():
        g = df.iloc[idx]
        out[str(ds)] = {
            (m, k, int(r)): vals[i]
            for i, m, k, r in zip(idx, g["molecule_id"].astype(str), g["key"].astype(str), g["orig_row"].astype(np.int64))
        }
    return out


@lru_cache(maxsize=1)
def _cfg() -> CFG.PipelineConfig:
    return CFG.PipelineConfig.from_profile("w15_ma1a_cv2_0492")


@lru_cache(maxsize=1)
def _extlib() -> Reference:
    return Reference.from_parquet(EXTLIB_0ISO_PQ)


@lru_cache(maxsize=8)
def _spectra(ds: str, mols: tuple[str, ...]) -> dict:
    return read_spectra(resolve(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra"), list(mols))


def _shortlist_idx(ctx: dict[str, Any]) -> np.ndarray:
    cand = ctx["candidates"]
    if "in_shortlist" in cand.columns:
        return np.flatnonzero(cand["in_shortlist"].to_numpy(dtype=bool))
    arr = np.asarray(ctx["short"])
    return np.flatnonzero(arr) if arr.dtype == bool else arr.astype(np.int64)


def apply_t27_overlay(ds: str, ctx: dict[str, Any], lib_v: np.ndarray, cut_v: Any) -> tuple[np.ndarray, Any]:
    """Production T27 semantics (fusion.py:1931-1985) on the cube's library similarities."""
    cfg = _cfg()
    mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
    n_mol = len(ctx["mols"])
    eff_cut = np.asarray(cut_v, dtype=np.float64) if np.ndim(cut_v) > 0 else np.full(len(mol_arr), float(cut_v))
    prim = np.isfinite(lib_v) & (lib_v >= eff_cut)
    mol_has_prim = np.bincount(mol_arr, weights=prim.astype(np.int64), minlength=n_mol) > 0
    keys = ctx["candidates"]["key"].astype(str).tolist()
    ext = _extlib()
    kidx = np.where(mol_has_prim[mol_arr], -1, ext.key_index(keys))
    if not (kidx >= 0).any():
        return lib_v, cut_v
    lib_ext, _, _, _ = LM.library_matches(
        ext, mol_arr, kidx, _spectra(ds, tuple(ctx["mols"])), None, log=lambda *a: None,
        metric=str(cfg.library_metric), cross_adduct=bool(cfg.library_cross_adduct),
        below_precursor=BELOW_PRECURSOR, min_matched_peaks=int(cfg.extlib_gapfill_min_matched),
        adduct_floor=float(cfg.lib_floor), polarity_blend=float(cfg.library_polarity_blend),
        min_linear_cosine=float(cfg.library_min_linear_cosine),
    )
    ext_cut = float(cfg.extlib_gapfill_cutoff)
    ok = np.isfinite(lib_ext) & (lib_ext >= ext_cut) & (~mol_has_prim[mol_arr])
    if not ok.any():
        return lib_v, cut_v
    lib_out = np.asarray(lib_v, dtype=np.float64).copy()
    cut_out = eff_cut.copy()
    lib_out[ok] = np.fmax(np.nan_to_num(lib_out[ok], nan=-np.inf), lib_ext[ok])
    cut_out[ok] = np.minimum(cut_out[ok], ext_cut)
    STATS["t27_cands_promoted"] += int(ok.sum())
    mids = [str(ctx["mols"][i]) for i in np.unique(mol_arr[ok])]
    STATS["t27_mols_promoted"].setdefault(f"{ds}:{ctx['mode']}", set()).update(mids)
    return lib_out, cut_out


def make_hook(base: str, t27: bool):
    col_i = list(BASE_COLS).index(base)
    ship_i = list(BASE_COLS).index("shipped")

    def _hook(ds: str, ctx: dict[str, Any]):
        if "casmi" in str(ds).lower():
            raise PermissionError(f"STRICT CASMI LOCK: refused dataset {ds!r}")
        mode = str(ctx["mode"])
        ck = (str(ds), mode, len(ctx["candidates"]))
        if ck not in _LIB_CACHE:
            _, lib0, cut0 = apply_t1a_v2_library(ds, ctx)
            _LIB_CACHE[ck] = (lib0, cut0)
        lib_v, cut_v = _LIB_CACHE[ck]
        lib_v = None if lib_v is None else np.asarray(lib_v, dtype=np.float64).copy()
        cut_v = cut_v.copy() if isinstance(cut_v, np.ndarray) else cut_v

        tot = np.asarray(ctx["tot"], dtype=np.float64).copy()
        cand = ctx["candidates"]
        sl = _shortlist_idx(ctx)
        lut = _sp_lut().get(str(ds), {})
        mids = cand["molecule_id"].astype(str).to_numpy()
        keys = cand["key"].astype(str).to_numpy()
        rows = cand["orig_row"].to_numpy(dtype=np.int64)
        delta = np.zeros(len(sl), dtype=np.float64)
        miss = 0
        for j, r in enumerate(sl):
            v = lut.get((mids[r], keys[r], int(rows[r])))
            if v is None or not (np.isfinite(v[col_i]) and np.isfinite(v[ship_i])):
                miss += 1
                continue
            delta[j] = v[col_i] - v[ship_i]
        STATS["sl_rows"] += len(sl)
        STATS["sl_missing"] += miss
        tot[sl] = np.nan_to_num(tot[sl], nan=0.0) + delta

        if t27 and mode != "nolib" and lib_v is not None:
            lib_v, cut_v = apply_t27_overlay(ds, ctx, lib_v, cut_v)

        ctx2 = dict(ctx)
        ctx2["tot"] = tot
        ctx2["lib_sim"] = lib_v
        ctx2["lib_cut"] = cut_v
        return BDN.cube_hook_recommended(ds, ctx2)

    return _hook


def hook_from_env(ds: str, ctx: dict[str, Any]):
    """CLI entry: `W16_BASE in {w30, 0492}`, `W16_T27 in {0, 1}`."""
    base = os.environ.get("W16_BASE", "w30").strip()
    t27 = os.environ.get("W16_T27", "0").strip() not in ("0", "false", "off", "")
    return make_hook(base, t27)(ds, ctx)
