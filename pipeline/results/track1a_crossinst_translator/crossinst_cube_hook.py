"""`judge.py cube --hook` for the cross-instrument translator (Deep Research Idea #27, payoff (b)) on `wave_d_s4_t1a`.

The library rule and every threshold are `wave_d_s4_t1a`'s, read from its profile (entropy similarity, cutoff 0.75,
`min_matched` 4, polarity blend 0.75, cross-adduct fallbacks, e180 high gate). The cutoff the judge passes in is
returned unchanged. The only change: for molecules whose queries are timsTOF, production
`library_match.library_matches` sees the Orbitrap/QTOF reference spectra translated by the binned translator of
`cube_translators/` (fragment peaks in bins whose timsTOF survival rate is under the threshold are set to zero; no
peak is added or moved; the precursor region is untouched).

  - Enveda natural products and TIMS Bench plant standards: the `all` fit.
  - GNPS timsTOF stress, fold f (0 to 4): the `gnps_fold_<f>` fit, which never saw that fold's keys. Molecules of the
    `external_check` fold are left as they are.
  - Public natural products (Orbitrap/QTOF queries) and the `nolib` mode: untouched.

`--override hook_variant=identity` runs the same code with no translation (the parity check: it must equal the
baseline). Diagnostics only (after the judged read, not used for the decision): `hook_variant=random_drop` zeroes the
same share of fragment peaks as the translator would on the same spectra, chosen at random (a fixed hash of the peak's
position); `hook_rule=wave_d_s4_t1a_v2` uses that profile's rule (linear-cosine floor 0.50, light cutoff 0.80) and its
cutoff for every dataset; `hook_keep_threshold=<t>` replaces the fitted threshold. Per (dataset, mode) the hook adds counts to `hook_counts.json` beside this file (or
`hook_counts_out=<path>`): candidates whose library value changed, promotions gained and lost, and how many of those
are answers. Those counts read the cube's `is_answer` column for the record only; the library values never read it.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from pipeline import config as CFG
from pipeline.isomer_rank import crossinst_translator as CT
from pipeline.isomer_rank import library_match as LM
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra, resolve
from pipeline.paths import INPUTS

HERE = Path(__file__).resolve().parent
TRANSLATOR_DIR = HERE / "cube_translators"
TIMS_QUERY_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "gnps_timstof_stress")
GNPS = "gnps_timstof_stress"
DEV_FOLDS = ("0", "1", "2", "3", "4")
_COUNTS: dict[str, Any] = {}


@lru_cache(maxsize=1)
def _ref() -> Reference:
    return Reference(INPUTS / "isomer_rank" / "reference")


@lru_cache(maxsize=2)
def _cfg(rule: str = "wave_d_s4_t1a") -> CFG.PipelineConfig:
    if rule not in ("wave_d_s4_t1a", "wave_d_s4_t1a_v2"):
        raise ValueError(f"hook_rule {rule!r}: wave_d_s4_t1a or wave_d_s4_t1a_v2")
    return CFG.PipelineConfig.from_profile(rule)


@lru_cache(maxsize=1)
def _meta() -> CT.RowMeta:
    from pipeline.results.track1a_crossinst_translator.phase1_pairs import load_table

    ref = _ref()
    t = load_table(ref)
    return CT.RowMeta.from_table(ref.n, t.ref_row.to_numpy(), t.instrument_class.to_numpy(object), t.ingest_lib.to_numpy(object),
                                 t.adduct.to_numpy(object), t.energy_mean.to_numpy(), t.energy_count.to_numpy())


@lru_cache(maxsize=8)
def _translator(name: str) -> tuple[CT.BinnedTranslator, float, bool]:
    s = json.loads((TRANSLATOR_DIR / f"{name}.json").read_text())
    bt = CT.BinnedTranslator(int(s["binned"]["min_count"]))
    bt.log_mult = np.asarray(s["binned"]["log_mult"], np.float64)
    bt.survival = np.asarray(s["binned"]["survival"], np.float64)
    bt.count = np.asarray(s["binned"]["count"], np.int64)
    return bt, float(s["keep_threshold"]), bool(s["use_multiplier"])


@lru_cache(maxsize=1)
def _work_buffer() -> np.ndarray:
    return np.array(_ref().peak_intensity, copy=True)


@lru_cache(maxsize=8)
def _spectra(ds: str, mols: tuple[str, ...]) -> dict:
    return read_spectra(resolve(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra"), list(mols))


@lru_cache(maxsize=8)
def _query_is_timstof(ds: str, mols: tuple[str, ...]) -> np.ndarray:
    s = pq.read_table(resolve(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra"), columns=["molecule_id", "instrument_type"]).to_pandas()
    allt = s.groupby(s.molecule_id.astype(str)).instrument_type.agg(lambda x: bool((x.astype(str) == "timsTOF").all()))
    return np.array([bool(allt.get(m, False)) for m in mols])


def _library(ds: str, ctx: dict, rows: np.ndarray, ref_like, hidden: np.ndarray, rule: str = "wave_d_s4_t1a") -> np.ndarray:
    cfg = _cfg(rule)
    sub = ctx["candidates"]
    mol_arr = np.asarray(ctx["mol_arr"], np.int64)[rows]
    e180 = sub["e180_mask"].to_numpy(bool)[rows]
    key_index = _ref().key_index(sub["key"].astype(str).to_numpy()[rows].tolist())
    min_m = int(cfg.library_min_matched)
    pcm = np.where(e180, max(int(cfg.e180_high_gate_min_matched), min_m), min_m).astype(np.int64)
    lib, _, _, _ = LM.library_matches(
        ref_like, mol_arr, key_index, _spectra(ds, tuple(ctx["mols"])), hidden, log=lambda *a: None, metric=str(cfg.library_metric),
        cross_adduct=bool(cfg.library_cross_adduct), below_precursor=BELOW_PRECURSOR, min_matched_peaks=min_m, adduct_floor=float(cfg.lib_floor),
        per_candidate_min_matched=pcm, polarity_blend=float(cfg.library_polarity_blend), min_linear_cosine=float(cfg.library_min_linear_cosine))
    return lib


def _translated_rows(ref: Reference, meta: CT.RowMeta, key_index: np.ndarray) -> np.ndarray:
    rows = ref.spectra_of_keys(key_index)
    return rows[meta.cls[rows] >= 0]


def _random_unit(gidx: np.ndarray) -> np.ndarray:
    """A fixed pseudo-random number in [0, 1) per global peak position (Knuth multiplicative hash)."""
    return ((np.asarray(gidx, np.uint64) * np.uint64(2654435761)) % np.uint64(2**32)).astype(np.float64) / 2.0**32


def apply_translated_library(ds: str, ctx: dict[str, Any]):
    spec = ctx.get("spec") or {}
    return run(ds, ctx, variant=str(spec.get("hook_variant", "translated")), rule=str(spec.get("hook_rule", "wave_d_s4_t1a")),
               keep_threshold=None if spec.get("hook_keep_threshold") is None else float(spec["hook_keep_threshold"]),
               counts_out=Path(str(spec.get("hook_counts_out", HERE / "hook_counts.json"))))


def run(ds: str, ctx: dict[str, Any], *, variant: str = "translated", rule: str = "wave_d_s4_t1a", keep_threshold: float | None = None,
        counts_out: Path | None = None):
    if variant not in ("translated", "identity", "random_drop"):
        raise ValueError(f"hook_variant {variant!r}")
    mode = ctx["mode"]
    tot, lib_in, cut = ctx["tot"], ctx["lib_sim"], ctx["lib_cut"]
    if rule != "wave_d_s4_t1a" and mode != "nolib":
        from pipeline.results.track1a_library_v2.t1a_v2_cube_hook import apply_t1a_v2_library

        tot, lib_in, cut = apply_t1a_v2_library(ds, ctx)
    if mode == "nolib" or lib_in is None or ds not in TIMS_QUERY_DATASETS:
        return tot, lib_in, cut
    ref = _ref()
    mols = tuple(str(m) for m in ctx["mols"])
    mol_arr = np.asarray(ctx["mol_arr"], np.int64)
    sub = ctx["candidates"]
    folds = ctx["molecules"]["fold"].astype(str).to_numpy()
    is_t = _query_is_timstof(ds, mols)
    hidden, _ = LM.read_hide(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{mode}.parquet", list(mols), ref)
    lib = np.array(lib_in, np.float64, copy=True)
    plan: dict[str, np.ndarray] = {}
    if ds == GNPS:
        for f in DEV_FOLDS:
            m = is_t & (folds == f)
            plan[f"gnps_fold_{f}"] = m
    else:
        plan["all"] = is_t
    meta = _meta() if variant != "identity" else None
    buf = _work_buffer()
    info = {"variant": variant, "rule": rule, "molecules_translated": 0, "rows_recomputed": 0, "rows_changed": 0, "reference_spectra_translated": 0,
            "fragment_peaks_zeroed": 0}
    for name, mmask in plan.items():
        rows = np.flatnonzero(mmask[mol_arr])
        if len(rows) == 0:
            continue
        info["molecules_translated"] += int(mmask.sum())
        if variant == "identity":
            new_lib = _library(ds, ctx, rows, ref, hidden, rule)
        else:
            bt, tau, use_mult = _translator(name)
            if keep_threshold is not None:
                tau = float(keep_threshold)
            key_index = ref.key_index(sub["key"].astype(str).to_numpy()[rows].tolist())
            trows = _translated_rows(ref, meta, key_index)
            gidx, ptr = CT.fragment_peaks(trows, ref.spectrum_peak_starts, ref.peak_mz, ref.peak_intensity, ref.spectrum_precursor_mz)
            x_num, x_cat, rid = CT.peak_features(trows, ptr, gidx, ref.peak_mz, ref.peak_intensity, ref.spectrum_precursor_mz, meta)
            sv, lm = bt.predict(x_num, x_cat, meta.pol[trows][rid])
            orig = np.asarray(ref.peak_intensity)[gidx].astype(np.float64)
            new = CT.apply_translation(orig, sv, lm if use_mult else None, tau)
            if variant == "random_drop":  # the same share of zeroed peaks, at random positions
                share = float(((new <= 0) & (orig > 0)).mean()) if len(orig) else 0.0
                new = np.where(_random_unit(gidx) < share, 0.0, orig)
                info["random_drop_share"] = round(share, 4)
            buf[gidx] = new.astype(buf.dtype)
            try:
                new_lib = _library(ds, ctx, rows, CT.TranslatedReference(ref, buf), hidden, rule)
            finally:
                buf[gidx] = orig.astype(buf.dtype)
            info["reference_spectra_translated"] += int(len(trows))
            info["fragment_peaks_zeroed"] += int(((new <= 0) & (orig > 0)).sum())
        old = lib[rows]
        same = (np.isnan(old) & np.isnan(new_lib)) | (np.abs(np.nan_to_num(old, nan=-9) - np.nan_to_num(new_lib, nan=-9)) <= 1e-6)
        info["rows_recomputed"] += int(len(rows))
        info["rows_changed"] += int((~same).sum())
        lib[rows] = new_lib
    # the record: promotions gained and lost (answers counted apart)
    cut_arr = np.broadcast_to(np.asarray(cut, np.float64), lib.shape)
    p_old = np.nan_to_num(np.asarray(lib_in, np.float64), nan=-1.0) >= cut_arr
    p_new = np.nan_to_num(lib, nan=-1.0) >= cut_arr
    ans = sub["is_answer"].to_numpy(bool)
    info.update({"promotions_gained": int((p_new & ~p_old).sum()), "promotions_gained_answers": int((p_new & ~p_old & ans).sum()),
                 "promotions_lost": int((~p_new & p_old).sum()), "promotions_lost_answers": int((~p_new & p_old & ans).sum())})
    _COUNTS[f"{ds}:{mode}"] = info
    if counts_out is not None:
        Path(counts_out).write_text(json.dumps(_COUNTS, indent=1))
    return tot, lib, cut
