"""`judge.py cube --hook` for Track 1A energy-merged composite references on top of `wave_d_s4_t1a_v2`.

The rule and every threshold are `wave_d_s4_t1a_v2`'s, read from its profile (entropy similarity, cutoff 0.75,
`min_matched` 4, linear-cosine floor 0.50, light cutoff 0.80 at <= 350 Da, polarity blend 0.75, e180 high_gate). The
only change: production `library_match.library_matches` also matches the composite store (`composites=`), with a
composite withheld from a molecule when any member is hidden from it, rebuilt from its visible members when they still
span two energies, and dropped otherwise.

The store: this checkout's `build/isomer_rank/reference_energy_merged` (or `--override hook_composites=<dir>`). Per
(dataset, mode) the hook adds its counts to `hook_counts.json` beside this file (or `hook_counts_out=<path>`): the
composites withheld, rebuilt and dropped, the pairs, and the candidates promoted with and without the composites, with
how many of the new promotions are answers. Those counts read the cube's `is_answer` column for the record only; the
library values the judge scores never read it.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from pipeline import config as CFG
from pipeline.isomer_rank import library_match as LM
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR
from pipeline.isomer_rank.reference import CompositeReference, Reference
from pipeline.isomer_rank.stage import read_spectra, resolve
from pipeline.paths import INPUTS, OUT

HERE = Path(__file__).resolve().parent
DEFAULT_COMPOSITES = OUT / "isomer_rank" / "reference_energy_merged"
_COUNTS: dict[str, Any] = {}


@lru_cache(maxsize=1)
def _get_ref() -> Reference:
    return Reference(INPUTS / "isomer_rank" / "reference")


@lru_cache(maxsize=2)
def _get_composites(path: str) -> CompositeReference:
    return CompositeReference(path, _get_ref())


@lru_cache(maxsize=1)
def _get_cfg() -> CFG.PipelineConfig:
    return CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2")


@lru_cache(maxsize=8)
def _get_spectra(ds: str, mols_tuple: tuple[str, ...]) -> dict:
    return read_spectra(resolve(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra"), list(mols_tuple))


def v2_library(ds: str, ctx: dict[str, Any], composites: CompositeReference | None) -> tuple[np.ndarray, np.ndarray, dict]:
    """The `wave_d_s4_t1a_v2` library similarity and effective cutoff per candidate row, with or without composites."""
    cfg = _get_cfg()
    ref = _get_ref()
    mols = list(ctx["mols"])
    mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
    sub = ctx["candidates"]
    e180_mask = sub["e180_mask"].to_numpy(dtype=bool)
    key_index = ref.key_index(sub["key"].astype(str).tolist())
    spec = _get_spectra(ds, tuple(mols))
    hidden, _ = LM.read_hide(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{ctx['mode']}.parquet", mols, ref)
    min_m = int(cfg.library_min_matched)
    per_cand_mm = np.where(e180_mask, max(int(cfg.e180_high_gate_min_matched), min_m), min_m).astype(np.int64)
    lib, _, _, info = LM.library_matches(
        ref, mol_arr, key_index, spec, hidden, log=lambda *a: None, metric=str(cfg.library_metric), cross_adduct=bool(cfg.library_cross_adduct),
        below_precursor=BELOW_PRECURSOR, min_matched_peaks=min_m, adduct_floor=float(cfg.lib_floor), per_candidate_min_matched=per_cand_mm,
        polarity_blend=float(cfg.library_polarity_blend), min_linear_cosine=float(cfg.library_min_linear_cosine), composites=composites)
    eff_cut = LM.effective_library_cutoff(
        float(cfg.library_cutoff), mol_arr, spec, e180_mask=e180_mask, e180_high_gate_cutoff=float(cfg.e180_high_gate_cutoff),
        light_cutoff=cfg.library_light_cutoff, light_precursor_mz=float(cfg.library_light_precursor_mz))
    return lib, eff_cut, info


def apply_v2_emr_library(ds: str, ctx: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
    """`wave_d_s4_t1a_v2` plus energy-merged composite references."""
    mode = ctx["mode"]
    tot = ctx["tot"]
    if mode == "nolib":
        return tot, None, ctx["lib_cut"]
    spec_d = ctx.get("spec") or {}
    comp = _get_composites(str(spec_d.get("hook_composites", DEFAULT_COMPOSITES)))
    lib, eff_cut, info = v2_library(ds, ctx, comp)

    # the record's counts (read-only use of is_answer and fold; nothing here feeds the judge's ranking)
    lib0, _, _ = v2_library(ds, ctx, None)
    sub = ctx["candidates"]
    molecules = ctx["molecules"]
    fold_ok = molecules["fold"].astype(str).isin(["0", "1", "2", "3", "4"]).to_numpy()
    row_ok = fold_ok[np.asarray(ctx["mol_arr"], np.int64)]
    is_ans = sub["is_answer"].to_numpy(bool)
    p0 = np.nan_to_num(lib0, nan=-np.inf) >= eff_cut
    p1 = np.nan_to_num(lib, nan=-np.inf) >= eff_cut
    rose = np.nan_to_num(lib, nan=-1.0) > np.nan_to_num(lib0, nan=-1.0) + 1e-12
    new = p1 & ~p0 & row_ok
    c = {k: v for k, v in info["counts"].items() if k.startswith("composite")}
    c.update({"folds_0_4_rows": int(row_ok.sum()), "promoted_without": int((p0 & row_ok).sum()), "promoted_with": int((p1 & row_ok).sum()),
              "new_promotions": int(new.sum()), "new_promotions_answers": int((new & is_ans).sum()),
              "new_promotions_wrong": int((new & ~is_ans).sum()), "lost_promotions": int((p0 & ~p1 & row_ok).sum()),
              "promoted_rows_whose_similarity_rose": int((p1 & p0 & rose & row_ok).sum()),
              "molecules_with_a_new_promotion": int(len(np.unique(np.asarray(ctx["mol_arr"])[new])))})
    _COUNTS.setdefault(ds, {})[mode] = c
    out = Path(str(spec_d.get("hook_counts_out", HERE / "hook_counts.json")))
    out.write_text(json.dumps(_COUNTS, indent=1, sort_keys=True) + "\n")
    return tot, lib, eff_cut
